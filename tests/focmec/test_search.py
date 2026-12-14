"""
Validation of :mod:`modules.focmec.search`.

The grid search is checked the only way a non-linear inverse method can be
checked honestly: synthetic data are generated from a known mechanism with the
same forward theory the application uses elsewhere (not the one inside the
search), the search is run, and the answer is compared with the truth.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.location.datamodel import Station                        # noqa: E402
from modules.location.traveltime import Layered1DEngine               # noqa: E402
from modules.location.velocity import LayeredVelocityModel, default_model  # noqa: E402
from modules.mechanism import geometry as G                           # noqa: E402
from modules.mechanism import radiation as RAD                        # noqa: E402
from modules.mechanism import tensor as T                             # noqa: E402
from modules.focmec import observations as OBS                        # noqa: E402
from modules.focmec import search as SR                               # noqa: E402

RNG = np.random.default_rng(7)
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


class _O:
    def __init__(self, lat, lon, dep, cov=None):
        self.latitude, self.longitude, self.depth_km = lat, lon, dep
        self.covariance_xyz = cov
        self.erh_km, self.erz_km = 0.5, 1.0


def _network(n, radius_km=35.0, lat0=28.0, lon0=34.5, seed=3):
    """A network whose rays sample the focal sphere, not just a ring of it.

    Distances are spread logarithmically from well inside the source depth to
    several times it, which is what makes take-off angles run from nearly
    straight up (a station above the source) out towards the horizontal.  A
    network of stations all at similar distance samples one narrow annulus of
    the focal sphere and cannot constrain the dip however many stations it
    has -- a real limitation, exercised deliberately in
    ``test_poor_coverage_is_reported``.
    """
    rng = np.random.default_rng(seed)
    stations = {}
    for k in range(n):
        az = 360.0 * (k + rng.uniform(-0.25, 0.25)) / n
        d = radius_km * float(10.0 ** rng.uniform(-1.4, 0.0))
        dlat = d * math.cos(math.radians(az)) / 111.195
        dlon = d * math.sin(math.radians(az)) / (111.195 * math.cos(math.radians(lat0)))
        code = f"S{k:02d}"
        stations[code] = Station(code=code, network="XX", latitude=lat0 + dlat,
                                 longitude=lon0 + dlon, elevation_m=0.0)
    return stations


def _synthetic(truth, n_sta=16, depth=10.0, flip_fraction=0.0, seed=11,
               with_ratios=False, ratio_noise=0.0, radius_km=90.0):
    """Build an ObservationSet from a known mechanism."""
    rng = np.random.default_rng(seed)
    model = default_model()
    eng = Layered1DEngine(model, depth_min_km=-3.0, depth_max_km=80.0)
    stations = _network(n_sta, radius_km=radius_km, seed=seed)
    origin = _O(28.0, 34.5, depth, np.diag([0.4 ** 2, 0.4 ** 2, 1.0 ** 2]))
    geo = G.compute_ray_geometry(origin, stations, eng, model)

    M = T.mt_from_sdr(*truth, m0=1.0)
    oset = OBS.ObservationSet(event_id="synthetic")
    n_flip = int(round(flip_fraction * n_sta))
    flip_idx = set(rng.choice(n_sta, size=n_flip, replace=False)) if n_flip else set()
    for k, code in enumerate(sorted(stations)):
        ray = geo.get(code, "P")
        if ray is None or not ray.valid:
            continue
        fp, fsv, fsh = RAD.radiation_mt(M, ray.takeoff_deg, ray.azimuth_deg)
        pol = 1 if float(fp) > 0 else -1
        if k in flip_idx:
            pol = -pol
        oset.polarities.append(OBS.PolarityObservation(
            station=code, polarity=pol, weight=1.0, phase="P", source="manual"))
        if with_ratios:
            fs = math.hypot(float(fsv), float(fsh))
            val = math.log10(max(fs, 1e-4) / max(abs(float(fp)), 1e-4))
            if ratio_noise:
                val += rng.normal(0.0, ratio_noise)
            oset.ratios.append(OBS.AmplitudeRatio(
                station=code, kind="S/P", value=val, uncertainty=0.2, weight=1.0))
    OBS.attach_geometry(oset, geo)
    return oset, origin, stations, model, geo


# --------------------------------------------------------------------------
def test_vectorised_tensor():
    s = RNG.uniform(0, 360, 300)
    d = np.degrees(np.arccos(RNG.uniform(0, 1, 300)))
    r = RNG.uniform(-180, 180, 300)
    V = SR.mechanism_voigt(s, d, r)
    worst = 0.0
    for k in range(300):
        M = T.mt_from_sdr(s[k], d[k], r[k], 1.0)
        worst = max(worst, float(np.max(np.abs(V[k] - T.voigt_from_matrix(M)))))
    check("vectorised mechanism_voigt == mt_from_sdr", worst < 1e-13,
          f"max |dM| = {worst:.2e}")


def test_radiation_matrix():
    toa = RNG.uniform(1, 179, 200)
    az = RNG.uniform(0, 360, 200)
    Cp, Csv, Csh = SR.radiation_matrix(toa, az)
    M = T.mt_from_sdr(213.0, 47.0, -66.0, 1.0)
    mv = T.voigt_from_matrix(M)
    fp1, fsv1, fsh1 = RAD.radiation_mt(M, toa, az)
    worst = max(float(np.max(np.abs(Cp @ mv - fp1))),
                float(np.max(np.abs(Csv @ mv - fsv1))),
                float(np.max(np.abs(Csh @ mv - fsh1))))
    check("radiation_matrix reproduces radiation_mt", worst < 1e-13,
          f"max |dF| = {worst:.2e}")
    # It must be exactly linear in the tensor, which is the property the whole
    # grid search relies on.
    M2 = T.mt_from_sdr(10.0, 80.0, 20.0, 3.0)
    mv2 = T.voigt_from_matrix(M2)
    lin = float(np.max(np.abs(Cp @ (mv + mv2) - (Cp @ mv + Cp @ mv2))))
    check("  and is exactly linear in the moment tensor", lin < 1e-13)


def test_clean_recovery():
    """Noise-free polarities from a dense network must recover the truth."""
    for truth in [(210.0, 55.0, -80.0), (0.0, 90.0, 0.0), (137.0, 32.0, 96.0)]:
        oset, origin, stations, model, geo = _synthetic(truth, n_sta=20)
        cfg = SR.SearchConfig(d_strike_deg=5, d_dip_deg=5, d_rake_deg=5,
                              use_amplitude_ratios=False, n_ensemble=1,
                              refine=True)
        sol = SR.solve_focal_mechanism(oset, [geo], cfg)
        k = T.kagan_angle(truth, sol.plane1.as_tuple())
        check(f"clean recovery of {truth}", k < 12.0,
              f"Kagan {k:.2f} deg, got "
              f"{sol.plane1.strike:.0f}/{sol.plane1.dip:.0f}/{sol.plane1.rake:.0f}, "
              f"{sol.n_polarity_misfits:.0f} misfits")
        check("  no polarity is misfitted", sol.n_polarity_misfits == 0,
              f"{sol.n_polarity_misfits:.0f}")


def test_ensemble_recovery_and_uncertainty():
    truth = (210.0, 55.0, -80.0)
    oset, origin, stations, model, _geo = _synthetic(truth, n_sta=18)
    ens = G.takeoff_ensemble(origin, stations, model, n_models=15, phases=("P",))
    cfg = SR.SearchConfig(use_amplitude_ratios=False)
    sol = SR.solve_focal_mechanism(oset, ens, cfg)
    k = T.kagan_angle(truth, sol.plane1.as_tuple())
    check("ensemble search recovers the truth", k < 15.0, f"Kagan {k:.2f} deg")
    check("  and reports a finite, non-zero uncertainty",
          0.5 < sol.rms_plane1_deg < 60.0,
          f"RMS {sol.rms_plane1_deg:.1f} / {sol.rms_plane2_deg:.1f} deg")
    check("  with a quality grade assigned", sol.quality in "ABCD",
          f"{sol.quality}: {sol.quality_reason}")
    check("  and the truth inside the acceptable ensemble",
          min(T.kagan_angle(truth, m) for m in sol.ensemble) < 12.0,
          f"closest member {min(T.kagan_angle(truth, m) for m in sol.ensemble):.1f} deg")
    check("  STDR is reported and sensible", 0.0 <= sol.stdr <= 1.0,
          f"STDR {sol.stdr:.3f}")


def test_noisy_polarities():
    """One flipped polarity in twenty must not move the answer much."""
    truth = (210.0, 55.0, -80.0)
    oset, origin, stations, model, geo = _synthetic(truth, n_sta=20,
                                                    flip_fraction=0.05, seed=5)
    cfg = SR.SearchConfig(use_amplitude_ratios=False, n_ensemble=1)
    sol = SR.solve_focal_mechanism(oset, [geo], cfg)
    k = T.kagan_angle(truth, sol.plane1.as_tuple())
    check("one bad polarity in twenty: still recovered", k < 20.0,
          f"Kagan {k:.2f} deg, {sol.n_polarity_misfits:.0f} misfits")
    bad = [r for r in sol.station_table if r["kind"] == "polarity" and not r["agrees"]]
    check("  and the offending station is named", len(bad) >= 1,
          ", ".join(r["station"] for r in bad))


def test_amplitude_ratios_help():
    """Ratios must sharpen a network too sparse for polarities alone."""
    truth = (210.0, 55.0, -80.0)
    oset_p, origin, stations, model, geo = _synthetic(truth, n_sta=6, seed=23)
    cfg_p = SR.SearchConfig(use_amplitude_ratios=False, n_ensemble=1,
                            min_polarities=4, refine=False)
    sol_p = SR.solve_focal_mechanism(oset_p, [geo], cfg_p)

    oset_r, *_ = _synthetic(truth, n_sta=6, seed=23, with_ratios=True,
                            ratio_noise=0.0)
    cfg_r = SR.SearchConfig(use_amplitude_ratios=True, n_ensemble=1,
                            min_polarities=4, refine=False)
    sol_r = SR.solve_focal_mechanism(oset_r, [geo], cfg_r)

    n_p = len(sol_p.ensemble)
    n_r = len(sol_r.ensemble)
    check("amplitude ratios shrink the acceptable set", n_r < n_p,
          f"{n_p} -> {n_r} acceptable orientations")
    k_p = T.kagan_angle(truth, sol_p.plane1.as_tuple())
    k_r = T.kagan_angle(truth, sol_r.plane1.as_tuple())
    check("  and improve (or keep) the answer on a 6-station network",
          k_r <= k_p + 2.0, f"Kagan {k_p:.1f} deg -> {k_r:.1f} deg")
    check("  the ratio misfit of the preferred solution is small",
          sol_r.misfit_ratio < 0.25, f"{sol_r.misfit_ratio:.4f} log units")


def test_ratio_noise_tolerance():
    truth = (137.0, 32.0, 96.0)
    oset, origin, stations, model, geo = _synthetic(
        truth, n_sta=10, seed=31, with_ratios=True, ratio_noise=0.2)
    cfg = SR.SearchConfig(use_amplitude_ratios=True, n_ensemble=1,
                          ratio_tolerance_log10=0.15, refine=False)
    sol = SR.solve_focal_mechanism(oset, [geo], cfg)
    k = T.kagan_angle(truth, sol.plane1.as_tuple())
    check("0.2 log-unit ratio noise is tolerated", k < 25.0,
          f"Kagan {k:.2f} deg")


def test_mechanism_average():
    m = (210.0, 55.0, -80.0)
    avg, st = SR.mechanism_average([m] * 7)
    check("the average of identical mechanisms is that mechanism",
          T.kagan_angle(avg, m) < 1e-6, f"Kagan {T.kagan_angle(avg, m):.2e} deg")
    check("  with zero spread", st["rms_plane1_deg"] < 1e-6)

    mixed = [m, T.aux_plane(*m), m, T.aux_plane(*m)]
    avg, st = SR.mechanism_average(mixed)
    check("the fault-plane ambiguity does not disturb the average",
          T.kagan_angle(avg, m) < 1e-6, f"Kagan {T.kagan_angle(avg, m):.2e} deg")

    jitter = [(210 + RNG.normal(0, 6), 55 + RNG.normal(0, 5),
               -80 + RNG.normal(0, 8)) for _ in range(400)]
    avg, st = SR.mechanism_average(jitter)
    check("a jittered cloud averages back to its centre",
          T.kagan_angle(avg, m) < 4.0, f"Kagan {T.kagan_angle(avg, m):.2f} deg")
    check("  and its RMS spread is of the size that was put in",
          4.0 < st["rms_plane1_deg"] < 16.0, f"{st['rms_plane1_deg']:.2f} deg")
    check("  and most of it lies within 30 deg",
          st["fraction_within_30deg"] > 0.95,
          f"{100 * st['fraction_within_30deg']:.1f} %")


def test_uniform_grid_prior():
    """The grid must be uniform in solid angle, not in dip angle."""
    S, D, R = SR.orientation_grid(10, 10, 10)
    cosd = np.cos(np.radians(D))
    hist, _ = np.histogram(cosd, bins=9, range=(0, 1))
    check("dip samples are uniform in cos(dip)",
          hist.std() / hist.mean() < 1e-9,
          f"relative spread {hist.std() / max(hist.mean(), 1e-9):.2e}")
    check("the grid covers strike and rake completely",
          S.min() < 1e-9 and abs(S.max() - 350.0) < 1e-9
          and abs(R.min() + 180.0) < 1e-9 and abs(R.max() - 170.0) < 1e-9,
          f"{len(S)} orientations, strike {S.min():.0f}..{S.max():.0f}, "
          f"rake {R.min():.0f}..{R.max():.0f}")
    # Uniform-in-solid-angle sampling reaches only to acos(1 - 1/(2 n_dip));
    # the refinement pass is what resolves shallower dips.
    nd = 9
    check("  and reaches the dip limit the solid-angle measure implies",
          abs(D.max() - math.degrees(math.acos(0.5 / nd))) < 1e-9
          and abs(D.min() - math.degrees(math.acos(1 - 0.5 / nd))) < 1e-9,
          f"dip {D.min():.2f} .. {D.max():.2f} deg")


def test_secondary_solution_detected():
    """A data set that admits two mechanisms must say so."""
    truth = (210.0, 55.0, -80.0)
    # Four stations only, all in one quadrant: badly under-determined.
    oset, origin, stations, model, geo = _synthetic(truth, n_sta=4, seed=77,
                                                    radius_km=20.0)
    cfg = SR.SearchConfig(use_amplitude_ratios=False, n_ensemble=1,
                          min_polarities=3, refine=False)
    sol = SR.solve_focal_mechanism(oset, [geo], cfg)
    check("an under-determined data set is graded D (or flagged)",
          sol.quality in ("C", "D") or sol.secondary is not None,
          f"quality {sol.quality}, RMS {sol.rms_plane1_deg:.0f} deg, "
          f"{len(sol.ensemble)} acceptable")
    check("  and the warning says why", bool(sol.warnings) or sol.quality != "A",
          "; ".join(sol.warnings)[:110])


def test_poor_coverage_is_reported():
    """A ring-shaped focal-sphere sampling must produce a large uncertainty.

    Every station at a similar, large distance means every ray leaves the
    source at a similar take-off angle, so the data constrain only one annulus
    of the focal sphere.  The mechanism is then genuinely unresolved, and the
    module has to say so rather than report a tidy wrong answer.
    """
    truth = (210.0, 55.0, -80.0)
    model = default_model()
    eng = Layered1DEngine(model, depth_min_km=-3.0, depth_max_km=80.0)
    lat0, lon0 = 28.0, 34.5
    stations = {}
    for k in range(20):                      # all at 30-35 km, one annulus
        az = 360.0 * k / 20 + 3.0
        d = 30.0 + 5.0 * ((k % 3) / 3.0)
        stations[f"R{k:02d}"] = Station(
            code=f"R{k:02d}", network="XX",
            latitude=lat0 + d * math.cos(math.radians(az)) / 111.195,
            longitude=lon0 + d * math.sin(math.radians(az))
            / (111.195 * math.cos(math.radians(lat0))), elevation_m=0.0)
    origin = _O(lat0, lon0, 8.0, np.diag([0.4 ** 2, 0.4 ** 2, 1.0 ** 2]))
    geo = G.compute_ray_geometry(origin, stations, eng, model)
    M = T.mt_from_sdr(*truth, m0=1.0)
    oset = OBS.ObservationSet(event_id="ring")
    for code in sorted(stations):
        ray = geo.get(code, "P")
        fp, _, _ = RAD.radiation_mt(M, ray.takeoff_deg, ray.azimuth_deg)
        oset.polarities.append(OBS.PolarityObservation(
            station=code, polarity=1 if float(fp) > 0 else -1, weight=1.0))
    OBS.attach_geometry(oset, geo)
    lo, hi = oset.takeoff_range()
    ens = G.takeoff_ensemble(origin, stations, model, n_models=10, phases=("P",))
    sol = SR.solve_focal_mechanism(
        oset, ens, SR.SearchConfig(use_amplitude_ratios=False))
    err = T.kagan_angle(truth, sol.plane1.as_tuple())
    check("a one-annulus network is recognised as poorly resolved",
          sol.rms_plane1_deg > 12.0 or sol.quality in ("C", "D"),
          f"take-off {lo:.0f}-{hi:.0f} deg, error {err:.0f} deg, "
          f"reported RMS {sol.rms_plane1_deg:.0f} deg, quality {sol.quality}")
    check("  the reported uncertainty is not wildly smaller than the error",
          err <= 3.0 * max(sol.rms_plane1_deg, 5.0),
          f"error {err:.0f} deg vs RMS {sol.rms_plane1_deg:.0f} deg")


def test_uncertainty_calibration():
    """Over many random events the reported uncertainty must track the error.

    This is the check that matters most for a published solution: an
    uncertainty that is systematically too small is worse than no uncertainty
    at all.  Thirty random mechanisms are recovered from thirty random
    networks with a 5 % polarity error rate; the median true error is compared
    with the median reported fault-plane RMS.
    """
    rng = np.random.default_rng(1234)
    errs, rmss = [], []
    for trial in range(30):
        truth = (float(rng.uniform(0, 360)),
                 float(np.degrees(np.arccos(rng.uniform(0.05, 0.95)))),
                 float(rng.uniform(-180, 180)))
        n = int(rng.integers(8, 20))
        oset, origin, stations, model, geo = _synthetic(
            truth, n_sta=n, flip_fraction=0.05, seed=1000 + trial)
        ens = G.takeoff_ensemble(origin, stations, model, n_models=8,
                                 phases=("P",), seed=500 + trial)
        sol = SR.solve_focal_mechanism(
            oset, ens, SR.SearchConfig(use_amplitude_ratios=False, refine=False))
        errs.append(T.kagan_angle(truth, sol.plane1.as_tuple()))
        rmss.append(max(sol.rms_plane1_deg, sol.rms_plane2_deg))
    errs = np.asarray(errs)
    rmss = np.asarray(rmss)
    check("median recovery error over 30 random events is small",
          float(np.median(errs)) < 20.0,
          f"median {np.median(errs):.1f} deg, 90th pct {np.percentile(errs, 90):.1f} deg")
    ratio = float(np.median(errs) / max(np.median(rmss), 1e-6))
    check("  the reported uncertainty is neither optimistic nor absurd",
          0.3 < ratio < 2.5,
          f"median error {np.median(errs):.1f} deg / median RMS "
          f"{np.median(rmss):.1f} deg = {ratio:.2f}")
    check("  and the error correlates with the reported uncertainty",
          float(np.corrcoef(errs, rmss)[0, 1]) > 0.2,
          f"r = {float(np.corrcoef(errs, rmss)[0, 1]):.2f}")


def test_serialisation():
    truth = (210.0, 55.0, -80.0)
    oset, origin, stations, model, geo = _synthetic(truth, n_sta=12)
    sol = SR.solve_focal_mechanism(
        oset, [geo], SR.SearchConfig(use_amplitude_ratios=False, refine=False))
    import json
    d = sol.to_dict()
    s = json.dumps(d, default=float)
    check("the solution serialises to JSON", len(s) > 500, f"{len(s)} bytes")
    check("  and carries the station table",
          len(d["station_table"]) == sol.n_polarities)


if __name__ == "__main__":
    print("modules.focmec.search -- validation\n" + "=" * 70)
    for fn in [test_vectorised_tensor, test_radiation_matrix,
               test_clean_recovery, test_ensemble_recovery_and_uncertainty,
               test_noisy_polarities, test_amplitude_ratios_help,
               test_ratio_noise_tolerance, test_mechanism_average,
               test_uniform_grid_prior, test_secondary_solution_detected,
               test_poor_coverage_is_reported, test_uncertainty_calibration,
               test_serialisation]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
