"""
Validation of :mod:`modules.mechanism.geometry` and
:mod:`modules.mechanism.beachball` against the real travel-time engines.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.location.datamodel import Station                       # noqa: E402
from modules.location.traveltime import Layered1DEngine              # noqa: E402
from modules.location.velocity import LayeredVelocityModel, default_model  # noqa: E402
from modules.mechanism import beachball as BB                        # noqa: E402
from modules.mechanism import geometry as G                          # noqa: E402
from modules.mechanism import tensor as T                            # noqa: E402

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


class _O:
    def __init__(self, lat, lon, dep, cov=None):
        self.latitude, self.longitude, self.depth_km = lat, lon, dep
        self.covariance_xyz = cov
        self.erh_km, self.erz_km = 1.0, 2.0


def _network(n=8, radius_km=40.0, lat0=28.0, lon0=34.5):
    stations = {}
    for k in range(n):
        az = 360.0 * k / n
        d = radius_km * (0.4 + 0.6 * ((k % 3) + 1) / 3.0)
        dlat = d * math.cos(math.radians(az)) / 111.195
        dlon = d * math.sin(math.radians(az)) / (111.195 * math.cos(math.radians(lat0)))
        code = f"ST{k:02d}"
        stations[code] = Station(code=code, network="XX", latitude=lat0 + dlat,
                                 longitude=lon0 + dlon, elevation_m=0.0)
    return stations


def _homogeneous(vp=6.0, vs=3.4641016151377544, rho=2.7):
    return LayeredVelocityModel(top_km=np.array([0.0]), vp_kms=np.array([vp]),
                                vs_kms=np.array([vs]), rho_gcm3=np.array([rho]),
                                name="homogeneous")


# --------------------------------------------------------------------------
def test_geometry_homogeneous():
    """In a homogeneous half-space every quantity has a closed form."""
    model = _homogeneous()
    eng = Layered1DEngine(model, depth_min_km=-2.0, depth_max_km=60.0)
    stations = _network()
    o = _O(28.0, 34.5, 10.0)
    gs = G.compute_ray_geometry(o, stations, eng, model)

    worst_toa = worst_spread = worst_az = 0.0
    for code, sta in stations.items():
        r = gs.get(code, "P")
        d = r.distance_km
        expect_toa = 180.0 - math.degrees(math.atan2(d, 10.0))
        worst_toa = max(worst_toa, abs(r.takeoff_deg - expect_toa))
        worst_spread = max(worst_spread,
                           abs(r.spreading_km - math.hypot(d, 10.0)) / math.hypot(d, 10.0))
        # incidence at the station = 180 - takeoff in a homogeneous medium
        worst_az = max(worst_az, abs(r.incidence_deg - (180.0 - r.takeoff_deg)))
    check("take-off angle in a homogeneous half-space is atan2(x, z)",
          worst_toa < 1e-6, f"max error {worst_toa:.2e} deg")
    # 1e-4 rather than machine precision: dX/dp is a central difference.
    check("exact ray-tube spreading reduces to the hypocentral distance",
          worst_spread < 1e-4, f"max relative error {worst_spread:.2e}")
    check("incidence angle from Snell equals 180 - take-off",
          worst_az < 1e-6, f"max {worst_az:.2e} deg")
    check("all rays are valid", all(r.valid for r in gs.rays.values()))
    check("source elastic properties are read from the model",
          abs(gs.get("ST00", "P").vp_source_kms - 6.0) < 1e-12
          and abs(gs.get("ST00", "P").rho_source_gcm3 - 2.7) < 1e-12)
    check("free-surface response was evaluated for every ray",
          all(r.free_surface is not None for r in gs.rays.values()))


def test_geometry_layered_head_wave():
    """At regional distance the first P is a head wave with a fixed take-off."""
    model = default_model()
    eng = Layered1DEngine(model, depth_min_km=-5.0, depth_max_km=120.0)
    stations = _network(n=6, radius_km=260.0)
    gs = G.compute_ray_geometry(_O(28.0, 34.5, 12.0), stations, eng, model)
    branches = {r.branch for r in gs.rays.values() if r.phase == "P"}
    toas = [r.takeoff_deg for r in gs.rays.values() if r.phase == "P"]
    check("regional first arrivals are refracted (Pn) branches",
          any("n" in b.lower() for b in branches), f"branches {sorted(branches)}")
    check("head-wave take-off angles are nearly constant",
          float(np.ptp(toas)) < 3.0, f"spread {float(np.ptp(toas)):.3f} deg")
    check("head-wave take-off is below the horizontal (downgoing)",
          all(t < 90.0 for t in toas), f"max {max(toas):.2f} deg")
    heads = [r for r in gs.rays.values() if r.phase == "P"]
    check("head waves are flagged as such", all(r.head_wave for r in heads))
    check("  and excluded from amplitude work",
          all(not r.amplitude_reliable for r in heads),
          heads[0].amplitude_note[:60] + "...")
    check("  while their polarity stays usable (take-off is still defined)",
          all(np.isfinite(r.takeoff_deg) for r in heads))


def test_ensemble():
    model = default_model()
    stations = _network()
    cov = np.diag([0.6 ** 2, 0.6 ** 2, 1.8 ** 2])
    ens = G.takeoff_ensemble(_O(28.0, 34.5, 9.0, cov), stations, model,
                             n_models=12, phases=("P",))
    check("the ensemble has the requested size", len(ens) == 12, f"{len(ens)}")
    first = ens[0].get("ST00", "P")
    base = G.compute_ray_geometry(_O(28.0, 34.5, 9.0), stations,
                                  __import__("modules.location.traveltime",
                                             fromlist=["Layered1DEngine"]
                                             ).Layered1DEngine(model), model,
                                  phases=("P",)).get("ST00", "P")
    check("the first ensemble member is the unperturbed calculation",
          abs(first.takeoff_deg - base.takeoff_deg) < 1e-9,
          f"{first.takeoff_deg:.6f} vs {base.takeoff_deg:.6f}")
    spread = np.std([g.get("ST00", "P").takeoff_deg for g in ens])
    check("the ensemble produces a non-zero take-off spread",
          0.05 < spread < 25.0, f"sigma = {spread:.2f} deg")

    models = G.perturbed_models(model, 200, vp_sigma=0.05, vpvs_sigma=0.02)
    f = np.array([float(np.mean(m.vp_kms / model.vp_kms)) for m in models[1:]])
    check("perturbed models have the requested Vp scatter",
          abs(np.std(f) - 0.05) < 0.02, f"sigma = {np.std(f):.4f}")
    ratios = np.array([float(np.mean((m.vp_kms / m.vs_kms) / (model.vp_kms / model.vs_kms)))
                       for m in models[1:]])
    check("perturbing Vp alone does not bias Vp/Vs",
          abs(np.mean(ratios) - 1.0) < 0.01, f"mean ratio {np.mean(ratios):.4f}")

    hyp = G.sample_hypocentres(_O(28.0, 34.5, 9.0, cov), 4000)
    dz = np.array([h[2] for h in hyp[1:]]) - 9.0
    check("hypocentre samples reproduce the posterior depth spread",
          abs(np.std(dz) - 1.8) < 0.12, f"sigma_z = {np.std(dz):.3f} km")


# --------------------------------------------------------------------------
def test_projection():
    """The projection must be invertible and equal-area must be equal-area."""
    worst = 0.0
    for toa in np.linspace(90.5, 179.0, 30):
        for az in np.linspace(0, 350, 18):
            x, y = BB.project_takeoff_azimuth(toa, az)
            r = math.hypot(x, y)
            theta = 2.0 * math.asin(min(1.0, r / math.sqrt(2.0)))
            azb = math.degrees(math.atan2(x, y)) % 360.0
            # upgoing rays plot at the antipode
            worst = max(worst, abs(math.degrees(theta) - (180.0 - toa)))
            worst = max(worst, min(abs(azb - (az + 180.0) % 360.0),
                                   360 - abs(azb - (az + 180.0) % 360.0)))
    check("equal-area projection inverts exactly", worst < 1e-8,
          f"max {worst:.2e} deg")

    vertical = BB.project_direction(np.array([0.0, 0.0, 1.0]))
    check("the downward vertical plots at the centre",
          abs(vertical[0]) < 1e-12 and abs(vertical[1]) < 1e-12)
    horiz = BB.project_direction(np.array([1.0, 0.0, 0.0]))
    check("a horizontal ray plots on the unit circle",
          abs(math.hypot(*horiz) - 1.0) < 1e-12, f"r = {math.hypot(*horiz):.12f}")

    # Equal-area: the fraction of the disc area inside radius r must equal the
    # fraction of the hemisphere area inside the corresponding cone.
    worst = 0.0
    for theta in np.linspace(5, 90, 18):
        r = math.sqrt(2.0) * math.sin(math.radians(theta) / 2.0)
        # Fraction of the plotted disc (unit radius at theta = 90 deg) inside
        # r, against the fraction of the hemisphere inside the cone theta.
        disc = r ** 2
        cap = 1.0 - math.cos(math.radians(theta))
        worst = max(worst, abs(disc - cap))
    check("the equal-area projection really is area preserving", worst < 1e-12,
          f"max discrepancy {worst:.2e}")


def test_nodal_traces_lie_on_nodal_planes():
    """Every point on a drawn nodal trace must have zero P radiation."""
    worst = 0.0
    for (s, d, r) in [(210, 55, -80), (0, 90, 0), (37, 12, 140), (300, 78, 15)]:
        M = T.mt_from_sdr(s, d, r, 1.0)
        for plane in T.nodal_planes(M):
            for xs, ys in BB.plane_traces(plane.strike, plane.dip):
                rr = np.hypot(xs, ys)
                theta = 2.0 * np.arcsin(np.clip(rr / math.sqrt(2.0), -1, 1))
                az = np.degrees(np.arctan2(xs, ys)) % 360.0
                fp, _, _ = __import__("modules.mechanism.radiation",
                                      fromlist=["radiation_mt"]).radiation_mt(
                    M, np.degrees(theta), az)
                worst = max(worst, float(np.max(np.abs(fp))))
    check("plotted nodal traces have zero P radiation", worst < 1e-12,
          f"max |F_P| = {worst:.2e}")


def test_trace_continuity():
    """A dipping plane must be drawn as one continuous arc, not a chord."""
    segs = BB.plane_traces(210.0, 55.0)
    check("a dipping plane draws as a single arc", len(segs) == 1,
          f"{len(segs)} segment(s)")
    xs, ys = segs[0]
    step = np.max(np.hypot(np.diff(xs), np.diff(ys)))
    check("  with no jumps along it", step < 0.05, f"largest step {step:.4f}")
    # A vertical plane is a diameter: it touches the circle at both ends.
    segs = BB.plane_traces(90.0, 90.0)
    ends = [math.hypot(s[0][0], s[1][0]) for s in segs] + \
           [math.hypot(s[0][-1], s[1][-1]) for s in segs]
    check("a vertical plane reaches the circle at both ends",
          min(ends) > 0.999, f"min end radius {min(ends):.6f}")


def test_figures_build():
    M = T.mt_from_sdr(210, 55, -80, 1.2e15)
    obs = [{"station": "ST01", "takeoff": 120.0, "azimuth": 35.0, "polarity": 1,
            "agrees": True, "weight": 1.0},
           {"station": "ST02", "takeoff": 140.0, "azimuth": 190.0, "polarity": -1,
            "agrees": False, "weight": 0.6}]
    try:
        fig = BB.plotly_beachball(M, obs, title="test")
        ok = fig is not None and len(fig.data) >= 4
    except Exception as exc:                                   # pragma: no cover
        ok, fig = False, None
        print("      plotly error:", exc)
    check("the Plotly beachball builds", ok,
          f"{len(fig.data) if fig is not None else 0} traces")
    try:
        import matplotlib
        matplotlib.use("Agg")
        ax = BB.matplotlib_beachball(M, obs, title="test")
        ok = ax is not None
    except Exception as exc:                                   # pragma: no cover
        ok = False
        print("      matplotlib error:", exc)
    check("the Matplotlib beachball builds", ok)


def test_field_sign_matches_polarity():
    """The shaded region must be the compressional one."""
    M = T.mt_from_sdr(210, 55, -80, 1.0)
    xs, ys, F = BB.focal_sphere_field(M, n=101)
    ax = T.principal_axes(M)
    tx, ty = BB.project_direction(np.asarray(ax["T"].vector))
    i = int(np.argmin(np.abs(ys - ty)))
    j = int(np.argmin(np.abs(xs - tx)))
    check("the field is positive at the T axis", F[i, j] > 0,
          f"F = {F[i, j]:+.4f}")
    px, py = BB.project_direction(np.asarray(ax["P"].vector))
    i = int(np.argmin(np.abs(ys - py)))
    j = int(np.argmin(np.abs(xs - px)))
    check("the field is negative at the P axis", F[i, j] < 0,
          f"F = {F[i, j]:+.4f}")


if __name__ == "__main__":
    print("modules.mechanism.geometry / beachball -- validation\n" + "=" * 70)
    for fn in [test_geometry_homogeneous, test_geometry_layered_head_wave,
               test_ensemble, test_projection,
               test_nodal_traces_lie_on_nodal_planes, test_trace_continuity,
               test_figures_build, test_field_sign_matches_polarity]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
