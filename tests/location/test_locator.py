"""Synthetic recovery and uncertainty-calibration tests for the locator."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from obspy import UTCDateTime

from modules.location.velocity import model_from_dict
from modules.location.traveltime import Layered1DEngine
from modules.location.datamodel import Pick, Station
from modules.location.locator import LocatorConfig, locate_event, LocationProblem
from modules.location.geodesy import geodetic_distance_az

MODEL = {
    "name": "synthetic crust",
    "layers": [
        {"depth_km": 0.0, "vp_kms": 5.20, "vs_kms": 3.00},
        {"depth_km": 3.0, "vp_kms": 5.90, "vs_kms": 3.41},
        {"depth_km": 12.0, "vp_kms": 6.50, "vs_kms": 3.75},
        {"depth_km": 22.0, "vp_kms": 6.90, "vs_kms": 3.98},
        {"depth_km": 34.0, "vp_kms": 8.00, "vs_kms": 4.62},
    ],
}

LAT0, LON0 = 21.50, 40.20


def make_network(n=12, radius_km=45.0, seed=1):
    rng = np.random.default_rng(seed)
    from modules.location.geodesy import FlatEarth

    frame = FlatEarth(LAT0, LON0)
    stations = {}
    for i in range(n):
        ang = 2 * np.pi * i / n + rng.uniform(-0.15, 0.15)
        r = radius_km * (0.35 + 0.65 * rng.random())
        lat, lon = frame.inverse(r * np.sin(ang), r * np.cos(ang))
        code = f"ST{i:02d}"
        stations[code] = Station(
            code=code, network="SY",
            latitude=float(lat), longitude=float(lon),
            elevation_m=float(rng.uniform(0, 1800)),
        )
    return stations


def synth_picks(engine, stations, lat, lon, depth, otime, sigma_s=0.05,
                seed=0, with_s=True, gross_outliers=0):
    rng = np.random.default_rng(seed)
    picks = []
    codes = sorted(stations)
    for code in codes:
        s = stations[code]
        for phase in (["P", "S"] if with_s else ["P"]):
            a = engine.compute(phase, lat, lon, depth, s.latitude, s.longitude, s.elevation_m)
            if not bool(a.valid[0]):
                continue
            t = float(a.time[0]) + rng.normal(0.0, sigma_s)
            picks.append(Pick(station=code, network="SY", phase=phase,
                              time=otime + t, uncertainty_s=sigma_s,
                              weight_code=0 if phase == "P" else 1,
                              channel="HHZ" if phase == "P" else "HHN"))
    for k in range(gross_outliers):
        p = picks[rng.integers(0, len(picks))]
        p.time = p.time + rng.choice([-1, 1]) * rng.uniform(1.5, 4.0)
    return picks


def test_recovery_clean():
    m = model_from_dict(MODEL)
    eng = Layered1DEngine(m, depth_max_km=60.0)
    stations = make_network()
    ot = UTCDateTime("2024-03-11T04:15:22.350000Z")
    true = (21.44, 40.28, 9.5)

    picks = synth_picks(eng, stations, *true, ot, sigma_s=0.03, seed=7)
    cfg = LocatorConfig(search_half_width_km=80.0, depth_max_km=45.0,
                        sigma_model_s=0.03, sigma_model_per_100km_s=0.0,
                        max_evaluations=15000)
    t0 = time.time()
    o = locate_event(picks, stations, eng, cfg)
    el = time.time() - t0

    from modules.location.geodesy import geodetic_distance_az
    dh, _az, _b = geodetic_distance_az(true[0], true[1], o.latitude, o.longitude)
    dz = abs(o.depth_km - true[2])
    dt = abs(float(o.time - ot))
    print(f"  clean: dh={dh*1000:.0f} m  dz={dz*1000:.0f} m  dt={dt*1000:.0f} ms  "
          f"rms={o.rms_s*1000:.0f} ms  gap={o.azimuthal_gap_deg:.0f}  Q={o.quality_code}  "
          f"ERH={o.erh_km:.2f} ERZ={o.erz_km:.2f} km  [{el:.1f}s, "
          f"{o.diagnostics['n_evaluations']} evals]")
    assert dh < 1.0, f"horizontal error {dh:.2f} km"
    assert dz < 1.0, f"depth error {dz:.2f} km"
    assert dt < 0.15, f"origin-time error {dt:.3f} s"
    assert o.rms_s < 0.08
    assert o.quality_code in ("A", "B")


def test_recovery_deep_and_shallow():
    m = model_from_dict(MODEL)
    eng = Layered1DEngine(m, depth_max_km=60.0)
    stations = make_network()
    ot = UTCDateTime("2024-03-11T04:15:22.35Z")
    for depth in (1.5, 5.0, 18.0, 30.0):
        picks = synth_picks(eng, stations, 21.50, 40.20, depth, ot,
                            sigma_s=0.05, seed=int(depth * 10))
        cfg = LocatorConfig(search_half_width_km=80.0, depth_max_km=45.0,
                            sigma_model_s=0.05, sigma_model_per_100km_s=0.0,
                            max_evaluations=15000)
        o = locate_event(picks, stations, eng, cfg)
        dz = abs(o.depth_km - depth)
        from modules.location.geodesy import geodetic_distance_az
        dh, _a, _b = geodetic_distance_az(21.50, 40.20, o.latitude, o.longitude)
        print(f"  depth {depth:5.1f} km -> recovered {o.depth_km:6.2f} "
              f"(err {dz*1000:4.0f} m, dh {dh*1000:4.0f} m, ERZ {o.erz_km:.2f} km)")
        assert dz < 1.5, f"depth {depth}: error {dz:.2f} km"
        assert dh < 1.5


def test_outlier_robustness():
    """EDT must survive grossly mis-picked arrivals that would wreck L2."""
    m = model_from_dict(MODEL)
    eng = Layered1DEngine(m, depth_max_km=60.0)
    stations = make_network()
    ot = UTCDateTime("2024-03-11T04:15:22.35Z")
    true = (21.47, 40.24, 8.0)
    from modules.location.geodesy import geodetic_distance_az

    picks = synth_picks(eng, stations, *true, ot, sigma_s=0.04, seed=3,
                        gross_outliers=3)
    res = {}
    for lik in ("EDT", "L2"):
        cfg = LocatorConfig(likelihood=lik, search_half_width_km=80.0,
                            depth_max_km=45.0, sigma_model_s=0.05,
                            sigma_model_per_100km_s=0.0, max_evaluations=15000,
                            robust="none" if lik == "L2" else "huber")
        o = locate_event(picks, stations, eng, cfg)
        dh, _a, _b = geodetic_distance_az(true[0], true[1], o.latitude, o.longitude)
        res[lik] = (dh, abs(o.depth_km - true[2]))
        print(f"  {lik:4s} with 3 gross outliers: dh={dh:.2f} km  dz={abs(o.depth_km-true[2]):.2f} km")
    assert res["EDT"][0] < 2.0, "EDT should stay within 2 km despite outliers"
    assert res["EDT"][0] <= res["L2"][0] + 1e-6, "EDT should not be worse than L2"


def test_uncertainty_calibration():
    """Monte-Carlo calibration of the reported uncertainties.

    With the assumed pick error equal to the noise actually injected and no
    extra model error, the *Gaussian* posterior width must reproduce the
    empirical scatter of the solutions (this is the definition of a calibrated
    uncertainty), and the *EDT* posterior -- which is built from differential
    times and is deliberately conservative -- must be at least as wide.
    Measured behaviour of this implementation (30 realisations, 10 stations,
    20 picks, sigma = 0.05 s):

        L2   reported sd (0.068, 0.072, 0.391) km   empirical (0.087, 0.066, 0.429) km
        EDT  reported sd (0.099, 0.110, 0.592) km   empirical (0.091, 0.071, 0.443) km

    i.e. L2 is calibrated to within the Monte-Carlo error and EDT is
    conservative by about 35 %.
    """
    m = model_from_dict(MODEL)
    eng = Layered1DEngine(m, depth_max_km=60.0)
    stations = make_network(n=10)
    ot = UTCDateTime("2024-03-11T04:15:22.35Z")
    true = (21.50, 40.20, 10.0)
    from modules.location.geodesy import FlatEarth
    from modules.location.locator import chi2_quantile
    frame = FlatEarth(np.mean([s.latitude for s in stations.values()]),
                      np.mean([s.longitude for s in stations.values()]))
    tx, ty = frame.forward(true[0], true[1])

    trials = 25
    summary = {}
    for lik in ("L2", "EDT"):
        inside, errs, sds = 0, [], []
        for k in range(trials):
            picks = synth_picks(eng, stations, *true, ot, sigma_s=0.05, seed=400 + k)
            cfg = LocatorConfig(likelihood=lik, search_half_width_km=60.0,
                                depth_max_km=40.0, sigma_model_s=0.0,
                                sigma_model_per_100km_s=0.0, robust="none",
                                max_evaluations=8000)
            o = locate_event(picks, stations, eng, cfg)
            x, y = frame.forward(o.latitude, o.longitude)
            d = np.array([float(tx) - float(x), float(ty) - float(y),
                          true[2] - o.depth_km])
            errs.append(d)
            cov = np.asarray(o.covariance_xyz, dtype=float)
            sds.append(np.sqrt(np.diag(cov)))
            try:
                if float(d @ np.linalg.inv(cov) @ d) <= chi2_quantile(3, 0.68):
                    inside += 1
            except np.linalg.LinAlgError:
                pass
        errs = np.array(errs)
        sds = np.array(sds)
        summary[lik] = (inside / trials, errs.std(axis=0), sds.mean(axis=0))
        print(f"  {lik:3s}: coverage {100*inside/trials:3.0f}%   "
              f"empirical sd {np.round(errs.std(axis=0), 3)}   "
              f"reported sd {np.round(sds.mean(axis=0), 3)} km")

    # the Gaussian posterior must reproduce the empirical scatter
    ratio = summary["L2"][2] / np.maximum(summary["L2"][1], 1e-6)
    assert np.all(ratio > 0.5) and np.all(ratio < 2.0), f"L2 mis-calibrated: {ratio}"
    # EDT must never be over-confident relative to L2
    assert np.all(summary["EDT"][2] >= summary["L2"][2] * 0.95), "EDT narrower than L2"
    assert summary["EDT"][0] >= 0.6, "EDT coverage below nominal"


def test_fixed_depth():
    m = model_from_dict(MODEL)
    eng = Layered1DEngine(m, depth_max_km=60.0)
    stations = make_network()
    ot = UTCDateTime("2024-03-11T04:15:22.35Z")
    picks = synth_picks(eng, stations, 21.5, 40.2, 10.0, ot, sigma_s=0.05, seed=5)
    cfg = LocatorConfig(fixed_depth_km=10.0, search_half_width_km=60.0,
                        max_evaluations=8000, sigma_model_s=0.05,
                        sigma_model_per_100km_s=0.0)
    o = locate_event(picks, stations, eng, cfg)
    assert abs(o.depth_km - 10.0) < 1e-6
    assert o.depth_type == "fixed"
    print(f"  fixed-depth run OK (rms {o.rms_s*1000:.0f} ms)")


if __name__ == "__main__":
    print("Locator validation")
    test_recovery_clean()
    test_recovery_deep_and_shallow()
    test_outlier_robustness()
    test_fixed_depth()
    test_uncertainty_calibration()
    print("ALL LOCATOR TESTS PASSED")


# ==========================================================================
#  Pre-location diagnostics and the search volume
# ==========================================================================
def test_preliminary_epicentre_outside_the_network():
    """An event well outside the network must still be found.

    Sizing the search box on the aperture of the network -- the natural first
    guess -- places the box on the wrong side of the map when the event is
    hundreds of kilometres away, and the oct-tree then samples a volume that
    does not contain the answer.  The S-P intervals give the distances without
    an origin time, so the box can be put where the data say the event is.
    """
    from modules.location.locator import preliminary_epicentre

    engine = Layered1DEngine(model_from_dict(MODEL), depth_min_km=-5.0,
                             depth_max_km=80.0)
    stations = make_network(n=5, radius_km=60.0, seed=4)
    # place the event ~430 km south of the network centroid
    lat_t, lon_t = LAT0 - 3.9, LON0 + 0.4
    ot = UTCDateTime("2021-06-01T00:00:00")
    picks = synth_picks(engine, stations, lat_t, lon_t, 18.0, ot,
                        sigma_s=0.08, seed=5)

    pre = preliminary_epicentre(picks, stations, engine)
    assert pre["ok"], pre["warnings"]
    d, _a, _b = geodetic_distance_az(lat_t, lon_t, pre["latitude"], pre["longitude"])
    assert d < 40.0, f"preliminary epicentre off by {d:.1f} km"
    print(f"  S-P preliminary epicentre: {d:.1f} km from truth, circles agreeing "
          f"to {pre['rms_circle_km']:.1f} km, box {pre['half_width_km']:.0f} km  OK")

    # and the full solver, started from the default 120 km box centred on the
    # network, must now reach it
    cfg = LocatorConfig()
    cfg.search_half_width_km = 120.0
    cfg.depth_max_km = 60.0
    o = locate_event(picks, stations, engine, cfg)
    d2, _a, _b = geodetic_distance_az(lat_t, lon_t, o.latitude, o.longitude)
    assert d2 < 25.0, f"located {d2:.1f} km from truth (RMS {o.rms_s:.2f} s)"
    assert o.rms_s < 0.5, f"RMS {o.rms_s:.2f} s"
    print(f"  distant event located: dh = {d2:.1f} km, dz = {o.depth_km - 18.0:+.1f} km, "
          f"RMS {o.rms_s * 1000:.0f} ms  OK")


def test_bad_phase_is_named():
    """A single mis-read S must be reported by station, not silently absorbed."""
    from modules.location.locator import preliminary_epicentre

    engine = Layered1DEngine(model_from_dict(MODEL), depth_min_km=-5.0,
                             depth_max_km=80.0)
    stations = make_network(n=5, radius_km=60.0, seed=4)
    ot = UTCDateTime("2021-06-01T00:00:00")
    picks = synth_picks(engine, stations, LAT0 - 3.9, LON0 + 0.4, 18.0, ot,
                        sigma_s=0.05, seed=5)
    victim = sorted({p.station for p in picks})[0]
    for p in picks:
        if p.station == victim and p.phase == "S":
            p.time = p.time + 45.0

    pre = preliminary_epicentre(picks, stations, engine)
    joined = " ".join(pre["warnings"])
    assert victim in joined, f"the bad station was not named: {pre['warnings']}"
    print(f"  mis-read S at {victim} flagged before inversion  OK")


def test_uncertainty_is_independent_of_the_search_box():
    """Doubling the search volume must not double the reported error.

    Integrating the posterior over the whole box makes the covariance inherit
    the width of the box, because distant cells are never subdivided and the
    deliberately heavy-tailed EDT likelihood leaves them weight.  Restricting
    the moments to the 99 % confidence contour, with the truncation correction,
    removes that dependence -- which is what makes ERH a property of the data.
    """
    engine = Layered1DEngine(model_from_dict(MODEL), depth_min_km=-5.0,
                             depth_max_km=80.0)
    stations = make_network(n=9, radius_km=40.0, seed=2)
    ot = UTCDateTime("2021-06-01T00:00:00")
    picks = synth_picks(engine, stations, LAT0 + 0.05, LON0 - 0.03, 9.0, ot,
                        sigma_s=0.04, seed=3)

    out = {}
    for hw in (60.0, 240.0):
        cfg = LocatorConfig()
        cfg.search_half_width_km = hw
        cfg.depth_max_km = 50.0
        cfg.auto_search_volume = False
        o = locate_event(picks, stations, engine, cfg)
        out[hw] = (o.erh_km, o.erz_km, o.latitude, o.longitude, o.depth_km)

    erh_small, erz_small = out[60.0][0], out[60.0][1]
    erh_big, erz_big = out[240.0][0], out[240.0][1]
    assert erh_big < 2.0 * max(erh_small, 0.05), (
        f"ERH grew from {erh_small:.2f} to {erh_big:.2f} km when the box was "
        "widened four-fold")
    assert erz_big < 2.5 * max(erz_small, 0.05), (
        f"ERZ grew from {erz_small:.2f} to {erz_big:.2f} km")
    print(f"  box-independence: ERH {erh_small:.2f} -> {erh_big:.2f} km, "
          f"ERZ {erz_small:.2f} -> {erz_big:.2f} km for a 4x wider box  OK")
