"""Trial hypocentres at which the forward problem is undefined.

The solver must recognise such a hypocentre as undefined rather than settle
there.  The checks below are written so that they fail loudly rather than
merely produce a worse number.

Run with the rest of the suite, or on their own::

    python tests/location/test_undefined_hypocentres.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from obspy import UTCDateTime  # noqa: E402

from modules.location import (  # noqa: E402
    LocatorConfig, Pick, Station, build_engine, locate_event,
)
from modules.location.traveltime import EikonalGridEngine, TauPEngine  # noqa: E402
from modules.location.velocity import reference_model  # noqa: E402


# --------------------------------------------------------------------------
#  The real event: five stations, all within a 55 deg wedge, event 100 km
#  outside the network (Gulf of Aqaba, 2010-02-15), read by an analyst.
# --------------------------------------------------------------------------
T0 = UTCDateTime("2010-02-15T11:00:18")
STATIONS = {
    "RSHS": (28.2998, 34.7967, 500.0),
    "BDAS": (28.43451, 35.08977, 500.0),
    "JLOS": (28.7352, 35.4915, 500.0),
    "TBKS": (28.2292, 36.5504, 500.0),
    "HQLS": (29.3002, 35.0622, 500.0),
}
PICKS = [
    ("RSHS", "P", 17.67, 0.06, 0), ("RSHS", "S", 29.85, 0.30, 1),
    ("BDAS", "P", 21.02, 0.10, 0), ("BDAS", "S", 35.45, 0.50, 2),
    ("JLOS", "P", 27.13, 0.10, 0), ("JLOS", "S", 46.63, 0.40, 1),
    ("TBKS", "P", 32.45, 0.25, 1), ("TBKS", "S", 55.70, 1.00, 3),
    ("HQLS", "P", 33.35, 0.25, 1), ("HQLS", "S", 57.25, 0.40, 1),
]
#: Reference solution, agreed to ~1 km by all six engine/likelihood pairings.
REF_LAT, REF_LON, REF_DEP = 27.3764, 34.6514, 8.4


def _case():
    stations = {c: Station(code=c, network="SG", latitude=a, longitude=b,
                           elevation_m=e, source="table")
                for c, (a, b, e) in STATIONS.items()}
    picks = [Pick(station=s, phase=ph, time=T0 + t, uncertainty_s=sg,
                  weight_code=w, network="SG", author="test", method="manual")
             for s, ph, t, sg, w in PICKS]
    return picks, stations


def _check(origin, tag, tol_km=6.0, tol_dep_km=6.0, tol_erh_km=20.0):
    assert np.isfinite(origin.rms_s), f"{tag}: rms is not finite"
    assert origin.rms_s < 0.40, f"{tag}: rms {origin.rms_s:.3f} s is too large"
    assert origin.n_picks_used == len(PICKS), \
        f"{tag}: only {origin.n_picks_used}/{len(PICKS)} phases used"
    dlat = (origin.latitude - REF_LAT) * 111.2
    dlon = (origin.longitude - REF_LON) * 111.2 * np.cos(np.radians(REF_LAT))
    dh = float(np.hypot(dlat, dlon))
    assert dh < tol_km, f"{tag}: epicentre {dh:.1f} km from the reference"
    assert abs(origin.depth_km - REF_DEP) < tol_dep_km, \
        f"{tag}: depth {origin.depth_km:.2f} km vs reference {REF_DEP} km"
    assert origin.erh_km < tol_erh_km, \
        f"{tag}: ERH {origin.erh_km:.1f} km is implausible"
    assert origin.depth_km >= -3.0, f"{tag}: depth {origin.depth_km:.2f} km is above the search volume"
    return dh


# --------------------------------------------------------------------------
def test_taup_travel_times_are_defined_above_sea_level():
    """TauP returned NaN for any source above the datum.

    LocatorConfig.depth_min_km defaults to -3 km, so the top of the default
    search volume was a NaN region: the Gaussian likelihood scored an all-NaN
    point as a perfect fit (empty sum, log-likelihood exactly 0) and the Geiger
    step had no gradient to leave with.  The arrival is carried above the
    datum by its first-order term, so T(z) is finite, continuous and monotone
    across z = 0.
    """
    eng = build_engine("taup", reference_model("arabian_shield"))
    z = np.array([-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 2.0, 8.0])
    lat = np.full(z.shape, 27.37)
    lon = np.full(z.shape, 34.65)
    for ph in ("P", "S"):
        t = np.asarray(eng.compute(ph, lat, lon, z, 28.2998, 34.7967, 500.0,
                                   station_code="RSHS").time).ravel()
        assert np.all(np.isfinite(t)), f"{ph}: NaN travel time above the datum: {t}"
        # travel time must decrease with depth here, without a jump at z = 0
        assert np.all(np.diff(t) < 0), f"{ph}: T(z) is not monotone: {t}"
        i0 = int(np.argmin(np.abs(z)))
        jump = abs((t[i0] - t[i0 - 1]) - (t[i0 + 1] - t[i0]))
        assert jump < 5e-3, f"{ph}: {jump * 1e3:.1f} ms kink across the free surface"
    print("  TauP above the datum: finite, monotone, continuous  OK")


def test_all_nan_point_is_not_the_most_likely_point():
    """An unevaluable point must have log-likelihood -inf.  With an empty
    weighted sum over the picks the L2 value would otherwise be exactly 0, its
    attainable maximum."""
    from modules.location.locator import LocationProblem

    picks, stations = _case()
    eng = build_engine("1d", reference_model("arabian_shield"))
    for likelihood in ("L2", "EDT"):
        prob = LocationProblem(picks, stations, eng,
                               LocatorConfig(likelihood=likelihood))
        T = np.full((2, len(picks)), np.nan)
        T[1, :] = prob.predict(np.array([REF_LAT]), np.array([REF_LON]),
                               np.array([REF_DEP]))[0]
        ll, _theta, _pw = prob.log_likelihood(T)
        assert not np.isfinite(ll[0]) and ll[0] < 0, \
            f"{likelihood}: an all-NaN point scored {ll[0]!r}"
        assert ll[1] > ll[0], f"{likelihood}: the real hypocentre lost to an all-NaN point"
    print("  all-NaN trial point rejected by both likelihoods  OK")


def test_l2_taup_with_the_default_search_volume():
    """L2 + TauP with depth_min_km = -3 must not settle above the datum with a
    NaN rms and the origin time pinned to the first pick."""
    picks, stations = _case()
    eng = build_engine("taup", reference_model("arabian_shield"))
    o = locate_event(picks, stations, eng,
                     LocatorConfig(likelihood="L2", depth_min_km=-3.0,
                                   depth_max_km=60.0))
    dh = _check(o, "L2/TauP")
    assert abs(o.time - (T0 + PICKS[0][2])) > 1.0, \
        "origin time collapsed onto the first pick"
    print(f"  L2/TauP, depth_min -3 km: {o.latitude:.4f} {o.longitude:.4f} "
          f"{o.depth_km:.2f} km, rms {o.rms_s:.3f} s, ERH {o.erh_km:.2f} km, "
          f"{dh:.1f} km from the reference  OK")


def test_every_engine_and_likelihood_agree():
    """With one consistent pick set the six pairings must agree to a few km.
    They are the cross-check the analyst actually runs."""
    picks, stations = _case()
    model = reference_model("arabian_shield")
    sols = {}
    for likelihood in ("EDT", "L2"):
        for kind in ("1d", "taup", "eikonal"):
            if kind == "eikonal":
                eng = EikonalGridEngine.from_layered(
                    model, origin_lat=27.9, origin_lon=35.3,
                    half_width_km=150.0, depth_min_km=-4.0, depth_max_km=60.0)
            else:
                eng = build_engine(kind, model)
            o = locate_event(picks, stations, eng,
                             LocatorConfig(likelihood=likelihood,
                                           depth_min_km=-3.0, depth_max_km=60.0))
            sols[f"{likelihood}/{kind}"] = o
            # The 3-D engine quantises travel time at the grid cell (~0.14 s at
            # a 2.5 km cell), which is the same size as the pick uncertainty
            # here, so its posterior is honestly broader than the analytic
            # engines'.  The hypocentre must still agree; only the width may
            # differ.
            _check(o, f"{likelihood}/{kind}",
                   tol_erh_km=40.0 if kind == "eikonal" else 20.0)
    lats = np.array([o.latitude for o in sols.values()])
    lons = np.array([o.longitude for o in sols.values()])
    deps = np.array([o.depth_km for o in sols.values()])
    spread_km = float(np.hypot((lats.max() - lats.min()) * 111.2,
                               (lons.max() - lons.min()) * 111.2
                               * np.cos(np.radians(REF_LAT))))
    assert spread_km < 5.0, f"the six solutions span {spread_km:.1f} km"
    assert deps.max() - deps.min() < 5.0, \
        f"the six depths span {deps.max() - deps.min():.1f} km"
    print(f"  six engine/likelihood pairings span {spread_km:.1f} km "
          f"horizontally, {deps.max() - deps.min():.1f} km in depth  OK")


def test_eikonal_grid_grows_to_reach_a_distant_station():
    """A 150 km grid cannot reach TBKS at 162 km, so the grid must be
    enlarged.  Reciprocity puts the source at the station, so the grid must
    contain every station whatever the search half-width."""
    model = reference_model("arabian_shield")
    eng = EikonalGridEngine.from_layered(
        model, origin_lat=27.9, origin_lon=35.3, half_width_km=150.0,
        depth_min_km=-4.0, depth_max_km=60.0)
    hw_before = float(eng.x[-1])
    grew = eng.ensure_contains([(la, lo) for (la, lo, _e) in STATIONS.values()])
    assert grew, "the grid did not grow"
    assert float(eng.x[-1]) > hw_before, "the half-width did not increase"
    assert eng.vp.shape == (eng.x.size, eng.y.size, eng.z.size), \
        "the velocity cube was not rebuilt to match the new axes"
    assert np.all(eng.covers([la for la, _lo, _e in STATIONS.values()],
                             [lo for _la, lo, _e in STATIONS.values()])), \
        "a station is still outside the grid"
    print(f"  eikonal grid widened {hw_before:.0f} -> {eng.x[-1]:.0f} km "
          f"to contain every station  OK")


def test_unevaluable_hypocentre_raises_instead_of_returning_a_fake_origin():
    """Last line of defence: if the engine cannot evaluate the final point the
    locator must refuse, not return NaN residuals dressed in an error ellipse."""
    picks, stations = _case()
    eng = build_engine("1d", reference_model("arabian_shield"))

    class _Blind:
        """An engine that can model nothing at all."""
        name = "blind"
        analytic_partials = False

        def compute(self, phase, src_lat, src_lon, src_depth_km,
                    sta_lat, sta_lon, sta_elev_m=0.0, phase_hint=None,
                    station_code=None):
            a = eng.compute(phase, src_lat, src_lon, src_depth_km,
                            sta_lat, sta_lon, sta_elev_m,
                            station_code=station_code)
            a.time = np.full(np.shape(a.time), np.nan)
            a.valid = np.zeros(np.shape(a.valid), dtype=bool)
            return a

    try:
        o = locate_event(picks, stations, _Blind(), LocatorConfig())
    except (ValueError, RuntimeError) as exc:
        # either the sampler finds no admissible cell, or the final guard fires
        assert ("could not evaluate" in str(exc)
                or "no valid cells" in str(exc)), f"unexpected message: {exc}"
        print(f"  an engine that models nothing raises instead of inventing an "
              f"origin ({type(exc).__name__})  OK")
        return
    raise AssertionError(
        f"no error raised; returned {o.latitude:.4f} {o.longitude:.4f} "
        f"{o.depth_km:.2f} km with rms {o.rms_s!r} and ERH {o.erh_km!r}"
    )


if __name__ == "__main__":
    import time
    import traceback
    fails = 0
    for name, fn in sorted(list(globals().items())):
        if not name.startswith("test_") or not callable(fn):
            continue
        t0 = time.time()
        try:
            fn()
            print(f"  [PASS] {name}  ({time.time() - t0:.1f} s)")
        except Exception as exc:                       # noqa: BLE001
            fails += 1
            print(f"  [FAIL] {name}: {exc}")
            traceback.print_exc()
    print("ALL PASSED" if not fails else f"{fails} FAILURE(S)")
    raise SystemExit(1 if fails else 0)
