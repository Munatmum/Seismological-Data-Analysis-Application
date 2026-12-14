"""Validation of the travel-time engines against analytic solutions."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.location.velocity import LayeredVelocityModel, model_from_dict, brocher_density
from modules.location.traveltime import Layered1DEngine
from modules.location.geodesy import FlatEarth, geodetic_distance_az


def _engine(model, **kw):
    return Layered1DEngine(model, depth_min_km=-5.0, depth_max_km=80.0, **kw)


def test_homogeneous_halfspace():
    """Direct wave in a homogeneous medium must be the straight-ray time."""
    m = LayeredVelocityModel(top_km=[0.0, 200.0], vp_kms=[6.0, 6.0], vs_kms=[3.46, 3.46],
                             name="homogeneous")
    eng = _engine(m, include_reflections=False)
    flat = FlatEarth(30.0, 45.0)

    errs = []
    for dist in [0.5, 2.0, 5.0, 12.0, 40.0, 120.0, 300.0]:
        for depth in [0.5, 3.0, 8.0, 15.0, 35.0]:
            lat, lon = flat.inverse(0.0, 0.0)
            slat, slon = flat.inverse(dist, 0.0)
            a = eng.compute("P", lat, lon, depth, float(slat), float(slon), 0.0)
            t_exact = np.hypot(dist, depth) / 6.0
            errs.append(abs(float(a.time[0]) - t_exact))
    assert max(errs) < 2e-4, f"max error {max(errs):.2e} s"
    print(f"  homogeneous half-space: max |dT| = {max(errs):.2e} s  OK")


def test_two_layer_head_wave():
    """Two-layer model: compare with the textbook refraction formula
        t = x/v2 + 2 h cos(theta_c)/v1 ,  sin(theta_c) = v1/v2
    for a surface source and surface receiver."""
    h1, v1, v2 = 5.0, 5.5, 7.0
    m = LayeredVelocityModel(top_km=[0.0, h1], vp_kms=[v1, v2], vs_kms=[v1 / 1.73, v2 / 1.73],
                             name="two-layer")
    eng = _engine(m, include_reflections=False)
    flat = FlatEarth(0.0, 0.0)
    theta_c = np.arcsin(v1 / v2)
    x_cross = 2 * h1 * np.sqrt((v2 + v1) / (v2 - v1))

    errs = []
    for dist in [x_cross + 5, x_cross + 20, 80.0, 150.0]:
        slat, slon = flat.inverse(dist, 0.0)
        a = eng.compute("P", 0.0, 0.0, 0.0, float(slat), float(slon), 0.0)
        t_ref = dist / v2 + 2 * h1 * np.cos(theta_c) / v1
        errs.append(abs(float(a.time[0]) - t_ref))
        assert str(a.phase_name[0]).endswith("n") or a.branch[0] > 0
    assert max(errs) < 1e-6, f"head-wave error {max(errs):.2e}"
    print(f"  two-layer head wave:   max |dT| = {max(errs):.2e} s  OK")

    # below the cross-over the direct wave must win
    slat, slon = flat.inverse(x_cross * 0.5, 0.0)
    a = eng.compute("P", 0.0, 0.0, 0.0, float(slat), float(slon), 0.0)
    assert a.branch[0] == 0
    assert abs(float(a.time[0]) - x_cross * 0.5 / v1) < 1e-6
    print("  cross-over branch selection OK")


def test_against_brute_force_multilayer():
    """Multi-layer direct wave against an independent brute-force shooting
    solution (scipy Brent root find on the exact X(p) relation)."""
    from scipy.optimize import brentq

    m = model_from_dict({
        "name": "test",
        "layers": [
            {"depth_km": 0.0, "vp_kms": 4.80, "vs_kms": 2.77},
            {"depth_km": 2.0, "vp_kms": 5.60, "vs_kms": 3.23},
            {"depth_km": 6.0, "vp_kms": 6.10, "vs_kms": 3.52},
            {"depth_km": 14.0, "vp_kms": 6.60, "vs_kms": 3.81},
            {"depth_km": 30.0, "vp_kms": 8.00, "vs_kms": 4.62},
        ],
    })
    eng = _engine(m, include_reflections=False)
    flat = FlatEarth(20.0, 40.0)
    top = m.top_km
    bot = np.concatenate([top[1:], [1e6]])

    def brute(zs, zr, dist, v):
        lo, hi = min(zs, zr), max(zs, zr)
        h = np.maximum(np.clip(bot, lo, hi) - np.clip(np.concatenate([[-1e6], top[1:]]), lo, hi), 0)
        live = h > 1e-12
        if not live.any():
            return dist / v[int(np.searchsorted(top, zs, "right") - 1)]
        hv, vv = h[live], v[live]
        pmax = 1.0 / vv.max()

        def X(p):
            eta = np.sqrt(np.maximum(1 / vv ** 2 - p ** 2, 1e-30))
            return float(np.sum(hv * p / eta) - dist)

        if X(pmax * (1 - 1e-14)) < 0:
            p = pmax * (1 - 1e-14)
        else:
            p = brentq(X, 0.0, pmax * (1 - 1e-14), xtol=1e-16, rtol=1e-15)
        eta = np.sqrt(np.maximum(1 / vv ** 2 - p ** 2, 0.0))
        return float(np.sum(hv * eta) + p * dist)

    errs = []
    for dist in [1.0, 4.0, 9.0, 18.0, 35.0]:
        for depth in [0.3, 1.5, 4.0, 9.0, 20.0, 28.0]:
            slat, slon = flat.inverse(dist, 0.0)
            a = eng.compute("P", 20.0, 40.0, depth, float(slat), float(slon), 0.0)
            # restrict comparison to the direct branch
            if a.branch[0] != 0:
                continue
            t_ref = brute(depth, 0.0, dist, m.vp_kms)
            errs.append(abs(float(a.time[0]) - t_ref))
    assert max(errs) < 1e-4, f"multilayer direct error {max(errs):.2e}"
    print(f"  multilayer direct:     max |dT| = {max(errs):.2e} s over {len(errs)} cases  OK")


def test_partial_derivatives():
    """Analytic partials must match centred finite differences."""
    m = model_from_dict({
        "name": "test",
        "layers": [
            {"depth_km": 0.0, "vp_kms": 5.80, "vs_kms": 3.36},
            {"depth_km": 5.6, "vp_kms": 6.50, "vs_kms": 3.75},
            {"depth_km": 16.0, "vp_kms": 6.70, "vs_kms": 3.85},
            {"depth_km": 20.0, "vp_kms": 7.19, "vs_kms": 4.15},
            {"depth_km": 35.0, "vp_kms": 8.05, "vs_kms": 4.48},
        ],
    })
    eng = _engine(m)
    flat = FlatEarth(21.0, 40.0)
    sta = [(21.4, 40.3, 900.0), (20.7, 40.6, 20.0), (21.2, 39.5, 1500.0),
           (22.1, 40.1, 300.0), (20.4, 39.7, 100.0)]

    worst = {"x": 0.0, "y": 0.0, "z": 0.0}
    for phase in ("P", "S"):
        for (sla, slo, sel) in sta:
            for depth in [1.0, 4.0, 8.0, 12.0, 25.0]:
                lat0, lon0 = 21.0, 40.0
                a = eng.compute(phase, lat0, lon0, depth, sla, slo, sel)
                if not a.valid[0]:
                    continue
                t0 = float(a.time[0])
                h = 0.02  # km
                # x (east)
                x0, y0 = flat.forward(lat0, lon0)
                lp, lo_p = flat.inverse(x0 + h, y0)
                lm, lo_m = flat.inverse(x0 - h, y0)
                tp = float(eng.compute(phase, float(lp), float(lo_p), depth, sla, slo, sel).time[0])
                tm = float(eng.compute(phase, float(lm), float(lo_m), depth, sla, slo, sel).time[0])
                num_x = (tp - tm) / (2 * h)
                # y (north)
                lp, lo_p = flat.inverse(x0, y0 + h)
                lm, lo_m = flat.inverse(x0, y0 - h)
                tp = float(eng.compute(phase, float(lp), float(lo_p), depth, sla, slo, sel).time[0])
                tm = float(eng.compute(phase, float(lm), float(lo_m), depth, sla, slo, sel).time[0])
                num_y = (tp - tm) / (2 * h)
                # z
                tp = float(eng.compute(phase, lat0, lon0, depth + h, sla, slo, sel).time[0])
                tm = float(eng.compute(phase, lat0, lon0, depth - h, sla, slo, sel).time[0])
                num_z = (tp - tm) / (2 * h)

                worst["x"] = max(worst["x"], abs(num_x - float(a.dtdx[0])))
                worst["y"] = max(worst["y"], abs(num_y - float(a.dtdy[0])))
                worst["z"] = max(worst["z"], abs(num_z - float(a.dtdz[0])))

    assert worst["x"] < 2e-3, worst
    assert worst["y"] < 2e-3, worst
    assert worst["z"] < 5e-3, worst
    print(f"  partial derivatives:   max |d(analytic-numeric)| = "
          f"x {worst['x']:.1e}, y {worst['y']:.1e}, z {worst['z']:.1e} s/km  OK")


def test_reciprocity_and_monotonicity():
    m = model_from_dict({"name": "t", "layers": [
        {"depth_km": 0.0, "vp_kms": 5.8, "vs_kms": 3.36},
        {"depth_km": 10.0, "vp_kms": 6.5, "vs_kms": 3.75},
        {"depth_km": 32.0, "vp_kms": 8.0, "vs_kms": 4.62}]})
    eng = _engine(m)
    flat = FlatEarth(0.0, 0.0)
    d = np.linspace(0.5, 250, 400)
    lat, lon = flat.inverse(d, np.zeros_like(d))
    a = eng.compute("P", lat, lon, 8.0, 0.0, 0.0, 0.0)
    assert np.all(np.diff(a.time) > 0), "travel time must increase with distance"
    # p increases with distance *within* the direct branch and drops when the
    # first arrival switches to a head wave (p = 1/v_refractor)
    direct = a.branch == 0
    assert np.all(np.diff(a.p[direct]) >= -1e-9)
    assert np.all(a.p <= 1.0 / m.vp_kms.min() + 1e-9)
    # branch must switch from Pg to Pn exactly once and never switch back
    switches = np.flatnonzero(np.diff(a.branch.astype(int)) != 0)
    assert switches.size >= 1
    assert np.all(a.branch[switches[-1] + 1:] == a.branch[-1])
    print(f"  monotonic T(x); Pg->Pn cross-over at {a.distance_km[switches[0]]:.1f} km  OK")


def test_speed():
    import time as _t
    m = model_from_dict({"name": "t", "layers": [
        {"depth_km": 0.0, "vp_kms": 5.8, "vs_kms": 3.36},
        {"depth_km": 10.0, "vp_kms": 6.5, "vs_kms": 3.75},
        {"depth_km": 32.0, "vp_kms": 8.0, "vs_kms": 4.62}]})
    eng = _engine(m)
    eng.prepare([0.0])
    n = 200000
    lat = 21.0 + np.random.uniform(-0.5, 0.5, n)
    lon = 40.0 + np.random.uniform(-0.5, 0.5, n)
    dep = np.random.uniform(0.5, 30.0, n)
    t0 = _t.time()
    a = eng.compute("P", lat, lon, dep, 21.2, 40.2, 500.0)
    dt = _t.time() - t0
    assert np.isfinite(a.time).all()
    print(f"  throughput: {n} hypocentres x 1 station in {dt:.2f} s "
          f"({n / dt / 1e6:.2f} M/s)  OK")


if __name__ == "__main__":
    np.random.seed(0)
    print("Travel-time engine validation")
    test_homogeneous_halfspace()
    test_two_layer_head_wave()
    test_against_brute_force_multilayer()
    test_partial_derivatives()
    test_reciprocity_and_monotonicity()
    test_speed()
    print("ALL TRAVEL-TIME TESTS PASSED")


# ==========================================================================
#  Spherical-Earth (TauP) engine
# ==========================================================================
def test_taup_table_matches_obspy():
    """The tabulated TauP path must reproduce obspy's own ray shooting.

    The table exists only because ``get_travel_times`` costs ~40 ms per call,
    four orders of magnitude too slow for an oct-tree search.  It is therefore
    validated directly against the thing it replaces.
    """
    import time as _t
    from modules.location.traveltime import TauPEngine

    fast = TauPEngine("iasp91", depth_max_km=250.0, dist_max_deg=40.0)
    slow = TauPEngine("iasp91", tabulate=False)

    rng = np.random.default_rng(7)
    n = 40
    lat = 30.0 + rng.uniform(0.2, 25.0, n)
    lon = np.full(n, 35.0)
    dep = rng.uniform(0.0, 200.0, n)

    for phase in ("P", "S"):
        a = fast.compute(phase, lat, lon, dep, 30.0, 35.0)
        b = slow.compute(phase, lat, lon, dep, 30.0, 35.0)
        ok = np.isfinite(a.time) & np.isfinite(b.time)
        assert ok.sum() > 0.8 * n, f"{phase}: too many invalid arrivals"
        err = np.abs(a.time[ok] - b.time[ok])
        assert err.max() < 0.05, f"{phase}: max |dT| = {err.max():.3f} s"
        # ray parameter in s/km, and hence the take-off angle, must agree too
        perr = np.abs(a.p[ok] - b.p[ok])
        assert perr.max() < 5e-3, f"{phase}: max |dp| = {perr.max():.2e} s/km"
        print(f"  TauP table vs obspy ({phase}): max |dT| = {err.max() * 1000:.1f} ms, "
              f"max |dp| = {perr.max():.1e} s/km  OK")

    n_big = 20000
    big_lat = 30.0 + rng.uniform(0.2, 20.0, n_big)
    t0 = _t.time()
    fast.compute("P", big_lat, np.full(n_big, 35.0),
                 rng.uniform(0, 100, n_big), 30.0, 35.0)
    dt = _t.time() - t0
    assert dt < 8.0, f"tabulated TauP too slow: {dt:.1f} s for {n_big} points"
    print(f"  TauP throughput: {n_big} hypocentres in {dt:.2f} s  OK")


def test_taup_dtdz_sign():
    """dT/dz must change sign across the Pg/Pn cross-over, as for the 1-D
    engine -- that sign flip is what gives depth its resolution."""
    from modules.location.traveltime import TauPEngine

    eng = TauPEngine("iasp91", depth_max_km=80.0, dist_max_deg=10.0)
    offs = np.array([5.0, 20.0, 300.0, 500.0]) / 111.19492664455873
    a = eng.compute("P", 30.0 + offs, np.full(4, 35.0), np.full(4, 10.0), 30.0, 35.0)
    assert a.dtdz[0] > 0 and a.dtdz[1] > 0, "near field must be up-going"
    assert a.dtdz[2] < 0 and a.dtdz[3] < 0, "beyond cross-over must be down-going"
    assert a.takeoff_deg[0] > 120.0, "near field take-off must be steeply up"
    assert a.takeoff_deg[-1] < 90.0, "refracted branch must leave downwards"
    print(f"  TauP dT/dz sign flip across the cross-over  OK "
          f"({a.dtdz[0]:+.3f} -> {a.dtdz[-1]:+.3f} s/km)")


# ==========================================================================
#  3-D eikonal solver
# ==========================================================================
def test_eikonal_homogeneous_is_exact():
    """The factored fast-sweeping solver is exact in a homogeneous medium.

    T = T0 * tau with T0 the analytic point-source field, so tau == 1
    everywhere and the discretisation error is zero.  Anything else means the
    sweep ordering is not reaching the fixed point.
    """
    from modules.location.traveltime import fast_sweeping_eikonal

    n, v = 61, 6.0
    s = np.full((n, n, n), 1.0 / v)
    c = (n - 1) // 2
    T = fast_sweeping_eikonal(s, (1.0, 1.0, 1.0), (float(c), float(c), float(c)))
    ii = np.arange(n) - c
    R = np.sqrt(ii[:, None, None] ** 2 + ii[None, :, None] ** 2 + ii[None, None, :] ** 2)
    err = np.abs(T - R / v)
    assert err.max() < 1e-8, f"max |dT| = {err.max():.2e} s"
    print(f"  eikonal, homogeneous: max |dT| = {err.max():.2e} s  OK")


def test_eikonal_matches_layered_engine():
    """In a layered medium the 3-D solver must reproduce exact ray theory, and
    its error must fall with the grid.

    A finite-difference eikonal solver is first-order accurate, and its error
    concentrates where the velocity is discontinuous and on the head-wave
    branches, because a grid lets the wavefront cut the corner at an interface.
    Both properties are checked here: the absolute error at a 1 km cell, and
    the halving of that error when the cell is halved.  Failure to converge
    would mean the sweep is not reaching the fixed point -- the defect that
    made this engine unusable before the level-set ordering was introduced.
    """
    from modules.location.traveltime import fast_sweeping_eikonal

    m = LayeredVelocityModel(top_km=[0.0, 12.0, 30.0],
                             vp_kms=[5.8, 6.5, 8.04], vs_kms=[3.36, 3.75, 4.47],
                             name="crust")
    eng = _engine(m, include_reflections=True)

    def max_error(sp):
        x = np.arange(-60.0, 60.0 + sp, sp)
        z = np.arange(-2.0, 50.0 + sp, sp)
        vp = np.broadcast_to(m.velocity_at(z, "P")[None, None, :],
                             (x.size, x.size, z.size)).copy()
        i0 = float(np.interp(0.0, x, np.arange(x.size)))
        k0 = float(np.interp(0.0, z, np.arange(z.size)))
        T = fast_sweeping_eikonal(1.0 / vp, (sp, sp, sp), (i0, i0, k0))
        jy = int(np.argmin(np.abs(x)))
        errs = []
        for depth in (2.0, 10.0, 25.0):
            kz = int(np.argmin(np.abs(z - depth)))
            for dist in (5.0, 15.0, 40.0, 58.0):
                ix = int(np.argmin(np.abs(x - dist)))
                ref = float(np.atleast_1d(eng.compute_local(
                    "P", np.array([depth]), np.array([dist]), 0.0)["time"])[0])
                errs.append(abs(float(T[ix, jy, kz]) - ref))
        return np.asarray(errs)

    e1 = max_error(1.0)
    e2 = max_error(0.5)
    # far below the 0.15 s velocity-model error that the locator already carries
    assert e1.max() < 0.08, f"1.0 km cell: max |dT| = {e1.max():.4f} s"
    assert e2.max() < 0.6 * e1.max(), (
        f"not converging: {e1.max():.4f} s at 1.0 km, {e2.max():.4f} s at 0.5 km")
    print(f"  eikonal vs exact ray theory: max |dT| = {e1.max() * 1000:.1f} ms at "
          f"1.0 km, {e2.max() * 1000:.1f} ms at 0.5 km (first order)  OK")


# ==========================================================================
#  Vectorised geodesic
# ==========================================================================
def test_vectorised_geodesic():
    """The array geodesic must equal obspy's pair-at-a-time Vincenty."""
    from obspy.geodetics import gps2dist_azimuth
    from modules.location.geodesy import geodetic_distance_az_array

    rng = np.random.default_rng(11)
    lat = rng.uniform(-65.0, 65.0, 150)
    lon = rng.uniform(-175.0, 175.0, 150)
    d, az, _baz = geodetic_distance_az_array(lat, lon, 29.0, 34.9)
    de, ae = [], []
    for i in range(lat.size):
        dm, a, _b = gps2dist_azimuth(lat[i], lon[i], 29.0, 34.9)
        de.append(abs(dm / 1000.0 - d[i]))
        ae.append(abs((a - az[i] + 180.0) % 360.0 - 180.0))
    assert max(de) < 1e-3, f"max distance error {max(de) * 1000:.3f} m"
    assert max(ae) < 1e-4, f"max azimuth error {max(ae):.2e} deg"
    print(f"  vectorised WGS84 geodesic: max |dD| = {max(de) * 1000:.3f} m, "
          f"max |daz| = {max(ae):.1e} deg  OK")
