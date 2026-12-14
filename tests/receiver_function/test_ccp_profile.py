"""CCP cross-section along a great circle: geometry, and recovery of known interfaces."""
import numpy as np
import pytest

from modules.receiver_function.core.ccp import (_gc_distance_az, best_fit_profile, build_ccp_profile,
                                geodetic_step, project_to_profile)
from modules.receiver_function.core.models1d import load_model


def test_projection_on_and_off_the_line():
    start, end = (20.0, 40.0), (20.0, 45.0)
    _d, az = _gc_distance_az(20.0, 40.0, np.array([20.0]), np.array([45.0]))
    az_deg = float(np.degrees(az[0]))                       # great-circle heading
    lat, lon = geodetic_step(20.0, 40.0, az_deg, 200.0)     # 200 km along the line
    a, x = project_to_profile(np.atleast_1d(lat), np.atleast_1d(lon), start, end)
    assert a[0] == pytest.approx(200.0, abs=0.5) and abs(x[0]) < 0.5
    # 30 km to the right of the direction of travel (heading ~E, so right ~ S)
    _d2, az_here = _gc_distance_az(float(lat), float(lon), np.array([20.0]),
                                   np.array([45.0]))
    right = float(np.degrees(az_here[0])) + 90.0
    lat2, lon2 = geodetic_step(float(lat), float(lon), right, 30.0)
    a2, x2 = project_to_profile(np.atleast_1d(lat2), np.atleast_1d(lon2), start, end)
    assert a2[0] == pytest.approx(200.0, abs=0.5) and x2[0] == pytest.approx(30.0, abs=0.5)


def _synthetic_rf(depth_km, rayp, model):
    """Direct P at 0 s plus a positive Ps from an interface at ``depth_km``."""
    t = np.arange(-10, 60, 0.05)
    zz = np.arange(0.0, depth_km + 0.01, 0.01)            # fine grid: honour the steps
    tps = float(model.ps_delay(rayp, zz)[-1])
    return t, np.exp(-(t / 0.3) ** 2) + 0.3 * np.exp(-((t - tps) / 0.3) ** 2)


def _records(stations, moho_of, model):
    recs = []
    for code, lat, lon in stations:
        for baz in range(0, 360, 30):
            for p in (0.045, 0.06, 0.075):
                t, rf = _synthetic_rf(moho_of(lon), p, model)
                recs.append(dict(rf=rf, time=t, rayp=p, baz=float(baz), station_lat=lat,
                                 station_lon=lon, label=code))
    return recs


def _moho_along(prof):
    sel = (prof.depth > 15) & (prof.depth < 70)
    a = prof.masked_amplitude(3)[:, sel]
    out = []
    zsel = prof.depth[sel]
    for row in a:
        # judge a bin only where it is illuminated through the whole 25-55 km window;
        # fringe bins reached only by deeper (farther-travelled) samples are not
        if np.isfinite(row[(zsel >= 25) & (zsel <= 55)]).all():
            out.append(prof.depth[sel][int(np.nanargmax(row))])
        else:
            out.append(np.nan)
    return np.array(out)


def test_flat_moho_recovered_along_the_whole_line():
    model = load_model("iasp91")
    stations = [(f"S{i}", 22.0, 40.0 + i) for i in range(6)]
    prof = build_ccp_profile(_records(stations, lambda lon: 38.0, model),
                             (22.0, 39.5), (22.0, 45.5), half_width_km=60,
                             bin_width_km=30, spacing_km=10, depth_max=80)
    moho = _moho_along(prof)
    good = np.isfinite(moho)
    # Stations are ~100 km apart and Moho piercing points spread only ~8 km, so the
    # section between stations is correctly left unilluminated.
    assert good.mean() > 0.3
    assert np.all(np.abs(moho[good] - 38.0) <= 1.0), moho


def test_dipping_moho_is_imaged_as_dipping():
    """Moho deepening from 30 km (west) to 45 km (east): the section must show it."""
    model = load_model("iasp91")
    stations = [(f"S{i}", 22.0, 40.0 + i) for i in range(6)]
    moho_of = lambda lon: 30.0 + 3.0 * (lon - 40.0)                      # noqa: E731
    prof = build_ccp_profile(_records(stations, moho_of, model), (22.0, 39.5),
                             (22.0, 45.5), half_width_km=60, bin_width_km=30,
                             spacing_km=10, depth_max=80,
                             stations=[{"code": c, "lat": la, "lon": lo}
                                       for c, la, lo in stations])
    moho = _moho_along(prof)
    for s in prof.stations:                       # beneath each station: its own Moho
        j = int(np.argmin(np.abs(prof.distance - s["along_km"])))
        assert moho[j] == pytest.approx(moho_of(s["lon"]), abs=2.5), (s, moho[j])
    assert np.nanmax(moho) - np.nanmin(moho) > 10.0


def test_swath_excludes_far_stations():
    model = load_model("iasp91")
    near = _records([("N", 22.0, 41.0)], lambda lon: 35.0, model)
    far = _records([("F", 25.0, 41.0)], lambda lon: 35.0, model)      # 330 km north
    prof = build_ccp_profile(near + far, (22.0, 40.0), (22.0, 42.0), half_width_km=50,
                             depth_max=60)
    assert prof.n_used == len(near)


def test_best_fit_profile_runs_through_the_stations():
    (la0, lo0), (la1, lo1) = best_fit_profile([22.0, 23.0, 24.0], [40.0, 41.0, 42.0], 50)
    assert lo0 < 40.0 and lo1 > 42.0 and la0 < 22.0 and la1 > 24.0
    a, x = project_to_profile(np.array([23.0]), np.array([41.0]), (la0, lo0), (la1, lo1))
    assert abs(x[0]) < 5.0


def test_smoothing_fills_small_gaps_but_not_large_ones():
    from modules.receiver_function.core.ccp import smooth_profile
    model = load_model("iasp91")
    # stations at 0, 40 and 300 km along the line: the 40 km gap may be filled,
    # the 260 km gap must stay empty
    lons = [40.0, 40.0 + 40 / 104.6, 40.0 + 300 / 104.6]
    recs = _records([(f"S{i}", 22.0, lo) for i, lo in enumerate(lons)],
                    lambda lon: 38.0, model)
    prof = build_ccp_profile(recs, (22.0, 39.8), (22.0, 43.3), half_width_km=60,
                             bin_width_km=10, spacing_km=5, depth_max=60)
    sm = smooth_profile(prof, 15.0, fill_km=40.0, min_hits=3)
    k = int(np.argmin(np.abs(prof.depth - 38.0)))
    raw_ok = prof.hits[:, k] >= 3
    sm_ok = sm.hits[:, k] >= 3
    assert sm_ok.sum() > raw_ok.sum()                      # something was filled
    mid_big_gap = int(np.argmin(np.abs(prof.distance - 200.0)))
    assert not sm_ok[mid_big_gap]                          # 100+ km from any data
    a = sm.masked_amplitude(3)[sm_ok]
    sel = (prof.depth > 25) & (prof.depth < 55)
    assert np.all(np.abs(prof.depth[sel][np.nanargmax(a[:, sel], axis=1)] - 38.0) <= 1.0)


def test_no_smoothing_is_identity():
    from modules.receiver_function.core.ccp import smooth_profile
    model = load_model("iasp91")
    prof = build_ccp_profile(_records([("S", 22.0, 41.0)], lambda lon: 35.0, model),
                             (22.0, 40.5), (22.0, 41.5), depth_max=50)
    assert smooth_profile(prof, 0.0) is prof
