"""Core additions behind the RF Studio: fast H-kappa re-weighting and event matching."""
import numpy as np
import pytest

from modules.receiver_function.core import hk as hkm


def _traces(n=8):
    rng = np.random.default_rng(1)
    t = np.arange(-5, 40, 0.05)
    out = []
    for p in np.linspace(0.045, 0.075, n):
        tp, tpp, tps = hkm.predicted_times(35.0, 1.75, 6.3, np.array([p]))
        d = (np.exp(-((t) / 0.3) ** 2) + 0.4 * np.exp(-((t - tp[0]) / 0.3) ** 2)
             + 0.2 * np.exp(-((t - tpp[0]) / 0.3) ** 2) - 0.15 * np.exp(-((t - tps[0]) / 0.3) ** 2)
             + 0.02 * rng.standard_normal(t.size))
        out.append(hkm.RFTrace(data=d, time=t, rayp=float(p)))
    return out


@pytest.mark.parametrize("w", [(0.7, 0.2, 0.1), (1, 0, 0), (0.34, 0.33, 0.33), (0.5, 0.5, 0.0)])
def test_phase_grids_reproduce_stack_grid(w):
    tr = _traces()
    prm = hkm.HKParameters(h_step=0.5, k_step=0.01, w1=w[0], w2=w[1], w3=w[2])
    direct = hkm.stack_grid(tr, prm)
    fast = hkm.combine_phase_grids(hkm.phase_grids(tr, prm), *w)
    np.testing.assert_allclose(fast, direct, rtol=1e-10, atol=1e-12)


def test_phase_grids_find_the_model():
    tr = _traces()
    prm = hkm.HKParameters(h_step=0.25, k_step=0.005)
    s = hkm.combine_phase_grids(hkm.phase_grids(tr, prm), 0.7, 0.2, 0.1)
    i, j = np.unravel_index(np.argmax(s), s.shape)
    assert abs(prm.h_axis()[i] - 35.0) < 1.0 and abs(prm.k_axis()[j] - 1.75) < 0.03


def test_match_records_to_events():
    from obspy import UTCDateTime
    from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
    from obspy.taup import TauPyModel

    from modules.receiver_function.core.event_match import match_records_to_events

    st_lat, st_lon = 23.52, 45.50                       # RAYN
    ev = {"event_id": "20150425T061125", "time": UTCDateTime("2015-04-25T06:11:25"),
          "latitude": 28.23, "longitude": 84.73, "depth_km": 8.2, "magnitude": 7.8}
    small = dict(ev, event_id="x", magnitude=5.6, time=ev["time"] + 60)
    far = dict(ev, event_id="old", time=ev["time"] - 7200)
    dm, _, baz = gps2dist_azimuth(ev["latitude"], ev["longitude"], st_lat, st_lon)
    dist = kilometers2degrees(dm / 1000)
    tp = TauPyModel("iasp91").get_travel_times(8.2, dist, ["P"])[0].time
    start = ev["time"] + tp - 100
    rows = [{"network": "II", "station": "RAYN", "origin_time": str(start),
             "sampling_rate": 20.0, "npts": 20 * 400}]
    out, notes = match_records_to_events(rows, {"II.RAYN": (st_lat, st_lon, 600.0)},
                                         [far, small, ev])
    r = out[0]
    assert r["event_id"] == ev["event_id"]               # largest event with P in window
    assert abs(r["baz"] - baz) < 0.01
    assert abs(r["distance_deg"] - dist) < 0.01
    assert 0.03 < r["rayp"] < 0.09
    unknown = match_records_to_events([dict(rows[0], station="XXX")],
                                      {"II.RAYN": (st_lat, st_lon, 0)}, [ev])[0][0]
    assert "baz" not in unknown or unknown.get("baz") is None
