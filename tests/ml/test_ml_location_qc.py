"""Tests for the ML starting location and the trace QC model."""
import numpy as np
import pytest
from obspy import Trace, UTCDateTime

from modules.ml.quality.model import TraceQC, trace_features, physical_flags

sk = pytest.importorskip("sklearn")


def _trace(n=6000, fs=100.0, seed=0, event=True):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1.0, n)
    if event:
        t = np.arange(n - 2000) / fs
        x[2000:] += 30 * np.exp(-t / 3.0) * np.sin(2 * np.pi * 4 * t)
    tr = Trace(data=x.astype(np.float32))
    tr.stats.sampling_rate = fs
    tr.stats.station = f"S{seed}"
    return tr


def test_clean_event_passes_and_injected_faults_are_named():
    clean = _trace()
    assert physical_flags(trace_features(clean, p_offset_s=20.0)) == []
    spike = _trace(seed=1)
    spike.data[1000] = 500.0
    assert any("spike" in f for f in physical_flags(trace_features(spike, 20.0)))
    clip = _trace(seed=2)
    clip.data = np.clip(clip.data, -10, 10)
    assert any("clipped" in f for f in physical_flags(trace_features(clip, 20.0)))
    noise = _trace(seed=3, event=False)
    assert any("low SNR" in f for f in physical_flags(trace_features(noise, 20.0)))


def test_isolation_forest_does_not_force_a_fixed_share_of_outliers():
    rows = TraceQC().assess([_trace(seed=s) for s in range(20)])
    assert sum(r.get("unusual_in_set", False) for r in rows) <= 4


def test_location_ml_recovers_a_synthetic_event():
    from modules.location.datamodel import Station, Pick
    from modules.location.velocity import default_model
    from modules.location.traveltime import Layered1DEngine
    from modules.ml.location.model import NetworkLocationML

    st = {f"S{i}": Station(code=f"S{i}", latitude=la, longitude=lo, elevation_m=0.0)
          for i, (la, lo) in enumerate([(28.0, 35.0), (28.4, 35.3), (27.8, 35.6),
                                        (28.6, 34.8), (27.6, 34.9), (28.2, 36.0)])}
    eng = Layered1DEngine(default_model(), depth_max_km=60.0)
    m = NetworkLocationML(st, eng, n_train=8000, seed=1)
    met = m.fit()
    assert met["epicentre_error_median_km"] < 20.0
    for k in ("x", "y", "z"):
        assert 0.55 < met["interval_coverage_68"][k] < 0.80

    o, ev = UTCDateTime(2020, 1, 1), (28.1, 35.3, 10.0)
    picks = []
    for c, s in st.items():
        for ph in ("P", "S"):
            t = float(np.asarray(eng.compute(ph, np.array([ev[0]]), np.array([ev[1]]), ev[2],
                                             s.latitude, s.longitude, 0.0).time).ravel()[0])
            picks.append(Pick(station=c, phase=ph, time=o + t))
    r = m.predict(picks)
    assert r["ok"]
    d_km = np.hypot((r["latitude"] - ev[0]) * 111.2,
                    (r["longitude"] - ev[1]) * 111.2 * np.cos(np.radians(ev[0])))
    assert d_km < 25.0
    assert not m.predict(picks[:4])["ok"]          # only 2 P picks
