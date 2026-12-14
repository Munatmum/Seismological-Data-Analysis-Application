"""Unit tests for waveform ingestion and safe merging in project.py."""
import os
import sys
import tempfile
import time

import numpy as np
from obspy import Stream, Trace, UTCDateTime

# Add root to sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_APP_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)

from modules.location.project import load_waveforms, safe_merge_stream


def _make_trace(net="IS", sta="PRNI", cha="SHZ", start="2016-01-01T00:00:00", npts=100, fs=100.0):
    tr = Trace(data=np.ones(npts, dtype=np.float32))
    tr.stats.network = net
    tr.stats.station = sta
    tr.stats.channel = cha
    tr.stats.sampling_rate = fs
    tr.stats.starttime = UTCDateTime(start)
    return tr


def test_safe_merge_multi_year_gap():
    """Verify traces with multi-year gaps do NOT cause OOM/MemoryError."""
    tr1 = _make_trace(start="2016-05-16T01:43:57")
    tr2 = _make_trace(start="2020-06-16T14:28:23")

    st = Stream([tr1, tr2])
    t0 = time.time()
    out = safe_merge_stream(st, max_gap_s=5.0)
    elapsed = time.time() - t0

    assert elapsed < 0.5, f"safe_merge took {elapsed:.2f}s, expected < 0.5s"
    assert len(out) == 2, f"Expected 2 traces preserved, got {len(out)}"
    assert out[0].stats.starttime == UTCDateTime("2016-05-16T01:43:57")
    assert out[1].stats.starttime == UTCDateTime("2020-06-16T14:28:23")


def test_safe_merge_small_gap():
    """Verify traces within max_gap_s are merged cleanly."""
    tr1 = _make_trace(start="2020-06-16T14:28:00", npts=100, fs=100.0)
    # tr1 ends at 14:28:00.99. tr2 starts 1.01 seconds later (gap ~ 1.0s)
    tr2 = _make_trace(start="2020-06-16T14:28:02", npts=100, fs=100.0)

    st = Stream([tr1, tr2])
    out = safe_merge_stream(st, max_gap_s=5.0)
    assert len(out) == 1, f"Expected 1 merged trace, got {len(out)}"
    # 3.0 seconds total span at 100 Hz = 300 samples
    assert out[0].stats.npts == 300


def test_safe_merge_duplicates():
    """Verify identical duplicate traces are collapsed by cleanup merge."""
    tr1 = _make_trace(start="2020-06-16T14:28:00", npts=100)
    st = Stream([tr1, tr1.copy()])
    out = safe_merge_stream(st)
    assert len(out) == 1, f"Expected 1 trace after deduplication, got {len(out)}"


def test_load_waveforms_sac_multi_year():
    """Verify load_waveforms handles SAC files spanning years without crashing."""
    tr1 = _make_trace(start="2016-05-16T01:43:57")
    tr2 = _make_trace(start="2020-06-16T14:28:23")

    with tempfile.TemporaryDirectory() as tmpdir:
        p1 = os.path.join(tmpdir, "IS.PRNI.--.SHZ.2016.137.014357.sac")
        p2 = os.path.join(tmpdir, "IS.PRNI.--.SHZ.2020.168.142823.sac")
        tr1.write(p1, format="SAC")
        tr2.write(p2, format="SAC")

        st, log = load_waveforms([p1, p2])
        assert len(st) == 2, f"Expected 2 traces read, got {len(st)}"
        assert any("total 2 trace(s)" in line for line in log)


if __name__ == "__main__":
    print("Running test_safe_merge_multi_year_gap...")
    test_safe_merge_multi_year_gap()
    print("Running test_safe_merge_small_gap...")
    test_safe_merge_small_gap()
    print("Running test_safe_merge_duplicates...")
    test_safe_merge_duplicates()
    print("Running test_load_waveforms_sac_multi_year...")
    test_load_waveforms_sac_multi_year()
    print("All project tests PASSED!")
