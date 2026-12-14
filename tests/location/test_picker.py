"""Validation of the phase picker's onset handling."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from obspy import Stream, Trace, UTCDateTime

from modules.location.picker import (
    HIT_GRID_NX, PickerState, _aic_refine, click_resolution_s, click_to_pick,
)


def _wavelet(snr, seed, onset=30.0, fs=100.0, n=6000, f0=6.0):
    """One decaying sinusoid onto Gaussian noise, at a known arrival time."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    sig = np.zeros(n)
    k = int(onset * fs)
    tt = t[k:] - onset
    sig[k:] = snr * np.exp(-tt * 2.0) * np.sin(2 * np.pi * f0 * tt)
    tr = Trace(data=rng.normal(0.0, 1.0, n) + sig)
    tr.stats.sampling_rate = fs
    tr.stats.starttime = UTCDateTime(0)
    tr.stats.station = "AA"
    tr.stats.network = "XX"
    tr.stats.channel = "HHZ"
    return Stream([tr]), UTCDateTime(0) + onset


def test_aic_recovers_the_onset_from_a_coarse_click():
    """A coarse click must be refined to roughly a sample of the true onset.

    On a ten-minute view the clickable grid quantises a reading to a few
    hundred milliseconds, which is useless for a P onset.  The AIC re-reads the
    onset inside exactly that interval, so the analyst still chooses *which*
    arrival is being read while the data decide where within the window it
    lies (Maeda 1985; Zhang, Thurber & Rowe 2003).
    """
    rng = np.random.default_rng(21)
    half = 0.46
    for snr, tol, min_accept in ((25.0, 0.05, 0.95), (8.0, 0.08, 0.80)):
        errs, rejected = [], 0
        for trial in range(60):
            stream, truth = _wavelet(snr, seed=100 + trial)
            click = truth + rng.uniform(-half, half)
            got = _aic_refine(stream, "AA", "HHZ", click, half_window_s=1.4 * half)
            if got is None:
                rejected += 1
                continue
            errs.append(abs(float(got - truth)))
        errs = np.asarray(errs)
        accept = 1.0 - rejected / 60.0
        assert accept >= min_accept, f"SNR {snr}: only {accept:.0%} accepted"
        assert np.median(errs) < tol, (
            f"SNR {snr}: median error {np.median(errs):.3f} s")
        assert np.percentile(errs, 90) < 4 * tol, (
            f"SNR {snr}: 90th percentile {np.percentile(errs, 90):.3f} s")
        print(f"  AIC refinement, peak SNR {snr:4.1f}: accepted {accept:.0%}, "
              f"median |dt| = {np.median(errs) * 1000:.0f} ms, "
              f"90th = {np.percentile(errs, 90) * 1000:.0f} ms  OK")


def test_aic_declines_when_there_is_no_onset():
    """On noise alone the refinement must leave the analyst's reading alone.

    Without this test the AIC still returns its best change point in a window
    of pure noise, quietly moving a pick for no reason.
    """
    rng = np.random.default_rng(5)
    moved = 0
    for trial in range(60):
        tr = Trace(data=rng.normal(0.0, 1.0, 4000))
        tr.stats.sampling_rate = 100.0
        tr.stats.starttime = UTCDateTime(0)
        tr.stats.station = "AA"
        tr.stats.channel = "HHZ"
        got = _aic_refine(Stream([tr]), "AA", "HHZ", UTCDateTime(0) + 20.0,
                          half_window_s=0.6)
        if got is not None:
            moved += 1
    assert moved <= 6, f"{moved}/60 noise windows were 'refined'"
    print(f"  AIC on pure noise: {moved}/60 accepted (declines and keeps the "
          "analyst's reading)  OK")


def test_click_uncertainty_reflects_the_window():
    """A pick must carry the uncertainty its reading actually deserves."""
    stream, truth = _wavelet(25.0, seed=3)
    state = PickerState()
    state.reference_time = UTCDateTime(0)
    state.active_weight = 0
    state.refine_onset_aic = False
    state.t_start, state.t_end = 0.0, 600.0

    res = click_resolution_s(state)
    assert abs(res - 600.0 / HIT_GRID_NX) < 1e-9
    sel = {"selection": {"points": [{"x": 30.2, "curve_number": 0}]}}
    p = click_to_pick(sel, [stream[0]], state, state.reference_time, stream)
    assert p is not None
    assert abs(p.uncertainty_s - res) < 1e-6, (
        f"coarse click kept sigma = {p.uncertainty_s:.3f} s, expected {res:.3f} s")

    # ...and a zoomed view must not be penalised
    state.t_start, state.t_end = 28.0, 32.0
    p2 = click_to_pick(sel, [stream[0]], state, state.reference_time, stream)
    assert p2.uncertainty_s < 0.1, f"zoomed click sigma = {p2.uncertainty_s:.3f} s"

    # ...and with refinement on, the pick moves onto the onset and the
    # uncertainty falls to a quarter of the click window
    state.t_start, state.t_end = 0.0, 600.0
    state.refine_onset_aic = True
    p3 = click_to_pick(sel, [stream[0]], state, state.reference_time, stream)
    assert p3.meta.get("onset_refined") == "AIC"
    assert abs(float(p3.time - truth)) < 0.1, (
        f"refined pick {float(p3.time - truth):+.3f} s from the onset")
    assert p3.uncertainty_s < 0.3 * res
    print(f"  pick uncertainty: {res * 1000:.0f} ms raw over a 600 s window, "
          f"{p2.uncertainty_s * 1000:.0f} ms zoomed, "
          f"{p3.uncertainty_s * 1000:.0f} ms refined  OK")
