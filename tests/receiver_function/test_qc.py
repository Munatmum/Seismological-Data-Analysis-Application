"""
Unit tests for quality control.

The important behaviours here are the ones that protect the user from a silent wrong
answer: an unmeasurable SNR must fail rather than pass, outlier detection must not be
defeated by the outliers themselves, and an automatic rule must never overwrite a
decision a person made.

Run:  pytest tests/receiver_function/test_qc.py -v
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.receiver_function.core.qc import (                                # noqa: E402
    REASON_CODES,
    QCThresholds,
    apply_auto_rules,
    assess_rf,
    assess_trace,
    assess_trace_population,
    component_completeness,
    harmonic_decomposition,
    mad,
    mad_zscore,
    peak_signal_to_noise,
    signal_to_noise,
    snr_on_metric,
)
from modules.receiver_function.core.synthetics import (                        # noqa: E402
    LayeredModel,
    synthetic_rf,
)

DT = 0.05
ARRIVAL = 400            # sample index; 20 s of pre-arrival at dt = 0.05


def _record(snr: float = 10.0, npts: int = 1200, seed: int = 0) -> np.ndarray:
    """A trace with a controlled post-arrival to pre-arrival RMS ratio."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, npts)
    x[ARRIVAL:] *= snr
    return x


# ===========================================================================
# Signal-to-noise
# ===========================================================================

def test_snr_recovers_a_known_ratio():
    got = signal_to_noise(_record(snr=8.0), DT, ARRIVAL, noise_seconds=20.0,
                          signal_seconds=20.0)
    assert got == pytest.approx(8.0, rel=0.15)


def test_snr_is_infinite_for_a_silent_noise_window():
    x = np.zeros(1200)
    x[ARRIVAL:] = 1.0
    assert np.isinf(signal_to_noise(x, DT, ARRIVAL))


def test_unmeasurable_snr_returns_nan_and_fails_the_check():
    """
    A window too short to measure must not be scored as a pass. This is the classic
    silent failure: returning 0.0 or a default would quietly accept bad records.
    """
    x = np.random.default_rng(0).normal(size=200)
    assert np.isnan(signal_to_noise(x, DT, arrival_index=2))

    flags = assess_trace(1, {"Z": x, "N": x, "E": x}, DT, arrival_index=2)
    snr_flag = next(f for f in flags if f.code == "SNR_LOW")
    assert snr_flag.passed is False
    assert snr_flag.value is None
    assert "could not be measured" in snr_flag.detail


def test_snr_flag_carries_the_measured_value():
    x = _record(snr=12.0)
    flags = assess_trace(7, {"Z": x, "N": x, "E": x}, DT, ARRIVAL,
                         thresholds=QCThresholds(snr_metric="rms", min_snr=3.0))
    snr_flag = next(f for f in flags if f.code == "SNR_LOW")
    assert snr_flag.passed is True
    assert snr_flag.value == pytest.approx(12.0, rel=0.2)
    assert snr_flag.target_id == 7 and snr_flag.scope == "trace"
    assert "rms" in snr_flag.detail, "the flag must say which metric produced the number"


def test_the_flag_names_the_metric_it_used():
    """
    The two metrics are on different scales, so a stored value without its metric is
    uninterpretable later.
    """
    x = _record(snr=12.0)
    for metric in ("peak", "rms"):
        flags = assess_trace(7, {"Z": x, "N": x, "E": x}, DT, ARRIVAL,
                             thresholds=QCThresholds(snr_metric=metric, min_snr=2.0))
        detail = next(f for f in flags if f.code == "SNR_LOW").detail
        assert metric in detail, detail


def test_signal_window_length_changes_the_measured_snr():
    """
    Locks in the reason snr_signal_seconds defaults to 10 s and not 20 s. A short
    transient's RMS is diluted by a long window, so the same trace scores a lower SNR
    the longer the signal window is -- which would silently reject good records.
    """
    rng = np.random.default_rng(7)
    npts = 2000
    x = rng.normal(0.0, 0.02, npts)
    # A 1 s transient at the arrival, as a P pulse would be.
    pulse = np.hanning(int(1.0 / DT))
    x[ARRIVAL:ARRIVAL + pulse.size] += pulse

    scores = [signal_to_noise(x, DT, ARRIVAL, noise_seconds=20.0, signal_seconds=w)
              for w in (2.0, 5.0, 10.0, 20.0)]
    assert scores[0] > scores[1] > scores[2] > scores[3], scores
    assert scores[3] < 0.6 * scores[1], (
        f"a 20 s window should dilute the pulse markedly: {scores}")


def test_default_signal_window_is_shorter_than_the_noise_window():
    th = QCThresholds()
    assert th.snr_signal_seconds < th.snr_noise_seconds


def test_low_snr_fails():
    x = _record(snr=1.2)
    flags = assess_trace(2, {"Z": x, "N": x, "E": x}, DT, ARRIVAL,
                         thresholds=QCThresholds(snr_metric="rms", min_snr=3.0))
    assert next(f for f in flags if f.code == "SNR_LOW").passed is False


# ---------------------------------------------------------------------------
# The peak metric
#
# assess_trace measures peak-to-RMS by default. The tests below are why: an RMS ratio
# scores a transient by how long the window is, and a P arrival is a transient.
# ---------------------------------------------------------------------------


def _transient_record(amplitude: float = 1.0, noise: float = 0.02,
                      npts: int = 2000, seed: int = 7) -> np.ndarray:
    """Quiet noise with a one-second pulse at the arrival, as a P record looks."""
    x = np.random.default_rng(seed).normal(0.0, noise, npts)
    pulse = np.hanning(int(1.0 / DT)) * amplitude
    x[ARRIVAL:ARRIVAL + pulse.size] += pulse
    return x


def test_peak_snr_is_insensitive_to_the_signal_window_length():
    """
    The property the RMS ratio lacks. The signal window is a search span for the peak,
    so lengthening it past the arrival cannot change the score.
    """
    x = _transient_record()
    scores = [peak_signal_to_noise(x, DT, ARRIVAL, noise_seconds=20.0, signal_seconds=w)
              for w in (2.0, 5.0, 10.0, 20.0)]
    assert max(scores) == pytest.approx(min(scores), rel=1e-9), scores


def test_rms_snr_is_very_sensitive_to_it():
    """The same trace, the same windows, the other metric: a factor of three swing."""
    x = _transient_record()
    short = signal_to_noise(x, DT, ARRIVAL, noise_seconds=20.0, signal_seconds=2.0)
    long = signal_to_noise(x, DT, ARRIVAL, noise_seconds=20.0, signal_seconds=20.0)
    assert short > 2.5 * long, (short, long)


def test_the_rms_verdict_flips_on_the_window_length_alone_and_the_peak_verdict_does_not():
    """
    The case this metric is designed for.

    One record, one threshold, one arrival: only the analyst's choice of signal window
    differs. Under the RMS ratio that choice decides whether the record is accepted,
    which means the threshold was never really a statement about the data. Under the peak
    ratio the score does not move at all.
    """
    # A pulse twelve times the noise RMS: a good record by any standard.
    x = _transient_record(amplitude=0.35, noise=0.033)
    components = {"Z": x, "N": x, "E": x}

    def verdict(metric: str, window: float):
        flags = assess_trace(1, components, DT, ARRIVAL,
                             thresholds=QCThresholds(snr_metric=metric, min_snr=3.0,
                                                     snr_signal_seconds=window))
        flag = next(f for f in flags if f.code == "SNR_LOW")
        return flag.passed, flag.value

    rms_short, value_short = verdict("rms", 2.0)
    rms_long, value_long = verdict("rms", 20.0)
    assert rms_short is True and rms_long is False, (value_short, value_long)

    peak_short, peak_value_short = verdict("peak", 2.0)
    peak_long, peak_value_long = verdict("peak", 20.0)
    assert peak_short is True and peak_long is True
    assert peak_value_short == pytest.approx(peak_value_long, rel=1e-9)
    assert peak_value_short > 10.0, "the record really is clean"


def test_a_record_with_no_arrival_fails_on_peak_too():
    """The metric must still reject: pure noise scores near the white-noise expectation."""
    x = np.random.default_rng(3).normal(0.0, 0.033, 2000)
    flags = assess_trace(1, {"Z": x, "N": x, "E": x}, DT, ARRIVAL,
                         thresholds=QCThresholds(snr_metric="peak"))
    flag = next(f for f in flags if f.code == "SNR_LOW")
    assert flag.passed is False, flag.detail
    assert flag.value < 4.0


def test_peak_snr_handles_the_degenerate_windows_like_the_rms_one():
    x = np.zeros(1200)
    x[ARRIVAL:] = 1.0
    assert np.isinf(peak_signal_to_noise(x, DT, ARRIVAL))
    assert np.isnan(peak_signal_to_noise(np.random.default_rng(0).normal(size=200),
                                         DT, arrival_index=2))


def test_a_silent_noise_window_passes_rather_than_erroring():
    """Infinity means "signal, no measurable noise", which is a pass, not a failure."""
    x = np.zeros(1200)
    x[ARRIVAL:] = 1.0
    flag = next(f for f in assess_trace(1, {"Z": x, "N": x, "E": x}, DT, ARRIVAL)
                if f.code == "SNR_LOW")
    assert flag.passed is True
    assert flag.value is None and "silent" in flag.detail


def test_an_unknown_metric_is_refused_rather_than_guessed():
    x = _transient_record()
    with pytest.raises(ValueError, match="peak.*rms|rms.*peak"):
        snr_on_metric(x, DT, ARRIVAL, metric="signal-to-noise-ish")


def test_the_default_metric_and_threshold_travel_together():
    """
    A threshold chosen on one scale is meaningless on the other, so the default pair must
    stay consistent and both must be recorded in provenance.
    """
    th = QCThresholds()
    assert th.snr_metric == "peak"
    assert th.min_snr == pytest.approx(4.0)
    recorded = th.as_dict()
    assert recorded["snr_metric"] == "peak" and recorded["min_snr"] == pytest.approx(4.0)


# ===========================================================================
# Component completeness
# ===========================================================================

def test_three_good_components_pass():
    x = _record()
    ok, code = component_completeness({"Z": x, "N": x, "E": x})
    assert ok and code == ""


def test_missing_component_is_detected():
    x = _record()
    ok, code = component_completeness({"Z": x, "N": x})
    assert not ok and code == "COMPONENTS_MISSING"


def test_unequal_lengths_are_detected():
    ok, code = component_completeness({"Z": np.ones(100), "N": np.ones(99), "E": np.ones(100)})
    assert not ok and code == "COMPONENTS_UNEQUAL"


def test_nan_samples_are_detected():
    bad = np.ones(100)
    bad[5] = np.nan
    ok, code = component_completeness({"Z": bad, "N": np.ones(100), "E": np.ones(100)})
    assert not ok and code == "GAP_OR_NAN"


def test_flatline_component_is_detected():
    ok, code = component_completeness({"Z": np.zeros(100), "N": np.ones(100), "E": np.ones(100)})
    assert not ok and code == "FLATLINE"


def test_incomplete_record_short_circuits_further_checks():
    """No point measuring SNR on a record that is already unusable."""
    x = _record()
    flags = assess_trace(3, {"Z": x, "N": x}, DT, ARRIVAL)
    assert len(flags) == 1 and flags[0].code == "COMPONENTS_MISSING"


# ===========================================================================
# Robust outlier detection
# ===========================================================================

def test_mad_of_a_normal_sample_approximates_the_standard_deviation():
    x = np.random.default_rng(1).normal(0.0, 3.0, 20000)
    assert mad(x) == pytest.approx(3.0, rel=0.05)


def test_mad_is_zero_for_a_constant_population():
    assert mad(np.full(50, 7.0)) == 0.0
    assert np.allclose(mad_zscore(np.full(50, 7.0)), 0.0)


def test_outliers_cannot_hide_themselves_from_a_mad_threshold():
    """
    The reason for MAD rather than SD: with several extreme values present, an SD-based
    z-score inflates its own denominator until the outliers look normal. The robust
    score must still flag them.
    """
    values = np.concatenate([np.random.default_rng(2).normal(1.0, 0.1, 40),
                             np.array([50.0, 55.0, 60.0, 65.0])])
    sd_z = np.abs((values - values.mean()) / values.std())
    robust_z = np.abs(mad_zscore(values))

    assert sd_z[-4:].max() < 4.0, "precondition: SD-based scoring misses them"
    assert robust_z[-4:].min() > 20.0, "robust score must flag them clearly"


def test_population_flags_only_the_outliers():
    n = 200
    values = list(np.random.default_rng(3).normal(1.0, 0.05, n)) + [40.0, 45.0]
    ids = list(range(len(values)))
    flags = assess_trace_population(ids, values, QCThresholds(amplitude_mad_limit=6.0))
    failed = {f.target_id for f in flags if not f.passed}
    assert failed == {n, n + 1}, f"unexpected flags: {sorted(failed)}"
    assert all(f.code == "AMPLITUDE_OUTLIER" for f in flags)
    assert all(f.value is not None for f in flags), "the measured score must be stored"


# ===========================================================================
# Receiver-function checks
# ===========================================================================

def _good_rf():
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    return synthetic_rf(model, rayp=0.06, dt=DT, npts=1024, tshift=10.0,
                        gauss_a=2.5, conversion_gain=3.0)


def test_a_clean_receiver_function_passes_every_check():
    rf, time, _truth = _good_rf()
    flags = assess_rf(1, rf, time, variance_reduction=95.0, rms_ratio=0.2,
                      xcorr_with_stack=0.9)
    failed = [f.code for f in flags if not f.passed]
    assert failed == [], f"unexpected failures: {failed}"


def test_mistimed_direct_arrival_is_caught():
    """A receiver function whose peak is not at zero lag is mis-aligned."""
    rf, time, _truth = _good_rf()
    shifted = np.roll(rf, 120)              # 6 s
    flags = assess_rf(2, shifted, time)
    offset = next(f for f in flags if f.code == "RF_PEAK_OFFSET")
    assert offset.passed is False
    assert offset.value == pytest.approx(6.0, abs=0.2)


def test_noise_dominated_receiver_function_fails_dominance():
    """
    White noise must fail. The maximum of N Gaussian samples is itself ~sqrt(2 ln 2N)
    times their RMS, so any fixed threshold below about 4 would pass pure noise; the
    check scales its threshold with the trace length for exactly this reason.
    """
    _rf, time, _truth = _good_rf()
    for seed in range(8):
        noise = np.random.default_rng(seed).normal(0.0, 1.0, time.size)
        flag = next(f for f in assess_rf(3, noise, time) if f.code == "RF_PEAK_WEAK")
        assert flag.passed is False, f"seed {seed}: noise scored {flag.value:.2f}"


def test_dominance_threshold_scales_with_trace_length():
    """A longer trace has a higher noise maximum, so it needs a higher threshold."""
    thresholds = []
    for npts in (256, 4096):
        time = np.arange(npts) * DT - 10.0
        data = np.zeros(npts)
        data[int(10.0 / DT)] = 1.0
        flag = next(f for f in assess_rf(1, data, time) if f.code == "RF_PEAK_WEAK")
        thresholds.append(float(flag.detail.split("threshold ")[1].split(",")[0]))
    assert thresholds[1] > thresholds[0]


def test_a_real_receiver_function_clears_the_noise_threshold_comfortably():
    rf, time, _truth = _good_rf()
    flag = next(f for f in assess_rf(1, rf, time) if f.code == "RF_PEAK_WEAK")
    assert flag.passed and flag.value > 8.0


def test_poor_fit_metrics_are_flagged():
    rf, time, _truth = _good_rf()
    flags = assess_rf(4, rf, time, variance_reduction=10.0, rms_ratio=0.95,
                      xcorr_with_stack=0.05)
    failed = {f.code for f in flags if not f.passed}
    assert {"RF_FIT_POOR", "RF_RMS_HIGH", "RF_INCOHERENT"} <= failed


def test_non_finite_receiver_function_is_rejected_immediately():
    rf, time, _truth = _good_rf()
    rf[10] = np.inf
    flags = assess_rf(5, rf, time)
    assert len(flags) == 1 and flags[0].code == "GAP_OR_NAN" and not flags[0].passed


def test_optional_metrics_are_skipped_when_absent():
    rf, time, _truth = _good_rf()
    codes = {f.code for f in assess_rf(6, rf, time)}
    assert "RF_FIT_POOR" not in codes and "RF_INCOHERENT" not in codes


# ===========================================================================
# Automatic rules
# ===========================================================================

def _rows(n: int = 6):
    return [
        {"id": i, "magnitude": 6.0, "baz": 45.0 * i, "rms_ratio": 0.2,
         "variance_reduction": 90.0, "xcorr_with_stack": 0.8}
        for i in range(1, n + 1)
    ]


def test_all_good_rows_are_accepted():
    decisions, summary = apply_auto_rules(_rows(), QCThresholds())
    assert summary["accepted"] == 6 and summary["rejected"] == 0
    assert all(d.accepted for d in decisions)
    assert all(d.actor.startswith("auto:") for d in decisions)


def test_each_rule_rejects_for_its_own_reason():
    rows = _rows(4)
    rows[0]["magnitude"] = 4.0
    rows[1]["rms_ratio"] = 0.99
    rows[2]["variance_reduction"] = 5.0
    rows[3]["xcorr_with_stack"] = 0.01

    decisions, summary = apply_auto_rules(rows, QCThresholds())
    assert summary["rejected"] == 4
    reasons = {d.rf_id: d.reason for d in decisions}
    assert REASON_CODES["RF_MAGNITUDE_LOW"] in reasons[1]
    assert REASON_CODES["RF_RMS_HIGH"] in reasons[2]
    assert REASON_CODES["RF_FIT_POOR"] in reasons[3]
    assert REASON_CODES["RF_INCOHERENT"] in reasons[4]


def test_manual_decisions_are_never_overwritten():
    """
    The rule that matters most: a person kept this receiver function, so an automatic
    threshold sweep must leave it alone rather than silently rejecting it again.
    """
    rows = _rows(3)
    rows[0]["rms_ratio"] = 0.99                     # would otherwise be rejected
    decisions, summary = apply_auto_rules(rows, QCThresholds(), manual_ids=[1])

    assert summary["skipped_manual"] == 1
    assert all(d.rf_id != 1 for d in decisions), "a manually-decided RF was re-decided"
    assert summary["accepted"] == 2 and summary["rejected"] == 0


def test_back_azimuth_ranges_are_respected():
    rows = [{"id": 1, "baz": 10.0}, {"id": 2, "baz": 180.0}, {"id": 3, "baz": 355.0}]
    _d, summary = apply_auto_rules(rows, QCThresholds(baz_ranges=[(300.0, 60.0)]))
    assert summary["accepted"] == 2 and summary["rejected"] == 1


def test_back_azimuth_range_wrapping_through_north():
    rows = [{"id": i, "baz": b} for i, b in enumerate([350.0, 5.0, 100.0], start=1)]
    _d, summary = apply_auto_rules(rows, QCThresholds(baz_ranges=[(340.0, 20.0)]))
    assert summary["accepted"] == 2 and summary["rejected"] == 1


def test_missing_back_azimuth_is_rejected_when_a_range_is_set():
    """An unknown back-azimuth cannot be shown to be inside the range, so it is out."""
    _d, summary = apply_auto_rules([{"id": 1, "baz": None}],
                                   QCThresholds(baz_ranges=[(0.0, 90.0)]))
    assert summary["rejected"] == 1


def test_missing_metrics_do_not_trigger_rejection():
    """A metric that was never computed is not evidence of a bad trace."""
    _d, summary = apply_auto_rules([{"id": 1, "magnitude": 6.0}], QCThresholds())
    assert summary["accepted"] == 1


# ===========================================================================
# Harmonic decomposition
# ===========================================================================

def test_isotropic_gather_puts_all_energy_in_the_constant_term():
    rf, _time, _truth = _good_rf()
    bazs = np.linspace(0, 350, 24)
    out = harmonic_decomposition([rf] * 24, bazs)
    assert np.allclose(out["constant"], rf, atol=1e-8)
    assert np.max(np.abs(out["cos1"])) < 1e-8
    assert np.max(np.abs(out["residual_rms"])) < 1e-8


def test_a_planted_two_theta_signal_is_recovered():
    rf, _time, _truth = _good_rf()
    bazs = np.linspace(0, 350, 36)
    amp = 0.3
    gather = [rf + amp * np.cos(2 * np.deg2rad(b)) * rf for b in bazs]
    out = harmonic_decomposition(gather, bazs, n_terms=2)
    assert np.allclose(out["constant"], rf, atol=1e-6)
    assert np.allclose(out["cos2"], amp * rf, atol=1e-6)
    assert np.max(np.abs(out["sin2"])) < 1e-6


def test_underdetermined_decomposition_raises_rather_than_returning_noise():
    rf, _time, _truth = _good_rf()
    with pytest.raises(ValueError, match="needs at least"):
        harmonic_decomposition([rf, rf, rf], [0.0, 90.0, 180.0], n_terms=2)


def test_mismatched_baz_count_raises():
    rf, _time, _truth = _good_rf()
    with pytest.raises(ValueError, match="back-azimuths"):
        harmonic_decomposition([rf, rf], [0.0])


def test_thresholds_round_trip_through_a_dict():
    th = QCThresholds(min_snr=4.5, baz_ranges=[(0.0, 90.0)])
    d = th.as_dict()
    assert d["min_snr"] == 4.5 and d["baz_ranges"] == [(0.0, 90.0)]
    assert set(d) >= {"min_snr", "max_rms_ratio", "min_magnitude"}
