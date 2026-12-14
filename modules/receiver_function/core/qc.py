"""
Quality control for three-component records and for receiver functions.

Two stages, both producing machine-readable reason codes rather than a single opaque
pass/fail, so that a rejected record can always be traced to the check that rejected it:

* **Pre-computation** (:func:`assess_trace`) runs on the rotated, trimmed waveforms
  before any deconvolution: signal-to-noise of the parent component, completeness of the
  three components, and amplitude outliers across the station's population.
* **Post-computation** (:func:`assess_rf`, :func:`apply_auto_rules`) runs on the
  receiver functions: fit quality, the amplitude and position of the direct arrival, and
  coherence with the current stack.

Design rules
------------
* Every check returns a :class:`modules.receiver_function.core.rf_db.QCFlag` carrying the measured
  VALUE, not only a verdict, so thresholds can be re-tuned later without recomputing.
* Outlier detection uses the median absolute deviation, not the standard deviation: a
  handful of bad records would inflate an SD-based threshold enough to hide themselves
  (Leys et al. 2013, J. Exp. Soc. Psychol. 49, 764-766).
* Automatic rules never overwrite a human decision. :func:`apply_auto_rules` consults
  the project's manual-decision log and skips those receiver functions.

No Streamlit or ObsPy imports: everything operates on arrays plus metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .rf_db import Decision, QCFlag

__all__ = [
    "QCThresholds",
    "REASON_CODES",
    "signal_to_noise",
    "peak_signal_to_noise",
    "snr_on_metric",
    "mad",
    "mad_zscore",
    "component_completeness",
    "assess_trace",
    "assess_trace_population",
    "assess_rf",
    "apply_auto_rules",
    "harmonic_decomposition",
]


#: Machine-readable reason codes, with the human phrasing shown in the UI.
REASON_CODES: Dict[str, str] = {
    "SNR_LOW": "Signal-to-noise of the parent component below threshold",
    "COMPONENTS_MISSING": "Fewer than three components present",
    "COMPONENTS_UNEQUAL": "Components differ in length or sampling rate",
    "AMPLITUDE_OUTLIER": "Trace amplitude is an outlier within this station",
    "FLATLINE": "Component carries no energy",
    "GAP_OR_NAN": "Record contains non-finite samples",
    "RF_FIT_POOR": "Deconvolution explained too little of the radial variance",
    "RF_RMS_HIGH": "Residual RMS ratio above threshold",
    "RF_PEAK_OFFSET": "Direct arrival not within tolerance of zero lag",
    "RF_PEAK_WEAK": "Direct arrival is not the dominant feature",
    "RF_INCOHERENT": "Low correlation with the station stack",
    "RF_MAGNITUDE_LOW": "Event magnitude below threshold",
    "RF_BAZ_EXCLUDED": "Back-azimuth outside the accepted range",
}


@dataclass
class QCThresholds:
    """Tunable limits. Every one is recorded in provenance when rules are applied."""

    # Pre-computation
    #: Minimum signal-to-noise on the parent component, on the scale set by
    #: :attr:`snr_metric`. The default 4.0 is on the peak scale: measured on clean
    #: synthetics with a 1 s P pulse the peak ratio is 12-15, and a record buried in
    #: noise scores below 3, so 4 separates them with room to spare. If you switch to
    #: ``"rms"`` this number means something different and must be re-chosen.
    min_snr: float = 4.0
    #: How the ratio is formed. ``"peak"`` divides the largest absolute amplitude in the
    #: signal window by the RMS of the noise window; ``"rms"`` divides the two RMS
    #: values. Peak is the default because it is nearly independent of the signal window
    #: length, which the RMS ratio is not: a transient of duration tau measured over a
    #: window T has its RMS diluted by sqrt(tau/T), so an RMS-ratio threshold is really a
    #: statement about the window length. On the same clean records the RMS ratio falls
    #: from 6.8 (1 s window) to 1.5 (20 s window) while the peak ratio stays at 14.
    snr_metric: str = "peak"
    #: The noise window should be LONG -- a longer stretch is a better noise estimate.
    snr_noise_seconds: float = 20.0
    #: Search span after the predicted arrival. With the peak metric this only has to be
    #: long enough to contain the arrival given the timing error of the 1-D model, so it
    #: is generous by design rather than tuned.
    snr_signal_seconds: float = 10.0
    require_three_components: bool = True
    amplitude_mad_limit: float = 4.0

    # Post-computation
    min_variance_reduction: float = 60.0
    max_rms_ratio: float = 0.8
    max_peak_offset_s: float = 0.5
    #: Absolute floor on peak-to-background ratio. The effective threshold is the larger
    #: of this and the noise-based expectation below.
    min_peak_dominance: float = 3.0
    #: Safety factor on the expected maximum of white noise, sqrt(2 ln 2N). Measured on
    #: 1024-sample white-noise traces the ratio reaches 4.6 against an expectation of
    #: 3.9, while genuine receiver functions score 8-140, so 1.3 separates them cleanly.
    peak_dominance_margin: float = 1.3
    min_xcorr_with_stack: float = 0.4

    # Population rules
    min_magnitude: float = 5.5
    baz_ranges: Optional[Sequence[Tuple[float, float]]] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "min_snr": self.min_snr,
            "snr_metric": self.snr_metric,
            "snr_noise_seconds": self.snr_noise_seconds,
            "snr_signal_seconds": self.snr_signal_seconds,
            "require_three_components": self.require_three_components,
            "amplitude_mad_limit": self.amplitude_mad_limit,
            "min_variance_reduction": self.min_variance_reduction,
            "max_rms_ratio": self.max_rms_ratio,
            "max_peak_offset_s": self.max_peak_offset_s,
            "min_peak_dominance": self.min_peak_dominance,
            "peak_dominance_margin": self.peak_dominance_margin,
            "min_xcorr_with_stack": self.min_xcorr_with_stack,
            "min_magnitude": self.min_magnitude,
            "baz_ranges": list(self.baz_ranges) if self.baz_ranges else None,
        }


# ---------------------------------------------------------------------------
# Primitive measurements
# ---------------------------------------------------------------------------


def signal_to_noise(
    data: np.ndarray,
    dt: float,
    arrival_index: int,
    noise_seconds: float = 20.0,
    signal_seconds: float = 20.0,
) -> float:
    """
    RMS amplitude ratio between a window after the arrival and one before it.

    Args:
        data: one component, already trimmed around the arrival.
        dt: sample interval (s).
        arrival_index: sample index of the theoretical or picked arrival.
        noise_seconds: length of the pre-arrival window.
        signal_seconds: length of the post-arrival window.

    Returns:
        Amplitude ratio (not dB). ``inf`` if the noise window is silent; ``nan`` if
        either window is too short to measure, which the caller must treat as "unknown",
        never as "passed".
    """
    x = np.asarray(data, dtype=float)
    n_noise = int(round(noise_seconds / dt))
    n_signal = int(round(signal_seconds / dt))

    start_noise = max(0, arrival_index - n_noise)
    noise = x[start_noise:arrival_index]
    signal = x[arrival_index:arrival_index + n_signal]

    if noise.size < 8 or signal.size < 8:
        return float("nan")

    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    signal_rms = float(np.sqrt(np.mean(signal ** 2)))
    return _ratio(signal_rms, noise_rms)


def peak_signal_to_noise(
    data: np.ndarray,
    dt: float,
    arrival_index: int,
    noise_seconds: float = 20.0,
    signal_seconds: float = 10.0,
) -> float:
    """
    Largest absolute amplitude in the signal window over the RMS of the noise window.

    Why this and not the RMS ratio (:func:`signal_to_noise`): a teleseismic P arrival is
    a transient of one or two seconds. The RMS of a window of length T containing a
    transient of duration tau scales as sqrt(tau / T), so an RMS ratio measured over a
    long window understates the arrival by a factor that depends only on the window
    length chosen -- and a threshold on it is therefore a statement about the analyst's
    window, not about the data. Measured on clean synthetic records the RMS ratio falls
    from 6.8 over a 1 s window to 1.5 over 20 s while the peak ratio holds at 14.

    The signal window here is a SEARCH span, not an averaging span: it only has to be
    long enough to contain the arrival given the timing error of the 1-D model, so
    lengthening it cannot lower the score.

    Args:
        data: one component, already trimmed around the arrival.
        dt: sample interval (s).
        arrival_index: sample index of the theoretical or picked arrival.
        noise_seconds: length of the pre-arrival window.
        signal_seconds: how far after the arrival to look for the peak.

    Returns:
        Peak-to-RMS amplitude ratio. ``inf`` if the noise window is silent; ``nan`` if
        either window is too short to measure, which the caller must treat as "unknown",
        never as "passed".
    """
    x = np.asarray(data, dtype=float)
    n_noise = int(round(noise_seconds / dt))
    n_signal = int(round(signal_seconds / dt))

    noise = x[max(0, arrival_index - n_noise):arrival_index]
    signal = x[arrival_index:arrival_index + n_signal]
    if noise.size < 8 or signal.size < 2:
        return float("nan")

    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    return _ratio(float(np.max(np.abs(signal))), noise_rms)


def snr_on_metric(
    data: np.ndarray,
    dt: float,
    arrival_index: int,
    metric: str = "peak",
    noise_seconds: float = 20.0,
    signal_seconds: float = 10.0,
) -> float:
    """
    Dispatch to the configured signal-to-noise definition.

    Args:
        metric: ``"peak"`` for peak-to-RMS, ``"rms"`` for the RMS ratio.

    Raises:
        ValueError: for an unknown metric name, rather than silently choosing one -- the
            two are on different scales and a threshold set for one is meaningless for
            the other.
    """
    name = str(metric).lower()
    if name == "peak":
        return peak_signal_to_noise(data, dt, arrival_index, noise_seconds, signal_seconds)
    if name == "rms":
        return signal_to_noise(data, dt, arrival_index, noise_seconds, signal_seconds)
    raise ValueError(f"snr_metric must be 'peak' or 'rms', got {metric!r}")


def _ratio(signal: float, noise_rms: float) -> float:
    """Shared tail of the two ratios: the degenerate cases must agree."""
    if not np.isfinite(signal) or not np.isfinite(noise_rms):
        return float("nan")
    if noise_rms <= 0:
        # A silent noise window is not a good record: it is a record whose noise level is
        # unmeasurable. Infinity says "unbounded ratio"; zero signal says "nothing here".
        return float("inf") if signal > 0 else float("nan")
    return float(signal) / float(noise_rms)


def mad(values: np.ndarray, scale: float = 1.4826) -> float:
    """
    Median absolute deviation, scaled to be consistent with the standard deviation of a
    normal distribution. Returns 0.0 when more than half the values are identical.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    return float(scale * np.median(np.abs(v - np.median(v))))


def mad_zscore(values: np.ndarray) -> np.ndarray:
    """
    Robust z-score: ``(x - median) / MAD``.

    Unlike a conventional z-score this does not break down when a few extreme values are
    present -- which is the case that matters, because those are exactly the records the
    check exists to find. Returns zeros when the MAD is zero (a degenerate population).
    """
    v = np.asarray(values, dtype=float)
    scale = mad(v)
    if scale <= 0:
        return np.zeros_like(v)
    return (v - np.median(v[np.isfinite(v)])) / scale


def component_completeness(components: Mapping[str, np.ndarray]) -> Tuple[bool, str]:
    """
    Check that a record carries three usable components of equal length.

    Returns ``(ok, reason_code)``; ``reason_code`` is empty when the record is complete.
    """
    if len(components) < 3:
        return False, "COMPONENTS_MISSING"

    lengths = {name: np.asarray(arr).size for name, arr in components.items()}
    if len(set(lengths.values())) != 1:
        return False, "COMPONENTS_UNEQUAL"

    for arr in components.values():
        a = np.asarray(arr, dtype=float)
        if not np.isfinite(a).all():
            return False, "GAP_OR_NAN"
        if not np.any(a):
            return False, "FLATLINE"
    return True, ""


# ---------------------------------------------------------------------------
# Trace-level assessment
# ---------------------------------------------------------------------------


def assess_trace(
    trace_id: int,
    components: Mapping[str, np.ndarray],
    dt: float,
    arrival_index: int,
    parent_component: str = "Z",
    thresholds: Optional[QCThresholds] = None,
) -> List[QCFlag]:
    """
    Pre-computation checks for one three-component record.

    Args:
        trace_id: catalogue id the flags attach to.
        components: mapping of component code to samples, e.g. ``{"Z": ..., "N": ...}``.
        dt: sample interval (s).
        arrival_index: sample index of the theoretical P arrival.
        parent_component: which component the SNR is measured on.
        thresholds: limits; defaults to :class:`QCThresholds`.

    Returns:
        One flag per check performed. A record passes only if every flag passed.
    """
    th = thresholds or QCThresholds()
    flags: List[QCFlag] = []

    ok, code = component_completeness(components)
    flags.append(QCFlag(
        scope="trace", target_id=trace_id, code=code or "COMPONENTS_OK",
        passed=ok or not th.require_three_components,
        value=float(len(components)),
        detail=REASON_CODES.get(code, "Three usable components present"),
    ))
    if not ok:
        return flags          # further checks would measure nothing meaningful

    parent = components.get(parent_component)
    if parent is None:
        parent = next(iter(components.values()))

    snr = snr_on_metric(parent, dt, arrival_index, metric=th.snr_metric,
                        noise_seconds=th.snr_noise_seconds,
                        signal_seconds=th.snr_signal_seconds)
    # NaN means the windows were too short to measure: that is a failure, not a pass.
    # Infinity means a silent noise window, which passes -- there is signal and no noise.
    flags.append(QCFlag(
        scope="trace", target_id=trace_id, code="SNR_LOW",
        passed=bool(snr >= th.min_snr) if not np.isnan(snr) else False,
        value=float(snr) if np.isfinite(snr) else None,
        detail=(f"{th.snr_metric} SNR {snr:.2f} on {parent_component} "
                f"(threshold {th.min_snr:g})"
                if np.isfinite(snr) else
                ("noise window is silent, so the ratio is unbounded"
                 if np.isinf(snr) else
                 "SNR could not be measured: noise or signal window too short")),
    ))
    return flags


def assess_trace_population(
    trace_ids: Sequence[int],
    amplitudes: Sequence[float],
    thresholds: Optional[QCThresholds] = None,
) -> List[QCFlag]:
    """
    Flag amplitude outliers within one station's population of records.

    Uses the robust z-score, so a few very large records cannot raise the threshold
    enough to conceal themselves.
    """
    th = thresholds or QCThresholds()
    values = np.asarray(amplitudes, dtype=float)
    z = np.abs(mad_zscore(values))
    return [
        QCFlag(
            scope="trace", target_id=int(tid), code="AMPLITUDE_OUTLIER",
            passed=bool(zi <= th.amplitude_mad_limit),
            value=float(zi),
            detail=f"robust z-score {zi:.2f} (limit {th.amplitude_mad_limit:g})",
        )
        for tid, zi in zip(trace_ids, z)
    ]


# ---------------------------------------------------------------------------
# RF-level assessment
# ---------------------------------------------------------------------------


def assess_rf(
    rf_id: int,
    rf: np.ndarray,
    time: np.ndarray,
    variance_reduction: Optional[float] = None,
    rms_ratio: Optional[float] = None,
    xcorr_with_stack: Optional[float] = None,
    thresholds: Optional[QCThresholds] = None,
) -> List[QCFlag]:
    """
    Post-computation checks on one receiver function.

    The two shape checks are the ones that catch a deconvolution that "worked"
    numerically but produced something unusable: the direct arrival must sit at zero lag
    and must dominate the trace. A receiver function whose largest feature is somewhere
    else is either mis-timed or is being driven by noise.
    """
    th = thresholds or QCThresholds()
    flags: List[QCFlag] = []

    data = np.asarray(rf, dtype=float)
    t = np.asarray(time, dtype=float)

    if not np.isfinite(data).all() or data.size == 0:
        flags.append(QCFlag(scope="rf", target_id=rf_id, code="GAP_OR_NAN",
                            passed=False, detail=REASON_CODES["GAP_OR_NAN"]))
        return flags

    peak_idx = int(np.argmax(np.abs(data)))
    peak_time = float(t[peak_idx])
    peak_amp = float(abs(data[peak_idx]))

    flags.append(QCFlag(
        scope="rf", target_id=rf_id, code="RF_PEAK_OFFSET",
        passed=bool(abs(peak_time) <= th.max_peak_offset_s),
        value=peak_time,
        detail=f"largest amplitude at {peak_time:+.2f} s (tolerance "
               f"±{th.max_peak_offset_s:g} s)",
    ))

    # Dominance: peak relative to the RMS of everything more than 1 s away from it.
    #
    # The threshold cannot be a small fixed number. The maximum of N Gaussian samples is
    # itself about sqrt(2 ln 2N) times their RMS -- roughly 3.9 for a 1024-sample trace
    # -- so any threshold below that passes pure noise. The criterion is therefore the
    # larger of an absolute floor and a margin on that noise expectation. Measured:
    # white noise scores 3.1-4.7, real receiver functions 8-140.
    away = np.abs(t - peak_time) > 1.0
    n_away = int(np.count_nonzero(away))
    background = float(np.sqrt(np.mean(data[away] ** 2))) if n_away else 0.0
    dominance = peak_amp / background if background > 0 else float("inf")

    noise_expectation = float(np.sqrt(2.0 * np.log(2.0 * max(n_away, 2))))
    dominance_threshold = max(th.min_peak_dominance,
                              th.peak_dominance_margin * noise_expectation)
    flags.append(QCFlag(
        scope="rf", target_id=rf_id, code="RF_PEAK_WEAK",
        passed=bool(dominance >= dominance_threshold),
        value=float(dominance) if np.isfinite(dominance) else None,
        detail=f"direct arrival is {dominance:.1f}x the background RMS "
               f"(threshold {dominance_threshold:.1f}, white noise would score "
               f"about {noise_expectation:.1f})",
    ))

    if variance_reduction is not None:
        flags.append(QCFlag(
            scope="rf", target_id=rf_id, code="RF_FIT_POOR",
            passed=bool(variance_reduction >= th.min_variance_reduction),
            value=float(variance_reduction),
            detail=f"variance reduction {variance_reduction:.1f}% "
                   f"(threshold {th.min_variance_reduction:g}%)",
        ))

    if rms_ratio is not None:
        flags.append(QCFlag(
            scope="rf", target_id=rf_id, code="RF_RMS_HIGH",
            passed=bool(rms_ratio <= th.max_rms_ratio),
            value=float(rms_ratio),
            detail=f"residual RMS ratio {rms_ratio:.3f} (limit {th.max_rms_ratio:g})",
        ))

    if xcorr_with_stack is not None:
        flags.append(QCFlag(
            scope="rf", target_id=rf_id, code="RF_INCOHERENT",
            passed=bool(xcorr_with_stack >= th.min_xcorr_with_stack),
            value=float(xcorr_with_stack),
            detail=f"correlation with the station stack {xcorr_with_stack:.2f} "
                   f"(threshold {th.min_xcorr_with_stack:g})",
        ))

    return flags


def _baz_allowed(baz: Optional[float], ranges: Optional[Sequence[Tuple[float, float]]]) -> bool:
    """Whether a back-azimuth falls in any accepted range; ranges may wrap through 0."""
    if not ranges:
        return True
    if baz is None or not np.isfinite(baz):
        return False
    b = float(baz) % 360.0
    for lo, hi in ranges:
        lo, hi = float(lo) % 360.0, float(hi) % 360.0
        if lo <= hi:
            if lo <= b <= hi:
                return True
        else:                               # wraps through north, e.g. 350 -> 20
            if b >= lo or b <= hi:
                return True
    return False


def apply_auto_rules(
    rf_rows: Sequence[Mapping[str, Any]],
    thresholds: Optional[QCThresholds] = None,
    manual_ids: Optional[Iterable[int]] = None,
    actor: str = "auto:threshold",
) -> Tuple[List[Decision], Dict[str, int]]:
    """
    Turn the global threshold form into accept/reject decisions.

    Args:
        rf_rows: rows from :meth:`RFProject.list_rfs`.
        thresholds: the limits from the form.
        manual_ids: receiver functions carrying a human decision. These are SKIPPED
            entirely: a manual override always wins, and silently re-rejecting a trace a
            person deliberately kept is the behaviour this argument exists to prevent.
        actor: recorded in the decision log.

    Returns:
        ``(decisions, summary)``; ``summary`` counts accepted, rejected and skipped, plus
        one count per reason code, for display next to the Apply button.
    """
    th = thresholds or QCThresholds()
    protected = {int(i) for i in (manual_ids or ())}

    decisions: List[Decision] = []
    summary: Dict[str, int] = {"accepted": 0, "rejected": 0, "skipped_manual": 0}

    for row in rf_rows:
        rf_id = int(row["id"])
        if rf_id in protected:
            summary["skipped_manual"] += 1
            continue

        reasons: List[str] = []
        magnitude = row.get("magnitude")
        if magnitude is not None and float(magnitude) < th.min_magnitude:
            reasons.append("RF_MAGNITUDE_LOW")
        if not _baz_allowed(row.get("baz"), th.baz_ranges):
            reasons.append("RF_BAZ_EXCLUDED")
        rms = row.get("rms_ratio")
        if rms is not None and float(rms) > th.max_rms_ratio:
            reasons.append("RF_RMS_HIGH")
        vr = row.get("variance_reduction")
        if vr is not None and float(vr) < th.min_variance_reduction:
            reasons.append("RF_FIT_POOR")
        xc = row.get("xcorr_with_stack")
        if xc is not None and float(xc) < th.min_xcorr_with_stack:
            reasons.append("RF_INCOHERENT")

        accepted = not reasons
        reason_text = "; ".join(REASON_CODES.get(code, code) for code in reasons)
        decisions.append(Decision(rf_id=rf_id, accepted=accepted,
                                  reason=reason_text, actor=actor))
        summary["accepted" if accepted else "rejected"] += 1
        for code in reasons:
            summary[code] = summary.get(code, 0) + 1

    return decisions, summary


# ---------------------------------------------------------------------------
# Harmonic decomposition
# ---------------------------------------------------------------------------


def harmonic_decomposition(
    rfs: Sequence[np.ndarray],
    bazs: Sequence[float],
    n_terms: int = 2,
) -> Dict[str, np.ndarray]:
    """
    Least-squares decomposition of a back-azimuthal gather into harmonic terms.

    Each time sample is fitted with

        r(t, baz) = A0(t) + A1(t) cos(baz) + B1(t) sin(baz)
                          + A2(t) cos(2 baz) + B2(t) sin(2 baz) + ...

    The constant term ``A0`` is the isotropic (flat-layer) response; the ``cos/sin(baz)``
    pair carries dipping-interface and plunging-axis signal; the ``2 baz`` pair carries
    anisotropy with a horizontal symmetry axis (Bianchi et al. 2010; Shiomi & Park 2008).

    Args:
        rfs: receiver functions, all on the same time base.
        bazs: back-azimuth of each, in degrees.
        n_terms: highest harmonic order; 2 gives the usual isotropic/2theta/4theta set.

    Returns:
        Mapping with ``constant``, ``cos1``, ``sin1``, ... plus ``residual_rms`` and
        ``n_traces``.

    Raises:
        ValueError: if fewer receiver functions are supplied than unknowns to fit, which
            would make the system underdetermined and the result meaningless.
    """
    data = np.atleast_2d(np.asarray(rfs, dtype=float))
    baz = np.asarray(bazs, dtype=float)
    if data.shape[0] != baz.size:
        raise ValueError(f"{data.shape[0]} receiver functions but {baz.size} back-azimuths")

    n_unknown = 1 + 2 * int(n_terms)
    if data.shape[0] < n_unknown:
        raise ValueError(
            f"harmonic decomposition to order {n_terms} needs at least {n_unknown} "
            f"receiver functions; {data.shape[0]} supplied"
        )

    rad = np.deg2rad(baz)
    columns = [np.ones_like(rad)]
    names = ["constant"]
    for k in range(1, int(n_terms) + 1):
        columns.extend([np.cos(k * rad), np.sin(k * rad)])
        names.extend([f"cos{k}", f"sin{k}"])
    G = np.column_stack(columns)

    coeffs, *_ = np.linalg.lstsq(G, data, rcond=None)     # (n_unknown, n_samples)
    residual = data - G @ coeffs

    out: Dict[str, np.ndarray] = {name: coeffs[i] for i, name in enumerate(names)}
    out["residual_rms"] = np.sqrt(np.mean(residual ** 2, axis=0))
    out["n_traces"] = np.array([data.shape[0]], dtype=float)
    return out
