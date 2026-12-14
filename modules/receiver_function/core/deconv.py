"""
Receiver-function deconvolution.

Three independent estimators of the source-equalised response, implemented natively on
NumPy/SciPy so that every step is inspectable and testable:

1. :func:`waterlevel_deconvolve`  -- frequency-domain division with a water-level
   stabiliser (Clayton & Wiggins 1976; Ammon 1991, BSSA 81, 2504-2510).
2. :func:`iterative_deconvolve`   -- time-domain iterative pulse stripping
   (Ligorria & Ammon 1999, BSSA 89, 1395-1400), after Kikuchi & Kanamori (1982).
3. :func:`multitaper_deconvolve`  -- damped spectral division averaged over Slepian
   tapers (Park & Levin 2000, GJI 111, 111-129; Thomson 1982, Proc. IEEE 70, 1055).

Conventions used throughout
---------------------------
* **Numerator / denominator.** The numerator is the converted-wave component (R, T, Q
  or SV); the denominator is the parent component (Z or L). Both are plain 1-D arrays
  of equal length sampled at ``dt``.
* **Gaussian width.** The low-pass is ``G(w) = exp(-w^2 / (4 a^2))`` with ``a`` in Hz,
  the parameterisation of Langston (1979). The corresponding -3 dB corner is
  ``f_c ~ a / pi`` and the pulse width scales as ``1/a``; a = 1.0 gives roughly 1.2 Hz
  of usable bandwidth, a = 2.5 roughly 3 Hz.
* **Time origin.** ``tshift`` seconds of the result precede the direct P arrival, so the
  returned time axis runs from ``-tshift``. The shift is applied as an exact linear
  phase ramp in the frequency domain, never by rolling samples, so it stays correct for
  a non-integer number of samples.
* **Amplitude.** All three methods are normalised so that deconvolving the parent
  component by itself yields a unit-amplitude Gaussian pulse at t = 0. RF amplitudes are
  therefore directly comparable between methods and between stations.

Nothing here imports Streamlit, ObsPy or the project database.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal.windows import dpss

__all__ = [
    "DeconvolutionResult",
    "METHODS",
    "gaussian_filter_spectrum",
    "apply_gaussian",
    "next_fast_len",
    "waterlevel_deconvolve",
    "iterative_deconvolve",
    "multitaper_deconvolve",
    "deconvolve",
    "variance_reduction",
]

METHODS: Tuple[str, ...] = ("waterlevel", "iterative", "multitaper")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class DeconvolutionResult:
    """Output of any of the three estimators."""

    rf: np.ndarray                       # receiver function, same length as the input
    time: np.ndarray                     # seconds relative to the direct P arrival
    dt: float
    method: str
    gauss_a: float
    #: Percent of the numerator variance explained by the predicted trace.
    variance_reduction: float = float("nan")
    #: RMS of the residual divided by RMS of the (Gaussian-filtered) numerator.
    rms_ratio: float = float("nan")
    n_iterations: int = 0
    parameters: Dict[str, float] = field(default_factory=dict)
    #: Per-frequency uncertainty, multitaper only.
    sigma: Optional[np.ndarray] = None

    @property
    def peak_amplitude(self) -> float:
        return float(np.max(np.abs(self.rf))) if self.rf.size else float("nan")

    @property
    def t0(self) -> float:
        """Time of the first sample (negative: the pre-arrival window)."""
        return float(self.time[0]) if self.time.size else 0.0


# ---------------------------------------------------------------------------
# Shared spectral helpers
# ---------------------------------------------------------------------------


def next_fast_len(n: int) -> int:
    """Next power of two at or above ``n`` (FFT length for linear convolution)."""
    return int(2 ** np.ceil(np.log2(max(int(n), 1))))


def gaussian_filter_spectrum(freqs_rad: np.ndarray, gauss_a: float) -> np.ndarray:
    """
    Langston (1979) Gaussian low-pass evaluated on angular frequency:

        G(w) = exp( -w^2 / (4 a^2) )

    Args:
        freqs_rad: angular frequency (rad/s), e.g. ``2*pi*np.fft.rfftfreq(n, dt)``.
        gauss_a: Gaussian width parameter in Hz; larger keeps more high frequency.
    """
    a = float(gauss_a)
    if a <= 0:
        raise ValueError(f"gauss_a must be positive, got {a}")
    w = np.asarray(freqs_rad, dtype=float)
    return np.exp(-(w ** 2) / (4.0 * a * a))


def apply_gaussian(x: np.ndarray, dt: float, gauss_a: float, nfft: Optional[int] = None) -> np.ndarray:
    """Zero-phase Gaussian low-pass of a real series, preserving its length."""
    x = np.asarray(x, dtype=float)
    n = x.size
    nf = int(nfft or next_fast_len(2 * n))
    w = 2.0 * np.pi * np.fft.rfftfreq(nf, d=dt)
    spec = np.fft.rfft(x, n=nf) * gaussian_filter_spectrum(w, gauss_a)
    return np.fft.irfft(spec, n=nf)[:n]


def _phase_shift(spec: np.ndarray, freqs_rad: np.ndarray, tshift: float) -> np.ndarray:
    """
    Delay a spectrum by ``tshift`` seconds: multiply by ``exp(-i w t)``.

    Exact for non-integer sample shifts, unlike np.roll.
    """
    return spec * np.exp(-1j * np.asarray(freqs_rad) * float(tshift))


def _validate_pair(numerator: np.ndarray, denominator: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    num = np.asarray(numerator, dtype=float).ravel()
    den = np.asarray(denominator, dtype=float).ravel()
    if num.size != den.size:
        raise ValueError(f"numerator and denominator must have equal length "
                         f"({num.size} vs {den.size})")
    if num.size < 16:
        raise ValueError(f"traces too short to deconvolve (n={num.size})")
    if not np.isfinite(num).all() or not np.isfinite(den).all():
        raise ValueError("numerator/denominator contain non-finite samples")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if not np.any(den):
        raise ValueError("denominator is identically zero")
    return num, den


def variance_reduction(observed: np.ndarray, predicted: np.ndarray) -> float:
    """
    Percent variance of ``observed`` explained by ``predicted``:

        VR = 100 * (1 - sum((obs - pred)^2) / sum(obs^2))

    100 is a perfect fit; 0 is no better than predicting zero; negative is worse.
    """
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    denom = float(np.sum(obs ** 2))
    if denom <= 0:
        return float("nan")
    return float(100.0 * (1.0 - np.sum((obs - pred) ** 2) / denom))


def _convolve_same(a: np.ndarray, b: np.ndarray, nfft: int, n_out: int, dt: float) -> np.ndarray:
    """Linear convolution of two series, truncated to ``n_out`` samples, scaled by dt."""
    spec = np.fft.rfft(a, n=nfft) * np.fft.rfft(b, n=nfft)
    return np.fft.irfft(spec, n=nfft)[:n_out] * dt


# ---------------------------------------------------------------------------
# 1. Water-level frequency-domain deconvolution
# ---------------------------------------------------------------------------


def waterlevel_deconvolve(
    numerator: np.ndarray,
    denominator: np.ndarray,
    dt: float,
    gauss_a: float = 2.5,
    water_level: float = 0.01,
    tshift: float = 10.0,
) -> DeconvolutionResult:
    """
    Frequency-domain deconvolution stabilised by a water level.

    The spectral division

        H(w) = N(w) D*(w) / max( D(w)D*(w),  c * max[D(w)D*(w)] )  *  G(w)

    replaces the denominator power spectrum by a floor ``c`` times its own maximum
    wherever it would otherwise be small, which bounds the noise amplification at
    spectral holes (Clayton & Wiggins 1976; Ammon 1991).

    Args:
        numerator: converted component (R/T/Q).
        denominator: parent component (Z/L).
        dt: sample interval in seconds.
        gauss_a: Gaussian width parameter (Hz).
        water_level: floor as a FRACTION of the peak denominator power. Typical
            0.001-0.1; larger is more stable and more smeared.
        tshift: seconds of pre-arrival time in the output.

    Returns:
        DeconvolutionResult with ``variance_reduction`` measured against the
        Gaussian-filtered numerator.

    Raises:
        ValueError: on mismatched lengths, non-finite input, a zero denominator, or a
            non-positive ``water_level``.
    """
    num, den = _validate_pair(numerator, denominator, dt)
    if not (0.0 < float(water_level) < 1.0):
        raise ValueError(f"water_level must lie in (0, 1); got {water_level}")

    n = num.size
    nfft = next_fast_len(2 * n)
    w = 2.0 * np.pi * np.fft.rfftfreq(nfft, d=dt)

    N = np.fft.rfft(num, n=nfft)
    D = np.fft.rfft(den, n=nfft)
    gauss = gaussian_filter_spectrum(w, gauss_a)

    power = (D * np.conj(D)).real
    peak = float(power.max())
    if peak <= 0:
        raise ValueError("denominator has zero spectral power")
    floor = float(water_level) * peak
    stabilised = np.maximum(power, floor)

    H = (N * np.conj(D) / stabilised) * gauss

    # Normalise so that deconvolving the denominator by itself gives unit peak
    # amplitude: this is what makes amplitudes comparable across methods.
    H_self = (D * np.conj(D) / stabilised) * gauss
    self_peak = float(np.max(np.abs(np.fft.irfft(H_self, n=nfft))))
    if self_peak > 0:
        H = H / self_peak

    rf = np.fft.irfft(_phase_shift(H, w, tshift), n=nfft)[:n]

    # Goodness of fit: how well rf * denominator reproduces the filtered numerator.
    num_filt = apply_gaussian(num, dt, gauss_a, nfft=nfft)
    predicted = _predict_from_rf(rf, den, dt, nfft, n, tshift, self_peak)
    vr = variance_reduction(num_filt, predicted)
    rms_ratio = _rms_ratio(num_filt, predicted)

    return DeconvolutionResult(
        rf=rf,
        time=np.arange(n) * dt - float(tshift),
        dt=float(dt),
        method="waterlevel",
        gauss_a=float(gauss_a),
        variance_reduction=vr,
        rms_ratio=rms_ratio,
        n_iterations=1,
        parameters={"water_level": float(water_level), "tshift": float(tshift),
                    "nfft": float(nfft)},
    )


def _predict_from_rf(
    rf: np.ndarray, den: np.ndarray, dt: float, nfft: int, n: int,
    tshift: float, norm: float,
) -> np.ndarray:
    """Reconstruct the numerator implied by an RF: undo the shift, convolve with D."""
    w = 2.0 * np.pi * np.fft.rfftfreq(nfft, d=dt)
    H = _phase_shift(np.fft.rfft(rf, n=nfft), w, -float(tshift))
    if norm > 0:
        H = H * norm
    return np.fft.irfft(H * np.fft.rfft(den, n=nfft), n=nfft)[:n]


def _rms_ratio(observed: np.ndarray, predicted: np.ndarray) -> float:
    obs_rms = float(np.sqrt(np.mean(np.asarray(observed, float) ** 2)))
    if obs_rms <= 0:
        return float("nan")
    res_rms = float(np.sqrt(np.mean((np.asarray(observed, float) -
                                     np.asarray(predicted, float)) ** 2)))
    return res_rms / obs_rms


# ---------------------------------------------------------------------------
# 2. Time-domain iterative deconvolution
# ---------------------------------------------------------------------------


def iterative_deconvolve(
    numerator: np.ndarray,
    denominator: np.ndarray,
    dt: float,
    gauss_a: float = 2.5,
    max_iterations: int = 200,
    min_improvement: float = 0.001,
    tshift: float = 10.0,
    max_lag_fraction: float = 1.0,
) -> DeconvolutionResult:
    """
    Iterative time-domain deconvolution by pulse stripping (Ligorria & Ammon 1999).

    The receiver function is built as a sum of Gaussian-shaped spikes. At each
    iteration the cross-correlation of the current residual with the parent component
    identifies the lag that explains the most remaining energy; a spike of the implied
    amplitude is added to the spike train, the train is convolved with the parent
    component, and the product is subtracted from the residual. Iteration stops when an
    additional spike improves the residual variance by less than ``min_improvement``
    percent, or after ``max_iterations`` spikes.

    Because the result is a sum of positive-and-negative spikes convolved with a
    Gaussian, it is inherently band-limited and cannot produce the high-frequency
    ringing that water-level division can. It is correspondingly slower.

    Args:
        numerator: converted component.
        denominator: parent component.
        dt: sample interval (s).
        gauss_a: Gaussian width parameter (Hz).
        max_iterations: maximum number of spikes.
        min_improvement: stop when the percent variance improvement of one more spike
            falls below this.
        tshift: seconds of pre-arrival time in the output.
        max_lag_fraction: restrict spikes to the first fraction of the window; 1.0
            allows the whole trace.

    Returns:
        DeconvolutionResult; ``n_iterations`` is the number of spikes actually used and
        ``variance_reduction`` is the final percent fit to the filtered numerator.
    """
    num, den = _validate_pair(numerator, denominator, dt)
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")

    n = num.size
    nfft = next_fast_len(2 * n)
    w = 2.0 * np.pi * np.fft.rfftfreq(nfft, d=dt)

    # Both components are Gaussian-filtered up front, so the spike train is estimated
    # in exactly the bandwidth the output will occupy.
    u = apply_gaussian(num, dt, gauss_a, nfft=nfft)
    v = apply_gaussian(den, dt, gauss_a, nfft=nfft)

    power_u = float(np.sum(u ** 2))
    power_v = float(np.sum(v ** 2))
    if power_u <= 0 or power_v <= 0:
        raise ValueError("filtered numerator or denominator carries no energy")

    V = np.fft.rfft(v, n=nfft)
    spikes = np.zeros(n, dtype=float)
    residual = u.copy()

    max_lag = max(1, int(round(float(max_lag_fraction) * n)))
    prev_norm_resid = 1.0
    improvement = float("inf")
    iteration = 0

    while iteration < int(max_iterations) and improvement > float(min_improvement):
        # Cross-correlation of residual with the parent component:
        #   c(tau) = sum_t residual(t) v(t - tau)  ->  conj(V) * R in the Fourier domain
        corr = np.fft.irfft(np.fft.rfft(residual, n=nfft) * np.conj(V), n=nfft)
        corr = corr[:max_lag] / power_v

        idx = int(np.argmax(np.abs(corr)))
        amplitude = float(corr[idx]) / dt
        if not np.isfinite(amplitude) or amplitude == 0.0:
            break

        spikes[idx] += amplitude
        predicted = _convolve_same(spikes, v, nfft, n, dt)
        residual = u - predicted

        norm_resid = float(np.sum(residual ** 2)) / power_u
        improvement = 100.0 * (prev_norm_resid - norm_resid)
        prev_norm_resid = norm_resid
        iteration += 1

    # The spike train is the deconvolution; give it the Gaussian shape and the shift.
    spec = np.fft.rfft(spikes, n=nfft) * gaussian_filter_spectrum(w, gauss_a) * dt
    rf = np.fft.irfft(_phase_shift(spec, w, tshift), n=nfft)[:n]

    # Normalise to a unit self-deconvolution, matching the other two estimators.
    norm = _self_deconvolution_peak(v, dt, gauss_a, nfft)
    if norm > 0:
        rf = rf / norm

    predicted = _convolve_same(spikes, v, nfft, n, dt)
    return DeconvolutionResult(
        rf=rf,
        time=np.arange(n) * dt - float(tshift),
        dt=float(dt),
        method="iterative",
        gauss_a=float(gauss_a),
        variance_reduction=variance_reduction(u, predicted),
        rms_ratio=_rms_ratio(u, predicted),
        n_iterations=iteration,
        parameters={"max_iterations": float(max_iterations),
                    "min_improvement": float(min_improvement),
                    "tshift": float(tshift),
                    "max_lag_fraction": float(max_lag_fraction)},
    )


def _self_deconvolution_peak(v: np.ndarray, dt: float, gauss_a: float, nfft: int) -> float:
    """
    Peak amplitude of the iterative estimator applied to the parent component itself.

    One spike at zero lag of amplitude ``sum(v*v)/(power_v*dt)`` = ``1/dt``; convolved
    with the Gaussian and scaled by dt this gives the Gaussian's own peak, which is the
    normalisation constant that makes a self-deconvolution unit-amplitude.
    """
    w = 2.0 * np.pi * np.fft.rfftfreq(nfft, d=dt)
    unit = np.zeros(nfft)
    unit[0] = 1.0 / dt
    spec = np.fft.rfft(unit, n=nfft) * gaussian_filter_spectrum(w, gauss_a) * dt
    return float(np.max(np.abs(np.fft.irfft(spec, n=nfft))))


# ---------------------------------------------------------------------------
# 3. Multitaper spectral division
# ---------------------------------------------------------------------------


def multitaper_deconvolve(
    numerator: np.ndarray,
    denominator: np.ndarray,
    dt: float,
    gauss_a: float = 2.5,
    time_bandwidth: float = 2.0,
    n_tapers: Optional[int] = None,
    damping: float = 0.01,
    tshift: float = 10.0,
    max_delay: Optional[float] = None,
) -> DeconvolutionResult:
    """
    Damped spectral division averaged over Slepian (DPSS) tapers.

    Averaging the cross- and auto-spectra over ``K`` orthogonal tapers gives an estimate
    with ``K`` degrees of freedom per frequency instead of two, which suppresses the
    spectral holes that force a water level in the single-taper method and yields a
    per-frequency uncertainty as a by-product (Thomson 1982; Park & Levin 2000):

        H(w) = sum_k Y_k(w) X_k*(w) / ( sum_k |X_k(w)|^2 + eps )

    The damping ``eps`` is expressed as a multiple of the mean denominator power, so it
    is dimensionless and scale-free.

    Choosing the time-bandwidth product -- read this before changing NW
    ------------------------------------------------------------------
    Multitaper averaging smooths the spectrum over a bandwidth

        W = NW / (N dt)                                                       (1)

    A receiver function containing a phase at delay ``T`` has transfer-function
    structure that oscillates with period ``1/T`` in frequency. Smoothing over ``W``
    therefore ATTENUATES any phase with

        T > 1 / W = (N dt) / NW                                               (2)

    and the attenuation is severe well before that limit. This is not an implementation
    defect but the resolution limit of the estimator, and it is why this function
    defaults to NW = 2.0 rather than the 4.0 that is conventional for stationary
    spectrum estimation. Measured on a noise-free synthetic with a 51.2 s window
    (N dt) and a multiple at T = 14.6 s, the recovered amplitude of that multiple is
    roughly 0.6 of truth at NW = 1.5, 0.1 at NW = 2.5 and reverses sign at NW = 3.

    Pass ``max_delay`` (the longest delay you need quantitatively, e.g. the PsPs+PpSs
    time) and the result's ``parameters`` will carry ``delay_resolution_s`` and
    ``delay_ok``; when the criterion is violated the estimator does not silently
    proceed as if the amplitudes were trustworthy -- check the flag. For quantitative
    multiple amplitudes, prefer the iterative or water-level estimator.

    Args:
        numerator: converted component.
        denominator: parent component.
        dt: sample interval (s).
        gauss_a: Gaussian width parameter (Hz).
        time_bandwidth: DPSS time-bandwidth product NW. See the note above.
        n_tapers: number of tapers K; defaults to ``2*NW - 1``, the number with good
            spectral concentration.
        damping: pre-whitening as a multiple of the MEAN denominator power spectrum.
            0.01 (the default) recovers a known impulse response to within 3% on
            noise-free data; raise it towards 0.1-1.0 for low-SNR records, where the
            extra bias buys a large reduction in variance.
        tshift: seconds of pre-arrival time in the output.
        max_delay: longest RF delay that must be amplitude-accurate (s), used only to
            report whether Eq. 2 is satisfied.

    Returns:
        DeconvolutionResult whose ``sigma`` field holds the across-taper standard error
        of the transfer function, mapped back to the time domain.
    """
    num, den = _validate_pair(numerator, denominator, dt)
    n = num.size

    nw = float(time_bandwidth)
    if nw < 1.0:
        raise ValueError(f"time_bandwidth must be >= 1, got {nw}")
    k = int(n_tapers) if n_tapers else max(1, int(round(2 * nw)) - 1)
    k = min(k, n - 1)

    nfft = next_fast_len(2 * n)
    w = 2.0 * np.pi * np.fft.rfftfreq(nfft, d=dt)

    tapers = np.atleast_2d(dpss(n, nw, Kmax=k))

    Y = np.fft.rfft(tapers * num[None, :], n=nfft, axis=1)     # (k, nfreq)
    X = np.fft.rfft(tapers * den[None, :], n=nfft, axis=1)

    cross = np.sum(Y * np.conj(X), axis=0)
    power = np.sum((X * np.conj(X)).real, axis=0)
    eps = float(damping) * float(np.mean(power))
    denom = power + max(eps, np.finfo(float).tiny)

    gauss = gaussian_filter_spectrum(w, gauss_a)
    H = (cross / denom) * gauss

    # Across-taper scatter of the single-taper transfer functions -> standard error.
    single = (Y * np.conj(X)) / denom[None, :]
    sigma_spec = (np.std(single, axis=0, ddof=1) / np.sqrt(k)) * gauss if k > 1 else None

    # Unit self-deconvolution normalisation.
    self_peak = float(np.max(np.abs(np.fft.irfft(
        (np.sum(X * np.conj(X), axis=0) / denom) * gauss, n=nfft))))
    if self_peak > 0:
        H = H / self_peak

    rf = np.fft.irfft(_phase_shift(H, w, tshift), n=nfft)[:n]

    sigma_time = None
    if sigma_spec is not None:
        scale = self_peak if self_peak > 0 else 1.0
        sigma_time = np.abs(np.fft.irfft(sigma_spec / scale, n=nfft))[:n]

    num_filt = apply_gaussian(num, dt, gauss_a, nfft=nfft)
    predicted = _predict_from_rf(rf, den, dt, nfft, n, tshift, self_peak)

    return DeconvolutionResult(
        rf=rf,
        time=np.arange(n) * dt - float(tshift),
        dt=float(dt),
        method="multitaper",
        gauss_a=float(gauss_a),
        variance_reduction=variance_reduction(num_filt, predicted),
        rms_ratio=_rms_ratio(num_filt, predicted),
        n_iterations=k,
        parameters={"time_bandwidth": nw, "n_tapers": float(k),
                    "damping": float(damping), "tshift": float(tshift),
                    # Eq. 1-2 of the docstring: smoothing bandwidth and the longest
                    # delay whose amplitude this configuration can be trusted for.
                    "smoothing_bandwidth_hz": float(nw / (n * dt)),
                    "delay_resolution_s": float((n * dt) / nw),
                    "delay_ok": float(max_delay is None or
                                      float(max_delay) <= (n * dt) / nw)},
        sigma=sigma_time,
    )


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def deconvolve(
    numerator: np.ndarray,
    denominator: np.ndarray,
    dt: float,
    method: str = "iterative",
    gauss_a: float = 2.5,
    tshift: float = 10.0,
    **kwargs: float,
) -> DeconvolutionResult:
    """
    Run one of :data:`METHODS` by name.

    Unknown keyword arguments for the chosen method are ignored, so a single parameter
    dictionary can be carried across all three estimators for side-by-side comparison.

    Raises:
        ValueError: if ``method`` is not one of :data:`METHODS`.
    """
    key = str(method).strip().lower()
    if key not in METHODS:
        raise ValueError(f"unknown deconvolution method {method!r}; expected one of {METHODS}")

    if key == "waterlevel":
        return waterlevel_deconvolve(
            numerator, denominator, dt, gauss_a=gauss_a, tshift=tshift,
            water_level=float(kwargs.get("water_level", 0.01)),
        )
    if key == "iterative":
        return iterative_deconvolve(
            numerator, denominator, dt, gauss_a=gauss_a, tshift=tshift,
            max_iterations=int(kwargs.get("max_iterations", 200)),
            min_improvement=float(kwargs.get("min_improvement", 0.001)),
            max_lag_fraction=float(kwargs.get("max_lag_fraction", 1.0)),
        )
    return multitaper_deconvolve(
        numerator, denominator, dt, gauss_a=gauss_a, tshift=tshift,
        time_bandwidth=float(kwargs.get("time_bandwidth", 2.0)),
        max_delay=float(kwargs["max_delay"]) if kwargs.get("max_delay") else None,
        n_tapers=int(kwargs["n_tapers"]) if kwargs.get("n_tapers") else None,
        damping=float(kwargs.get("damping", 0.01)),
    )
