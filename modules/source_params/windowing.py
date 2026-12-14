"""
Phase windowing, tapering and Fourier amplitude spectrum extraction.

Pure computation: no Streamlit, no global state. See modules/source_params/spectral.py
for the amplitude normalisation.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import windows

from .util import print_with_callback

from .spectral import (
    convert_spectrum_domain,
    one_sided_amp_spectrum,
    taper_frac_for_duration,
)

__all__ = ["TAPER_SECONDS", "DEFAULT_WINDOW_MODE", "DEFAULT_PRE_PAD_S",
           "compute_snr_weights", "extract_spectra"]

# Duration of the cosine taper ramp applied at each end of a phase window, in seconds.
# Anchored to a duration rather than a fraction of the window so that the ramp never
# reaches the phase onset (see spectral.taper_frac_for_duration).
TAPER_SECONDS: float = 0.10

# Defaults for extract_spectra(); explicit so the function is deterministic outside Streamlit.
DEFAULT_WINDOW_MODE: str = "Fixed Duration from Arrival"
DEFAULT_PRE_PAD_S: float = 0.10

def compute_snr_weights(
    freqs_sig: np.ndarray,
    spec_sig: np.ndarray,
    freqs_noise: np.ndarray,
    spec_noise: np.ndarray,
    snr_threshold: float = 2.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Log-log interpolated SNR array and boolean mask."""
    if len(spec_sig) == 0 or len(spec_noise) == 0:
        return np.zeros_like(spec_sig), np.zeros_like(spec_sig)
    try:
        valid_noise = (freqs_noise > 0) & (spec_noise > 0) & np.isfinite(spec_noise)
        if np.sum(valid_noise) < 2:
            return np.ones_like(spec_sig), np.ones_like(spec_sig) * 10.0
        interp_func = interp1d(
            np.log10(freqs_noise[valid_noise]),
            np.log10(spec_noise[valid_noise]),
            kind='linear',
            bounds_error=False,
            fill_value="extrapolate"
        )
        log_noise_interp = interp_func(np.log10(np.maximum(freqs_sig, 1e-4)))
        noise_interp = 10.0 ** log_noise_interp
        snr = np.divide(spec_sig, noise_interp, out=np.zeros_like(spec_sig), where=noise_interp > 0)
        snr[np.isnan(snr) | np.isinf(snr)] = 0.0
        weights = (snr >= snr_threshold).astype(float)
        return weights, snr
    except Exception:
        return np.ones_like(spec_sig), np.ones_like(spec_sig) * 5.0


def extract_spectra(
    tr,
    fname: str,
    phase: str = 'P',
    win_duration: float = 2.0,
    window_mode: Optional[str] = None,
    pre_pad_s: Optional[float] = None,
    sp_ratio: float = 0.8,
    motion_type: str = "Velocity",
    log_callback=None
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Extract phase signal window and pre-arrival noise window, and calculate one-sided Fourier amplitude spectra
    in the requested motion domain (Displacement, Velocity, Acceleration).
    """
    sr = tr.stats.sampling_rate
    data = tr.data
    b = getattr(tr.stats.sac, 'b', 0.0) if hasattr(tr.stats, 'sac') and tr.stats.sac else 0.0

    if window_mode is None:
        window_mode = DEFAULT_WINDOW_MODE
    if pre_pad_s is None:
        pre_pad_s = DEFAULT_PRE_PAD_S

    def _pick(key):
        if not (hasattr(tr.stats, 'sac') and tr.stats.sac):
            return None
        v = getattr(tr.stats.sac, key, None)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if (np.isfinite(v) and abs(v + 12345.0) > 1e-3) else None

    # A phase without its own pick is skipped: a missing S pick must not fall back
    # to the P pick, or the "S spectrum" would be a P-wave spectrum.
    if phase == 'P':
        t_start = _pick('a')
        t_end = _pick('f')
    else:
        t_start = _pick('t0')
        t_end = _pick('t1') or _pick('f')
    if t_start is None:
        print_with_callback(f"   ⚠️ {fname}: no {phase} pick in the SAC header - {phase} spectrum skipped.", log_callback)
        return None, None, None, None, None, None

    t_p = _pick('a')
    t_s = _pick('t0')
    sp_time = (t_s - t_p) if (t_p is not None and t_s is not None and t_s > t_p) else None

    if t_start is not None:
        effective_start = max(b, t_start - pre_pad_s)
        start_idx = int((effective_start - b) * sr)
    else:
        effective_start = b
        start_idx = 0

    mode_str = str(window_mode).lower()
    if "pick" in mode_str or "marker" in mode_str:
        if t_start is not None and t_end is not None and t_end > t_start:
            end_idx = int((t_end - b) * sr)
        else:
            end_idx = start_idx + int((win_duration + pre_pad_s) * sr)
    elif "adaptive" in mode_str:
        if phase == 'P' and sp_time is not None:
            eff_dur = min(win_duration, sp_ratio * sp_time)
            end_idx = start_idx + int((eff_dur + pre_pad_s) * sr)
        elif phase == 'S' and sp_time is not None:
            eff_dur = max(win_duration, 1.2 * sp_time)
            end_idx = start_idx + int((eff_dur + pre_pad_s) * sr)
        else:
            end_idx = start_idx + int((win_duration + pre_pad_s) * sr)
    elif "coda" in mode_str or "full" in mode_str:
        if t_end is not None and t_end > t_start:
            end_idx = int((t_end - b) * sr)
        else:
            end_idx = len(data)
    else:
        end_idx = start_idx + int((win_duration + pre_pad_s) * sr)

    start_idx = max(0, start_idx)
    end_idx = min(len(data), max(start_idx + 10, end_idx))
    sig_window = data[start_idx:end_idx]

    if len(sig_window) < 10:
        return None, None, None, None, None, None

    # Noise window. For S it is taken before the P arrival (when a P pick exists),
    # because the stretch just before S is P coda, which is signal, not noise.
    win_len = len(sig_window)
    noise_anchor_idx = start_idx
    if phase != 'P' and t_p is not None and t_p > -1e4:
        p_idx = int((max(b, t_p - pre_pad_s) - b) * sr)
        if p_idx - int(1.0 * sr) > 0:          # at least 1 s of pre-P data
            noise_anchor_idx = min(p_idx, start_idx)
    n_start_idx = max(0, noise_anchor_idx - win_len)
    n_end_idx = noise_anchor_idx
    if n_end_idx - n_start_idx < 10:
        n_start_idx = 0
        n_end_idx = min(len(data), win_len)

    noise_window = data[n_start_idx:n_end_idx]
    if len(noise_window) < 10:
        noise_window = sig_window.copy() * 0.01

    # Taper with a ramp of fixed DURATION (default 0.1 s per end), not a fixed
    # fraction of the window, so that the phase onset (pre_pad_s before the arrival)
    # lies outside the ramp. The taper is applied inside one_sided_amp_spectrum,
    # which divides by its coherent gain (Harris, 1978); do not pre-multiply the
    # window here as well.
    sig_taper_frac = taper_frac_for_duration(len(sig_window), sr, taper_seconds=TAPER_SECONDS)

    full_freqs, full_spec = one_sided_amp_spectrum(data, sr, taper_frac=0.05)
    phase_freqs, phase_spec = one_sided_amp_spectrum(sig_window, sr, taper_frac=sig_taper_frac)

    # Tapered copies are returned for display/QC only; spectra above use the raw
    # windows with gain-corrected tapering.
    sig_window_tapered = sig_window * windows.tukey(len(sig_window), alpha=min(0.2, 2 * sig_taper_frac))

    # Convert spectral domain to match selected motion_type (Displacement, Velocity, Acceleration)
    base_domain = getattr(tr.stats, 'motion_domain', 'Velocity')
    if base_domain.lower() != motion_type.lower():
        full_spec = convert_spectrum_domain(full_freqs, full_spec, from_domain=base_domain, to_domain=motion_type)
        phase_spec = convert_spectrum_domain(phase_freqs, phase_spec, from_domain=base_domain, to_domain=motion_type)

    # The noise window is returned RAW so that callers can transform it with the same
    # gain-corrected taper as the signal; returning it pre-tapered caused a second,
    # uncorrected taper to be applied at the call site.
    return full_spec, phase_spec, full_freqs, phase_freqs, sig_window_tapered, noise_window
