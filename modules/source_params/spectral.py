"""
Spectral Analysis & Source Parameter Models
Supports Displacement, Velocity, and Acceleration Amplitude Spectra with physically correct units.
"""
from __future__ import annotations
import numpy as np
from typing import Tuple, Optional, Dict, Any, Union


# -----------------------------------------------------------------------------
# Unit & Dimension Definitions
# -----------------------------------------------------------------------------
# Motion Type, Time-Domain Unit, Fourier Amplitude Spectrum (FAS), Power Spectral Density (PSD)
# Displacement: m,      m·s (or m/Hz),      m²·s (or m²/Hz)
# Velocity:     m/s,    m (or (m/s)/Hz),    (m/s)²/Hz (or m²/s)
# Acceleration: m/s²,   m/s (or (m/s²)/Hz), (m/s²)²/Hz
# -----------------------------------------------------------------------------

MOTION_CONFIG: Dict[str, Dict[str, str]] = {
    "Displacement": {
        "output_code": "DISP",
        "time_unit": "m",
        "fas_unit": "m·s",
        "fas_alt": "m/Hz",
        "psd_unit": "m²·s",
        "fas_label": "Displacement Amplitude |Ω(f)| (m·s)",
        "psd_label": "Displacement PSD (m²·s)",
        "time_label": "Displacement (m)",
        "omega0_unit": "m·s"
    },
    "Velocity": {
        "output_code": "VEL",
        "time_unit": "m/s",
        "fas_unit": "m",
        "fas_alt": "(m/s)/Hz",
        "psd_unit": "(m/s)²/Hz",
        "fas_label": "Velocity Amplitude |V(f)| (m)",
        "psd_label": "Velocity PSD ((m/s)²/Hz)",
        "time_label": "Velocity (m/s)",
        "omega0_unit": "m·s"
    },
    "Acceleration": {
        "output_code": "ACC",
        "time_unit": "m/s²",
        "fas_unit": "m/s",
        "fas_alt": "(m/s²)/Hz",
        "psd_unit": "(m/s²)²/Hz",
        "fas_label": "Acceleration Amplitude |A(f)| (m/s)",
        "psd_label": "Acceleration PSD ((m/s²)²/Hz)",
        "time_label": "Acceleration (m/s²)",
        "omega0_unit": "m·s"
    }
}


def get_motion_config(motion_type: str = "Velocity") -> Dict[str, str]:
    """Retrieve motion configuration dictionary matching user selection."""
    m = motion_type.capitalize()
    if m.startswith("Disp"):
        return MOTION_CONFIG["Displacement"]
    elif m.startswith("Acc"):
        return MOTION_CONFIG["Acceleration"]
    return MOTION_CONFIG["Velocity"]


# -----------------------------------------------------------------------------
# Theoretical Brune Source Models
# -----------------------------------------------------------------------------

def brune_displacement_spectrum(
    frequencies: np.ndarray,
    omega0: float,
    fc: float,
    n: float = 2.0
) -> np.ndarray:
    """
    Brune (1970) Displacement Fourier Amplitude Spectrum:
        Ω(f) = Ω₀ / (1 + (f / f_c)^n)
        
    Args:
        frequencies: Frequency array (Hz).
        omega0: Low-frequency plateau amplitude (m·s).
        fc: Corner frequency (Hz).
        n: High-frequency decay exponent (default 2.0).
        
    Returns:
        np.ndarray: Model displacement spectrum (m·s).
    """
    f = np.asarray(frequencies, dtype=float)
    fc_val = max(float(fc), 1e-6)
    denom = 1.0 + (f / fc_val) ** float(n)
    return float(omega0) / np.maximum(denom, 1e-30)


def brune_velocity_spectrum(
    frequencies: np.ndarray,
    omega0: float,
    fc: float,
    n: float = 2.0
) -> np.ndarray:
    """
    Brune Velocity Fourier Amplitude Spectrum:
        V(f) = 2π f · Ω(f) = (2π f · Ω₀) / (1 + (f / f_c)^n)
        
    Args:
        frequencies: Frequency array (Hz).
        omega0: Low-frequency displacement plateau (m·s).
        fc: Corner frequency (Hz).
        n: High-frequency decay exponent (default 2.0).
        
    Returns:
        np.ndarray: Model velocity spectrum (m).
    """
    f = np.asarray(frequencies, dtype=float)
    omega = 2.0 * np.pi * f
    fc_val = max(float(fc), 1e-6)
    denom = 1.0 + (f / fc_val) ** float(n)
    return (float(omega0) * omega) / np.maximum(denom, 1e-30)


def brune_acceleration_spectrum(
    frequencies: np.ndarray,
    omega0: float,
    fc: float,
    n: float = 2.0
) -> np.ndarray:
    """
    Brune Acceleration Fourier Amplitude Spectrum:
        A(f) = (2π f)² · Ω(f) = ((2π f)² · Ω₀) / (1 + (f / f_c)^n)
        
    Args:
        frequencies: Frequency array (Hz).
        omega0: Low-frequency displacement plateau (m·s).
        fc: Corner frequency (Hz).
        n: High-frequency decay exponent (default 2.0).
        
    Returns:
        np.ndarray: Model acceleration spectrum (m/s).
    """
    f = np.asarray(frequencies, dtype=float)
    omega_sq = (2.0 * np.pi * f) ** 2
    fc_val = max(float(fc), 1e-6)
    denom = 1.0 + (f / fc_val) ** float(n)
    return (float(omega0) * omega_sq) / np.maximum(denom, 1e-30)


def brune_spectrum(
    frequencies: np.ndarray,
    omega0: float,
    fc: float,
    n: float = 2.0,
    motion_type: str = "Velocity"
) -> np.ndarray:
    """
    Unified Brune Source Spectrum for Displacement, Velocity, or Acceleration.
    """
    m = motion_type.capitalize()
    if m.startswith("Disp"):
        return brune_displacement_spectrum(frequencies, omega0, fc, n)
    elif m.startswith("Acc"):
        return brune_acceleration_spectrum(frequencies, omega0, fc, n)
    return brune_velocity_spectrum(frequencies, omega0, fc, n)


# -----------------------------------------------------------------------------
# Windowing & Spectrum Estimation
# -----------------------------------------------------------------------------

def hann_taper(n: int, frac: float = 0.05) -> np.ndarray:
    """Compute symmetric Hann split-cosine taper for n points."""
    w = np.ones(n, dtype=float)
    m = int(np.floor(frac * n))
    if m <= 1:
        return w
    t = np.arange(m, dtype=float)
    taper = 0.5 * (1.0 - np.cos(np.pi * (t + 1.0) / (m + 1.0)))
    w[:m] = taper
    w[-m:] = taper[::-1]
    return w


def one_sided_amp_spectrum(
    x: np.ndarray,
    fs: float,
    taper_frac: float = 0.05,
    nfft: Optional[int] = None,
    fold_negative_frequencies: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fourier amplitude spectrum (FAS) of a *transient* on a one-sided frequency axis.

    Normalization
    -------------
    For a transient signal the physically meaningful quantity is the continuous
    Fourier transform magnitude, approximated by the DFT as

        |U(f)| = |X(f)| * dt = |X(f)| / fs                                   (1)

    Tapering scales every spectral amplitude by the taper's *coherent gain*
    mean(w) = sum(w)/n, so the taper is removed by dividing by that gain -- not by
    sqrt(sum(w^2)), which is the incoherent (power/PSD) gain appropriate to
    stationary-noise PSD estimation, not to transient amplitude spectra.
    See Harris (1978), "On the use of windows for harmonic analysis with the
    discrete Fourier transform", Proc. IEEE 66(1), 51-83, Sec. IV (coherent gain).

    A PSD-style normalisation, (2 / sqrt(sum(w^2))) * |X| / fs, is not used: it
    underestimates the Fourier amplitude of a transient by a factor 2/sqrt(n).

    Conventions
    -----------
    "one-sided" here refers to the frequency AXIS (rfft returns f >= 0 only).
    The amplitudes are NOT doubled by default, because the seismological
    low-frequency plateau Omega0 in

        M0 = 4*pi*rho*c^3*R*Omega0 / (F * S * partition)

    is defined as the plain Fourier transform magnitude (Brune 1970; Andrews 1986;
    Abercrombie 1995). The Brune forward model in modules/ibspe/models.py uses that
    same convention, so doubling here would overestimate M0 by a factor 2
    (+0.2 in Mw). Set fold_negative_frequencies=True only if you explicitly want
    the energy-folded convention, in which case DC and Nyquist are not doubled.

    Units
    -----
        - x in m      (displacement) -> amp in m*s
        - x in m/s    (velocity)     -> amp in m
        - x in m/s^2  (acceleration) -> amp in m/s
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 8:
        raise ValueError(f"Window too short for stable spectrum (n={n} < 8).")

    w = hann_taper(n, frac=taper_frac) if taper_frac > 0 else np.ones(n, dtype=float)
    xw = x * w

    if nfft is None:
        nfft = int(2 ** np.ceil(np.log2(n)))

    X = np.fft.rfft(xw, n=nfft)
    f = np.fft.rfftfreq(nfft, d=1.0 / fs)

    # Coherent (amplitude) gain of the taper -- see Harris (1978).
    w_gain = float(np.sum(w)) / float(n)
    if not np.isfinite(w_gain) or w_gain <= 0:
        w_gain = 1.0

    amp = np.abs(X) / (fs * w_gain)

    if fold_negative_frequencies and amp.size > 2:
        amp = amp * 2.0
        amp[0] *= 0.5
        if nfft % 2 == 0:
            amp[-1] *= 0.5

    return f.astype(float), amp.astype(float)


def taper_frac_for_duration(n_samples: int, fs: float, taper_seconds: float = 0.10,
                            max_frac: float = 0.10) -> float:
    """
    Taper fraction giving a ramp of fixed DURATION rather than a fixed fraction of
    the window.

    A fraction-based taper (e.g. Tukey alpha=0.2) scales its ramp with the window:
    on a 5 s window the ramp is 0.5 s, which swallows the first arrival of a phase
    picked only ~0.1 s after the window start. That suppresses the pulse amplitude
    by ~10x AND distorts the spectral shape, driving the fitted corner frequency
    down by a factor of 3-5 and the stress drop (proportional to fc^3) down by two
    orders of magnitude.

    Anchoring the ramp to a short fixed duration keeps the taper out of the signal.
    """
    if n_samples <= 0 or fs <= 0:
        return 0.0
    frac = (taper_seconds * fs) / float(n_samples)
    return float(np.clip(frac, 0.0, max_frac))


def convert_spectrum_domain(
    frequencies: np.ndarray,
    spectrum: np.ndarray,
    from_domain: str = "Velocity",
    to_domain: str = "Velocity"
) -> np.ndarray:
    """
    Convert Fourier Amplitude Spectrum between Displacement, Velocity, and Acceleration domains.
    - Displacement: Ω(f) [m·s]
    - Velocity:     V(f) = 2π f · Ω(f) [m]
    - Acceleration: A(f) = (2π f)² · Ω(f) = 2π f · V(f) [m/s]
    """
    if from_domain.strip().lower() == to_domain.strip().lower():
        return np.asarray(spectrum, dtype=float).copy()

    f = np.asarray(frequencies, dtype=float)
    spec = np.asarray(spectrum, dtype=float).copy()
    omega = 2.0 * np.pi * np.maximum(f, 1e-4)

    from_d = from_domain.strip().lower()
    to_d = to_domain.strip().lower()

    # 1. Convert to displacement Ω(f)
    if "disp" in from_d:
        disp_spec = spec
    elif "acc" in from_d:
        disp_spec = spec / (omega ** 2)
    else:  # velocity
        disp_spec = spec / omega

    # 2. Convert from displacement to target domain
    if "disp" in to_d:
        return disp_spec
    elif "acc" in to_d:
        return disp_spec * (omega ** 2)
    else:  # velocity
        return disp_spec * omega


def snr_and_mask(
    f: np.ndarray,
    amp: np.ndarray,
    amp_noise: np.ndarray,
    snr_min: float = 2.0,
    fmin: float = 0.4,
    fmax: float = 40.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate signal-to-noise ratio and frequency validity mask."""
    eps = 1e-30
    snr = amp / np.maximum(amp_noise, eps)
    mask = (f >= fmin) & (f <= fmax) & np.isfinite(amp) & (amp > 0) & np.isfinite(snr) & (snr >= snr_min)
    return snr, mask


def apply_spectral_plot_style(
    ax: Any,
    spec_data: Optional[Union[np.ndarray, list]] = None,
    is_ratio: bool = False
) -> None:
    """Apply standard seismological logarithmic grid and auto-scaling to Matplotlib axis."""
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.5, 100.0)
    ax.set_aspect(1.0 / 1.5, adjustable='box')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)
        
    if is_ratio:
        ymax = 10.0
        valid_ys = []
        for line in ax.get_lines():
            if line.get_transform() == ax.transData:
                yd = np.asarray(line.get_ydata(), dtype=float)
                m = np.isfinite(yd) & (yd > 0)
                if np.any(m):
                    valid_ys.append(yd[m])
        if spec_data is not None:
            spec_clean = np.asarray(spec_data, dtype=float).flatten()
            sm = np.isfinite(spec_clean) & (spec_clean > 0)
            if np.any(sm):
                valid_ys.append(spec_clean[sm])
                
        if valid_ys:
            line_mins = [float(np.min(yd)) for yd in valid_ys if len(yd) > 0]
            min_y = min(line_mins) if line_mins else 0.01
            min_y_clamped = max(min_y, 1e-6)
            ymin = 10.0 ** (np.floor(np.log10(min_y_clamped)))
            if ymax / ymin < 100.0:
                ymin = ymax / 1000.0
        else:
            ymin = ymax / 1000.0
        ax.set_ylim(ymin, ymax)
    else:
        if spec_data is not None:
            spec_clean = np.asarray(spec_data)
            spec_clean = spec_clean[np.isfinite(spec_clean) & (spec_clean > 0)]
            if len(spec_clean) > 0:
                p1 = np.percentile(spec_clean, 1)
                p99 = np.percentile(spec_clean, 99)
                if p99 <= p1:
                    p99 = np.max(spec_clean)
                    p1 = np.min(spec_clean)
                if p99 <= p1:
                    p99 = p1 * 10.0
                    p1 = p1 / 10.0
                ymax = 10 ** (np.ceil(np.log10(p99)) + 0.3)
                ymin = 10 ** (np.floor(np.log10(p1)) - 0.3)
                if ymax / ymin < 10.0:
                    ymin = ymax / 100.0
                ax.set_ylim(ymin, ymax)
