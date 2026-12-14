"""
Spectrum -> fixed-length CNN input, shared by training and inference.

The network never sees absolute amplitudes, frequencies in arbitrary units or a
variable number of samples.  Every spectrum, whatever its sampling rate, band
or ground-motion domain, is turned into the same picture:

* converted to DISPLACEMENT, Omega(f) [m s] (the domain in which the Brune
  plateau Omega0 is defined);
* interpolated, in log-log space, onto ``FREQ_GRID`` (128 points, 0.1-50 Hz,
  logarithmically spaced);
* normalised by a reference level ``ref`` = median of log10 Omega over the
  lowest usable bins, so the input is scale-free and the network predicts
  ``log10 Omega0 - ref``;
* accompanied by a MASK channel that marks which grid points carry usable
  signal (inside the analysis band, positive and finite, and above the SNR
  threshold when a noise spectrum is supplied).  Masked points are set to 0.

The network therefore learns *shape*, which is exactly what fc and t* are,
and the absolute level is restored from ``ref`` after prediction.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

#: Frequency grid of the network input, Hz.
F_MIN_GRID = 0.1
F_MAX_GRID = 50.0
N_GRID = 128
FREQ_GRID = np.logspace(np.log10(F_MIN_GRID), np.log10(F_MAX_GRID), N_GRID)
LOG_GRID = np.log10(FREQ_GRID)

#: Number of lowest usable bins whose median log amplitude defines ``ref``.
N_REF_BINS = 8
#: Minimum number of usable grid points for a prediction to be attempted.
MIN_VALID_BINS = 20


def to_displacement(freqs: np.ndarray, spectrum: np.ndarray, motion: str) -> np.ndarray:
    """Convert an amplitude spectrum to displacement, Omega(f) = V(f) / (2 pi f)."""
    f = np.asarray(freqs, dtype=float)
    a = np.asarray(spectrum, dtype=float)
    m = (motion or "velocity").strip().lower()
    w = 2.0 * np.pi * np.maximum(f, 1e-6)
    if m.startswith("disp"):
        return a.copy()
    if m.startswith("acc"):
        return a / w ** 2
    return a / w


def featurize(
    freqs: np.ndarray,
    spectrum: np.ndarray,
    motion: str = "Velocity",
    noise_spectrum: Optional[np.ndarray] = None,
    fmin: Optional[float] = None,
    fmax: Optional[float] = None,
    snr_min: float = 2.0,
) -> Tuple[np.ndarray, float, int]:
    """
    Build the (2, N_GRID) network input for one spectrum.

    Returns ``(x, ref, n_valid)``; ``x[0]`` is the normalised log10
    displacement, ``x[1]`` the mask.  ``n_valid`` < MIN_VALID_BINS means the
    spectrum is too narrow-band for a trustworthy prediction.
    """
    f = np.asarray(freqs, dtype=float).ravel()
    d = to_displacement(f, spectrum, motion).ravel()
    ok = np.isfinite(f) & np.isfinite(d) & (f > 0) & (d > 0)
    if noise_spectrum is not None:
        n = to_displacement(f, noise_spectrum, motion).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = d / np.where(n > 0, n, np.nan)
        ok &= ~(np.isfinite(snr) & (snr < snr_min))
    if fmin is not None:
        ok &= f >= float(fmin)
    if fmax is not None:
        ok &= f <= float(fmax)

    x = np.zeros((2, N_GRID), dtype=np.float32)
    if ok.sum() < 3:
        return x, float("nan"), 0

    lf, ld = np.log10(f[ok]), np.log10(d[ok])
    order = np.argsort(lf)
    lf, ld = lf[order], ld[order]
    inside = (LOG_GRID >= lf[0]) & (LOG_GRID <= lf[-1])
    # Drop grid points that fall in a MASKED stretch inside the band (e.g. an
    # SNR dip).  The bracketing usable samples are compared with the native
    # sample spacing of the input at that frequency, so a linear FFT grid
    # (sparse in log f at low frequency) is not mistaken for a gap.
    if inside.any() and len(lf) > 2:
        lf_all = np.sort(np.log10(f[np.isfinite(f) & (f > 0)]))
        native = np.diff(lf_all)
        mid = 0.5 * (lf_all[1:] + lf_all[:-1])
        g = LOG_GRID[inside]
        idx = np.clip(np.searchsorted(lf, g), 1, len(lf) - 1)
        gap = lf[idx] - lf[idx - 1]
        local = np.interp(g, mid, native)
        inside_idx = np.flatnonzero(inside)
        inside[inside_idx[gap > 4.0 * local + 0.02]] = False
    n_valid = int(inside.sum())
    if n_valid < 3:
        return x, float("nan"), n_valid

    vals = np.interp(LOG_GRID[inside], lf, ld)
    ref = float(np.median(vals[:N_REF_BINS]))
    x[0, inside] = (vals - ref).astype(np.float32)
    x[1, inside] = 1.0
    return x, ref, n_valid
