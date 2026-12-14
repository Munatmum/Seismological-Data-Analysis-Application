"""
Synthetic training spectra for the source-parameter CNN.

The forward model is the one the rest of the application inverts
(modules/ibspe/models.py, modules/location/magnitude.py):

    Omega(f) = Omega0 / (1 + (f/fc)^n) * exp(-pi f t*) * K(f) * eps(f)

with
    n      Brune high-frequency fall-off, drawn near 2 (1.8-2.3) so the
           network does not break on mild departures from omega-squared;
    t*     whole-path attenuation, uniform on [0, TSTAR_MAX] s;
    K(f)   a smooth random site term: 0-3 Gaussian bumps in log f, each up
           to about x2 / x0.5, plus an optional single-resonance amplifier,
           because real station spectra are never flat;
    eps(f) log-normal multiplicative scatter, 0.03-0.15 dex, smoothed over a
           few bins as windowed FFT spectra are.

An additive noise spectrum is also drawn.  Its level sets the usable band in
the same way the application's SNR mask does, so the network learns to work
on band-limited, partly masked spectra.

Labels are ``[log10 Omega0 - ref, log10 fc, t*]``; ``ref`` comes from
:func:`features.featurize`, so the label is defined exactly as inference sees it.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Tuple

import numpy as np

from .features import featurize, N_GRID, MIN_VALID_BINS


@dataclass
class SynthPriors:
    fc_min: float = 0.2          # Hz
    fc_max: float = 40.0         # Hz
    tstar_max: float = 0.15      # s
    n_min: float = 1.8
    n_max: float = 2.3
    band_fmin: Tuple[float, float] = (0.15, 1.5)   # lower analysis edge, log-uniform
    band_fmax: Tuple[float, float] = (6.0, 48.0)   # upper analysis edge, log-uniform
    scatter_dex: Tuple[float, float] = (0.03, 0.15)
    site_bump_max_dex: float = 0.3
    p_resonance: float = 0.5
    p_noise_mask: float = 0.6     # fraction of examples whose band is also cut by SNR
    snr_min: float = 2.0

    def to_dict(self) -> Dict:
        return asdict(self)


def _one(rng: np.random.Generator, pr: SynthPriors):
    log_fc = rng.uniform(np.log10(pr.fc_min), np.log10(pr.fc_max))
    fc = 10.0 ** log_fc
    tstar = rng.uniform(0.0, pr.tstar_max)
    n_exp = rng.uniform(pr.n_min, pr.n_max)
    log_om = rng.uniform(-9.0, -3.0)

    f_lo = 10 ** rng.uniform(*np.log10(pr.band_fmin))
    f_hi = 10 ** rng.uniform(*np.log10(pr.band_fmax))
    if rng.random() < 0.5:
        # log-spaced, like the station composites built on a common log axis
        n_native = int(rng.integers(60, 400))
        f = np.logspace(np.log10(f_lo), np.log10(f_hi), n_native)
    else:
        # linear FFT grid of a T-second window, like an individual-trace spectrum:
        # sparse in log f at low frequency
        df = 1.0 / rng.uniform(2.0, 20.0)
        f = np.arange(np.ceil(f_lo / df) * df, f_hi + 0.5 * df, df)
        if f.size < 10:
            f = np.logspace(np.log10(f_lo), np.log10(f_hi), 100)
    lf = np.log10(f)

    # site term
    site = np.zeros_like(f)
    for _ in range(int(rng.integers(0, 4))):
        c = rng.uniform(np.log10(0.5), np.log10(30.0))
        w = rng.uniform(0.08, 0.4)
        site += rng.normal(0.0, pr.site_bump_max_dex / 2) * np.exp(-0.5 * ((lf - c) / w) ** 2)
    if rng.random() < pr.p_resonance:
        f0 = 10 ** rng.uniform(np.log10(0.8), np.log10(20.0))
        amp = rng.uniform(1.2, 3.5)
        g = 0.35
        K = 1.0 + (amp - 1.0) / np.sqrt((1 - (f / f0) ** 2) ** 2 + 4 * g * g * (f / f0) ** 2)
        site += np.log10(K)

    sd = rng.uniform(*pr.scatter_dex)
    eps = rng.normal(0.0, sd, size=f.size)
    k = int(rng.integers(1, 4))
    if k > 1:
        eps = np.convolve(eps, np.ones(k) / k, mode="same") * np.sqrt(k)

    log_disp = (log_om - np.log10(1.0 + (f / fc) ** n_exp)
                - np.pi * f * tstar / np.log(10.0) + site + eps)
    disp = 10.0 ** log_disp

    noise = None
    if rng.random() < pr.p_noise_mask:
        noise = np.zeros_like(f)
        if rng.random() < 0.8:
            # high-frequency limit: displacement noise falling as f^-a, the
            # SNR = 2 crossing somewhere inside the band (or beyond it)
            a = rng.uniform(1.0, 2.5)
            f_ref = 10 ** rng.uniform(np.log10(max(f_lo, 1.0)), np.log10(f_hi * 1.5))
            lvl = 10 ** np.interp(np.log10(f_ref), lf, log_disp) / pr.snr_min
            noise += lvl * (f / f_ref) ** (-a)
        if rng.random() < 0.4:
            # low-frequency limit (microseisms, long-period drift): a steep
            # noise spectrum that can hide part of the plateau
            a = rng.uniform(2.5, 4.5)
            f_ref = 10 ** rng.uniform(np.log10(f_lo), np.log10(min(3.0, f_hi)))
            lvl = 10 ** np.interp(np.log10(f_ref), lf, log_disp) / pr.snr_min
            noise += lvl * (f / f_ref) ** (-a)
        if noise.max() > 0:
            noise *= 10 ** rng.normal(0, 0.1, f.size)
            disp = np.sqrt(disp ** 2 + noise ** 2)
        else:
            noise = None

    x, ref, n_valid = featurize(f, disp, "Displacement", noise, snr_min=pr.snr_min)
    y = np.array([log_om - ref, log_fc, tstar], dtype=np.float32)
    return x, y, n_valid


def make_dataset(n: int, seed: int = 0, priors: SynthPriors = SynthPriors()):
    """Return X (n, 2, N_GRID) float32 and Y (n, 3) float32, all with enough valid bins."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 2, N_GRID), dtype=np.float32)
    Y = np.zeros((n, 3), dtype=np.float32)
    i = 0
    while i < n:
        x, y, nv = _one(rng, priors)
        if nv < MIN_VALID_BINS or not np.all(np.isfinite(y)):
            continue
        X[i], Y[i] = x, y
        i += 1
    return X, Y
