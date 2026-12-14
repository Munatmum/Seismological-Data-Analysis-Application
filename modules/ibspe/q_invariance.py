"""
Single-station quality factor (Q) from the distance invariance of the corner frequency.

Why
---
Estimating the whole-path attenuation t* of each event from the high-frequency slope of
its residual (observed spectrum / fitted source) is biased when the corner frequency (fc)
is fitted freely: the fit lowers fc to absorb the attenuation, the residual slope that
is left is small, and Q comes out far too high. On real data (station HAQS, 73 tectonic
events, 35-290 km) this estimator gave Q ~ 4200 and median stress drops ~0.1 MPa, while
the apparent fc of events of similar size fell by a factor of 4 between 50 and 250 km.

The physical constraint used here: a source property cannot depend on how far away the
station is. For a candidate (kappa_0, Q) every spectrum is corrected with

    t*_i = kappa_0 + R_i / (Q beta)

fc and the plateau are refitted, and the corner frequency is regressed on moment
magnitude (Mw) and hypocentral distance (R):  ln fc = a + b Mw + c R.
Q is the value at which the distance slope c vanishes. kappa_0 cannot be fixed by that
condition (it shifts all fc together), so it is chosen as the value that minimises the
total spectral misfit along the c = 0 curve. Uncertainties come from an event bootstrap.

Events whose fitted fc sits at the upper edge of the band (fc is then only a lower bound)
are left out of the distance regression; candidate (kappa_0, Q) values for which more
than `max_edge_fraction` of the events are at the edge are excluded altogether.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np


def bin_event_spectra(freqs_list: Sequence[np.ndarray], spec_list: Sequence[np.ndarray],
                      fmin: float, fmax: float, n_bins: int = 40,
                      noise_list: Optional[Sequence[Optional[np.ndarray]]] = None,
                      snr_min: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    """ln velocity amplitude averaged in log-spaced bins -> (centres, Y[n_events, n_bins]) with NaN gaps."""
    edges = np.logspace(np.log10(fmin), np.log10(fmax), n_bins + 1)
    cen = np.sqrt(edges[1:] * edges[:-1])
    Y = np.full((len(spec_list), n_bins), np.nan)
    for i, (f, v) in enumerate(zip(freqs_list, spec_list)):
        f = np.asarray(f, float); v = np.asarray(v, float)
        ok = np.isfinite(f) & np.isfinite(v) & (f > 0) & (v > 0)
        f, v = f[ok], v[ok]
        b = np.searchsorted(edges, f, side="right") - 1
        inb = (b >= 0) & (b < n_bins)
        b, lv = b[inb], np.log(v[inb])
        cnt = np.bincount(b, minlength=n_bins)
        s = np.bincount(b, weights=lv, minlength=n_bins)
        row = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        if noise_list is not None and noise_list[i] is not None and snr_min > 0:
            n = np.asarray(noise_list[i], float)
            if n.size == ok.size:
                n = n[ok][inb]
                ln_n = np.bincount(b, weights=np.log(np.maximum(n, 1e-300)), minlength=n_bins)
                ln_n = np.where(cnt > 0, ln_n / np.maximum(cnt, 1), np.nan)
                row = np.where(row - ln_n >= np.log(snr_min), row, np.nan)   # bin-level SNR
        Y[i] = row
    return cen, Y


def fit_corners(Y: np.ndarray, cen: np.ndarray, tstar: Optional[np.ndarray], lnfc_grid: np.ndarray,
                atten: Optional[np.ndarray] = None):
    """
    Least-squares Brune fit of every event at once (plateau profiled out).
    Correction is exp(+pi f t*_i) or, if `atten` (n_events x n_bins, natural-log attenuation
    exponent) is given, exp(+atten).
    """
    M = np.isfinite(Y)
    n = M.sum(axis=1).astype(float)
    corr = atten if atten is not None else np.pi * cen[None, :] * tstar[:, None]
    base = np.where(M, Y - np.log(2 * np.pi * cen)[None, :] + corr, 0.0)
    best = np.full(Y.shape[0], np.inf); fc = np.zeros(Y.shape[0]); lnom = np.zeros(Y.shape[0])
    for g in lnfc_grid:
        r = np.where(M, base + np.log1p((cen[None, :] / np.exp(g)) ** 2), 0.0)
        m = r.sum(1) / np.maximum(n, 1)
        ss = (r ** 2).sum(1) - n * m ** 2
        upd = ss < best
        best[upd], fc[upd], lnom[upd] = ss[upd], np.exp(g), m[upd]
    f_top = np.array([cen[M[i]].max() if M[i].any() else np.nan for i in range(Y.shape[0])])
    return fc, lnom, best, fc >= 0.9 * f_top


def _mw(lnom, R_km, phys):
    M0 = (4 * np.pi * phys["rho"] * phys["beta"] ** 3 * R_km * 1e3 * np.exp(lnom)
          / (phys["F"] * phys.get("free_surface", 2.0) * phys.get("rp", 1.0) * phys.get("part", 1.0)))
    return (2.0 / 3.0) * (np.log10(np.maximum(M0, 1e-30)) - 9.1)


def _slope_c(fc, mw, R):
    X = np.column_stack([np.ones(fc.size), mw, R / 100.0])
    b, *_ = np.linalg.lstsq(X, np.log(fc), rcond=None)
    return float(b[2])


def _solve(Y, cen, R, phys, beta_km, kappa_grid, q_grid, lnfc_grid, max_edge_fraction):
    out = []
    for k0 in kappa_grid:
        cs, ok_q, mis = [], [], []
        for Q in q_grid:
            t = k0 + (R / (Q * beta_km) if np.isfinite(Q) else 0.0)
            fc, lnom, ss, edge = fit_corners(Y, cen, np.broadcast_to(t, R.shape).astype(float), lnfc_grid)
            cs.append(_slope_c(fc[~edge], _mw(lnom[~edge], R[~edge], phys), R[~edge]) if (~edge).sum() >= 6 else np.nan)
            ok_q.append(edge.mean() <= max_edge_fraction)
            mis.append(ss.sum())
        cs, ok_q, mis = np.array(cs), np.array(ok_q), np.array(mis)
        root = np.nan; mis_root = np.nan; status = "ok"
        # scan from high Q (weak attenuation) downwards for the first sign change - to +
        idx = [j for j in range(len(q_grid) - 1, 0, -1) if ok_q[j] and ok_q[j - 1]]
        for j in idx:
            if cs[j] <= 0 < cs[j - 1] or cs[j] < 0 <= cs[j - 1]:
                x0, x1 = np.log(q_grid[j - 1]), np.log(q_grid[j] if np.isfinite(q_grid[j]) else q_grid[j - 1] * 10)
                w = cs[j - 1] / (cs[j - 1] - cs[j])
                root = float(np.exp(x0 + w * (x1 - x0)))
                mis_root = float(mis[j - 1] + w * (mis[j] - mis[j - 1]))
                break
        if not np.isfinite(root):
            valid = cs[ok_q]
            if valid.size and np.all(valid >= 0):
                status = "no_leakage_without_path_attenuation"
            elif valid.size and np.all(valid < 0):
                status = "Q_below_resolvable_range"
            else:
                status = "no_root"
        out.append({"kappa0": float(k0), "Q": root, "misfit": mis_root, "status": status, "c": cs, "ok": ok_q})
    good = [o for o in out if np.isfinite(o["Q"])]
    if not good:
        return None, out
    return min(good, key=lambda o: o["misfit"]), out


def estimate_q_fc_invariance(freqs_list, spec_list, dist_km, phys: Dict[str, float], beta_km_s: float,
                             fmin: float, fmax: float, noise_list=None, snr_min: float = 3.0,
                             kappa_grid: Optional[Sequence[float]] = None,
                             q_grid: Optional[Sequence[float]] = None, n_boot: int = 100,
                             max_edge_fraction: float = 0.5, seed: int = 0,
                             progress: Optional[Callable[[float, str], None]] = None) -> Dict[str, object]:
    cen, Y = bin_event_spectra(freqs_list, spec_list, fmin, fmax, noise_list=noise_list, snr_min=snr_min)
    R = np.asarray(dist_km, float)
    keep = (np.isfinite(Y).sum(1) >= 8) & np.isfinite(R) & (R > 0)
    Y, R = Y[keep], R[keep]
    res: Dict[str, object] = {"n_events": int(keep.sum()), "used_mask": keep}
    if keep.sum() < 8 or R.max() / R.min() < 2.0:
        res["status"] = "insufficient_events_or_distance_range"
        return res
    kappa_grid = np.asarray(kappa_grid if kappa_grid is not None else np.arange(0.0, 0.06001, 0.0025))
    q_grid = np.asarray(q_grid if q_grid is not None else np.r_[np.geomspace(50, 20000, 28), np.inf])
    lnfc_grid = np.linspace(np.log(max(0.1, fmin / 3)), np.log(fmax * 1.5), 110)
    best, table = _solve(Y, cen, R, phys, beta_km_s, kappa_grid, q_grid, lnfc_grid, max_edge_fraction)
    res.update({"table": table, "q_grid": q_grid, "kappa_grid": kappa_grid})
    if best is None:
        res["status"] = table[0]["status"] if table else "no_root"
        return res
    rng = np.random.default_rng(seed)
    kb, qb = [], []
    k_idx = int(np.argmin(np.abs(kappa_grid - best["kappa0"])))
    k_local = kappa_grid[max(0, k_idx - 2): k_idx + 3]           # local kappa search keeps it fast
    for b in range(n_boot):
        pick = rng.integers(0, R.size, R.size)
        bb, _ = _solve(Y[pick], cen, R[pick], phys, beta_km_s, k_local, q_grid, lnfc_grid, max_edge_fraction)
        if bb is not None:
            kb.append(bb["kappa0"]); qb.append(bb["Q"])
        if progress and b % 10 == 0:
            progress(b / max(n_boot, 1), f"Q bootstrap {b}/{n_boot}")
    qb, kb = np.array(qb), np.array(kb)
    res.update({
        "status": "ok", "Q": best["Q"], "kappa0": best["kappa0"],
        "Q_boot": qb, "kappa0_boot": kb,
        "Q_p16": float(np.percentile(qb, 16)) if qb.size else np.nan,
        "Q_p84": float(np.percentile(qb, 84)) if qb.size else np.nan,
        "kappa0_p16": float(np.percentile(kb, 16)) if kb.size else np.nan,
        "kappa0_p84": float(np.percentile(kb, 84)) if kb.size else np.nan,
        "boot_success": float(qb.size / max(n_boot, 1)),
        "c_curve": table[int(np.argmin(np.abs(kappa_grid - best["kappa0"])))]["c"],
    })
    return res
