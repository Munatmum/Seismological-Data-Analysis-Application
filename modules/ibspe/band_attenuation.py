"""
Frequency-dependent quality factor from ONE station: Q(f) = Q0 f^eta.

Same principle as the constant-Q estimator (q_invariance.py): a source property cannot
depend on the distance to the station. Each trial (Q0, eta) corrects every spectrum by

    exp[ pi f kappa_0 + pi f^(1-eta) R / (beta Q0) ]

(kappa_0 held at the station value), fc and the plateau are refitted, and the slope c of
ln fc against distance at fixed moment magnitude is computed. For every eta the Q0 that
makes c = 0 is found; eta is then chosen as the value that minimises the total spectral
misfit along that c = 0 curve. An event bootstrap gives the uncertainty of eta, Q0 and
Q(f). If the misfit hardly changes with eta, the frequency dependence is reported as
unresolved - a single station often constrains Q at the dominant frequencies well but
its frequency slope only weakly.

Why not fit t* separately in frequency bands? Using residuals relative to source spectra
that were themselves fitted with an assumed attenuation model returns (mostly) the
assumed model, and narrow bands give very noisy slopes. That approach was tested on
real single-station data and rejected.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .q_invariance import _mw, _slope_c, bin_event_spectra, fit_corners


def _curve(Y, cen, R, phys, beta_km, kappa0, eta, q_grid, lnfc_grid, max_edge_fraction):
    cs, ok, mis = [], [], []
    for Q0 in q_grid:
        att = np.pi * cen[None, :] * kappa0 + np.pi * cen[None, :] ** (1 - eta) * R[:, None] / (beta_km * Q0)
        fc, lnom, ss, edge = fit_corners(Y, cen, None, lnfc_grid, atten=att)
        cs.append(_slope_c(fc[~edge], _mw(lnom[~edge], R[~edge], phys), R[~edge]) if (~edge).sum() >= 6 else np.nan); ok.append(edge.mean() <= max_edge_fraction); mis.append(ss.sum())
    cs, ok, mis = map(np.asarray, (cs, ok, mis))
    for j in range(len(q_grid) - 1, 0, -1):
        if ok[j] and ok[j - 1] and (cs[j] <= 0 < cs[j - 1] or cs[j] < 0 <= cs[j - 1]):
            w = cs[j - 1] / (cs[j - 1] - cs[j])
            q = float(np.exp(np.log(q_grid[j - 1]) + w * (np.log(q_grid[j]) - np.log(q_grid[j - 1]))))
            return q, float(mis[j - 1] + w * (mis[j] - mis[j - 1]))
    return np.nan, np.nan


def _solve(Y, cen, R, phys, beta_km, kappa0, eta_grid, q_grid, lnfc_grid, mef):
    rows = [(eta, *_curve(Y, cen, R, phys, beta_km, kappa0, eta, q_grid, lnfc_grid, mef)) for eta in eta_grid]
    df = pd.DataFrame(rows, columns=["eta", "Q0", "misfit"])
    good = df.dropna()
    return (good.loc[good["misfit"].idxmin()] if len(good) else None), df


def estimate_q_frequency_dependence(freqs_list, spec_list, dist_km, phys: Dict[str, float], beta_km_s: float,
                                    fmin: float, fmax: float, kappa0_s: float = 0.0, noise_list=None,
                                    snr_min: float = 3.0, eta_grid: Optional[Sequence[float]] = None,
                                    n_boot: int = 50, max_edge_fraction: float = 0.5, seed: int = 0,
                                    station: str = "") -> Dict[str, object]:
    cen, Y = bin_event_spectra(freqs_list, spec_list, fmin, fmax, noise_list=noise_list, snr_min=snr_min)
    R = np.asarray(dist_km, float)
    keep = (np.isfinite(Y).sum(1) >= 8) & np.isfinite(R) & (R > 0)
    Y, R = Y[keep], R[keep]
    out: Dict[str, object] = {"station": station, "n_events": int(keep.sum()), "kappa0_s": kappa0_s}
    if keep.sum() < 8 or R.max() / R.min() < 2.0:
        out["status"] = "insufficient_events_or_distance_range"
        return out
    eta_grid = np.asarray(eta_grid if eta_grid is not None else np.round(np.arange(0.0, 0.91, 0.1), 2))
    q_grid = np.geomspace(20, 20000, 36)
    lnfc_grid = np.linspace(np.log(max(0.1, fmin / 3)), np.log(fmax * 1.5), 90)
    best, curve = _solve(Y, cen, R, phys, beta_km_s, kappa0_s, eta_grid, q_grid, lnfc_grid, max_edge_fraction)
    out["curve"] = curve
    if best is None:
        out["status"] = "no_root"
        return out
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = rng.integers(0, R.size, R.size)
        b, _ = _solve(Y[pick], cen, R[pick], phys, beta_km_s, kappa0_s, eta_grid, q_grid, lnfc_grid, max_edge_fraction)
        if b is not None:
            boot.append((b["eta"], b["Q0"]))
    boot = np.array(boot) if boot else np.empty((0, 2))
    f = np.geomspace(max(fmin, 0.5), fmax, 40)
    Qf = boot[:, 1:2] * f[None, :] ** boot[:, 0:1] if boot.size else np.empty((0, f.size))
    mis = curve.dropna()
    rel = (mis["misfit"].max() - mis["misfit"].min()) / mis["misfit"].min() if len(mis) > 1 else 0.0
    resolved = bool(rel > 0.01 and boot.size and np.ptp(np.percentile(boot[:, 0], [16, 84])) < 0.5)
    out.update({
        "status": "ok", "eta": float(best["eta"]), "Q0": float(best["Q0"]), "misfit_range_rel": float(rel),
        "eta_resolved": resolved,
        "eta_16%": float(np.percentile(boot[:, 0], 16)) if boot.size else np.nan,
        "eta_84%": float(np.percentile(boot[:, 0], 84)) if boot.size else np.nan,
        "Q0_16%": float(np.percentile(boot[:, 1], 16)) if boot.size else np.nan,
        "Q0_84%": float(np.percentile(boot[:, 1], 84)) if boot.size else np.nan,
        "boot": boot, "f": f,
        "Qf_p16": np.percentile(Qf, 16, 0) if Qf.size else None,
        "Qf_p50": np.percentile(Qf, 50, 0) if Qf.size else None,
        "Qf_p84": np.percentile(Qf, 84, 0) if Qf.size else None,
    })
    out["table"] = pd.DataFrame({"f_Hz": [1, 2, 5, 10, 20],
                                 "Q_median": [np.median(boot[:, 1] * x ** boot[:, 0]) if boot.size else np.nan for x in (1, 2, 5, 10, 20)],
                                 "Q_16%": [np.percentile(boot[:, 1] * x ** boot[:, 0], 16) if boot.size else np.nan for x in (1, 2, 5, 10, 20)],
                                 "Q_84%": [np.percentile(boot[:, 1] * x ** boot[:, 0], 84) if boot.size else np.nan for x in (1, 2, 5, 10, 20)]})
    return out


def estimate_q_frequency_dependence_from_engine(engine, inversion_result, **kw) -> Dict[str, object]:
    """Convenience wrapper using an IterativeBayesianInversion engine and its result."""
    F, S, N, R = [], [], [], []
    for ev in engine.events:
        f, v, _, dist = engine._prepare_event_data(ev)
        F.append(f); S.append(v); R.append(dist)
        ns, nf = ev.get("noise_spec"), ev.get("noise_freqs")
        N.append(np.interp(f, np.asarray(nf if nf is not None else ev["freqs"], float), np.asarray(ns, float))
                 if ns is not None and len(ns) > 3 else None)
    k0 = inversion_result.kappa_0_ms / 1000.0 if getattr(inversion_result, "kappa0_is_site_only", False) else 0.0
    beta_km = float(engine.physics_params.get("beta", 3500.0)) / 1000.0
    return estimate_q_frequency_dependence(F, S, R, engine.physics_params, beta_km, engine.fmin, engine.fmax,
                                           kappa0_s=k0, noise_list=N if any(n is not None for n in N) else None,
                                           station=inversion_result.station_id, **kw)


def plot_q_frequency_dependence(res: Dict[str, object], q_constant: Optional[float] = None) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    cv = res.get("curve")
    if cv is not None:
        ok = cv["Q0"].notna()
        sc = a1.scatter(cv.loc[ok, "eta"], cv.loc[ok, "Q0"], c=cv.loc[ok, "misfit"], cmap="viridis_r", s=60, zorder=3)
        fig.colorbar(sc, ax=a1, label="total spectral misfit")
        if res.get("status") == "ok":
            a1.scatter([res["eta"]], [res["Q0"]], marker="*", s=250, color="#d62728", zorder=4, label="minimum misfit")
            b = res["boot"]
            if b.size:
                a1.scatter(b[:, 0], b[:, 1], s=8, color="0.5", alpha=0.4, label="bootstrap")
        a1.set_yscale("log"); a1.set_xlabel(r"Frequency exponent $\eta$", fontweight="bold")
        a1.set_ylabel(r"$Q_0$ giving no fc-distance trend", fontweight="bold")
        a1.set_title(f"(A) c = 0 curve — {res.get('station', '')}", fontweight="bold", fontsize=10)
        a1.grid(True, which="both", alpha=0.4, ls="--"); a1.legend(fontsize=8)
    if res.get("status") == "ok" and res.get("Qf_p50") is not None:
        f = res["f"]
        a2.fill_between(f, res["Qf_p16"], res["Qf_p84"], color="#1f77b4", alpha=0.25, lw=0, label="16-84 %")
        a2.plot(f, res["Qf_p50"], color="#1f77b4", lw=2,
                label=fr"$Q(f) = {res['Q0']:.0f}\,f^{{{res['eta']:.2f}}}$")
        if q_constant:
            a2.axhline(q_constant, color="k", ls="--", lw=1, label=f"constant Q = {q_constant:.0f}")
        a2.set_xscale("log"); a2.set_yscale("log")
        a2.set_xlabel("Frequency (Hz)", fontweight="bold"); a2.set_ylabel("Quality factor Q(f)", fontweight="bold")
        tag = "" if res.get("eta_resolved") else " (eta weakly resolved)"
        a2.set_title("(B) Frequency-dependent Q" + tag, fontweight="bold", fontsize=10)
        a2.grid(True, which="both", alpha=0.4, ls="--"); a2.legend(fontsize=8)
    fig.tight_layout()
    return fig
