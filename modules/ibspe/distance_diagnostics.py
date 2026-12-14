"""
Does path attenuation leak into the corner frequency (single station)?

If attenuation is under-corrected, the extra high-frequency decay of distant records
mimics a lower corner, so the corner frequency (fc) falls with hypocentral distance (R);
if it is over-corrected, fc rises with R. Because fc also scales with moment magnitude
(Mw), the test removes the magnitude trend first:

    ln fc_i = a + b Mw_i + c R_i + e_i

c (per 100 km) with a Student-t 95 % interval is the leakage slope. The corner-frequency
residual  r_i = ln fc_i - (a + b Mw_i)  is what the residual-versus-distance figure shows.
It is computed for the Pass 0 (uncorrected) and the final (corrected) corner
frequencies: a slope that is negative before correction and flat after it is the
evidence that the attenuation model works.

source_plausibility() flags events whose results are physically questionable instead of
silently clipping them.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats as sps

# Effect size below which a statistically detectable slope is treated as negligible:
# 0.05 ln-units per 100 km is a 5 % change of fc over 100 km.
PRACTICAL_SLOPE = 0.05

# Plausible static stress-drop range for crustal earthquakes (MPa). Compilations
# (Allmann & Shearer 2009; Abercrombie 2021) span roughly 0.1-100 MPa; values outside
# 0.01-100 MPa almost always indicate a fitting problem (fc at the band edge, wrong t*).
STRESS_DROP_RANGE_MPA = (0.01, 100.0)


def _regress(lnfc: np.ndarray, mw: np.ndarray, R: np.ndarray) -> Dict[str, object]:
    n = lnfc.size
    X = np.column_stack([np.ones(n), mw, R / 100.0])
    beta, *_ = np.linalg.lstsq(X, lnfc, rcond=None)
    resid = lnfc - X @ beta
    dof = max(n - 3, 1)
    s2 = float(resid @ resid / dof)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tcrit = float(sps.t.ppf(0.975, dof))
    # residual after removing ONLY the magnitude trend (for the figure)
    Xm = X[:, :2]
    bm, *_ = np.linalg.lstsq(Xm, lnfc, rcond=None)
    r_mw = lnfc - Xm @ bm
    return {"c_per_100km": float(beta[2]), "ci_low": float(beta[2] - tcrit * se[2]),
            "ci_high": float(beta[2] + tcrit * se[2]), "p_value": float(2 * sps.t.sf(abs(beta[2] / se[2]), dof))
            if se[2] > 0 else float("nan"), "b_per_Mw": float(beta[1]), "residual": r_mw}


def fc_distance_diagnostic_single(summary_df: pd.DataFrame,
                                  practical_threshold: float = PRACTICAL_SLOPE) -> dict:
    """Leakage test on a single-station summary (columns fc_median_Hz, Mw_median, dist_km[, fc_app_pass0_Hz])."""
    need = {"fc_median_Hz", "Mw_median", "dist_km"}
    if summary_df is None or not need.issubset(summary_df.columns):
        return {"verdict": "Distance diagnostic unavailable (summary lacks distance column).",
                "c_per_100km": np.nan}
    cols = ["event_id"] + sorted(need) + (["fc_app_pass0_Hz"] if "fc_app_pass0_Hz" in summary_df else [])
    df = summary_df[cols].copy()
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=list(need))
    df = df[df["fc_median_Hz"] > 0]
    n = len(df)
    if n < 5 or df["dist_km"].max() / max(df["dist_km"].min(), 1e-3) < 1.5:
        return {"verdict": "Too few events or too narrow a distance range for the diagnostic.",
                "c_per_100km": np.nan, "n": n}
    R = df["dist_km"].values
    mw = df["Mw_median"].values
    fin = _regress(np.log(df["fc_median_Hz"].values), mw, R)
    per_event = pd.DataFrame({"event_id": df["event_id"].values, "dist_km": R, "Mw": mw,
                              "fc_final_Hz": df["fc_median_Hz"].values,
                              "lnfc_residual_final": fin.pop("residual")})
    p0 = None
    if "fc_app_pass0_Hz" in df and df["fc_app_pass0_Hz"].gt(0).sum() >= 5:
        ok = df["fc_app_pass0_Hz"].gt(0).values
        p0 = _regress(np.log(df["fc_app_pass0_Hz"].values[ok]), mw[ok], R[ok])
        res0 = np.full(n, np.nan)
        res0[ok] = p0.pop("residual")
        per_event["fc_pass0_Hz"] = df["fc_app_pass0_Hz"].values
        per_event["lnfc_residual_pass0"] = res0
    corr_mw_r = float(np.corrcoef(mw, R)[0, 1])

    c, lo, hi = fin["c_per_100km"], fin["ci_low"], fin["ci_high"]
    significant = hi < 0 or lo > 0
    material = abs(c) >= practical_threshold
    rng = f"(c = {c:+.3f} per 100 km at fixed Mw, 95% CI {lo:+.3f} to {hi:+.3f})"
    if significant and material and c < 0:
        verdict = "LEAKAGE: corrected fc still falls with distance " + rng + "; attenuation is under-corrected at long range."
    elif significant and material:
        verdict = "OVER-CORRECTION: corrected fc rises with distance " + rng + "; attenuation is over-corrected at long range."
    elif significant:
        verdict = "OK: a distance trend is statistically detectable but below the practical threshold " + rng + "."
    else:
        verdict = "OK: no significant distance trend in the corrected fc " + rng + "."
    if p0 is not None:
        verdict += f" Before correction (Pass 0) the slope was {p0['c_per_100km']:+.3f} per 100 km."
    if abs(corr_mw_r) > 0.6:
        verdict += f" Caution: Mw and distance are correlated (r = {corr_mw_r:.2f}), so the test is weak."
    return {**fin, "n": n, "corr_Mw_R": corr_mw_r, "pass0": p0, "per_event": per_event, "verdict": verdict}


def source_plausibility(summary_df: pd.DataFrame, fmin: float, fmax: float,
                        t_star_max: Optional[float] = None) -> pd.Series:
    """Per-event plausibility flag ('' when nothing is questionable)."""
    flags = []
    for _, r in summary_df.iterrows():
        f = []
        fc = pd.to_numeric(r.get("fc_median_Hz"), errors="coerce")
        sd = pd.to_numeric(r.get("stress_drop_median_MPa"), errors="coerce")
        fc0 = pd.to_numeric(r.get("fc_app_pass0_Hz"), errors="coerce")
        ts = pd.to_numeric(r.get("t_star_event_s"), errors="coerce")
        if np.isfinite(fc) and fc >= 0.9 * fmax:
            f.append("fc at upper band edge (stress drop unreliable)")
        if np.isfinite(fc) and fc <= 1.1 * fmin:
            f.append("fc at lower band edge")
        if np.isfinite(sd) and not (STRESS_DROP_RANGE_MPA[0] <= sd <= STRESS_DROP_RANGE_MPA[1]):
            f.append(f"stress drop {sd:.3g} MPa outside {STRESS_DROP_RANGE_MPA[0]}-{STRESS_DROP_RANGE_MPA[1]} MPa")
        # (No flag on the size of the fc change itself: a large rise of fc after the
        #  attenuation correction is expected for distant events and is not a defect.)
        if t_star_max and np.isfinite(ts) and ts >= 0.95 * t_star_max:
            f.append("t* at its prior upper bound")
        flags.append("; ".join(f))
    return pd.Series(flags, index=summary_df.index, name="plausibility_flag")
