"""
One table for Q, kappa_0 and stress drop.

station_summary_row()  - one row per station run: attenuation (Q, kappa_0, optional
                         Q(f) = Q0 f^eta), leakage test, and the distribution of the
                         event stress drops / corner frequencies / magnitudes.
events_with_station_terms() - the per-event table with the station terms appended, so
                         rows from several stations can be concatenated.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def station_summary_row(result, qf: Optional[Dict[str, object]] = None) -> pd.DataFrame:
    df = result.summary_df
    sd = _num(df.get("stress_drop_median_MPa"))
    fc = _num(df.get("fc_median_Hz"))
    mw = _num(df.get("Mw_median"))
    R = _num(df.get("dist_km")) if "dist_km" in df else pd.Series(dtype=float)
    flags = df.get("plausibility_flag", pd.Series([""] * len(df))).fillna("")
    ok = flags == ""
    dd = getattr(result, "distance_diagnostic", {}) or {}
    diag = result.iterations[-1].attenuation_diagnostics or {}
    row = {
        "station": result.station_id, "phase": result.phase, "n_events": len(df),
        "R_min_km": float(R.min()) if len(R) else np.nan, "R_max_km": float(R.max()) if len(R) else np.nan,
        "attenuation_model": getattr(result, "attenuation_model", "station"),
        "Q_estimator": diag.get("q_estimator", ""),
        "Q_16%": getattr(result, "Q_station_p16", np.nan), "Q_median": getattr(result, "Q_station", np.nan),
        "Q_84%": getattr(result, "Q_station_p84", np.nan),
        "Q_residual_slope (biased)": diag.get("Q_residual_slope", np.nan),
        "Q_resolution": getattr(result, "Q_resolution", ""),
        "kappa0_resolution": getattr(result, "kappa0_resolution", ""),
        "tau_t_star_ms": 1000.0 * getattr(result, "tau_t_star_s", np.nan),
        "kappa0_16%_ms": getattr(result, "kappa_0_ms_p16", np.nan), "kappa0_median_ms": result.kappa_0_ms,
        "kappa0_84%_ms": getattr(result, "kappa_0_ms_p84", np.nan),
        "kappa0_is_site_only": bool(getattr(result, "kappa0_is_site_only", False)),
        "Q0": np.nan, "Q0_16%": np.nan, "Q0_84%": np.nan,
        "eta": np.nan, "eta_16%": np.nan, "eta_84%": np.nan, "Q_at_10Hz": np.nan,
        "Q_at_10Hz_16%": np.nan, "Q_at_10Hz_84%": np.nan,
        "fc_distance_slope_per_100km": dd.get("c_per_100km", np.nan),
        "fc_distance_ci_low": dd.get("ci_low", np.nan), "fc_distance_ci_high": dd.get("ci_high", np.nan),
        "Mw_min": float(mw.min()), "Mw_max": float(mw.max()),
        "fc_median_Hz": float(fc.median()),
        "stress_drop_median_MPa": float(sd.median()),
        "stress_drop_16%_of_events": float(sd.quantile(0.16)),
        "stress_drop_84%_of_events": float(sd.quantile(0.84)),
        "stress_drop_median_unflagged_MPa": float(sd[ok].median()) if ok.any() else np.nan,
        "n_flagged": int((~ok).sum()),
        "fmin_Hz": getattr(result, "fmin", np.nan),
        "fmax_Hz": getattr(result, "fmax", np.nan),
        "moment_distance_slope_per_100km": np.nan,
        "moment_distance_ci_low": np.nan,
        "moment_distance_ci_high": np.nan,
    }
    md = getattr(result, "moment_distance", None) or {}
    if md.get("status") == "ok":
        row.update({"moment_distance_slope_per_100km": md["slope_per_100km"],
                    "moment_distance_ci_low": md["ci_low"], "moment_distance_ci_high": md["ci_high"]})
    if qf and qf.get("status") == "ok" and qf.get("station") == result.station_id:
        row.update({"Q0": qf["Q0"], "eta": qf["eta"], "eta_16%": qf["eta_16%"], "eta_84%": qf["eta_84%"],
                    "Q0_16%": qf.get("Q0_16%", np.nan), "Q0_84%": qf.get("Q0_84%", np.nan),
                    "Q_at_10Hz": float(qf["Q0"] * 10 ** qf["eta"])})
        b = qf.get("boot")
        if b is not None and np.size(b):
            q10 = np.asarray(b)[:, 1] * 10.0 ** np.asarray(b)[:, 0]
            row.update({"Q_at_10Hz_16%": float(np.percentile(q10, 16)),
                        "Q_at_10Hz_84%": float(np.percentile(q10, 84))})
    return pd.DataFrame([row])


def events_with_station_terms(result) -> pd.DataFrame:
    df = result.summary_df.copy()
    df["station"] = result.station_id
    df["phase"] = result.phase
    df["Q_station"] = getattr(result, "Q_station", np.nan)
    df["kappa0_station_ms"] = result.kappa_0_ms
    df["attenuation_model"] = getattr(result, "attenuation_model", "station")
    return df
