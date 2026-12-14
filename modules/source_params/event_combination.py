"""
================================================================================
 event_combination.py  --  one value per earthquake, with an honest uncertainty
================================================================================

Every station measures the same earthquake independently, so each source
parameter of an event is available as K station estimates, each with its own
(within-station) uncertainty.  This module combines them into one event value
whose uncertainty accounts for BOTH

  * the within-station uncertainty of every estimate (posterior 16-84 %), and
  * the real disagreement between stations (radiation pattern, site and path
    effects, attenuation left in the spectra), which is usually the larger one.

Model (random effects, in log10 units)
--------------------------------------
For parameter X of event e, phase p, measured at station j:

    y_ej = log10 X_ej = mu_e + delta_ej + eps_ej
    delta_ej ~ N(0, tau^2)        between-station scatter, shared by the data set
    eps_ej   ~ N(0, s_ej^2)       within-station uncertainty, s from the 16-84 %

mu_e is the event value.  tau^2 is estimated once per parameter and phase by
restricted maximum likelihood (REML) from every event recorded at two or more
stations (Viechtbauer 2005; Harville 1977); pooling across events is what makes
tau usable for events recorded at only one to three stations, where a per-event
estimate would be meaningless.

    w_ej   = 1 / (s_ej^2 + tau^2)
    mu_e   = sum_j w_ej y_ej / sum_j w_ej
    SE_e^2 = max(1, q_e) / sum_j w_ej
    q_e    = sum_j w_ej (y_ej - mu_e)^2 / (K_e - 1)          (K_e >= 2)

The factor max(1, q_e) is the modified Hartung-Knapp correction (Knapp &
Hartung 2003; Roever, Knapp & Friede 2015; Jackson et al. 2017): if the
stations of THIS event disagree more than the data-set scatter predicts, the
interval widens accordingly, and it is never narrower than the model interval.
Intervals use Student t quantiles -- with K_e - 1 degrees of freedom when the
event's own scatter drives the width (q_e > 1), otherwise with the residual
degrees of freedom of the pooled tau estimate -- so a small number of stations
or of calibrating records widens the interval instead of being ignored.

A single-station event gets mu = y and SE^2 = s^2 + tau^2: its value carries
the typical between-station scatter even though only one station saw it.

Derived parameters
------------------
* Mw is a linear function of log10 M0, so its interval is M0's interval
  transformed exactly.
* Stress drop and source radius are combined in their own right from the
  station values (each station's Delta-sigma posterior already carries that
  station's M0-fc correlation).  As a consistency check the stress drop
  implied by the combined M0 and fc (with each station's own model constants)
  is reported beside it.

A bootstrap over stations (resampling stations with replacement, recomputing
the weighted mean) is reported for events with >= 5 stations as an independent
check; it is not used below five stations, where it is known to understate the
uncertainty.

Omega_0 and t* are not combined: Omega_0 depends on the station's distance and
spreading correction and t* on the path, so they are station quantities, kept
with their own uncertainties in the station tables.

References
----------
Harville (1977) JASA 72, 320-338.  Knapp & Hartung (2003) Stat Med 22,
2693-2710.  Viechtbauer (2005) J Educ Behav Stat 30, 261-293.  Roever, Knapp &
Friede (2015) BMC Med Res Methodol 15, 99.  Jackson, Law, Rücker & Schwarzer
(2017) Stat Med 36, 3923-3934.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "PARAMS", "station_records_from_ibspe_events", "station_records_from_cnn_rows",
    "combine_events", "random_effects_pooled", "CombinationResult", "METHOD_NOTE",
]

#: Event parameters that are combined, with their output column stem and unit.
PARAMS = {
    "M0": ("M0_Nm", "N m"),
    "fc": ("fc_Hz", "Hz"),
    "radius": ("radius_m", "m"),
    "stress_drop": ("stress_drop_MPa", "MPa"),
}

P16, P84 = stats.norm.cdf(-1.0), stats.norm.cdf(1.0)      # 0.1587, 0.8413
ESS_MIN = 400          # IB-SPE default convergence test (ESS >= 400)

METHOD_NOTE = (
    "Event values combine the station estimates with a random-effects model in log10 "
    "units: weights 1/(s_j² + τ²), where s_j is each station's own 16–84 % half-width and τ "
    "the between-station scatter estimated by REML from all events recorded at two or more "
    "stations. Intervals use the modified Hartung–Knapp correction (never narrower than the "
    "model allows; wider when an event's stations disagree more than usual) and Student-t "
    "quantiles. Mw follows exactly from M0. A bootstrap over stations is shown as a check "
    "for events with five or more stations.")


# ----------------------------------------------------------------------------
#  Station records: one row per (event, phase, station, parameter)
# ----------------------------------------------------------------------------
def _sigma_from_bounds(lo, hi) -> float:
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return float("nan")
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0 or hi <= 0 or hi < lo:
        return float("nan")
    return 0.5 * (np.log10(hi) - np.log10(lo))


def _txt(v) -> str:
    """Text cell; empty for NaN/None (pandas reads empty CSV cells as NaN)."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    t = str(v).strip()
    return "" if t.lower() in ("nan", "none") else t


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def station_records_from_ibspe_events(events_df: pd.DataFrame) -> pd.DataFrame:
    """Long table of station estimates from IB-SPE event tables (``_events.csv``).

    Also works with tables that lack the M0 and radius intervals: M0 bounds
    then come from the Mw bounds (log10 M0 = 1.5 Mw + 9.1) and radius bounds
    from the fc bounds (radius is proportional to 1/fc at a station).
    """
    from modules.ibspe.moment_distance import event_tag

    if events_df is None or events_df.empty:
        return pd.DataFrame()
    out: List[Dict[str, Any]] = []
    for _, r in events_df.iterrows():
        eid = str(r.get("event_id", ""))
        base = {"event": event_tag(eid), "event_id": eid,
                "phase": _txt(r.get("phase")), "station": _txt(r.get("station")),
                "dist_km": _num(r.get("dist_km")), "ess_fc": _num(r.get("ESS_fc"))}
        fc, fc16, fc84 = _num(r.get("fc_median_Hz")), _num(r.get("fc_16%")), _num(r.get("fc_84%"))
        mw, mw16, mw84 = _num(r.get("Mw_median")), _num(r.get("Mw_16%")), _num(r.get("Mw_84%"))
        m0 = _num(r.get("M0_median_Nm"))
        if not np.isfinite(m0) and np.isfinite(mw):
            m0 = 10 ** (1.5 * mw + 9.1)
        m016, m084 = _num(r.get("M0_16%_Nm")), _num(r.get("M0_84%_Nm"))
        if not (np.isfinite(m016) and np.isfinite(m084)) and np.isfinite(mw16) and np.isfinite(mw84):
            m016, m084 = 10 ** (1.5 * mw16 + 9.1), 10 ** (1.5 * mw84 + 9.1)
        sd, sd16, sd84 = (_num(r.get("stress_drop_median_MPa")), _num(r.get("stress_drop_16%")),
                          _num(r.get("stress_drop_84%")))
        rad, r16, r84 = _num(r.get("radius_median_m")), _num(r.get("radius_16%_m")), _num(r.get("radius_84%_m"))
        if np.isfinite(rad) and not (np.isfinite(r16) and np.isfinite(r84)) \
                and np.isfinite(fc) and np.isfinite(fc16) and np.isfinite(fc84) and fc16 > 0:
            r16, r84 = rad * fc / fc84, rad * fc / fc16
        flag = _txt(r.get("plausibility_flag"))
        status = _txt(r.get("status"))
        for par, val, lo, hi in (("M0", m0, m016, m084), ("fc", fc, fc16, fc84),
                                 ("radius", rad, r16, r84), ("stress_drop", sd, sd16, sd84)):
            if np.isfinite(val) and val > 0:
                out.append({**base, "param": par, "value": val, "y": np.log10(val),
                            "s": _sigma_from_bounds(lo, hi), "flag": flag, "status": status})
    return pd.DataFrame(out)


def station_records_from_cnn_rows(rows: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """Long table of station estimates from CNN predictions."""
    from modules.ibspe.moment_distance import event_tag

    out: List[Dict[str, Any]] = []
    for r in rows or []:
        if not r.get("ok"):
            continue
        base = {"event": event_tag(r.get("event_id", "")), "event_id": str(r.get("event_id", "")),
                "phase": str(r.get("phase", "") or ""), "station": str(r.get("station", "") or ""),
                "dist_km": _num(r.get("distance_km")), "flag": "fc outside band" if r.get("fc_outside_band") else "",
                "status": ""}
        fc = _num(r.get("fc_hz"))
        sfc = _num(r.get("sd_log10_fc"))
        items = (("M0", _num(r.get("M0")), _sigma_from_bounds(r.get("M0_p16"), r.get("M0_p84"))),
                 ("fc", fc, sfc),
                 ("radius", _num(r.get("radius_m")), _sigma_from_bounds(r.get("radius_p16"), r.get("radius_p84"))),
                 ("stress_drop", _num(r.get("stress_drop_mpa")),
                  _sigma_from_bounds(r.get("stress_drop_p16"), r.get("stress_drop_p84"))))
        for par, val, s in items:
            if np.isfinite(val) and val > 0:
                out.append({**base, "param": par, "value": val, "y": np.log10(val), "s": s})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
#  Random-effects estimation
# ----------------------------------------------------------------------------
@dataclass
class PooledFit:
    tau2: float
    dof: int                      # residual degrees of freedom: sum over events (K_e - 1)
    n_events_multi: int
    n_records: int
    estimable: bool
    note: str = ""


def _reml_negloglik(tau2: float, groups: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
    nll = 0.0
    for y, s2 in groups:
        v = s2 + tau2
        w = 1.0 / v
        sw = w.sum()
        mu = (w * y).sum() / sw
        nll += 0.5 * (np.log(v).sum() + np.log(sw) + (w * (y - mu) ** 2).sum())
    return nll


def random_effects_pooled(groups: Sequence[Tuple[np.ndarray, np.ndarray]]) -> PooledFit:
    """REML estimate of the between-station variance shared by all events.

    ``groups``: one (y, s^2) pair per event (log10 values, within variances).
    Only events with two or more stations carry information on tau.
    """
    multi = [(y, s2) for y, s2 in groups if y.size >= 2]
    dof = int(sum(y.size - 1 for y, _ in multi))
    n_rec = int(sum(y.size for y, _ in groups))
    if dof < 2:
        return PooledFit(0.0, dof, len(multi), n_rec, False,
                         "between-station scatter not estimable (fewer than two "
                         "degrees of freedom from multi-station events)")
    spread = max(float(np.var(np.concatenate([y - y.mean() for y, _ in multi]))), 1e-6)
    hi = max(4.0 * spread, 1.0)
    res = optimize.minimize_scalar(lambda t: _reml_negloglik(t * t, multi),
                                   bounds=(0.0, float(np.sqrt(hi))), method="bounded",
                                   options={"xatol": 1e-6})
    tau = float(res.x)
    # the bounded search never returns exactly zero; compare with the boundary
    if _reml_negloglik(0.0, multi) <= _reml_negloglik(tau * tau, multi):
        tau = 0.0
    return PooledFit(tau * tau, dof, len(multi), n_rec, True)


def _event_estimate(y: np.ndarray, s2: np.ndarray, fit: PooledFit) -> Dict[str, float]:
    k = y.size
    w = 1.0 / (s2 + fit.tau2)
    sw = w.sum()
    mu = float((w * y).sum() / sw)
    if k >= 2:
        q = float((w * (y - mu) ** 2).sum() / (k - 1))
    else:
        q = float("nan")
    hk = max(1.0, q) if np.isfinite(q) else 1.0
    se = float(np.sqrt(hk / sw))
    # degrees of freedom: the event's own when its scatter sets the width,
    # otherwise those of the pooled tau estimate
    if np.isfinite(q) and q > 1.0:
        df = k - 1
    elif fit.estimable:
        df = max(fit.dof, 1)
    else:
        df = max(k - 1, 1) if k >= 2 else np.inf
    t1 = float(stats.t.ppf(P84, df)) if np.isfinite(df) else 1.0
    t95 = float(stats.t.ppf(0.975, df)) if np.isfinite(df) else 1.959964
    return {"mu": mu, "se": se, "q": q, "hk": hk, "df": float(df), "t1": t1, "t95": t95,
            "within_sd": float(np.sqrt(np.median(s2))) if s2.size else float("nan")}


def _bootstrap(y, s2, tau2, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    k = y.size
    idx = rng.integers(0, k, size=(n_boot, k))
    w = 1.0 / (s2[idx] + tau2)
    mu = (w * y[idx]).sum(1) / w.sum(1)
    return np.percentile(mu, [100 * P16, 100 * P84])


# ----------------------------------------------------------------------------
#  Event table
# ----------------------------------------------------------------------------
@dataclass
class CombinationResult:
    events: pd.DataFrame                       # one row per event and phase
    pooled: Dict[Tuple[str, str], PooledFit]   # (phase, param) -> fit
    records: pd.DataFrame                      # the station estimates used
    notes: List[str] = field(default_factory=list)

    def pooled_table(self) -> pd.DataFrame:
        rows = []
        for (ph, par), f in sorted(self.pooled.items()):
            rows.append({"phase": ph, "parameter": par,
                         "tau_log10": np.sqrt(f.tau2) if f.estimable else np.nan,
                         "tau_factor": 10 ** np.sqrt(f.tau2) if f.estimable else np.nan,
                         "dof": f.dof, "events_with_2plus_stations": f.n_events_multi,
                         "station_records": f.n_records, "estimable": f.estimable, "note": f.note})
        return pd.DataFrame(rows)


def combine_events(records: pd.DataFrame, min_bootstrap: int = 5,
                   exclude_flagged: bool = False,
                   systematic_floor_log10: Optional[Dict[str, float]] = None) -> CombinationResult:
    """Combine station estimates into event values (see module docstring).

    systematic_floor_log10
        Optional {parameter: sigma_sys} in log10 units ("M0", "fc", "radius",
        "stress_drop"). An error shared by all stations of an event (windowing,
        taper, model approximations) is invisible to the between-station scatter,
        so with many stations the interval can become narrower than that error.
        sigma_sys is added in quadrature to each interval half-width:
            h68 = sqrt((t_68 SE)^2 + sigma_sys^2),
            h95 = sqrt((t_95 SE)^2 + (1.96 sigma_sys)^2).
        The event value itself is unchanged. Default None: no floor (as before).
    """
    notes: List[str] = []
    floors = {k: float(v) for k, v in (systematic_floor_log10 or {}).items() if float(v) > 0}
    if floors:
        notes.append("Systematic floor added in quadrature to the intervals (log10): "
                     + ", ".join(f"{k} {v:.4f}" for k, v in sorted(floors.items())) + ".")
    if records is None or records.empty:
        return CombinationResult(pd.DataFrame(), {}, pd.DataFrame(), ["no station estimates"])
    rec = records.copy()
    if exclude_flagged and "flag" in rec:
        n0 = len(rec)
        rec = rec[rec["flag"].fillna("") == ""]
        if len(rec) < n0:
            notes.append(f"{n0 - len(rec)} flagged station estimate(s) excluded.")
    # within-station sigma: missing values get the median of that parameter,
    # and the row is marked so the table can say so
    rec["s_imputed"] = False
    for (ph, par), g in rec.groupby(["phase", "param"]):
        miss = ~np.isfinite(g["s"].astype(float)) | (g["s"].astype(float) <= 0)
        if miss.any():
            ok = g.loc[~miss, "s"].astype(float)
            fill = float(ok.median()) if len(ok) else 0.0
            rec.loc[g.index[miss], "s"] = fill
            rec.loc[g.index[miss], "s_imputed"] = True
            notes.append(f"{par} ({ph or 'phase n/a'}): {int(miss.sum())} station estimate(s) had no "
                         f"16–84 % range; the median within-station σ ({fill:.3f} log10) was used.")
    rec["s"] = rec["s"].astype(float)

    pooled: Dict[Tuple[str, str], PooledFit] = {}
    for (ph, par), g in rec.groupby(["phase", "param"]):
        groups = [(e["y"].to_numpy(float), (e["s"].to_numpy(float)) ** 2)
                  for _, e in g.groupby("event")]
        pooled[(ph, par)] = random_effects_pooled(groups)
        if not pooled[(ph, par)].estimable:
            notes.append(f"{par} ({ph or 'phase n/a'}): {pooled[(ph, par)].note}; its intervals "
                         "contain only the within-station uncertainty and the scatter of each "
                         "event's own stations.")

    rows: List[Dict[str, Any]] = []
    for (ev, ph), g in rec.groupby(["event", "phase"]):
        stations = sorted(g["station"].unique())
        row: Dict[str, Any] = {"event": ev, "phase": ph, "n_stations": len(stations),
                               "stations": " ".join(stations)}
        if "dist_km" in g:
            d = g.drop_duplicates("station")["dist_km"].astype(float)
            row["R_min_km"], row["R_max_km"] = float(np.nanmin(d)) if d.notna().any() else np.nan, \
                float(np.nanmax(d)) if d.notna().any() else np.nan
        flags = []
        for par, (stem, _unit) in PARAMS.items():
            e = g[g["param"] == par]
            if e.empty:
                continue
            y = e["y"].to_numpy(float)
            s2 = e["s"].to_numpy(float) ** 2
            fit = pooled[(ph, par)]
            r = _event_estimate(y, s2, fit)
            mu, se = r["mu"], r["se"]
            fl = floors.get(par, 0.0)
            h68 = float(np.sqrt((r["t1"] * se) ** 2 + fl ** 2))
            h95 = float(np.sqrt((r["t95"] * se) ** 2 + (1.959964 * fl) ** 2))
            row[stem] = 10 ** mu
            row[f"{stem}_16%"] = 10 ** (mu - h68)
            row[f"{stem}_84%"] = 10 ** (mu + h68)
            row[f"{stem}_2.5%"] = 10 ** (mu - h95)
            row[f"{stem}_97.5%"] = 10 ** (mu + h95)
            row[f"{stem}_se_log10"] = se
            if fl:
                row[f"{stem}_systematic_log10"] = fl
            row[f"{stem}_heterogeneity_q"] = r["q"]
            if np.isfinite(r["q"]) and r["q"] > 1.0 and len(stations) >= 2:
                p = float(1.0 - stats.chi2.cdf(r["q"] * (len(y) - 1), len(y) - 1))
                if p < 0.05:
                    flags.append(f"{par}: stations disagree more than usual (p={p:.3f})")
            if len(y) >= min_bootstrap:
                b16, b84 = _bootstrap(y, s2, fit.tau2)
                row[f"{stem}_boot16%"] = 10 ** b16
                row[f"{stem}_boot84%"] = 10 ** b84
            if par == "M0":
                row["Mw"] = (2.0 / 3.0) * (mu - 9.1)
                row["Mw_16%"] = (2.0 / 3.0) * (mu - h68 - 9.1)
                row["Mw_84%"] = (2.0 / 3.0) * (mu + h68 - 9.1)
                row["Mw_2.5%"] = (2.0 / 3.0) * (mu - h95 - 9.1)
                row["Mw_97.5%"] = (2.0 / 3.0) * (mu + h95 - 9.1)
        # consistency: stress drop implied by the combined M0 and fc, using each
        # station's own constant Delta-sigma / (M0 fc^3)
        try:
            piv = g.pivot_table(index="station", columns="param", values="value", aggfunc="first")
            if {"M0", "fc", "stress_drop"} <= set(piv.columns) and "M0_Nm" in row and "fc_Hz" in row:
                c = (piv["stress_drop"] / (piv["M0"] * piv["fc"] ** 3)).dropna()
                if len(c):
                    row["stress_drop_from_M0_fc_MPa"] = float(np.median(c)) * row["M0_Nm"] * row["fc_Hz"] ** 3
        except Exception:                                          # noqa: BLE001
            pass
        if len(stations) == 1:
            flags.append("single station: interval includes the data-set between-station scatter")
        if bool(g["s_imputed"].any()):
            flags.append("some within-station σ imputed")
        bad = g.loc[g["flag"].fillna("") != "", "station"].unique() if "flag" in g else []
        row["n_flagged_stations"] = int(len(bad))
        if len(bad):
            flags.append(f"{len(bad)} station estimate(s) flagged (band edge / implausible): "
                         + " ".join(sorted(map(str, bad))))
        if "ess_fc" in g and g["ess_fc"].notna().any():
            # convergence judged as in the IB-SPE default: effective sample size of fc
            low = g.loc[g["ess_fc"] < ESS_MIN, "station"].unique()
            row["n_low_ess_stations"] = int(len(low))
            if len(low):
                flags.append(f"{len(low)} of {len(stations)} station posterior(s) with ESS(fc) < {ESS_MIN}")
        row["notes"] = "; ".join(flags)
        rows.append(row)
    ev = pd.DataFrame(rows)
    if not ev.empty:
        lead = ["event", "phase", "n_stations", "Mw", "Mw_16%", "Mw_84%",
                "M0_Nm", "M0_Nm_16%", "M0_Nm_84%", "fc_Hz", "fc_Hz_16%", "fc_Hz_84%",
                "radius_m", "radius_m_16%", "radius_m_84%",
                "stress_drop_MPa", "stress_drop_MPa_16%", "stress_drop_MPa_84%"]
        lead = [c for c in lead if c in ev.columns]
        ev = ev[lead + [c for c in ev.columns if c not in lead]]
    return CombinationResult(ev, pooled, rec, notes)
