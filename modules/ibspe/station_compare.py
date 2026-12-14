"""
Between-station comparison: assemble the per-station results of one campaign.

Each station is processed on its own, so the same earthquake is measured several times,
independently. The spread of those measurements is the only empirical uncertainty a
single-station method can offer, and the way the spread varies with distance tests the
geometrical-spreading model that every moment depends on.

Inputs are the CSV files the IB-SPE tab writes:
  * station tables  - one row per station (Q, kappa_0, Q0/eta, stress-drop distribution)
  * event tables    - one row per event and station (fc, Mw, stress drop, distance)
Any mixture of files is accepted; they are sorted by their columns.

Outputs
  consistency : per record deviation from its event's median (ln fc, Mw, log10 stress drop)
  events      : per event across stations (median and scatter)
  offsets     : per station median offset with a standard error
  moment_vs_distance : the multi-station version of the moment drift test - the strongest
                       test of the spreading model available without a joint inversion
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

from .moment_distance import event_tag

STATION_KEYS = {"Q_median", "kappa0_median_ms"}
EVENT_KEYS = {"event_id", "fc_median_Hz"}
GROUP_COLUMNS = ("path_family", "region", "group")


def classify_tables(frames: Iterable[Tuple[str, pd.DataFrame]]):
    """Split uploaded CSVs into station tables and event tables."""
    stations, events, unknown = [], [], []
    for name, df in frames:
        cols = set(df.columns)
        if STATION_KEYS & cols:
            stations.append(df)
        elif EVENT_KEYS <= cols:
            events.append(df)
        else:
            unknown.append(name)
    st = pd.concat(stations, ignore_index=True).drop_duplicates(subset=["station", "phase"]) if stations else pd.DataFrame()
    ev = pd.concat(events, ignore_index=True) if events else pd.DataFrame()
    if not ev.empty:
        # keep P and S of the same event and station: they are different measurements
        keys = [c for c in ("station", "event_id", "phase") if c in ev.columns]
        ev = ev.drop_duplicates(subset=keys) if "station" in ev else ev
    return st, ev, unknown


def _group_column(df: pd.DataFrame) -> Optional[str]:
    for c in GROUP_COLUMNS:
        if c in df.columns:
            return c
    return None


def compare_stations(events_df: pd.DataFrame, min_stations: int = 2) -> Dict[str, object]:
    """Deviations of every record from its event's median, and the station offsets."""
    need = {"station", "event_id", "fc_median_Hz", "Mw_median"}
    if events_df is None or events_df.empty or not need.issubset(events_df.columns):
        return {"status": "unavailable"}
    d = events_df.copy()
    for c in ("fc_median_Hz", "Mw_median", "stress_drop_median_MPa", "dist_km"):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["tag"] = [event_tag(e) for e in d["event_id"]]
    if "phase" in d and d["phase"].nunique() > 1:
        # P and S corner frequencies differ physically: compare like with like
        d["tag"] = d["tag"] + ":" + d["phase"].astype(str)
    d = d.dropna(subset=["fc_median_Hz", "Mw_median"])
    d = d[d["fc_median_Hz"] > 0]
    counts = d.groupby("tag")["station"].nunique()
    d = d[d["tag"].isin(counts[counts >= min_stations].index)]
    if d.empty:
        return {"status": "no_shared_events"}
    d["ln_fc"] = np.log(d["fc_median_Hz"])
    d["log_sd"] = np.log10(d["stress_drop_median_MPa"]) if "stress_drop_median_MPa" in d else np.nan
    # Deviations are taken from the event MEAN, not the median: with an odd number of
    # stations the median is one of the stations, so its deviation would be exactly zero
    # and the offsets would be blind to that station.
    for col, dev in (("ln_fc", "d_ln_fc"), ("Mw_median", "d_Mw"), ("log_sd", "d_log_sd")):
        if col in d:
            d[dev] = d[col] - d.groupby("tag")[col].transform("mean")
    ev = d.groupby("tag").agg(
        n_stations=("station", "nunique"),
        Mw_median=("Mw_median", "median"), Mw_scatter=("Mw_median", "std"),
        fc_median_Hz=("fc_median_Hz", "median"),
        fc_scatter_ln=("ln_fc", "std"),
        stress_drop_median_MPa=("stress_drop_median_MPa", "median") if "stress_drop_median_MPa" in d else ("Mw_median", "median"),
        stress_drop_scatter_log10=("log_sd", "std") if "log_sd" in d else ("Mw_median", "std"),
        R_min_km=("dist_km", "min") if "dist_km" in d else ("Mw_median", "min"),
        R_max_km=("dist_km", "max") if "dist_km" in d else ("Mw_median", "max"),
    ).reset_index()

    def _off(g, col):
        v = g[col].dropna()
        return pd.Series({f"{col}_median": v.median(),
                          f"{col}_se": v.std(ddof=1) / np.sqrt(max(len(v), 1)) if len(v) > 1 else np.nan})

    rows = []
    for sta, g in d.groupby("station"):
        row = {"station": sta, "n_events": g["tag"].nunique()}
        if "dist_km" in g:
            row["R_median_km"] = float(g["dist_km"].median())
        for col in ("d_ln_fc", "d_Mw", "d_log_sd"):
            if col in g:
                row.update(_off(g, col).to_dict())
        rows.append(row)
    offsets = pd.DataFrame(rows).sort_values("station")

    out: Dict[str, object] = {
        "status": "ok", "consistency": d, "events": ev, "offsets": offsets,
        "n_records": int(len(d)), "n_events": int(ev.shape[0]),
        "n_stations": int(d["station"].nunique()),
        "fc_scatter_ln_median": float(ev["fc_scatter_ln"].median()),
        "Mw_scatter_median": float(ev["Mw_scatter"].median()),
    }
    if "stress_drop_scatter_log10" in ev:
        out["stress_drop_scatter_log10_median"] = float(ev["stress_drop_scatter_log10"].median())
    if "dist_km" in d and d["d_Mw"].notna().sum() >= 6:
        lr = sps.linregress(d["dist_km"].values / 100.0, d["d_Mw"].values)
        tcrit = float(sps.t.ppf(0.975, max(len(d) - 2, 1)))
        out["moment_vs_distance"] = {
            "slope_per_100km": float(lr.slope), "ci_low": float(lr.slope - tcrit * lr.stderr),
            "ci_high": float(lr.slope + tcrit * lr.stderr), "p_value": float(lr.pvalue),
            "n": int(len(d)),
        }
        lf = sps.linregress(d["dist_km"].values / 100.0, d["d_ln_fc"].values)
        out["fc_vs_distance"] = {
            "slope_per_100km": float(lf.slope), "ci_low": float(lf.slope - tcrit * lf.stderr),
            "ci_high": float(lf.slope + tcrit * lf.stderr), "p_value": float(lf.pvalue),
        }
        m = out["moment_vs_distance"]
        sig = (m["ci_high"] < 0) or (m["ci_low"] > 0)
        out["verdict"] = (
            ("MOMENT DEPENDS ON THE RECORDING DISTANCE across stations: "
             f"{m['slope_per_100km']:+.3f} magnitude units per 100 km "
             f"(95% CI {m['ci_low']:+.3f} to {m['ci_high']:+.3f}). The geometrical-spreading model "
             "is the first suspect; stress drops carry the same error.")
            if sig and abs(m["slope_per_100km"]) >= 0.10 else
            ("No material distance dependence of the moment across stations "
             f"({m['slope_per_100km']:+.3f} per 100 km, 95% CI {m['ci_low']:+.3f} to {m['ci_high']:+.3f}).")
        )
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _bounds_marker(status: str) -> str:
    s = str(status or "").lower()
    if "lower" in s:
        return "^"
    if "upper" in s:
        return "v"
    return "o"


def plot_q_by_station(stations_df: pd.DataFrame) -> plt.Figure:
    """Quality factor per station with its interval; bounds are drawn as triangles."""
    d = stations_df.dropna(subset=["Q_median"]).copy().sort_values("Q_median")
    grp = _group_column(d)
    fig, ax = plt.subplots(figsize=(8.0, 0.42 * max(len(d), 6) + 1.6), dpi=150)
    y = np.arange(len(d))
    colors = None
    if grp:
        keys = list(dict.fromkeys(d[grp]))
        cmap = plt.get_cmap("tab10")
        colors = [cmap(keys.index(g) % 10) for g in d[grp]]
    for i, (_, r) in enumerate(d.iterrows()):
        lo = r.get("Q_16%", np.nan); hi = r.get("Q_84%", np.nan)
        c = colors[i] if colors else "#1f77b4"
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [i, i], color="0.4", lw=1.4, zorder=2)
        ax.plot(r["Q_median"], i, _bounds_marker(r.get("Q_resolution", "")), color=c, ms=8,
                markeredgecolor="k", markeredgewidth=0.6, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(d["station"], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Quality factor Q (S waves)", fontsize=10, fontweight="bold")
    ax.set_title("Quality factor per station (16-84 %)\ntriangle up = lower bound only",
                 fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="x", which="both", alpha=0.4, ls="--")
    if grp:
        for k in dict.fromkeys(d[grp]):
            ax.plot([], [], "o", color=plt.get_cmap("tab10")(list(dict.fromkeys(d[grp])).index(k) % 10),
                    label=str(k))
        ax.legend(fontsize=8, title=grp)
    fig.tight_layout()
    return fig


def plot_kappa_by_station(stations_df: pd.DataFrame) -> plt.Figure:
    """Site high-frequency decay kappa_0 per station; upper bounds drawn as down triangles.

    Stations run with the 'station' attenuation model carry a whole-path t* in the
    kappa0 column, not a site kappa_0; they are drawn hollow and grey so the two are not
    read as the same quantity (use the kappa-distance figure for their site kappa_0).
    """
    d = stations_df.dropna(subset=["kappa0_median_ms"]).copy().sort_values("kappa0_median_ms")
    site_only = (d["kappa0_is_site_only"].astype(str).str.lower() == "true").to_numpy() \
        if "kappa0_is_site_only" in d else np.ones(len(d), bool)
    fig, ax = plt.subplots(figsize=(8.0, 0.42 * max(len(d), 6) + 1.6), dpi=150)
    for i, (_, r) in enumerate(d.iterrows()):
        lo = r.get("kappa0_16%_ms", np.nan); hi = r.get("kappa0_84%_ms", np.nan)
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [i, i], color="0.4", lw=1.4, zorder=2)
        if not site_only[i]:
            ax.plot(r["kappa0_median_ms"], i, "o", mfc="white", mec="0.45", ms=7, mew=1.0, zorder=3)
            continue
        ax.plot(r["kappa0_median_ms"], i, _bounds_marker(r.get("kappa0_resolution", "")),
                color="#d62728" if "upper" in str(r.get("kappa0_resolution", "")).lower() else "#1f77b4",
                ms=8, markeredgecolor="k", markeredgewidth=0.6, zorder=3)
    ax.set_yticks(np.arange(len(d))); ax.set_yticklabels(d["station"], fontsize=9)
    ax.set_xlabel(r"Site high-frequency decay $\kappa_0$ (ms)", fontsize=10, fontweight="bold")
    note = ("" if site_only.all() else
            "\nhollow grey = whole-path t* (station model), not a site κ0")
    ax.set_title(r"$\kappa_0$ per station (16-84 %)" + "\ntriangle down = upper bound only" + note,
                 fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.4, ls="--")
    fig.tight_layout()
    return fig


def plot_station_consistency(res: Dict[str, object]) -> plt.Figure:
    """(A) corner-frequency and (B) moment deviation from the event median, against distance."""
    d = res.get("consistency")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    if d is None or res.get("status") != "ok":
        a1.text(0.5, 0.5, "No shared events", ha="center", transform=a1.transAxes)
        return fig
    stations = sorted(d["station"].unique())
    cmap = plt.get_cmap("tab20")
    for k, sta in enumerate(stations):
        m = d["station"] == sta
        a1.scatter(d.loc[m, "dist_km"], d.loc[m, "d_ln_fc"], s=22, color=cmap(k % 20), alpha=0.8,
                   label=sta if len(stations) <= 14 else None)
        a2.scatter(d.loc[m, "dist_km"], d.loc[m, "d_Mw"], s=22, color=cmap(k % 20), alpha=0.8)
    for ax, key, lab, ylab in ((a1, "fc_vs_distance", "d ln fc", r"$\ln f_c$ - event median"),
                               (a2, "moment_vs_distance", "d Mw", r"$M_w$ - event median")):
        st = res.get(key)
        x = np.linspace(d["dist_km"].min(), d["dist_km"].max(), 30)
        if st:
            ax.plot(x, st["slope_per_100km"] * (x - d["dist_km"].mean()) / 100.0, "k-", lw=2)
            for b in ("ci_low", "ci_high"):
                ax.plot(x, st[b] * (x - d["dist_km"].mean()) / 100.0, "k--", lw=0.8, alpha=0.6)
            ax.set_title(f"{st['slope_per_100km']:+.3f} per 100 km "
                         f"(95% CI {st['ci_low']:+.3f} to {st['ci_high']:+.3f})", fontsize=9.5)
        ax.axhline(0, color="grey", lw=0.8, ls=":")
        ax.set_xlabel("Hypocentral distance R (km)", fontsize=10, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.4, ls="--")
    if len(stations) <= 14:
        a1.legend(fontsize=7, ncol=2)
    fig.suptitle(f"Between-station consistency — {res['n_events']} events on "
                 f"{res['n_stations']} stations", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_station_offsets(res: Dict[str, object]) -> plt.Figure:
    """Median offset of each station from the event medians (a relative site/path term)."""
    o = res.get("offsets")
    n_rows = 0 if o is None else len(o)
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.35 * max(n_rows, 6) + 2.0), dpi=150, sharey=True)
    if o is None or o.empty:
        axes[0].text(0.5, 0.5, "No shared events", ha="center", transform=axes[0].transAxes)
        return fig
    o = o.sort_values("station")
    y = np.arange(len(o))
    specs = (("d_ln_fc", r"$\ln f_c$ offset", "#1f77b4"),
             ("d_Mw", r"$M_w$ offset", "#2ca02c"),
             ("d_log_sd", r"$\log_{10}\Delta\sigma$ offset", "#d62728"))
    for ax, (col, lab, c) in zip(axes, specs):
        med, se = f"{col}_median", f"{col}_se"
        if med not in o:
            ax.set_visible(False); continue
        ax.errorbar(o[med], y, xerr=o[se].fillna(0), fmt="o", color=c, ecolor="0.4", capsize=3,
                    markeredgecolor="k", markeredgewidth=0.5)
        ax.axvline(0, color="grey", lw=0.9, ls=":")
        ax.set_xlabel(lab, fontsize=10, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.4, ls="--")
    axes[0].set_yticks(y); axes[0].set_yticklabels(o["station"], fontsize=9)
    fig.suptitle("Station offsets from the event medians (relative site / path terms)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# kappa versus distance across stations (Anderson & Hough, 1984)
# ---------------------------------------------------------------------------
def _station_tstar_table(stations_df: pd.DataFrame,
                         events_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One apparent t* per station at its median recording distance.

    For a station run with the 'station' attenuation model the value is the whole-path
    t* the engine fitted (stored as kappa0_median_ms); for a 'distance' station it is the
    engine's own kappa0 + R/(Q beta) evaluated at the median distance, which is the
    station t* the events table carries (t_star_station_s).
    """
    s = stations_df.copy()
    for c in ("kappa0_median_ms", "kappa0_16%_ms", "kappa0_84%_ms", "Q_median", "Q_16%", "Q_84%",
              "R_min_km", "R_max_km", "n_events"):
        if c in s:
            s[c] = pd.to_numeric(s[c], errors="coerce")
    if "attenuation_model" not in s:
        s["attenuation_model"] = np.where(s.get("Q_median", pd.Series(np.nan, index=s.index)).notna(),
                                          "distance", "station")
    rows = []
    ev = None
    if events_df is not None and not events_df.empty and {"station", "dist_km"} <= set(events_df.columns):
        ev = events_df.copy()
        for c in ("dist_km", "t_star_station_s", "t_star_event_s"):
            if c in ev:
                ev[c] = pd.to_numeric(ev[c], errors="coerce")
    for _, r in s.iterrows():
        sta = r["station"]
        model = str(r.get("attenuation_model", "station")).lower()
        e = ev[ev["station"] == sta] if ev is not None else None
        r_med = float(e["dist_km"].median()) if e is not None and len(e) else np.nan
        if not np.isfinite(r_med):
            r_med = 0.5 * (r.get("R_min_km", np.nan) + r.get("R_max_km", np.nan))
        k50, k16, k84 = r.get("kappa0_median_ms", np.nan), r.get("kappa0_16%_ms", np.nan), r.get("kappa0_84%_ms", np.nan)
        q = r.get("Q_median", np.nan)
        if model == "distance":
            t = np.nan
            if e is not None and "t_star_station_s" in e and e["t_star_station_s"].notna().any():
                t = 1000.0 * float(e["t_star_station_s"].median())
            if not np.isfinite(t) and np.isfinite(q) and q > 0:
                t = k50 + 1000.0 * r_med / (q * 3.5)
            sd = np.nan
            if e is not None and "t_star_event_s" in e and e["t_star_event_s"].notna().sum() > 2:
                sd = 1000.0 * float(e["t_star_event_s"].std()) / np.sqrt(e["t_star_event_s"].notna().sum())
            sd = sd if np.isfinite(sd) and sd > 0 else 0.5 * (k84 - k16)
            t16, t84 = t - sd, t + sd
        else:
            t, t16, t84 = k50, k16, k84
        rows.append({
            "station": sta, "attenuation_model": model,
            "n_events": r.get("n_events", np.nan),
            "R_min_km": r.get("R_min_km", np.nan), "R_max_km": r.get("R_max_km", np.nan),
            "R_median_km": r_med, "t_star_ms": t, "t_star_16_ms": t16, "t_star_84_ms": t84,
            "own_kappa0_ms": k50 if model == "distance" else np.nan,
            "own_kappa0_16_ms": k16 if model == "distance" else np.nan,
            "own_kappa0_84_ms": k84 if model == "distance" else np.nan,
            "own_Q": q if model == "distance" else np.nan,
            "own_Q_16": r.get("Q_16%", np.nan) if model == "distance" else np.nan,
            "own_Q_84": r.get("Q_84%", np.nan) if model == "distance" else np.nan,
            "own_Q_resolution": r.get("Q_resolution", "") if model == "distance" else "",
        })
    return pd.DataFrame(rows).dropna(subset=["t_star_ms", "R_median_km"])


def kappa_distance(stations_df: pd.DataFrame, events_df: Optional[pd.DataFrame] = None,
                   beta_kms: float = 3.5, use: str = "all", n_boot: int = 2000,
                   seed: int = 1) -> Dict[str, object]:
    """Regional kappa_0 and Q from each station's t* against its median distance.

    t*_j = kappa0 + R_j / (Q beta)          (Anderson & Hough, 1984)

    The intercept is the network-average site kappa_0, the slope gives a frequency-
    independent Q, and each station's departure from the line, added to the intercept,
    is that station's own site kappa_0:  kappa0_j = t*_j - R_j / (Q beta).
    Confidence intervals come from a bootstrap over stations; a station's site kappa_0
    interval combines its own t* interval with the regional-Q uncertainty, which grows
    with distance.

    ``use``: 'all', 'station' (stations run with the station model only) or 'distance'.
    """
    tab = _station_tstar_table(stations_df, events_df)
    fit_tab = tab if use == "all" else tab[tab["attenuation_model"] == use]
    if len(fit_tab) < 4 or fit_tab["R_median_km"].nunique() < 3:
        return {"status": "too_few", "table": tab, "n": int(len(fit_tab))}
    x = fit_tab["R_median_km"].to_numpy(float)
    y = fit_tab["t_star_ms"].to_numpy(float)
    lr = sps.linregress(x, y)
    rng = np.random.default_rng(seed)
    boots = np.empty((int(n_boot), 2))
    for b in range(int(n_boot)):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) <= 0:
            boots[b] = np.nan
            continue
        lb = sps.linregress(x[i], y[i])
        boots[b] = (lb.intercept, lb.slope)
    boots = boots[np.all(np.isfinite(boots), axis=1)]

    def q_of(slope_ms_per_km):
        s = np.asarray(slope_ms_per_km, float) / 1000.0          # s per km
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(s > 0, 1.0 / (s * beta_kms), np.inf)

    q = float(q_of(lr.slope))
    q_b = q_of(boots[:, 1])
    k_b = boots[:, 0]
    # site kappa0 of every station (also the ones left out of the fit)
    xr = tab["R_median_km"].to_numpy(float)
    site_b = tab["t_star_ms"].to_numpy(float)[None, :] - boots[:, 1][:, None] * xr[None, :]
    site = tab["t_star_ms"].to_numpy(float) - lr.slope * xr
    own_sd = 0.5 * (tab["t_star_84_ms"] - tab["t_star_16_ms"]).to_numpy(float)
    own_sd = np.where(np.isfinite(own_sd), own_sd, 0.0)
    path_sd = np.std(site_b, axis=0)
    tot_sd = np.sqrt(own_sd ** 2 + path_sd ** 2)
    out_tab = tab.copy()
    out_tab["in_fit"] = out_tab["station"].isin(fit_tab["station"])
    out_tab["predicted_t_star_ms"] = lr.intercept + lr.slope * xr
    out_tab["residual_ms"] = out_tab["t_star_ms"] - out_tab["predicted_t_star_ms"]
    out_tab["site_kappa0_ms"] = site
    out_tab["site_kappa0_16_ms"] = site - tot_sd
    out_tab["site_kappa0_84_ms"] = site + tot_sd
    out_tab["path_term_ms"] = lr.slope * xr
    resid = y - (lr.intercept + lr.slope * x)
    return {
        "status": "ok", "table": out_tab, "use": use, "beta_kms": float(beta_kms),
        "n": int(len(x)),
        "kappa0_ms": float(lr.intercept),
        "kappa0_16_ms": float(np.percentile(k_b, 16)), "kappa0_84_ms": float(np.percentile(k_b, 84)),
        "slope_ms_per_km": float(lr.slope), "slope_se": float(lr.stderr),
        "Q": q, "Q_16": float(np.percentile(q_b, 16)), "Q_84": float(np.percentile(q_b, 84)),
        "Q_lower_bound": bool(np.mean(~np.isfinite(q_b)) > 0.16),
        "r": float(lr.rvalue), "p_value": float(lr.pvalue),
        "residual_sd_ms": float(np.std(resid, ddof=2)),
        "R_range_km": (float(x.min()), float(x.max())),
    }


def plot_kappa_distance(res: Dict[str, object], title: str = "") -> plt.Figure:
    """(A) t* against median distance with the regional line; (B) site kappa_0 per station."""
    tab = res["table"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, max(5.2, 0.24 * len(tab) + 1.8)), dpi=150,
                                 gridspec_kw={"width_ratios": [1.25, 1]})
    styles = {"station": dict(marker="o", color="#1f77b4", label="station model (whole-path t*)"),
              "distance": dict(marker="s", color="#d62728", label="distance model (Q resolved at the station)")}
    for model, sty in styles.items():
        m = tab["attenuation_model"] == model
        if not m.any():
            continue
        sub = tab[m]
        a1.errorbar(sub["R_median_km"], sub["t_star_ms"],
                    yerr=[sub["t_star_ms"] - sub["t_star_16_ms"], sub["t_star_84_ms"] - sub["t_star_ms"]],
                    xerr=[sub["R_median_km"] - sub["R_min_km"], sub["R_max_km"] - sub["R_median_km"]],
                    fmt=sty["marker"], color=sty["color"], ecolor=sty["color"], elinewidth=0.6,
                    alpha=0.9, ms=6, mec="k", mew=0.5, capsize=0, label=sty["label"])
        for _, r in sub.iterrows():
            a1.annotate(r["station"], (r["R_median_km"], r["t_star_ms"]), xytext=(3, 3),
                        textcoords="offset points", fontsize=6.5, color="0.25")
    if res.get("status") == "ok":
        xs = np.linspace(0, max(tab["R_max_km"].max(), tab["R_median_km"].max()) * 1.03, 50)
        a1.plot(xs, res["kappa0_ms"] + res["slope_ms_per_km"] * xs, "k-", lw=2,
                label="t* = κ0 + R/(Qβ)")
        q_txt = (f"Q ≥ {res['Q_16']:.0f}" if res["Q_lower_bound"] else
                 f"Q = {res['Q']:.0f} ({res['Q_16']:.0f}–{res['Q_84']:.0f})")
        a1.set_title(f"κ0 = {res['kappa0_ms']:.1f} ms ({res['kappa0_16_ms']:.1f}–{res['kappa0_84_ms']:.1f}),  "
                     f"{q_txt},  β = {res['beta_kms']:g} km/s\n"
                     f"n = {res['n']} stations ({res['use']}), r = {res['r']:.2f}, p = {res['p_value']:.2g}, "
                     f"scatter {res['residual_sd_ms']:.1f} ms", fontsize=9.5)
    a1.set_xlabel("Median hypocentral distance (km); bars = range recorded", fontsize=10, fontweight="bold")
    a1.set_ylabel("Apparent t* (ms)", fontsize=10, fontweight="bold")
    a1.set_xlim(left=0); a1.set_ylim(bottom=0)
    a1.grid(True, alpha=0.4, ls="--"); a1.legend(fontsize=8, loc="upper left")

    d = tab.sort_values("site_kappa0_ms") if "site_kappa0_ms" in tab else tab
    y = np.arange(len(d))
    if "site_kappa0_ms" in d:
        for i, (_, r) in enumerate(d.iterrows()):
            c = styles.get(r["attenuation_model"], styles["station"])["color"]
            a2.plot([r["site_kappa0_16_ms"], r["site_kappa0_84_ms"]], [i, i], color="0.5", lw=1.2)
            a2.plot(r["site_kappa0_ms"], i, styles.get(r["attenuation_model"], styles["station"])["marker"],
                    color=c, ms=6, mec="k", mew=0.5)
            if np.isfinite(r.get("own_kappa0_ms", np.nan)):
                a2.plot(r["own_kappa0_ms"], i, "D", mfc="none", mec="k", ms=6, mew=0.9)
        a2.plot([], [], "D", mfc="none", mec="k", label="κ0 from the station's own distance fit")
        if res.get("status") == "ok":
            a2.axvline(res["kappa0_ms"], color="k", lw=1, ls="--", label="regional κ0")
        a2.axvline(0, color="grey", lw=0.8, ls=":")
        a2.set_yticks(y); a2.set_yticklabels(d["station"], fontsize=7.5)
        a2.set_xlabel("Site κ0 = t* − R/(Qβ)  (ms)", fontsize=10, fontweight="bold")
        a2.set_title("Site κ0 per station\n(interval: own t* and regional-Q uncertainty)", fontsize=9.5)
        a2.grid(True, axis="x", alpha=0.4, ls="--"); a2.legend(fontsize=7.5, loc="lower right")
    fig.suptitle(title or "κ against distance across stations (Anderson & Hough, 1984)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig
