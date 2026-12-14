"""
Does the seismic moment depend on distance? (A test of the geometrical-spreading assumption)

The engine converts the low-frequency plateau to a seismic moment with
M0 = 4 pi rho beta^3 R Omega0 / (F S), i.e. it assumes body-wave spreading 1/R at every
distance. Beyond roughly 100 km the real decay is shallower (Lg) or steeper (scattering),
and the site term is not removed at all, so the moment of one earthquake can drift with
the distance of the station that recorded it. Stress drop is proportional to the moment,
so an undetected drift of 0.3 magnitude units is a factor-3 error in stress drop.

The test needs an independent size measure. Catalogue local magnitude (ML) from the SAC
headers written by the Earthquake Location export is used when available:

    dM_i = Mw_i - M_cat,i  =  a + c R_i / 100 km

A slope c that differs from zero says the moment is distance dependent AT THIS STATION.
Without a catalogue magnitude the test falls back to regressing Mw on distance, which is
much weaker because larger events are detectable further away.
"""
from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

TAG_RE = re.compile(r"(\d{4})[._](\d{1,3})[._](\d{4,6})")
# The Earthquake Location export writes KEVNM as <yyyymmdd>_<hhmmss>, while the station
# composites are named <yyyy>.<julian day>.<hhmmss>. Both forms are normalised here.
COMPACT_RE = re.compile(r"(\d{8})[._-]?(\d{6})")
# SAC IMAGTYP enumeration (IMB..IMX) and the older 1..6 convention
MAG_TYPES = {52: "mb", 53: "Ms", 54: "ML", 55: "Mw", 56: "Md", 57: "Mx",
             1: "mb", 2: "Ms", 3: "ML", 4: "Mw", 5: "Md", 6: "Mx"}
# A drift this large over 100 km already moves stress drop by a factor of about 1.6
PRACTICAL_SLOPE_MW = 0.10


def event_tag(name: str) -> str:
    """Normalise any of the event-name forms used in the app to <yyyy>.<julian day>.<hhmmss>."""
    text = str(name)
    m = TAG_RE.search(text)
    if m:
        yr, jd, hms = m.groups()
        return f"{yr}.{int(jd):03d}.{hms[:6].ljust(6, '0')}"
    c = COMPACT_RE.search(text)
    if c:
        ymd, hms = c.groups()
        try:
            from datetime import datetime
            d = datetime.strptime(ymd, "%Y%m%d")
            return f"{d.year}.{d.timetuple().tm_yday:03d}.{hms}"
        except ValueError:
            pass
    return text


def minute_key(tag: str) -> str:
    """Same tag truncated to the minute, for matching names that differ by a few seconds."""
    return tag[:-2] if TAG_RE.fullmatch(tag) or len(tag) >= 8 else tag


def catalog_magnitudes_from_traces(traces) -> Tuple[Dict[str, float], str]:
    """
    {event tag: catalogue magnitude} from the SAC MAG / IMAGTYP headers.

    Every name a trace carries is indexed - the event name (KEVNM), the file name and the
    origin or start time - each in full and truncated to the minute, because the location
    export writes KEVNM as <yyyymmdd>_<hhmmss> while the station composites are named
    <yyyy>.<julian day>.<hhmmss>. Indexing only KEVNM made every lookup miss.
    """
    out: Dict[str, float] = {}
    label = "catalogue magnitude"
    seen_types: Dict[str, int] = {}
    for item in traces or []:
        tr = item[0] if isinstance(item, (tuple, list)) else item
        fname = item[1] if isinstance(item, (tuple, list)) and len(item) > 1 else ""
        sac = getattr(getattr(tr, "stats", None), "sac", None)
        if not sac:
            continue
        try:
            mag = float(sac.get("mag", -12345.0))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(mag) or abs(mag + 12345.0) < 1e-3:
            continue
        candidates = [str(sac.get("kevnm", "") or ""), str(fname or "")]
        try:
            o = float(sac.get("o", -12345.0))
            if np.isfinite(o) and abs(o + 12345.0) > 1e-3:
                from obspy import UTCDateTime
                ref = UTCDateTime(year=int(sac["nzyear"]), julday=int(sac["nzjday"]),
                                  hour=int(sac["nzhour"]), minute=int(sac["nzmin"]),
                                  second=int(sac["nzsec"]), microsecond=int(sac.get("nzmsec", 0)) * 1000)
                ot = ref + o
                candidates.append(f"{ot.year}.{ot.julday:03d}.{ot.strftime('%H%M%S')}")
        except Exception:
            pass
        try:
            stt = tr.stats.starttime
            candidates.append(f"{stt.year}.{stt.julday:03d}.{stt.strftime('%H%M%S')}")
        except Exception:
            pass
        for cand in candidates:
            if not cand:
                continue
            tag = event_tag(cand)
            out.setdefault(tag, mag)
            out.setdefault(minute_key(tag), mag)
        try:
            it = int(float(sac.get("imagtyp", -12345)))
            if it in MAG_TYPES:
                seen_types[MAG_TYPES[it]] = seen_types.get(MAG_TYPES[it], 0) + 1
        except (TypeError, ValueError):
            pass
    if len(seen_types) == 1:
        label = next(iter(seen_types))
    elif seen_types:
        # The location export writes whichever magnitude it had, so the MAG header can be a
        # mixture. Say so, and prefer the project catalogue when one type is needed.
        main = max(seen_types, key=seen_types.get)
        rest = ", ".join(f"{k} x{v}" for k, v in sorted(seen_types.items()) if k != main)
        label = f"SAC MAG (mostly {main}; {rest})"
    return out, label


def magnitudes_from_catalog(df: pd.DataFrame, column: str = "ML") -> Tuple[Dict[str, float], str]:
    """{event tag: magnitude} from a project catalog.csv (columns event_id and ML/Mw/Md/mb)."""
    out: Dict[str, float] = {}
    if df is None or df.empty or column not in df.columns:
        return out, column
    id_col = next((c for c in ("event_id", "eventid", "id", "tag", "name") if c in df.columns), None)
    if id_col is None:
        return out, column
    for _, r in df.iterrows():
        try:
            mag = float(r[column])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(mag):
            continue
        tag = event_tag(str(r[id_col]))
        out.setdefault(tag, mag)
        out.setdefault(minute_key(tag), mag)
    return out, column


def lookup_magnitude(mag_map: Optional[Dict[str, float]], event_id: str) -> float:
    """Magnitude for one event: exact tag first, then the same tag truncated to the minute."""
    if not mag_map:
        return np.nan
    tag = event_tag(event_id)
    if tag in mag_map:
        return float(mag_map[tag])
    mk = minute_key(tag)
    return float(mag_map[mk]) if mk in mag_map else np.nan


def moment_distance_check(summary_df: pd.DataFrame, mag_map: Optional[Dict[str, float]] = None,
                          mag_label: str = "catalogue magnitude") -> dict:
    need = {"event_id", "Mw_median", "dist_km"}
    if summary_df is None or not need.issubset(summary_df.columns):
        return {"status": "unavailable", "verdict": "Summary table lacks Mw or distance."}
    df = summary_df[["event_id", "Mw_median", "dist_km"]].copy()
    df["Mw_median"] = pd.to_numeric(df["Mw_median"], errors="coerce")
    df["dist_km"] = pd.to_numeric(df["dist_km"], errors="coerce")
    df = df.dropna()
    df["tag"] = [event_tag(e) for e in df["event_id"]]
    df["M_cat"] = [lookup_magnitude(mag_map, e) for e in df["event_id"]]
    have_cat = df["M_cat"].notna().sum() >= 5
    n = len(df)
    if n < 5 or df["dist_km"].max() / max(df["dist_km"].min(), 1e-3) < 1.3:
        return {"status": "insufficient", "verdict": "Too few events or too narrow a distance range.",
                "per_event": df}

    if have_cat:
        d = df.dropna(subset=["M_cat"]).copy()
        d["dM"] = d["Mw_median"] - d["M_cat"]
        y, x = d["dM"].values, d["dist_km"].values
        mode = "catalogue"
    else:
        d = df.copy()
        d["dM"] = d["Mw_median"]
        y, x = d["dM"].values, d["dist_km"].values
        mode = "mw_only"
    lr = sps.linregress(x / 100.0, y)
    # The same drift expressed as a spreading exponent. The moment assumes G(R) = R; if the
    # true decay is G(R) = R^gamma the computed moment carries R^(1-gamma), so the magnitude
    # residual varies as (2/3)(1 - gamma) log10 R and gamma = 1 - 1.5 * slope(log10 R).
    lg = sps.linregress(np.log10(x), y)
    _tc = float(sps.t.ppf(0.975, max(len(y) - 2, 1)))
    gamma_eff = 1.0 - 1.5 * lg.slope
    gamma_lo = 1.0 - 1.5 * (lg.slope + _tc * lg.stderr)
    gamma_hi = 1.0 - 1.5 * (lg.slope - _tc * lg.stderr)
    tcrit = float(sps.t.ppf(0.975, max(len(y) - 2, 1)))
    lo, hi = lr.slope - tcrit * lr.stderr, lr.slope + tcrit * lr.stderr
    out = {
        "status": "ok", "mode": mode, "n": int(len(y)), "mag_label": mag_label,
        "slope_per_100km": float(lr.slope), "ci_low": float(lo), "ci_high": float(hi),
        "p_value": float(lr.pvalue), "intercept": float(lr.intercept),
        "per_event": d, "R_min_km": float(x.min()), "R_max_km": float(x.max()),
        "log_slope": float(lg.slope), "gamma_eff": float(gamma_eff),
        "gamma_ci_low": float(gamma_lo), "gamma_ci_high": float(gamma_hi),
        "gamma_p_value": float(lg.pvalue),
    }
    if mode == "catalogue":
        out.update({"median_offset": float(np.median(y)), "scatter": float(np.std(y, ddof=1))})
        reg = sps.linregress(d["M_cat"].values, d["Mw_median"].values)
        out.update({"mw_vs_cat_slope": float(reg.slope), "mw_vs_cat_intercept": float(reg.intercept),
                    "mw_vs_cat_r": float(reg.rvalue)})
    significant = (hi < 0) or (lo > 0)
    material = abs(lr.slope) >= PRACTICAL_SLOPE_MW
    span = abs(lr.slope) * (x.max() - x.min()) / 100.0
    txt = (f"{lr.slope:+.3f} magnitude units per 100 km (95% CI {lo:+.3f} to {hi:+.3f}, "
           f"p = {lr.pvalue:.3f})")
    if mode == "mw_only":
        out["verdict"] = ("No catalogue magnitude available, so only Mw versus distance was tested "
                          f"({txt}). Larger events are detectable further away, so this test is weak.")
    elif significant and material:
        out["verdict"] = (f"MOMENT DRIFTS WITH DISTANCE: {txt}. Across {x.min():.0f}-{x.max():.0f} km "
                          f"that is {span:.2f} magnitude units, a factor {10 ** (1.5 * span):.1f} in "
                          "seismic moment and therefore in stress drop. Expressed as spreading, the data "
                          f"imply G(R) = R^{gamma_eff:.2f} (95% CI {gamma_lo:.2f} to {gamma_hi:.2f}) "
                          "instead of the assumed R^1.00. "
                          + ("A value in 0.5-1.5 is a plausible spreading law. "
                             if 0.5 <= gamma_eff <= 1.5 else
                             "That is outside any plausible spreading law, so the cause is more likely "
                             "the magnitude scale used for the comparison, a station gain or site term, "
                             "or the plateau-corner trade-off inside the spectral fit. ")
                          + "Compare stations before changing anything.")
    elif significant:
        out["verdict"] = (f"Small but detectable moment drift with distance: {txt} (below the "
                          f"{PRACTICAL_SLOPE_MW:.2f} magnitude units per 100 km practical threshold).")
    else:
        out["verdict"] = f"No significant moment drift with distance: {txt}."
    return out


def plot_moment_distance(res: dict, station_id: str = "") -> plt.Figure:
    d = res.get("per_event")
    two = res.get("mode") == "catalogue"
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(11.5 if two else 6.5, 4.6), dpi=150,
                             squeeze=False)
    axes = axes[0]
    if d is None or res.get("status") != "ok":
        axes[0].text(0.5, 0.5, res.get("verdict", "unavailable"), ha="center", va="center",
                     wrap=True, transform=axes[0].transAxes, fontsize=9)
        return fig
    lab = res.get("mag_label", "catalogue magnitude")
    if two:
        ax = axes[0]
        ax.scatter(d["M_cat"], d["Mw_median"], s=40, color="#1f77b4", edgecolor="black", lw=0.5, zorder=3)
        lim = [min(d["M_cat"].min(), d["Mw_median"].min()) - 0.3,
               max(d["M_cat"].max(), d["Mw_median"].max()) + 0.3]
        ax.plot(lim, lim, "k--", lw=1, label="1:1")
        xx = np.linspace(lim[0], lim[1], 20)
        ax.plot(xx, res["mw_vs_cat_intercept"] + res["mw_vs_cat_slope"] * xx, "r-", lw=1.8,
                label=fr"$M_w$ = {res['mw_vs_cat_intercept']:.2f} + {res['mw_vs_cat_slope']:.2f} {lab}"
                      f" (r = {res['mw_vs_cat_r']:.2f})")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel(f"Catalogue {lab}", fontsize=10, fontweight="bold")
        ax.set_ylabel(r"Moment magnitude $M_w$ (this station)", fontsize=10, fontweight="bold")
        ax.set_title(f"(A) Moment magnitude versus {lab}", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.4, ls="--"); ax.legend(fontsize=8)
    ax = axes[-1]
    x, y = d["dist_km"].values, d["dM"].values
    ax.scatter(x, y, s=40, color="#2ca02c" if two else "#1f77b4", edgecolor="black", lw=0.5, zorder=3)
    xx = np.linspace(x.min(), x.max(), 30)
    ax.plot(xx, res["intercept"] + res["slope_per_100km"] * xx / 100.0, "k-", lw=2)
    for b in ("ci_low", "ci_high"):
        ax.plot(xx, np.median(y) + res[b] * (xx - x.mean()) / 100.0, "k--", lw=0.8, alpha=0.6)
    ax.axhline(np.median(y) if not two else 0.0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("Hypocentral distance R (km)", fontsize=10, fontweight="bold")
    ax.set_ylabel((fr"$M_w$ - {lab}" if two else r"$M_w$"), fontsize=10, fontweight="bold")
    ax.set_title(f"({'B' if two else 'A'}) Moment drift with distance: "
                 f"{res['slope_per_100km']:+.3f} per 100 km\n95% CI {res['ci_low']:+.3f} to {res['ci_high']:+.3f}",
                 fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.4, ls="--")
    fig.suptitle(f"Moment-versus-distance check — station {station_id}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig
