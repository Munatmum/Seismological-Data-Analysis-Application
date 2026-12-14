"""
================================================================================
 plots.py  --  Figures for the Moment Tensor module
================================================================================

Four pictures decide whether a regional moment tensor is believable, and all
four are here:

* the **waveform fit**, observed over synthetic, station by station, with the
  time shift and the variance reduction on each trace -- the only figure that
  can actually be checked by eye;
* the **depth curve**, variance reduction against source depth, because a flat
  curve means the depth is not resolved and no single number should be quoted;
* the **source type on the lune** (Tape & Tape 2012) with the bootstrap cloud
  drawn behind the preferred point, which is how one sees at a glance whether
  a non-double-couple component is required by the data;
* the **beachball**, drawn by :mod:`modules.mechanism.beachball` so that it is
  the same beachball the Focal Mechanism module draws, with the first-motion
  solution overlaid when there is one.

The lune is drawn in the Hammer equal-area projection Tape & Tape use, and its
reference points (double couple, the two CLVDs, explosion, implosion, the two
crack points) are computed from :mod:`modules.mechanism.tensor` rather than
hard-coded, so the labels cannot drift away from the code.
"""

from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from modules.mechanism import beachball as BB
from modules.mechanism.tensor import MomentTensor, lune_coordinates

__all__ = [
    "waveform_fit_figure", "depth_curve_figure", "lune_figure",
    "beachball_figure", "station_geometry_figure", "publication_summary",
    "LUNE_REFERENCE_POINTS",
]

_C = {"obs": "#0f172a", "syn": "#dc2626", "grid": "#e2e8f0",
      "accent": "#0e7490", "muted": "#94a3b8"}


# ==========================================================================
def _lune_reference_points() -> Dict[str, Tuple[float, float]]:
    """(gamma, delta) of the named source types, computed not remembered."""
    pts = {}
    # Labelled by their eigenvalue triples rather than by a "+"/"-" CLVD
    # convention, because that convention is not universal and a mislabelled
    # lune is worse than an unlabelled one.
    tensors = {
        "DC (1,0,-1)": np.diag([1.0, 0.0, -1.0]),
        "CLVD (2,-1,-1)": np.diag([2.0, -1.0, -1.0]),
        "CLVD (1,1,-2)": np.diag([1.0, 1.0, -2.0]),
        "explosion": np.eye(3),
        "implosion": -np.eye(3),
        "crack (1,1,3)": np.diag([1.0, 1.0, 3.0]),
        "crack (-1,-1,-3)": np.diag([-1.0, -1.0, -3.0]),
    }
    for name, M in tensors.items():
        pts[name] = lune_coordinates(M)
    return pts


LUNE_REFERENCE_POINTS = _lune_reference_points()


def _hammer(gamma_deg, delta_deg):
    """Hammer equal-area projection of the lune, in radians in and out."""
    g = np.radians(np.asarray(gamma_deg, dtype=float))
    d = np.radians(np.asarray(delta_deg, dtype=float))
    den = np.sqrt(1.0 + np.cos(d) * np.cos(g / 2.0))
    x = 2.0 * np.cos(d) * np.sin(g / 2.0) / den
    y = np.sin(d) / den
    return x, y


# ==========================================================================
def waveform_fit_figure(solution, max_stations: int = 12, size: int = 1000):
    """Observed against synthetic, one row per station, three columns.

    Each panel is annotated with that station's variance reduction and time
    shift.  Traces are normalised per station so a distant station is
    readable next to a near one; the amplitude information has already been
    used by the inversion and what the eye needs here is the shape.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    stations = sorted({k.split(".")[0] for k in solution.observed})
    stations = stations[:max_stations]
    if not stations:
        return None
    comps = ("N", "E", "Z")
    fig = make_subplots(rows=len(stations), cols=3, shared_xaxes=True,
                        vertical_spacing=min(0.012, 0.3 / max(len(stations), 1)),
                        horizontal_spacing=0.03,
                        subplot_titles=[c for c in comps] + [""] * (3 * (len(stations) - 1)))

    dt = float(solution.config.get("window_s", 120.0))
    for i, sta in enumerate(stations, start=1):
        scale = max((float(np.max(np.abs(solution.observed[f"{sta}.{c}"])))
                     for c in comps if f"{sta}.{c}" in solution.observed),
                    default=1.0)
        scale = scale if scale > 0 else 1.0
        for j, c in enumerate(comps, start=1):
            key = f"{sta}.{c}"
            if key not in solution.observed:
                continue
            o = solution.observed[key] / scale
            s = solution.synthetics[key] / scale
            win = (solution.diagnostics or {}).get("windows", {}).get(sta)
            if win:
                t = float(win[0]) + np.arange(o.size) * (float(win[1]) - float(win[0])) / max(o.size, 1)
            else:
                t = np.linspace(0.0, dt, o.size)
            fig.add_trace(go.Scatter(x=t, y=o, mode="lines", name="observed",
                                     line=dict(color=_C["obs"], width=1.4),
                                     showlegend=(i == 1 and j == 1),
                                     legendgroup="obs"), row=i, col=j)
            fig.add_trace(go.Scatter(x=t, y=s, mode="lines", name="synthetic",
                                     line=dict(color=_C["syn"], width=1.4),
                                     showlegend=(i == 1 and j == 1),
                                     legendgroup="syn"), row=i, col=j)
            if j == 1:
                vr = solution.station_vr.get(sta, float("nan"))
                sh = solution.time_shifts_s.get(sta, 0.0)
                fig.add_annotation(
                    x=0.0, y=1.0, xref=f"x{'' if i * 3 - 2 == 1 else i * 3 - 2} domain",
                    yref=f"y{'' if i * 3 - 2 == 1 else i * 3 - 2} domain",
                    text=f"<b>{sta}</b>  VR {vr:.0f}%  dt {sh:+.1f}s",
                    showarrow=False, xanchor="left", yanchor="bottom",
                    font=dict(size=9, color="#334155"))
    fig.update_xaxes(showgrid=False, zeroline=False,
                     title_text="time (s)", row=len(stations))
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False)
    fig.update_layout(height=max(220, 95 * len(stations)), width=size,
                      margin=dict(l=20, r=20, t=40, b=40),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      title=(f"Waveform fit -- overall variance reduction "
                             f"{solution.variance_reduction:.1f} %"),
                      legend=dict(orientation="h", y=1.04, x=0.75,
                                  font=dict(size=10)))
    return fig


def depth_curve_figure(scan, size: int = 520):
    """Variance reduction against depth, with beachballs along the curve."""
    import plotly.graph_objects as go

    z, vr = scan.curve()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=z, y=vr, mode="lines+markers",
                             line=dict(color=_C["accent"], width=2),
                             marker=dict(size=8), name="variance reduction",
                             hovertemplate="depth %{x:.1f} km<br>"
                                           "VR %{y:.1f} %<extra></extra>"))
    best = scan.best
    fig.add_trace(go.Scatter(x=[best.depth_km], y=[best.variance_reduction],
                             mode="markers", marker=dict(size=15, symbol="star",
                                                         color="#b91c1c"),
                             name="preferred", hoverinfo="skip"))
    spread = float(np.max(vr) - np.min(vr))
    ib = int(np.argmax(vr))
    if len(vr) > 2 and ib in (0, len(vr) - 1):
        note = ("best depth at the edge of the scan: the depth is NOT resolved "
                "-- extend the range or report it as poorly constrained")
    elif spread > 5.0:
        note = "the curve is peaked, so the depth is resolved"
    else:
        note = ("the curve is flat: the depth is NOT resolved by these "
                "waveforms and should be reported as a range")
    fig.update_layout(width=size, height=int(size * 0.72),
                      xaxis_title="source depth (km)",
                      yaxis_title="variance reduction (%)",
                      title=f"Depth resolution -- {note}",
                      margin=dict(l=55, r=20, t=50, b=45),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      showlegend=False)
    fig.update_xaxes(gridcolor=_C["grid"])
    fig.update_yaxes(gridcolor=_C["grid"])
    return fig


def lune_figure(solution, bootstrap: Optional[Dict[str, Any]] = None,
                size: int = 480):
    """Source type on the Tape & Tape lune, with the bootstrap cloud."""
    import plotly.graph_objects as go

    fig = go.Figure()
    # boundary of the lune: gamma = +-30, delta = +-90
    gs = np.linspace(-30, 30, 121)
    ds = np.linspace(-90, 90, 121)
    edges = [(np.full_like(ds, -30.0), ds), (np.full_like(ds, 30.0), ds),
             (gs, np.full_like(gs, -90.0)), (gs, np.full_like(gs, 90.0))]
    for g, d in edges:
        x, y = _hammer(g, d)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip",
                                 line=dict(color="#0f172a", width=1.6),
                                 showlegend=False))
    for g in (-15.0, 0.0, 15.0):
        x, y = _hammer(np.full_like(ds, g), ds)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip",
                                 line=dict(color=_C["grid"], width=0.8),
                                 showlegend=False))
    for d in (-60.0, -30.0, 0.0, 30.0, 60.0):
        x, y = _hammer(gs, np.full_like(gs, d))
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip",
                                 line=dict(color=_C["grid"], width=0.8),
                                 showlegend=False))

    for name, (g, d) in LUNE_REFERENCE_POINTS.items():
        x, y = _hammer(g, d)
        fig.add_trace(go.Scatter(x=[float(x)], y=[float(y)], mode="markers+text",
                                 text=[name], textposition="middle right",
                                 marker=dict(size=5, color=_C["muted"]),
                                 textfont=dict(size=9, color="#64748b"),
                                 hoverinfo="skip", showlegend=False))

    if bootstrap and bootstrap.get("lune"):
        bg = np.array([p[0] for p in bootstrap["lune"]], dtype=float)
        bd = np.array([p[1] for p in bootstrap["lune"]], dtype=float)
        bx, by = _hammer(bg, bd)
        fig.add_trace(go.Scatter(
            x=bx, y=by, mode="markers", name="bootstrap",
            marker=dict(size=5, color="#0e7490", opacity=0.28),
            hoverinfo="skip"))
        cl = bootstrap.get("clvd_percent", {})
        iso = bootstrap.get("iso_percent", {})
        if cl and iso:
            verdict = []
            if not bootstrap.get("clvd_significant"):
                verdict.append("CLVD not required by the data")
            if not bootstrap.get("iso_significant"):
                verdict.append("ISO not required")
            fig.add_annotation(
                x=0.0, y=-1.28, showarrow=False, font=dict(size=10),
                text=(f"bootstrap: CLVD {cl['mean']:+.0f} &plusmn; {cl['std']:.0f} %, "
                      f"ISO {iso['mean']:+.0f} &plusmn; {iso['std']:.0f} %"
                      + (" — " + "; ".join(verdict) if verdict else "")))

    dec = solution.moment_tensor.decomposition
    x, y = _hammer(dec.lune_gamma, dec.lune_delta)
    fig.add_trace(go.Scatter(
        x=[float(x)], y=[float(y)], mode="markers", name="this event",
        marker=dict(size=16, color="#b91c1c", symbol="star",
                    line=dict(color="#0f172a", width=1)),
        hovertemplate=(f"gamma {dec.lune_gamma:+.1f}&deg;, "
                       f"delta {dec.lune_delta:+.1f}&deg;<br>"
                       f"DC {dec.dc_percent:.0f} %, CLVD {dec.clvd_percent:+.0f} %,"
                       f" ISO {dec.iso_percent:+.0f} %<extra></extra>")))

    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1.0)
    fig.update_yaxes(visible=False)
    fig.update_layout(width=size, height=size,
                      title="Source type (Tape &amp; Tape lune)",
                      margin=dict(l=10, r=10, t=45, b=45),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      showlegend=False)
    return fig


def beachball_figure(solution, first_motion=None, size: int = 430):
    """The moment tensor's beachball, with the first-motion solution overlaid."""
    extra = None
    if first_motion is not None:
        extra = [(first_motion.plane1.strike, first_motion.plane1.dip),
                 (first_motion.plane2.strike, first_motion.plane2.dip)]
    dec = solution.moment_tensor.decomposition
    return BB.plotly_beachball(
        solution.moment_tensor.m, observations=None, size=size,
        title=(f"Mw {solution.mw_text}  DC {dec.dc_percent:.0f} %  "
               f"CLVD {dec.clvd_percent:+.0f} %  ISO {dec.iso_percent:+.0f} %"),
        extra_planes=extra, extra_plane_opacity=0.55)


def station_geometry_figure(traces, solution=None, size: int = 440):
    """Azimuth and distance of the stations used, on a polar plot."""
    import plotly.graph_objects as go

    used = [t for t in traces if getattr(t, "use", True)]
    if not used:
        return None
    r = [t.distance_km for t in used]
    th = [t.azimuth_deg for t in used]
    txt = [t.station for t in used]
    colour = []
    for t in used:
        vr = (solution.station_vr.get(t.station, float("nan"))
              if solution is not None else float("nan"))
        colour.append(vr)

    fig = go.Figure(go.Scatterpolar(
        r=r, theta=th, mode="markers+text", text=txt, textposition="top center",
        marker=dict(size=12, color=colour, colorscale="RdYlGn", cmin=0, cmax=100,
                    showscale=solution is not None,
                    colorbar=dict(title="station VR (%)", thickness=12),
                    line=dict(color="#0f172a", width=1)),
        hovertemplate="%{text}<br>%{r:.0f} km at %{theta:.0f}&deg;<extra></extra>"))
    gaps = sorted(th)
    gap = 360.0 - (max(gaps) - min(gaps)) if len(gaps) > 1 else 360.0
    if len(gaps) > 1:
        diffs = [b - a for a, b in zip(gaps, gaps[1:])] + [360 - gaps[-1] + gaps[0]]
        gap = max(diffs)
    fig.update_layout(width=size, height=size,
                      title=f"Station coverage -- largest azimuthal gap {gap:.0f}&deg;",
                      margin=dict(l=40, r=40, t=55, b=40),
                      polar=dict(angularaxis=dict(direction="clockwise",
                                                  rotation=90),
                                 radialaxis=dict(title="distance (km)")),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def publication_summary(solution, scan=None, dpi: int = 300):
    """A single Matplotlib figure: beachball, depth curve and the numbers."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.2, 3.2), dpi=dpi)
    ax1 = fig.add_axes([0.02, 0.05, 0.30, 0.90])
    BB.matplotlib_beachball(solution.moment_tensor.m, ax=ax1,
                            label_stations=False)
    ax2 = fig.add_axes([0.40, 0.18, 0.26, 0.72])
    if scan is not None:
        z, vr = scan.curve()
        ax2.plot(z, vr, "-o", color="#0e7490", ms=3.5, lw=1.2)
        ax2.plot([solution.depth_km], [solution.variance_reduction], "*",
                 color="#b91c1c", ms=11)
        ax2.set_xlabel("depth (km)", fontsize=8)
        ax2.set_ylabel("VR (%)", fontsize=8)
        ax2.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax2.spines[s].set_visible(False)
    else:
        ax2.axis("off")

    dec = solution.moment_tensor.decomposition
    p1, p2 = solution.moment_tensor.planes
    lines = [
        f"Mw {solution.mw_text}   M0 {solution.moment_tensor.m0:.3e} N m",
        f"depth {solution.depth_km:.1f} km   VR {solution.variance_reduction:.1f} %",
        f"NP1 {p1.strike:.0f}/{p1.dip:.0f}/{p1.rake:.0f}",
        f"NP2 {p2.strike:.0f}/{p2.dip:.0f}/{p2.rake:.0f}",
        f"DC {dec.dc_percent:.0f} %  CLVD {dec.clvd_percent:+.0f} %  "
        f"ISO {dec.iso_percent:+.0f} %",
        f"{solution.n_stations} stations, {solution.constraint} constraint",
    ]
    fig.text(0.70, 0.86, "\n".join(lines), fontsize=7.5, va="top", family="monospace")
    return fig


# ==========================================================================
# Best double couple, and Matplotlib versions of the page figures for saving
# ==========================================================================
def best_dc_tensor(solution) -> np.ndarray:
    """The best double couple of the solution, as a tensor (NED, N m).

    Same nodal planes and P/T axes as the full tensor (Jost & Herrmann 1989
    decomposition), scalar moment = the double-couple moment of the deviatoric
    part.  Plotted beside the full tensor it shows how much of the beachball's
    shape is the non-double-couple part.
    """
    from modules.mechanism.tensor import mt_from_sdr

    p1 = solution.moment_tensor.planes[0]
    dec = solution.moment_tensor.decomposition
    m0 = float(getattr(dec, "m0_dc", 0.0) or solution.moment_tensor.m0)
    return mt_from_sdr(p1.strike, p1.dip, p1.rake, m0=m0)


def _dc_title(solution) -> str:
    p1, p2 = solution.moment_tensor.planes
    return (f"Best double couple   NP1 {p1.strike:.0f}/{p1.dip:.0f}/{p1.rake:.0f}   "
            f"NP2 {p2.strike:.0f}/{p2.dip:.0f}/{p2.rake:.0f}")


def beachball_dc_figure(solution, size: int = 430):
    """Plotly beachball of the best double couple only."""
    return BB.plotly_beachball(best_dc_tensor(solution), observations=None, size=size,
                               title=_dc_title(solution))


def mt_full_figure(solution, dpi: int = 300):
    """Matplotlib beachball of the full (deviatoric) tensor."""
    import matplotlib.pyplot as plt

    dec = solution.moment_tensor.decomposition
    fig, ax = plt.subplots(figsize=(3.6, 3.8), dpi=dpi)
    BB.matplotlib_beachball(solution.moment_tensor.m, ax=ax, label_stations=False,
                            title=(f"Full moment tensor  Mw {solution.mw_text}\n"
                                   f"DC {dec.dc_percent:.0f} %  CLVD {dec.clvd_percent:+.0f} %  "
                                   f"ISO {dec.iso_percent:+.0f} %"))
    fig.tight_layout()
    return fig


def mt_dc_figure(solution, dpi: int = 300):
    """Matplotlib beachball of the best double couple only."""
    import matplotlib.pyplot as plt

    p1, p2 = solution.moment_tensor.planes
    fig, ax = plt.subplots(figsize=(3.6, 3.8), dpi=dpi)
    BB.matplotlib_beachball(best_dc_tensor(solution), ax=ax, label_stations=False,
                            title=(f"Best double couple\nNP1 {p1.strike:.0f}/{p1.dip:.0f}/{p1.rake:.0f}"
                                   f"   NP2 {p2.strike:.0f}/{p2.dip:.0f}/{p2.rake:.0f}"))
    fig.tight_layout()
    return fig


def mt_dc_pair_figure(solution, dpi: int = 300):
    """Full tensor and its best double couple side by side."""
    import matplotlib.pyplot as plt

    dec = solution.moment_tensor.decomposition
    p1, p2 = solution.moment_tensor.planes
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.9), dpi=dpi)
    BB.matplotlib_beachball(solution.moment_tensor.m, ax=a1, label_stations=False,
                            title=(f"Full moment tensor  Mw {solution.mw_text}\n"
                                   f"DC {dec.dc_percent:.0f} %  CLVD {dec.clvd_percent:+.0f} %  "
                                   f"ISO {dec.iso_percent:+.0f} %"))
    BB.matplotlib_beachball(best_dc_tensor(solution), ax=a2, label_stations=False,
                            title=(f"Best double couple\nNP1 {p1.strike:.0f}/{p1.dip:.0f}/{p1.rake:.0f}"
                                   f"   NP2 {p2.strike:.0f}/{p2.dip:.0f}/{p2.rake:.0f}"))
    fig.tight_layout()
    return fig


def depth_curve_mpl(scan, solution=None, dpi: int = 300):
    import matplotlib.pyplot as plt

    z, vr = scan.curve()
    fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=dpi)
    ax.plot(z, vr, "-o", color=_C["accent"], ms=3.5, lw=1.2)
    if solution is not None:
        ax.plot([solution.depth_km], [solution.variance_reduction], "*", color="#b91c1c", ms=12,
                label=f"best {solution.depth_km:.1f} km")
        ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel("depth (km)")
    ax.set_ylabel("variance reduction (%)")
    ax.grid(color=_C["grid"], lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def lune_mpl(solution, bootstrap: Optional[Dict[str, Any]] = None, dpi: int = 300):
    """Source type on the Tape & Tape lune (Hammer projection), with the bootstrap cloud."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.4, 4.4), dpi=dpi)
    gs = np.linspace(-30, 30, 121)
    ds = np.linspace(-90, 90, 121)
    for g, d in [(np.full_like(ds, -30.0), ds), (np.full_like(ds, 30.0), ds),
                 (gs, np.full_like(gs, -90.0)), (gs, np.full_like(gs, 90.0))]:
        x, y = _hammer(g, d)
        ax.plot(x, y, color="#0f172a", lw=1.2)
    for g in (-15.0, 0.0, 15.0):
        x, y = _hammer(np.full_like(ds, g), ds)
        ax.plot(x, y, color=_C["grid"], lw=0.7)
    for d in (-60.0, -30.0, 0.0, 30.0, 60.0):
        x, y = _hammer(gs, np.full_like(gs, d))
        ax.plot(x, y, color=_C["grid"], lw=0.7)
    for name, (g, d) in LUNE_REFERENCE_POINTS.items():
        x, y = _hammer(g, d)
        ax.plot([x], [y], "o", color=_C["muted"], ms=3)
        ax.annotate(name, (float(x), float(y)), xytext=(4, 0), textcoords="offset points",
                    fontsize=6.5, color="#64748b", va="center")
    if bootstrap and bootstrap.get("lune"):
        bg = np.array([p[0] for p in bootstrap["lune"]], dtype=float)
        bd = np.array([p[1] for p in bootstrap["lune"]], dtype=float)
        bx, by = _hammer(bg, bd)
        ax.plot(bx, by, ".", color=_C["accent"], alpha=0.3, ms=4, label="bootstrap")
    dec = solution.moment_tensor.decomposition
    x, y = _hammer(dec.lune_gamma, dec.lune_delta)
    ax.plot([x], [y], "*", color="#b91c1c", ms=13, mec="#0f172a", mew=0.6)
    ax.set_title(f"Source type (lune)\nDC {dec.dc_percent:.0f} %  CLVD {dec.clvd_percent:+.0f} %"
                 f"  ISO {dec.iso_percent:+.0f} %", fontsize=8.5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig


def station_map_mpl(traces, solution=None, dpi: int = 300):
    """Azimuth and distance of the stations used, coloured by station VR."""
    import matplotlib.pyplot as plt

    used = [t for t in traces if getattr(t, "use", True)]
    if not used:
        return None
    th = np.radians([t.azimuth_deg for t in used])
    r = [t.distance_km for t in used]
    vr = [solution.station_vr.get(t.station, np.nan) if solution is not None else np.nan for t in used]
    fig = plt.figure(figsize=(4.6, 4.6), dpi=dpi)
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    sc = ax.scatter(th, r, c=vr, cmap="RdYlGn", vmin=0, vmax=100, s=42, edgecolors="#0f172a", lw=0.6)
    for t, a, d in zip(used, th, r):
        ax.annotate(t.station, (a, d), xytext=(3, 3), textcoords="offset points", fontsize=6)
    if solution is not None:
        fig.colorbar(sc, ax=ax, shrink=0.7, label="station VR (%)")
    az = sorted(t.azimuth_deg % 360 for t in used)
    gap = max([b - a for a, b in zip(az, az[1:])] + [360 - az[-1] + az[0]]) if len(az) > 1 else 360
    ax.set_title(f"Stations used ({len(used)}), azimuthal gap {gap:.0f}°", fontsize=9)
    fig.tight_layout()
    return fig


def waveform_fit_pdf(solution, stations_per_page: int = 8) -> Optional[bytes]:
    """Observed (black) and synthetic (red) for every station and component, multi-page PDF."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from .export import synthetics_csv

    text = synthetics_csv(solution)
    if not text:
        return None
    import pandas as pd

    df = pd.read_csv(io.StringIO(text))
    stations = sorted(df["station"].unique(),
                      key=lambda s: (-(solution.station_vr.get(s, -1e9) or -1e9), s))
    comps = [c for c in ("Z", "R", "T", "N", "E") if c in set(df["component"])] or sorted(df["component"].unique())
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for p0 in range(0, len(stations), stations_per_page):
            page = stations[p0:p0 + stations_per_page]
            fig, axes = plt.subplots(len(page), len(comps), figsize=(8.27, 1.25 * len(page) + 0.8),
                                     squeeze=False, sharex=False)
            for i, sta in enumerate(page):
                for j, c in enumerate(comps):
                    ax = axes[i][j]
                    d = df[(df.station == sta) & (df.component == c)]
                    if len(d):
                        sc = float(np.nanmax(np.abs(d[["observed", "synthetic"]].values))) or 1.0
                        ax.plot(d.time_s, d.observed / sc, color=_C["obs"], lw=0.8)
                        ax.plot(d.time_s, d.synthetic / sc, color=_C["syn"], lw=0.8)
                    ax.set_yticks([])
                    ax.tick_params(labelsize=6)
                    for s in ("top", "right", "left"):
                        ax.spines[s].set_visible(False)
                    if i == 0:
                        ax.set_title(c, fontsize=8)
                    if j == 0:
                        vr = solution.station_vr.get(sta, float("nan"))
                        sh = solution.time_shifts_s.get(sta, float("nan"))
                        ax.set_ylabel(f"{sta}\nVR {vr:.0f}%\ndt {sh:+.1f}s", fontsize=6.5,
                                      rotation=0, ha="right", va="center")
            fig.suptitle(f"Waveform fit (black observed, red synthetic) — overall VR "
                         f"{solution.variance_reduction:.1f} %", fontsize=9)
            fig.supxlabel("time after origin (s)", fontsize=7)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    return buf.getvalue()
