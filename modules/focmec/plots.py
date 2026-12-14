"""
================================================================================
 plots.py  --  Figures for the Focal Mechanism module
================================================================================

Every figure here is built from the same projected geometry as
:mod:`modules.mechanism.beachball`, and every one of them is available both as
an interactive Plotly figure for the page and as a Matplotlib figure for
publication.

The guiding choice is that **uncertainty is drawn, not tabulated**.  A focal
mechanism with a 30 degree fault-plane uncertainty looks completely different
from one with a 5 degree uncertainty, and the difference should be visible at a
glance rather than buried in a number: the acceptable solutions are drawn as
faint nodal traces behind the preferred one, and the P and T axes of the whole
ensemble as a density on the focal sphere.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from modules.mechanism import beachball as BB
from modules.mechanism.tensor import (
    aux_plane, azimuth_plunge_to_vector, mt_from_sdr, principal_axes,
)

__all__ = [
    "solution_figure", "ensemble_axes_figure", "ratio_fit_figure",
    "misfit_section_figure", "stress_figure", "publication_figure",
]

_LIGHT = {
    "grid": "#e2e8f0",
    "text": "#334155",
    "accent": "#0e7490",
    "bad": "#dc2626",
    "t": "#b91c1c",
    "p": "#1d4ed8",
}


def _observations_from_solution(solution) -> List[Dict[str, Any]]:
    obs = []
    for row in solution.station_table:
        if row.get("kind") != "polarity":
            continue
        obs.append({
            "station": row["station"],
            "takeoff": row["takeoff_deg"],
            "azimuth": row["azimuth_deg"],
            "polarity": 1 if str(row["observed"]).startswith("+") else -1,
            "weight": row.get("weight"),
            "agrees": row.get("agrees"),
            "label": f"{row['station']} ({row.get('branch') or 'P'})",
        })
    return obs


def solution_figure(solution, projection: str = BB.EQUAL_AREA,
                    show_ensemble: bool = True, max_ensemble: int = 200,
                    size: int = 480, title: str = ""):
    """The beachball, its observations and its acceptable-solution swarm.

    The swarm is thinned to ``max_ensemble`` traces drawn in proportion to the
    posterior weight, so what is drawn is a fair sample of the posterior and
    not the first N orientations the grid happened to accept.
    """
    extra = None
    if show_ensemble and solution.ensemble:
        n = len(solution.ensemble)
        w = np.asarray(solution.ensemble_weight, dtype=float) \
            if getattr(solution, "ensemble_weight", None) else np.ones(n)
        if w.size != n or not np.isfinite(w).all() or w.sum() <= 0:
            w = np.ones(n)
        w = w / w.sum()
        k = min(int(max_ensemble), n)
        rng = np.random.default_rng(1)
        idx = rng.choice(n, size=k, replace=False, p=w) if k < n else np.arange(n)
        extra = [(solution.ensemble[i][0], solution.ensemble[i][1]) for i in idx]
        extra += [tuple(aux_plane(*solution.ensemble[i])[:2]) for i in idx]

    return BB.plotly_beachball(
        solution.moment_tensor.m,
        observations=_observations_from_solution(solution),
        projection=projection, size=size,
        title=title or (f"{solution.plane1.strike:.0f}/{solution.plane1.dip:.0f}/"
                        f"{solution.plane1.rake:.0f}   quality {solution.quality}"),
        extra_planes=extra, extra_plane_opacity=0.10)


def ensemble_axes_figure(solution, projection: str = BB.EQUAL_AREA,
                         size: int = 420):
    """P and T axes of every acceptable solution, on one focal sphere.

    This is the most direct picture of what the data do and do not determine.
    A tight pair of clusters means the mechanism is resolved; a P axis smeared
    along a great circle means the data constrain the T axis and leave the
    rotation about it free, which is the commonest failure of a sparse network
    and is invisible in any table of strike, dip and rake.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    circ = np.linspace(0, 2 * math.pi, 361)
    fig.add_trace(go.Scatter(x=np.sin(circ), y=np.cos(circ), mode="lines",
                             line=dict(color="#0f172a", width=2),
                             hoverinfo="skip", showlegend=False))

    w = np.asarray(getattr(solution, "ensemble_weight", None) or
                   [1.0] * len(solution.ensemble), dtype=float)
    if w.size != len(solution.ensemble):
        w = np.ones(len(solution.ensemble))
    w = w / max(w.sum(), 1e-300)

    for name, colour in (("P", _LIGHT["p"]), ("T", _LIGHT["t"])):
        xs, ys, ws = [], [], []
        for (m, wt) in zip(solution.ensemble, w):
            ax = principal_axes(mt_from_sdr(*m, m0=1.0))
            x, y = BB.project_direction(np.asarray(ax[name].vector))
            xs.append(x)
            ys.append(y)
            ws.append(wt)
        if not xs:
            continue
        ws = np.asarray(ws)
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name=f"{name} axes",
            marker=dict(size=4, color=colour,
                        opacity=list(np.clip(0.15 + 3.0 * ws / max(ws.max(), 1e-12),
                                             0.08, 0.9))),
            hoverinfo="skip"))

    ax = principal_axes(solution.moment_tensor.m)
    for name, colour in (("P", _LIGHT["p"]), ("T", _LIGHT["t"])):
        x, y = BB.project_direction(np.asarray(ax[name].vector))
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text", text=[name],
            textposition="top center", showlegend=False,
            marker=dict(symbol="x", size=13, color=colour,
                        line=dict(width=2, color=colour)),
            hovertemplate=f"preferred {name} axis<extra></extra>"))

    fig.update_xaxes(range=[-1.15, 1.15], visible=False, scaleanchor="y",
                     scaleratio=1.0, constrain="domain")
    fig.update_yaxes(range=[-1.15, 1.15], visible=False, constrain="domain")
    fig.update_layout(width=size, height=size,
                      margin=dict(l=8, r=8, t=28, b=8),
                      title="P and T axes of the acceptable solutions",
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.05, font=dict(size=10)))
    return fig


def ratio_fit_figure(solution, size: int = 420):
    """Observed against predicted log10 amplitude ratio, with the 1:1 line."""
    import plotly.graph_objects as go

    rows = [r for r in solution.station_table if r.get("kind") != "polarity"]
    if not rows:
        return None
    obs = [float(r["observed"]) for r in rows]
    pred = [float(r["predicted"]) for r in rows]
    names = [f"{r['station']} {r['kind']}" for r in rows]
    lo = min(min(obs), min(pred)) - 0.3
    hi = max(max(obs), max(pred)) + 0.3

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                             line=dict(color="#94a3b8", dash="dash", width=1),
                             hoverinfo="skip", showlegend=False))
    for d, nm in ((0.3, "+-0.3 log units"), (-0.3, None)):
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo + d, hi + d], mode="lines",
                                 line=dict(color="#cbd5e1", dash="dot", width=1),
                                 hoverinfo="skip", showlegend=nm is not None,
                                 name=nm or ""))
    fig.add_trace(go.Scatter(
        x=obs, y=pred, mode="markers", text=names,
        marker=dict(size=9, color=_LIGHT["accent"],
                    line=dict(color="#0f172a", width=1)),
        hovertemplate="%{text}<br>observed %{x:.2f}<br>predicted %{y:.2f}"
                      "<extra></extra>", name="stations"))
    fig.update_layout(width=size, height=size,
                      xaxis_title="observed log10 ratio",
                      yaxis_title="predicted log10 ratio",
                      title="Amplitude-ratio fit",
                      margin=dict(l=50, r=12, t=40, b=45),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor=_LIGHT["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=_LIGHT["grid"], zeroline=False,
                     scaleanchor="x", scaleratio=1.0)
    return fig


def misfit_section_figure(grid_result, fixed: str = "rake", size: int = 460):
    """A slice through the misfit volume, to show how flat the minimum is.

    The slice is taken at the best-fitting value of ``fixed``; the other two
    angles fill the plane.  A broad flat basin here is the visual counterpart
    of a large fault-plane uncertainty, and it also shows whether the minimum
    is a single basin or two.
    """
    import plotly.graph_objects as go

    S, D, R = grid_result.strike, grid_result.dip, grid_result.rake
    mis = grid_result.misfit_total
    i = int(grid_result.best_index)
    if fixed == "rake":
        sel = np.isclose(R, R[i])
        x, y, xl, yl = S[sel], D[sel], "strike (deg)", "dip (deg)"
    elif fixed == "dip":
        sel = np.isclose(D, D[i])
        x, y, xl, yl = S[sel], R[sel], "strike (deg)", "rake (deg)"
    else:
        sel = np.isclose(S, S[i])
        x, y, xl, yl = D[sel], R[sel], "dip (deg)", "rake (deg)"
    z = mis[sel]

    fig = go.Figure(go.Contour(
        x=x, y=y, z=z, colorscale="Viridis_r", ncontours=18,
        colorbar=dict(title="misfit", thickness=12),
        hovertemplate=f"{xl} %{{x:.0f}}<br>{yl} %{{y:.0f}}"
                      "<br>misfit %{z:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[x[np.argmin(z)]], y=[y[np.argmin(z)]],
                             mode="markers", marker=dict(symbol="x", size=12,
                                                         color="white"),
                             showlegend=False, hoverinfo="skip"))
    fig.update_layout(width=size, height=int(size * 0.8),
                      xaxis_title=xl, yaxis_title=yl,
                      title=f"Misfit slice at the best {fixed}",
                      margin=dict(l=55, r=12, t=40, b=45),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig


def stress_figure(result, projection: str = BB.EQUAL_AREA, size: int = 460):
    """Principal stress axes with their bootstrap confidence clouds."""
    import plotly.graph_objects as go

    fig = go.Figure()
    circ = np.linspace(0, 2 * math.pi, 361)
    fig.add_trace(go.Scatter(x=np.sin(circ), y=np.cos(circ), mode="lines",
                             line=dict(color="#0f172a", width=2),
                             hoverinfo="skip", showlegend=False))

    sets = (("S1", result.s1, result.bootstrap_s1, "#b91c1c"),
            ("S2", result.s2, result.bootstrap_s2, "#15803d"),
            ("S3", result.s3, result.bootstrap_s3, "#1d4ed8"))
    for name, axis, boot, colour in sets:
        if boot:
            xs, ys = [], []
            for (az, pl) in boot:
                x, y = BB.project_direction(azimuth_plunge_to_vector(az, pl),
                                            projection)
                xs.append(x)
                ys.append(y)
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers",
                                     marker=dict(size=3, color=colour, opacity=0.25),
                                     name=f"{name} bootstrap", hoverinfo="skip"))
        x, y = BB.project_direction(azimuth_plunge_to_vector(*axis), projection)
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text", text=[name],
            textposition="top center",
            marker=dict(size=13, color=colour, symbol="diamond",
                        line=dict(color="#0f172a", width=1)),
            name=name,
            hovertemplate=f"{name}  az {axis[0]:.0f}&deg;  "
                          f"plunge {axis[1]:.0f}&deg;<extra></extra>"))

    for label, (x, y) in (("N", (0.0, 1.06)), ("E", (1.06, 0.0))):
        fig.add_annotation(x=x, y=y, text=label, showarrow=False,
                           font=dict(size=11, color="#64748b"))
    fig.update_xaxes(range=[-1.18, 1.18], visible=False, scaleanchor="y",
                     scaleratio=1.0, constrain="domain")
    fig.update_yaxes(range=[-1.18, 1.18], visible=False, constrain="domain")
    fig.update_layout(width=size, height=size,
                      title=(f"Principal stress axes &nbsp; R = "
                             f"{result.shape_ratio:.2f} &nbsp; {result.regime}"),
                      margin=dict(l=8, r=8, t=40, b=8),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.05, font=dict(size=10)))
    return fig


def publication_figure(solution, projection: str = BB.EQUAL_AREA,
                       show_ensemble: bool = True, dpi: int = 300):
    """A single-panel Matplotlib figure suitable for a paper."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.4, 3.4), dpi=dpi)
    extra = None
    if show_ensemble and solution.ensemble:
        rng = np.random.default_rng(1)
        k = min(150, len(solution.ensemble))
        idx = rng.choice(len(solution.ensemble), size=k, replace=False)
        extra = [(solution.ensemble[i][0], solution.ensemble[i][1]) for i in idx]
    BB.matplotlib_beachball(
        solution.moment_tensor.m,
        observations=_observations_from_solution(solution),
        projection=projection, ax=ax, extra_planes=extra,
        title=(f"{solution.plane1.strike:.0f}/{solution.plane1.dip:.0f}/"
               f"{solution.plane1.rake:.0f}  (Q{solution.quality}, "
               f"RMS {max(solution.rms_plane1_deg, solution.rms_plane2_deg):.0f}"
               r"$^\circ$)"))
    fig.tight_layout()
    return fig


# ==========================================================================
# Matplotlib versions for "Save all results"
# ==========================================================================
def labelled_beachball_figure(solution, projection: str = BB.EQUAL_AREA, dpi: int = 300):
    """The preferred mechanism with every polarity labelled by station (no ensemble)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 4.6), dpi=dpi)
    BB.matplotlib_beachball(
        solution.moment_tensor.m, observations=_observations_from_solution(solution),
        projection=projection, ax=ax, label_stations=True,
        title=(f"{solution.plane1.strike:.0f}/{solution.plane1.dip:.0f}/{solution.plane1.rake:.0f}"
               f"  and  {solution.plane2.strike:.0f}/{solution.plane2.dip:.0f}/{solution.plane2.rake:.0f}"
               f"   (quality {solution.quality})"))
    fig.tight_layout()
    return fig


def pt_axes_mpl(solution, projection: str = BB.EQUAL_AREA, dpi: int = 300):
    """P and T axes of every acceptable solution (what the data do and do not determine)."""
    import matplotlib.pyplot as plt

    if not solution.ensemble:
        return None
    fig, ax = plt.subplots(figsize=(4.2, 4.4), dpi=dpi)
    t = np.linspace(0, 2 * math.pi, 361)
    ax.plot(np.sin(t), np.cos(t), color="#0f172a", lw=1.6)
    ens = list(solution.ensemble)
    if len(ens) > 600:                       # a representative sample keeps the PDF light
        idx = np.random.default_rng(1).choice(len(ens), size=600, replace=False)
        ens = [ens[i] for i in idx]
    for name, colour in (("P", _LIGHT["p"]), ("T", _LIGHT["t"])):
        xs, ys = [], []
        for m in ens:
            a = principal_axes(mt_from_sdr(*m, m0=1.0))
            x, y = BB.project_direction(np.asarray(a[name].vector), projection)
            xs.append(x)
            ys.append(y)
        ax.plot(xs, ys, ".", color=colour, ms=3, alpha=0.35, label=f"{name} axes")
    a = principal_axes(solution.moment_tensor.m)
    for name, colour in (("P", _LIGHT["p"]), ("T", _LIGHT["t"])):
        x, y = BB.project_direction(np.asarray(a[name].vector), projection)
        ax.plot([x], [y], "o", mfc="white", mec="#0f172a", ms=13, mew=1.2, zorder=5)
        ax.plot([x], [y], "x", color=colour, ms=9, mew=2.2, zorder=6)
        ax.annotate(f"preferred {name}", (x, y), xytext=(8, 6), textcoords="offset points",
                    color="#0f172a", fontsize=8, zorder=6)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8, frameon=False)
    ax.set_title(f"P and T axes of the acceptable solutions"
                 f" ({len(solution.ensemble)}{', 600 shown' if len(solution.ensemble) > 600 else ''})", fontsize=9)
    fig.tight_layout()
    return fig


def ratio_fit_mpl(solution, dpi: int = 300):
    """Observed against predicted log10 amplitude ratio; None when no ratios were used."""
    import matplotlib.pyplot as plt

    rows = [r for r in solution.station_table if r.get("kind") != "polarity"]
    if not rows:
        return None
    obs = np.array([float(r["observed"]) for r in rows])
    pred = np.array([float(r["predicted"]) for r in rows])
    lo, hi = min(obs.min(), pred.min()) - 0.3, max(obs.max(), pred.max()) + 0.3
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=dpi)
    ax.plot([lo, hi], [lo, hi], "--", color="#94a3b8", lw=1)
    for d in (0.3, -0.3):
        ax.plot([lo, hi], [lo + d, hi + d], ":", color="#cbd5e1", lw=1)
    ax.plot(obs, pred, "o", color=_LIGHT["accent"], mec="#0f172a", mew=0.6)
    for r, x, y in zip(rows, obs, pred):
        ax.annotate(f"{r['station']} {r['kind']}", (x, y), xytext=(3, 3), textcoords="offset points",
                    fontsize=6)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("observed log10 ratio")
    ax.set_ylabel("predicted log10 ratio")
    rms = float(np.sqrt(np.mean((obs - pred) ** 2)))
    ax.set_title(f"Amplitude-ratio fit ({len(rows)} ratios, RMS {rms:.2f})", fontsize=9)
    fig.tight_layout()
    return fig


def fm_vs_mt_figure(solution, mt_solution, projection: str = BB.EQUAL_AREA, dpi: int = 300):
    """First-motion mechanism beside the moment tensor's best double couple, with the Kagan angle."""
    import matplotlib.pyplot as plt

    from modules.mechanism.tensor import kagan_angle

    p = mt_solution.moment_tensor.planes[0]
    dc = mt_from_sdr(p.strike, p.dip, p.rake, m0=1.0)
    k = kagan_angle(solution.plane1.as_tuple(), p.as_tuple())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.9), dpi=dpi)
    BB.matplotlib_beachball(solution.moment_tensor.m, observations=_observations_from_solution(solution),
                            projection=projection, ax=a1, label_stations=False,
                            title=(f"First motions  {solution.plane1.strike:.0f}/{solution.plane1.dip:.0f}/"
                                   f"{solution.plane1.rake:.0f}  (Q{solution.quality})"))
    BB.matplotlib_beachball(dc, projection=projection, ax=a2, label_stations=False,
                            extra_planes=[(solution.plane1.strike, solution.plane1.dip),
                                          (solution.plane2.strike, solution.plane2.dip)],
                            title=(f"Moment tensor, best DC  {p.strike:.0f}/{p.dip:.0f}/{p.rake:.0f}\n"
                                   f"(faint: first-motion planes)  Kagan {k:.0f}°"))
    fig.tight_layout()
    return fig
