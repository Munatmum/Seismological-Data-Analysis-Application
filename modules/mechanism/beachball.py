"""
================================================================================
 beachball.py  --  Focal-sphere projection and mechanism figures
================================================================================

Lower-hemisphere focal-sphere plots for a moment tensor or a double couple,
with the observations that constrained it drawn on top.  Both an interactive
Plotly figure (for the Streamlit pages) and a Matplotlib figure (for
publication output) are produced from exactly the same projected geometry, so
the screen and the paper cannot disagree.

Projection
----------
The default is the **equal-area** (Lambert azimuthal, "Schmidt") projection,

    r = sqrt(2) sin(theta / 2)          theta = angle from the downward vertical

normalised so that the horizontal (``theta = 90 deg``) lands on the unit
circle.  Equal-area is the right default for focal mechanisms because it does
not exaggerate the middle of the diagram, so a visual impression of "the
stations cover the focal sphere well" is not an artefact of the projection.
The **stereographic** (Wulff, ``r = tan(theta / 2)``) projection is available
because a minority of the literature and most structural-geology software uses
it, and because it is conformal.

Upgoing rays
------------
A ray that leaves the source upwards (take-off angle > 90 deg) pierces the
upper hemisphere.  It is plotted at its antipode, which is exact rather than
approximate: the radiation coefficient ``gamma . M . gamma`` is quadratic in
``gamma``, so ``F(-gamma) = F(gamma)`` for every moment tensor.  The Focal
Mechanism module marks such stations, because although the plot is exact the
take-off angle of an upgoing ray is the one most sensitive to the velocity
model.

References
----------
Aki, K. & Richards, P.G. (2002). *Quantitative Seismology*, 2nd ed.
Snoke, J.A. (2003). FOCMEC: FOCal MEChanism determinations. In *International
    Handbook of Earthquake and Engineering Seismology*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .radiation import radiation_mt
from .tensor import (
    DEG, RAD, MomentTensor, mt_from_sdr, principal_axes, slip_and_normal,
)

__all__ = [
    "EQUAL_AREA", "STEREOGRAPHIC",
    "project_direction", "project_takeoff_azimuth", "plane_traces",
    "focal_sphere_field", "beachball_polygons",
    "plotly_beachball", "matplotlib_beachball",
]

EQUAL_AREA = "equal-area"
STEREOGRAPHIC = "stereographic"


# ==========================================================================
#  Projection
# ==========================================================================
def _radius(theta_rad, projection: str):
    """Projected radius of a direction ``theta`` from the downward vertical."""
    if projection == STEREOGRAPHIC:
        return np.tan(np.clip(theta_rad, 0.0, math.pi / 2 - 1e-9) / 2.0)
    return math.sqrt(2.0) * np.sin(np.clip(theta_rad, 0.0, math.pi / 2) / 2.0)


def project_direction(v, projection: str = EQUAL_AREA):
    """Project NED direction(s) onto the lower hemisphere.

    Returns ``(x, y)`` with ``x`` east and ``y`` north, both inside the unit
    circle.  Upgoing directions are reflected through the origin first.
    """
    v = np.atleast_2d(np.asarray(v, dtype=float))
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    flip = v[:, 2] < 0.0
    v = np.where(flip[:, None], -v, v)
    theta = np.arccos(np.clip(v[:, 2], -1.0, 1.0))
    az = np.arctan2(v[:, 1], v[:, 0])
    r = _radius(theta, projection)
    x = r * np.sin(az)
    y = r * np.cos(az)
    if x.size == 1:
        return float(x[0]), float(y[0])
    return x, y


def project_takeoff_azimuth(takeoff_deg, azimuth_deg,
                            projection: str = EQUAL_AREA):
    """Project rays given by take-off angle and azimuth (degrees)."""
    i = np.atleast_1d(np.asarray(takeoff_deg, dtype=float)) * RAD
    a = np.atleast_1d(np.asarray(azimuth_deg, dtype=float)) * RAD
    v = np.stack([np.sin(i) * np.cos(a), np.sin(i) * np.sin(a), np.cos(i)], axis=-1)
    return project_direction(v, projection)


def plane_traces(strike: float, dip: float, n: int = 361,
                 projection: str = EQUAL_AREA) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Projected trace(s) of one nodal plane.

    The plane is sampled as the great circle perpendicular to its normal.  The
    trace is returned as a list of continuous segments: a plane that is not
    vertical crosses the horizontal, so half of the great circle is in the
    upper hemisphere and reappears on the other side of the diagram -- drawing
    it as one polyline would put a spurious chord across the beachball.
    """
    _, nrm = slip_and_normal(strike, dip, 0.0)
    # Two orthonormal vectors spanning the plane.
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(a, nrm))) > 0.95:
        a = np.array([1.0, 0.0, 0.0])
    u = np.cross(nrm, a)
    u /= np.linalg.norm(u)
    w = np.cross(nrm, u)

    th = np.linspace(0.0, 2 * math.pi, int(n))
    pts = np.cos(th)[:, None] * u[None, :] + np.sin(th)[:, None] * w[None, :]
    lower = pts[:, 2] >= 0.0

    def _project_one(v):
        px, py = project_direction(np.asarray(v, dtype=float)[None, :], projection)
        return float(np.atleast_1d(px)[0]), float(np.atleast_1d(py)[0])

    def _crossing(a, b):
        """Where the great circle meets the horizontal, to machine precision.

        Without this the arc stops at the last sampled point, up to half a
        sampling interval short of the circle, and a nearly vertical plane
        visibly fails to touch the rim of the beachball.
        """
        t = a[2] / (a[2] - b[2])
        v = a + t * (b - a)
        v[2] = 0.0
        nv = np.linalg.norm(v)
        return v / nv if nv > 0 else v

    segs: List[Tuple[np.ndarray, np.ndarray]] = []
    cur_x: List[float] = []
    cur_y: List[float] = []
    for k in range(len(th)):
        if lower[k]:
            if k > 0 and not lower[k - 1]:
                bx, by = _project_one(_crossing(pts[k - 1], pts[k]))
                cur_x.append(bx)
                cur_y.append(by)
            px, py = _project_one(pts[k])
            cur_x.append(px)
            cur_y.append(py)
        else:
            if cur_x:
                bx, by = _project_one(_crossing(pts[k - 1], pts[k]))
                cur_x.append(bx)
                cur_y.append(by)
                segs.append((np.asarray(cur_x), np.asarray(cur_y)))
                cur_x, cur_y = [], []
    if cur_x:
        segs.append((np.asarray(cur_x), np.asarray(cur_y)))
    # A great circle sampled from 0 to 2pi can start in the middle of a segment;
    # join the first and last if they are contiguous on the circle.
    if len(segs) > 1 and lower[0] and lower[-1]:
        first, last = segs[0], segs[-1]
        segs = [(np.concatenate([last[0], first[0]]),
                 np.concatenate([last[1], first[1]]))] + segs[1:-1]
    return segs


# ==========================================================================
#  Radiation field on the projected disc
# ==========================================================================
def focal_sphere_field(M: np.ndarray, n: int = 301,
                       projection: str = EQUAL_AREA,
                       phase: str = "P"):
    """Sample the radiation coefficient on the projected disc.

    Returns ``(xs, ys, F)`` with ``F`` masked (NaN) outside the unit circle.
    ``phase`` may be ``'P'``, ``'SV'``, ``'SH'`` or ``'S'`` (the total S
    amplitude), which lets the same machinery draw S radiation lobes for
    amplitude-ratio work, not only the familiar P beachball.
    """
    xs = np.linspace(-1.0, 1.0, int(n))
    ys = np.linspace(-1.0, 1.0, int(n))
    X, Y = np.meshgrid(xs, ys)
    R = np.hypot(X, Y)
    inside = R <= 1.0

    # Invert the projection: r -> theta, and (x, y) -> azimuth.
    with np.errstate(invalid="ignore"):
        if projection == STEREOGRAPHIC:
            theta = 2.0 * np.arctan(R)
        else:
            theta = 2.0 * np.arcsin(np.clip(R / math.sqrt(2.0), -1.0, 1.0))
    az = np.arctan2(X, Y)

    takeoff = np.degrees(theta)
    azimuth = np.degrees(az) % 360.0
    fp, fsv, fsh = radiation_mt(np.asarray(M, dtype=float), takeoff, azimuth)
    key = str(phase).upper()
    if key == "SV":
        F = fsv
    elif key == "SH":
        F = fsh
    elif key == "S":
        F = np.hypot(fsv, fsh)
    else:
        F = fp
    F = np.where(inside, F, np.nan)
    return xs, ys, F


def beachball_polygons(M: np.ndarray, n: int = 361,
                       projection: str = EQUAL_AREA) -> Dict[str, Any]:
    """Everything needed to draw a beachball, as plain arrays.

    Returns a dictionary with the two nodal-plane traces, the projected P, T
    and N axes, the sampled P radiation field and the circle itself.  Kept
    separate from any plotting library so the Streamlit figure, the Matplotlib
    figure and any future export share one geometry.
    """
    if not isinstance(M, MomentTensor) and type(M).__name__ == "MomentTensor":
        M = M.m                               # instance from before a module re-import
    mt = M if isinstance(M, MomentTensor) else MomentTensor(np.asarray(M, dtype=float))
    p1, p2 = mt.planes
    xs, ys, F = focal_sphere_field(mt.m, n=241, projection=projection)
    ax = mt.axes
    axes_xy = {}
    for name, a in ax.items():
        x, y = project_direction(np.asarray(a.vector, dtype=float), projection)
        axes_xy[name] = (float(x), float(y), float(a.value))
    circ = np.linspace(0, 2 * math.pi, 361)
    return {
        "planes": [plane_traces(p1.strike, p1.dip, n, projection),
                   plane_traces(p2.strike, p2.dip, n, projection)],
        "plane_params": [p1.to_dict(), p2.to_dict()],
        "axes": axes_xy,
        "field": (xs, ys, F),
        "circle": (np.sin(circ), np.cos(circ)),
        "decomposition": mt.decomposition.to_dict(),
        "projection": projection,
    }


# ==========================================================================
#  Figures
# ==========================================================================
#: Colours shared by the Plotly and Matplotlib renderings.  Chosen to stay
#: legible on both the light and the dark Streamlit themes and to survive being
#: printed in greyscale (the compressional fill is much darker than the
#: dilatational one).
COLOURS = {
    "compression": "#0e7490",
    "dilatation": "#ffffff",
    "line": "#0f172a",
    "up": "#0e7490",
    "down": "#ffffff",
    "edge": "#0f172a",
    "bad": "#dc2626",
    "t_axis": "#b91c1c",
    "p_axis": "#1d4ed8",
}


def plotly_beachball(M, observations: Optional[Sequence[Dict[str, Any]]] = None,
                     projection: str = EQUAL_AREA,
                     title: str = "", size: int = 460,
                     show_axes: bool = True,
                     extra_planes: Optional[Sequence[Tuple[float, float]]] = None,
                     extra_plane_opacity: float = 0.18,
                     phase: str = "P"):
    """Interactive focal sphere.

    ``observations`` is a sequence of dictionaries with at least ``takeoff``,
    ``azimuth`` and ``polarity`` (``+1``, ``-1`` or ``0``); ``station``,
    ``weight``, ``agrees`` and ``label`` are used when present.  Stations whose
    observed polarity disagrees with the plotted mechanism are ringed in red,
    which is the single most useful diagnostic on the page.

    ``extra_planes`` draws a faint trace for each ``(strike, dip)`` of an
    ensemble of acceptable solutions -- the honest way to show uncertainty in a
    focal mechanism, far better than an error bar on the strike.
    """
    import plotly.graph_objects as go

    geo = beachball_polygons(M, projection=projection)
    xs, ys, F = geo["field"]
    fig = go.Figure()

    fig.add_trace(go.Contour(
        x=xs, y=ys, z=F,
        contours=dict(start=-1e-9, end=1e-9, size=2e-9, coloring="fill",
                      showlines=False),
        colorscale=[[0.0, COLOURS["dilatation"]], [0.5, COLOURS["dilatation"]],
                    [0.5, COLOURS["compression"]], [1.0, COLOURS["compression"]]],
        showscale=False, hoverinfo="skip", zmin=-1e-9, zmax=1e-9,
        line_width=0, name=f"{phase} radiation",
    ))

    cx, cy = geo["circle"]
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", hoverinfo="skip",
                             line=dict(color=COLOURS["edge"], width=2),
                             showlegend=False))

    if extra_planes:
        for (s, d) in extra_planes:
            for sx, sy in plane_traces(s, d, 181, projection):
                fig.add_trace(go.Scatter(
                    x=sx, y=sy, mode="lines", hoverinfo="skip", showlegend=False,
                    line=dict(color=COLOURS["line"], width=1),
                    opacity=float(extra_plane_opacity)))

    for segs in geo["planes"]:
        for sx, sy in segs:
            fig.add_trace(go.Scatter(x=sx, y=sy, mode="lines", hoverinfo="skip",
                                     line=dict(color=COLOURS["line"], width=2.5),
                                     showlegend=False))

    if show_axes:
        for name, colour in (("T", COLOURS["t_axis"]), ("P", COLOURS["p_axis"])):
            x, y, val = geo["axes"][name]
            fig.add_trace(go.Scatter(
                x=[x], y=[y], mode="markers+text", text=[name],
                textposition="top center",
                marker=dict(symbol="x", size=11, color=colour,
                            line=dict(width=1, color=colour)),
                hovertemplate=f"{name} axis<extra></extra>", showlegend=False))

    if observations:
        groups = {"up": ([], [], []), "down": ([], [], []), "none": ([], [], [])}
        bad_x, bad_y = [], []
        for ob in observations:
            x, y = project_takeoff_azimuth(ob.get("takeoff", 90.0),
                                           ob.get("azimuth", 0.0), projection)
            pol = int(ob.get("polarity", 0) or 0)
            key = "up" if pol > 0 else ("down" if pol < 0 else "none")
            label = ob.get("label") or ob.get("station", "")
            groups[key][0].append(x)
            groups[key][1].append(y)
            groups[key][2].append(
                f"{label}<br>az {ob.get('azimuth', float('nan')):.0f}&deg; "
                f"toa {ob.get('takeoff', float('nan')):.0f}&deg;"
                + (f"<br>weight {ob['weight']:.2f}" if ob.get("weight") is not None else ""))
            if ob.get("agrees") is False:
                bad_x.append(x)
                bad_y.append(y)
        if bad_x:
            fig.add_trace(go.Scatter(
                x=bad_x, y=bad_y, mode="markers", name="inconsistent",
                marker=dict(symbol="circle-open", size=17,
                            line=dict(color=COLOURS["bad"], width=2.5)),
                hoverinfo="skip"))
        style = {
            "up": dict(symbol="circle", size=10, color=COLOURS["up"],
                       line=dict(color=COLOURS["edge"], width=1.2)),
            "down": dict(symbol="circle", size=10, color=COLOURS["down"],
                         line=dict(color=COLOURS["edge"], width=1.2)),
            "none": dict(symbol="diamond", size=8, color="#94a3b8",
                         line=dict(color=COLOURS["edge"], width=0.8)),
        }
        names = {"up": "compression (+)", "down": "dilatation (-)",
                 "none": "no polarity"}
        for key, (gx, gy, gt) in groups.items():
            if not gx:
                continue
            fig.add_trace(go.Scatter(x=gx, y=gy, mode="markers", name=names[key],
                                     marker=style[key], text=gt,
                                     hovertemplate="%{text}<extra></extra>"))

    for label, (x, y) in (("N", (0.0, 1.06)), ("E", (1.06, 0.0)),
                          ("S", (0.0, -1.08)), ("W", (-1.06, 0.0))):
        fig.add_annotation(x=x, y=y, text=label, showarrow=False,
                           font=dict(size=11, color="#64748b"))

    fig.update_xaxes(range=[-1.18, 1.18], visible=False,
                     scaleanchor="y", scaleratio=1.0, constrain="domain")
    fig.update_yaxes(range=[-1.18, 1.18], visible=False, constrain="domain")
    fig.update_layout(
        title=title or None, width=size, height=size,
        margin=dict(l=8, r=8, t=36 if title else 8, b=8),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, x=0, font=dict(size=10)),
        showlegend=bool(observations),
    )
    return fig


def matplotlib_beachball(M, observations: Optional[Sequence[Dict[str, Any]]] = None,
                         projection: str = EQUAL_AREA, ax=None,
                         title: str = "", label_stations: bool = True,
                         extra_planes: Optional[Sequence[Tuple[float, float]]] = None):
    """Publication figure of the same beachball (vector output, no web fonts)."""
    import matplotlib.pyplot as plt

    geo = beachball_polygons(M, projection=projection)
    xs, ys, F = geo["field"]
    if ax is None:
        _fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=200)

    ax.contourf(xs, ys, np.where(np.isnan(F), 0.0, F), levels=[0.0, 1e30],
                colors=[COLOURS["compression"]], alpha=1.0)
    circ = plt.Circle((0, 0), 1.0, fill=False, lw=1.6, color=COLOURS["edge"],
                      zorder=5)
    ax.add_patch(circ)
    ax.set_clip_path(circ)
    for coll in ax.collections:
        coll.set_clip_path(circ)

    if extra_planes:
        for (s, d) in extra_planes:
            for sx, sy in plane_traces(s, d, 181, projection):
                ax.plot(sx, sy, color=COLOURS["line"], lw=0.5, alpha=0.2, zorder=4)
    for segs in geo["planes"]:
        for sx, sy in segs:
            ax.plot(sx, sy, color=COLOURS["line"], lw=1.8, zorder=6)

    for name, colour in (("T", COLOURS["t_axis"]), ("P", COLOURS["p_axis"])):
        x, y, _v = geo["axes"][name]
        ax.plot([x], [y], marker="x", ms=7, mew=1.6, color=colour, zorder=7)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(4, 4),
                    fontsize=8, color=colour, zorder=7)

    if observations:
        for ob in observations:
            x, y = project_takeoff_azimuth(ob.get("takeoff", 90.0),
                                           ob.get("azimuth", 0.0), projection)
            pol = int(ob.get("polarity", 0) or 0)
            face = COLOURS["up"] if pol > 0 else (COLOURS["down"] if pol < 0 else "#cbd5e1")
            marker = "o" if pol != 0 else "D"
            ax.plot([x], [y], marker=marker, ms=6, mfc=face,
                    mec=COLOURS["edge"], mew=0.9, zorder=8)
            if ob.get("agrees") is False:
                ax.plot([x], [y], marker="o", ms=11, mfc="none",
                        mec=COLOURS["bad"], mew=1.4, zorder=9)
            if label_stations and ob.get("station"):
                ax.annotate(str(ob["station"]), (x, y), textcoords="offset points",
                            xytext=(5, -3), fontsize=6, color="#334155", zorder=9)

    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)
    return ax
