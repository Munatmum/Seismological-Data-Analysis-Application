"""
================================================================================
 plots.py  --  Figures for the earthquake-location module
================================================================================

Interactive Plotly figures for the application and publication-quality
matplotlib figures for papers.  Every figure is a pure function of the data
objects, so the same call produces the screen version and the file that goes
into a manuscript.

Figures provided
----------------
``station_event_map``      map of stations, epicentre and 68 % error ellipse
``posterior_panels``       the classic three-panel PDF figure: map view plus
                           two orthogonal depth sections through the posterior
``depth_marginal``         marginal probability of depth, with the 68 % interval
``residual_panels``        residual against distance, azimuth and a histogram
``travel_time_curve``      observed and predicted times with the model curves
``wadati_diagram``         S-P against P time; slope gives Vp/Vs, intercept the
                           origin time -- the fastest check that picks are sane
``spectra_figure``         station displacement spectra with the fitted model
``mcmc_corner``            posterior corner plot for the Bayesian solution
``publication_map``        static matplotlib/cartopy map for a manuscript
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .datamodel import Magnitude, Origin, Pick, Station
from .geodesy import FlatEarth, destination_point, geodetic_distance_az

__all__ = [
    "station_event_map",
    "station_event_map_gmt",
    "publication_map_gmt",
    "posterior_panels",
    "depth_marginal",
    "residual_panels",
    "travel_time_curve",
    "wadati_diagram",
    "spectra_figure",
    "mcmc_corner",
    "publication_map",
    "PALETTE",
]

#: A restrained, colour-blind-safe palette used consistently across figures.
PALETTE = {
    "station": "#1f4e79",
    "station_used": "#2e7d32",
    "station_unused": "#9e9e9e",
    "event": "#c62828",
    "ellipse": "#c62828",
    "pdf": "#4527a0",
    "p_phase": "#1565c0",
    "s_phase": "#ef6c00",
    "fit": "#c62828",
    "grid": "rgba(0,0,0,0.08)",
    "axis": "#37474f",
}

_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Helvetica, Arial, sans-serif", size=13, color=PALETTE["axis"]),
    margin=dict(l=60, r=20, t=50, b=55),
    hovermode="closest",
)


# --------------------------------------------------------------------------
#  Base maps for the interactive (tiled) maps
# --------------------------------------------------------------------------
_ESRI_RELIEF = dict(
    sourcetype="raster", below="traces",
    source=["https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}"],
    sourceattribution="Shaded relief: Esri")
_OPENTOPOMAP = dict(
    sourcetype="raster", below="traces",
    source=["https://tile.opentopomap.org/{z}/{x}/{y}.png"],
    sourceattribution="Map data: © OpenStreetMap contributors, SRTM | "
                      "Map style: © OpenTopoMap (CC-BY-SA)")
_MACROSTRAT = dict(
    sourcetype="raster", below="traces", opacity=0.7,
    source=["https://tiles.macrostrat.org/carto/{z}/{x}/{y}.png"],
    sourceattribution="Geologic map: Macrostrat (CC BY 4.0)")

#: Base maps offered for the interactive maps.  Each entry is the map style
#: and the raster layers drawn beneath the data.
BASEMAPS = {
    "Topographic (OpenTopoMap: contours and hill shading)": ("white-bg", [_OPENTOPOMAP]),
    "Shaded relief (Esri)": ("white-bg", [_ESRI_RELIEF]),
    "Geology over shaded relief (Macrostrat)": ("white-bg", [_ESRI_RELIEF, _MACROSTRAT]),
    "Streets (OpenStreetMap)": ("open-street-map", []),
}
DEFAULT_BASEMAP = "Topographic (OpenTopoMap: contours and hill shading)"


def basemap_style(basemap: str):
    """Map style and raster layers for a base-map name from ``BASEMAPS``;
    any other string is passed through as a Plotly map style."""
    style, layers = BASEMAPS.get(basemap, (basemap, []))
    return style, [dict(l) for l in layers]


def _map_trace_cls():
    """Prefer the modern MapLibre traces, fall back to Mapbox on older Plotly."""
    if hasattr(go, "Scattermap"):
        return go.Scattermap, "map"
    return go.Scattermapbox, "mapbox"


# --------------------------------------------------------------------------
#  Map symbols
# --------------------------------------------------------------------------
# Seismological convention (and the convention of the printed figures this
# module also produces): stations are triangles, the epicentre is a star.
#
# Neither can be drawn as a marker on a tiled map.  MapLibre and Mapbox render
# point symbols from the *sprite sheet of the basemap style*, not from Plotly's
# own symbol set, so `marker.symbol="triangle"` is accepted by the schema and
# then silently ignored -- or drops the marker entirely -- depending on which
# basemap the analyst has chosen.  Glyphs set as text depend in the same way on
# the style's glyph endpoint and on the fonts installed on the viewer's
# machine.
#
# The symbols are therefore drawn as closed polygons in geographic coordinates,
# which every map backend renders identically and which no style can override.
# They are sized in kilometres from the span of the map, so the figure keeps
# the proportions of a published station map.
def _polygon_at(lat: float, lon: float, size_km: float,
                offsets: Sequence[Tuple[float, float]]):
    """Close a polygon given as (azimuth_deg, radius_fraction) pairs."""
    pts = [destination_point(lat, lon, az, size_km * r) for az, r in offsets]
    pts.append(pts[0])
    return [q[0] for q in pts], [q[1] for q in pts]


#: Equilateral triangle, apex up, centred on its centroid.
_TRIANGLE = [(0.0, 1.0), (120.0, 1.0), (240.0, 1.0)]

#: Five-pointed star: alternating outer and inner vertices.
_STAR = [(a, 1.0 if i % 2 == 0 else 0.382)
         for i, a in enumerate(np.arange(0.0, 360.0, 36.0))]


def _symbol_trace(Cls, lats, lons, size_km, offsets, colour, name,
                  hovertext=None, opacity=1.0, line_colour="rgba(0,0,0,0.55)",
                  line_width=1.2, showlegend=True):
    """One trace holding the same polygon repeated at every given point."""
    poly_lat: List[Any] = []
    poly_lon: List[Any] = []
    for la, lo in zip(lats, lons):
        a, b = _polygon_at(float(la), float(lo), size_km, offsets)
        poly_lat += a + [None]
        poly_lon += b + [None]
    return Cls(
        lat=poly_lat, lon=poly_lon, mode="lines",
        line=dict(width=line_width, color=line_colour),
        fill="toself", fillcolor=_rgba(colour, opacity),
        name=name, hoverinfo="skip", showlegend=showlegend,
    )


def _rgba(colour: str, alpha: float) -> str:
    c = colour.lstrip("#")
    if len(c) == 6:
        r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
        return f"rgba({r},{g},{b},{alpha:.3f})"
    return colour


# ==========================================================================
#  Map
# ==========================================================================
def station_event_map(
    stations: Dict[str, Station],
    origin: Optional[Origin] = None,
    picks: Optional[Sequence[Pick]] = None,
    show_ellipse: bool = True,
    show_rays: bool = False,
    show_rings: bool = True,
    basemap: str = DEFAULT_BASEMAP,
    height: int = 620,
    title: str = "",
) -> go.Figure:
    """Interactive map of the network and the located event.

    Stations that contributed a pick are drawn filled; the rest are hollow, so
    the geometry that actually constrained the solution is visible at a glance.
    The 68 % horizontal confidence ellipse is drawn to scale in kilometres.
    """
    Cls, kind = _map_trace_cls()
    fig = go.Figure()

    used = {p.station for p in (picks or []) if p.use}
    lat_u, lon_u, txt_u = [], [], []
    lat_n, lon_n, txt_n = [], [], []
    for code, s in sorted(stations.items()):
        if not s.has_coordinates():
            continue
        label = (f"<b>{s.network}.{s.code}</b><br>{s.latitude:.4f}, {s.longitude:.4f}"
                 f"<br>elev {s.elevation_m:.0f} m")
        if origin is not None:
            d, az, _b = geodetic_distance_az(origin.latitude, origin.longitude,
                                             s.latitude, s.longitude)
            label += f"<br>{d:.1f} km, az {az:.0f}&#176;"
        if code in used:
            lat_u.append(s.latitude); lon_u.append(s.longitude); txt_u.append(label)
        else:
            lat_n.append(s.latitude); lon_n.append(s.longitude); txt_n.append(label)

    span = _map_span(stations, origin)
    tri_km = float(np.clip(span / 60.0, 0.12, 120.0))
    star_km = float(np.clip(span / 34.0, 0.20, 210.0))

    if lat_n:
        fig.add_trace(_symbol_trace(
            Cls, lat_n, lon_n, tri_km, _TRIANGLE,
            PALETTE["station_unused"], "station (no pick)", opacity=0.55,
            line_colour="rgba(0,0,0,0.35)", line_width=1.0))
        # an invisible point at each site carries the hover text: polygons are
        # not hit-tested reliably, markers always are
        fig.add_trace(Cls(
            lat=lat_n, lon=lon_n, mode="markers",
            marker=dict(size=14, color="rgba(0,0,0,0)"),
            hovertext=txt_n, hoverinfo="text", showlegend=False,
            name="station (no pick)",
        ))
    if lat_u:
        fig.add_trace(_symbol_trace(
            Cls, lat_u, lon_u, tri_km, _TRIANGLE,
            PALETTE["station_used"], "station (used)", opacity=0.92))
        fig.add_trace(Cls(
            lat=lat_u, lon=lon_u, mode="markers+text",
            marker=dict(size=16, color="rgba(0,0,0,0)"),
            text=[t.split("<br>")[0].replace("<b>", "").replace("</b>", "").split(".")[-1]
                  for t in txt_u],
            textposition="top center", textfont=dict(size=10),
            hovertext=txt_u, hoverinfo="text", showlegend=False,
            name="station (used)",
        ))

    centre_lat = origin.latitude if origin else (np.mean(lat_u + lat_n) if (lat_u or lat_n) else 0)
    centre_lon = origin.longitude if origin else (np.mean(lon_u + lon_n) if (lon_u or lon_n) else 0)

    if origin is not None:
        if show_rays and picks:
            ray_lat, ray_lon = [], []
            for p in picks:
                s = stations.get(p.station)
                if s is None or not s.has_coordinates():
                    continue
                ray_lat += [origin.latitude, s.latitude, None]
                ray_lon += [origin.longitude, s.longitude, None]
            if ray_lat:
                fig.add_trace(Cls(lat=ray_lat, lon=ray_lon, mode="lines",
                                  line=dict(width=1, color="rgba(0,0,0,0.25)"),
                                  name="source-receiver path", hoverinfo="skip"))

        if show_rings:
            for r in _nice_rings(origin, stations):
                pts = [destination_point(origin.latitude, origin.longitude, a, r)
                       for a in np.linspace(0, 360, 121)]
                fig.add_trace(Cls(
                    lat=[q[0] for q in pts], lon=[q[1] for q in pts], mode="lines",
                    line=dict(width=1, color="rgba(0,0,0,0.18)"),
                    name=f"{r:g} km", hoverinfo="skip", showlegend=False,
                ))

        if show_ellipse and np.isfinite(origin.ellipse_major_km):
            lat_e, lon_e = _ellipse_polygon(
                origin.latitude, origin.longitude,
                origin.ellipse_major_km, origin.ellipse_minor_km,
                origin.ellipse_azimuth_deg)
            fig.add_trace(Cls(
                lat=lat_e, lon=lon_e, mode="lines",
                line=dict(width=2.5, color=PALETTE["ellipse"]),
                name="68 % confidence ellipse", hoverinfo="skip",
                fill="toself", fillcolor="rgba(198,40,40,0.12)",
            ))

        hover = (f"<b>Hypocentre</b><br>{origin.latitude:.4f}, {origin.longitude:.4f}"
                 f"<br>depth {origin.depth_km:.2f} km"
                 f"<br>origin {origin.time}"
                 f"<br>ERH {origin.erh_km:.2f} km, ERZ {origin.erz_km:.2f} km"
                 f"<br>RMS {origin.rms_s:.3f} s, gap {origin.azimuthal_gap_deg:.0f}&#176;"
                 f"<br>quality {origin.quality_code}")
        fig.add_trace(_symbol_trace(
            Cls, [origin.latitude], [origin.longitude], star_km, _STAR,
            PALETTE["event"], "epicentre", line_colour="rgba(0,0,0,0.7)",
            line_width=1.3))
        fig.add_trace(Cls(
            lat=[origin.latitude], lon=[origin.longitude], mode="markers",
            marker=dict(size=20, color="rgba(0,0,0,0)"),
            name="epicentre", hovertext=[hover], hoverinfo="text",
            showlegend=False,
        ))

    zoom = float(np.clip(9.0 - math.log2(max(span, 1.0) / 40.0), 2.0, 13.0))
    layout = dict(_LAYOUT)
    layout.update(
        height=height,
        margin=dict(l=0, r=0, t=40 if title else 0, b=0),
        title=title or None,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01,
                    bgcolor="rgba(255,255,255,0.85)", bordercolor="rgba(0,0,0,0.15)",
                    borderwidth=1),
    )
    _style, _layers = basemap_style(basemap)
    layout[kind] = dict(style=_style, layers=_layers,
                        center=dict(lat=float(centre_lat), lon=float(centre_lon)),
                        zoom=zoom)
    fig.update_layout(**layout)
    return fig


def _nice_rings(origin, stations) -> List[float]:
    dists = []
    for s in stations.values():
        if s.has_coordinates():
            d, _a, _b = geodetic_distance_az(origin.latitude, origin.longitude,
                                             s.latitude, s.longitude)
            dists.append(d)
    if not dists:
        return []
    dmax = max(dists)
    for step in (5, 10, 20, 25, 50, 100, 200, 500):
        if dmax / step <= 6:
            return [step * k for k in range(1, int(dmax / step) + 2)]
    return [500 * k for k in range(1, int(dmax / 500) + 2)]


def _ellipse_polygon(lat0, lon0, major_km, minor_km, azimuth_deg, n=181):
    t = np.linspace(0, 2 * np.pi, n)
    # semi-major along `azimuth_deg` measured clockwise from north
    a = np.radians(azimuth_deg)
    east = major_km * np.cos(t) * np.sin(a) + minor_km * np.sin(t) * np.cos(a)
    north = major_km * np.cos(t) * np.cos(a) - minor_km * np.sin(t) * np.sin(a)
    frame = FlatEarth(lat0, lon0)
    lat, lon = frame.inverse(east, north)
    return np.asarray(lat).tolist(), np.asarray(lon).tolist()


def _map_span(stations, origin) -> float:
    lats = [s.latitude for s in stations.values() if s.has_coordinates()]
    lons = [s.longitude for s in stations.values() if s.has_coordinates()]
    if origin is not None:
        lats.append(origin.latitude)
        lons.append(origin.longitude)
    if len(lats) < 2:
        return 40.0
    dlat = (max(lats) - min(lats)) * 111.2
    dlon = (max(lons) - min(lons)) * 111.2 * math.cos(math.radians(np.mean(lats)))
    return max(dlat, dlon, 5.0)


# ==========================================================================
#  Posterior panels
# ==========================================================================
def posterior_panels(
    origin: Origin,
    stations: Optional[Dict[str, Station]] = None,
    max_points: int = 6000,
    height: int = 620,
) -> Optional[go.Figure]:
    """Map view and two depth sections through the sampled posterior PDF.

    This is the figure that shows whether a solution is genuinely constrained:
    a compact, single-lobed cloud means the data determine the hypocentre,
    while a smeared or bimodal cloud is a warning that a linearised solver
    would have reported a spuriously precise answer.
    """
    diag = origin.diagnostics or {}
    post = diag.get("posterior")
    frame_origin = diag.get("frame_origin")
    if not post or frame_origin is None:
        return None
    X = np.asarray(post["xyz"], dtype=float)
    w = np.asarray(post["weight"], dtype=float)
    if X.size == 0:
        return None

    if X.shape[0] > max_points:
        idx = np.random.default_rng(0).choice(X.shape[0], max_points, replace=False,
                                              p=w / w.sum())
        X, w = X[idx], w[idx]

    frame = FlatEarth(frame_origin[0], frame_origin[1])
    ex, ey = frame.forward(origin.latitude, origin.longitude)
    ex, ey, ez = float(ex), float(ey), origin.depth_km

    fig = make_subplots(
        rows=2, cols=2,
        column_widths=[0.62, 0.38], row_heights=[0.62, 0.38],
        specs=[[{}, {}], [{}, None]],
        subplot_titles=("Map view (east-north)", "East-depth section",
                        "North-depth section"),
        horizontal_spacing=0.09, vertical_spacing=0.12,
    )

    size = 3.0 + 7.0 * (w / w.max()) ** 0.4
    common = dict(mode="markers", showlegend=False,
                  marker=dict(color=np.log10(np.maximum(w, 1e-300)),
                              colorscale="Viridis", opacity=0.55))

    fig.add_trace(go.Scatter(x=X[:, 0] - ex, y=X[:, 1] - ey,
                             marker=dict(size=size, color=np.log10(np.maximum(w, 1e-300)),
                                         colorscale="Viridis", opacity=0.55,
                                         colorbar=dict(title="log P", len=0.45, y=0.77)),
                             mode="markers", showlegend=False,
                             hovertemplate="E %{x:.2f} km<br>N %{y:.2f} km<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=X[:, 0] - ex, y=X[:, 2],
                             marker=dict(size=size, color=np.log10(np.maximum(w, 1e-300)),
                                         colorscale="Viridis", opacity=0.55),
                             mode="markers", showlegend=False,
                             hovertemplate="E %{x:.2f} km<br>z %{y:.2f} km<extra></extra>"),
                  row=1, col=2)
    fig.add_trace(go.Scatter(x=X[:, 1] - ey, y=X[:, 2],
                             marker=dict(size=size, color=np.log10(np.maximum(w, 1e-300)),
                                         colorscale="Viridis", opacity=0.55),
                             mode="markers", showlegend=False,
                             hovertemplate="N %{x:.2f} km<br>z %{y:.2f} km<extra></extra>"),
                  row=2, col=1)

    star = dict(size=14, color=PALETTE["event"], symbol="star",
                line=dict(width=1, color="white"))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=star,
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0], y=[ez], mode="markers", marker=star,
                             showlegend=False, hoverinfo="skip"), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0], y=[ez], mode="markers", marker=star,
                             showlegend=False, hoverinfo="skip"), row=2, col=1)

    if stations:
        sx, sy, names = [], [], []
        for code, s in stations.items():
            if not s.has_coordinates():
                continue
            x, y = frame.forward(s.latitude, s.longitude)
            sx.append(float(x) - ex)
            sy.append(float(y) - ey)
            names.append(code)
        fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers",
                                 marker=dict(size=9, color=PALETTE["station"],
                                             symbol="triangle-up"),
                                 text=names, hovertemplate="%{text}<extra></extra>",
                                 showlegend=False), row=1, col=1)

    fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_yaxes(autorange="reversed", title_text="depth (km)", row=1, col=2)
    fig.update_yaxes(autorange="reversed", title_text="depth (km)", row=2, col=1)
    fig.update_xaxes(title_text="east (km)", row=1, col=1)
    fig.update_yaxes(title_text="north (km)", row=1, col=1)
    fig.update_xaxes(title_text="east (km)", row=1, col=2)
    fig.update_xaxes(title_text="north (km)", row=2, col=1)
    fig.update_layout(height=height, **{k: v for k, v in _LAYOUT.items() if k != "margin"},
                      margin=dict(l=60, r=20, t=50, b=50))
    return fig


def depth_marginal(origin: Origin, height: int = 300) -> Optional[go.Figure]:
    """Marginal posterior probability of focal depth."""
    prof = (origin.diagnostics or {}).get("depth_profile")
    if not prof:
        return None
    z = np.asarray(prof["depth_km"], dtype=float)
    p = np.asarray(prof["probability"], dtype=float)
    if p.sum() <= 0:
        return None
    p = p / p.sum()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=z, y=p, mode="lines", fill="tozeroy",
                             line=dict(color=PALETTE["pdf"], width=2),
                             name="marginal PDF"))
    fig.add_vline(x=origin.depth_km, line=dict(color=PALETTE["event"], width=2))
    if np.isfinite(origin.erz_km):
        fig.add_vrect(x0=origin.depth_km - origin.erz_km,
                      x1=origin.depth_km + origin.erz_km,
                      fillcolor=PALETTE["event"], opacity=0.12, line_width=0)
    fig.update_layout(height=height, xaxis_title="depth (km)",
                      yaxis_title="probability", showlegend=False, **_LAYOUT)
    return fig


# ==========================================================================
#  Residuals
# ==========================================================================
def residual_panels(origin: Origin, height: int = 380) -> go.Figure:
    """Residual against distance and azimuth, plus a histogram.

    Structure in these panels is diagnostic: a trend with distance points at
    the velocity model, a trend with azimuth at unmodelled 3-D structure or a
    mislocation, and a skewed histogram at a systematic picking bias.
    """
    r = [x for x in origin.residuals]
    fig = make_subplots(rows=1, cols=3, subplot_titles=(
        "residual vs distance", "residual vs azimuth", "distribution"),
        horizontal_spacing=0.08)

    for phase, colour in (("P", PALETTE["p_phase"]), ("S", PALETTE["s_phase"])):
        sel = [x for x in r if x.phase.upper().startswith(phase)]
        if not sel:
            continue
        d = [x.distance_km for x in sel]
        a = [x.azimuth_deg for x in sel]
        v = [x.residual_s for x in sel]
        t = [f"{x.station} {x.phase}<br>{x.residual_s:+.3f} s" for x in sel]
        used = [x.used for x in sel]
        fig.add_trace(go.Scatter(
            x=d, y=v, mode="markers", name=phase,
            marker=dict(size=10, color=colour,
                        symbol=["circle" if u else "x" for u in used],
                        line=dict(width=1, color="white")),
            hovertext=t, hoverinfo="text"), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=a, y=v, mode="markers", name=phase, showlegend=False,
            marker=dict(size=10, color=colour,
                        symbol=["circle" if u else "x" for u in used],
                        line=dict(width=1, color="white")),
            hovertext=t, hoverinfo="text"), row=1, col=2)
        fig.add_trace(go.Histogram(x=v, name=phase, showlegend=False,
                                   marker_color=colour, opacity=0.65,
                                   nbinsx=15), row=1, col=3)

    for col in (1, 2):
        fig.add_hline(y=0.0, line=dict(color="rgba(0,0,0,0.4)", width=1), row=1, col=col)
    fig.update_xaxes(title_text="epicentral distance (km)", row=1, col=1)
    fig.update_xaxes(title_text="azimuth (deg)", row=1, col=2, range=[0, 360])
    fig.update_xaxes(title_text="residual (s)", row=1, col=3)
    fig.update_yaxes(title_text="residual (s)", row=1, col=1)
    fig.update_layout(height=height, barmode="overlay", **_LAYOUT)
    return fig


# ==========================================================================
#  Travel-time curve and Wadati diagram
# ==========================================================================
def travel_time_curve(
    origin: Origin,
    engine=None,
    reduction_velocity_kms: Optional[float] = None,
    height: int = 420,
) -> go.Figure:
    """Observed and predicted travel times against distance.

    With a reduction velocity the plot becomes the classic reduced
    travel-time section, in which the Pg and Pn branches separate visibly and a
    mis-identified phase is obvious.
    """
    fig = go.Figure()
    if not origin.residuals:
        return fig

    def reduce(t, d):
        return t - d / reduction_velocity_kms if reduction_velocity_kms else t

    ot = origin.time
    for phase, colour in (("P", PALETTE["p_phase"]), ("S", PALETTE["s_phase"])):
        sel = [x for x in origin.residuals if x.phase.upper().startswith(phase)]
        if not sel:
            continue
        d = np.array([x.distance_km for x in sel])
        t_obs = np.array([float(x.observed - ot) for x in sel])
        t_cal = np.array([float(x.predicted - ot) for x in sel])
        fig.add_trace(go.Scatter(
            x=d, y=reduce(t_obs, d), mode="markers", name=f"{phase} observed",
            marker=dict(size=10, color=colour, line=dict(width=1, color="white")),
            hovertext=[f"{x.station} {x.phase}<br>res {x.residual_s:+.3f} s" for x in sel],
            hoverinfo="text"))
        fig.add_trace(go.Scatter(
            x=d, y=reduce(t_cal, d), mode="markers", name=f"{phase} predicted",
            marker=dict(size=8, color=colour, symbol="line-ew-open",
                        line=dict(width=2, color=colour))))
        for xi, yo, yc in zip(d, reduce(t_obs, d), reduce(t_cal, d)):
            fig.add_shape(type="line", x0=xi, x1=xi, y0=yo, y1=yc,
                          line=dict(color=colour, width=1, dash="dot"))

    if engine is not None and hasattr(engine, "compute_local"):
        dmax = max(x.distance_km for x in origin.residuals) * 1.15
        dd = np.linspace(0.5, max(dmax, 5.0), 220)
        for ph, colour in (("P", PALETTE["p_phase"]), ("S", PALETTE["s_phase"])):
            try:
                res = engine.compute_local(ph, np.full_like(dd, origin.depth_km), dd, 0.0)
                fig.add_trace(go.Scatter(
                    x=dd, y=reduce(res["time"], dd), mode="lines",
                    name=f"{ph} model", line=dict(color=colour, width=1.5, dash="dash"),
                    hoverinfo="skip"))
            except Exception:
                pass

    ylab = ("reduced time  t - x/%.1f (s)" % reduction_velocity_kms
            if reduction_velocity_kms else "travel time (s)")
    fig.update_layout(height=height, xaxis_title="epicentral distance (km)",
                      yaxis_title=ylab, **_LAYOUT)
    return fig


def wadati_diagram(picks: Sequence[Pick], height: int = 400) -> Optional[go.Figure]:
    """S-P interval against P arrival time.

    A straight line through the points has slope ``Vp/Vs - 1`` and intercepts
    the P axis at the origin time.  Scatter about that line exposes bad picks
    immediately, and the fitted Vp/Vs is a genuine measurement worth quoting.
    """
    by_sta: Dict[str, Dict[str, Pick]] = {}
    for p in picks:
        if p.time is None or not p.use:
            continue
        by_sta.setdefault(p.station, {})[p.phase_type] = p
    pairs = [(k, v["P"], v["S"]) for k, v in by_sta.items() if "P" in v and "S" in v]
    if len(pairs) < 3:
        return None

    t0 = min(p.time for _k, p, _s in pairs)
    tp = np.array([float(p.time - t0) for _k, p, _s in pairs])
    ts_p = np.array([float(s.time - p.time) for _k, p, s in pairs])
    names = [k for k, _p, _s in pairs]

    A = np.vstack([tp, np.ones_like(tp)]).T
    slope, intercept = np.linalg.lstsq(A, ts_p, rcond=None)[0]
    vpvs = 1.0 + slope
    pred = A @ np.array([slope, intercept])
    resid = ts_p - pred
    rms = float(np.sqrt(np.mean(resid ** 2)))
    origin_offset = -intercept / slope if slope != 0 else float("nan")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tp, y=ts_p, mode="markers+text", text=names,
                             textposition="top center", textfont=dict(size=9),
                             marker=dict(size=11, color=PALETTE["p_phase"]),
                             name="stations",
                             hovertext=[f"{n}<br>S-P {v:.3f} s<br>residual {r:+.3f} s"
                                        for n, v, r in zip(names, ts_p, resid)],
                             hoverinfo="text"))
    xx = np.linspace(min(tp.min(), origin_offset if np.isfinite(origin_offset) else tp.min()),
                     tp.max(), 50)
    fig.add_trace(go.Scatter(x=xx, y=slope * xx + intercept, mode="lines",
                             line=dict(color=PALETTE["fit"], width=2),
                             name=f"Vp/Vs = {vpvs:.3f}"))
    fig.add_hline(y=0.0, line=dict(color="rgba(0,0,0,0.3)", width=1))
    fig.update_layout(
        height=height,
        xaxis_title=f"P arrival relative to {t0.strftime('%H:%M:%S.%f')[:-3]} (s)",
        yaxis_title="S - P interval (s)",
        title=f"Wadati diagram: Vp/Vs = {vpvs:.3f}, scatter {rms*1000:.0f} ms, "
              f"origin at {origin_offset:+.2f} s",
        **_LAYOUT)
    return fig


# ==========================================================================
#  Spectra and MCMC
# ==========================================================================
def spectra_figure(magnitude: Magnitude, height: int = 460) -> Optional[go.Figure]:
    """Station displacement spectra with the fitted omega-square model."""
    rows = [s for s in (magnitude.station_magnitudes or []) if s.get("spectrum")]
    if not rows:
        return None
    fig = go.Figure()
    for s in rows:
        sp = s["spectrum"]
        colour = PALETTE["p_phase"] if s.get("used", True) else PALETTE["station_unused"]
        fig.add_trace(go.Scatter(x=sp["freq"], y=sp["amp"], mode="markers",
                                 marker=dict(size=5, color=colour, opacity=0.55),
                                 name=f"{s['station']} data", legendgroup=s["station"],
                                 showlegend=False))
        fig.add_trace(go.Scatter(x=sp["freq"], y=sp["fit"], mode="lines",
                                 line=dict(width=2, color=colour),
                                 name=f"{s['station']}  Mw {s['value']:.2f}, "
                                      f"fc {s['fc_hz']:.2f} Hz",
                                 legendgroup=s["station"]))
    fig.update_xaxes(type="log", title_text="frequency (Hz)")
    fig.update_yaxes(type="log", title_text="displacement amplitude (m s)")
    fig.update_layout(height=height,
                      title=f"{magnitude.magnitude_type} {magnitude.value:.2f} "
                            f"&#177; {magnitude.uncertainty:.2f} "
                            f"({magnitude.station_count} stations)", **_LAYOUT)
    return fig


def mcmc_corner(result: Dict[str, Any], params: Optional[Sequence[str]] = None,
                height: int = 720) -> go.Figure:
    """Corner plot of the Bayesian posterior."""
    names = list(result["param_names"])
    flat = np.asarray(result["flat"], dtype=float)
    if params:
        idx = [names.index(p) for p in params if p in names]
    else:
        idx = list(range(min(6, len(names))))
    k = len(idx)
    fig = make_subplots(rows=k, cols=k, shared_xaxes=False, shared_yaxes=False,
                        horizontal_spacing=0.02, vertical_spacing=0.02)
    for i in range(k):
        for j in range(k):
            if j > i:
                continue
            xi, yi = flat[:, idx[j]], flat[:, idx[i]]
            if i == j:
                fig.add_trace(go.Histogram(x=xi, nbinsx=40, marker_color=PALETTE["pdf"],
                                           opacity=0.75, showlegend=False),
                              row=i + 1, col=j + 1)
            else:
                fig.add_trace(go.Histogram2d(x=xi, y=yi, nbinsx=40, nbinsy=40,
                                             colorscale="Viridis", showscale=False),
                              row=i + 1, col=j + 1)
            if i == k - 1:
                fig.update_xaxes(title_text=names[idx[j]], row=i + 1, col=j + 1)
            if j == 0:
                fig.update_yaxes(title_text=names[idx[i]], row=i + 1, col=j + 1)
    fig.update_layout(height=height, **_LAYOUT)
    return fig


# ==========================================================================
#  Publication-quality static map
# ==========================================================================
def publication_map(
    stations: Dict[str, Station],
    origin: Optional[Origin] = None,
    picks: Optional[Sequence[Pick]] = None,
    other_events: Optional[Sequence[Tuple[float, float, float]]] = None,
    filename: Optional[str] = None,
    dpi: int = 300,
    figsize: Tuple[float, float] = (7.0, 7.0),
    title: str = "",
):
    """Static map for a manuscript, drawn with matplotlib (cartopy if present).

    Returns the matplotlib figure; if ``filename`` is given the figure is also
    written, choosing the format from the extension (PDF and EPS give vector
    output suitable for journal submission).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    have_cartopy = False
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        have_cartopy = True
    except Exception:
        pass

    lats = [s.latitude for s in stations.values() if s.has_coordinates()]
    lons = [s.longitude for s in stations.values() if s.has_coordinates()]
    if origin is not None:
        lats.append(origin.latitude)
        lons.append(origin.longitude)
    if not lats:
        raise ValueError("nothing to plot")
    pad = 0.15 * max(max(lats) - min(lats), max(lons) - min(lons), 0.1)
    extent = [min(lons) - pad, max(lons) + pad, min(lats) - pad, max(lats) + pad]

    if have_cartopy:
        fig = plt.figure(figsize=figsize)
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#f5f2ec")
        ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#dbe9f6")
        ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.6)
        ax.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.4,
                       linestyle=":")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5)
        gl.top_labels = gl.right_labels = False
        transform = dict(transform=ccrs.PlateCarree())
    else:
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_xlabel("longitude (deg)")
        ax.set_ylabel("latitude (deg)")
        ax.set_aspect(1.0 / math.cos(math.radians(np.mean(lats))))
        ax.grid(alpha=0.3, linewidth=0.3)
        transform = {}

    used = {p.station for p in (picks or []) if p.use}
    for code, s in stations.items():
        if not s.has_coordinates():
            continue
        filled = code in used
        ax.plot(s.longitude, s.latitude, marker="^", markersize=8,
                markerfacecolor=("#2e7d32" if filled else "none"),
                markeredgecolor="#1f4e79", markeredgewidth=1.1,
                linestyle="none", zorder=5, **transform)
        ax.text(s.longitude, s.latitude + 0.012 * (extent[3] - extent[2]) * 5,
                code, fontsize=7, ha="center", va="bottom", zorder=6, **transform)

    if other_events:
        for (la, lo, dep) in other_events:
            ax.plot(lo, la, marker="o", markersize=3, color="0.45",
                    linestyle="none", zorder=4, **transform)

    if origin is not None:
        if np.isfinite(origin.ellipse_major_km):
            km_lat = 111.19
            km_lon = 111.19 * math.cos(math.radians(origin.latitude))
            e = Ellipse(
                (origin.longitude, origin.latitude),
                width=2 * origin.ellipse_minor_km / km_lon,
                height=2 * origin.ellipse_major_km / km_lat,
                angle=-origin.ellipse_azimuth_deg,
                facecolor="none", edgecolor="#c62828", linewidth=1.4, zorder=7,
                **transform)
            ax.add_patch(e)
        ax.plot(origin.longitude, origin.latitude, marker="*", markersize=16,
                color="#c62828", markeredgecolor="k", markeredgewidth=0.5,
                linestyle="none", zorder=8, **transform)

    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    if filename:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    return fig


# ==========================================================================
#  GMT / PyGMT maps
# ==========================================================================
# Every geographic map in the application is drawn with GMT through PyGMT
# (``utils/gmt_maps.py``).  These two wrappers turn the location module's
# data objects into the plain dictionaries the GMT layer takes.  The Plotly
# ``station_event_map`` above stays only as the fallback for a machine where
# GMT is not installed.
def _gmt_inputs(stations, origin, picks):
    used = {p.station for p in (picks or []) if p.use}
    st_rows = [dict(code=s.code, lat=float(s.latitude), lon=float(s.longitude),
                    used=code in used)
               for code, s in sorted(stations.items()) if s.has_coordinates()]
    ev = None
    if origin is not None:
        ev = dict(lat=float(origin.latitude), lon=float(origin.longitude),
                  depth_km=float(origin.depth_km),
                  ell_major_km=float(origin.ellipse_major_km),
                  ell_minor_km=float(origin.ellipse_minor_km),
                  ell_az_deg=float(origin.ellipse_azimuth_deg))
    return st_rows, ev


def station_event_map_gmt(stations: Dict[str, Station], origin: Optional[Origin] = None,
                          picks: Optional[Sequence[Pick]] = None,
                          show_rays: bool = False, show_rings: bool = True,
                          relief: bool = False, title: str = "",
                          other_events=None, fmt: str = "png", dpi: int = 200) -> bytes:
    """GMT map of stations, epicentre and 68 % ellipse; bytes in ``fmt``."""
    from utils import gmt_maps
    st_rows, ev = _gmt_inputs(stations, origin, picks)
    return gmt_maps.station_event_map(st_rows, ev, other_events=other_events,
                                      show_rays=show_rays, show_rings=show_rings,
                                      relief=relief, title=title, fmt=fmt, dpi=dpi)


def publication_map_gmt(stations: Dict[str, Station], origin: Optional[Origin] = None,
                        picks: Optional[Sequence[Pick]] = None,
                        other_events=None, title: str = "", relief: bool = True,
                        fmt: str = "pdf", dpi: int = 300) -> bytes:
    """Manuscript map drawn with GMT (vector PDF/EPS/SVG or raster PNG)."""
    return station_event_map_gmt(stations, origin, picks, show_rays=False,
                                 show_rings=False, relief=relief, title=title,
                                 other_events=other_events, fmt=fmt, dpi=dpi)
