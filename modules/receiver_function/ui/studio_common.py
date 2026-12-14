"""
Shared plumbing for the Receiver Function Studio (``modules/receiver_function/ui/studio.py``):
settings held in widget state and mirrored to ``project.yaml``, cached loaders, and
the Plotly figures.

Settings rule: ``project.yaml`` is always read
fresh from disk before it is written, and only the keys the studio owns are changed,
so nothing another step wrote (the demo's "response removal off", its ground truth)
can be overwritten by a stale copy.
"""
from __future__ import annotations

import dataclasses
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import streamlit as st

from modules.receiver_function.core.rf_db import RFProject
from modules.receiver_function.ui import state as S

P = "rf_s_"                                   # session-state prefix for the studio

#: widget name -> (config section, key path) ; the value comes from project.yaml
_CFG_MAP = {
    "remove_response": ("preprocess", ("remove_response",)),
    "rate": ("preprocess", ("target_sampling_rate",)),
    "rotation": ("preprocess", ("rotation",)),
    "win_pre": ("preprocess", ("window_start",)),
    "win_post": ("preprocess", ("window_end",)),
    "method": ("deconvolution", ("method",)),
    "gauss_a": ("deconvolution", ("gauss_a",)),
    "water_level": ("deconvolution", ("waterlevel", "water_level")),
    "max_iterations": ("deconvolution", ("iterative", "max_iterations")),
    "nw": ("deconvolution", ("multitaper", "time_bandwidth")),
    "min_snr": ("qc", ("min_snr",)),
    "h_min": ("hk", ("h_min",)), "h_max": ("hk", ("h_max",)),
    "k_min": ("hk", ("k_min",)), "k_max": ("hk", ("k_max",)),
    "vp": ("hk", ("vp",)),
    "w1": ("hk", ("w1",)), "w2": ("hk", ("w2",)), "w3": ("hk", ("w3",)),
}
_FALLBACK = {"remove_response": True, "rate": 20.0, "rotation": "ZRT", "win_pre": -10.0,
             "win_post": 120.0, "method": "iterative", "gauss_a": 2.5, "water_level": 0.01,
             "max_iterations": 200, "nw": 2.0, "min_snr": 4.0, "h_min": 20.0,
             "h_max": 60.0, "k_min": 1.60, "k_max": 2.00, "vp": 6.3, "w1": 0.7,
             "w2": 0.2, "w3": 0.1}
BANDPASS_STEPS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.0,
                  1.5, 2.0, 3.0, 4.0, 5.0]


# ---------------------------------------------------------------------------
# Streamlit version compatibility (the app must run on 1.35 .. current)
# ---------------------------------------------------------------------------


def _accepts(fn: Any, name: str) -> bool:
    import inspect

    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# Newer releases deprecate use_container_width in favour of width="stretch".
try:
    import inspect as _inspect

    _w = _inspect.signature(st.plotly_chart).parameters.get("width")
    if _w is not None and isinstance(_w.default, str):
        _PLOTLY_WIDE = {"width": "stretch"}
    else:
        _PLOTLY_WIDE = {"use_container_width": True}
except (TypeError, ValueError):                                  # pragma: no cover
    _PLOTLY_WIDE = {"use_container_width": True}


def bordered():
    """A bordered box (Streamlit >= 1.29); a plain container on older releases."""
    try:
        return st.container(border=True)
    except TypeError:                                            # pragma: no cover
        return st.container()


def plotly(fig: Any, key: Optional[str] = None, config: Optional[Dict[str, Any]] = None,
           border: bool = True, caption: Optional[str] = None):
    """Every figure in the page is drawn in its own bordered box, with an optional caption."""
    if not border:
        return st.plotly_chart(fig, key=key, config=config or {}, **_PLOTLY_WIDE)
    with bordered():
        out = st.plotly_chart(fig, key=key, config=config or {}, **_PLOTLY_WIDE)
        if caption:
            st.caption(caption)
    return out


def metric(container: Any, label: str, value: Any, delta: Any = None, **kw: Any):
    """
    st.metric, dropping keyword arguments the installed Streamlit does not know.
    An informational sub-line (delta_arrow="off") on a Streamlit without that option
    is drawn as a caption instead, so no misleading up/down arrow appears.
    """
    plain_line = kw.get("delta_arrow") == "off" and not _accepts(st.metric, "delta_arrow")
    kw = {k: v for k, v in kw.items() if _accepts(st.metric, k)}
    if plain_line:
        kw.pop("delta_color", None)
        out = container.metric(label, value, None, **kw)
        if delta:
            container.caption(str(delta))
        return out
    return container.metric(label, value, delta, **kw)


def tabs(labels: List[str], key: str):
    """Lazy tabs where supported (only the open tab runs), plain tabs otherwise."""
    if _accepts(st.tabs, "on_change") and _accepts(st.tabs, "key"):
        return st.tabs(labels, key=key, on_change="rerun")
    return st.tabs(labels)


fragment = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None) \
    or (lambda fn: fn)


def rerun_app() -> None:
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def g(name: str, default: Any = None) -> Any:
    return st.session_state.get(P + name, default)


def load_cfg(project: RFProject) -> Dict[str, Any]:
    """Shipped defaults overlaid with the project's own file, read now."""
    import yaml

    try:
        with open(S._defaults_path(), "r", encoding="utf-8") as fh:
            defaults = dict(yaml.safe_load(fh) or {})
    except OSError:
        defaults = {}
    return S._merge(defaults, dict(project.read_config() or {}))


def _dig(cfg: Dict[str, Any], section: str, path: Tuple[str, ...]) -> Any:
    node: Any = cfg.get(section) or {}
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def init_settings(project: RFProject, force: bool = False) -> None:
    """
    Fill the widget state from project.yaml once per opened project -- and again
    whenever any setting has gone missing.  Streamlit discards the value of a widget
    that is not drawn in a run, so the settings must be re-read rather than assumed
    present.
    """
    root = str(project.root)
    keys = list(_CFG_MAP) + ["band_lo", "band_hi"]
    intact = all(st.session_state.get(P + k) is not None for k in keys)
    if not force and intact and st.session_state.get(P + "root") == root:
        return
    cfg = load_cfg(project)
    for name, (section, path) in _CFG_MAP.items():
        value = _dig(cfg, section, path)
        st.session_state[P + name] = _FALLBACK[name] if value is None else value
    band = _dig(cfg, "preprocess", ("bandpass",)) or (0.05, 2.0)
    st.session_state[P + "band_lo"] = _snap(float(band[0]))
    st.session_state[P + "band_hi"] = _snap(float(band[1]))
    for k in ("gauss_a", "rate", "win_pre", "win_post", "min_snr", "h_min", "h_max",
              "k_min", "k_max", "vp", "w1", "w2", "w3", "water_level", "nw"):
        st.session_state[P + k] = float(st.session_state[P + k])
    st.session_state[P + "max_iterations"] = int(st.session_state[P + "max_iterations"])
    st.session_state[P + "remove_response"] = bool(st.session_state[P + "remove_response"])
    if st.session_state[P + "rate"] not in (10.0, 20.0, 40.0, 50.0):
        st.session_state[P + "rate"] = 20.0
    if st.session_state[P + "rotation"] not in ("ZRT", "LQT"):
        st.session_state[P + "rotation"] = "ZRT"
    if st.session_state[P + "method"] not in ("iterative", "waterlevel", "multitaper"):
        st.session_state[P + "method"] = "iterative"
    st.session_state[P + "root"] = root


def _snap(v: float) -> float:
    return min(BANDPASS_STEPS, key=lambda s: abs(math.log(s) - math.log(max(v, 1e-4))))


def save_settings(project: RFProject) -> None:
    """Write the studio's settings into project.yaml, touching only its own keys."""
    cfg = dict(project.read_config() or {})
    for name, (section, path) in _CFG_MAP.items():
        node = cfg.setdefault(section, {})
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = g(name)
    cfg.setdefault("preprocess", {})["bandpass"] = [float(g("band_lo")), float(g("band_hi"))]
    cfg.pop("_written_at", None)
    project.write_config(cfg)


def _preprocess_from_config(cfg: Dict[str, Any]):
    """Pre-processing parameters from the ``preprocess`` section of the configuration."""
    from modules.receiver_function.core.preprocess import PreprocessParameters

    section = dict(cfg.get("preprocess", {}))
    bandpass = section.get("bandpass")
    pre_filt = section.get("pre_filt")
    return PreprocessParameters(
        remove_response=bool(section.get("remove_response", True)),
        output_units=str(section.get("output_units", "VEL")),
        water_level=section.get("water_level", 60.0),
        pre_filt=tuple(pre_filt) if pre_filt else (0.01, 0.02, 8.0, 10.0),
        detrend_type=str(section.get("detrend_type", "linear")),
        taper_fraction=float(section.get("taper_fraction", 0.05)),
        target_sampling_rate=float(section.get("target_sampling_rate", 20.0)),
        bandpass=tuple(bandpass) if bandpass else None,
        corners=int(section.get("corners", 2)),
        zerophase=bool(section.get("zerophase", True)),
        rotation=str(section.get("rotation", "ZRT")),
        surface_vp=float(section.get("surface_vp", 6.0)),
        velocity_model=str(section.get("velocity_model", "iasp91")),
        window_start=float(section.get("window_start", -10.0)),
        window_end=float(section.get("window_end", 120.0)),
    )


def _thresholds_from_config(cfg: Dict[str, Any]):
    """Quality-control thresholds from the ``qc`` section of the configuration."""
    from modules.receiver_function.core.qc import QCThresholds

    section = dict(cfg.get("qc", {}))
    ranges = section.get("baz_ranges")
    return QCThresholds(
        min_snr=float(section.get("min_snr", 4.0)),
        snr_metric=str(section.get("snr_metric", "peak")),
        snr_noise_seconds=float(section.get("snr_noise_seconds", 20.0)),
        snr_signal_seconds=float(section.get("snr_signal_seconds", 10.0)),
        require_three_components=bool(section.get("require_three_components", True)),
        amplitude_mad_limit=float(section.get("amplitude_mad_limit", 4.0)),
        min_variance_reduction=float(section.get("min_variance_reduction", 60.0)),
        max_rms_ratio=float(section.get("max_rms_ratio", 0.8)),
        max_peak_offset_s=float(section.get("max_peak_offset_s", 0.5)),
        min_peak_dominance=float(section.get("min_peak_dominance", 3.0)),
        peak_dominance_margin=float(section.get("peak_dominance_margin", 1.3)),
        min_xcorr_with_stack=float(section.get("min_xcorr_with_stack", 0.4)),
        min_magnitude=float(section.get("min_magnitude", 5.5)),
        baz_ranges=tuple(tuple(r) for r in ranges) if ranges else None,
    )


def preprocess_params(project: RFProject, rotation: Optional[str] = None):
    base = _preprocess_from_config(load_cfg(project))
    lo, hi = g("band_lo"), g("band_hi")
    return dataclasses.replace(
        base, remove_response=bool(g("remove_response")),
        target_sampling_rate=float(g("rate")), bandpass=(float(lo), float(hi)),
        rotation=rotation or g("rotation"), window_start=float(g("win_pre")),
        window_end=float(g("win_post")))


def deconv_params():
    from modules.receiver_function.core.batch import DeconvolutionParameters

    return DeconvolutionParameters(
        method=g("method"), gauss_a=float(g("gauss_a")),
        water_level=float(g("water_level")), max_iterations=int(g("max_iterations")),
        time_bandwidth=float(g("nw")))


def qc_thresholds(project: RFProject):
    return dataclasses.replace(_thresholds_from_config(load_cfg(project)),
                               min_snr=float(g("min_snr")))


def hk_params(**over):
    from modules.receiver_function.core.hk import HKParameters

    kw = dict(h_min=float(g("h_min")), h_max=float(g("h_max")), h_step=0.25,
              k_min=float(g("k_min")), k_max=float(g("k_max")), k_step=0.005,
              vp=float(g("vp")), w1=float(g("w1")), w2=float(g("w2")), w3=float(g("w3")))
    kw.update(over)
    return HKParameters(**kw)


# ---------------------------------------------------------------------------
# Cached loaders (keyed on the catalogue fingerprint, so any write invalidates them)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False, max_entries=1024)
def prepared(token: Tuple[Any, ...], trace_id: int, params_json: str,
             baz_offset: float, inv_token: Tuple[Tuple[str, int], ...]) -> Dict[str, Any]:
    """One record conditioned exactly as the deconvolution will see it."""
    from obspy import UTCDateTime, read

    from modules.receiver_function.core.preprocess import PreprocessParameters, prepare_record

    project = RFProject(token[0])
    rows = [r for r in project.list_traces() if int(r["id"]) == int(trace_id)]
    if not rows:
        raise ValueError(f"record {trace_id} is no longer in the project")
    row = rows[0]
    params = PreprocessParameters(**json.loads(params_json)).validate()
    inventory = S.load_inventory(inv_token)
    if params.remove_response and inventory is None:
        raise ValueError("response removal is on but the project holds no StationXML -- "
                         "switch it off in the sidebar for synthetic or already corrected "
                         "data, or fetch metadata (Fetch via FDSN / upload StationXML)")
    if row.get("baz") is None:
        raise ValueError("this record has no back-azimuth, so it cannot be rotated")
    dist = row.get("distance_deg")
    if dist is None:
        if row.get("rayp") is None:
            raise ValueError("this record has neither distance nor ray parameter")
        dist = float(np.interp(float(row["rayp"]), [0.035, 0.044, 0.0618, 0.079],
                               [95.0, 85.0, 67.0, 32.0]))
    rec = prepare_record(stream=read(row["path"]), origin_time=UTCDateTime(row["origin_time"]),
                         distance_deg=float(dist), depth_km=float(row.get("depth_km") or 0.0),
                         baz=(float(row["baz"]) + float(baz_offset)) % 360.0,
                         params=params, inventory=inventory)
    return {"components": {k: np.asarray(v, float) for k, v in rec.components.items()},
            "time": np.asarray(rec.time, float), "dt": float(rec.dt),
            "arrival_index": int(rec.arrival_index), "baz": float(rec.baz),
            "rayp": float(rec.rayp), "distance_deg": float(rec.distance_deg),
            "parent": rec.parent, "daughter": rec.daughter, "notes": list(rec.notes)}


@st.cache_data(show_spinner=False, max_entries=20000)
def _rf_payload(path: str, mtime_ns: int) -> Tuple[np.ndarray, np.ndarray]:
    """One RF file's samples, cached on (path, modification time)."""
    from modules.receiver_function.core.batch import read_rf_file

    payload = read_rf_file(path)
    return np.asarray(payload["rf"], float), np.asarray(payload["time"], float)


def station_rfs(token: Tuple[Any, ...], network: str, station: str, method: str,
                gauss_a: float) -> List[Dict[str, Any]]:
    """
    Every radial RF of one station for one method / Gaussian width, with its data.

    Not cached as a whole: accept/reject state is read fresh (two SQL queries), while
    the samples come from a per-file cache -- so a trace decision costs milliseconds
    instead of re-reading every file.
    """
    import os

    from modules.receiver_function.core.rf_db import connect

    project = RFProject(token[0])
    traces = {int(t["id"]): t for t in project.list_traces(network=network, station=station)}
    rows = project.list_rfs(network=network, station=station, method=method,
                            gauss_a=float(gauss_a))
    rows = [r for r in rows if str(r.get("component")) in ("R", "Q")]
    last_reason: Dict[int, Tuple[str, str]] = {}
    if rows:
        with connect(project.paths.catalog) as conn:
            for d in conn.execute("SELECT rf_id, reason, actor FROM decisions ORDER BY id"):
                last_reason[int(d["rf_id"])] = (str(d["reason"] or ""), str(d["actor"] or ""))
    out = []
    for r in rows:
        try:
            data, time_axis = _rf_payload(r["path"], os.stat(r["path"]).st_mtime_ns)
        except (OSError, ValueError):
            continue
        tr = traces.get(int(r["trace_id"]), {})
        reason, actor = last_reason.get(int(r["id"]), ("", ""))
        out.append({**dict(r), "rf": data, "t": time_axis,
                    "distance_deg": tr.get("distance_deg"),
                    "trace_status": tr.get("status"),
                    "reason": reason, "actor": actor})
    return out


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def azimuthal_gap(baz: Sequence[float]) -> Tuple[float, float]:
    """(largest gap in degrees, its centre azimuth)."""
    b = np.sort(np.mod(np.asarray(baz, float), 360.0))
    if b.size == 0:
        return 360.0, 0.0
    if b.size == 1:
        return 360.0, (b[0] + 180.0) % 360.0
    diffs = np.diff(np.r_[b, b[0] + 360.0])
    i = int(np.argmax(diffs))
    return float(diffs[i]), float((b[i] + diffs[i] / 2.0) % 360.0)


def _small_circle(lat0: float, lon0: float, radius_deg: float, n: int = 181):
    lat1, lon1, d = map(math.radians, (lat0, lon0, radius_deg))
    lats, lons = [], []
    for az in np.linspace(0, 2 * math.pi, n):
        lat = math.asin(math.sin(lat1) * math.cos(d) + math.cos(lat1) * math.sin(d) * math.cos(az))
        lon = lon1 + math.atan2(math.sin(az) * math.sin(d) * math.cos(lat1),
                                math.cos(d) - math.sin(lat1) * math.sin(lat))
        lats.append(math.degrees(lat))
        lons.append((math.degrees(lon) + 540.0) % 360.0 - 180.0)
    return lats, lons


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

POS, NEG, MUTED = "#d62728", "#1f77b4", "rgba(128,128,128,0.55)"
#: Panel tint for the coverage figures: a light steel blue that reads on both the light
#: and the dark theme (the figures sit in bordered boxes).
PANEL_BG = "rgba(70,130,180,0.10)"
OCEAN = "rgba(70,130,180,0.22)"
LAND = "rgba(150,150,150,0.55)"


def coverage_map(slat: float, slon: float, code: str, ev: List[Dict[str, Any]]):
    """Azimuthal-equidistant map centred on the station: rings are true distance."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for r, dash in ((30, "dot"), (90, "dot")):
        la, lo = _small_circle(slat, slon, r)
        fig.add_trace(go.Scattergeo(lat=la, lon=lo, mode="lines", hoverinfo="skip",
                                    line=dict(color=MUTED, width=1, dash=dash),
                                    showlegend=False))
    lat_l: List[Optional[float]] = []
    lon_l: List[Optional[float]] = []
    for e in ev:
        if e.get("include", True) and e.get("lat") is not None:
            lat_l += [slat, e["lat"], None]
            lon_l += [slon, e["lon"], None]
    if lat_l:
        fig.add_trace(go.Scattergeo(lat=lat_l, lon=lon_l, mode="lines", hoverinfo="skip",
                                    line=dict(color="rgba(128,128,128,0.25)", width=0.8),
                                    showlegend=False))
    for incl, name in ((True, "included"), (False, "excluded")):
        sub = [e for e in ev if bool(e.get("include", True)) == incl and e.get("lat") is not None]
        if not sub:
            continue
        mags = np.array([e.get("mag") or 5.5 for e in sub], float)
        fig.add_trace(go.Scattergeo(
            lat=[e["lat"] for e in sub], lon=[e["lon"] for e in sub], mode="markers",
            name=name,
            marker=dict(size=4 + 3.2 * (mags - mags.min() + 0.5) if incl else 6,
                        color=mags if incl else MUTED, colorscale="YlOrRd",
                        cmin=5.5, cmax=8.0, line=dict(width=0.4, color="rgba(0,0,0,0.5)"),
                        # colour bar INSIDE the frame: outside it would take width from
                        # the globe and the disc would be clipped left and right
                        colorbar=dict(title="M", thickness=8, len=0.45, x=0.99,
                                      xanchor="right", y=0.5, outlinewidth=0)
                        if incl else None,
                        opacity=0.9 if incl else 0.6),
            text=[f"{e.get('label', '')}<br>M{e.get('mag')}  Δ {e.get('dist', 0):.1f}°  "
                  f"BAZ {e.get('baz', 0):.0f}°" for e in sub],
            hoverinfo="text"))
    fig.add_trace(go.Scattergeo(lat=[slat], lon=[slon], mode="markers+text", text=[code],
                                textposition="top center", name="station",
                                marker=dict(symbol="star", size=16, color=POS,
                                            line=dict(width=1, color="white"))))
    fig.update_geos(projection_type="azimuthal equidistant",
                    projection_rotation=dict(lon=slon, lat=slat),
                    # Plotly fits the globe to the frame HEIGHT; at 0.8 the whole disc
                    # (out to the antipode) also fits the narrower column widths
                    projection_scale=0.8,
                    showland=True, landcolor=LAND, showocean=True, oceancolor=OCEAN,
                    showcoastlines=True, coastlinecolor="rgba(110,110,110,0.8)",
                    showcountries=False, showframe=False, bgcolor="rgba(0,0,0,0)")
    fig.update_layout(height=470, margin=dict(l=8, r=8, t=40, b=8),
                      paper_bgcolor=PANEL_BG, plot_bgcolor=PANEL_BG,
                      title=dict(text="Event distribution (azimuthal equidistant; "
                                      "rings at 30° and 90°)", x=0.02, font=dict(size=13)),
                      legend=dict(orientation="h", y=-0.02, bgcolor="rgba(0,0,0,0)"))
    return fig


def stations_map(stations: List[Dict[str, Any]], chosen: Optional[str] = None):
    """The stations matched by a wildcard query, zoomed to them; the chosen one starred."""
    import plotly.graph_objects as go

    codes = [f"{x['net']}.{x['sta']}" for x in stations]
    fig = go.Figure(go.Scattergeo(
        lat=[x["lat"] for x in stations], lon=[x["lon"] for x in stations],
        mode="markers+text", text=[x["sta"] for x in stations], textposition="top center",
        marker=dict(symbol="triangle-down", size=13, color=NEG,
                    line=dict(width=1, color="white")),
        hovertext=[f"{c}<br>{x['site']}<br>{x['start']} → {x['end']}"
                   for c, x in zip(codes, stations)], hoverinfo="text", showlegend=False))
    if chosen in codes:
        x = stations[codes.index(chosen)]
        fig.add_trace(go.Scattergeo(lat=[x["lat"]], lon=[x["lon"]], mode="markers",
                                    marker=dict(symbol="star", size=20, color=POS,
                                                line=dict(width=1, color="white")),
                                    hoverinfo="skip", showlegend=False))
    lats = [x["lat"] for x in stations]
    lons = [x["lon"] for x in stations]
    pad = max(5.0, 0.4 * max(max(lats) - min(lats), max(lons) - min(lons)))
    fig.update_geos(projection_type="mercator", showland=True, landcolor=LAND,
                    showocean=True, oceancolor=OCEAN, showcountries=True,
                    countrycolor="rgba(110,110,110,0.6)", showcoastlines=True,
                    coastlinecolor="rgba(110,110,110,0.8)", bgcolor="rgba(0,0,0,0)",
                    showframe=False, lataxis_range=[min(lats) - pad, max(lats) + pad],
                    lonaxis_range=[min(lons) - pad, max(lons) + pad])
    fig.update_layout(height=420, margin=dict(l=8, r=8, t=40, b=8), paper_bgcolor=PANEL_BG,
                      title=dict(text="Matched stations (★ = station being processed)",
                                 x=0.02, font=dict(size=13)))
    return fig


def baz_polar(ev: List[Dict[str, Any]]):
    """Back-azimuth (angle, north up, clockwise) against distance (radius)."""
    import plotly.graph_objects as go

    inc = [e for e in ev if e.get("include", True) and e.get("baz") is not None]
    exc = [e for e in ev if not e.get("include", True) and e.get("baz") is not None]
    fig = go.Figure()
    gap, centre = azimuthal_gap([e["baz"] for e in inc])
    if inc and gap > 60:
        fig.add_trace(go.Barpolar(r=[100], theta=[centre], width=[gap], hoverinfo="text",
                                  text=[f"largest gap {gap:.0f}°"], name="gap",
                                  marker=dict(color="rgba(255,165,0,0.15)",
                                              line=dict(width=0))))
    if exc:
        fig.add_trace(go.Scatterpolar(theta=[e["baz"] for e in exc],
                                      r=[e.get("dist") or 60 for e in exc], mode="markers",
                                      name="excluded", marker=dict(color=MUTED, size=6,
                                                                   symbol="x")))
    if inc:
        fig.add_trace(go.Scatterpolar(
            theta=[e["baz"] for e in inc], r=[e.get("dist") or 60 for e in inc],
            mode="markers", name="included",
            marker=dict(size=8, color=[e.get("mag") or 6 for e in inc], colorscale="YlOrRd",
                        cmin=5.5, cmax=8.0, line=dict(width=0.5, color="rgba(0,0,0,0.5)")),
            text=[e.get("label", "") for e in inc],
            hovertemplate="%{text}<br>BAZ %{theta:.0f}°  Δ %{r:.1f}°<extra></extra>"))
    fig.update_layout(
        height=470, margin=dict(l=40, r=40, t=60, b=30), showlegend=False,
        paper_bgcolor=PANEL_BG,
        title=dict(text="Back-azimuth coverage (radius = epicentral distance)", x=0.02,
                   font=dict(size=13)),
        polar=dict(bgcolor=PANEL_BG,
                   angularaxis=dict(direction="clockwise", rotation=90, dtick=45,
                                    gridcolor="rgba(128,128,128,0.35)",
                                    linecolor="rgba(128,128,128,0.6)"),
                   radialaxis=dict(range=[0, 100], tickvals=[30, 60, 90],
                                   ticksuffix="°", angle=90,
                                   gridcolor="rgba(128,128,128,0.35)",
                                   linecolor="rgba(128,128,128,0.6)")))
    return fig, gap


def components_figure(raw: Optional[Dict[str, Any]], rot: Optional[Dict[str, Any]],
                      show_rotated: bool):
    """Raw Z/N/E (left) and rotated Z/R/T or L/Q/T (right), time relative to P."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    left = [c for c in ("Z", "N", "E") if raw and c in raw["components"]]
    right = ([c for c in ("Z", "R", "T", "L", "Q") if rot and c in rot["components"]]
             if show_rotated else [])
    ncol = 2 if right else 1
    nrow = max(len(left), len(right), 1)
    titles = []
    for i in range(nrow):
        titles.append("Raw geographic (Z, N, E)" if i == 0 else "")
        if ncol == 2:
            titles.append("Rotated" if i == 0 else "")
    fig = make_subplots(rows=nrow, cols=ncol, shared_xaxes=True, vertical_spacing=0.04,
                        horizontal_spacing=0.06, subplot_titles=titles)
    colours = {"Z": "#4c78a8", "N": "#72b7b2", "E": "#54a24b", "R": "#17becf",
               "T": "#f58518", "L": "#4c78a8", "Q": "#17becf"}

    def _add(rec, comps, col):
        t = rec["time"]
        scale = max(float(np.max(np.abs(rec["components"][c]))) for c in comps) or 1.0
        for i, c in enumerate(comps, start=1):
            fig.add_trace(go.Scattergl(x=t, y=rec["components"][c] / scale, mode="lines",
                                       line=dict(width=1, color=colours.get(c, "#888")),
                                       name=c, showlegend=False,
                                       hovertemplate=f"{c} %{{x:.2f}} s<extra></extra>"),
                          row=i, col=col)
            fig.update_yaxes(title_text=c, row=i, col=col, showticklabels=False,
                             range=[-1.05, 1.05], zeroline=False)
            fig.add_vline(x=0.0, line=dict(color=MUTED, dash="dash", width=1), row=i, col=col)

    if left:
        _add(raw, left, 1)
    if right:
        _add(rot, right, 2)
    fig.update_xaxes(title_text="time relative to predicted P (s)", row=nrow)
    fig.update_layout(height=170 * nrow + 60, margin=dict(l=40, r=10, t=40, b=40))
    return fig


def bin_by_baz(rfs: List[Dict[str, Any]], width: float = 10.0) -> List[Dict[str, Any]]:
    """
    Linear stacks of the ACCEPTED receiver functions in back-azimuth bins.

    Stacking a few events that sample the same direction averages out noise, so the
    conversions stand out; it is the standard way to look at a station's azimuthal
    behaviour (dipping Moho, anisotropy) without hundreds of overlapping traces.
    """
    acc = [r for r in rfs if r["accepted"] and r.get("baz") is not None]
    if not acc:
        return []
    t = acc[0]["t"]
    out = []
    for lo in np.arange(0.0, 360.0, width):
        sel = [r for r in acc if lo <= (r["baz"] % 360.0) < lo + width]
        if not sel:
            continue
        mat = np.vstack([np.interp(t, r["t"], r["rf"], left=0, right=0) for r in sel])
        out.append({"baz": lo + width / 2.0, "rf": mat.mean(axis=0), "t": t,
                    "accepted": True, "n": len(sel),
                    "event_code": f"{lo:.0f}–{lo + width:.0f}° (n={len(sel)})",
                    "label": f"{lo + width / 2.0:.0f}° · {len(sel)}"})
    return out


def _digest(h, obj) -> None:
    """Feed ``obj`` (arrays, mappings, sequences, scalars) into the hash ``h``."""
    if isinstance(obj, np.ndarray):
        h.update(str((obj.dtype.str, obj.shape)).encode())
        h.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            h.update(str(k).encode())
            _digest(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        h.update(f"[{len(obj)}".encode())
        for x in obj:
            _digest(h, x)
    else:
        h.update(repr(obj).encode())


def cached_figure(slot: str, build, *args, **kwargs):
    """``build(*args, **kwargs)``, rebuilt only when its inputs change.

    The last figure of each ``slot`` is kept in the session with a hash of every input,
    so a rerun that leaves the inputs unchanged reuses the figure."""
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    _digest(h, (getattr(build, "__name__", str(build)), args, kwargs))
    key = h.hexdigest()
    store = st.session_state.setdefault("_rf_figure_cache", {})
    hit = store.get(slot)
    if hit is not None and hit[0] == key:
        return hit[1]
    fig = build(*args, **kwargs)
    store[slot] = (key, fig)
    return fig


def gather_figure(rfs: List[Dict[str, Any]], sort_by: str = "baz", tmax: float = 25.0,
                  mode: str = "Wiggles", show_rejected: bool = True, scale: float = 1.0,
                  title: str = "Radial receiver functions", per_trace: bool = True,
                  tmin: float = -5.0, ylabel: Optional[str] = None,
                  top: Optional[Tuple[np.ndarray, np.ndarray, int]] = None):
    """RF gather with the linear stack of accepted traces on top (or ``top``)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    use = [r for r in rfs if show_rejected or r["accepted"]]
    key = {"baz": lambda r: r.get("baz") or 0.0,
           "distance": lambda r: r.get("distance_deg") or 0.0,
           "ray parameter": lambda r: r.get("rayp") or 0.0}[sort_by]
    use = sorted(use, key=key)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.18, 0.82],
                        vertical_spacing=0.03)
    if not use:
        return fig
    t = use[0]["t"]
    mat = np.vstack([np.interp(t, r["t"], r["rf"], left=0, right=0) for r in use])
    keep = (t >= tmin) & (t <= tmax)
    t, mat = t[keep], mat[:, keep]
    acc = np.array([bool(r["accepted"]) for r in use])
    norm = float(np.max(np.abs(mat[acc]))) if acc.any() else float(np.max(np.abs(mat))) or 1.0
    labels = [r.get("label") or (f"{key(r):.1f}" if sort_by != "ray parameter"
                                 else f"{key(r):.4f}") for r in use]
    if per_trace:                              # each trace scaled to its own maximum
        peaks = np.max(np.abs(mat), axis=1)
        peaks[peaks == 0] = 1.0
        mat = mat / peaks[:, None]
        norm = 1.0

    if top is not None:                        # stack supplied by the caller
        stack = np.interp(t, top[0], top[1], left=0, right=0)
        if per_trace:
            stack = stack / (float(np.max(np.abs(stack))) or 1.0)
        n_top = int(top[2])
        fig.add_trace(go.Scatter(x=t, y=stack, mode="lines", line=dict(color=POS, width=1.6),
                                 showlegend=False,
                                 hovertemplate="stack %{x:.2f} s<extra></extra>"), row=1, col=1)
        fig.update_yaxes(title_text=f"stack<br>n={n_top}", row=1, col=1,
                         showticklabels=False)
    elif acc.any():
        stack = mat[acc].mean(axis=0)
        fig.add_trace(go.Scatter(x=t, y=stack, mode="lines", line=dict(color=POS, width=1.6),
                                 name=f"stack (n={int(acc.sum())})", showlegend=False,
                                 hovertemplate="stack %{x:.2f} s<extra></extra>"), row=1, col=1)
        fig.update_yaxes(title_text=f"stack<br>n={int(acc.sum())}", row=1, col=1,
                         showticklabels=False)

    if mode == "Image":
        fig.add_trace(go.Heatmap(z=mat / norm, x=t, y=list(range(len(use))), zmid=0,
                                 zmin=-0.6 / max(scale, 0.1), zmax=0.6 / max(scale, 0.1), colorscale="RdBu_r",
                                 colorbar=dict(title="amp", thickness=10, len=0.7, y=0.4),
                                 customdata=np.array([[r.get("event_code", "")] * len(t)
                                                      for r in use]),
                                 hovertemplate="%{customdata}<br>%{x:.2f} s<extra></extra>"),
                      row=2, col=1)
    else:
        gain = 0.9 * scale
        px, py, nx, ny, lx, ly, rx, ry = [], [], [], [], [], [], [], []
        for i, (row, tr) in enumerate(zip(use, mat)):
            a = tr / norm * gain
            if row["accepted"]:
                ap = np.clip(a, 0, None)
                an = np.clip(a, None, 0)
                px += list(t) + list(t[::-1]) + [None]
                py += list(i + ap) + [i] * len(t) + [None]
                nx += list(t) + list(t[::-1]) + [None]
                ny += list(i + an) + [i] * len(t) + [None]
                lx += list(t) + [None]
                ly += list(i + a) + [None]
            else:
                rx += list(t) + [None]
                ry += list(i + a) + [None]
        for xs, ys, col in ((px, py, "rgba(214,39,40,0.75)"), (nx, ny, "rgba(31,119,180,0.75)")):
            if xs:
                fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", mode="none",
                                         fillcolor=col, hoverinfo="skip", showlegend=False),
                              row=2, col=1)
        if lx:
            fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", hoverinfo="skip",
                                     line=dict(color="rgba(80,80,80,0.9)", width=0.6),
                                     showlegend=False), row=2, col=1)
        if rx:
            fig.add_trace(go.Scatter(x=rx, y=ry, mode="lines", hoverinfo="skip",
                                     line=dict(color=MUTED, width=0.8, dash="dot"),
                                     name="rejected", showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=[t[0]] * len(use), y=list(range(len(use))), mode="markers",
            marker=dict(size=1, color="rgba(0,0,0,0)"), showlegend=False,
            text=[f"{r.get('event_code', '')}  BAZ {r.get('baz', 0):.0f}°  "
                  f"{'accepted' if r['accepted'] else 'rejected'}" for r in use],
            hovertemplate="%{text}<extra></extra>"), row=2, col=1)
    step = max(1, len(use) // 12)
    fig.update_yaxes(tickvals=list(range(0, len(use), step)), ticktext=labels[::step],
                     title_text=ylabel or {"baz": "back-azimuth (°)",
                                           "distance": "distance (°)",
                                           "ray parameter": "p (s/km)"}[sort_by],
                     range=[-1, len(use)], row=2, col=1)
    fig.add_vline(x=0.0, line=dict(color=MUTED, dash="dash", width=1))
    fig.update_xaxes(title_text="time after P (s)", row=2, col=1, range=[float(t[0]), tmax])
    row_px = max(14.0, min(34.0, 900.0 / max(len(use), 1)))
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=14)),
                      height=int(min(1500, 280 + row_px * len(use))),
                      margin=dict(l=70, r=10, t=40, b=40))
    return fig


def thumb_figure(row: Dict[str, Any], tmax: float = 25.0):
    import plotly.graph_objects as go

    t, a = row["t"], row["rf"]
    k = (t >= -5.0) & (t <= tmax)
    t, a = t[k], a[k]
    a = a / (float(np.max(np.abs(a))) or 1.0)
    fig = go.Figure()
    if row["accepted"]:
        fig.add_trace(go.Scatter(x=t, y=np.clip(a, 0, None), mode="none", fill="tozeroy",
                                 fillcolor="rgba(214,39,40,0.55)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=t, y=np.clip(a, None, 0), mode="none", fill="tozeroy",
                                 fillcolor="rgba(31,119,180,0.55)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t, y=a, mode="lines",
                             line=dict(color="rgba(70,70,70,0.9)" if row["accepted"]
                                       else MUTED, width=1.0),
                             hovertemplate="%{x:.2f} s<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=MUTED, dash="dash", width=1))
    fig.update_layout(height=130, margin=dict(l=4, r=4, t=4, b=18), showlegend=False)
    fig.update_yaxes(visible=False, range=[-1.1, 1.1])
    fig.update_xaxes(tickfont=dict(size=9))
    return fig


def hk_figure(h_axis, k_axis, stack, h_best, k_best, ci=None, title=""):
    import plotly.graph_objects as go

    z = stack / (float(np.max(stack)) or 1.0)
    fig = go.Figure(go.Contour(
        z=z, x=k_axis, y=h_axis, colorscale="RdYlBu_r", zmax=1.0,
        zmin=max(-1.0, float(z.min())), ncontours=24, line=dict(width=0.4),
        colorbar=dict(title="norm.<br>stack", thickness=10),
        hovertemplate="κ %{x:.3f}<br>H %{y:.2f} km<br>s %{z:.2f}<extra></extra>"))
    if ci is not None and all(np.isfinite(v) for v in (*ci[0], *ci[1])):
        (h_lo, h_hi), (k_lo, k_hi) = ci
        fig.add_shape(type="rect", x0=k_lo, x1=k_hi, y0=h_lo, y1=h_hi,
                      line=dict(color="white", width=1.5, dash="dash"))
    fig.add_trace(go.Scatter(x=[k_best], y=[h_best], mode="markers",
                             marker=dict(symbol="x-thin", size=18, color="white",
                                         line=dict(width=3, color="white")),
                             hovertemplate="best: κ %{x:.3f}, H %{y:.2f} km<extra></extra>"))
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=14)), height=480,
                      margin=dict(l=50, r=10, t=40, b=40), showlegend=False,
                      xaxis_title="Vp/Vs (κ)", yaxis_title="Moho depth H (km)")
    return fig


def moveout_figure(rfs: List[Dict[str, Any]], h: float, k: float, vp: float,
                   tmax: float = 25.0, n_bins: int = 16):
    """
    Accepted RFs stacked in ray-parameter bins (equal numbers of RFs per bin), with the
    Ps / PpPs / PsPs times predicted by (H, kappa) drawn on.  Hundreds of single traces
    are unreadable at this size; bins keep the moveout of each phase visible.
    """
    import plotly.graph_objects as go

    from modules.receiver_function.core.hk import predicted_times

    use = sorted([r for r in rfs if r["accepted"] and r.get("rayp")], key=lambda r: r["rayp"])
    fig = go.Figure()
    if not use:
        return fig
    t = use[0]["t"]
    keep = (t >= -5.0) & (t <= tmax)
    tk = t[keep]
    groups = [g for g in np.array_split(np.arange(len(use)), min(n_bins, len(use))) if len(g)]
    px, py, nx, ny, lx, ly, p_mean, labels = [], [], [], [], [], [], [], []
    for i, idx in enumerate(groups):
        mat = np.vstack([np.interp(t, use[j]["t"], use[j]["rf"], left=0, right=0)[keep]
                         for j in idx])
        a = mat.mean(axis=0)
        a = a / (float(np.max(np.abs(a))) or 1.0) * 0.9
        px += list(tk) + list(tk[::-1]) + [None]
        py += list(i + np.clip(a, 0, None)) + [i] * len(tk) + [None]
        nx += list(tk) + list(tk[::-1]) + [None]
        ny += list(i + np.clip(a, None, 0)) + [i] * len(tk) + [None]
        lx += list(tk) + [None]
        ly += list(i + a) + [None]
        p = float(np.mean([use[j]["rayp"] for j in idx]))
        p_mean.append(p)
        labels.append(f"{p:.4f} · {len(idx)}")
    for xs, ys, col in ((px, py, "rgba(214,39,40,0.7)"), (nx, ny, "rgba(31,119,180,0.7)")):
        fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", mode="none", fillcolor=col,
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", hoverinfo="skip", showlegend=False,
                             line=dict(width=0.6, color="rgba(80,80,80,0.9)")))
    tps, tpp, tss = predicted_times(h, k, vp, np.array(p_mean))
    for times, name, col in ((tps, "Ps", POS), (tpp, "PpPs", "#ff7f0e"),
                             (tss, "PsPs+PpSs", NEG)):
        fig.add_trace(go.Scatter(x=times, y=list(range(len(groups))), mode="lines",
                                 name=name, line=dict(color=col, width=2.5, dash="dash")))
    fig.update_layout(height=480, margin=dict(l=70, r=10, t=40, b=40),
                      legend=dict(orientation="h", y=1.08),
                      xaxis_title="time after P (s)",
                      yaxis_title="ray parameter (s/km) · number of RFs")
    fig.update_yaxes(tickvals=list(range(len(groups))), ticktext=labels,
                     range=[-1, len(groups)], tickfont=dict(size=9))
    fig.update_xaxes(range=[-5.0, tmax])
    return fig


def hk_pdf(h_axis, k_axis, stack, h, k, ci_h, ci_k, station: str, n: int,
           weights: Tuple[float, float, float], vp: float) -> bytes:
    """Publication figure (matplotlib, vector PDF)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = stack / (float(np.max(stack)) or 1.0)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    cs = ax.contourf(k_axis, h_axis, z, levels=24, cmap="RdYlBu_r")
    ax.contour(k_axis, h_axis, z, levels=[0.9, 0.95], colors="k", linewidths=0.5)
    fig.colorbar(cs, ax=ax, label="normalised stack")
    ax.plot(k, h, "w+", ms=14, mew=2.2)
    if all(np.isfinite(v) for v in (*ci_h, *ci_k)):
        ax.add_patch(plt.Rectangle((ci_k[0], ci_h[0]), ci_k[1] - ci_k[0], ci_h[1] - ci_h[0],
                                   fill=False, ec="w", ls="--", lw=1.0))
    ax.set_xlabel(r"$V_P/V_S$ ($\kappa$)")
    ax.set_ylabel("Moho depth H (km)")
    ax.set_title(f"{station}   H = {h:.1f} km, κ = {k:.3f}   (n = {n})", fontsize=9)
    ax.text(0.02, 0.02, f"Vp {vp:.2f} km/s; w = {weights[0]:.2f}/{weights[1]:.2f}/"
            f"{weights[2]:.2f}", transform=ax.transAxes, fontsize=7, color="w")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# CCP figures
# ---------------------------------------------------------------------------

_REF_DEPTHS = (20.0, 35.0, 210.0, 410.0, 660.0)          # iasp91 discontinuities


def _ccp_map_geometry(stations, recs, geom, half_width: float, pp_depth: float):
    """Swath polygon, profile line and piercing points (inside / outside the
    swath) shared by the GMT map and its Plotly fallback."""
    from modules.receiver_function.core.ccp import geodetic_step, project_to_profile, _gc_distance_az
    from modules.receiver_function.core.models1d import load_model

    a_lat, a_lon, b_lat, b_lon = geom
    model = load_model("iasp91")
    z = np.arange(0.0, max(pp_depth, 1.0) + 0.25, 0.25)
    plat, plon = [], []
    for r in recs[:4000]:
        off = float(model.piercing_offsets(r["rayp"], z)[-1])
        la, lo = geodetic_step(r["station_lat"], r["station_lon"], r["baz"], off)
        plat.append(float(la)); plon.append(float(lo))
    plat, plon = np.array(plat), np.array(plon)
    _d, az = _gc_distance_az(a_lat, a_lon, np.array([b_lat]), np.array([b_lon]))
    length = float(_d[0] * 6371.0)
    along = np.linspace(0.0, length, 60)
    lat_c, lon_c = geodetic_step(a_lat, a_lon, float(np.degrees(az[0])), along)
    poly_lat, poly_lon = [], []
    for side in (+1, -1):
        seq = range(len(along)) if side > 0 else range(len(along) - 1, -1, -1)
        for i in seq:
            j = min(i + 1, len(along) - 1)
            i0 = max(j - 1, 0)
            _dd, azi = _gc_distance_az(float(lat_c[i0]), float(lon_c[i0]),
                                       np.array([lat_c[j]]), np.array([lon_c[j]]))
            la, lo = geodetic_step(float(lat_c[i]), float(lon_c[i]),
                                   float(np.degrees(azi[0])) + 90.0 * side, half_width)
            poly_lat.append(float(la)); poly_lon.append(float(lo))
    inside = np.zeros(plat.size, bool)
    if plat.size:
        _a, x = project_to_profile(plat, plon, (a_lat, a_lon), (b_lat, b_lon))
        inside = (np.abs(x) <= half_width) & (_a >= 0) & (_a <= length)
    return dict(swath=(poly_lat, poly_lon), line=(np.asarray(lat_c), np.asarray(lon_c)),
                ends=(a_lat, a_lon, b_lat, b_lon),
                pierce_in=(plat[inside], plon[inside]),
                pierce_out=(plat[~inside], plon[~inside]))


def ccp_map_gmt(stations, recs, geom, half_width: float, pp_depth: float) -> bytes:
    """The CCP profile map drawn with GMT (PyGMT); PNG bytes."""
    from utils import gmt_maps
    g = _ccp_map_geometry(stations, recs, geom, half_width, pp_depth)
    return gmt_maps.rf_ccp_profile_map(stations, g["swath"], g["line"], g["ends"],
                                       g["pierce_in"], g["pierce_out"], pp_depth)


def coverage_map_gmt(slat: float, slon: float, code: str, ev: List[Dict[str, Any]]) -> bytes:
    from utils import gmt_maps
    return gmt_maps.rf_coverage_map(slat, slon, code, ev)


def stations_map_gmt(stations: List[Dict[str, Any]], chosen: Optional[str] = None) -> bytes:
    from utils import gmt_maps
    return gmt_maps.rf_stations_map(stations, chosen)


def geo_map(gmt_builder, plotly_builder, key: Optional[str] = None,
            config: Optional[Dict[str, Any]] = None, border: bool = True,
            caption: Optional[str] = None):
    """Draw a geographic map with GMT (the default) or Plotly, as the user
    chooses; Plotly is also used when GMT is absent or the GMT call fails."""
    try:
        from utils import gmt_maps
        ok = gmt_maps.choose(key or "rf_geo_map")
    except Exception:                                           # noqa: BLE001
        gmt_maps, ok = None, False
    if ok:
        try:
            png = gmt_builder()
            if border:
                with bordered():
                    gmt_maps.show(png, caption=caption)
            else:
                gmt_maps.show(png, caption=caption)
            return None
        except Exception as exc:                                # noqa: BLE001
            st.warning(f"The GMT map could not be drawn ({exc}); the Plotly map is shown instead.")
    return plotly(plotly_builder(), key=key, config=config, border=border, caption=caption)


def ccp_map(stations, recs, geom, half_width: float, pp_depth: float):
    """Stations, profile A-B with its swath, and piercing points at one depth."""
    import plotly.graph_objects as go

    from modules.receiver_function.core.ccp import geodetic_step, project_to_profile, _gc_distance_az
    from modules.receiver_function.core.models1d import load_model

    a_lat, a_lon, b_lat, b_lon = geom
    model = load_model("iasp91")
    z = np.arange(0.0, max(pp_depth, 1.0) + 0.25, 0.25)
    plat, plon = [], []
    for r in recs[:4000]:
        off = float(model.piercing_offsets(r["rayp"], z)[-1])
        la, lo = geodetic_step(r["station_lat"], r["station_lon"], r["baz"], off)
        plat.append(float(la)); plon.append(float(lo))
    plat, plon = np.array(plat), np.array(plon)
    fig = go.Figure()
    # swath polygon: offset the line by +-half_width perpendicular to its heading
    _d, az = _gc_distance_az(a_lat, a_lon, np.array([b_lat]), np.array([b_lon]))
    length = float(_d[0] * 6371.0)
    along = np.linspace(0.0, length, 60)
    lat_c, lon_c = geodetic_step(a_lat, a_lon, float(np.degrees(az[0])), along)
    poly_lat, poly_lon = [], []
    for side in (+1, -1):
        seq = range(len(along)) if side > 0 else range(len(along) - 1, -1, -1)
        for i in seq:
            j = min(i + 1, len(along) - 1)
            i0 = max(j - 1, 0)
            _dd, azi = _gc_distance_az(float(lat_c[i0]), float(lon_c[i0]),
                                       np.array([lat_c[j]]), np.array([lon_c[j]]))
            la, lo = geodetic_step(float(lat_c[i]), float(lon_c[i]),
                                   float(np.degrees(azi[0])) + 90.0 * side, half_width)
            poly_lat.append(float(la)); poly_lon.append(float(lo))
    fig.add_trace(go.Scattergeo(lat=poly_lat + [poly_lat[0]], lon=poly_lon + [poly_lon[0]],
                                mode="lines", fill="toself",
                                fillcolor="rgba(70,130,180,0.15)",
                                line=dict(color="rgba(70,130,180,0.6)", width=1),
                                hoverinfo="skip", showlegend=False))
    if plat.size:
        _a, x = project_to_profile(plat, plon, (a_lat, a_lon), (b_lat, b_lon))
        inside = (np.abs(x) <= half_width) & (_a >= 0) & (_a <= length)
        for mask, col, name in ((~inside, MUTED, "outside swath"),
                                (inside, NEG, "inside swath")):
            if mask.any():
                fig.add_trace(go.Scattergeo(lat=plat[mask], lon=plon[mask], mode="markers",
                                            marker=dict(size=4, color=col, opacity=0.7),
                                            name=f"piercing points ({name})",
                                            hoverinfo="skip"))
    fig.add_trace(go.Scattergeo(lat=list(lat_c), lon=list(lon_c), mode="lines",
                                line=dict(color=POS, width=2.5), name="profile",
                                hoverinfo="skip"))
    fig.add_trace(go.Scattergeo(lat=[a_lat, b_lat], lon=[a_lon, b_lon], mode="text",
                                text=["A", "B"], textfont=dict(size=16, color=POS),
                                showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scattergeo(lat=[s["lat"] for s in stations],
                                lon=[s["lon"] for s in stations], mode="markers+text",
                                text=[s["code"].split(".")[-1] for s in stations],
                                textposition="top center",
                                marker=dict(symbol="triangle-down", size=12, color="#222",
                                            line=dict(width=1, color="white")),
                                name="stations"))
    lats = list(plat) + [a_lat, b_lat] + [s["lat"] for s in stations]
    lons = list(plon) + [a_lon, b_lon] + [s["lon"] for s in stations]
    pad = 1.0
    fig.update_geos(projection_type="mercator", showland=True, landcolor=LAND,
                    showocean=True, oceancolor=OCEAN, showcountries=True,
                    countrycolor="rgba(110,110,110,0.6)", showcoastlines=True,
                    coastlinecolor="rgba(110,110,110,0.8)", showframe=False,
                    bgcolor="rgba(0,0,0,0)",
                    lataxis_range=[min(lats) - pad, max(lats) + pad],
                    lonaxis_range=[min(lons) - pad, max(lons) + pad])
    fig.update_layout(height=460, margin=dict(l=8, r=8, t=40, b=8), paper_bgcolor=PANEL_BG,
                      legend=dict(orientation="h", y=-0.02, bgcolor="rgba(0,0,0,0)"),
                      title=dict(text=f"Profile A–B, swath ±{half_width:g} km, piercing "
                                      f"points at {pp_depth:g} km", x=0.02,
                                 font=dict(size=13)))
    return fig


def _section_stations(prof):
    return [s for s in prof.stations
            if -0.05 * prof.length_km <= s["along_km"] <= 1.05 * prof.length_km
            and abs(s["across_km"]) <= prof.half_width_km]


def _wiggles(prof, amp, every_km: float, clip: float):
    """Columns of the section drawn as traces (x offset = amplitude)."""
    xs, ys = [], []
    if every_km <= 0:
        return xs, ys
    scale = 0.30 * every_km / max(clip, 1e-6)
    for x0 in np.arange(every_km / 2.0, prof.length_km, every_km):
        j = int(np.argmin(np.abs(prof.distance - x0)))
        col = amp[j]
        ok = np.isfinite(col)
        if ok.sum() < 10:
            continue
        xs += list(x0 + np.clip(np.where(ok, col, np.nan), -2 * clip, 2 * clip) * scale)
        ys += list(prof.depth)
        xs.append(None)
        ys.append(None)
    return xs, ys


def ccp_section_figure(prof, min_hits: int = 3, cmap: str = "RdBu_r", clip: float = 0.2,
                       wiggle_km: float = 0.0):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    amp = prof.masked_amplitude(min_hits)
    sts = _section_stations(prof)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.13, 0.87],
                        vertical_spacing=0.02)
    if sts:
        order = sorted(sts, key=lambda s: s["along_km"])
        fig.add_trace(go.Scatter(x=[s["along_km"] for s in order],
                                 y=[s.get("elev", 0.0) for s in order],
                                 mode="lines+markers+text",
                                 text=[s["code"].split(".")[-1] for s in order],
                                 textposition="top center", cliponaxis=False,
                                 line=dict(color="rgba(120,120,120,0.8)", width=1),
                                 fill="tozeroy", fillcolor="rgba(150,150,150,0.35)",
                                 marker=dict(symbol="triangle-down", size=11, color="#222"),
                                 hovertemplate="%{text}: %{y:.0f} m<extra></extra>",
                                 showlegend=False), row=1, col=1)
        fig.update_yaxes(title_text="elev. (m)", row=1, col=1, rangemode="tozero")
    scale = "Jet" if cmap == "jet" else "RdBu_r"
    fig.add_trace(go.Heatmap(
        x=prof.distance, y=prof.depth, z=amp.T, zmid=0, zmin=-clip, zmax=clip,
        colorscale=scale, colorbar=dict(title="amp", thickness=10, len=0.8, y=0.42),
        hovertemplate="%{x:.0f} km along, %{y:.1f} km deep<br>amp %{z:.3f}<extra></extra>"),
        row=2, col=1)
    wx, wy = _wiggles(prof, amp, wiggle_km, clip)
    if wx:
        fig.add_trace(go.Scatter(x=wx, y=wy, mode="lines", hoverinfo="skip",
                                 line=dict(color="black", width=0.8), showlegend=False),
                      row=2, col=1)
    for zr in _REF_DEPTHS:
        if prof.depth[0] < zr < prof.depth[-1]:
            fig.add_hline(y=zr, line=dict(color=MUTED, dash="dash", width=1), row=2, col=1)
    if sts:
        fig.add_trace(go.Scatter(x=[s["along_km"] for s in sts],
                                 y=[prof.depth[0]] * len(sts), mode="markers",
                                 marker=dict(symbol="triangle-down", size=10, color="#222"),
                                 cliponaxis=False, hoverinfo="skip", showlegend=False),
                      row=2, col=1)
    fig.update_yaxes(autorange="reversed", title_text="depth (km)", row=2, col=1)
    fig.update_xaxes(title_text="distance along profile A → B (km)",
                     range=[0, prof.length_km], row=2, col=1)
    sm = prof.parameters.get("smoothing_km") or 0
    fig.update_layout(height=620, margin=dict(l=60, r=20, t=50, b=50),
                      title=dict(text=f"CCP cross-section A → B ({prof.n_used} RFs, swath "
                                      f"±{prof.half_width_km:g} km"
                                      + (f", smoothing {sm:g} km" if sm else "") + ")",
                                 x=0, font=dict(size=14)))
    return fig


def ccp_hits_figure(prof):
    import plotly.graph_objects as go

    fig = go.Figure(go.Heatmap(x=prof.distance, y=prof.depth, z=prof.hits.T,
                               colorscale="Viridis", colorbar=dict(title="RFs", thickness=10),
                               hovertemplate="%{x:.0f} km, %{y:.1f} km: %{z} RFs"
                                             "<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title_text="depth (km)")
    fig.update_xaxes(title_text="distance along profile A → B (km)")
    fig.update_layout(height=360, margin=dict(l=60, r=20, t=30, b=50))
    return fig


def ccp_pdf(prof, min_hits: int = 3, cmap: str = "RdBu_r", clip: float = 0.2,
            wiggle_km: float = 0.0) -> bytes:
    """Publication figure of the section (matplotlib, vector PDF)."""
    import io as _io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    amp = prof.masked_amplitude(min_hits)
    sts = sorted(_section_stations(prof), key=lambda s: s["along_km"])
    fig, (ax0, ax) = plt.subplots(2, 1, figsize=(8.5, 5.0), sharex=True,
                                  gridspec_kw=dict(height_ratios=[1, 6], hspace=0.05))
    if sts:
        xe = [s["along_km"] for s in sts]
        ye = [s.get("elev", 0.0) for s in sts]
        ax0.fill_between(xe, 0, ye, color="0.75")
        ax0.plot(xe, ye, "kv", ms=6)
        for s in sts:
            ax0.text(s["along_km"], s.get("elev", 0.0), s["code"].split(".")[-1],
                     ha="center", va="bottom", fontsize=7)
    ax0.set_ylabel("elev.\n(m)", fontsize=8)
    ax0.tick_params(labelsize=7)
    im = ax.pcolormesh(prof.distance, prof.depth, amp.T, cmap=cmap, vmin=-clip, vmax=clip,
                       shading="auto")
    wx, wy = _wiggles(prof, amp, wiggle_km, clip)
    if wx:
        xs = np.array([np.nan if v is None else v for v in wx], float)
        ys = np.array([np.nan if v is None else v for v in wy], float)
        ax.plot(xs, ys, "k", lw=0.6)
    for zr in _REF_DEPTHS:
        if prof.depth[0] < zr < prof.depth[-1]:
            ax.axhline(zr, color="0.4", ls="--", lw=0.6)
    for s in sts:
        ax.plot(s["along_km"], prof.depth[0], "kv", ms=6, clip_on=False)
    ax.set_ylim(prof.depth[-1], prof.depth[0])
    ax.set_xlim(0, prof.length_km)
    ax.set_xlabel("Distance along profile A → B (km)")
    ax.set_ylabel("Depth (km)")
    sm = prof.parameters.get("smoothing_km") or 0
    ax0.set_title(f"CCP stack: A ({prof.start[0]:.2f}, {prof.start[1]:.2f}) → "
                  f"B ({prof.end[0]:.2f}, {prof.end[1]:.2f}); {prof.n_used} RFs, "
                  f"±{prof.half_width_km:g} km" + (f", smoothing {sm:g} km" if sm else ""),
                  fontsize=8)
    fig.colorbar(im, ax=[ax0, ax], label="RF amplitude", fraction=0.025)
    buf = _io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
