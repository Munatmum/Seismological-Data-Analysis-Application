"""
Receiver Function Studio: one page, a persistent sidebar for global settings and five
tabs that follow the analysis.

    1  Event Selection & Coverage   map, back-azimuth rose, include/exclude events
    2  Pre-processing & Rotation    Z/N/E vs Z/R/T, orientation check, SNR screen
    3  Deconvolution & QC           gather by back-azimuth, transverse RFs, trace rejection
    4  H-kappa Stacking & Results   live weight sliders, bootstrap, CSV/PDF export
    5  CCP Cross-section            common-conversion-point section along a profile

All processing is done by ``modules.receiver_function.core`` (the tested engine); this file only draws.
Every result lives in the project folder, so a reload or restart loses nothing.
"""
from __future__ import annotations

import json
import threading
import os
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st

from modules.receiver_function.core.rf_db import Decision, RFProject, connect
from modules.receiver_function.ui import state as S
from modules.receiver_function.ui import studio_common as C
from modules.receiver_function.ui.studio_common import P, g

_ROOT = Path(__file__).resolve().parents[3]
SOURCES = ("Fetch via FDSN", "Upload miniSEED + StationXML", "Synthetic demo",
           "Example data (XI.RAYN, Saudi Arabia)")
#: The five tabs of the page, in order.
TAB_LABELS = ("1 · Event Selection & Coverage", "2 · Pre-processing & Rotation",
              "3 · Deconvolution & QC", "4 · H-κ Stacking & Results",
              "5 · CCP Cross-section")
METHODS = {"iterative": "Time-domain iterative (Ligorría & Ammon)",
           "waterlevel": "Frequency-domain water-level",
           "multitaper": "Multitaper (Park & Levin)"}
WL_STEPS = [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1]
EXCLUDE_REASON = "event excluded by the analyst"
_SETTING_KEYS = ["source", "station", "method", "gauss_a", "water_level", "max_iterations",
                 "nw", "remove_response", "band_lo", "band_hi", "rate", "rotation", "win_pre", "win_post",
                 "min_snr", "h_min", "h_max", "k_min", "k_max", "vp", "w1", "w2", "w3"]

__all__ = ["render"]


# ===========================================================================
# Entry point
# ===========================================================================


def render() -> None:
    project = _sidebar()
    st.title("Receiver Function Analysis")
    if project is None or st.session_state.get(P + "picking"):
        from modules.receiver_function.ui.project_picker import render_picker

        render_picker(_open_project, Path(project.root) if project is not None else None)
        return

    sta = _station()
    _header(project, sta)
    tabs = C.tabs(list(TAB_LABELS), key=P + "tab")
    renderers = (_tab_events, _tab_preprocess, _tab_deconv, _tab_hk_and_save, _tab_ccp)
    for tab, fn in zip(tabs, renderers):
        if getattr(tab, "open", None) is False:   # lazy tabs (newer Streamlit) skip
            continue
        with tab:
            try:
                fn(project, sta)
            except Exception as exc:                             # noqa: BLE001
                st.error(f"This tab stopped with an error: {exc}")
                with st.expander("Details"):
                    st.exception(exc)


# ===========================================================================
# Sidebar
# ===========================================================================


def _sidebar() -> Optional[RFProject]:
    sb = st.sidebar
    sb.header("I/O & Parameters")
    root = st.session_state.get("rf_project_root")
    root_path = Path(root).expanduser() if root else None
    if root_path is None or not (root_path / "catalog.sqlite").exists():
        sb.caption("No project open.")
        if sb.button("📂 Open or create a project", type="primary", **S.WIDE):
            st.session_state[P + "picking"] = True
            st.rerun()
        _example_project_button(sb)
        return None
    sb.markdown(f"**Project:** 📡 {root_path.name}")
    sb.caption(str(root_path))
    if sb.button("📂 Change project", **S.WIDE):
        st.session_state[P + "picking"] = True
        st.rerun()
    project = RFProject(root_path)
    C.init_settings(project)
    _apply_pending(project)
    for k in _SETTING_KEYS:                   # keep values alive across lazy tabs
        if P + k in st.session_state:
            st.session_state[P + k] = st.session_state[P + k]
    token = S.catalog_token(project.root)
    counts = S.read_counts(token)
    sb.caption(f"{counts['stations']} station(s) · {counts['traces']} record(s) · "
               f"{counts['rfs']} receiver function(s) · {counts['results']} result(s)")

    if P + "source" not in st.session_state:
        low = str(root_path).lower()
        st.session_state[P + "source"] = (
            SOURCES[2] if counts["traces"] == 0 and "demo" in low else
            SOURCES[3] if counts["traces"] == 0 and "example" in low else SOURCES[0])
    sb.radio("Data source", SOURCES, key=P + "source",
             help="Where new records come from (used in tab 1). Records already in the "
                  "project are analysed the same way whatever their source.")

    stations = [f"{s['network']}.{s['station']}" for s in S.read_stations(token)]
    if stations:
        if g("station") not in stations:
            st.session_state[P + "station"] = stations[0]
        sb.selectbox("Station", stations, key=P + "station")
    else:
        st.session_state[P + "station"] = None
        sb.caption("Station: none yet — bring data in with tab 1.")

    sb.subheader("Deconvolution")
    sb.selectbox("Method", list(METHODS), key=P + "method", format_func=METHODS.get)
    sb.number_input("Gaussian filter a", 0.5, 5.0, step=0.1, format="%.2f", key=P + "gauss_a",
              help="Low-pass width of the Gaussian. a = 1.0 keeps energy up to ~0.5 Hz "
                   "(broad pulses, smoother, deeper structure); a = 2.5 up to ~1.2 Hz "
                   "(the usual choice for crustal H-κ).")
    # G(f) = exp(-(2 pi f)^2 / 4a^2): gain 0.1 at f = a sqrt(ln 10) / pi;
    # time pulse exp(-a^2 t^2): full width at half maximum 2 sqrt(ln 2) / a.
    sb.caption(f"Gain falls to 10 % at ≈ {g('gauss_a') * np.sqrt(np.log(10)) / np.pi:.2f} Hz; "
               f"pulse width (FWHM) ≈ {2 * np.sqrt(np.log(2)) / g('gauss_a'):.2f} s")
    if g("method") == "waterlevel":
        sb.number_input("Water level c (fraction)", 1e-5, 1.0, step=0.001, format="%.4f",
                        key=P + "water_level",
                        help="Spectral floor as a fraction of the maximum of the parent "
                             "power spectrum; 0.001-0.01 is usual.")
    elif g("method") == "iterative":
        sb.number_input("Max iterations (spikes)", 10, 2000, step=50, key=P + "max_iterations")
    else:
        sb.number_input("Time-bandwidth NW", 1.0, 6.0, step=0.5, format="%.1f", key=P + "nw")

    sb.subheader("Instrument")
    has_inv = S.project_inventory(project) is not None
    sb.checkbox("Remove instrument response", key=P + "remove_response",
                help="On for raw FDSN or uploaded data with StationXML (counts). Off for "
                     "synthetic or already-corrected data.")
    if g("remove_response") and not has_inv:
        sb.warning("No StationXML in this project, so response removal will fail. "
                   "Untick it for synthetic/corrected data.")
    sb.divider()
    if sb.button("Save settings to project", **S.WIDE):
        C.save_settings(project)
        sb.success("Saved to project.yaml")
    return project


def _defer(reinit: bool = False, **values: Any) -> None:
    """
    Change sidebar settings from inside a tab.  A widget's value cannot be assigned
    after the widget has been drawn in the same run, so the change is queued and applied
    at the top of the next run (then saved to project.yaml).
    """
    pend = st.session_state.setdefault(P + "pending", {})
    pend.update(values)
    if reinit:
        pend["__reinit__"] = True


def _apply_pending(project: RFProject) -> None:
    pend = st.session_state.pop(P + "pending", None)
    if not pend:
        return
    if pend.pop("__reinit__", False):
        C.init_settings(project, force=True)
    for k, v in pend.items():
        st.session_state[P + k] = v
    C.save_settings(project)


EXAMPLE_PROJECT = _ROOT / "RF_projects" / "EXAMPLE_XI_RAYN"


def _example_project_button(sb: Any) -> None:
    """Create (or reopen) the example project of real data in one click."""
    from utils import examples

    if not examples.available("rf"):
        return
    if sb.button("🧪 Open the example project", key=P + "example_project", **S.WIDE,
                 help=f"{examples.RF_TITLE}. Created in {EXAMPLE_PROJECT} with the "
                      "settings that reproduce the reference H–κ result."):
        from modules.receiver_function.ui.project_picker import remember
        with st.spinner("Importing 275 records..."):
            examples.create_rf_example_project(EXAMPLE_PROJECT)
        remember(EXAMPLE_PROJECT)
        _defer(reinit=True, station="XI.RAYN")
        _open_project(EXAMPLE_PROJECT)


def _open_project(path: Path) -> None:
    """Switch the page to ``path`` (an existing or freshly created project)."""
    st.session_state["rf_project_root"] = str(path)
    st.session_state[P + "picking"] = False
    for k in ("station", "source", "rec", "fdsn", "fdsn_inv", "last_run", "up_sig",
              "up_rows"):
        st.session_state.pop(P + k, None)
    st.rerun()


def _station() -> Optional[Tuple[str, str]]:
    code = g("station")
    if not code:
        return None
    net, sta = code.split(".", 1)
    return net, sta


def _header(project: RFProject, sta: Optional[Tuple[str, str]]) -> None:
    cols = st.columns(4)
    if sta is None:
        C.metric(cols[0], "Station", "—")
        return
    token = S.catalog_token(project.root)
    srow = [s for s in S.read_stations(token)
            if s["network"] == sta[0] and s["station"] == sta[1]]
    lat = srow[0].get("latitude") if srow else None
    lon = srow[0].get("longitude") if srow else None
    traces = S.read_traces(token, sta[0], sta[1])
    n_ex = sum(1 for t in traces if t.get("status") == "excluded")
    rfs = _radial_rf_rows(token, sta[0], sta[1])
    n_acc = sum(1 for r in rfs if r["accepted"])
    loc = f"{lat:.2f}°, {lon:.2f}°" if lat is not None and lon is not None else "no coordinates"
    C.metric(cols[0], "Station", f"{sta[0]}.{sta[1]}", loc, border=True, delta_color="off", delta_arrow="off")
    C.metric(cols[1], "Events loaded", len(traces) - n_ex, border=True, delta=
                   (f"{n_ex} excluded" if n_ex else None), delta_color="off", delta_arrow="off")
    C.metric(cols[2], "Receiver functions", f"{n_acc} / {len(rfs)}", border=True, delta=
                   "accepted / computed" if rfs else "not computed yet", delta_color="off", delta_arrow="off")
    C.metric(cols[3], "Settings", f"a = {g('gauss_a'):.1f}", border=True, delta=
                   f"{g('method')} · {g('rate'):.0f} Hz", delta_color="off", delta_arrow="off")


# ===========================================================================
# Shared actions
# ===========================================================================


def _set_excluded(project: RFProject, trace_ids: List[int], excluded: bool,
                  reason: str = EXCLUDE_REASON) -> int:
    """Exclude/re-include records and keep their receiver functions consistent."""
    if not trace_ids:
        return 0
    ids = set(int(t) for t in trace_ids)
    rfs = [r for r in project.list_rfs() if int(r["trace_id"]) in ids]
    decisions: List[Decision] = []
    for r in rfs:
        if excluded:
            if r["accepted"]:
                decisions.append(Decision(rf_id=int(r["id"]), accepted=False,
                                          reason=reason, actor="user"))
        else:
            hist = project.decision_history(int(r["id"]))
            if hist and str(hist[-1]["reason"]).startswith("event excluded") or \
                    (hist and "below SNR" in str(hist[-1]["reason"])):
                before = hist[:-1]
                restore = bool(before[-1]["accepted"]) if before else True
                decisions.append(Decision(rf_id=int(r["id"]), accepted=restore,
                                          reason="event re-included", actor="user"))
    project.record_decisions(decisions)
    for t in ids:
        project.set_trace_status(t, "excluded" if excluded else "raw")
    return len(ids)


def _traces_with_events(project: RFProject, net: str, sta: str) -> List[Dict[str, Any]]:
    with connect(project.paths.catalog) as conn:
        rows = conn.execute(
            "SELECT t.*, e.event_id AS event_code, e.origin_time, e.magnitude, e.depth_km,"
            " e.latitude AS ev_lat, e.longitude AS ev_lon, s.latitude AS st_lat,"
            " s.longitude AS st_lon FROM traces t JOIN stations s ON t.station_id=s.id"
            " JOIN events e ON t.event_id=e.id WHERE s.network=? AND s.station=?"
            " ORDER BY e.origin_time", (net, sta)).fetchall()
    return [dict(r) for r in rows]


def _dest(lat: float, lon: float, baz: float, dist: float) -> Tuple[float, float]:
    """Event position from station, back-azimuth and distance (for bundles without it)."""
    la1, lo1, b, d = map(np.radians, (lat, lon, baz, dist))
    la2 = np.arcsin(np.sin(la1) * np.cos(d) + np.cos(la1) * np.sin(d) * np.cos(b))
    lo2 = lo1 + np.arctan2(np.sin(b) * np.sin(d) * np.cos(la1),
                           np.cos(d) - np.sin(la1) * np.sin(la2))
    return float(np.degrees(la2)), float((np.degrees(lo2) + 540) % 360 - 180)


def _panel():
    """A bordered box (Streamlit >= 1.29); a plain container on older releases."""
    try:
        return st.container(border=True)
    except TypeError:                                            # pragma: no cover
        return st.container()


def _geo_config() -> Dict[str, Any]:
    """
    Plotly map config.  The coastlines (topojson) are served from the app's own
    ``static/topojson`` folder so the map also works with no internet (a defence room);
    Plotly's default is to fetch them from cdn.plot.ly.
    """
    local = False
    try:
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
        except ImportError:                                      # pragma: no cover
            from streamlit.runtime.scriptrunner_utils.script_run_context import \
                get_script_run_ctx
        ctx = get_script_run_ctx()
        main_dir = Path(ctx.main_script_path).parent if ctx else _ROOT
        # Streamlit serves ./static next to the MAIN script (main.py), not next to
        # this page, and only when static serving is switched on.
        local = bool(st.get_option("server.enableStaticServing")) and \
            (main_dir / "static" / "topojson" / "world_110m.json").is_file()
    except Exception:                                            # noqa: BLE001
        local = False
    return {"topojsonURL": "./app/static/topojson/"} if local else {}


def _response_blocked(project: RFProject, where: str) -> bool:
    if not g("remove_response") or S.project_inventory(project) is not None:
        return False
    st.error("Response removal is switched on, but this project holds no StationXML. "
             "Synthetic and already-corrected records must be processed with it off; raw "
             "data need their metadata (Fetch via FDSN or upload StationXML in tab 1).")
    if st.button("Turn response removal off", key=P + "rr_off_" + where):
        _defer(remove_response=False)
        st.rerun()
    return True


# ===========================================================================
# Tab 1 — Event selection & coverage
# ===========================================================================


def _tab_events(project: RFProject, sta: Optional[Tuple[str, str]]) -> None:
    source = g("source")
    if source == SOURCES[0]:
        _fdsn_block(project)
    elif source == SOURCES[1]:
        _upload_block(project)
    elif source == SOURCES[3]:
        _example_block(project)
    else:
        _demo_block(project)
    st.divider()
    _coverage_block(project, sta)


def _fdsn_block(project: RFProject) -> None:
    from modules.receiver_function.core.download import DownloadParameters, available_providers

    prov = available_providers()
    st.subheader("Fetch from an FDSN data centre")
    with st.container(border=True):
        c = st.columns([1, 1, 1, 1.3])
        net = c[0].text_input("Network", "II")
        stn = c[1].text_input("Station", "RAYN")
        cha = c[2].text_input("Channels", "BH?,HH?")
        wprov = c[3].selectbox("Waveform / metadata centre", prov["waveform"])
        c = st.columns([1, 1, 1, 1, 1, 1])
        t0 = c[0].date_input("Start", date(2010, 1, 1), min_value=date(1990, 1, 1))
        t1 = c[1].date_input("End", date(2020, 1, 1), min_value=date(1990, 1, 1))
        mmin = c[2].number_input("Min magnitude", 4.0, 9.0, 6.0, 0.1, format="%.1f")
        dmin = c[3].number_input("Min distance (°)", 0.0, 180.0, 30.0, 1.0, format="%.0f")
        dmax = c[4].number_input("Max distance (°)", 0.0, 180.0, 90.0, 1.0, format="%.0f")
        drng = (dmin, dmax)
        cprov = c[5].selectbox("Catalogue", prov["catalog"])
        go = st.button("Search station & events", type="primary", key=P + "fdsn_go")
    if go:
        params = DownloadParameters(network=net.strip(), station=stn.strip(),
                                    channel=cha.strip(), waveform_provider=wprov,
                                    catalog_provider=cprov, starttime=str(t0),
                                    endtime=str(t1), min_magnitude=float(mmin),
                                    min_distance_deg=float(drng[0]),
                                    max_distance_deg=float(drng[1]), max_events=2000)
        _fdsn_search(project, params)

    inv_state = st.session_state.get(P + "fdsn_inv")
    if inv_state and inv_state.get("root") == str(project.root) and \
            len(inv_state.get("stations", [])) > 1:
        _station_picker(project, inv_state)
    state = st.session_state.get(P + "fdsn")
    if not state or state.get("root") != str(project.root):
        if not inv_state:
            st.caption("Search first: the events are listed with their back-azimuths so "
                       "you can judge the coverage and drop events before anything is "
                       "downloaded. A wildcard station (*) lists the matching stations "
                       "so you can choose one.")
        return
    _fdsn_candidates(project, state)


def _fdsn_search(project: RFProject, params: Any) -> None:
    """Step 1: station metadata.  One station -> straight on to its events; several ->
    list them so the analyst picks one (receiver functions are a per-station method)."""
    from modules.receiver_function.core.download import fetch_inventory

    for w in params.distance_warnings():
        st.warning(w)
    try:
        with st.spinner(f"Station metadata from {params.waveform_provider}..."):
            inv = fetch_inventory(params.validate(), project)
    except Exception as exc:                                     # noqa: BLE001
        st.error(str(exc))
        return
    stations = []
    for n in inv:
        for s_ in n:
            chans = sorted({f"{c.location_code or '--'}.{c.code[:2]} {c.sample_rate:g} Hz"
                            for c in s_})
            stations.append({
                "net": n.code, "sta": s_.code, "lat": float(s_.latitude),
                "lon": float(s_.longitude), "elev": float(s_.elevation or 0.0),
                "site": (s_.site.name or "") if s_.site else "",
                "start": str(s_.start_date.date) if s_.start_date else "",
                "end": str(s_.end_date.date) if s_.end_date else "open",
                "channels": ", ".join(chans)})
    if not stations:
        st.error("The station query matched nothing for these dates.")
        return
    st.session_state.pop(P + "fdsn", None)
    st.session_state[P + "fdsn_inv"] = {"root": str(project.root), "params": params.as_dict(),
                                        "inv": inv, "stations": stations}
    if len(stations) == 1:
        _fdsn_events(project, stations[0])
    else:
        st.rerun()


def _station_picker(project: RFProject, inv_state: Dict[str, Any]) -> None:
    """Several stations matched: show them and let the analyst choose one."""
    import pandas as pd

    stations = inv_state["stations"]
    p = inv_state["params"]
    codes = [f"{x['net']}.{x['sta']}" for x in stations]
    current = st.session_state.get(P + "fdsn", {}).get("station")
    chosen = f"{current[0]}.{current[1]}" if current else None
    st.markdown(f"**{len(stations)} stations matched** `{p['network']}.{p['station']}` "
                f"({p['starttime']} to {p['endtime']}). Receiver functions are computed "
                "one station at a time: choose the station to process.")
    c1, c2 = st.columns([1.0, 1.15])
    with c1, _panel():
        C.geo_map(lambda: C.cached_figure("sta_map_gmt", C.stations_map_gmt, stations, chosen),
                  lambda: C.cached_figure("sta_map", C.stations_map, stations, chosen),
                  key=P + "sta_map",
                  border=False, config=_geo_config())
    with c2, _panel():
        df = pd.DataFrame([{"Station": c, "Site": x["site"], "Lat": round(x["lat"], 3),
                            "Lon": round(x["lon"], 3), "Elev (m)": round(x["elev"]),
                            "Operating": f"{x['start']} → {x['end']}",
                            "Channels": x["channels"]} for c, x in zip(codes, stations)])
        st.dataframe(df, hide_index=True, height=min(420, 38 + 35 * len(df)), **S.WIDE)
        if st.session_state.get(P + "pick_sta") not in codes:
            st.session_state[P + "pick_sta"] = chosen if chosen in codes else codes[0]
        pick = st.selectbox("Station to process", codes, key=P + "pick_sta",
                            format_func=lambda c: f"{c} — "
                            f"{stations[codes.index(c)]['site'] or 'no site name'}")
        if st.button(f"Search events for {pick}", type="primary", **S.WIDE):
            _fdsn_events(project, stations[codes.index(pick)])
        if chosen:
            st.caption(f"Events below are for **{chosen}**. Pick another station and "
                       "search again to switch.")


def _fdsn_events(project: RFProject, sta: Dict[str, Any]) -> None:
    """Step 2: the event catalogue around ONE station."""
    import dataclasses

    from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

    from modules.receiver_function.core.download import DownloadParameters, fetch_events, _event_id

    inv_state = st.session_state[P + "fdsn_inv"]
    n, s, la, lo = sta["net"], sta["sta"], sta["lat"], sta["lon"]
    params = dataclasses.replace(DownloadParameters(**inv_state["params"]),
                                 network=n, station=s)
    inv = inv_state["inv"].select(network=n, station=s)
    try:
        with st.spinner(f"Events from {params.catalog_provider} around {n}.{s}..."):
            cat = fetch_events(params, project, la, lo)
    except Exception as exc:                                     # noqa: BLE001
        st.error(str(exc))
        return
    rows = []
    for i, ev in enumerate(cat):
        o = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
        if o is None:
            continue
        m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        dm, _az, baz = gps2dist_azimuth(o.latitude, o.longitude, la, lo)
        rows.append({"i": i, "include": True, "event_id": _event_id(ev, o),
                     "label": str(o.time)[:19], "lat": float(o.latitude),
                     "lon": float(o.longitude), "depth": float(o.depth or 0) / 1000.0,
                     "mag": float(m.mag) if m and m.mag is not None else None,
                     "dist": float(kilometers2degrees(dm / 1000.0)), "baz": float(baz)})
    st.session_state[P + "fdsn"] = {"root": str(project.root), "params": params.as_dict(),
                                    "catalog": cat, "rows": rows, "inv": inv,
                                    "station": (n, s, la, lo)}
    _defer(remove_response=True)                       # raw FDSN data are in counts
    st.session_state[P + "fdsn_msg"] = (f"{len(rows)} event(s) retrieved from the "
                                        f"{params.catalog_provider} catalogue for {n}.{s}.")
    st.rerun()


def _fdsn_candidates(project: RFProject, state: Dict[str, Any]) -> None:
    import pandas as pd

    from obspy.core.event import Catalog

    from modules.receiver_function.core.download import DownloadParameters, download_waveforms, fetch_inventory

    n, s, la, lo = state["station"]
    rows = state["rows"]
    if st.session_state.get(P + "fdsn_msg"):
        st.success(st.session_state.pop(P + "fdsn_msg"))
    p = state["params"]
    st.markdown(f"**Event selection for {n}.{s}: {len(rows)} teleseismic events** "
                f"(M ≥ {p['min_magnitude']:g}, Δ {p['min_distance_deg']:g}–"
                f"{p['max_distance_deg']:g}°, {p['starttime']} to {p['endtime']}). "
                "Untick any event to exclude it, then download the waveforms.")
    df = pd.DataFrame([{"Include": r["include"], "Origin time": r["label"],
                        "Lat": round(r["lat"], 2), "Lon": round(r["lon"], 2),
                        "Depth km": round(r["depth"], 0), "M": r["mag"],
                        "Δ (°)": round(r["dist"], 1), "BAZ (°)": round(r["baz"], 0)}
                       for r in rows])
    c1, c2 = st.columns([1.15, 1])
    with c2, _panel():
        edited = st.data_editor(df, hide_index=True, height=420, key=P + "fdsn_editor",
                                disabled=[c for c in df.columns if c != "Include"],
                                **S.WIDE)
    for r, inc in zip(rows, edited["Include"].tolist()):
        r["include"] = bool(inc)
    with c1, _panel():
        C.geo_map(lambda: C.cached_figure("fdsn_map_gmt", C.coverage_map_gmt, la, lo,
                                          f"{n}.{s}", rows),
                  lambda: C.cached_figure("fdsn_map", C.coverage_map, la, lo, f"{n}.{s}",
                                          rows),
                  key=P + "fdsn_map", config=_geo_config(), border=False)
    fig, gap = C.cached_figure("fdsn_polar", C.baz_polar, rows)
    c3, c4 = st.columns([1.15, 1])
    with c3, _panel():
        C.plotly(fig, key=P + "fdsn_polar", border=False)
    with c4, _panel():
        _coverage_verdict(rows, gap)
        chosen = [r for r in rows if r["include"]]
        job = st.session_state.get(P + "dl_job")
        running = job is not None and not job["finished"]
        if st.button(f"Download waveforms for {len(chosen)} selected event(s)",
                     type="primary", disabled=not chosen or running, **S.WIDE):
            params = DownloadParameters(**state["params"])
            cat = Catalog(events=[state["catalog"][r["i"]] for r in chosen])
            job = {"frac": 0.0, "msg": "starting", "finished": False, "report": None,
                   "error": None, "station": f"{n}.{s}", "selected": False}
            st.session_state[P + "dl_job"] = job
            threading.Thread(target=_download_job,
                             args=(job, params, str(project.root), state.get("inv"), cat),
                             daemon=True).start()
            st.rerun()
        if job is not None:
            if job["finished"]:
                _download_result(job)
            else:
                _download_live()


def _download_job(job: Dict[str, Any], params: Any, root: str, inventory: Any,
                  catalog: Any) -> None:
    """Download the waveforms outside the script run, reporting into ``job``."""
    from modules.receiver_function.core.download import download_waveforms, fetch_inventory

    def progress(frac: float, message: str) -> None:
        job["frac"] = min(max(float(frac), 0.0), 1.0)
        job["msg"] = message

    try:
        project = RFProject(root)
        inv = inventory or fetch_inventory(params, project)
        job["report"] = download_waveforms(params, project, inventory=inv, catalog=catalog,
                                           progress=progress)
    except Exception as exc:                                     # noqa: BLE001
        job["error"] = str(exc)
    finally:
        job["finished"] = True


def _every_second(fn):
    """Run ``fn`` as a fragment that redraws itself once a second."""
    frag = getattr(st, "fragment", None)
    return frag(run_every=1.0)(fn) if frag is not None else fn


@_every_second
def _download_live() -> None:
    job = st.session_state.get(P + "dl_job")
    if job is None:
        return
    if job["finished"]:
        C.rerun_app()
        return
    st.progress(job["frac"], text=job["msg"])
    st.caption("The download runs in the background. The other tabs remain available "
               "during the download.")


def _download_result(job: Dict[str, Any]) -> None:
    if job["error"]:
        st.error(f"Download stopped: {job['error']}")
    else:
        rep = job["report"]
        for w in rep.warnings:
            st.warning(w)
        st.success(rep.summary())
        if rep.failure_reasons():
            st.dataframe([{"reason": k, "count": v}
                          for k, v in rep.failure_reasons().items()], hide_index=True)
    if not job["selected"]:
        job["selected"] = True
        _defer(station=job["station"])
    if st.button("Show the downloaded records"):
        st.session_state.pop(P + "dl_job", None)
        st.rerun()


def _coverage_verdict(rows: List[Dict[str, Any]], gap: float) -> None:
    inc = [r for r in rows if r.get("include", True) and r.get("baz") is not None]
    if not inc:
        st.info("No events included.")
        return
    q = np.histogram(np.mod([r["baz"] for r in inc], 360), bins=[0, 90, 180, 270, 360])[0]
    st.markdown(f"**{len(inc)} events** · NE {q[0]} · SE {q[1]} · SW {q[2]} · NW {q[3]}")
    if gap > 180:
        st.warning(f"Largest back-azimuth gap {gap:.0f}°. Events come mostly from one side: "
                   "H–κ is still usable (it averages over azimuth), but dipping layers and "
                   "anisotropy cannot be resolved, and harmonic analysis is not possible.")
    elif gap > 90:
        st.info(f"Largest back-azimuth gap {gap:.0f}°: adequate for H–κ, limited for "
                "azimuthal (dip/anisotropy) analysis.")
    else:
        st.success(f"Largest back-azimuth gap {gap:.0f}°: good azimuthal coverage.")


def _upload_block(project: RFProject) -> None:
    from modules.receiver_function.core import rf_import
    from modules.receiver_function.ui import browse

    st.subheader("Upload local records")
    st.caption("Drop the three components of every event (miniSEED or SAC) and the "
               "station's StationXML. The StationXML gives the station position and the "
               "instrument response; the events are then found in a catalogue and the "
               "back-azimuth, distance and ray parameter computed for you.")
    c = st.columns(2)
    wf = c[0].file_uploader("Waveforms", type=list(browse.WAVEFORM_SUFFIXES),
                            accept_multiple_files=True, key=P + "up_wf")
    sx = c[1].file_uploader("StationXML", type=["xml"], accept_multiple_files=True,
                            key=P + "up_sx")
    qml = st.file_uploader("Event file (QuakeML, optional)", type=["xml", "quakeml", "qml"],
                           accept_multiple_files=True, key=P + "up_qml",
                           help="Events to match the records against, for example a "
                                "catalogue export or a local bulletin. When given, it "
                                "can be chosen in place of an online catalogue.")
    root = Path(project.root)
    flash = st.session_state.pop(P + "up_flash", None)
    if flash:
        st.success(flash)
    stations: Dict[str, Tuple[float, float, float]] = {}
    if sx:
        cache = st.session_state.setdefault(P + "up_sx_cache", {})
        for f in sx:
            key = (str(root), f.name, f.size)
            if key not in cache:
                cache[key] = _read_upload_stationxml(root, f)
            got = cache[key]
            if isinstance(got, str):
                st.error(got)
                continue
            stations.update(got)
        if stations:
            st.caption("Stations from StationXML: " + ", ".join(sorted(stations)))
    file_events: List[Dict[str, Any]] = []
    if qml:
        qcache = st.session_state.setdefault(P + "up_qml_cache", {})
        for f in qml:
            key = (f.name, f.size)
            if key not in qcache:
                qcache[key] = _read_upload_events(f)
            got = qcache[key]
            if isinstance(got, str):
                st.error(got)
                continue
            file_events += got
        if file_events:
            st.caption(f"Event file: {len(file_events)} event(s).")
    if not wf:
        return
    staging = root / "incoming" / "studio_upload"
    sig = tuple(sorted((f.name, f.size) for f in wf))
    if st.session_state.get(P + "up_sig") != sig:
        written = browse.save_uploads(wf, staging, clear_first=True)
        draft = rf_import.inspect_waveform_files(written)
        merged, notes = rf_import.merge_component_files(draft, staging)
        for r in merged:                       # miniSEED "origin_time" is the record start
            r["_record_start"] = r.get("origin_time")
        st.session_state[P + "up_sig"] = sig
        st.session_state[P + "up_rows"] = merged
        st.session_state[P + "up_notes"] = notes
    rows: List[Dict[str, Any]] = st.session_state[P + "up_rows"]
    need = [r for r in rows if r.get("baz") is None]
    n_matched = sum(1 for r in rows if r.get("baz") is not None and r.get("catalog") == "matched")
    n_header = len(rows) - len(need) - n_matched
    st.caption(f"{len(rows)} record(s) read: {n_header} carry their event in the SAC "
               f"headers, {n_matched} matched to an event, {len(need)} without an event.")
    if need:
        c = st.columns([1, 1, 2])
        sources = (["Event file"] if file_events else []) + list(_UPLOAD_CATALOGUES)
        if st.session_state.get(P + "up_cat") not in sources:
            st.session_state[P + "up_cat"] = sources[0]
        cprov = c[0].selectbox("Catalogue", sources, key=P + "up_cat")
        mmin = c[1].number_input("Min magnitude", 4.5, 8.0, 5.5, 0.1, key=P + "up_mmin")
        if c[2].button("Find the events and compute the geometry", type="primary",
                       disabled=not stations):
            _match_uploads(rows, stations, cprov, float(mmin), file_events)
        if not stations:
            st.warning("Upload the StationXML first: the station position is needed to "
                       "compute back-azimuths.")
    _upload_table_and_ingest(project, staging, rows)


#: Online catalogues offered for matching uploaded records to events.
_UPLOAD_CATALOGUES = ("USGS", "ISC", "EMSC", "GFZ")


def _read_upload_stationxml(root: Path, f) -> Any:
    """``{"NET.STA": (lat, lon, elev_m)}`` from an uploaded StationXML, or an error text.

    The file is kept in the project cache, where response removal finds it."""
    from obspy import read_inventory

    dest = root / "cache" / f"stations_upload_{Path(f.name).stem}.xml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = f.getvalue()
    if not dest.exists() or dest.stat().st_size != len(data):
        dest.write_bytes(data)
    try:
        inv = read_inventory(str(dest))
    except Exception as exc:                                     # noqa: BLE001
        return f"{f.name}: not readable StationXML ({exc})"
    out: Dict[str, Tuple[float, float, float]] = {}
    for n in inv:
        for sta in n:
            out[f"{n.code}.{sta.code}"] = (float(sta.latitude), float(sta.longitude),
                                           float(sta.elevation or 0.0))
    return out


def _read_upload_events(f) -> Any:
    """Event candidates from an uploaded QuakeML file, or an error text."""
    import io

    from obspy import read_events

    from modules.receiver_function.core.event_match import events_from_catalog

    try:
        cat = read_events(io.BytesIO(f.getvalue()))
    except Exception as exc:                                     # noqa: BLE001
        return f"{f.name}: not readable QuakeML ({exc})"
    return events_from_catalog(cat)


def _record_windows(rows, max_days: float = 365.0) -> List[Tuple[Any, Any]]:
    """Catalogue request spans covering every time at which an event can have its P
    inside a record: overlapping spans are merged, and neighbouring spans are grouped
    into requests of at most ``max_days``, so a project with many records needs few
    requests."""
    from obspy import UTCDateTime

    spans = []
    for r in rows:
        start = UTCDateTime(str(r.get("_record_start") or r.get("origin_time")))
        sr = float(r.get("sampling_rate") or 0.0)
        npts = int(r.get("npts") or 0)
        end = start + (npts / sr if sr > 0 and npts > 0 else 3600.0)
        spans.append((start - 1500.0, end))
    spans.sort()
    limit = max_days * 86400.0
    merged: List[List[Any]] = []
    for a, b in spans:
        if merged and (a <= merged[-1][1] or b - merged[-1][0] <= limit):
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _match_uploads(rows, stations, provider: str, mmin: float,
                   file_events: Optional[List[Dict[str, Any]]] = None) -> None:
    from obspy.clients.fdsn import Client

    from modules.receiver_function.core.event_match import events_from_catalog, match_records_to_events

    need = [r for r in rows if r.get("baz") is None]
    events: List[Dict[str, Any]] = []
    if provider == "Event file":
        events = list(file_events or [])
    else:
        windows = _record_windows(need)
        unreadable = 0
        with st.spinner(f"Querying {provider} ({len(windows)} request(s))..."):
            try:
                client = Client(provider)
            except Exception as exc:                             # noqa: BLE001
                st.error(f"{provider} is not reachable: {exc}")
                return
            bar = st.progress(0.0) if len(windows) > 1 else None
            for n_done, (a, b) in enumerate(windows, 1):
                if bar is not None:
                    bar.progress(n_done / len(windows),
                                 text=f"{a.strftime('%Y-%m-%d')} to {b.strftime('%Y-%m-%d')}")
                try:
                    cat = client.get_events(starttime=a, endtime=b, minmagnitude=mmin)
                except Exception as exc:                         # noqa: BLE001
                    text = str(exc)
                    if "No data" in text or "204" in text:
                        continue
                    if "parse" in text or "etree" in text:
                        unreadable += 1
                        continue
                    st.error(f"Catalogue query failed: {exc}")
                    return
                events += events_from_catalog(cat)
            if bar is not None:
                bar.empty()
        if unreadable:
            st.warning(f"{provider} returned no readable event list for {unreadable} of "
                       f"{len(windows)} request(s). This usually indicates that no event "
                       f"above M {mmin:g} occurred in the requested period. Another "
                       "catalogue may be selected.")
    seen = set()
    unique = []
    for ev in events:
        k = (ev["event_id"], round(ev["latitude"], 2), round(ev["longitude"], 2))
        if k not in seen:
            seen.add(k)
            unique.append(ev)
    matched, notes = match_records_to_events(need, stations, unique)
    it = iter(matched)
    for i, r in enumerate(rows):
        if r.get("baz") is None:
            rows[i] = next(it)
    for n in notes:
        st.success(n)


def _upload_table_and_ingest(project: RFProject, staging: Path, rows) -> None:
    import pandas as pd

    from modules.receiver_function.core import rf_import

    cols = ["file", "network", "station", "event_id", "origin_time", "magnitude",
            "distance_deg", "baz", "rayp", "depth_km"]
    df = pd.DataFrame([{k: r.get(k) for k in cols} | {"note": r.get("_match", "")}
                       for r in rows])
    st.caption("Check the matches. Back-azimuth, ray parameter (s/km), origin time and "
               "magnitude can be edited by hand if a catalogue match is wrong.")
    ed = st.data_editor(df, hide_index=True, **S.WIDE, key=P + "up_editor",
                        disabled=["file", "network", "station", "note"])
    for r, (_i, e) in zip(rows, ed.iterrows()):
        for k in ("event_id", "origin_time", "magnitude", "distance_deg", "baz", "rayp",
                  "depth_km"):
            v = e[k]
            r[k] = None if (v is None or (isinstance(v, float) and np.isnan(v))) else v
    ready = [r for r in rows if r.get("baz") is not None and r.get("origin_time")]
    existing = {(t["network"], t["station"], t["event_code"])
                for t in S.read_traces(S.catalog_token(project.root))}
    dup = [r for r in ready if (str(r["network"]).upper(), str(r["station"]).upper(),
                                str(r["event_id"])) in existing]
    if dup:
        st.info(f"{len(dup)} of these are already in the project and will be updated, "
                "not duplicated.")
    if st.button(f"Ingest {len(ready)} record(s) into the project", type="primary",
                 disabled=not ready):
        clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in ready]
        rf_import.write_manifest(staging, clean)
        rep = rf_import.ingest_trace_bundle(staging, project, source_label="upload")
        counts: Dict[str, int] = {}
        for r in clean:
            code = f"{str(r['network']).upper()}.{str(r['station']).upper()}"
            counts[code] = counts.get(code, 0) + 1
        shown = max(counts, key=counts.get)
        values: Dict[str, Any] = {"station": shown}
        if any(k.startswith("stations_") for k in os.listdir(Path(project.root) / "cache")):
            values["remove_response"] = True
        _defer(**values)
        st.session_state[P + "up_flash"] = (
            f"{rep.summary()} Station {shown} is now selected in the sidebar"
            + (f" ({len(counts)} stations ingested)." if len(counts) > 1 else "."))
        st.rerun()


def _demo_block(project: RFProject) -> None:
    from modules.receiver_function.core.demo_project import create_demo_project

    st.subheader("Synthetic demo dataset")
    st.write("Two synthetic stations with known crusts — **XD.DEMO1: H = 32 km, "
             "κ = 1.74** and **XD.DEMO2: H = 38 km, κ = 1.78** — with 14 events each, some "
             "deliberately noisy. Run the complete workflow and verify that tab 4 recovers "
             "these values; this constitutes the installation test.")
    other = [t for t in project.list_traces() if t.get("source") != "demo"]
    if other:
        st.warning("This project already holds real records. Generate the demo in its own "
                   "folder (for example `.../RF_DEMO`) so the synthetic stations do not mix with "
                   "your data.")
        return
    if st.button("Generate the demo dataset", type="primary"):
        with st.spinner("Building synthetic records..."):
            info = create_demo_project(project.root)
        # re-read project.yaml (the demo turned response removal off) on the next run
        _defer(reinit=True, station="XD.DEMO1")
        st.toast(f"{info.get('n_ingested', 0)} records across "
                 f"{info.get('n_stations', 0)} stations.")
        st.rerun()


def _example_block(project: RFProject) -> None:
    from utils import examples

    st.subheader("Example data: a real station")
    if not examples.available("rf"):
        st.error("The example data are not installed (sample_data/receiver_function_XI_RAYN).")
        return
    ref = examples.reference("rf").get("application_result", {})
    st.write(f"**{examples.RF_TITLE}.** Raw three-component records from P − 60 s to "
             "P + 150 s, with the station's StationXML, so the whole workflow runs on "
             "real data with no download: response removal, rotation, deconvolution, "
             "quality control, review and H–κ.")
    if ref:
        st.write(f"With the settings stored in the project, tab 4 gives **H = "
                 f"{ref.get('H_km', 0):.1f} km** and **κ = {ref.get('vp_vs', 0):.3f}** from "
                 f"{ref.get('n_rfs', 0)} accepted receiver functions; a Moho near 40 km "
                 "beneath Ar Rayn was reported by Park and Levin (2000).")
    st.caption("Data: " + examples.CITATIONS[2])
    other = [t for t in project.list_traces() if t.get("source") not in ("example",)]
    if other:
        st.warning("This project already holds other records. Load the example into its "
                   "own folder (for example `.../RF_EXAMPLE`) so the stations do not mix.")
        return
    if st.button("Load the example data", type="primary", key=P + "example_load"):
        with st.spinner("Importing 275 records..."):
            info = examples.create_rf_example_project(project.root)
        _defer(reinit=True, station="XI.RAYN")
        st.toast(f"{info.get('n_ingested', 0)} records imported for XI.RAYN.")
        st.rerun()


def _radial_rf_rows(token: Tuple[Any, ...], net: str, code: str) -> List[Dict[str, Any]]:
    """Catalogue rows of the radial receiver functions of one station for the current
    method and Gaussian width, without their samples."""
    return [r for r in S.read_rfs(token, net, code, g("method"), float(g("gauss_a")))
            if str(r.get("component")) in ("R", "Q")]


@st.cache_data(show_spinner=False, max_entries=8)
def _traces_with_events_cached(token: Tuple[Any, ...], net: str,
                               code: str) -> List[Dict[str, Any]]:
    """:func:`_traces_with_events`, re-read only when the catalogue changes."""
    return _traces_with_events(RFProject(token[0]), net, code)


def _coverage_block(project: RFProject, sta: Optional[Tuple[str, str]]) -> None:
    import pandas as pd

    if sta is None:
        st.info("No records in this project yet.")
        return
    net, code = sta
    token = S.catalog_token(project.root)
    rows = _traces_with_events_cached(token, net, code)
    st.subheader(f"Coverage of the records in the project — {net}.{code}")
    if not rows:
        st.info("No records for this station.")
        return
    slat, slon = rows[0].get("st_lat"), rows[0].get("st_lon")
    rfs = _radial_rf_rows(token, net, code)
    rf_state = {int(r["trace_id"]): ("accepted" if r["accepted"] else "rejected") for r in rfs}
    ev = []
    for r in rows:
        la, lo = r.get("ev_lat"), r.get("ev_lon")
        if (la is None or lo is None) and None not in (slat, slon, r.get("baz"),
                                                        r.get("distance_deg")):
            la, lo = _dest(slat, slon, r["baz"], r["distance_deg"])
        ev.append({"id": int(r["id"]), "include": r.get("status") != "excluded",
                   "label": f"{r.get('event_code')}", "lat": la, "lon": lo,
                   "mag": r.get("magnitude"), "dist": r.get("distance_deg"),
                   "baz": r.get("baz")})
    df = pd.DataFrame([{"Include": e["include"], "Event": e["label"],
                        "Origin time": str(r.get("origin_time"))[:19],
                        "M": r.get("magnitude"),
                        "Δ (°)": None if r.get("distance_deg") is None else round(r["distance_deg"], 1),
                        "BAZ (°)": None if r.get("baz") is None else round(r["baz"], 0),
                        "p (s/km)": r.get("rayp"),
                        "RF": rf_state.get(int(r["id"]), "—")}
                       for e, r in zip(ev, rows)])
    c1, c2 = st.columns([1.15, 1])
    with c2, _panel():
        ed = st.data_editor(df, hide_index=True, height=420, key=P + "cov_editor",
                            disabled=[c for c in df.columns if c != "Include"],
                            **S.WIDE)
        new = ed["Include"].tolist()
        changed_ex = [e["id"] for e, n in zip(ev, new) if e["include"] and not n]
        changed_in = [e["id"] for e, n in zip(ev, new) if not e["include"] and n]
        if changed_ex or changed_in:
            if st.button(f"Apply: exclude {len(changed_ex)}, re-include {len(changed_in)}",
                         type="primary"):
                _set_excluded(project, changed_ex, True)
                _set_excluded(project, changed_in, False)
                st.rerun()
        else:
            st.caption("Untick events to exclude them from processing and stacking.")
    with c1, _panel():
        if slat is not None and slon is not None:
            C.geo_map(lambda: C.cached_figure("cov_map_gmt", C.coverage_map_gmt, slat, slon,
                                              f"{net}.{code}", ev),
                      lambda: C.cached_figure("cov_map", C.coverage_map, slat, slon,
                                              f"{net}.{code}", ev),
                      key=P + "cov_map", config=_geo_config(), border=False)
        else:
            st.info("The station has no coordinates (upload its StationXML) so the map "
                    "cannot be drawn.")
    fig, gap = C.cached_figure("cov_polar", C.baz_polar, ev)
    c3, c4 = st.columns([1.15, 1])
    with c3, _panel():
        C.plotly(fig, key=P + "cov_polar", border=False)
    with c4, _panel():
        _coverage_verdict(ev, gap)
        missing = sum(1 for e in ev if e["baz"] is None)
        if missing:
            st.error(f"{missing} record(s) have no back-azimuth and cannot be rotated. "
                     "Re-import them with their events (Upload: 'Find the events').")


# ===========================================================================
# Tab 2 — Pre-processing & rotation
# ===========================================================================


def _rec_label(r: Dict[str, Any]) -> str:
    m = r.get("magnitude")
    d = r.get("distance_deg")
    b = r.get("baz")
    return (f"{str(r.get('origin_time'))[:16]}  ·  M{m if m is not None else '?'}  ·  "
            f"Δ {d:.0f}°  ·  BAZ {b:.0f}°" if d is not None and b is not None
            else f"{r.get('event_code')}  (no geometry)")


def _tab_preprocess(project: RFProject, sta: Optional[Tuple[str, str]]) -> None:
    if sta is None:
        st.info("Bring records in with tab 1 first.")
        return
    rows = [r for r in project.list_traces(network=sta[0], station=sta[1])
            if r.get("status") != "excluded"]
    if not rows:
        st.info("No included records for this station.")
        return
    c = st.columns([1.3, 1.3, 1.5, 1.5, 0.9, 0.9])
    c[0].number_input("Bandpass low (Hz)", 0.001, 10.0, step=0.01, format="%.3f",
                      key=P + "band_lo")
    c[1].number_input("Bandpass high (Hz)", 0.01, 20.0, step=0.1, format="%.2f",
                      key=P + "band_hi")
    c[2].number_input("Window start (s rel. P)", -120.0, -1.0, step=1.0, format="%.0f",
                      key=P + "win_pre")
    c[3].number_input("Window end (s rel. P)", 10.0, 600.0, step=5.0, format="%.0f",
                      key=P + "win_post")
    c[4].selectbox("Rotation", ("ZRT", "LQT"), key=P + "rotation")
    c[5].selectbox("Resample (Hz)", (10.0, 20.0, 40.0, 50.0), key=P + "rate")
    if g("band_lo") >= g("band_hi"):
        st.error("The low corner must be below the high corner.")
        return
    if g("band_hi") >= 0.5 * g("rate"):
        st.error("The upper bandpass corner must be below Nyquist (half the resampling "
                 "rate).")
        return
    if _response_blocked(project, "pre"):
        return

    ids = [int(r["id"]) for r in rows]
    if g("rec") not in ids:
        st.session_state[P + "rec"] = ids[0]
    lab = {int(r["id"]): _rec_label(r) for r in rows}
    c = st.columns([3, 1.2, 1.6])
    c[0].selectbox("Record", ids, key=P + "rec", format_func=lab.get)
    show_rot = c[1].toggle("Show rotated", value=True, key=P + "show_rot")
    off = c[2].number_input("Back-azimuth correction (°)", -180, 180, 0, 1, key=P + "baz_off",
                      help="Adds an angle to the catalogue back-azimuth before rotating. "
                           "Use it to test a misoriented horizontal sensor: the appropriate "
                           "correction minimises P energy on T.")
    token = S.catalog_token(project.root)
    inv = S.inventory_token(project.root)
    pre = C.preprocess_params(project)
    try:
        rot = C.prepared(token, int(g("rec")), json.dumps(pre.as_dict(), sort_keys=True),
                         float(off), inv)
        raw = C.prepared(token, int(g("rec")),
                         json.dumps(C.preprocess_params(project, "ZNE").as_dict(),
                                    sort_keys=True), 0.0, inv)
    except Exception as exc:                                     # noqa: BLE001
        st.error(f"This record could not be prepared: {exc}")
        return
    ratio = _t_over_r(rot)
    m = st.columns(5)
    C.metric(m[0], "BAZ used", f"{rot['baz']:.1f}°")
    C.metric(m[1], "Distance", f"{rot['distance_deg']:.1f}°")
    C.metric(m[2], "Ray parameter", f"{rot['rayp']:.4f} s/km")
    C.metric(m[3], "SNR (peak/noise)", f"{_snr(project, rot):.1f}")
    C.metric(m[4], "T/R energy, 0–5 s", f"{ratio:.2f}" if np.isfinite(ratio) else "—",
                help="Low (< 0.3) for a correctly oriented sensor over flat layers.")
    if g("remove_response"):
        st.success("Instrument response **removed** with the project's StationXML "
                   "(output: ground velocity). The downloaded files keep the raw counts; "
                   "the correction is applied here, every time a record is prepared.")
    else:
        st.warning("Instrument response **not removed** (raw counts). Appropriate for synthetic "
                   "or already-corrected data; for raw FDSN data tick *Remove instrument "
                   "response* in the sidebar.")
    for n in rot["notes"]:
        st.caption("• " + n)
    C.plotly(C.components_figure(raw, rot, show_rot), key=P + "comp_fig",
             caption="Left: the three recorded components after instrument correction, "
                     "filtering and rotation to true north/east. Right: the same record "
                     "rotated to Z (vertical), R (radial, pointing away from the "
                     "earthquake) and T (transverse). The dashed line is the predicted P "
                     "arrival. A good record shows a clear P pulse at 0 s on Z and R, and "
                     "little P energy on T.")
    with st.expander("Sensor orientation check (scan the back-azimuth correction)"):
        _orientation_scan(raw)

    st.divider()
    _snr_screen(project, sta, rows, pre)


def _t_over_r(rec: Dict[str, Any]) -> float:
    comps = rec["components"]
    if "T" not in comps or not ("R" in comps or "Q" in comps):
        return float("nan")
    r = comps.get("R", comps.get("Q"))
    k = (rec["time"] >= -1.0) & (rec["time"] <= 5.0)
    er = float(np.sum(r[k] ** 2))
    return float(np.sum(comps["T"][k] ** 2)) / er if er > 0 else float("nan")


def _snr(project: RFProject, rec: Dict[str, Any]) -> float:
    from modules.receiver_function.core.qc import peak_signal_to_noise

    thr = C.qc_thresholds(project)
    try:
        return float(peak_signal_to_noise(rec["components"][rec["parent"]], rec["dt"],
                                          rec["arrival_index"], thr.snr_noise_seconds,
                                          thr.snr_signal_seconds))
    except Exception:                                            # noqa: BLE001
        return float("nan")


def _orientation_scan(raw: Dict[str, Any]) -> None:
    import plotly.graph_objects as go

    comps = raw["components"]
    if not all(k in comps for k in ("N", "E")):
        st.info("Needs the N and E components.")
        return
    k = (raw["time"] >= -1.0) & (raw["time"] <= 5.0)
    n, e = comps["N"][k], comps["E"][k]
    offs = np.arange(-90, 91, 2)
    ratios = []
    for o in offs:
        b = np.radians(raw["baz"] + o)
        r = -e * np.sin(b) - n * np.cos(b)
        t = -e * np.cos(b) + n * np.sin(b)
        ratios.append(np.sum(t ** 2) / max(np.sum(r ** 2), 1e-30))
    ratios = np.array(ratios)
    best = int(offs[int(np.argmin(ratios))])
    fig = go.Figure(go.Scatter(x=offs, y=ratios, mode="lines+markers", marker=dict(size=4)))
    fig.add_vline(x=best, line=dict(dash="dash", color=C.POS))
    fig.update_layout(height=260, margin=dict(l=40, r=10, t=10, b=40),
                      xaxis_title="correction added to the back-azimuth (°)",
                      yaxis_title="T/R energy")
    C.plotly(fig, key=P + "orient_fig",
             caption="Energy on T relative to R in the first 5 s after P, for each trial "
                     "correction added to the back-azimuth.")
    st.caption(f"Minimum at {best:+d}° for this event. A single event is not conclusive; a "
               "consistent offset over many events of different back-azimuths indicates "
               "a misoriented sensor.")


def _snr_screen(project: RFProject, sta: Tuple[str, str], rows: List[Dict[str, Any]],
                pre: Any) -> None:
    import plotly.graph_objects as go

    st.subheader("Signal-to-noise screen")
    c = st.columns([2, 1.3])
    c[0].number_input("Minimum SNR (peak of P over noise RMS, parent component)", 1.0,
                      50.0, step=0.5, format="%.1f", key=P + "min_snr",
                help="Also used by the automatic QC during deconvolution.")
    pre_json = json.dumps(pre.as_dict(), sort_keys=True)
    store_key = (str(project.root), f"{sta[0]}.{sta[1]}", pre_json)
    snrs: Dict[int, float] = st.session_state.get(P + "snr", {}).get(store_key, {})
    if c[1].button(f"Measure SNR on all {len(rows)} records", **S.WIDE):
        token = S.catalog_token(project.root)
        inv = S.inventory_token(project.root)
        bar = st.progress(0.0)
        snrs = {}
        for i, r in enumerate(rows, 1):
            try:
                rec = C.prepared(token, int(r["id"]), pre_json, 0.0, inv)
                snrs[int(r["id"])] = _snr(project, rec)
            except Exception:                                    # noqa: BLE001
                snrs[int(r["id"])] = float("nan")
            bar.progress(i / len(rows))
        bar.empty()
        st.session_state.setdefault(P + "snr", {})[store_key] = snrs
    if not snrs:
        st.caption("Measure first; records below the threshold can then be excluded in "
                   "a single step.")
        return
    thr = float(g("min_snr"))
    lab = {int(r["id"]): str(r.get("event_code")) for r in rows}
    items = sorted(snrs.items(), key=lambda kv: (np.nan_to_num(kv[1], nan=-1)))
    low = [i for i, v in items if not np.isfinite(v) or v < thr]
    fig = go.Figure(go.Bar(x=[lab.get(i, i) for i, _ in items],
                           y=[np.nan_to_num(v) for _, v in items],
                           marker_color=[C.MUTED if (not np.isfinite(v) or v < thr) else C.NEG
                                         for _, v in items]))
    fig.add_hline(y=thr, line=dict(color=C.POS, dash="dash"))
    fig.update_layout(height=280, margin=dict(l=40, r=10, t=10, b=60), yaxis_title="SNR",
                      xaxis=dict(showticklabels=len(items) <= 40))
    C.plotly(fig, key=P + "snr_fig",
             caption="Signal-to-noise ratio of every record; grey bars fall below the "
                     "threshold (dashed red line).")
    active = {int(r["id"]) for r in rows}
    low_active = [i for i in low if i in active]
    done = st.session_state.pop(P + "snr_excluded_msg", None)
    if done:
        st.success(done)
    st.markdown(f"**{len(low_active)}** of {len(active)} record(s) in use are below "
                f"SNR {thr:g}.")
    if low_active and st.button(f"Exclude the {len(low_active)} record(s) below SNR {thr:g}",
                                type="primary"):
        _set_excluded(project, low_active, True,
                      reason=f"event excluded: below SNR {thr:g}")
        C.save_settings(project)
        st.session_state[P + "snr_excluded_msg"] = (
            f"{len(low_active)} record(s) below SNR {thr:g} were excluded; "
            f"{len(active) - len(low_active)} record(s) remain in use.")
        st.rerun()


# ===========================================================================
# Tab 3 — Deconvolution & QC
# ===========================================================================


@st.cache_data(show_spinner=False, max_entries=16)
def _transverse(token, trace_ids: Tuple[int, ...], pre_json: str, dec_json: str,
                inv_token) -> List[Dict[str, Any]]:
    from modules.receiver_function.core.deconv import deconvolve

    dec = json.loads(dec_json)
    out = []
    for tid in trace_ids:
        try:
            rec = C.prepared(token, tid, pre_json, 0.0, inv_token)
        except Exception:                                        # noqa: BLE001
            continue
        if "T" not in rec["components"]:
            continue
        res = deconvolve(rec["components"]["T"], rec["components"][rec["parent"]],
                         rec["dt"], method=dec["method"], gauss_a=dec["gauss_a"],
                         tshift=dec["tshift"], water_level=dec["water_level"],
                         max_iterations=dec["max_iterations"],
                         min_improvement=dec["min_improvement"],
                         time_bandwidth=dec["time_bandwidth"], n_tapers=dec["n_tapers"],
                         damping=dec["damping"])
        out.append({"trace_id": tid, "rf": np.asarray(res.rf, float),
                    "t": np.asarray(res.time, float), "baz": rec["baz"],
                    "rayp": rec["rayp"], "distance_deg": rec["distance_deg"]})
    return out


def _tab_deconv(project: RFProject, sta: Optional[Tuple[str, str]]) -> None:
    from modules.receiver_function.core.batch import run_batch

    if sta is None:
        st.info("Bring records in with tab 1 first.")
        return
    net, code = sta
    traces = project.list_traces(network=net, station=code)
    n_in = sum(1 for t in traces if t.get("status") != "excluded")
    dec = C.deconv_params()
    st.markdown(f"**{METHODS[dec.method]}**, Gaussian a = {dec.gauss_a:g}, bandpass "
                f"{g('band_lo'):g}–{g('band_hi'):g} Hz, {g('rotation')}, "
                f"SNR ≥ {g('min_snr'):g}. Change these in the sidebar and tab 2.")
    if _response_blocked(project, "dec"):
        return
    n_sta = len(project.list_stations())
    scope = "This station"
    if n_sta > 1:
        scope = st.radio("Process", ("This station", f"All {n_sta} stations in the project"),
                         horizontal=True, key=P + "dec_scope",
                         help="All stations: every station is deconvolved with the same "
                              "settings, which a CCP cross-section (tab 5) needs.")
    every = scope != "This station"
    n_all = sum(1 for t in project.list_traces() if t.get("status") != "excluded")
    label = (f"Run deconvolution — all {n_sta} stations ({n_all} records)" if every
             else f"Run deconvolution — {net}.{code} ({n_in} records)")
    if st.button(label, type="primary", disabled=(n_all if every else n_in) == 0):
        C.save_settings(project)
        bar = st.progress(0.0, text="starting")
        try:
            rep = run_batch(project, preprocess_params=C.preprocess_params(project),
                            deconv_params=dec, thresholds=C.qc_thresholds(project),
                            network=None if every else net,
                            station=None if every else code,
                            inventory=S.project_inventory(project),
                            progress=lambda f, m: bar.progress(min(max(float(f), 0.), 1.),
                                                               text=m))
        except Exception as exc:                                 # noqa: BLE001
            bar.empty()
            st.error(f"The run stopped: {exc}")
            return
        bar.empty()
        st.session_state[P + "last_run"] = (rep.summary(), rep.failure_reasons(),
                                            list(rep.warnings))
        st.rerun()
    if st.session_state.get(P + "last_run"):
        summary, reasons, warns = st.session_state[P + "last_run"]
        st.success(summary)
        for w in warns:
            st.caption("• " + w)
        if reasons:
            with st.expander("Why some records failed"):
                st.dataframe([{"reason": k, "count": v} for k, v in reasons.items()],
                             hide_index=True, **S.WIDE)

    token = S.catalog_token(project.root)
    rfs = C.station_rfs(token, net, code, dec.method, float(dec.gauss_a))
    if not rfs:
        st.info("No receiver functions for these settings yet — run the deconvolution.")
        return
    n_acc = sum(1 for r in rfs if r["accepted"])
    n_man = sum(1 for r in rfs if not r["accepted"] and r["actor"] == "user")
    m = st.columns(4)
    C.metric(m[0], "Computed", len(rfs))
    C.metric(m[1], "Accepted", n_acc)
    C.metric(m[2], "Rejected by QC", len(rfs) - n_acc - n_man)
    C.metric(m[3], "Rejected by you", n_man)

    st.markdown("**Receiver-function gather**")
    c = st.columns([1.7, 1.5, 1.0, 1.0, 1.0])
    mode = c[0].radio("Display", ("Back-azimuth bins", "Individual traces", "Image"),
                      horizontal=True, key=P + "g_mode",
                      help="Bins: the accepted RFs stacked in back-azimuth bins -- the "
                           "clearest view of a station. Individual traces: every RF, "
                           "rejected ones dotted. Image: every RF as a colour row.")
    if mode == "Back-azimuth bins":
        width = c[1].number_input("Bin width (°)", 2.0, 60.0, 10.0, 1.0, format="%.0f",
                                  key=P + "g_bin")
        sort_by, show_rej = "baz", False
    else:
        sort_by = c[1].radio("Order by", ("baz", "distance", "ray parameter"),
                             horizontal=True, key=P + "g_sort")
        show_rej = st.checkbox("Show rejected", True, key=P + "g_rej")
    tmax = c[2].number_input("Time to (s)", 5.0, 120.0, 25.0, 1.0, format="%.0f",
                             key=P + "g_tmax")
    gain = c[3].number_input("Gain", 0.1, 5.0, 1.0, 0.1, format="%.1f", key=P + "g_gain")
    per_trace = c[4].checkbox("Normalise each trace", True, key=P + "g_norm",
                              help="Scale every trace to its own maximum (as in most RF "
                                   "software). Untick to keep true relative amplitudes.")
    acc_rows = [r for r in rfs if r["accepted"]]
    top = None
    if acc_rows:
        t_ax = acc_rows[0]["t"]
        top = (t_ax, np.mean([np.interp(t_ax, r["t"], r["rf"], left=0, right=0)
                              for r in acc_rows], axis=0), len(acc_rows))
    if mode == "Back-azimuth bins":
        rows_plot = C.bin_by_baz(rfs, float(width))
        title = f"Radial RFs stacked in {width:g}° back-azimuth bins — {net}.{code}"
        ylab = "back-azimuth bin centre (°) · number of RFs"
        cap = ("Each row is the average of the accepted RFs whose back-azimuth falls in "
               "that bin (label: bin centre · number of RFs); the top trace is the stack "
               "of all accepted RFs. Red = positive, blue = negative. Expect a large red "
               "direct P at 0 s and, for a ~40 km crust, the red Moho conversion Ps near "
               "4.5–5.5 s and its multiples near 15 s (PpPs, red) and 19 s (PsPs, blue).")
    else:
        rows_plot = rfs
        title = f"Radial receiver functions — {net}.{code}"
        ylab = None
        cap = ("Every receiver function, ordered as chosen; rejected ones are dotted grey. "
               "The top trace is the stack of the accepted RFs.")
    C.plotly(C.cached_figure("gather", C.gather_figure, rows_plot, sort_by, tmax,
                             "Image" if mode == "Image" else "Wiggles", show_rej, gain,
                             title, per_trace=per_trace, ylabel=ylab, top=top),
             key=P + "gather", caption=cap)

    if st.toggle("Transverse receiver functions (QC for dipping layers / anisotropy)",
                 key=P + "show_T"):
        pre = C.preprocess_params(project)
        if pre.rotation != "ZRT" and pre.rotation != "LQT":
            st.info("Needs a ZRT or LQT rotation.")
        else:
            with st.spinner("Deconvolving T by the parent component..."):
                tr = _transverse(token, tuple(int(r["trace_id"]) for r in rfs),
                                 json.dumps(pre.as_dict(), sort_keys=True),
                                 json.dumps(dec.as_dict(), sort_keys=True),
                                 S.inventory_token(project.root))
            acc = {int(r["trace_id"]): bool(r["accepted"]) for r in rfs}
            code_of = {int(r["trace_id"]): r.get("event_code") for r in rfs}
            trows = [{**t, "accepted": acc.get(t["trace_id"], True),
                      "event_code": code_of.get(t["trace_id"])} for t in tr]
            if mode == "Back-azimuth bins":
                trows = C.bin_by_baz(trows, float(width))
            C.plotly(C.cached_figure("gather_T", C.gather_figure, trows, sort_by, tmax,
                                     "Image" if mode == "Image" else "Wiggles", show_rej,
                                     gain, f"Transverse receiver functions — {net}.{code}",
                                     per_trace=False, ylabel=ylab),
                     key=P + "gather_T",
                     caption="Transverse RFs on the same display, drawn at their TRUE size "
                             "relative to each other (not normalised per trace). Over flat, "
                             "isotropic layers T is near zero. Coherent T arrivals whose "
                             "polarity flips with back-azimuth (every 180° for a dipping "
                             "interface, every 90° for anisotropy) are signal; T energy "
                             "confined to single traces indicates a poor-quality record.")

    st.divider()
    _trace_killer(project, rfs)


def _toggle_rf(root: str, rf_id: int, accepted: bool) -> None:
    """Button callback: write the decision and remember it for this session's view."""
    RFProject(root).record_decision(Decision(rf_id=int(rf_id), accepted=bool(accepted),
                                             reason="manual trace review", actor="user"))
    st.session_state.setdefault(P + "k_over", {})[int(rf_id)] = bool(accepted)


_REVIEW_GUIDE = """
**What a good radial receiver function looks like**

1. **A clear positive (red) pulse at 0 s** — the direct P wave. It should be the
   largest arrival on the trace. A trace that starts with a *negative* pulse, or has no
   pulse at 0 s, should be rejected (wrong polarity/orientation, or the P arrival was missed).
2. **Converted phases after it** — for a ~40 km crust, a positive Moho Ps at about
   4.5–5.5 s, then smaller multiples (PpPs ≈ 15 s, positive; PsPs ≈ 19 s, negative).
3. **A quiet, short trace** — little energy before 0 s and no long train of equal-sized
   oscillations (*ringing*).

**Exclude** a trace when:
- the pulse at 0 s is missing, negative, or smaller than later arrivals;
- it rings (sinusoidal oscillation to the end of the window);
- it is clearly out of character with its back-azimuth neighbours (sort by baz and
  compare with the traces either side);
- its variance reduction (VR) is low (below ~70 %): the deconvolution could not explain
  the radial component.

**Do not** exclude a trace only because a later arrival differs from the others — real
structure (dipping layers, anisotropy) changes later arrivals with back-azimuth.
Assess the P pulse and the noise, not the agreement of the trace with the expected result.
"""


@C.fragment
def _trace_killer(project: RFProject, rfs: List[Dict[str, Any]]) -> None:
    st.subheader("Trace review")
    with st.expander("How to decide which traces to keep — read this first"):
        st.markdown(_REVIEW_GUIDE)
    over: Dict[int, bool] = st.session_state.setdefault(P + "k_over", {})
    rows = [dict(r, accepted=over.get(int(r["id"]), bool(r["accepted"]))) for r in rfs]
    c = st.columns([2, 1, 1, 1])
    show = c[0].radio("Show", ("All", "Accepted", "Rejected"), horizontal=True,
                      key=P + "k_show")
    per = c[1].selectbox("Per page", (12, 24, 48), key=P + "k_per")
    rows = sorted(rows, key=lambda r: r.get("baz") or 0.0)
    if show == "Accepted":
        rows = [r for r in rows if r["accepted"]]
    elif show == "Rejected":
        rows = [r for r in rows if not r["accepted"]]
    pages = max(1, int(np.ceil(len(rows) / per)))
    page = c[2].number_input("Page", 1, pages, 1, key=P + "k_page") if pages > 1 else 1
    if c[3].button("Refresh gather & counts", **S.WIDE,
                   help="Your decisions are saved at once; this redraws the gather above."):
        C.rerun_app()
    chunk = rows[(page - 1) * per: page * per]
    tmax = float(st.session_state.get(P + "g_tmax", 25.0))
    root = str(project.root)
    for start in range(0, len(chunk), 4):
        cols = st.columns(4)
        for col, r in zip(cols, chunk[start:start + 4]):
            with col.container(border=True):
                state = "✅ accepted" if r["accepted"] else "⛔ rejected"
                st.markdown(f"**{r.get('event_code')}** · BAZ {r.get('baz', 0):.0f}° · "
                            f"Δ {r.get('distance_deg') or 0:.0f}°")
                C.plotly(C.thumb_figure(r, tmax), key=f"{P}thumb_{r['id']}", border=False,
                         config={"displayModeBar": False, "staticPlot": True})
                vr = r.get("variance_reduction")
                st.caption(f"{state} · VR {vr:.0f}%" if vr is not None else state)
                if not r["accepted"] and r.get("reason") and int(r["id"]) not in over:
                    st.caption(f"↳ {r['actor'] or 'auto'}: {str(r['reason'])[:90]}")
                st.button("Exclude" if r["accepted"] else "Keep",
                          key=f"{P}kill_{r['id']}", **S.WIDE,
                          type="secondary" if r["accepted"] else "primary",
                          on_click=_toggle_rf, args=(root, int(r["id"]),
                                                     not r["accepted"]))


# ===========================================================================
# Tab 4 — H-kappa stacking & results
# ===========================================================================


@st.cache_data(show_spinner=False, max_entries=32)
def _phase_grids(token, net: str, code: str, method: str, gauss_a: float,
                 rf_ids: Tuple[int, ...], grid_json: str):
    from modules.receiver_function.core import hk as hkm

    rfs = C.station_rfs(token, net, code, method, gauss_a)
    keep = set(rf_ids)
    traces = [hkm.RFTrace(data=r["rf"], time=r["t"], rayp=float(r["rayp"]))
              for r in rfs if int(r["id"]) in keep]
    params = hkm.HKParameters(**json.loads(grid_json))
    return params.h_axis(), params.k_axis(), hkm.phase_grids(traces, params)


def _tab_hk(project: RFProject, sta: Optional[Tuple[str, str]]) -> None:
    if sta is None:
        st.info("Bring records in with tab 1 first.")
        return
    net, code = sta
    token = S.catalog_token(project.root)
    rfs = C.station_rfs(token, net, code, g("method"), float(g("gauss_a")))
    acc = [r for r in rfs if r["accepted"] and r.get("rayp") and np.isfinite(r["rayp"])]
    if len(acc) < 3:
        st.info(f"{len(acc)} accepted receiver function(s) with a ray parameter at "
                f"a = {g('gauss_a'):g} ({g('method')}). H–κ needs several; run tab 3 "
                "first, or check that these are the settings you processed with.")
        return
    with st.expander("Search grid and crustal Vp", expanded=False):
        c = st.columns(5)
        c[0].number_input("H min (km)", 5.0, 80.0, step=1.0, key=P + "h_min")
        c[1].number_input("H max (km)", 10.0, 120.0, step=1.0, key=P + "h_max")
        c[2].number_input("κ min", 1.5, 2.0, step=0.01, key=P + "k_min")
        c[3].number_input("κ max", 1.6, 2.3, step=0.01, key=P + "k_max")
        c[4].number_input("Vp (km/s)", 5.5, 7.5, step=0.05, key=P + "vp",
                          help="Average crustal P velocity. H trades off with it "
                               "(about 0.6 km per 0.1 km/s for a 30-40 km crust); "
                               "κ is only weakly affected.")
    _hk_live(project, net, code, acc)
    st.divider()
    _hk_finalise(project, net, code, len(acc))


def _tab_hk_and_save(project: RFProject, sta: Optional[Tuple[str, str]]) -> None:
    _tab_hk(project, sta)
    if sta is not None:
        st.divider()
        _rf_save_all(project, sta)


def _rf_save_all(project: RFProject, sta: Tuple[str, str]) -> None:
    """One button that writes everything for this station into a folder (and a ZIP)."""
    from modules.mechanism.bulk_save import default_base, render_save_block, safe_name, write_items
    from modules.receiver_function.ui import bulk as rf_bulk

    net, code = sta
    method, a = g("method"), float(g("gauss_a"))
    hk_now = st.session_state.get(P + "hk_res", {}).get(f"{net}.{code}")
    if hk_now and (hk_now["row"].get("method") != method
                   or abs(float(hk_now["row"].get("gauss_a", -1)) - a) > 1e-9):
        hk_now = None
    try:
        hk_params = C.hk_params()
    except Exception:                                            # noqa: BLE001
        hk_params = None
    render_save_block(
        st, key=P + "rf", title="Save all results", subfolder=f"{net}.{code}",
        default_base_dir=default_base("receiver_functions", Path(project.root).name),
        build_items=lambda: rf_bulk.build_items(project, net, code, method, a,
                                                hk_session=hk_now, hk_params=hk_params),
        caption=(f"Writes this station's results for {method}, a = {a:g}: the accepted "
                 "receiver functions (SAC and NumPy), their metadata, gathers by back-azimuth "
                 "and ray parameter, the moveout-corrected stack, the coverage plot, and the "
                 "H–κ result with its heatmap. If you have not pressed *Compute bootstrap "
                 "uncertainty* above, H–κ is computed at save time with the current settings "
                 "and marked as such in the CSV."),
        wide=S.WIDE)
    with st.expander("Every station in this project"):
        stations = [s_ for s_ in project.list_stations() if s_.get("n_rfs")]
        st.caption(f"{len(stations)} station(s) with receiver functions. Each gets its own "
                   "sub-folder, plus hk_results_all_stations.csv (every stored H–κ result) in "
                   "the project folder. H–κ is computed with the current settings for "
                   "stations without a result from this session; this takes a few seconds per station.")
        if st.button("💾 Save all stations", key=P + "rf_bulk_all", **S.WIDE):
            base = st.session_state.get(P + "rf_bulk_base_dir") or default_base(
                "receiver_functions", Path(project.root).name)
            bar = st.progress(0.0, text="starting ...")
            done = []
            for i, s_ in enumerate(stations):
                n_, c_ = s_["network"], s_["station"]
                bar.progress(i / max(1, len(stations)), text=f"{n_}.{c_}")
                hs = st.session_state.get(P + "hk_res", {}).get(f"{n_}.{c_}")
                if hs and (hs["row"].get("method") != method
                           or abs(float(hs["row"].get("gauss_a", -1)) - a) > 1e-9):
                    hs = None
                out = write_items(os.path.join(base, safe_name(f"{n_}.{c_}")),
                                  rf_bulk.build_items(project, n_, c_, method, a,
                                                      hk_session=hs, hk_params=hk_params))
                done.append((f"{n_}.{c_}", len(out["written"]), len(out["skipped"])))
            table = rf_bulk.project_hk_table(project)
            if table:
                os.makedirs(base, exist_ok=True)
                with open(os.path.join(base, "hk_results_all_stations.csv"), "w",
                          encoding="utf-8", newline="") as fh:
                    fh.write(table)
            bar.progress(1.0, text="done")
            st.success(f"{len(done)} station folder(s) written under `{base}`.")
            st.dataframe([{"station": a_, "files written": b_, "not written": c__}
                          for a_, b_, c__ in done], hide_index=True)


@C.fragment
def _hk_live(project: RFProject, net: str, code: str, acc: List[Dict[str, Any]]) -> None:
    from modules.receiver_function.core.hk import combine_phase_grids

    c = st.columns(3)
    c[0].number_input("w1 · Ps", 0.0, 1.0, step=0.05, format="%.2f", key=P + "w1")
    c[1].number_input("w2 · PpPs", 0.0, 1.0, step=0.05, format="%.2f", key=P + "w2")
    c[2].number_input("w3 · PsPs+PpSs", 0.0, 1.0, step=0.05, format="%.2f", key=P + "w3")
    w = (float(g("w1")), float(g("w2")), float(g("w3")))
    if sum(w) <= 0:
        st.error("At least one weight must be positive.")
        return
    grid = C.hk_params()
    grid_json = json.dumps({k: getattr(grid, k) for k in
                            ("h_min", "h_max", "h_step", "k_min", "k_max", "k_step", "vp")})
    try:
        h_ax, k_ax, grids = _phase_grids(S.catalog_token(project.root), net, code,
                                         g("method"), float(g("gauss_a")),
                                         tuple(int(r["id"]) for r in acc), grid_json)
    except ValueError as exc:
        st.error(str(exc))
        return
    stack = combine_phase_grids(grids, *w)
    i, j = np.unravel_index(int(np.argmax(stack)), stack.shape)
    h, k = float(h_ax[i]), float(k_ax[j])
    m = st.columns(4)
    C.metric(m[0], "Moho depth H", f"{h:.1f} km")
    C.metric(m[1], "Vp/Vs κ", f"{k:.3f}")
    C.metric(m[2], "Vs (crust)", f"{float(g('vp')) / k:.2f} km/s")
    C.metric(m[3], "Receiver functions", len(acc))
    edge = []
    if i in (0, len(h_ax) - 1):
        edge.append("H")
    if j in (0, len(k_ax) - 1):
        edge.append("κ")
    if edge:
        st.warning(f"The maximum lies on the edge of the {' and '.join(edge)} range: "
                   "widen the search grid.")
    example = (C.load_cfg(project).get("example") or {}).get("expected") or {}
    if example and f"{net}.{code}" == "XI.RAYN":
        st.info(f"Reference for the example: **H = {example.get('H_km', 0):.1f} km, "
                f"κ = {example.get('vp_vs', 0):.3f}** from {example.get('n_rfs', 0)} "
                f"receiver functions ({example.get('settings', '')}).")
    demo = C.load_cfg(project).get("demo_truth") or {}
    truth = demo.get(f"{net}.{code}") or demo.get(code)
    if truth:
        st.info(f"Demo ground truth for {net}.{code}: **H = {truth['H_km']} km, "
                f"κ = {truth['kappa']}**, built with crustal Vp = {truth['vp']:.2f} km/s. "
                f"Set Vp to {truth['vp']:.2f} under *Search grid* to compare like with like "
                "(H moves about 0.6 km per 0.1 km/s of Vp; κ changes very little).")
    c1, c2 = st.columns([1.05, 1])
    with c1:
        C.plotly(C.hk_figure(h_ax, k_ax, stack, h, k,
                                    title=f"H–κ stack — {net}.{code}"), key=P + "hk_fig",
                 caption="Zhu & Kanamori (2000) stack: for each trial crustal thickness H "
                         "and Vp/Vs ratio κ, the RF amplitudes at the predicted Ps, PpPs "
                         "and PsPs times are summed (weights w1, w2, w3). The cross marks "
                         "the maximum — the best-fitting crust. Red = high stack.")
    with c2:
        C.plotly(C.cached_figure("moveout", C.moveout_figure, acc, h, k, float(g("vp")),
                                         float(st.session_state.get(P + "g_tmax", 25.0))), key=P + "moveout_fig",
                 caption="Accepted RFs stacked in ray-parameter bins, with the arrival times "
                         "predicted by the best (H, κ): red Ps, orange PpPs, blue PsPs. "
                         "Each row stacks an equal number of RFs (label: mean ray "
                         "parameter · number of RFs). If the solution is correct, the dashed "
                         "lines run along coherent arrivals: Ps and PpPs on red, PsPs on blue.")


def _hk_finalise(project: RFProject, net: str, code: str, n: int) -> None:
    import pandas as pd

    from modules.receiver_function.core.batch import compute_hk

    st.subheader("Final result")
    if st.button("Compute bootstrap uncertainty and save the result", type="primary"):
        C.save_settings(project)
        with st.spinner("Bootstrap (resampling the receiver functions)..."):
            try:
                res, rid = compute_hk(project, code, C.hk_params(), method=g("method"),
                                      gauss_a=float(g("gauss_a")), network=net, store=True)
            except ValueError as exc:
                st.error(str(exc))
                return
        st.session_state.setdefault(P + "hk_res", {})[f"{net}.{code}"] = {
            "row": res.as_row(f"{net}.{code}") | {"method": g("method"),
                                                  "gauss_a": float(g("gauss_a")),
                                                  "w1": g("w1"), "w2": g("w2"), "w3": g("w3")},
            "h_axis": res.h_axis, "k_axis": res.k_axis, "stack": res.stack,
            "h": res.h, "k": res.kappa, "h_ci": res.h_ci, "k_ci": res.k_ci,
            "n": res.n_traces, "vp": res.vp, "warnings": list(res.warnings)}
    cur = st.session_state.get(P + "hk_res", {}).get(f"{net}.{code}")
    if cur:
        r = cur["row"]
        m = st.columns(4)
        C.metric(m[0], "H", f"{r['H_km']:.1f} km", f"95%: {r['H_lo']:.1f}–{r['H_hi']:.1f}",
                    delta_color="off", delta_arrow="off")
        C.metric(m[1], "κ", f"{r['kappa']:.3f}", f"95%: {r['kappa_lo']:.3f}–{r['kappa_hi']:.3f}",
                    delta_color="off", delta_arrow="off")
        C.metric(m[2], "Vs", f"{r['Vs_km_s']:.2f} km/s")
        C.metric(m[3], "n", r["n_rfs"])
        for w in cur["warnings"]:
            st.warning(w)
        c1, c2 = st.columns([1.05, 1])
        with c1:
            C.plotly(C.hk_figure(cur["h_axis"], cur["k_axis"], cur["stack"],
                                        cur["h"], cur["k"], (cur["h_ci"], cur["k_ci"]),
                                        f"Saved result — {net}.{code} (dashed: 95% bootstrap)"), key=P + "hk_final_fig")
        with c2:
            pdf = C.hk_pdf(cur["h_axis"], cur["k_axis"], cur["stack"], cur["h"], cur["k"],
                           cur["h_ci"], cur["k_ci"], f"{net}.{code}", cur["n"],
                           (float(r["w1"]), float(r["w2"]), float(r["w3"])), cur["vp"])
            st.download_button("Heatmap (vector PDF)", pdf,
                               file_name=f"hk_{net}.{code}.pdf", mime="application/pdf",
                               **S.WIDE)
            st.download_button("This result (CSV)", pd.DataFrame([r]).to_csv(index=False),
                               file_name=f"hk_{net}.{code}.csv", mime="text/csv",
                               **S.WIDE)
    saved = project.list_results(kind="hk")
    if saved:
        table = []
        for s in saved:
            p = s.get("payload") or json.loads(s.get("payload_json") or "{}")
            q = s.get("params") or json.loads(s.get("params_json") or "{}")
            table.append({"station": s.get("label"), "H_km": p.get("H_km"),
                          "H_lo": p.get("H_lo"), "H_hi": p.get("H_hi"),
                          "kappa": p.get("kappa"), "kappa_lo": p.get("kappa_lo"),
                          "kappa_hi": p.get("kappa_hi"), "Vp": p.get("vp"),
                          "n_rfs": p.get("n_rfs"), "method": q.get("method"),
                          "gauss_a": q.get("gauss_a"), "w1": q.get("w1"), "w2": q.get("w2"),
                          "w3": q.get("w3"), "saved": str(s.get("created_at"))[:19]})
        df = pd.DataFrame(table)
        st.markdown("**All saved H–κ results in this project**")
        st.dataframe(df, hide_index=True, **S.WIDE)
        st.download_button("All results (CSV)", df.to_csv(index=False),
                           file_name="hk_results.csv", mime="text/csv")


# ===========================================================================
# Tab 5 — CCP cross-section
# ===========================================================================


def _ccp_records(token, method: str, gauss_a: float, normalise: bool):
    """Accepted receiver functions of EVERY station, with station coordinates."""
    project = RFProject(token[0])
    recs, stations = [], []
    for srow in project.list_stations():
        net, code = srow["network"], srow["station"]
        if srow.get("latitude") is None or srow.get("longitude") is None:
            continue
        rows = [r for r in C.station_rfs(token, net, code, method, gauss_a)
                if r["accepted"] and r.get("rayp") and r.get("baz") is not None]
        stations.append({"code": f"{net}.{code}", "lat": float(srow["latitude"]),
                         "lon": float(srow["longitude"]), "n": len(rows),
                         "elev": float(srow.get("elevation") or 0.0)})
        for r in rows:
            rf = r["rf"]
            if normalise:
                k = np.abs(r["t"]) <= 1.0
                peak = float(np.max(np.abs(rf[k]))) if k.any() else 0.0
                rf = rf / (peak or float(np.max(np.abs(rf))) or 1.0)
            recs.append({"rf": rf, "time": r["t"], "rayp": float(r["rayp"]),
                         "baz": float(r["baz"]), "station_lat": float(srow["latitude"]),
                         "station_lon": float(srow["longitude"]),
                         "label": f"{net}.{code} {r.get('event_code', '')}"})
    return recs, stations


@st.cache_data(show_spinner=False, max_entries=8)
def _ccp_profile_cached(token, method: str, gauss_a: float, normalise: bool,
                        geometry: Tuple[float, ...], half_width: float, bin_width: float,
                        spacing: float, depth_max: float, depth_step: float):
    from modules.receiver_function.core.ccp import build_ccp_profile

    recs, stations = _ccp_records(token, method, gauss_a, normalise)
    a_lat, a_lon, b_lat, b_lon = geometry
    prof = build_ccp_profile(recs, (a_lat, a_lon), (b_lat, b_lon),
                             half_width_km=half_width, bin_width_km=bin_width,
                             spacing_km=spacing, depth_max=depth_max,
                             depth_step=depth_step, stations=stations)
    return prof


def _fit_profile_cb(stations: List[Dict[str, Any]], extend: float,
                    use: Optional[List[str]] = None) -> None:
    from modules.receiver_function.core.ccp import best_fit_profile

    sel = [s for s in stations if not use or s["code"] in use] or stations
    (a_lat, a_lon), (b_lat, b_lon) = best_fit_profile([s["lat"] for s in sel],
                                                      [s["lon"] for s in sel],
                                                      extend_km=extend)
    for k, v in (("a_lat", a_lat), ("a_lon", a_lon), ("b_lat", b_lat), ("b_lon", b_lon)):
        st.session_state[P + "ccp_" + k] = round(float(v), 3)


def _tab_ccp(project: RFProject, sta: Optional[Tuple[str, str]]) -> None:
    import pandas as pd

    method, gauss_a = g("method"), float(g("gauss_a"))
    token = S.catalog_token(project.root)
    st.markdown("**Common-conversion-point (CCP) cross-section.** The accepted receiver "
                "functions of *all* stations in the project are converted from time to "
                "depth (iasp91), each sample is moved to where the conversion happened "
                "(its piercing point), and the samples within a swath either side of a "
                "profile line are stacked onto a vertical section.")
    normalise = (st.session_state.get(P + "ccp_applied") or {}).get("norm", True)
    recs, stations = _ccp_records(token, method, gauss_a, bool(normalise))
    if not stations:
        st.info("No station with coordinates yet. Download or upload data in tab 1.")
        return
    with C.bordered():
        df = pd.DataFrame([{"Station": s["code"], "Lat": round(s["lat"], 3),
                            "Lon": round(s["lon"], 3),
                            f"Accepted RFs (a = {gauss_a:g}, {method})": s["n"]}
                           for s in stations])
        st.dataframe(df, hide_index=True, height=min(260, 38 + 35 * len(df)), **S.WIDE)
        missing = [s["code"] for s in stations if s["n"] == 0]
        if missing:
            st.warning(f"No accepted receiver functions yet for {', '.join(missing)}. "
                       "Run the deconvolution for all stations (tab 3) with these settings.")
        if len(stations) == 1:
            st.info("Only one station: the section shows the structure sampled by its "
                    "piercing points (tens of km around it at Moho depth, a few hundred "
                    "km at 410/660 km). A true regional cross-section needs several "
                    "stations along the line, such as the XI 1995-97 array.")
    if not recs:
        return

    codes = [s_["code"] for s_ in stations]
    # A geometry fitted at the last "Draw section" is written into the end-point boxes
    # here, before they are drawn (a widget's value cannot change after it is drawn).
    pending = st.session_state.pop(P + "ccp_pending_geom", None)
    if pending:
        for k, v in pending.items():
            st.session_state[P + "ccp_" + k] = v
    if P + "ccp_a_lat" not in st.session_state:
        _fit_profile_cb(stations, 100.0)
    if P + "ccp_fit_use" not in st.session_state or \
            not set(st.session_state[P + "ccp_fit_use"]) <= set(codes):
        st.session_state[P + "ccp_fit_use"] = codes

    st.markdown("**Profile and stacking parameters**")
    st.caption("Change anything in this box — stations, end points, swath, bins, depth — "
               "then press **Draw section**. Nothing is recomputed until you do, so you "
               "can change several settings at once.")
    with st.form(P + "ccp_form"):
        mode = st.radio("Profile line", ("Fit through the selected stations",
                                          "Use the end points typed below"),
                        horizontal=True, key=P + "ccp_mode",
                        help="Fit: the line is recomputed through the stations selected "
                             "below every time you draw. End points: the line runs "
                             "exactly between the coordinates you type.")
        use = st.multiselect("Stations the line is fitted through", codes,
                             key=P + "ccp_fit_use",
                             help="A regional array is rarely a straight line. Fit the "
                                  "profile through the stations that are roughly aligned "
                                  "(for example SODA, BISH, RANI, HALM, RAYN, RIYD for XI); the "
                                  "others are used only if their piercing points fall "
                                  "inside the swath.")
        c = st.columns([1, 1, 1, 1, 1.4])
        c[0].number_input("Start lat (°)", -90.0, 90.0, step=0.1, format="%.3f",
                          key=P + "ccp_a_lat")
        c[1].number_input("Start lon (°)", -180.0, 180.0, step=0.1, format="%.3f",
                          key=P + "ccp_a_lon")
        c[2].number_input("End lat (°)", -90.0, 90.0, step=0.1, format="%.3f",
                          key=P + "ccp_b_lat")
        c[3].number_input("End lon (°)", -180.0, 180.0, step=0.1, format="%.3f",
                          key=P + "ccp_b_lon")
        ext = c[4].number_input("Extend beyond end stations (km)", 0.0, 1000.0, 100.0,
                                10.0, format="%.0f", key=P + "ccp_ext")
        c = st.columns(6)
        half = c[0].number_input("Swath half-width (km)", 5.0, 500.0, 100.0, 5.0,
                                 format="%.0f", key=P + "ccp_half",
                                 help="Piercing points farther than this from the line "
                                      "are ignored.")
        binw = c[1].number_input("Bin width (km)", 2.0, 200.0, 20.0, 1.0, format="%.0f",
                                 key=P + "ccp_bin",
                                 help="Each column averages the samples within this "
                                      "distance along the line (bins overlap).")
        spacing = c[2].number_input("Bin spacing (km)", 1.0, 50.0, 5.0, 1.0,
                                    format="%.0f", key=P + "ccp_spacing")
        dmax = c[3].number_input("Max depth (km)", 20.0, 900.0, 120.0, 10.0,
                                 format="%.0f", key=P + "ccp_dmax",
                                 help="120 km for the crust and Moho; 800 km to see the "
                                      "410 and 660 km discontinuities (best with a "
                                      "Gaussian a of 1.0 and a longer time window).")
        mh = c[4].number_input("Min RFs per cell", 1, 100, 3, 1, key=P + "ccp_hits",
                               help="Cells sampled by fewer receiver functions are "
                                    "left blank.")
        norm = c[5].checkbox("Normalise RFs by direct P", True, key=P + "ccp_norm",
                             help="Divide each RF by its direct-P amplitude so that no "
                                  "single event dominates the stack.")
        draw = st.form_submit_button("Draw section", type="primary")

    applied = st.session_state.get(P + "ccp_applied")
    if draw or applied is None or applied.get("root") != str(project.root):
        if mode.startswith("Fit") and draw:
            from modules.receiver_function.core.ccp import best_fit_profile

            sel = [s_ for s_ in stations if s_["code"] in use] or stations
            (a_lat, a_lon), (b_lat, b_lon) = best_fit_profile(
                [s_["lat"] for s_ in sel], [s_["lon"] for s_ in sel], extend_km=float(ext))
            geom = tuple(round(float(v), 3) for v in (a_lat, a_lon, b_lat, b_lon))
        else:
            geom = tuple(float(g("ccp_" + k)) for k in ("a_lat", "a_lon", "b_lat", "b_lon"))
        applied = {"root": str(project.root), "geom": geom, "half": float(half),
                   "binw": float(binw), "spacing": float(spacing), "dmax": float(dmax),
                   "min_hits": int(mh), "norm": bool(norm), "use": list(use),
                   "mode": mode}
        st.session_state[P + "ccp_applied"] = applied
        if draw:
            st.session_state[P + "ccp_pending_geom"] = dict(zip(
                ("a_lat", "a_lon", "b_lat", "b_lon"), geom))
            st.rerun()
    geom = applied["geom"]
    half, binw, spacing = applied["half"], applied["binw"], applied["spacing"]
    dmax, min_hits = applied["dmax"], applied["min_hits"]
    how = ("fitted through " + ", ".join(c_.split(".")[-1] for c_ in applied["use"])
           if applied["mode"].startswith("Fit") and applied["use"] else "between the typed end points")
    st.info(f"Section drawn for the line A ({geom[0]:.2f}°, {geom[1]:.2f}°) → "
            f"B ({geom[2]:.2f}°, {geom[3]:.2f}°), {how}; swath ±{half:g} km, bins "
            f"{binw:g} km every {spacing:g} km, to {dmax:g} km depth.")

    st.markdown("**Display**")
    with C.bordered():
        c = st.columns(5)
        sigma = c[0].number_input("Lateral smoothing (km)", 0.0, 200.0, 15.0, 5.0,
                                  format="%.0f", key=P + "ccp_sigma",
                                  help="Gaussian average along the profile, weighted by "
                                       "the number of receiver functions. 0 = none.")
        fill = c[1].number_input("Fill gaps up to (km)", 0.0, 500.0, 40.0, 5.0,
                                 format="%.0f", key=P + "ccp_fill",
                                 help="A cell is drawn only if real data at the same "
                                      "depth lie within this distance along the line. "
                                      "Larger values give a more continuous picture but "
                                      "show interpolation, not data.")
        if str(st.session_state.get(P + "ccp_cmap", "")).startswith("Jet"):
            st.session_state[P + "ccp_cmap"] = "Jet"    # older label in this session
        cmap = c[2].selectbox("Colour scale", ("Red–blue", "Jet"), key=P + "ccp_cmap")
        clip = c[3].number_input("Colour range ±", 0.01, 2.0, 0.20, 0.05, format="%.2f",
                                 key=P + "ccp_clip",
                                 help="Amplitude at full colour, relative to the direct "
                                      "P (when RFs are normalised).")
        wig = c[4].number_input("Stacked traces every (km, 0 = off)", 0.0, 500.0, 25.0,
                                5.0, format="%.0f", key=P + "ccp_wig",
                                help="Overlay the depth-migrated stack of the section "
                                     "at regular intervals, as wiggles.")
    dstep = 0.5 if dmax <= 200 else 2.0
    try:
        with st.spinner("Migrating and stacking..."):
            prof = _ccp_profile_cached(token, method, gauss_a, bool(applied["norm"]),
                                       geom, float(half), float(binw), float(spacing),
                                       float(dmax), dstep)
    except ValueError as exc:
        st.error(str(exc))
        prof = None
    pp_depth = st.number_input("Show piercing points on the map at depth (km)", 0.0,
                               900.0, 35.0 if dmax <= 200 else 410.0, 5.0,
                               format="%.0f", key=P + "ccp_ppd")
    C.geo_map(lambda: C.ccp_map_gmt(stations, recs, geom, float(half), float(pp_depth)),
              lambda: C.ccp_map(stations, recs, geom, float(half), float(pp_depth)),
              key=P + "ccp_map", config=_geo_config(),
             caption="Stations (triangles), the profile line from A to B, the swath "
                     "stacked onto it (shaded), and where the receiver functions sample "
                     f"the Earth at {pp_depth:g} km depth (dots: blue inside the swath, "
                     "grey outside). Piercing points move away from the station towards "
                     "each earthquake, farther the deeper the conversion.")
    if prof is None:
        return
    for w in prof.warnings:
        st.warning(w)
    st.caption(f"{prof.n_used} of {prof.n_traces} receiver functions contribute; profile "
               f"length {prof.length_km:.0f} km.")
    from modules.receiver_function.core.ccp import smooth_profile

    shown = smooth_profile(prof, float(sigma), fill_km=float(fill),
                           min_hits=int(min_hits))
    style = dict(cmap="jet" if cmap.startswith("Jet") else "RdBu_r", clip=float(clip),
                 wiggle_km=float(wig))
    C.plotly(C.ccp_section_figure(shown, int(min_hits), **style), key=P + "ccp_sec",
             caption="Depth section along A→B. Red = positive conversion (velocity "
                     "increasing with depth, such as the Moho), blue = negative (velocity "
                     "decreasing). Blank = fewer than the minimum number of receiver "
                     "functions; with smoothing, also beyond the gap-fill distance. Top "
                     "strip: station elevations (no topography model is used). "
                     "Triangles: stations projected onto the line. Dashed: iasp91 "
                     "reference depths. Black wiggles: the stacked section at regular "
                     "intervals. Follow the Moho conversion (strong positive band, "
                     "typically 30–45 km) along the line to see where the crust thickens "
                     "or thins.")
    if st.checkbox("Show the illumination (receiver functions per cell)", key=P + "ccp_showhits"):
        C.plotly(C.ccp_hits_figure(prof), key=P + "ccp_hits_fig",
                 caption="Number of receiver functions stacked in each cell BEFORE "
                         "smoothing. Structure is only as reliable as this count; cells "
                         "filled by smoothing have no receiver function of their own.")
    c = st.columns(2)
    grid = pd.DataFrame({"distance_km": np.repeat(prof.distance, prof.depth.size),
                         "depth_km": np.tile(prof.depth, prof.distance.size),
                         "amplitude": prof.amplitude.ravel(), "hits": prof.hits.ravel(),
                         "amplitude_smoothed": shown.amplitude.ravel(),
                         "hits_smoothed": shown.hits.ravel()})
    c[0].download_button("Section data (CSV)", grid.to_csv(index=False),
                         file_name="ccp_section.csv", mime="text/csv", **S.WIDE)
    c[1].download_button("Section figure (PDF)", C.ccp_pdf(shown, int(min_hits), **style),
                         file_name="ccp_section.pdf", mime="application/pdf", **S.WIDE)
