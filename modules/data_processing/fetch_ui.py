"""
The "🌐 Download Data (FDSN)" tab of the Data Processing page.

Four steps, top to bottom: find the event, find the stations that recorded it
(with suggestions for a regional or a teleseismic dataset), preview their
waveforms, download.  All the work is done by :mod:`fdsn_fetch`; this file
only lays it out.  Session-state keys start with ``dl_``.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from . import fdsn_fetch as F
except ImportError:                                              # pragma: no cover
    from modules.data_processing import fdsn_fetch as F

_APP_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEAL, GREY, ORANGE, RED = "#0f6e8c", "#9aa0a6", "#d9822b", "#b03a2e"


def _ss(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def _clients(sources: List[str]) -> Dict[str, Any]:
    cache = _ss("dl_clients", {})
    errs = []
    for s in sources:
        if s not in cache:
            try:
                cache[s] = F.make_client(s)
            except Exception as exc:                             # noqa: BLE001
                errs.append(f"{s}: {str(exc).splitlines()[0][:160]}")
    for e in errs:
        st.error(f"Could not reach the data centre — {e}")
    return cache


def _progress(bar):
    def cb(frac, msg):
        bar.progress(min(1.0, max(0.0, float(frac))), text=msg)
    return cb


# ---------------------------------------------------------------------------
# 1. Event
# ---------------------------------------------------------------------------


def _event_step() -> Optional[F.EventInfo]:
    st.markdown("##### ① Find the earthquake")
    mode = st.radio("How", ["Search a catalogue", "Type it in"], horizontal=True,
                    key="dl_ev_mode", label_visibility="collapsed")
    if mode == "Type it in":
        c = st.columns(6)
        t = c[0].text_input("Origin time (UTC)", "2023-02-06T01:17:34", key="dl_m_time")
        la = c[1].number_input("Latitude", value=37.2256, format="%.4f", key="dl_m_lat")
        lo = c[2].number_input("Longitude", value=37.0143, format="%.4f", key="dl_m_lon")
        de = c[3].number_input("Depth (km)", value=10.0, key="dl_m_dep")
        mg = c[4].number_input("Magnitude", value=7.8, key="dl_m_mag")
        nm = c[5].text_input("Name (optional)", "", key="dl_m_name")
        try:
            ev = F.manual_event(t, la, lo, de, mg, "Mw", nm)
        except Exception as exc:                                 # noqa: BLE001
            st.error(f"Origin time not understood: {exc}")
            return None
        st.session_state["dl_event"] = ev
        return ev

    c = st.columns([1.1, 1.1, 1.1, 0.8, 0.8, 1.0])
    cat = c[0].selectbox("Catalogue", F.CATALOGS, key="dl_cat",
                         help="USGS and EMSC are the quickest; ISC is the reviewed bulletin "
                              "(complete about two years after the event).")
    t0 = c[1].text_input("From (UTC)", "2023-02-06", key="dl_t0")
    t1 = c[2].text_input("To (UTC)", "2023-02-07", key="dl_t1")
    mmin = c[3].number_input("Min magnitude", value=6.0, step=0.1, key="dl_mmin")
    lim = c[4].number_input("Max events", value=50, min_value=1, max_value=2000, key="dl_lim")
    area = c[5].selectbox("Where", ["Anywhere", "Around a point", "Box"], key="dl_area")
    kw: Dict[str, Any] = {}
    if area == "Around a point":
        a = st.columns(3)
        kw.update(latitude=a[0].number_input("Latitude", value=37.2, key="dl_a_lat"),
                  longitude=a[1].number_input("Longitude", value=37.0, key="dl_a_lon"),
                  max_radius_deg=a[2].number_input("Radius (°)", value=3.0, min_value=0.1, key="dl_a_r"))
    elif area == "Box":
        a = st.columns(4)
        kw["box"] = (a[0].number_input("Min lat", value=35.0, key="dl_b0"),
                     a[1].number_input("Max lat", value=40.0, key="dl_b1"),
                     a[2].number_input("Min lon", value=34.0, key="dl_b2"),
                     a[3].number_input("Max lon", value=41.0, key="dl_b3"))
    if st.button("🔎 Search events", key="dl_ev_go", type="primary"):
        with st.spinner(f"Asking {cat} ..."):
            try:
                evs = F.search_events(cat, t0, t1, mmin, limit=int(lim), **kw)
                st.session_state["dl_events"] = evs
                st.session_state.pop("dl_event", None)
                st.session_state.pop("dl_rows", None)
                if not evs:
                    st.warning("No events match. Widen the dates, lower the magnitude or "
                               "try another catalogue.")
            except Exception as exc:                             # noqa: BLE001
                st.error(str(exc))
    evs: List[F.EventInfo] = st.session_state.get("dl_events") or []
    if evs:
        df = pd.DataFrame([e.as_row() for e in evs])
        sel = st.dataframe(df, hide_index=True, use_container_width=True, height=min(320, 38 + 35 * len(df)),
                           on_select="rerun", selection_mode="single-row", key="dl_ev_table")
        idx = None
        try:
            rows = sel.selection.rows if hasattr(sel, "selection") else sel["selection"]["rows"]
            idx = rows[0] if rows else None
        except Exception:                                        # noqa: BLE001
            idx = None
        if idx is None:
            st.caption("Click a row to choose the event (the largest is used until you do).")
            idx = 0
        ev = evs[idx]
        old = st.session_state.get("dl_event")
        if old is None or old.event_id != ev.event_id:
            st.session_state.pop("dl_rows", None)
            st.session_state.pop("dl_preview", None)
        st.session_state["dl_event"] = ev
        return ev
    return st.session_state.get("dl_event")


# ---------------------------------------------------------------------------
# 2. Stations and suggestions
# ---------------------------------------------------------------------------


def _station_step(ev: F.EventInfo) -> None:
    st.markdown("##### ② Find the stations that recorded it")
    st.markdown(f"**Event:** {ev.label()}")
    keys = list(F.PURPOSES)
    purpose = st.radio("Dataset", keys, format_func=lambda k: F.PURPOSES[k]["label"],
                       key="dl_purpose", horizontal=False)
    p = F.PURPOSES[purpose]
    st.caption(p["use"])

    reg_deg = min(13.0, F.regional_max_km(ev.magnitude) / 111.19 * 1.3)
    lo_def = p["min_deg"]
    hi_def = round(reg_deg, 1) if purpose == "regional" else p["max_deg"]
    c = st.columns([2.2, 1.0, 0.8, 0.8, 1.1])
    _old = {"All data centres (IRIS federator)":
            "All data centres (SCEDC, NCEDC, EIDA, IRIS federator)"}
    if "dl_srcs" in st.session_state:          # a session opened before the rename
        st.session_state["dl_srcs"] = [x for x in (_old.get(v, v) for v in
                                       st.session_state["dl_srcs"]) if x in F.SOURCES]
    srcs = c[0].multiselect("Data centres", list(F.SOURCES), key="dl_srcs",
                            default=["All data centres (SCEDC, NCEDC, EIDA, IRIS federator)"],
                            help="'All data centres' asks SCEDC and NCEDC (the Californian "
                                 "archives), the EIDA routing service (European centres) and the "
                                 "IRIS federator, in that order; a station listed by several "
                                 "comes from the first. The federator alone misses many "
                                 "stations held only at regional centres. Restricted networks "
                                 "need an account at their centre.")
    chans = c[1].text_input("Channels", p["channels"], key=f"dl_ch_{purpose}",
                            help="HH = broadband 100 Hz, BH = broadband 20–40 Hz, "
                                 "HN = strong motion (accelerometer).")
    dmin = c[2].number_input("From (°)", value=float(lo_def), min_value=0.0, max_value=180.0,
                             key=f"dl_dmin_{purpose}")
    dmax = c[3].number_input("To (°)", value=float(hi_def), min_value=0.1, max_value=180.0,
                             key=f"dl_dmax_{purpose}")
    nmax = c[4].number_input("Stations to suggest", value=30 if purpose != "teleseismic" else 60,
                             min_value=3, max_value=500, key=f"dl_nmax_{purpose}")
    c2 = st.columns([2.2, 1.0, 2.0])
    custom = c2[0].text_input("Another FDSN data centre (base URL, optional)", "",
                              key="dl_custom", placeholder="https://… (such as a national data centre)")
    net = c2[1].text_input("Networks", "*", key="dl_net", help="Example: KO,TU,GE or *")
    only = c2[2].checkbox("Only stations that have data at the origin time", value=True,
                          key="dl_only", help="Asks the service to check its archive "
                          "(matchtimeseries). Services that cannot are asked again without it.")
    sources = F.expand_sources(list(srcs) + ([custom.strip()] if custom.strip() else []))

    if st.button("📡 Find stations", key="dl_st_go", type="primary", disabled=not sources):
        bar = st.progress(0.0, text="searching ...")
        clients = _clients(sources)
        rows, _, msgs = F.search_stations(ev, sources, dmin, dmax, chans, net, only,
                                          clients=clients, progress=_progress(bar))
        info = F.suggest(rows, ev, purpose, n_max=int(nmax), min_deg=dmin, max_deg=dmax)
        for r in rows:
            r.selected = r.suggested
        st.session_state.update(dl_rows=rows, dl_msgs=msgs, dl_info=info, dl_editor_v=
                                st.session_state.get("dl_editor_v", 0) + 1,
                                dl_kind=p["window"])
        st.session_state.pop("dl_preview", None)

    rows: List[F.StationRow] = st.session_state.get("dl_rows") or []
    if "dl_msgs" in st.session_state and st.session_state.get("dl_rows") is not None:
        with st.expander("What each data centre returned", expanded=not rows):
            for m in st.session_state["dl_msgs"]:
                st.write("• " + m)
    if not rows:
        return
    info = st.session_state.get("dl_info", {})
    m = st.columns(4)
    m[0].metric("Stations found", len(rows))
    m[1].metric("Usable for this dataset", info.get("n_usable", 0))
    m[2].metric("Suggested", info.get("n_suggested", 0))
    m[3].metric("Azimuthal gap of suggestion", f"{info.get('gap', 360):.0f}°")
    for n in info.get("notes", []):
        st.info(n)

    _station_map(ev, rows)
    with st.expander("Networks that recorded the event", expanded=True):
        st.dataframe(pd.DataFrame(F.network_summary(rows)), hide_index=True, use_container_width=True)
        st.caption("Suggested = stations chosen for the dataset above. A network with many "
                   "stations but none suggested is either outside the distance range or "
                   "lacks three-component sensors there.")

    v = st.session_state.get("dl_editor_v", 0)
    n_sug = sum(r.suggested for r in rows)
    n_clean = sum(1 for r in rows if not r.flags and r.sensor)
    b = st.columns(4)
    action = None
    if b[0].button(f"✅ Use the {n_sug} suggested stations", key="dl_use_sug"):
        action = ("suggested", lambda r: r.suggested)
    if b[1].button(f"Use the {n_clean} stations without notes", key="dl_use_clean"):
        action = ("without notes", lambda r: not r.flags and bool(r.sensor))
    if b[2].button(f"Use all {len(rows)}", key="dl_use_all"):
        action = ("all", lambda r: True)
    if b[3].button("Clear", key="dl_use_none"):
        action = ("none", lambda r: False)
    if action is not None:
        for r in rows:
            r.selected = bool(action[1](r))
        n = sum(r.selected for r in rows)
        st.session_state["dl_editor_v"] = v + 1
        st.session_state["dl_sel_msg"] = (f"Selection set to {action[0]}: {n} station(s) now ticked."
                                          if action[0] != "none" else "Selection cleared.")
        st.session_state["dl_show"] = "Selected" if n else "All"
        st.rerun()

    msg = st.session_state.pop("dl_sel_msg", None)
    if msg:
        st.success(msg)
    show = st.radio("Show", ["All", "Selected", "Suggested", "With notes"], horizontal=True,
                    key="dl_show")
    filt = {"All": lambda r: True, "Selected": lambda r: r.selected,
            "Suggested": lambda r: r.suggested, "With notes": lambda r: bool(r.flags)}[show]
    view = [r for r in rows if filt(r)]
    if not view:
        st.caption("No station matches this view.")
    else:
        df = pd.DataFrame([r.as_row() for r in view])
        ed = st.data_editor(df, hide_index=True, use_container_width=True,
                            height=min(420, 38 + 35 * len(df)),
                            disabled=[c for c in df.columns if c != "use"],
                            column_config={"use": st.column_config.CheckboxColumn("use", width="small"),
                                           "suggested": st.column_config.CheckboxColumn("suggested", width="small")},
                            key=f"dl_editor_{v}_{show}")
        by = {r.code: r for r in rows}
        for code, use in zip(ed["station"].tolist(), ed["use"].tolist()):
            if code in by:
                by[code].selected = bool(use)
    st.caption(f"**{sum(r.selected for r in rows)} of {len(rows)} station(s) ticked.** The sensor "
               "column is the one that will be downloaded (location.band); change the channels "
               "box above and search again for others.")


def _station_map(ev: F.EventInfo, rows: List[F.StationRow]) -> None:
    """Stations found for the event, drawn with GMT (PyGMT).

    Plotly is used when the user chooses it, or when GMT is not installed.
    """
    try:
        from utils import gmt_maps
    except Exception:                                           # noqa: BLE001
        gmt_maps = None
    if gmt_maps is not None and gmt_maps.choose("dl_station_map"):
        groups = (("suggested", TEAL, lambda r: r.suggested),
                  ("selected", "#3b8ea5", lambda r: r.selected and not r.suggested),
                  ("with notes", ORANGE, lambda r: not r.selected and bool(r.flags)),
                  ("other", GREY, lambda r: not r.selected and not r.flags))
        g = [(name, col, [(r.longitude, r.latitude) for r in rows if f(r)])
             for name, col, f in groups]
        try:
            png = gmt_maps.fdsn_station_map(
                dict(lat=ev.latitude, lon=ev.longitude), g)
            gmt_maps.show(png, download_name=f"{ev.event_id}_stations_map.png",
                          key="dl_gmt_map", where=(ev.longitude, ev.latitude))
            return
        except Exception as exc:                                # noqa: BLE001
            st.warning(f"The GMT map could not be drawn ({exc}); the Plotly map is shown instead.")
    _station_map_plotly(ev, rows)


def _station_map_plotly(ev: F.EventInfo, rows: List[F.StationRow]) -> None:
    fig = go.Figure()
    groups = (("suggested", TEAL, lambda r: r.suggested),
              ("selected", "#3b8ea5", lambda r: r.selected and not r.suggested),
              ("with notes", ORANGE, lambda r: not r.selected and bool(r.flags)),
              ("other", GREY, lambda r: not r.selected and not r.flags))
    for name, col, f in groups:
        sel = [r for r in rows if f(r)]
        if not sel:
            continue
        fig.add_trace(go.Scattergeo(
            lon=[r.longitude for r in sel], lat=[r.latitude for r in sel], mode="markers",
            marker=dict(symbol="triangle-up", size=9, color=col, line=dict(width=0.5, color="black")),
            name=name, text=[f"{r.code}<br>{r.distance_km:.0f} km ({r.distance_deg:.1f}°), az {r.azimuth:.0f}°"
                             f"<br>{r.sensor_list()}" + (f"<br>{'; '.join(r.flags)}" if r.flags else "")
                             for r in sel], hoverinfo="text"))
    fig.add_trace(go.Scattergeo(lon=[ev.longitude], lat=[ev.latitude], mode="markers", name="event",
                                marker=dict(symbol="star", size=18, color=RED, line=dict(width=1, color="black")),
                                text=[ev.label()], hoverinfo="text"))
    far = max(r.distance_deg for r in rows)
    geo = dict(showland=True, landcolor="#f1efe8", showocean=True, oceancolor="#e6eef2",
               showcountries=True, countrycolor="#bbbbbb", coastlinecolor="#888888",
               resolution=50 if far < 25 else 110)
    if far > 25:
        geo.update(projection_type="azimuthal equidistant",
                   projection_rotation=dict(lon=ev.longitude, lat=ev.latitude))
    else:
        lats = [r.latitude for r in rows] + [ev.latitude]
        lons = [r.longitude for r in rows] + [ev.longitude]
        la0, la1 = min(lats) - 1.0, max(lats) + 1.0
        lo0, lo1 = min(lons) - 1.0, max(lons) + 1.0
        # widen the longitude span so the map fills a wide panel (about 2.3 : 1)
        k = math.cos(math.radians(0.5 * (la0 + la1)))
        need = 2.3 * (la1 - la0) / max(k, 0.2)
        if lo1 - lo0 < need:
            c = 0.5 * (lo0 + lo1)
            lo0, lo1 = c - need / 2, c + need / 2
        geo.update(projection_type="mercator", lataxis_range=[la0, la1], lonaxis_range=[lo0, lo1])
    fig.update_layout(geo=geo, height=520, margin=dict(l=0, r=0, t=10, b=0),
                      legend=dict(orientation="h", y=-0.02))
    st.plotly_chart(fig, use_container_width=True, config=_geo_config())


def _geo_config() -> Dict[str, Any]:
    """Serve the coastlines from the app's static/topojson (works offline), as the
    Receiver Function page does; otherwise Plotly fetches them from its CDN."""
    try:
        main_dir = _APP_ROOT
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            ctx = get_script_run_ctx()
            if ctx is not None and getattr(ctx, "main_script_path", None):
                main_dir = os.path.dirname(ctx.main_script_path)
        except Exception:                                        # noqa: BLE001
            pass
        if st.get_option("server.enableStaticServing") and os.path.isfile(
                os.path.join(main_dir, "static", "topojson", "world_110m.json")):
            return {"topojsonURL": "./app/static/topojson/"}
    except Exception:                                            # noqa: BLE001
        pass
    return {}


# ---------------------------------------------------------------------------
# 3. Preview
# ---------------------------------------------------------------------------


def _preview_step(ev: F.EventInfo) -> None:
    rows: List[F.StationRow] = st.session_state.get("dl_rows") or []
    chosen = [r for r in rows if r.selected]
    st.markdown("##### ③ Look at the waveforms before downloading")
    if not chosen:
        st.caption("Select stations above first.")
        return
    kind = st.session_state.get("dl_kind", "regional")
    c = st.columns([1.2, 1, 1, 1])
    nmax = c[0].number_input("Stations to fetch", value=min(30, len(chosen)), min_value=1,
                             max_value=min(120, len(chosen)), key="dl_pv_n",
                             help="Fetched nearest first among the ticked stations.")
    c[1].markdown("&nbsp;")
    go_ = c[1].button("👀 Fetch preview", key="dl_pv_go", type="primary")
    st.caption("Waveforms are fetched into memory only; nothing is written. A station that "
               "returns nothing here will return nothing in the download.")
    if go_:
        bar = st.progress(0.0, text="fetching ...")
        clients = _clients(sorted({r.source for r in chosen}))
        got, failed = F.fetch_preview(chosen, ev, kind, clients=clients,
                                      max_stations=int(nmax), progress=_progress(bar))
        st.session_state["dl_preview"] = (got, failed)
        st.session_state["dl_pv_page"] = 1
        st.session_state.pop("dl_pv_dropped", None)
    pv = st.session_state.get("dl_preview")
    if not pv:
        return
    got, failed = pv

    # ---- display controls
    c = st.columns([1.1, 1, 1, 1, 1, 1.2])
    comp = c[0].radio("Component", ["Z", "N", "E"], horizontal=True, key="dl_pv_comp")
    f1 = c[1].number_input("Filter from (Hz)", value=0.05 if kind == "regional" else 0.02,
                           format="%.3f", key="dl_pv_f1")
    f2 = c[2].number_input("to (Hz)", value=2.0 if kind == "regional" else 1.0, key="dl_pv_f2")
    per = c[3].selectbox("Traces per page", [8, 12, 16, 24], index=1, key="dl_pv_per")
    gain = c[4].slider("Gain", 0.5, 4.0, 1.0, 0.25, key="dl_pv_gain",
                       help="Amplitude of each trace relative to the spacing; peaks are cut "
                            "at the neighbouring traces, as SAC's 'clip' does.")
    order = c[5].radio("Spacing", ["even", "by distance"], horizontal=True, key="dl_pv_order")
    sec = F.preview_section(got, rows, ev, band=(f1, f2) if f2 > f1 > 0 else None, component=comp)
    if sec:
        pages = max(1, math.ceil(len(sec) / per))
        pg = 1
        if pages > 1:
            cur = int(st.session_state.get("dl_pv_page", 1) or 1)
            st.session_state["dl_pv_page"] = min(max(1, cur), pages)
            pg = int(st.number_input(f"Page (of {pages}, nearest stations first)", min_value=1,
                                     max_value=pages, step=1, key="dl_pv_page"))
        part = sec[(pg - 1) * per: pg * per]
        _record_section(part, ev, order == "by distance", gain)
    else:
        st.warning("No trace of this component came back.")

    # ---- problems
    q = F.preview_quality(got, rows, ev, kind)
    bad = [{"station": k, "distance (km)": next((round(r.distance_km, 1) for r in rows if r.code == k), None),
            "problem": v} for k, v in failed.items()]
    bad += [{"station": d["station"], "distance (km)": d["distance (km)"], "problem": "; ".join(d["problems"])}
            for d in q if d["problems"]]
    bad.sort(key=lambda d: d["distance (km)"] or 0)
    ok_n = len(got) - sum(1 for d in q if d["problems"])
    st.markdown(f"**{ok_n} of {len(got) + len(failed)} previewed station(s) look fine; "
                f"{len(bad)} {'has' if len(bad) == 1 else 'have'} a problem.**")
    dropped = st.session_state.get("dl_pv_dropped", set())
    if bad:
        by = {r.code: r for r in rows}
        for d in bad:
            r = by.get(d["station"])
            d["ticked"] = "yes" if (r is not None and r.selected) else "no — unticked"
        st.dataframe(pd.DataFrame(bad), hide_index=True, use_container_width=True,
                     height=min(400, 38 + 35 * len(bad)))
        still = [d["station"] for d in bad if d["ticked"] == "yes"]
        if still and st.button(f"Untick these {len(still)} station(s)", key="dl_pv_drop"):
            for code in still:
                if code in by:
                    by[code].selected = False
            st.session_state["dl_pv_dropped"] = set(dropped) | set(still)
            st.session_state["dl_editor_v"] = st.session_state.get("dl_editor_v", 0) + 1
            st.session_state["dl_pv_msg"] = (f"Unticked {len(still)} station(s): " + ", ".join(still)
                                             + f". {sum(r.selected for r in rows)} station(s) remain ticked.")
            st.rerun()
        if not still:
            st.caption("All of them are unticked.")
    msg = st.session_state.pop("dl_pv_msg", None)
    if msg:
        st.success(msg)
    st.caption("Clipped = the digitiser hit its limit (flat, square-topped peaks): the waveform "
               "is distorted and unusable for moment tensors and amplitudes, though its first "
               "arrival can still be picked. Coverage below 80 % = gaps or a record that stops "
               "early.")


def _record_section(sec, ev, by_distance: bool, gain: float = 1.0) -> None:
    fig = go.Figure()
    n = len(sec)
    if by_distance:
        ys = [d["distance_km"] for d in sec]
        gaps = np.diff(sorted(ys)) if n > 1 else np.array([1.0])
        unit = float(np.median(gaps[gaps > 0])) if np.any(gaps > 0) else 1.0
    else:
        ys = list(range(n))[::-1]           # nearest at the bottom
        unit = 1.0
    half = 0.5 * unit
    xs, yy = [], []
    for d, y0 in zip(sec, ys):
        y = np.clip(gain * 0.5 * d["y"], -1.0, 1.0) * half
        xs += list(d["t"]) + [None]
        yy += list(y0 + y) + [None]
    fig.add_trace(go.Scattergl(x=xs, y=yy, mode="lines", line=dict(width=0.7, color="#222222"),
                               name="waveform", hoverinfo="skip"))
    for key, col, nm in (("tp", TEAL, "P (iasp91)"), ("ts", RED, "S (iasp91)")):
        px, py = [], []
        for d, y0 in zip(sec, ys):
            if d[key] is not None:
                px += [d[key], d[key], None]
                py += [y0 - 0.8 * half, y0 + 0.8 * half, None]
        if px:
            fig.add_trace(go.Scatter(x=px, y=py, mode="lines", line=dict(color=col, width=1.8), name=nm))
    if by_distance:
        fig.update_yaxes(title="distance (km)")
    else:
        fig.update_yaxes(tickmode="array", tickvals=ys,
                         ticktext=[f"{d['code']}  {d['distance_km']:.0f} km" for d in sec],
                         range=[-0.8, n - 0.2], showgrid=False)
    fig.update_xaxes(title="seconds after the origin time", showgrid=True, gridcolor="#eeeeee")
    fig.update_layout(width=980, height=int(60 * n + 130), margin=dict(l=10, r=10, t=30, b=40),
                      legend=dict(orientation="h", y=1.04, x=0), plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=False)
    st.caption("Each trace is normalised to its own peak. Teal and red ticks mark the "
               "theoretical first P and S. Zoom with the mouse; double-click to reset.")


# ---------------------------------------------------------------------------
# 4. Download
# ---------------------------------------------------------------------------


def _download_step(ev: F.EventInfo) -> None:
    rows: List[F.StationRow] = st.session_state.get("dl_rows") or []
    chosen = [r for r in rows if r.selected]
    st.markdown("##### ④ Download")
    if not chosen:
        st.caption("Select stations above first.")
        return
    kind = st.session_state.get("dl_kind", "regional")
    default_dest = os.path.join(_APP_ROOT, "Waveform", "Downloads")
    dest = st.text_input("Save under", default_dest, key="dl_dest",
                         help="A folder for this event is created inside it.")
    st.caption(f"Files go to `{os.path.join(dest, F.event_folder_name(ev))}`")
    c = st.columns(4)
    w_mseed = c[0].checkbox("miniSEED", True, key="dl_o_mseed")
    w_sac = c[1].checkbox("SAC with event headers", True, key="dl_o_sac")
    w_vel = c[2].checkbox("Also an instrument-corrected copy (velocity)", False, key="dl_o_vel",
                          help="Written to SAC_vel/. The raw counts are always kept.")
    w_sm = c[3].checkbox("Add strong-motion channels where a broadband was chosen", False,
                         key="dl_o_sm")
    with st.expander("Time window"):
        if kind == "teleseismic":
            a = st.columns(2)
            before = a[0].number_input("Seconds before P", value=100.0, key="dl_w_b_t")
            after = a[1].number_input("Seconds after P", value=300.0, key="dl_w_a_t")
        else:
            a = st.columns(2)
            before = a[0].number_input("Seconds before the origin", value=60.0, key="dl_w_b_r")
            auto = a[1].checkbox("End 120 s after the 2.6 km/s surface wave (per station)", True,
                                 key="dl_w_auto")
            after = None if auto else a[1].number_input("Seconds after the origin", value=600.0,
                                                        key="dl_w_a_r")
    lens = [F.time_window(kind, r.distance_km, r.tp, before, after) for r in chosen]
    secs = sum(b - a for a, b in lens)
    mb = secs * 3 * 100 * 4 / 1e6 * (1 + int(w_vel) + int(w_sac) * 0.5 + int(w_sm))
    st.caption(f"{len(chosen)} station(s), about {secs / len(chosen):.0f} s each — roughly "
               f"{mb:.0f} MB at 100 samples/s (less for BH).")
    ow = st.checkbox("Download again stations already on disk", False, key="dl_o_ow")
    if st.button(f"⬇️ Download {len(chosen)} station(s)", key="dl_go", type="primary"):
        bar = st.progress(0.0, text="starting ...")
        clients = _clients(sorted({r.source for r in chosen}))
        opts = F.DownloadOptions(destination=dest, kind=kind, before_s=before, after_s=after,
                                 write_mseed=w_mseed, write_sac=w_sac, remove_response=w_vel,
                                 strong_motion_too=w_sm, overwrite=ow)
        try:
            rep = F.download(chosen, ev, opts, clients=clients, progress=_progress(bar))
            st.session_state["dl_report"] = rep
        except Exception as exc:                                 # noqa: BLE001
            st.error(f"Download stopped: {exc}")
    rep = st.session_state.get("dl_report")
    if rep is None:
        return
    m = st.columns(4)
    m[0].metric("Downloaded", len(rep.downloaded))
    m[1].metric("Already on disk", len(rep.skipped))
    m[2].metric("Failed", len(rep.failed))
    m[3].metric("Files written", rep.files)
    st.success(f"Saved in `{rep.event_folder}`")
    _xml = os.path.join(rep.event_folder or "", "stations.xml")
    if rep.event_folder and os.path.exists(_xml):
        st.markdown(f"**Station responses (StationXML):** `{_xml}`. Use this file wherever "
                    "a StationXML is asked for: response removal in Data Processing, "
                    "Earthquake Location, Moment Tensor and Focal Mechanism.")
    if rep.downloaded:
        st.dataframe(pd.DataFrame(rep.downloaded), hide_index=True, use_container_width=True)
    if rep.failed:
        st.markdown("**Why stations failed**")
        st.dataframe(pd.DataFrame([{"reason": k, "stations": v}
                                   for k, v in rep.failure_reasons().items()]),
                     hide_index=True, use_container_width=True)
    for w in rep.warnings:
        st.warning(w)
    st.info("Next: open the `SAC/<band>` folder in Earthquake Location (the event and "
            "station coordinates are already in the headers; theoretical P and S are in "
            "t8/t9, so `a` and `t0` stay free for your picks). Use `stations.xml` as the "
            "StationXML for response removal in the Moment Tensor and Focal Mechanism pages.")


# ---------------------------------------------------------------------------


def render_download_tab() -> None:
    st.subheader("🌐 Download waveforms from FDSN data centres")
    st.markdown("Find an earthquake, see which stations recorded it, preview the "
                "waveforms, and download them with the event and station information "
                "already in the SAC headers.")
    ev = _event_step()
    if ev is None:
        return
    st.divider()
    _station_step(ev)
    if st.session_state.get("dl_rows"):
        st.divider()
        _preview_step(ev)
        st.divider()
        _download_step(ev)
