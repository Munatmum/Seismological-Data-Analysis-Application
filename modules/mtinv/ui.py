"""
================================================================================
 ui.py  --  Streamlit interface for the Moment Tensor module
================================================================================

    Data -> Green's functions -> Invert -> Depth -> Uncertainty -> Export

Nothing here computes science.  The page reads the event the Earthquake
Location module left in the session (through
:mod:`modules.mechanism.exchange`), prepares the waveforms with
:mod:`modules.mtinv.waveforms`, calls :mod:`modules.mtinv.greens` and
:mod:`modules.mtinv.inversion`, and draws the figures from
:mod:`modules.mtinv.plots`.

The Green's functions are the expensive step -- tens of seconds to a few
minutes -- so they are computed once per (model, depth, geometry, band) and
cached on the session object.  The page says what it is caching and how long
it took, because a user who does not know that is a user who waits.
"""

from __future__ import annotations

import io
import json
import math
import os
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from modules.location import theme
from modules.mechanism import exchange
from modules.mechanism.geometry import compute_ray_geometry
from modules.mechanism.tensor import kagan_angle

from . import export as export_mod
from . import plots as mt_plots
from .greens import GreensConfig, basis_tensors, greens_spectrum
from .inversion import (
    InversionConfig, TraceData, bootstrap_stations, depth_scan,
    invert_moment_tensor, jackknife_stations,
)
from .propagator import LayerStack
from .waveforms import traces_from_stream
from .wholespace import brune_moment_rate, triangle_moment_rate

__all__ = ["render", "get_state"]

STATE_KEY = "mtinv_v1"


# ==========================================================================
_WIDTH_SUPPORT: Dict[str, bool] = {}


def _wkw(fn, stretch: bool = True) -> Dict[str, Any]:
    name = getattr(fn, "__name__", repr(fn))
    ok = _WIDTH_SUPPORT.get(name)
    if ok is None:
        try:
            import inspect
            ok = "width" in inspect.signature(fn).parameters
        except Exception:
            ok = False
        _WIDTH_SUPPORT[name] = ok
    return {"width": "stretch" if stretch else "content"} if ok \
        else {"use_container_width": bool(stretch)}


_W = _wkw(st.dataframe)
_WP = _wkw(st.plotly_chart)
_WB = _wkw(st.button)
_WD = _wkw(st.download_button)
_WE = _wkw(st.data_editor)
_WPY = _wkw(st.pyplot)


def _bordered():
    """A bordered box, so that every figure stands apart from its neighbours."""
    try:
        return st.container(border=True)
    except TypeError:                                            # pragma: no cover
        return st.container()


def _pyplot(fig):
    with _bordered():
        st.pyplot(fig, **_WPY)


def _plotly(fig, key=None):
    if fig is not None:
        with _bordered():
            st.plotly_chart(fig, config={"displaylogo": False}, key=key, **_WP)


def _toggle(label, value=False, **kw):
    return (st.toggle if hasattr(st, "toggle") else st.checkbox)(label, value=value, **kw)


# ==========================================================================
class MTSession:
    """Everything the page keeps between reruns."""

    def __init__(self):
        self.greens_config = GreensConfig(nt=512, dt=0.4, f_max_hz=0.25,
                                          damping=2.0)
        self.inversion_config = InversionConfig(bandpass_hz=(0.03, 0.10),
                                                window_s=150.0)
        self.geometry = None
        self.traces: List[TraceData] = []
        self.prep_report = None
        self.greens_cache: Dict[Any, Any] = {}
        self.solution = None
        self.scan = None
        self.bootstrap = None
        self.jackknife = None
        self.source_duration_s = 2.0
        self.units = "displacement"
        self.depths: List[float] = []
        self.messages: List[str] = []
        self.last_timing: Dict[str, float] = {}

    def moment_history(self) -> np.ndarray:
        """A causal smooth step of unit final moment."""
        nt, dt = int(self.greens_config.nt), float(self.greens_config.dt)
        rise = max(float(self.source_duration_s), 2.0 * dt)
        t = np.arange(nt) * dt
        x = np.clip(t / rise, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def cache_key(self, depth: float, stack_name: str, coords) -> Tuple:
        c = self.greens_config
        return (round(float(depth), 3), stack_name, c.nt, c.dt, c.f_max_hz,
                c.damping, c.free_surface, tuple(np.round(coords, 3).ravel()))


def get_state() -> MTSession:
    ss = st.session_state.get(STATE_KEY)
    if ss is None:
        ss = MTSession()
        st.session_state[STATE_KEY] = ss
        return ss
    template = MTSession()
    for name, value in vars(template).items():
        if not hasattr(ss, name):
            setattr(ss, name, value)
    return ss


def _rerun() -> None:
    fn = getattr(st, "rerun", None) or getattr(st, "experimental_rerun")
    fn()


# ==========================================================================
def render() -> None:
    theme.inject_theme_css()
    st.markdown(f'<div class="{theme.SCOPED_CONTAINER_CLASS}">', unsafe_allow_html=True)
    ss = get_state()
    ctx = exchange.read_event_context(st.session_state)
    # The header is drawn last, into a slot at the top, so it shows the
    # result of a button pressed in this very run (Invert, depth scan,
    # Determine) instead of the previous one.
    header_slot = st.container()

    tabs = st.tabs(["📥 Data", "🌐 Green's functions", "🎯 Invert",
                    "📉 Depth", "🎲 Uncertainty", "📤 Export"], key="mt_main_tabs")
    with tabs[0]:
        _tab_data(ss, ctx)
    with tabs[1]:
        _tab_greens(ss, ctx)
    with tabs[2]:
        _tab_invert(ss, ctx)
    with tabs[3]:
        _tab_depth(ss, ctx)
    with tabs[4]:
        _tab_uncertainty(ss, ctx)
    with tabs[5]:
        _tab_export(ss, ctx)
    with header_slot:
        _header(ss, ctx)
    st.markdown("</div>", unsafe_allow_html=True)


def _header(ss: MTSession, ctx) -> None:
    sol = ss.solution
    st.markdown('<div class="eq-header-card">', unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    with left:
        st.markdown("### 🌊 Moment Tensor Inversion")
        st.caption("Full-waveform inversion against discrete-wavenumber "
                   "Green's functions for the project's velocity model")
    with right:
        if ctx.event_id:
            st.caption(f"event **{ctx.event_id}**")
        if ctx.origin is not None:
            st.caption(f"{ctx.origin.latitude:.4f}, {ctx.origin.longitude:.4f}, "
                       f"{ctx.origin.depth_km:.2f} km "
                       f"({ctx.sources.get('origin', 'unknown source')})")
    _note = exchange.origin_note(ctx)
    if _note:
        st.warning(_note)
    if sol is not None:
        dec = sol.moment_tensor.decomposition
        c = st.columns(6)
        c[0].metric("Mw", sol.mw_text,
                    help=None if sol.magnitude_valid else sol.magnitude_note)
        c[1].metric("depth", f"{sol.depth_km:.1f} km")
        c[2].metric("variance reduction", f"{sol.variance_reduction:.0f} %")
        c[3].metric("DC", f"{dec.dc_percent:.0f} %")
        c[4].metric("CLVD", f"{dec.clvd_percent:+.0f} %")
        c[5].metric("ISO", f"{dec.iso_percent:+.0f} %")
    st.markdown("</div>", unsafe_allow_html=True)


# ==========================================================================
def _example_panel(ss: MTSession) -> None:
    from utils import examples

    if not examples.available("ridgecrest"):
        return
    ref = examples.reference("ridgecrest").get("moment_tensor_SCSN", {})
    body = (
        "Loads the event into the Earthquake Location session (waveforms, "
        "responses, picks, southern-California model) and sets the band to "
        "0.05-0.12 Hz, which suits Mw 4-4.8 at regional distances.  Then: remove "
        "the instrument response below, **Prepare waveforms**, compute the Green's "
        "functions at 11 km and invert (deviatoric).  This application gives "
        "Mw 4.54, 233/87/-49, VR 83 %.\n\n"
        f"SCSN moment tensor to compare with: Mw {ref.get('mw', 0):.2f}, "
        f"{ref.get('strike', 0)}/{ref.get('dip', 0)}/{ref.get('rake', 0)}, depth "
        f"{ref.get('depth_km', 0):.0f} km, VR {ref.get('variance_reduction_percent', 0)} %."
    )
    if examples.example_box("mt_example_load", examples.RIDGECREST_TITLE, body,
                            "📥 Load the example event"):
        from modules.location.ui import get_state as location_state, load_example
        try:
            load_example(location_state())
        except Exception as exc:
            st.error(f"The example could not be loaded: {exc}")
            return
        for k in ("mt_corrected", "mt_units_seen"):
            st.session_state.pop(k, None)
        ss.traces, ss.prep_report = [], None
        ss.greens_cache.clear()
        ss.solution = ss.scan = ss.bootstrap = ss.jackknife = None
        ss.inversion_config = InversionConfig(bandpass_hz=(0.05, 0.12),
                                              window_s=ss.inversion_config.window_s)
        _rerun()


def _tab_data(ss: MTSession, ctx) -> None:
    _example_panel(ss)
    st.markdown("#### Waveforms")
    if ctx.missing:
        st.warning("**Not ready yet.** This page needs:\n\n"
                   + "\n".join(f"- {m}" for m in ctx.missing))
    st.caption(
        "The Green's functions are displacement in metres per newton metre of "
        "moment, so the data have to be displacement in metres with the "
        "instrument response removed.  Otherwise the mechanism may be correct "
        "while the moment is not.")

    # The Location project keeps raw counts; a corrected copy made here (or
    # nothing) is what this page inverts.  The project stream is never changed.
    corr = st.session_state.get("mt_corrected")
    if corr and corr.get("event") == ctx.event_id and corr.get("n_raw") == \
            (len(ctx.stream) if ctx.stream is not None else 0):
        stream = corr["stream"]
    else:
        corr, stream = None, ctx.stream
    inventory = getattr(ctx.project, "inventory", None)

    # What the stream itself says about its units (processing history or
    # amplitude), so a counts stream is caught before it is inverted.
    guessed, why = (None, "")
    if stream is not None:
        try:
            from modules.mechanism.components import guess_units
            guessed, why = guess_units(stream)
        except Exception:
            guessed, why = None, ""
    if guessed in ("displacement", "velocity", "counts") and \
            st.session_state.get("mt_units_seen") != (ctx.event_id, guessed):
        ss.units = guessed
        st.session_state["mt_units_seen"] = (ctx.event_id, guessed)
    if guessed:
        msg = f"The waveforms look like **{guessed}** ({why})."
        if guessed in ("counts", "acceleration"):
            st.error(msg + ("  The Earthquake Location project keeps the raw "
                            "records on purpose; remove the response here with "
                            "the project's StationXML." if inventory is not None else
                            "  No StationXML with responses is loaded in the "
                            "Location project: load one there, or remove the "
                            "response on the Data Processing page."))
        else:
            st.info(msg + ("  (Corrected copy made on this page; the Location "
                           "project still holds the raw records.)" if corr else ""))
    elif why:
        st.caption(f"Units: {why} — set them below.")

    if inventory is not None and stream is not None and len(stream):
        # The correction is always applied to the records as they arrived; when
        # those are already velocity or displacement, a second removal would
        # divide by the instrument gain again.
        raw_units = guessed
        if corr is not None:
            try:
                from modules.mechanism.components import guess_units
                raw_units = guess_units(ctx.stream)[0]
            except Exception:
                raw_units = None
        locked = raw_units in ("velocity", "displacement")
        if locked:
            st.caption(f"The records already arrive as **{raw_units}**: the instrument "
                       "response was removed before they reached this page, so the "
                       "button below is locked to prevent a second removal.")
            if st.checkbox("These records are raw counts despite the detection: "
                           "allow the correction", value=False,
                           key=f"mt_rm_override_{ctx.event_id}"):
                locked = False
        b1, b2 = st.columns([3, 1])
        label = ("🧹 Remove instrument response (StationXML → velocity)" if corr is None
                 else "🧹 Redo the instrument correction")
        if b1.button(label, type="primary" if guessed == "counts" else "secondary",
                     key="mt_rm_resp", disabled=locked, **_WB):
            from modules.mechanism.components import remove_response_copy
            with st.spinner(f"correcting {len(ctx.stream)} traces..."):
                fixed, failed = remove_response_copy(ctx.stream, inventory, "VEL")
            st.session_state["mt_corrected"] = {
                "event": ctx.event_id, "stream": fixed, "failed": failed,
                "n_raw": len(ctx.stream)}
            st.session_state.pop("mt_units_seen", None)
            ss.traces, ss.prep_report = [], None
            ss.greens_cache.clear()
            ss.solution = ss.scan = ss.bootstrap = ss.jackknife = None
            _rerun()
        if corr is not None and b2.button("↩ Use raw records", key="mt_rm_undo", **_WB):
            st.session_state.pop("mt_corrected", None)
            st.session_state.pop("mt_units_seen", None)
            _rerun()
        if corr is not None:
            ok_n = len(corr["stream"])
            st.caption(f"Response removed to velocity on {ok_n} of {corr['n_raw']} "
                       f"traces (pre-filter 0.005–0.01 Hz … below Nyquist, water "
                       f"level 60).")
            if corr.get("failed"):
                with st.expander(f"{len(corr['failed'])} trace(s) could not be "
                                 f"corrected and are left out"):
                    st.dataframe(pd.DataFrame(
                        [{"trace": k, "reason": v} for k, v in sorted(corr["failed"].items())]),
                        hide_index=True, **_W)

    c1, c2, c3, c4 = st.columns(4)
    ss.units = c1.selectbox("data are", ["displacement", "velocity", "counts"],
                            index=["displacement", "velocity",
                                   "counts"].index(ss.units))
    rate = c2.number_input("resample to (Hz)", 0.5, 20.0,
                           float(1.0 / ss.greens_config.dt), 0.5)
    max_d = c3.number_input("maximum distance (km)", 20.0, 1500.0, 400.0, 10.0)
    min_d = c4.number_input("minimum distance (km)", 0.0, 500.0, 0.0, 5.0)
    # Keep the Green's function record long enough to hold the surface waves
    # at the farthest station (distance / 2.6 km/s + 60 s), whatever the rate.
    ss.greens_config.dt = 1.0 / float(rate)
    need_s = max(204.8, float(max_d) / 2.6 + 60.0)
    ss.greens_config.nt = int(2 ** math.ceil(math.log2(need_s * float(rate))))
    st.caption(f"Green's functions: {ss.greens_config.nt} samples at "
               f"{float(rate):g} Hz = {ss.greens_config.nt / float(rate):.0f} s of record.")

    disabled = stream is None or not ctx.ready
    if st.button("📥 Prepare waveforms", type="primary", disabled=disabled, **_WB):
        try:
            from modules.location.traveltime import Layered1DEngine
            eng = Layered1DEngine(
                ctx.velocity_model, depth_min_km=-5.0,
                depth_max_km=max(80.0, ctx.velocity_model.max_useful_depth_km()))
            ss.geometry = compute_ray_geometry(ctx.origin, ctx.stations, eng,
                                               ctx.velocity_model, phases=("P", "S"))
            ss.traces, ss.prep_report = traces_from_stream(
                stream, ctx.origin, ss.geometry, units=ss.units,
                target_sampling_rate=float(rate),
                max_distance_km=float(max_d), min_distance_km=float(min_d),
                inventory=inventory)
            # Clipped or wildly over-amplified stations dominate a least-squares
            # fit; switch them off up front and say why (they can be re-ticked).
            from modules.mechanism.components import screen_records, screen_stations
            from modules.mtinv.inversion import station_window
            flagged = screen_stations(ctx.stream, ss.traces)
            g_len = ss.greens_config.nt * ss.greens_config.dt
            p_times, wins = {}, {}
            for t in ss.traces:
                ray = ss.geometry.get(t.station, "P") if ss.geometry is not None else None
                if ray is not None and getattr(ray, "valid", False):
                    p_times[t.station] = float(ray.travel_time_s)
                wins[t.station] = station_window(t.distance_km, ss.inversion_config, g_len)
            rec_off, comp_off = screen_records(
                ctx.stream, ss.traces, p_times, wins,
                tuple(ss.inversion_config.bandpass_hz), inventory=inventory)
            for k, v in rec_off.items():
                flagged.setdefault(k, v)
            n_snr = sum(1 for v in flagged.values() if "signal-to-noise" in v)
            for t in ss.traces:
                if t.station in flagged:
                    t.use = False
                elif t.station in comp_off:
                    t.use_components = comp_off[t.station]
            if flagged:
                ss.prep_report.warnings.append(
                    "switched off (re-tick in the table to override): "
                    + "; ".join(f"{k}: {v}" for k, v in sorted(flagged.items())))
            if comp_off:
                ss.prep_report.warnings.append(
                    "single components switched off: " + "; ".join(
                        f"{k} keeps {''.join(c for c, u in zip('NEZ', v) if u)}"
                        for k, v in sorted(comp_off.items())))
            if ss.traces and n_snr >= 0.3 * len(ss.traces):
                ss.prep_report.warnings.append(
                    f"{n_snr} of {len(ss.traces)} stations have too little signal "
                    f"in {ss.inversion_config.bandpass_hz[0]:g}-"
                    f"{ss.inversion_config.bandpass_hz[1]:g} Hz.  The whole event is "
                    f"probably buried in noise or in the coda of a larger "
                    f"earthquake (such as the first hours of an aftershock sequence); "
                    f"a waveform moment tensor may not be possible for it.")
            ss.greens_cache.clear()
            ss.solution = ss.scan = ss.bootstrap = ss.jackknife = None
            st.success(f"{len(ss.traces)} stations prepared"
                       + (f", {len(flagged)} switched off" if flagged else ""))
        except Exception:
            st.error("Preparation failed.")
            st.code(traceback.format_exc())

    if ss.prep_report is not None:
        for w in ss.prep_report.warnings:
            st.warning(w)
        if ss.prep_report.skipped:
            with st.expander(f"{len(ss.prep_report.skipped)} station(s) skipped"):
                st.dataframe(pd.DataFrame(
                    [{"station": k, "reason": v}
                     for k, v in sorted(ss.prep_report.skipped.items())]),
                    hide_index=True, **_W)

    if ss.traces:
        rows = [{
            "use": t.use, "station": t.station, "network": t.network,
            "distance km": round(t.distance_km, 1),
            "azimuth °": round(t.azimuth_deg, 1),
            "samples": t.nt, "dt s": round(t.dt, 4),
            "start offset s": round(t.start_offset_s, 2),
            "weight": round(t.weight, 2),
            "N": bool(t.use_components[0]), "E": bool(t.use_components[1]),
            "Z": bool(t.use_components[2]),
        } for t in ss.traces]
        st.caption("Untick **use** to drop a whole station, or untick one "
                   "component (N, E, Z) to drop only that channel, for example a "
                   "horizontal that is consistently out of phase with its "
                   "synthetic.  Then press *Apply* and invert again.")
        edited = st.data_editor(pd.DataFrame(rows), hide_index=True,
                                key="mt_trace_editor",
                                disabled=[c for c in rows[0]
                                          if c not in ("use", "weight", "N", "E", "Z")],
                                **_WE)
        if st.button("💾 Apply station selection", **_WB):
            for t, (_i, r) in zip(ss.traces, edited.iterrows()):
                t.use = bool(r["use"])
                t.weight = float(r["weight"])
                t.use_components = (bool(r["N"]), bool(r["E"]), bool(r["Z"]))
                if not any(t.use_components):
                    t.use = False
            ss.greens_cache.clear()
            st.success("selection applied")
        _plotly(mt_plots.station_geometry_figure(ss.traces, ss.solution),
                key="mt_geom")


# ==========================================================================
def _tab_greens(ss: MTSession, ctx) -> None:
    st.markdown("#### Green's functions")
    st.caption(
        "Discrete wavenumber integration with Kennett reflection matrices, in "
        "the project's velocity model.  This is the expensive step; the "
        "result is cached against the model, the depth, the station geometry "
        "and these settings, so changing only the inversion band below requires "
        "no new computation.")
    g = ss.greens_config
    c1, c2, c3, c4 = st.columns(4)
    g.nt = int(c1.selectbox("samples", [256, 512, 1024, 2048],
                            index=[256, 512, 1024, 2048].index(int(g.nt))
                            if int(g.nt) in (256, 512, 1024, 2048) else 1))
    g.f_max_hz = float(c2.number_input("maximum frequency (Hz)", 0.05, 5.0,
                                       float(g.f_max_hz), 0.05))
    g.damping = float(c3.number_input("pole damping (1/T)", 0.5, 8.0,
                                      float(g.damping), 0.5,
                                      help="Bouchon's imaginary frequency; "
                                           "larger suppresses wrap-around "
                                           "more strongly and is undone "
                                           "exactly afterwards."))
    ss.source_duration_s = float(c4.number_input(
        "source rise time (s)", 0.2, 30.0, float(ss.source_duration_s), 0.2,
        help="The moment history is a smooth step of this duration.  For a "
             "regional inversion below 0.1 Hz the exact shape has little "
             "influence; at higher frequencies it affects the result."))
    st.caption(f"Record length {g.nt * g.dt:.0f} s at "
               f"{1.0 / g.dt:.2f} Hz sampling.")
    c1, c2, c3 = st.columns(3)
    g.kmax_factor = float(c1.number_input("wavenumber limit (x omega/Vs)", 1.0,
                                          8.0, float(g.kmax_factor), 0.5))
    g.kmax_evanescent = float(c2.number_input("evanescent range (x 1/depth)",
                                              4.0, 80.0,
                                              float(g.kmax_evanescent), 2.0))
    qp = c3.number_input("Q (0 = elastic)", 0.0, 3000.0, 0.0, 25.0)

    depth = st.number_input(
        "source depth for a single run (km)", 0.5, 200.0,
        float(ctx.origin.depth_km) if ctx.origin is not None else 10.0, 0.5)

    ready = bool(ss.traces) and ctx.velocity_model is not None
    if st.button("🌐 Compute Green's functions", type="primary",
                 disabled=not ready, **_WB):
        _compute_greens(ss, ctx, float(depth), qp)

    if ss.greens_cache:
        st.success(f"{len(ss.greens_cache)} depth(s) cached: "
                   + ", ".join(f"{k[0]:.1f} km" for k in ss.greens_cache))
        if ss.last_timing:
            st.caption("  ".join(f"{k}: {v:.1f} s"
                                 for k, v in ss.last_timing.items()))


def _stack(ss: MTSession, ctx, qp: float) -> LayerStack:
    stack = LayerStack.from_model(ctx.velocity_model)
    if qp and qp > 0:
        n = stack.n_layers
        stack = LayerStack(stack.top_km, stack.vp_kms, stack.vs_kms,
                           stack.rho_gcm3, np.full(n, float(qp)),
                           np.full(n, float(qp) / 2.0), stack.name)
    return stack


def _compute_greens(ss: MTSession, ctx, depth: float, qp: float):
    used = [t for t in ss.traces if t.use]
    if not used:
        st.error("No stations selected.")
        return None
    r = [t.distance_km for t in used]
    az = [t.azimuth_deg for t in used]
    key = ss.cache_key(depth, getattr(ctx.velocity_model, "name", ""),
                       np.array([r, az]))
    if key in ss.greens_cache:
        return ss.greens_cache[key]
    bar = st.progress(0.0, text="wavenumber integration...")

    def prog(done, total, msg):
        bar.progress(min(1.0, (done + 1) / max(total, 1)), text=msg)

    try:
        t0 = time.time()
        res = greens_spectrum(_stack(ss, ctx, qp), depth, r, az,
                              ss.greens_config, progress=prog)
        ss.greens_cache[key] = res
        ss.last_timing[f"{depth:.1f} km"] = time.time() - t0
        bar.progress(1.0, text=f"done in {time.time() - t0:.1f} s")
        return res
    except Exception:
        bar.empty()
        st.error("The Green's function calculation failed.")
        st.code(traceback.format_exc())
        return None


# ==========================================================================
def _tab_invert(ss: MTSession, ctx) -> None:
    st.markdown("#### Inversion")
    if not hasattr(ss.inversion_config, "window_mode"):      # config without window settings
        ss.inversion_config = InversionConfig(bandpass_hz=ss.inversion_config.bandpass_hz)
    cfg = ss.inversion_config
    c1, c2, c3, c4 = st.columns(4)
    lo = c1.number_input("band low (Hz)", 0.005, 1.0, float(cfg.bandpass_hz[0]),
                         0.005, format="%.3f")
    hi = c2.number_input("band high (Hz)", 0.02, 2.0, float(cfg.bandpass_hz[1]),
                         0.005, format="%.3f")
    cfg.bandpass_hz = (float(lo), float(hi))
    modes = ["per station (follows the move-out)", "same for all stations"]
    mode = c3.radio("fitting window", modes,
                    index=0 if cfg.window_mode == "station" else 1,
                    help="Per station: from 10 s before distance/8 km/s to 60 s "
                         "after distance/2.6 km/s, so P, S and the surface waves "
                         "are inside the window at every distance.  'Same for "
                         "all' cuts the surface waves off distant stations.")
    cfg.window_mode = "station" if mode == modes[0] else "fixed"
    if cfg.window_mode == "station":
        cfg.window_post_s = float(c4.number_input(
            "seconds after the surface waves", 0.0, 200.0,
            float(cfg.window_post_s), 5.0))
    else:
        cfg.window_s = float(c4.number_input("window length (s)", 20.0, 600.0,
                                             float(cfg.window_s), 10.0))
        cfg.window_start_s = float(c4.number_input(
            "window start (s after origin)", -60.0, 300.0,
            float(cfg.window_start_s), 5.0))
    c1, c2, c3, c4 = st.columns(4)
    cfg.constraint = c1.selectbox(
        "constraint", ["deviatoric", "full", "dc"],
        index=["deviatoric", "full", "dc"].index(cfg.constraint),
        help="'deviatoric' is the standard choice for a tectonic earthquake; "
             "'full' allows an isotropic component and needs excellent "
             "azimuthal coverage before it can be interpreted; 'dc' forces a "
             "pure double couple.")
    cfg.max_shift_s = float(c2.number_input("maximum time shift (s)", 0.0, 40.0,
                                            float(cfg.max_shift_s), 1.0))
    cfg.n_shift_iterations = int(c3.number_input("alignment iterations", 1, 8,
                                                 int(cfg.n_shift_iterations)))
    cfg.distance_weight_exponent = float(c4.number_input(
        "distance weighting exponent", 0.0, 2.0,
        float(cfg.distance_weight_exponent), 0.1))

    if float(cfg.bandpass_hz[1]) > ss.greens_config.f_max_hz:
        st.warning(
            f"The inversion band reaches {cfg.bandpass_hz[1]:g} Hz but the "
            f"Green's functions were only computed to "
            f"{ss.greens_config.f_max_hz:g} Hz.  Raise the maximum frequency "
            f"on the previous tab; otherwise the synthetics lack energy that is "
            f"present in the data.")

    ready = bool(ss.greens_cache) and bool([t for t in ss.traces if t.use])
    if not ready:
        st.info("Prepare the waveforms and compute the Green's functions first.")
    if st.button("🎯 Invert", type="primary", disabled=not ready, **_WB):
        try:
            key = sorted(ss.greens_cache)[0] if len(ss.greens_cache) == 1 else None
            if key is None:
                depth = float(ctx.origin.depth_km) if ctx.origin else 10.0
                key = min(ss.greens_cache, key=lambda k: abs(k[0] - depth))
            g = ss.greens_cache[key]
            with st.spinner("solving..."):
                ss.solution = invert_moment_tensor(
                    g, [t for t in ss.traces if t.use], cfg,
                    ss.moment_history(), depth_km=key[0])
            exchange.publish_moment_tensor(st.session_state, ss.solution,
                                           ctx.event_id)
        except Exception:
            st.error("The inversion failed.")
            st.code(traceback.format_exc())

    sol = ss.solution
    if sol is None:
        return
    for w in sol.warnings:
        if w.startswith("Mw is not meaningful"):
            st.error("**" + w.split(":")[0] + ".** " + w.split(":", 1)[1].strip())
        else:
            st.warning(w)

    # One click for the station rule: drop what the fit itself says is bad,
    # invert once more, and say what was dropped.
    lim = 0.8 * float(cfg.max_shift_s)
    rule_bad = sorted(sta for sta, v in sol.station_vr.items()
                      if v < 40.0 or abs(sol.time_shifts_s.get(sta, 0.0)) >= lim)
    if rule_bad:
        st.info(f"Station rule: {len(rule_bad)} station(s) have VR < 40 % or a time "
                f"shift at the limit (>= {lim:g} s): {', '.join(rule_bad)}.")
        if st.button("🧹 Drop them and invert again", key="mt_rule", **_WB):
            for t in ss.traces:
                if t.station in rule_bad:
                    t.use = False
            key = min(ss.greens_cache, key=lambda k: abs(k[0] - sol.depth_km))
            with st.spinner("solving..."):
                ss.solution = invert_moment_tensor(
                    ss.greens_cache[key], [t for t in ss.traces if t.use], cfg,
                    ss.moment_history(), depth_km=key[0])
            ss.solution.warnings.insert(0, "station rule applied; dropped: "
                                        + ", ".join(rule_bad))
            exchange.publish_moment_tensor(st.session_state, ss.solution, ctx.event_id)
            _rerun()

    left, right = st.columns([2, 3])
    with left:
        fm = exchange.read_focal_mechanism(st.session_state)
        _plotly(mt_plots.beachball_figure(sol, fm), key="mt_beach")
        if _toggle("Show the best double couple separately", value=True, key="mt_show_dc"):
            _plotly(mt_plots.beachball_dc_figure(sol), key="mt_beach_dc")
            st.caption("The full tensor's colouring includes its CLVD part; the best double "
                       "couple has the same nodal planes and P/T axes with the non-double-couple "
                       "part removed. Kagan angles and catalogue comparisons use this one.")
        if fm is not None:
            k = kagan_angle(fm.plane1.as_tuple(),
                            sol.moment_tensor.planes[0].as_tuple())
            st.caption(
                f"The first-motion mechanism from the Focal Mechanism page "
                f"(faint lines) is {k:.0f}° away (Kagan). "
                + ("The two are consistent." if k < 30 else
                   "They disagree: check the polarities, the depth and the "
                   "alignment before accepting either solution."))
    with right:
        p1, p2 = sol.moment_tensor.planes
        dec = sol.moment_tensor.decomposition
        st.markdown("##### Solution")
        st.markdown(
            (f"- **M0** {sol.moment_tensor.m0:.3e} N m  (**Mw {sol.mw:.2f}**)\n"
             if sol.magnitude_valid else
             "- **M0 / Mw** not meaningful: the data are not instrument-corrected\n") +
            f"- **plane 1** {p1.strike:.0f}° / {p1.dip:.0f}° / {p1.rake:.0f}°\n"
            f"- **plane 2** {p2.strike:.0f}° / {p2.dip:.0f}° / {p2.rake:.0f}°\n"
            f"- **P axis** {sol.moment_tensor.axes['P'].azimuth:.0f}° / "
            f"{sol.moment_tensor.axes['P'].plunge:.0f}°, "
            f"**T axis** {sol.moment_tensor.axes['T'].azimuth:.0f}° / "
            f"{sol.moment_tensor.axes['T'].plunge:.0f}°\n"
            f"- **lune** γ {dec.lune_gamma:+.1f}°, δ {dec.lune_delta:+.1f}°")
        st.markdown("##### Tensor (NED, N m)")
        _m = np.asarray(sol.moment_tensor.m, dtype=float)
        _e = int(np.floor(np.log10(max(np.abs(_m).max(), 1e-30))))
        st.dataframe(pd.DataFrame(np.round(_m / 10.0 ** _e, 3),
                                  index=["N", "E", "D"], columns=["N", "E", "D"]),
                     **_W)
        st.caption(f"Values × 10^{_e} N m.")
        st.caption(f"Condition number of the design matrix "
                   f"{sol.condition_number:.1f}; "
                   f"{sol.n_stations} stations, {sol.n_samples} samples.")

    _plotly(mt_plots.waveform_fit_figure(sol, max_stations=1000), key="mt_fit")
    st.markdown("##### Per-station fit")
    st.dataframe(pd.DataFrame(
        [{"station": s, "variance reduction %": round(v, 1),
          "time shift s": round(sol.time_shifts_s.get(s, float("nan")), 2)}
         for s, v in sorted(sol.station_vr.items())]), hide_index=True, **_W)


# ==========================================================================
def _tab_depth(ss: MTSession, ctx) -> None:
    st.markdown("#### Depth")
    st.caption(
        "The waveforms constrain the depth far better than the arrival times "
        "usually do, because the surface-wave excitation is strongly depth "
        "dependent.  What matters is the shape of the curve, not its maximum: "
        "a flat curve means the depth is not resolved, and the module says so "
        "rather than reporting the accidental peak.")
    c1, c2, c3, c4 = st.columns(4)
    z0 = c1.number_input("from (km)", 0.5, 150.0, 0.5, 0.5)
    z1 = c2.number_input("to (km)", 1.0, 200.0, 30.0, 0.5)
    nz = int(c3.number_input("steps", 2, 25, 7))
    qp = c4.number_input("Q (0 = elastic)", 0.0, 3000.0, 0.0, 25.0,
                         key="depth_q")
    depths = list(np.linspace(float(z0), float(z1), nz))
    st.caption("Depths: " + ", ".join(f"{d:.1f}" for d in depths)
               + f" km — about {len(depths)} Green's function runs.")

    ready = bool([t for t in ss.traces if t.use]) and ctx.velocity_model is not None
    if st.button("📉 Run the depth scan", type="primary", disabled=not ready, **_WB):
        used = [t for t in ss.traces if t.use]
        r = [t.distance_km for t in used]
        az = [t.azimuth_deg for t in used]
        stack = _stack(ss, ctx, qp)
        bar = st.progress(0.0, text="depth scan...")

        def factory(z):
            key = ss.cache_key(z, getattr(ctx.velocity_model, "name", ""),
                               np.array([r, az]))
            if key not in ss.greens_cache:
                ss.greens_cache[key] = greens_spectrum(
                    stack, z, r, az, ss.greens_config)
            return ss.greens_cache[key]

        def prog(i, n, msg):
            bar.progress(min(1.0, (i + 1) / max(n, 1)), text=msg)

        try:
            t0 = time.time()
            ss.scan = depth_scan(factory, used, depths, ss.inversion_config,
                                 ss.moment_history(), progress=prog)
            ss.solution = ss.scan.best
            exchange.publish_moment_tensor(st.session_state, ss.solution,
                                           ctx.event_id)
            bar.progress(1.0, text=f"done in {time.time() - t0:.0f} s")
            # The Invert tab was drawn before this button ran; redraw so it
            # shows the depth-scan solution, not the previous inversion.
            _rerun()
        except Exception:
            bar.empty()
            st.error("The depth scan failed.")
            st.code(traceback.format_exc())

    if ss.scan is None:
        return
    _plotly(mt_plots.depth_curve_figure(ss.scan), key="mt_depth")
    rows = []
    for s in ss.scan.solutions:
        p = s.moment_tensor.planes[0]
        d = s.moment_tensor.decomposition
        rows.append({"depth km": round(s.depth_km, 1),
                     "VR %": round(s.variance_reduction, 1),
                     "Mw": round(s.mw, 2) if s.magnitude_valid else None,
                     "strike": round(p.strike), "dip": round(p.dip),
                     "rake": round(p.rake),
                     "DC %": round(d.dc_percent), "CLVD %": round(d.clvd_percent),
                     "ISO %": round(d.iso_percent)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, **_W)
    z, vr = ss.scan.curve()
    good = [zz for zz, v in zip(z, vr) if v > np.max(vr) - 5.0]
    ib = int(np.argmax(vr))
    if len(z) > 2 and ib in (0, len(z) - 1):
        side = "shallowest" if ib == 0 else "deepest"
        st.warning(
            f"The best depth ({z[ib]:.1f} km) is the **{side} depth scanned**: the "
            f"curve is still rising at the edge of the range, so the depth is "
            f"**not resolved** by this scan -- the true optimum may lie beyond it, "
            f"or the waveforms may not constrain it.  "
            + ("Very shallow sources (< 2-3 km) are rarely resolved at 0.05-0.15 Hz; "
               "report the depth as 'shallow, poorly constrained' and invert at the "
               "location depth." if ib == 0 else
               "Extend the scan deeper and run it again."))
    st.caption(
        f"Depths within 5 percentage points of the best variance reduction: "
        f"{min(good):.1f}–{max(good):.1f} km.  That range, not the single "
        f"best value, is the appropriate depth estimate.")


# ==========================================================================
def _tab_uncertainty(ss: MTSession, ctx) -> None:
    st.markdown("#### Uncertainty")
    if ss.solution is None:
        st.info("Invert first.")
        return
    st.caption(
        "Two questions: does the answer depend on one station (jackknife), "
        "and is the non-double-couple component required by the data "
        "(bootstrap)?  A CLVD whose bootstrap interval straddles zero is not "
        "a physical result and should not be interpreted.")
    c1, c2 = st.columns(2)
    n_boot = int(c1.number_input("bootstrap resamples", 20, 1000, 100, 20))
    run_jk = c2.checkbox("also run the leave-one-out jackknife", value=True)

    used = [t for t in ss.traces if t.use]
    key = min(ss.greens_cache,
              key=lambda k: abs(k[0] - ss.solution.depth_km)) if ss.greens_cache else None
    if st.button("🎲 Estimate the uncertainty", type="primary",
                 disabled=key is None, **_WB):
        g = ss.greens_cache[key]
        bar = st.progress(0.0, text="resampling...")

        def prog(i, n, msg):
            bar.progress(min(1.0, (i + 1) / max(n, 1)), text=msg)

        try:
            ss.bootstrap = bootstrap_stations(g, used, n=n_boot,
                                              config=ss.inversion_config,
                                              moment_history=ss.moment_history(),
                                              progress=prog)
            if run_jk:
                ss.jackknife = jackknife_stations(g, used, ss.inversion_config,
                                                  ss.moment_history())
            bar.progress(1.0, text="done")
        except Exception:
            bar.empty()
            st.error("The uncertainty estimate failed.")
            st.code(traceback.format_exc())

    b = ss.bootstrap
    if b:
        c = st.columns(5)
        c[0].metric("mechanism scatter", f"{b['kagan']['std']:.0f}°")
        c[1].metric("Mw", f"{b['mw']['mean']:.2f} ± {b['mw']['std']:.2f}"
                    if b.get("magnitude_valid", True) else "n/a (counts)")
        c[2].metric("DC", f"{b['dc_percent']['mean']:.0f} ± "
                          f"{b['dc_percent']['std']:.0f} %")
        c[3].metric("CLVD", f"{b['clvd_percent']['mean']:+.0f} ± "
                            f"{b['clvd_percent']['std']:.0f} %")
        c[4].metric("ISO", f"{b['iso_percent']['mean']:+.0f} ± "
                           f"{b['iso_percent']['std']:.0f} %")
        if not b.get("magnitude_valid", True):
            st.error("The data are not instrument-corrected, so this bootstrap cannot "
                     "judge the non-double-couple part: every station's gain distorts "
                     "its amplitudes, and resampling stations does not remove a bias "
                     "they all share.  Remove the response (Data tab), invert again, "
                     "and repeat the bootstrap.")
        elif b.get("clvd_significant") or b.get("iso_significant"):
            st.success("The non-double-couple component is required by the "
                       "data: its bootstrap interval excludes zero.")
        else:
            st.info("The non-double-couple component is **not** required by "
                    "the data — its bootstrap interval includes zero — and "
                    "should not be interpreted as physical.")
        _plotly(mt_plots.lune_figure(ss.solution, b), key="mt_lune")
    else:
        _plotly(mt_plots.lune_figure(ss.solution), key="mt_lune0")

    jk = ss.jackknife
    if jk:
        st.markdown("##### Leave one station out")
        st.dataframe(pd.DataFrame([
            {"dropped": r["dropped"], "Kagan °": round(r["kagan_deg"], 1),
             "ΔMw": round(r["d_mw"], 3),
             "ΔDC %": round(r["d_dc_percent"], 1),
             "ΔCLVD %": round(r["d_clvd_percent"], 1),
             "ΔISO %": round(r["d_iso_percent"], 1),
             "VR %": round(r["variance_reduction"], 1)}
            for r in jk["leave_one_out"]]), hide_index=True, **_W)
        if jk["worst"] and jk["worst"]["kagan_deg"] > 20.0:
            st.warning(
                f"Dropping {jk['worst']['dropped']} rotates the mechanism by "
                f"{jk['worst']['kagan_deg']:.0f}°.  One station dominates "
                f"the solution; examine its waveform fit before relying on the result.")


# ==========================================================================
def _tab_export(ss: MTSession, ctx) -> None:
    sol = ss.solution
    if sol is None:
        st.info("Invert first.")
        return
    eid = ctx.event_id or "event"
    gcfg = {}
    if ss.greens_cache:
        k = min(ss.greens_cache, key=lambda x: abs(x[0] - sol.depth_km))
        gcfg = ss.greens_cache[k].config

    st.markdown("#### Methods paragraph")
    text = export_mod.methods_paragraph(
        sol, getattr(ctx.velocity_model, "name", ""), gcfg, ss.scan,
        ss.bootstrap, ss.jackknife)
    st.text_area("Methods text (plain text, for copying)", text, height=280)

    st.divider()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button("⬇️ QuakeML", key="mt_qml",
                           data=_quakeml(sol, eid, ctx, ss.bootstrap),
                           file_name=f"{eid}_momenttensor.xml",
                           mime="application/xml", **_WD)
        st.download_button("⬇️ station fit (CSV)", key="mt_sta",
                           data=export_mod.station_table_csv(sol),
                           file_name=f"{eid}_mt_stations.csv",
                           mime="text/csv", **_WD)
    with c2:
        if ss.scan is not None:
            st.download_button("⬇️ depth curve (CSV)", key="mt_dep",
                               data=export_mod.depth_curve_csv(ss.scan),
                               file_name=f"{eid}_mt_depth.csv",
                               mime="text/csv", **_WD)
        st.download_button("⬇️ waveforms (CSV)", key="mt_wf",
                           data=export_mod.synthetics_csv(sol),
                           file_name=f"{eid}_mt_waveforms.csv",
                           mime="text/csv", **_WD)
    with c3:
        st.download_button("⬇️ solution (JSON)", key="mt_json",
                           data=json.dumps(export_mod.solution_to_dict(
                               sol, eid, ctx.origin, ss.bootstrap,
                               ss.jackknife, ss.scan), indent=2, default=float),
                           file_name=f"{eid}_momenttensor.json",
                           mime="application/json", **_WD)

    st.divider()
    st.markdown("#### Summary figure (vector PDF)")
    if st.button("🖨 Render", **_WB):
        try:
            import matplotlib
            matplotlib.use("Agg")
            fig = mt_plots.publication_summary(sol, ss.scan)
            _pyplot(fig)
            buf = io.BytesIO()
            fig.savefig(buf, format="pdf", bbox_inches="tight")
            st.download_button("⬇️ summary (PDF)", key="mt_pdf",
                               data=buf.getvalue(),
                               file_name=f"{eid}_momenttensor.pdf",
                               mime="application/pdf", **_WD)
        except Exception:
            st.error("The figure could not be rendered.")
            st.code(traceback.format_exc())

    st.divider()
    st.markdown("#### Full tensor and best double couple")
    if st.button("🖨 Draw the double-couple figures", key="mt_dc_render", **_WB):
        try:
            import matplotlib
            matplotlib.use("Agg")
            pair = mt_plots.mt_dc_pair_figure(sol)
            _pyplot(pair)
            out = {}
            for nm, fig in (("pair", pair), ("dc", mt_plots.mt_dc_figure(sol))):
                for fmt in ("png", "pdf"):
                    buf = io.BytesIO()
                    fig.savefig(buf, format=fmt, dpi=300, bbox_inches="tight")
                    out[(nm, fmt)] = buf.getvalue()
            st.session_state["mt_dc_figs"] = (eid, out)
        except Exception:
            st.error("The figure could not be rendered.")
            st.code(traceback.format_exc())
    figs = st.session_state.get("mt_dc_figs")
    if figs and figs[0] == eid:
        d = st.columns(4)
        d[0].download_button("⬇️ double couple (PNG)", figs[1][("dc", "png")], f"{eid}_mt_double_couple.png",
                             "image/png", key="mt_dc_png", **_WD)
        d[1].download_button("⬇️ double couple (PDF)", figs[1][("dc", "pdf")], f"{eid}_mt_double_couple.pdf",
                             "application/pdf", key="mt_dc_pdf", **_WD)
        d[2].download_button("⬇️ full vs DC (PNG)", figs[1][("pair", "png")], f"{eid}_mt_full_vs_double_couple.png",
                             "image/png", key="mt_pair_png", **_WD)
        d[3].download_button("⬇️ full vs DC (PDF)", figs[1][("pair", "pdf")], f"{eid}_mt_full_vs_double_couple.pdf",
                             "application/pdf", key="mt_pair_pdf", **_WD)

    st.divider()
    from modules.mechanism.bulk_save import default_base, render_save_block
    from . import bulk as mt_bulk
    render_save_block(
        st, key="mt", title="Save all results of this event in one click", subfolder=eid,
        default_base_dir=default_base("moment_tensors"),
        build_items=lambda: mt_bulk.build_items(ss, ctx, eid),
        caption="QuakeML, JSON, the tensor (full and best double couple), station fit, waveforms, "
                "depth curve, jackknife and methods text; figures of the full tensor, the best double "
                "couple, both side by side, the summary, the lune, the depth curve, the station map "
                "(PNG 300 dpi + PDF) and every waveform fit (multi-page PDF). Nothing is drawn until "
                "you press the button.", wide=_WB)

    st.divider()
    st.markdown("#### Save into the project")
    if ctx.project is None:
        st.caption("No Earthquake Location project is open, so the downloads "
                   "above are the record.")
    elif st.button("💾 Write moment_tensor.json into the event folder", **_WB):
        try:
            edir = os.path.join(ctx.project.events_dir(), eid)
            os.makedirs(edir, exist_ok=True)
            path = os.path.join(edir, "moment_tensor.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(export_mod.solution_to_dict(
                    sol, eid, ctx.origin, ss.bootstrap, ss.jackknife, ss.scan),
                    fh, indent=2, default=float)
            st.success(f"written to {path}")
        except Exception:
            st.error("Could not write into the project.")
            st.code(traceback.format_exc())


def _quakeml(sol, eid, ctx, bootstrap) -> bytes:
    try:
        return export_mod.to_quakeml(sol, eid, ctx.origin, bootstrap=bootstrap)
    except Exception:
        return ("<!-- QuakeML export failed:\n" + traceback.format_exc()
                + "\n-->").encode("utf-8")
