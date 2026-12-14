"""
================================================================================
 ui.py  --  Streamlit interface for the Focal Mechanism module
================================================================================

One tab per stage of the work:

    Data -> Polarities -> Amplitude ratios -> Solve -> Stress -> Export

Nothing in this file computes science.  It reads the objects the Earthquake
Location module left in the session (through
:mod:`modules.mechanism.exchange`), collects polarities and amplitude ratios,
calls :mod:`modules.focmec.search`, and draws the figures from
:mod:`modules.focmec.plots`.  Keeping the physics out of the page is what lets
the same analysis be scripted over a catalogue.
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
from modules.mechanism import beachball as BB
from modules.mechanism import exchange
from modules.mechanism.geometry import compute_ray_geometry, takeoff_ensemble
from modules.mechanism.tensor import kagan_angle

from . import export as export_mod
from . import plots as fm_plots
from .amplitude import AmplitudeConfig, measure_amplitude_ratios
from .observations import (
    ObservationSet, PolarityObservation, attach_geometry, parse_polarity,
    polarities_from_picks, polarities_from_sac, quality_weight,
)
from .search import SearchConfig, grid_search, solve_focal_mechanism
from .stress import StressConfig, stress_inversion

__all__ = ["render", "get_state"]

STATE_KEY = "focmec_v1"


# ==========================================================================
#  Streamlit compatibility (the same per-widget detection the Location page
#  uses: `width=` arrived on different widgets in different releases, and
#  passing it to one that does not take it silently reaches Plotly's **kwargs
#  and produces a deprecation warning plus the wrong sizing).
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


def _rerun():
    (st.rerun if hasattr(st, "rerun") else st.experimental_rerun)()


def _already_corrected(raw_stream):
    """Units of the records as they arrived (before any copy made here).
    Returns (units or None, reason)."""
    if raw_stream is None or not len(raw_stream):
        return None, ""
    try:
        from modules.mechanism.components import guess_units
        return guess_units(raw_stream)
    except Exception:
        return None, ""


def _toggle(label, value=False, **kw):
    return (st.toggle if hasattr(st, "toggle") else st.checkbox)(label, value=value, **kw)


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
    if fig is None:
        return
    with _bordered():
        st.plotly_chart(fig, config={"displaylogo": False}, key=key, **_WP)


# ==========================================================================
#  Session
# ==========================================================================
class FocMecSession:
    """Everything the page keeps between reruns."""

    def __init__(self):
        self.search_config = SearchConfig()
        self.amplitude_config = AmplitudeConfig()
        self.stress_config = StressConfig()
        self.observations: Optional[ObservationSet] = None
        self.geometry = None
        self.ensemble: List[Any] = []
        self.solution = None
        self.grid_result = None
        self.stress_result = None
        self.measurements: List[Any] = []
        self.messages: List[str] = []
        self.manual_overrides: Dict[str, int] = {}
        self.excluded: set = set()
        self.last_context_signature: Any = None
        self.projection = BB.EQUAL_AREA

    def reset_solution(self):
        self.solution = None
        self.grid_result = None


def get_state() -> FocMecSession:
    ss = st.session_state.get(STATE_KEY)
    if ss is None:
        ss = FocMecSession()
        st.session_state[STATE_KEY] = ss
        return ss
    template = FocMecSession()
    for name, value in vars(template).items():
        if not hasattr(ss, name):
            setattr(ss, name, value)
    return ss



def _num_input(container, label, lo, hi, current, step, key, **kw):
    """A number box whose value sticks.

    Passing the configuration value back in as ``value`` on every rerun makes
    Streamlit treat the box as a new widget whenever that value changes, so a
    typed number can bounce back to the previous one.  The value lives under
    ``key`` in the session state instead, seeded once from the configuration.
    """
    if key not in st.session_state:
        st.session_state[key] = float(current)
    return container.number_input(label, float(lo), float(hi), step=float(step),
                                  key=key, **kw)


#: Shared with the Moment Tensor page: one instrument-corrected copy per event.
CORRECTED_KEY = "mt_corrected"


def _response_panel(ss, ctx):
    """Units check and one-click response removal for the amplitude ratios.

    Returns ``(stream to measure on, True if it is a corrected copy)``.  The
    corrected copy is the same one the Moment Tensor page makes (same session
    key), so correcting on either page serves both; the Location project's
    own raw stream is never modified.
    """
    corr = st.session_state.get(CORRECTED_KEY)
    n_raw = len(ctx.stream) if ctx.stream is not None else 0
    if corr and corr.get("event") == ctx.event_id and corr.get("n_raw") == n_raw:
        stream = corr["stream"]
    else:
        corr, stream = None, ctx.stream
    if stream is None or not len(stream):
        return stream, False
    inventory = getattr(ctx.project, "inventory", None)
    try:
        from modules.mechanism.components import guess_units
        units, why = guess_units(stream)
    except Exception:
        units, why = None, ""
    if units in ("counts", "acceleration"):
        st.error(f"The waveforms look like **{units}** ({why})."
                 + ("  Remove the response below with the project's StationXML."
                    if inventory is not None else
                    "  No StationXML with responses is loaded in the Location "
                    "project: load one there, or remove the response on the "
                    "Data Processing page."))
    elif units:
        st.info(f"The waveforms look like **{units}** ({why})."
                + ("  Corrected copy; the Location project keeps the raw "
                   "records." if corr else ""))
    # The correction is always applied to the records as they arrived.  When
    # those are already velocity or displacement (response removed on the
    # Data Processing page), a second removal would divide by the gain again.
    raw_units = units if corr is None else _already_corrected(ctx.stream)[0]
    st.session_state["fm_units_detected"] = (ctx.event_id, units, corr is not None)
    if inventory is not None:
        locked = raw_units in ("velocity", "displacement")
        if locked:
            st.caption(f"The records already arrive as **{raw_units}**: the instrument "
                       "response was removed before they reached this page, so the "
                       "button below is locked to prevent a second removal.")
            if st.checkbox("These records are raw counts despite the detection: "
                           "allow the correction", value=False,
                           key=f"fm_rm_override_{ctx.event_id}"):
                locked = False
        b1, b2 = st.columns([3, 1])
        label = ("🧹 Remove instrument response (StationXML → velocity)"
                 if corr is None else "🧹 Redo the instrument correction")
        if b1.button(label, key="fm_rm_resp", disabled=locked,
                     type="primary" if units == "counts" else "secondary", **_WB):
            from modules.mechanism.components import remove_response_copy
            with st.spinner(f"correcting {n_raw} traces..."):
                fixed, failed = remove_response_copy(ctx.stream, inventory, "VEL")
            st.session_state[CORRECTED_KEY] = {
                "event": ctx.event_id, "stream": fixed, "failed": failed,
                "n_raw": n_raw}
            st.rerun()
        if corr is not None and b2.button("↩ Use raw records", key="fm_rm_undo", **_WB):
            st.session_state.pop(CORRECTED_KEY, None)
            st.rerun()
        if corr is not None:
            st.caption(f"Response removed to velocity on {len(corr['stream'])} of "
                       f"{corr['n_raw']} traces (shared with the Moment Tensor page). "
                       f"Measure the ratios again after correcting.")
            if corr.get("failed"):
                with st.expander(f"{len(corr['failed'])} trace(s) could not be "
                                 f"corrected and are left out"):
                    st.dataframe(pd.DataFrame(
                        [{"trace": k, "reason": v}
                         for k, v in sorted(corr["failed"].items())]),
                        hide_index=True, **_W)
    return stream, corr is not None

# ==========================================================================
#  Entry point
# ==========================================================================
METHOD_FMSAC = "FMSAC"
METHOD_HASH = "Probabilistic polarities + amplitude ratios"


def render() -> None:
    theme.inject_theme_css()
    st.markdown(f'<div class="{theme.SCOPED_CONTAINER_CLASS}">', unsafe_allow_html=True)
    ss = get_state()
    ctx = exchange.read_event_context(st.session_state)
    # The header is drawn last, into a slot at the top, so it shows the
    # result of a button pressed in this very run (Invert, depth scan,
    # Determine) instead of the previous one.
    header_slot = st.container()

    # Two methods on one page.  FMSAC Web is Prof. Ali Kamel Attia's program,
    # run unchanged and fed the Earthquake Location event (modules/focmec/fmsac.py);
    # the probabilistic solver below is the application's own.
    method = st.radio(
        "Method",
        [METHOD_FMSAC, METHOD_HASH],
        horizontal=True, key="focmec_method",
        help="FMSAC: P-polarity grid search with Jansky take-off angles, "
             "interactive picking, manual nodal planes and MCMC/bootstrap "
             "uncertainty. Probabilistic: polarities and amplitude "
             "ratios with an ensemble uncertainty (Hardebeck & Shearer 2002, 2003).")
    if method == METHOD_FMSAC:
        from modules.focmec import fmsac

        def _publish(sol):
            exchange.publish_focal_mechanism(st.session_state, sol, None, ctx.event_id)

        _example_panel()
        fsol = fmsac.render_panel(ctx, publish=_publish)
        with header_slot:
            _header_fmsac(fsol, ctx)
        st.markdown("</div>", unsafe_allow_html=True)
        return

    tabs = st.tabs(["📥 Data", "🧭 Polarities", "📈 Amplitude ratios",
                    "🎯 Solve", "🧱 Stress", "📤 Export"], key="fm_main_tabs")
    with tabs[0]:
        _tab_data(ss, ctx)
    with tabs[1]:
        _tab_polarities(ss, ctx)
    with tabs[2]:
        _tab_amplitudes(ss, ctx)
    with tabs[3]:
        _tab_solve(ss, ctx)
    with tabs[4]:
        _tab_stress(ss, ctx)
    with tabs[5]:
        _tab_export(ss, ctx)
    with header_slot:
        _header(ss, ctx)
    st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
def _header_fmsac(sol, ctx) -> None:
    """Page header for the FMSAC Web method, in the same form as ``_header``."""
    st.markdown('<div class="eq-header-card">', unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    with left:
        st.markdown("### 📐 Focal Mechanism")
        st.caption("FMSAC: P first motions, take-off angles through the "
                   "velocity model, strike/dip/rake grid search, manual nodal planes and "
                   "MCMC/bootstrap uncertainty")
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
        c = st.columns(5)
        c[0].metric("NP1 strike / dip / rake",
                    f"{sol.plane1.strike:.0f}/{sol.plane1.dip:.0f}/{sol.plane1.rake:.0f}")
        c[1].metric("NP2 strike / dip / rake",
                    f"{sol.plane2.strike:.0f}/{sol.plane2.dip:.0f}/{sol.plane2.rake:.0f}")
        c[2].metric("polarity fit", f"{sol.fit_percent:.1f} %")
        c[3].metric("polarities used / misfit",
                    f"{sol.n_polarities} / {sol.n_polarity_misfits}")
        c[4].metric("solution", "manual" if sol.manual else "grid search")
    st.markdown("</div>", unsafe_allow_html=True)


def _header(ss: FocMecSession, ctx) -> None:
    sol = ss.solution
    st.markdown('<div class="eq-header-card">', unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    with left:
        st.markdown("### 📐 Focal Mechanism")
        st.caption("First-motion and amplitude-ratio mechanisms with an "
                   "ensemble uncertainty (Hardebeck & Shearer 2002, 2003)")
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
        c = st.columns(6)
        c[0].metric("strike / dip / rake",
                    f"{sol.plane1.strike:.0f}/{sol.plane1.dip:.0f}/{sol.plane1.rake:.0f}")
        c[1].metric("quality", sol.quality)
        c[2].metric("fault-plane RMS",
                    f"{max(sol.rms_plane1_deg, sol.rms_plane2_deg):.0f}°")
        c[3].metric("polarities",
                    f"{sol.n_polarities - int(sol.n_polarity_misfits)}/{sol.n_polarities}")
        c[4].metric("STDR", f"{sol.stdr:.2f}" if np.isfinite(sol.stdr) else "—")
        c[5].metric("azimuthal gap", f"{sol.azimuthal_gap_deg:.0f}°")
    st.markdown("</div>", unsafe_allow_html=True)


# ==========================================================================
#  Tab 1 -- Data
# ==========================================================================
def _example_panel() -> None:
    from utils import examples

    if not examples.available("ridgecrest"):
        return
    ref = examples.reference("ridgecrest").get("focal_mechanism_HASH", {})
    body = (
        "Loads the event into the Earthquake Location session: 32 stations with "
        "the analysts' P first motions on the vertical components, the station "
        "coordinates and the southern-California model, so the take-off angles "
        "can be computed at once.  Locating it first on the Earthquake Location "
        "page is optional; without that the SAC-header hypocentre is used.  Go "
        "to **Polarities**, then search.\n\n"
        f"SCSN HASH mechanism to compare with: {ref.get('strike', 0)}/"
        f"{ref.get('dip', 0)}/{ref.get('rake', 0)} (quality {ref.get('quality', '?')}).  "
        "From the 29 polarities alone this application gives 224/77/-25 "
        "(quality A), 25° (Kagan) from HASH."
    )
    if examples.example_box("fm_example_load", examples.RIDGECREST_TITLE, body,
                            "📥 Load the example event"):
        from modules.location.ui import get_state as location_state, load_example
        try:
            load_example(location_state())
        except Exception as exc:
            st.error(f"The example could not be loaded: {exc}")
            return
        _rerun()


def _tab_data(ss: FocMecSession, ctx) -> None:
    _example_panel()
    st.markdown("#### What this page is working from")

    if ctx.missing:
        st.warning("**Not ready yet.** This page needs:\n\n"
                   + "\n".join(f"- {m}" for m in ctx.missing))
    summary = ctx.summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("stations", summary["n_stations"])
    c2.metric("picks", summary["n_picks"])
    c3.metric("polarities on picks", summary["n_polarities"])
    c4.metric("traces", summary["n_traces"])

    if ctx.sources:
        st.caption("Sources: " + ";  ".join(f"**{k}** from {v}"
                                            for k, v in ctx.sources.items()))

    st.divider()
    st.markdown("##### Ray geometry and the take-off-angle ensemble")
    st.caption(
        "Take-off angles, not polarities, are what limits a first-motion "
        "mechanism.  The search below is run once per ensemble member, with "
        "the velocity model perturbed and the hypocentre drawn from the "
        "location posterior, so the spread of the answers is the uncertainty.")

    cfg = ss.search_config
    g1, g2, g3, g4 = st.columns(4)
    cfg.n_ensemble = int(g1.number_input(
        "ensemble members", 1, 200, int(cfg.n_ensemble), 1,
        help="1 reduces the method to a single deterministic grid search; "
             "20-30 is the usual choice and costs a few seconds."))
    cfg.vp_sigma = float(g2.number_input(
        "Vp uncertainty (fraction)", 0.0, 0.30, float(cfg.vp_sigma), 0.01,
        format="%.3f"))
    cfg.vpvs_sigma = float(g3.number_input(
        "Vp/Vs uncertainty (fraction)", 0.0, 0.20, float(cfg.vpvs_sigma), 0.005,
        format="%.3f"))
    cfg.interface_sigma_km = float(g4.number_input(
        "interface depth uncertainty (km)", 0.0, 10.0,
        float(cfg.interface_sigma_km), 0.1))

    if st.button("🧭 Compute ray geometry", type="primary",
                 disabled=not ctx.ready, **_WB):
        _build_geometry(ss, ctx)

    if ss.geometry is not None:
        rays = [r for r in ss.geometry.rays.values() if r.phase == "P" and r.valid]
        if rays:
            df = pd.DataFrame([{
                "station": r.station,
                "distance km": round(r.distance_km, 2),
                "azimuth °": round(r.azimuth_deg, 1),
                "take-off °": round(r.takeoff_deg, 1),
                "incidence °": round(r.incidence_deg, 1),
                "branch": r.branch,
                "spreading km": round(r.spreading_km, 2),
                "head wave": r.head_wave,
                "amplitude usable": r.amplitude_reliable,
            } for r in sorted(rays, key=lambda x: x.distance_km)])
            st.dataframe(df, hide_index=True, **_W)
            lo, hi = min(r.takeoff_deg for r in rays), max(r.takeoff_deg for r in rays)
            st.caption(
                f"Take-off angles span {lo:.0f}–{hi:.0f}°.  A range narrower "
                f"than about 30° means the rays sample one annulus of the "
                f"focal sphere and the dip will be poorly resolved however "
                f"many stations there are.")
        for w in ss.geometry.warnings[:10]:
            st.caption("⚠️ " + w)


def _build_geometry(ss: FocMecSession, ctx) -> None:
    from modules.location.traveltime import Layered1DEngine
    with st.spinner("computing take-off angles..."):
        try:
            engine = Layered1DEngine(
                ctx.velocity_model, depth_min_km=-5.0,
                depth_max_km=max(80.0, ctx.velocity_model.max_useful_depth_km()))
            ss.geometry = compute_ray_geometry(ctx.origin, ctx.stations, engine,
                                               ctx.velocity_model,
                                               phases=("P", "S"))
            cfg = ss.search_config
            ss.ensemble = takeoff_ensemble(
                ctx.origin, ctx.stations, ctx.velocity_model,
                n_models=int(cfg.n_ensemble), phases=("P", "S"),
                vp_sigma=cfg.vp_sigma, vpvs_sigma=cfg.vpvs_sigma,
                interface_sigma_km=cfg.interface_sigma_km,
                hypocentre_inflate=cfg.hypocentre_inflate, seed=cfg.seed)
            ss.reset_solution()
            st.success(f"{len(ss.geometry.rays)} rays, "
                       f"{len(ss.ensemble)} ensemble members")
        except Exception:
            st.error("The ray geometry could not be computed.")
            st.code(traceback.format_exc())


# ==========================================================================
#  Tab 2 -- Polarities
# ==========================================================================
def _tab_polarities(ss: FocMecSession, ctx) -> None:
    st.markdown("#### First-motion polarities")
    c1, c2, c3 = st.columns([1, 1, 2])
    use_picks = c1.checkbox("from the picks", value=True)
    use_sac = c2.checkbox("from SAC headers", value=False,
                          help="Reads the polarity written into the `ka` header "
                               "by the picker, on vertical components only.")
    if c3.button("📥 Collect polarities", type="primary", **_WB):
        obs = ObservationSet(event_id=ctx.event_id)
        if use_picks:
            obs.polarities.extend(polarities_from_picks(ctx.picks, "P"))
        if use_sac and ctx.stream is not None:
            have = {p.station for p in obs.polarities}
            for p in polarities_from_sac(ctx.stream, "P"):
                if p.station not in have:
                    obs.polarities.append(p)
        if ss.observations is not None:
            obs.ratios = list(ss.observations.ratios)
        ss.observations = obs
        if ss.geometry is not None:
            attach_geometry(obs, ss.geometry)
        ss.reset_solution()

    obs = ss.observations
    if obs is None or not obs.polarities:
        st.info("No polarities collected yet.  They come from the `polarity` "
                "field of the picks made on the Data Processing or Earthquake "
                "Location page, or from SAC headers written there.")
        return

    if ss.geometry is None:
        st.warning("Compute the ray geometry on the Data tab first: without "
                   "take-off angles a polarity cannot be placed on the focal "
                   "sphere.")
        return
    attach_geometry(obs, ss.geometry)

    rows = []
    for p in obs.polarities:
        rows.append({
            "use": bool(p.use and p.polarity != 0),
            "station": p.station,
            "polarity": "+ up" if p.polarity > 0 else ("- down" if p.polarity < 0 else "?"),
            "weight": round(float(p.weight), 3),
            "azimuth °": round(p.azimuth_deg, 1) if np.isfinite(p.azimuth_deg) else None,
            "take-off °": round(p.takeoff_deg, 1) if np.isfinite(p.takeoff_deg) else None,
            "distance km": round(p.distance_km, 1) if np.isfinite(p.distance_km) else None,
            "branch": p.branch,
            "head wave": p.head_wave,
            "source": p.source,
            "note": p.exclude_reason,
        })
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, key="focmec_pol_editor",
        disabled=[c for c in rows[0] if c not in ("use", "polarity", "weight")],
        column_config={
            "polarity": st.column_config.SelectboxColumn(
                options=["+ up", "- down", "?"]),
            "weight": st.column_config.NumberColumn(min_value=0.0, max_value=1.0,
                                                    step=0.05, format="%.2f"),
        }, **_WE)
    if st.button("💾 Apply edits", **_WB):
        for p, (_i, row) in zip(obs.polarities, edited.iterrows()):
            p.use = bool(row["use"])
            p.polarity = parse_polarity(str(row["polarity"]).split()[0])
            p.weight = float(row["weight"])
        ss.reset_solution()
        st.success("edits applied")

    s = obs.summary()
    c = st.columns(5)
    c[0].metric("usable", s["n_polarities"])
    c[1].metric("up / down", f"{s['n_up']} / {s['n_down']}")
    c[2].metric("azimuthal gap", f"{s['azimuthal_gap_deg']:.0f}°")
    c[3].metric("take-off range",
                f"{s['takeoff_min_deg']:.0f}–{s['takeoff_max_deg']:.0f}°"
                if np.isfinite(s["takeoff_min_deg"]) else "—")
    c[4].metric("head waves", s["n_head_wave"])

    if s["n_polarities"] < ss.search_config.min_polarities:
        st.warning(
            f"{s['n_polarities']} usable polarities.  Below about "
            f"{ss.search_config.min_polarities} the mechanism is not "
            f"determined by first motions alone; add amplitude ratios on the "
            f"next tab, or accept a large uncertainty.")
    if s["n_head_wave"]:
        st.caption(
            f"{s['n_head_wave']} arrivals are refracted (Pn/Sn).  Their "
            f"polarity is used -- the sign still follows the radiation "
            f"coefficient at the take-off angle -- but their amplitude is not.")

    st.divider()
    st.markdown("##### Where the observations sit on the focal sphere")
    fake = [{"station": p.station, "takeoff": p.takeoff_deg,
             "azimuth": p.azimuth_deg, "polarity": p.polarity,
             "weight": p.weight} for p in obs.usable_polarities()]
    if fake:
        _plotly(BB.plotly_beachball(
            np.zeros((3, 3)) + np.diag([1e-12, 0, -1e-12]), observations=fake,
            projection=ss.projection, size=430,
            title="observations only (no mechanism yet)"), key="focmec_obs_sphere")


# ==========================================================================
#  Tab 3 -- Amplitude ratios
# ==========================================================================
def _tab_amplitudes(ss: FocMecSession, ctx) -> None:
    st.markdown("#### S/P amplitude ratios")
    st.caption(
        "Ratios constrain the mechanism where polarities cannot: close to a "
        "nodal plane the P amplitude is small and its sign unreliable, while "
        "S/P is large and stable.  Poorly known quantities, namely the seismic "
        "moment and the source time function, cancel in a ratio; what does "
        "not cancel is corrected here, and the correction is shown.")

    stream, corrected = _response_panel(ss, ctx)

    cfg = ss.amplitude_config
    c1, c2, c3, c4 = st.columns(4)
    lo = c1.number_input("band low (Hz)", 0.05, 40.0, float(cfg.bandpass_hz[0]), 0.1)
    hi = c2.number_input("band high (Hz)", 0.2, 80.0, float(cfg.bandpass_hz[1]), 0.5)
    cfg.bandpass_hz = (float(lo), float(hi))
    cfg.min_snr = float(c3.number_input("minimum SNR", 1.0, 20.0,
                                        float(cfg.min_snr), 0.5))
    cfg.max_distance_km = float(c4.number_input("maximum distance (km)", 5.0,
                                                1000.0, float(cfg.max_distance_km), 5.0))
    c1, c2, c3, c4 = st.columns(4)
    cfg.p_post_s = float(c1.number_input("P window (s)", 0.1, 5.0,
                                         float(cfg.p_post_s), 0.05))
    cfg.s_post_s = float(c2.number_input("S window (s)", 0.2, 10.0,
                                         float(cfg.s_post_s), 0.1))
    qp = c3.number_input("Qp (0 = elastic)", 0.0, 3000.0,
                         float(cfg.q_p or 0.0), 10.0)
    qs = c4.number_input("Qs (0 = elastic)", 0.0, 3000.0,
                         float(cfg.q_s or 0.0), 10.0)
    cfg.q_p = float(qp) if qp > 0 else None
    cfg.q_s = float(qs) if qs > 0 else None
    cfg.exclude_head_waves = not bool(st.checkbox(
        "use stations reached by refracted (head) waves",
        value=not bool(cfg.exclude_head_waves), key="fm_ratio_head",
        help="On by default, as in HASH (Hardebeck & Shearer 2003). In a "
             "layered model most stations beyond ~30 km are reached by a "
             "refracted wave; dropping them leaves few ratios. On the 54 "
             "Ridgecrest events this setting brought the mechanisms closer to "
             "SCEDC HASH (median Kagan 24 deg vs 28 deg)."))
    _det = st.session_state.get("fm_units_detected") or (None, None, False)
    auto_removed = bool(corrected) or (
        _det[0] == ctx.event_id and _det[1] in ("velocity", "displacement"))
    response_removed = _toggle(
        "the instrument response has been removed from these traces",
        value=auto_removed, key=f"fm_resp_removed_{ctx.event_id}_{auto_removed}",
        help="A ratio only cancels the instrument response where that response "
             "is flat across the measurement band.")

    disabled = stream is None or ss.geometry is None
    if disabled:
        st.info("Waveforms and a computed ray geometry are needed.  Load the "
                "event on the Earthquake Location page (or use its Export tab "
                "to hand the stamped stream over) and press *Compute ray "
                "geometry* on the Data tab.")
    if st.button("📏 Measure amplitude ratios", type="primary",
                 disabled=disabled, **_WB):
        with st.spinner("measuring..."):
            try:
                origin_time = getattr(ctx.origin, "time", None)
                ratios, meas, warn = measure_amplitude_ratios(
                    stream, ss.geometry, ctx.picks, origin_time, cfg,
                    response_removed=bool(response_removed),
                    inventory=getattr(ctx.project, "inventory", None))
                if ss.observations is None:
                    ss.observations = ObservationSet(event_id=ctx.event_id)
                # Clipped or dead records give meaningless amplitudes: keep
                # their polarities (from the picks) but not their ratios.
                from modules.mechanism.components import screen_stations
                bad = screen_stations(ctx.stream, [])
                for r in ratios:
                    if r.station in bad:
                        r.use = False
                if bad:
                    warn = list(warn) + [
                        "ratios switched off (record clipped or dead): " + "; ".join(
                            f"{k}: {v}" for k, v in sorted(bad.items()))]
                ss.observations.ratios = ratios
                ss.measurements = meas
                ss.observations.warnings = [w for w in ss.observations.warnings
                                            if "response" not in w] + warn
                attach_geometry(ss.observations, ss.geometry)
                ss.reset_solution()
                st.success(f"{len(ratios)} ratios from {len(meas)} stations")
            except Exception:
                st.error("Measurement failed.")
                st.code(traceback.format_exc())

    if ss.measurements:
        rows = []
        for m in ss.measurements:
            rows.append({
                "station": m.station,
                "used": m.used,
                "A(P)": f"{m.a_p:.3e}" if np.isfinite(m.a_p) else "",
                "A(SV)": f"{m.a_sv:.3e}" if np.isfinite(m.a_sv) else "",
                "A(SH)": f"{m.a_sh:.3e}" if np.isfinite(m.a_sh) else "",
                "SNR P": round(m.snr_p, 1) if np.isfinite(m.snr_p) else None,
                "SNR SV": round(m.snr_sv, 1) if np.isfinite(m.snr_sv) else None,
                "SNR SH": round(m.snr_sh, 1) if np.isfinite(m.snr_sh) else None,
                "free surface P": round(m.free_surface_p, 3)
                if np.isfinite(m.free_surface_p) else None,
                "reason": m.reason,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, **_W)

    obs = ss.observations
    if obs is not None and obs.ratios:
        rows = [{
            "use": r.use, "station": r.station, "kind": r.kind,
            "log10 ratio": round(r.value, 3),
            "sigma": round(r.uncertainty, 3),
            "weight": round(r.weight, 2),
            "correction": round(r.correction_log10, 3),
            "raw": round(math.log10(r.raw_ratio), 3)
            if np.isfinite(r.raw_ratio) and r.raw_ratio > 0 else None,
            "attenuation": r.meta.get("attenuation", ""),
        } for r in obs.ratios]
        edited = st.data_editor(pd.DataFrame(rows), hide_index=True,
                                key="focmec_ratio_editor",
                                disabled=[c for c in rows[0] if c != "use"], **_WE)
        if st.button("💾 Apply ratio selection", **_WB):
            for r, (_i, row) in zip(obs.ratios, edited.iterrows()):
                r.use = bool(row["use"])
            ss.reset_solution()
            st.success("selection applied")
        for w in obs.warnings:
            st.caption("⚠️ " + w)


# ==========================================================================
#  Tab 4 -- Solve
# ==========================================================================
def _tab_solve(ss: FocMecSession, ctx) -> None:
    cfg = ss.search_config
    st.markdown("#### Search")
    c1, c2, c3, c4 = st.columns(4)
    cfg.d_strike_deg = float(c1.select_slider("grid step (deg)",
                                              options=[2.0, 2.5, 5.0, 10.0],
                                              value=float(cfg.d_strike_deg)))
    cfg.d_dip_deg = cfg.d_rake_deg = cfg.d_strike_deg
    cfg.refine = bool(c2.checkbox("local refinement", value=bool(cfg.refine),
                                  help="A 1-degree search around the preferred "
                                       "orientation.  Leave on: the "
                                       "uniform-in-solid-angle grid cannot "
                                       "reach dips below about 14 degrees "
                                       "without it."))
    cfg.use_amplitude_ratios = bool(c3.checkbox(
        "use amplitude ratios", value=bool(cfg.use_amplitude_ratios)))
    cfg.exclude_head_wave_polarities = bool(c4.checkbox(
        "drop head-wave polarities", value=bool(cfg.exclude_head_wave_polarities)))

    with st.expander("Likelihood and acceptance", expanded=False):
        d1, d2, d3 = st.columns(3)
        cfg.preferred = st.selectbox(
            "preferred solution",
            ["average", "misfit_margin"],
            index=0 if str(getattr(cfg, "preferred", "average")) == "average" else 1,
            format_func=lambda k: {"average": "ensemble average (recommended, "
                                              "best with amplitude ratios)",
                                   "misfit_margin": "fewest wrong polarities, then "
                                                    "planes farthest from stations "
                                                    "(FMSAC rule; polarity-only "
                                                    "work)"}[k],
            key="fm_preferred_rule",
            help="Ridgecrest (54 events vs SCEDC HASH): with S/P ratios the "
                 "ensemble average is best (median Kagan 24 deg vs 28 deg); "
                 "with polarities only the FMSAC rule is slightly better "
                 "(29 vs 30 deg). Synthetic tests: equal with polarities only, "
                 "average far better with ratios (2 vs 10 deg).")
        cfg.weighting = d1.selectbox(
            "combination", ["likelihood", "hash"],
            index=0 if cfg.weighting == "likelihood" else 1,
            help="'likelihood' weights each acceptable orientation by its "
                 "posterior probability; 'hash' gives every orientation inside "
                 "a fixed misfit threshold equal weight, reproducing HASH.")
        cfg.polarity_model = d2.selectbox(
            "polarity model", ["probabilistic", "counting"],
            index=0 if str(cfg.polarity_model).startswith("prob") else 1,
            help="'probabilistic' makes a near-nodal station uninformative "
                 "instead of binding (Walsh, Arnold & Townend 2009).")
        cfg.polarity_sigma = float(_num_input(
            d3, "polarity sigma", 0.02, 0.6, cfg.polarity_sigma, 0.01, "fm_pol_sigma",
            help="In units of the radiation coefficient of a unit double "
                 "couple; 0.15 makes a station within ~8 degrees of a nodal "
                 "plane carry almost no weight."))
        e1, e2, e3 = st.columns(3)
        cfg.polarity_error_rate = float(_num_input(
            e1, "polarity error rate", 0.0, 0.4, cfg.polarity_error_rate, 0.01,
            "fm_pol_err"))
        cfg.ratio_sigma_log10 = float(_num_input(
            e2, "ratio sigma (log10)", 0.05, 1.0, cfg.ratio_sigma_log10, 0.05,
            "fm_ratio_sigma",
            help="Scatter of the S/P ratios about the true radiation pattern, "
                 "log10 units.  Set it to the scatter you see in the "
                 "amplitude-ratio fit (typically 0.3-0.5); too small a value "
                 "lets noisy ratios outvote the polarities."))
        cfg.accept_loglik_drop = float(_num_input(
            e3, "acceptable log-likelihood drop", 0.5, 20.0,
            cfg.accept_loglik_drop, 0.5, "fm_ll_drop"))

    ready = (ss.observations is not None
             and (ss.observations.usable_polarities() or ss.observations.usable_ratios())
             and ss.ensemble)
    if not ready:
        st.info("Collect polarities (and optionally amplitude ratios) and "
                "compute the ray geometry first.")
    if st.button("🎯 Determine the mechanism", type="primary",
                 disabled=not ready, **_WB):
        bar = st.progress(0.0, text="searching...")

        def prog(done, total, msg):
            bar.progress(min(1.0, (done + 1) / max(total, 1)), text=msg)

        try:
            t0 = time.time()
            ss.solution = solve_focal_mechanism(ss.observations, ss.ensemble,
                                                cfg, progress=prog)
            ss.grid_result = grid_search(
                ss.observations.usable_polarities(),
                ss.observations.usable_ratios(), cfg)
            bar.progress(1.0, text=f"done in {time.time() - t0:.1f} s")
            exchange.publish_focal_mechanism(st.session_state, ss.solution,
                                             ss.observations, ctx.event_id)
        except Exception:
            bar.empty()
            st.error("The search failed.")
            st.code(traceback.format_exc())

    sol = ss.solution
    if sol is None:
        return

    st.divider()
    for w in sol.warnings:
        st.warning(w)

    left, right = st.columns([3, 2])
    with left:
        _plotly(fm_plots.solution_figure(sol, ss.projection, size=470),
                key="focmec_solution_fig")
    with right:
        st.markdown("##### Solution")
        st.markdown(
            f"- **plane 1** {sol.plane1.strike:.0f}° / {sol.plane1.dip:.0f}° / "
            f"{sol.plane1.rake:.0f}°\n"
            f"- **plane 2** {sol.plane2.strike:.0f}° / {sol.plane2.dip:.0f}° / "
            f"{sol.plane2.rake:.0f}°\n"
            f"- **P axis** {sol.moment_tensor.axes['P'].azimuth:.0f}° / "
            f"{sol.moment_tensor.axes['P'].plunge:.0f}°\n"
            f"- **T axis** {sol.moment_tensor.axes['T'].azimuth:.0f}° / "
            f"{sol.moment_tensor.axes['T'].plunge:.0f}°")
        st.markdown("##### Quality")
        st.markdown(f"**{sol.quality}** — {sol.quality_reason}")
        st.caption(
            f"{100 * sol.probability_within_30deg:.0f} % of the posterior lies "
            f"within 30° (Kagan) of this mechanism; mean Kagan spread "
            f"{sol.kagan_mean_deg:.0f}°, 90th percentile {sol.kagan_p90_deg:.0f}°.")
        if sol.secondary:
            s = sol.secondary
            st.error(f"A second solution family at {s[0]:.0f}/{s[1]:.0f}/{s[2]:.0f} "
                     f"fits nearly as well (Kagan "
                     f"{kagan_angle(sol.plane1.as_tuple(), s):.0f}° away).")

    c1, c2 = st.columns(2)
    with c1:
        _plotly(fm_plots.ensemble_axes_figure(sol, ss.projection),
                key="focmec_axes_fig")
    with c2:
        f = fm_plots.ratio_fit_figure(sol)
        if f is not None:
            _plotly(f, key="focmec_ratio_fig")
        elif ss.grid_result is not None:
            _plotly(fm_plots.misfit_section_figure(ss.grid_result),
                    key="focmec_misfit_fig")

    st.markdown("##### Observation-by-observation fit")
    df = pd.DataFrame(sol.station_table)
    if not df.empty:
        for col in ("azimuth_deg", "takeoff_deg", "distance_km", "radiation",
                    "weight"):
            if col in df:
                df[col] = df[col].map(lambda v: round(v, 3)
                                      if isinstance(v, float) and np.isfinite(v) else v)
        st.dataframe(df, hide_index=True, **_W)
        bad = df[df["agrees"] == False]           # noqa: E712 -- pandas mask
        is_pol = bad["kind"] == "polarity" if "kind" in bad else bad["agrees"] == False  # noqa: E712
        bad_pol, bad_rat = bad[is_pol], bad[~is_pol]
        if len(bad_pol):
            st.caption("Polarities inconsistent with this mechanism: "
                       + ", ".join(sorted(set(bad_pol["station"])))
                       + ".  Re-read those first motions before trusting the "
                         "solution; one wrong polarity in a small network can "
                         "move a nodal plane by tens of degrees.")
        if len(bad_rat):
            rat = df[df["kind"] != "polarity"] if "kind" in df else bad_rat
            try:
                resid = (rat["observed"].astype(float) - rat["predicted"].astype(float))
                bias = float(np.median(resid))
            except Exception:
                bias = float("nan")
            msg = (f"S/P ratios outside 2 sigma: {', '.join(sorted(set(bad_rat['station'])))}.")
            if np.isfinite(bias) and abs(bias) > 0.2:
                msg += (f"  The ratios are offset by a median {bias:+.2f} log units "
                        f"from the prediction -- a bias common to all stations, not "
                        f"a reading error.  Below zero usually means S is more "
                        f"attenuated than P: set Qp and Qs on the Amplitude-ratios "
                        f"tab (for example 600 and 300 for the crust), or solve without ratios.")
            st.caption(msg)


# ==========================================================================
#  Tab 5 -- Stress
# ==========================================================================
def _tab_stress(ss: FocMecSession, ctx) -> None:
    st.markdown("#### Stress inversion from a set of mechanisms")
    st.caption(
        "Michael's (1984, 1987) linear inversion with a bootstrap.  It returns "
        "the principal stress **directions** and the shape ratio only: slip "
        "directions carry no information about stress magnitude, which is "
        "therefore not reported.")

    cat = exchange.read_catalogue(st.session_state)
    st.caption(f"{len(cat)} mechanism(s) accumulated in this session.  "
               f"Solve more events and they collect here.")

    up = st.file_uploader("or load a mechanism list (CSV with strike, dip, rake)",
                          type=["csv", "txt"])
    rows: List[Dict[str, Any]] = list(cat)
    if up is not None:
        try:
            df = pd.read_csv(up)
            cols = {c.lower().strip(): c for c in df.columns}
            need = [cols.get("strike"), cols.get("dip"), cols.get("rake")]
            if all(need):
                for _i, r in df.iterrows():
                    rows.append({"event_id": str(r.get(cols.get("event_id", ""), "")),
                                 "strike": float(r[need[0]]),
                                 "dip": float(r[need[1]]),
                                 "rake": float(r[need[2]]),
                                 "quality": str(r.get(cols.get("quality", ""), "")),
                                 "rms_deg": float("nan"),
                                 "n_polarities": 0, "n_ratios": 0})
                st.success(f"{len(df)} mechanisms read from the file")
            else:
                st.error("The file needs columns named strike, dip and rake.")
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")

    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, **_W)

    cfg = ss.stress_config
    c1, c2, c3, c4 = st.columns(4)
    cfg.fault_plane = c1.selectbox(
        "fault plane", ["instability", "random", "given"],
        index=["instability", "random", "given"].index(cfg.fault_plane),
        help="'instability' is Vavrycuk's iterative choice; 'random' is "
             "Michael's original and gives the most conservative confidence "
             "region; 'given' trusts the first nodal plane of each mechanism.")
    cfg.friction = float(c2.number_input("friction", 0.0, 1.5,
                                         float(cfg.friction), 0.05))
    cfg.n_bootstrap = int(c3.number_input("bootstrap resamples", 0, 20000,
                                          int(cfg.n_bootstrap), 100))
    cfg.confidence = float(c4.number_input("confidence", 0.5, 0.999,
                                           float(cfg.confidence), 0.01))

    if st.button("🧱 Invert for stress", type="primary",
                 disabled=len(rows) < 4, **_WB):
        try:
            mechs = [(r["strike"], r["dip"], r["rake"]) for r in rows]
            with st.spinner("inverting and bootstrapping..."):
                ss.stress_result = stress_inversion(mechs, cfg)
        except Exception:
            st.error("The stress inversion failed.")
            st.code(traceback.format_exc())
    if len(rows) < 4:
        st.info("At least four mechanisms are needed to determine the five "
                "components of a deviatoric stress tensor. The stability of the "
                "result improves with the number of mechanisms and the diversity "
                "of their orientations; the bootstrap confidence regions show it.")

    res = ss.stress_result
    if res is None:
        return
    for w in res.warnings:
        st.warning(w)
    c = st.columns(5)
    c[0].metric("S1 (az / plunge)", f"{res.s1[0]:.0f}° / {res.s1[1]:.0f}°")
    c[1].metric("S3 (az / plunge)", f"{res.s3[0]:.0f}° / {res.s3[1]:.0f}°")
    c[2].metric("shape ratio R", f"{res.shape_ratio:.2f}")
    c[3].metric("regime", res.regime)
    c[4].metric("mean misfit", f"{res.misfit_mean_deg:.0f}°")
    st.caption(f"95 % cones: S1 {res.confidence_s1_deg:.0f}°, "
               f"S3 {res.confidence_s3_deg:.0f}°.  R interval "
               f"{res.R_confidence[0]:.2f}–{res.R_confidence[1]:.2f}.  "
               f"A-phi {res.aphi:.2f}.")
    _plotly(fm_plots.stress_figure(res, ss.projection), key="focmec_stress_fig")
    st.download_button("⬇️ stress result (CSV)",
                       data=export_mod.stress_to_csv(res),
                       file_name="stress_inversion.csv", mime="text/csv", **_WD)

    # Per-mechanism detail: the nodal plane taken as the fault, its misfit and
    # its instability under the inverted stress.
    n = len(res.chosen_planes)
    if n and n == len(rows):
        def _same(p, r):
            return (abs(p[0] - r["strike"]) < 0.05 and abs(p[1] - r["dip"]) < 0.05
                    and abs(p[2] - r["rake"]) < 0.05)
        tab = pd.DataFrame({
            "event_id": [r.get("event_id", "") for r in rows],
            "input strike/dip/rake": [f"{r['strike']:.0f}/{r['dip']:.0f}/{r['rake']:.0f}"
                                      for r in rows],
            "fault plane strike/dip/rake": [f"{p[0]:.0f}/{p[1]:.0f}/{p[2]:.0f}"
                                            for p in res.chosen_planes],
            "fault plane": ["input plane" if _same(p, r) else "auxiliary plane"
                            for p, r in zip(res.chosen_planes, rows)],
            "misfit (deg)": [round(float(x), 1) for x in res.per_mechanism_misfit_deg],
            "instability": ([round(float(x), 3) for x in res.instability]
                            if len(res.instability) == n else [float("nan")] * n),
        })
        st.markdown("##### Fault plane and misfit of each mechanism")
        st.caption("Misfit: angle between the observed slip direction and the shear "
                   "traction that the inverted stress resolves on the fault plane. "
                   "Instability (Vavryčuk, 2014): 0 to 1; values near 1 indicate a plane "
                   "close to the orientation most favourable for slip. 'Auxiliary plane' "
                   "means the second nodal plane of the input mechanism was taken as the fault.")
        st.dataframe(tab, hide_index=True, **_W)
        st.download_button("⬇️ fault plane and misfit of each mechanism (CSV)",
                           data=tab.to_csv(index=False),
                           file_name="stress_inversion_per_mechanism.csv",
                           mime="text/csv", key="dl_stress_per_mech", **_WD)


# ==========================================================================
#  Tab 6 -- Export
# ==========================================================================
def _tab_export(ss: FocMecSession, ctx) -> None:
    sol = ss.solution
    if sol is None:
        st.info("Determine a mechanism first.")
        return
    eid = ctx.event_id or "event"

    st.markdown("#### Methods paragraph")
    text = export_mod.methods_paragraph(
        sol, ss.observations, ss.geometry,
        getattr(ctx.velocity_model, "name", ""),
        getattr(ss.geometry, "engine", "") if ss.geometry else "",
        ss.amplitude_config)
    st.text_area("Methods text (plain text, for copying)", text, height=230)

    st.divider()
    st.markdown("#### Files")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button("⬇️ QuakeML", key="dl_qml",
                           data=_quakeml_bytes(sol, eid, ctx),
                           file_name=f"{eid}_focalmechanism.xml",
                           mime="application/xml", **_WD)
        st.download_button("⬇️ station table (CSV)", key="dl_tbl",
                           data=export_mod.station_table_csv(sol),
                           file_name=f"{eid}_focmec_stations.csv",
                           mime="text/csv", **_WD)
    with c2:
        st.download_button("⬇️ acceptable solutions (CSV)", key="dl_ens",
                           data=export_mod.ensemble_csv(sol),
                           file_name=f"{eid}_focmec_ensemble.csv",
                           mime="text/csv", **_WD)
        st.download_button("⬇️ solution (JSON)", key="dl_json",
                           data=json.dumps(export_mod.solution_to_dict(
                               sol, eid, ctx.origin), indent=2, default=float),
                           file_name=f"{eid}_focmec.json",
                           mime="application/json", **_WD)
    with c3:
        if ss.observations is not None:
            st.download_button("⬇️ FOCMEC input", key="dl_focmec",
                               data=export_mod.to_focmec_input(ss.observations, eid),
                               file_name=f"{eid}.focmec", mime="text/plain", **_WD)
            st.download_button("⬇️ HASH input", key="dl_hash",
                               data=export_mod.to_hash_input(ss.observations, eid,
                                                             ctx.origin),
                               file_name=f"{eid}.hash", mime="text/plain", **_WD)

    st.divider()
    st.markdown("#### Beachball figure (vector PDF)")
    if st.button("🖨 Render", **_WB):
        try:
            import matplotlib
            matplotlib.use("Agg")
            fig = fm_plots.publication_figure(sol, ss.projection)
            _pyplot(fig)
            buf = io.BytesIO()
            fig.savefig(buf, format="pdf", bbox_inches="tight")
            st.download_button("⬇️ beachball (PDF)", key="dl_pdf",
                               data=buf.getvalue(),
                               file_name=f"{eid}_beachball.pdf",
                               mime="application/pdf", **_WD)
        except Exception:
            st.error("The figure could not be rendered.")
            st.code(traceback.format_exc())

    st.divider()
    from modules.mechanism.bulk_save import default_base, render_save_block
    from . import bulk as fm_bulk
    _mt = st.session_state.get(exchange.KEY_MT_SOLUTION)
    mt_sol = None
    if isinstance(_mt, dict) and _mt.get("solution") is not None and \
            (not _mt.get("event_id") or str(_mt.get("event_id")) == str(eid)):
        mt_sol = _mt["solution"]
    render_save_block(
        st, key="fm", title="Save all results of this event in one click", subfolder=eid,
        default_base_dir=default_base("focal_mechanisms"),
        build_items=lambda: fm_bulk.build_items(ss, ctx, eid, mt_sol),
        caption="QuakeML, JSON, station table, acceptable solutions, FOCMEC and HASH input files, "
                "methods text; the beachball figure, a version with every station labelled, the "
                "P/T axes of the acceptable solutions, the amplitude-ratio fit and, when a moment tensor "
                "of this event is in the session, the first-motion mechanism beside its best double "
                "couple (PNG 300 dpi + PDF). Nothing is drawn until you press the button.", wide=_WB)

    st.divider()
    st.markdown("#### Save into the project")
    if ctx.project is None:
        st.caption("No Earthquake Location project is open, so there is "
                   "nowhere to save it; the downloads above are the record.")
    elif st.button("💾 Write focal_mechanism.json into the event folder", **_WB):
        try:
            edir = os.path.join(ctx.project.events_dir(), eid)
            os.makedirs(edir, exist_ok=True)
            path = os.path.join(edir, "focal_mechanism.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(export_mod.solution_to_dict(sol, eid, ctx.origin), fh,
                          indent=2, default=float)
            st.success(f"written to {path}")
        except Exception:
            st.error("Could not write into the project.")
            st.code(traceback.format_exc())


def _quakeml_bytes(sol, eid, ctx) -> bytes:
    """QuakeML for the current solution, scaled to Mw when one is available.

    The Location module's spectral Mw carries the scalar moment, so if that
    magnitude is in the session the exported tensor is in N m rather than
    normalised -- which is what makes the file usable by anyone else.
    """
    moment = None
    for m in ctx.magnitudes or []:
        if str(getattr(m, "magnitude_type", "")).lower() == "mw":
            moment = getattr(m, "moment_nm", None)
            break
    try:
        return export_mod.to_quakeml(sol, eid, ctx.origin, moment_nm=moment)
    except Exception:
        return ("<!-- QuakeML export failed:\n"
                + traceback.format_exc() + "\n-->").encode("utf-8")
