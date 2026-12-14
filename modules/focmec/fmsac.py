"""
================================================================================
 fmsac.py  --  Prof. Ali Kamel Attia's FMSAC Web focal mechanism, in the app
================================================================================

FMSAC Web (A. K. Attia; https://github.com/ali-kamel-attia/
Web-Application-for-Focal-Mechanism-Analysis) determines a focal mechanism
from P first motions: take-off angles by Jansky-style ray tracing through the
velocity model, interactive polarity picking on the waveforms, a strike/dip/
rake grid search scored on polarity agreement with local refinement, manual
nodal-plane picking on the stereonet, P/T axes, and Bayesian MCMC / bootstrap /
Monte Carlo uncertainty with Frohlich classification.

The program is used here as its author wrote it: the file
``fmsac_web/original/index.html`` is his, byte for byte, and the copy that is
served (``fmsac_web/component/index.html``) differs only by two added lines,
one loading ``bridge.js`` and one loading ``takeoff_fix.js``.

``takeoff_fix.js`` replaces FMSAC's ``takeoffAngle``.  The
original integrates only up-going rays but returns the angle on the
down-going side (below 90 deg from the downward vertical), which put every
near station on the wrong part of the focal sphere, and beyond ~25 km it
fell back to a straight up-going ray, so refracted first arrivals were never
modelled.  The replacement returns the take-off angle of the first arrival
(direct up-going ray or head wave) in a flat-layered model built from
FMSAC's own VMODEL; on 2,282 Ridgecrest rays it agrees with the
application's Layered1DEngine to 0.07 deg (99.8 % of rays; zero station
elevation, which FMSAC does not use).  The bridge

* feeds it the current Earthquake Location event -- the vertical traces as SAC
  files carrying the located hypocentre and P picks in their headers, the
  analyst's P polarities and the Location velocity model -- through FMSAC's
  own file handlers, so nothing is uploaded; and
* sends the solution, the station table and the stereonet image back, so the
  result is saved and published to the rest of the application (Moment Tensor
  comparison, stress-inversion catalogue, exports).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
COMPONENT_DIR = os.path.join(_HERE, "fmsac_web", "component")
ORIGINAL_HTML = os.path.join(_HERE, "fmsac_web", "original", "index.html")
REPO_URL = ("https://github.com/ali-kamel-attia/"
            "Web-Application-for-Focal-Mechanism-Analysis")

_POL_MAP = {"+": "+", "u": "+", "c": "+", "U": "+", "C": "+",
            "-": "-", "d": "-", "r": "-", "D": "-", "R": "-"}

_component = None


# ----------------------------------------------------------------------------
#  Payload: the Location event, as FMSAC reads it
# ----------------------------------------------------------------------------
def vmodel_text(model) -> Tuple[str, str]:
    """The layered Location model in FMSAC's ``depth vp vs density`` format.

    FMSAC interpolates linearly between the depths it is given, so each layer
    is written as two nodes (its top and 1 m above its base): the velocity is
    then constant inside the layer and steps at the interface, which is what
    the layered model means.
    """
    if model is None:
        return "", ""
    top = np.asarray(model.top_km, float)
    vp = np.asarray(model.vp_kms, float)
    vs = np.asarray(model.vs_kms, float)
    rho = (np.asarray(model.rho_gcm3, float) if getattr(model, "rho_gcm3", None) is not None
           else np.full(vp.size, 2.7))
    lines = [f"# {getattr(model, 'name', 'Location model')} (from the Earthquake Location page)",
             "# depth_km  vp_kms  vs_kms  rho_gcm3"]
    for i in range(top.size):
        lines.append(f"{top[i]:.3f} {vp[i]:.3f} {vs[i]:.3f} {rho[i]:.3f}")
        if i + 1 < top.size:
            lines.append(f"{top[i + 1] - 0.001:.3f} {vp[i]:.3f} {vs[i]:.3f} {rho[i]:.3f}")
    return "\n".join(lines) + "\n", str(getattr(model, "name", "") or "Location model")


def _polarities(picks) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in picks or []:
        if str(getattr(p, "phase_type", getattr(p, "phase", "P"))).upper()[:1] != "P":
            continue
        if not getattr(p, "use", True):
            continue
        v = _POL_MAP.get(str(getattr(p, "polarity", "?") or "?").strip()[:1])
        if v:
            out[f"{getattr(p, 'network', '') or ''}.{p.station}"] = v
    return out


def build_payload(ctx, include_horizontals: bool = False,
                  max_traces: int = 400) -> Tuple[Optional[Dict[str, Any]], str, List[str]]:
    """(payload, signature, notes) for the component from an EventContext."""
    notes: List[str] = []
    stream = getattr(ctx, "stream", None)
    if stream is None or not len(stream):
        return None, "", ["No waveforms: open the event on the Earthquake Location page."]
    work = stream.copy()
    if not include_horizontals:
        z = work.select(component="Z")
        if len(z):
            work = z
        else:
            notes.append("No vertical (Z) channels found; all components are sent.")
    if ctx.origin is not None:
        from modules.location import export as export_mod
        try:
            work, rep = export_mod.stamp_event_into_sac_headers(
                work, ctx.origin, picks=list(ctx.picks or []),
                magnitudes=list(ctx.magnitudes or []), stations=dict(ctx.stations or {}),
                event_id=ctx.event_id, write_picks=bool(ctx.picks), all_components=True,
                overwrite=True, polarity_on_vertical_only=True)
            miss = rep.get("missing_station_coordinates") or []
            if miss:
                notes.append("No station coordinates for " + ", ".join(miss[:10])
                             + ("..." if len(miss) > 10 else "") + ".")
        except Exception as exc:                                # noqa: BLE001
            notes.append(f"Could not write the hypocentre into the SAC headers ({exc}).")
    else:
        notes.append("The event is not located yet; FMSAC uses the hypocentre in the "
                     "SAC headers, if any.")
    if len(work) > max_traces:
        notes.append(f"{len(work)} traces; only the first {max_traces} are sent.")
        work = work[:max_traces]

    files = []
    h = hashlib.sha1()
    for i, tr in enumerate(work):
        tr = tr.copy()
        if tr.data.dtype != np.float32:
            tr.data = tr.data.astype(np.float32)
        buf = io.BytesIO()
        tr.write(buf, format="SAC")
        raw = buf.getvalue()
        h.update(raw)
        name = f"{tr.stats.network}.{tr.stats.station}.{tr.stats.location}.{tr.stats.channel}.{i}.SAC"
        files.append({"name": name, "b64": base64.b64encode(raw).decode("ascii")})

    vm_text, vm_name = vmodel_text(getattr(ctx, "velocity_model", None))
    pols = _polarities(ctx.picks)
    event = None
    if ctx.origin is not None:
        event = {"lat": float(ctx.origin.latitude), "lon": float(ctx.origin.longitude),
                 "depth_km": float(ctx.origin.depth_km)}
    payload = {"sac_files": files, "vmodel_text": vm_text, "vmodel_name": vm_name,
               "polarities": pols, "event": event, "event_id": ctx.event_id or ""}
    h.update(json.dumps([vm_text, pols, event, ctx.event_id], sort_keys=True).encode())
    return payload, h.hexdigest()[:20], notes


# ----------------------------------------------------------------------------
#  Result: what FMSAC sends back
# ----------------------------------------------------------------------------
@dataclass
class FMSACSolution:
    """A focal mechanism from FMSAC Web, in the shape the other modules read
    (``plane1``/``plane2`` with strike, dip, rake; ``quality``; counts)."""

    plane1: Any
    plane2: Any
    n_polarities: int = 0
    n_polarity_misfits: int = 0
    n_nodal: int = 0
    fit_percent: float = float("nan")
    manual: bool = False
    p_axis: str = ""
    t_axis: str = ""
    quality: str = "FMSAC"
    method: str = "FMSAC: P-polarity grid search"
    n_ratios: int = 0
    rms_plane1_deg: float = float("nan")
    rms_plane2_deg: float = float("nan")
    stations: List[Dict[str, Any]] = field(default_factory=list)


def solution_from_value(value: Optional[Dict[str, Any]]) -> Optional[FMSACSolution]:
    if not isinstance(value, dict) or not value.get("solution"):
        return None
    from modules.mechanism.tensor import NodalPlane
    s = value["solution"]
    aux = s.get("aux") or {}
    try:
        p1 = NodalPlane(float(s["strike"]) % 360.0, float(s["dip"]), float(s["rake"]))
        p2 = NodalPlane(float(aux.get("strike", float("nan"))) % 360.0,
                        float(aux.get("dip", float("nan"))), float(aux.get("rake", float("nan"))))
    except (KeyError, TypeError, ValueError):
        return None
    return FMSACSolution(
        plane1=p1, plane2=p2, n_polarities=int(s.get("used") or 0),
        n_polarity_misfits=int(s.get("wrong") or 0), n_nodal=int(s.get("nodal") or 0),
        fit_percent=float(s.get("fitPct") if s.get("fitPct") is not None else float("nan")),
        manual=bool(s.get("manual")), p_axis=str(s.get("p_axis") or ""),
        t_axis=str(s.get("t_axis") or ""), stations=list(value.get("stations") or []))


def solution_text(sol: FMSACSolution, event_id: str = "") -> str:
    """The solution in FMSAC's own ``Export FM`` layout."""
    a, b = sol.plane1, sol.plane2
    used = sol.n_polarities
    correct = used - sol.n_polarity_misfits - sol.n_nodal
    return "\n".join([
        "# Focal mechanism solution (FMSAC)" + (f"  event {event_id}" if event_id else ""),
        f"# Best NP1: strike dip rake (deg): {a.strike:.2f} {a.dip:.2f} {a.rake:.2f}",
        f"# Aux  NP2: strike dip rake (deg): {b.strike:.2f} {b.dip:.2f} {b.rake:.2f}",
        f"# Fit: {correct}/{used} = {sol.fit_percent:.2f}% (wrong={sol.n_polarity_misfits}, nodal={sol.n_nodal})",
        "",
        "NP1_strike\tNP1_dip\tNP1_rake\tNP2_strike\tNP2_dip\tNP2_rake\tcorrect\twrong\tnodal\tused\tfit_pct",
        f"{a.strike:.2f}\t{a.dip:.2f}\t{a.rake:.2f}\t{b.strike:.2f}\t{b.dip:.2f}\t{b.rake:.2f}\t"
        f"{correct}\t{sol.n_polarity_misfits}\t{sol.n_nodal}\t{used}\t{sol.fit_percent:.2f}",
        "",
    ])


# ----------------------------------------------------------------------------
#  Streamlit
# ----------------------------------------------------------------------------
def _get_component():
    global _component
    if _component is None:
        import streamlit.components.v1 as components
        _component = components.declare_component("fmsac_web", path=COMPONENT_DIR)
    return _component


def _bordered():
    import streamlit as st
    try:
        return st.container(border=True)
    except TypeError:                                            # pragma: no cover
        return st.container()


def render_panel(ctx, publish=None) -> Optional[FMSACSolution]:
    """Draw the FMSAC Web panel for the current event; return its solution.

    Layout follows the rest of the page: the program in one bordered box, the
    result returned to the application in a second one.  The page header
    (title, event, result metrics) is drawn by ``modules/focmec/ui.py``.
    """
    import pandas as pd
    import streamlit as st

    with st.expander("Data sent to FMSAC", expanded=False):
        horiz = st.checkbox("Send horizontal components too", value=False, key="fmsac_horiz",
                            help="FMSAC treats every channel as its own row; first motions "
                                 "are read on the vertical component.")
        st.caption("FMSAC receives the event open on the Earthquake Location page: the "
                   "vertical traces as SAC files with the located hypocentre and the P picks "
                   "in their headers, the P polarities of the picks, and the Location "
                   "velocity model. Nothing is uploaded. FMSAC's code is unchanged; only its "
                   f"colours and layout follow the application theme ([source]({REPO_URL})).")
    payload, sig, notes = build_payload(ctx, include_horizontals=horiz)
    for n in notes:
        st.caption(n)
    if payload is None:
        st.info("Open and locate an event on the Earthquake Location page; FMSAC "
                "Web loads it here automatically.")
        return None
    if not payload["vmodel_text"]:
        st.warning("The Location project has no velocity model, so FMSAC uses its "
                   "built-in constant Vp = 6.0 km/s. Load a model on the Location "
                   "page, or choose a vmodel.dat inside FMSAC.")

    with _bordered():
        value = _get_component()(payload=payload, signature=sig, key="fmsac_web",
                                 default=None)
    if isinstance(value, dict) and value.get("signature") not in (None, sig):
        value = None                                    # still showing the previous event
    if value is not None:
        st.session_state["fmsac_last_value"] = value
    sol = solution_from_value(value)

    with _bordered():
        st.markdown("**Result returned to the application**")
        if sol is None:
            st.caption("Press **Solve** (or complete a **Manual Select**) in FMSAC above. "
                       "The solution then appears in the page header and can be shared "
                       "with the other pages.")
            return None
        if sol.p_axis or sol.t_axis:
            st.caption(f"P axis: {sol.p_axis}   ·   T axis: {sol.t_axis}")
        eid = ctx.event_id or "event"
        d = st.columns(4)
        d[0].download_button("Solution (TXT)", solution_text(sol, eid),
                             file_name=f"{eid}_fmsac_solution.txt", mime="text/plain",
                             key="fmsac_dl_sol", use_container_width=True)
        if sol.stations:
            df = pd.DataFrame(sol.stations)
            d[1].download_button("Station table (CSV)", df.to_csv(index=False),
                                 file_name=f"{eid}_fmsac_stations.csv", mime="text/csv",
                                 key="fmsac_dl_tab", use_container_width=True)
        png = (value or {}).get("stereonet_png") or ""
        if png.startswith("data:image/png;base64,"):
            d[2].download_button("Stereonet (PNG)", base64.b64decode(png.split(",", 1)[1]),
                                 file_name=f"{eid}_fmsac_stereonet.png", mime="image/png",
                                 key="fmsac_dl_png", use_container_width=True)
        if publish is not None:
            if d[3].button("Use this solution", type="primary", key="fmsac_publish",
                           use_container_width=True,
                           help="Makes it the event's focal mechanism for the Moment Tensor "
                                "page (Kagan comparison), the stress-inversion catalogue and "
                                "the exports."):
                publish(sol)
                st.success(f"The FMSAC solution is now the focal mechanism of {eid}.")
    return sol
