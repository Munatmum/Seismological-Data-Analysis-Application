"""
================================================================================
 exchange.py  --  The contract by which the modules hand work to each other
================================================================================

Data Processing -> Earthquake Location -> Source Parameters
                                       -> Focal Mechanism -> Moment Tensor

Every module in the application needs some of what the previous one produced.
This file makes the exchange explicit and testable: one place that knows every
key, one reader per kind of object, and no Streamlit import anywhere in it, so
the same functions work from a script with a plain dictionary.

What travels between modules
----------------------------
=========================  ==================================================
key                        contents
=========================  ==================================================
``eqloc_v2``               the Earthquake Location session object, carrying
                           ``.project`` with stations, velocity model, picks,
                           origins, magnitudes and the working stream
``eq_transferred_stream``  a waveform stream stamped with the hypocentre in
                           its SAC headers, written by the Location module's
                           Export tab for Source Parameters and beyond
``source_params_stream``   the stream Source Parameters is working on
``focmec_solution``        the focal mechanism this module determined
``focmec_observations``    the polarities and amplitude ratios behind it
``mt_solution``            the moment tensor
``mechanism_catalogue``    accumulated mechanisms for the stress inversion
=========================  ==================================================

The readers are deliberately forgiving: any of these may be missing, because a
user may open the Focal Mechanism page first, and the right response is to say
what is missing and where it comes from, never to raise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Tuple

import numpy as np

__all__ = [
    "KEY_LOCATION_SESSION", "KEY_TRANSFERRED_STREAM", "KEY_SOURCE_STREAM",
    "KEY_FOCMEC_SOLUTION", "KEY_FOCMEC_OBSERVATIONS", "KEY_MT_SOLUTION",
    "KEY_MECHANISM_CATALOGUE",
    "EventContext", "read_event_context",
    "publish_focal_mechanism", "read_focal_mechanism",
    "publish_moment_tensor", "read_moment_tensor",
    "append_to_catalogue", "read_catalogue", "origin_note",
]

KEY_LOCATION_SESSION = "eqloc_v2"
KEY_TRANSFERRED_STREAM = "eq_transferred_stream"
KEY_SOURCE_STREAM = "source_params_stream"
KEY_FOCMEC_SOLUTION = "focmec_solution"
KEY_FOCMEC_OBSERVATIONS = "focmec_observations"
KEY_MT_SOLUTION = "mt_solution"
KEY_MECHANISM_CATALOGUE = "mechanism_catalogue"


# ==========================================================================
@dataclass
class EventContext:
    """Everything a mechanism module needs about one event, and where it came from.

    ``missing`` lists, in plain words, what could not be found and which page
    produces it.  A module should show that list rather than a traceback: the
    commonest reason a mechanism cannot be computed is that the event has not
    been located yet, and that is a instruction to the user, not an error.
    """

    origin: Any = None
    picks: List[Any] = field(default_factory=list)
    stations: Dict[str, Any] = field(default_factory=dict)
    velocity_model: Any = None
    stream: Any = None
    magnitudes: List[Any] = field(default_factory=list)
    event_id: str = ""
    project: Any = None
    sources: Dict[str, str] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        """True when a mechanism can be attempted at all."""
        return (self.origin is not None and bool(self.stations)
                and self.velocity_model is not None)

    def summary(self) -> Dict[str, Any]:
        n_pol = sum(1 for p in self.picks
                    if str(getattr(p, "polarity", "?")) in ("+", "-", "u", "d",
                                                            "U", "D", "c", "r"))
        return {
            "event_id": self.event_id,
            "has_origin": self.origin is not None,
            "n_picks": len(self.picks),
            "n_polarities": n_pol,
            "n_stations": len(self.stations),
            "velocity_model": getattr(self.velocity_model, "name", ""),
            "n_traces": len(self.stream) if self.stream is not None else 0,
            "sources": dict(self.sources),
            "missing": list(self.missing),
        }


def read_event_context(state: Mapping[str, Any]) -> EventContext:
    """Assemble the current event from whatever the other modules have left.

    The Earthquake Location session is the authoritative source; the stamped
    stream left for Source Parameters is used as a fallback for the waveforms,
    and the SAC headers of that stream as a last-resort source of the
    hypocentre, so that a user who arrives from Data Processing with SAC files
    written elsewhere is not stopped.
    """
    ctx = EventContext()

    ss = state.get(KEY_LOCATION_SESSION)
    proj = getattr(ss, "project", None) if ss is not None else None
    if proj is not None:
        ctx.project = proj
        ctx.stations = dict(getattr(proj, "stations", {}) or {})
        ctx.velocity_model = getattr(proj, "velocity_model", None)
        ctx.picks = list(getattr(proj, "picks", []) or [])
        ctx.magnitudes = list(getattr(proj, "magnitudes", []) or [])
        ctx.event_id = str(getattr(proj, "current_event_id", "") or "")
        origins = list(getattr(proj, "origins", []) or [])
        if origins:
            ctx.origin = origins[0]
            ctx.sources["origin"] = "Earthquake Location"
        ctx.stream = getattr(proj, "stream", None)
        if ctx.stations:
            ctx.sources["stations"] = "Earthquake Location project"
        if ctx.picks:
            ctx.sources["picks"] = "Earthquake Location project"
        if ctx.velocity_model is not None:
            ctx.sources["velocity_model"] = "Earthquake Location project"
        if ctx.stream is not None:
            ctx.sources["waveforms"] = "Earthquake Location project"

    if ctx.stream is None or not len(ctx.stream or []):
        for key, label in ((KEY_TRANSFERRED_STREAM, "Location Export tab"),
                           (KEY_SOURCE_STREAM, "Source Parameters")):
            s = state.get(key)
            if s is not None and len(s):
                ctx.stream = s
                ctx.sources["waveforms"] = label
                break

    if ctx.origin is None and ctx.stream is not None:
        o = _origin_from_sac(ctx.stream)
        if o is not None:
            ctx.origin = o
            ctx.sources["origin"] = "SAC headers of the loaded waveforms"

    if not ctx.stations and ctx.stream is not None:
        ctx.stations = _stations_from_sac(ctx.stream)
        if ctx.stations:
            ctx.sources["stations"] = "SAC headers of the loaded waveforms"

    if ctx.origin is None:
        ctx.missing.append(
            "a located hypocentre - run the Earthquake Location page, or load "
            "waveforms whose SAC headers carry evla/evlo/evdp")
    if not ctx.stations:
        ctx.missing.append(
            "station coordinates - load a StationXML or a station table on the "
            "Earthquake Location page")
    if ctx.velocity_model is None:
        ctx.missing.append(
            "a velocity model - choose one on the Earthquake Location page; "
            "it is what turns a hypocentre into take-off angles")
    if not ctx.picks:
        ctx.missing.append(
            "phase picks with polarities - pick them on the Data Processing or "
            "Earthquake Location page")
    return ctx


def origin_note(ctx: "EventContext") -> str:
    """A warning when the hypocentre was not located in this application.

    With no located origin the context falls back to ``evla``/``evlo``/``evdp``
    in the SAC headers -- often a published catalogue hypocentre.  That is a
    sensible default, but the user must know it: a mechanism computed on a
    catalogue hypocentre is not an independent result, and one computed on a
    later, different location will not agree with it.
    """
    src = str(ctx.sources.get("origin", ""))
    if ctx.origin is None or not src.startswith("SAC"):
        return ""
    return ("This hypocentre was **not located in this application** -- it was "
            "read from the waveform headers (evla/evlo/evdp), typically a "
            "catalogue solution.  The take-off angles and Green's functions use "
            f"its depth ({ctx.origin.depth_km:.1f} km).  For an independent "
            "result, locate the event on the Earthquake Location page and adopt "
            "the solution; this page will then use that one instead.")


def _origin_from_sac(stream):
    """Recover a hypocentre from SAC headers, if one was stamped there."""
    for tr in stream:
        sac = getattr(getattr(tr, "stats", None), "sac", None)
        if sac is None:
            continue
        try:
            lat = float(sac.get("evla"))
            lon = float(sac.get("evlo"))
            dep = float(sac.get("evdp"))
        except Exception:
            continue
        if not all(np.isfinite([lat, lon, dep])):
            continue
        t = None
        try:
            o = sac.get("o", None)
            if o is not None and np.isfinite(float(o)):
                t = tr.stats.starttime + float(o)
        except Exception:
            t = None
        return _PlainOrigin(latitude=lat, longitude=lon, depth_km=dep, time=t)
    return None


def _stations_from_sac(stream) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        from modules.location.datamodel import Station
    except Exception:                                    # pragma: no cover
        return out
    for tr in stream:
        code = str(getattr(tr.stats, "station", "") or "")
        if not code or code in out:
            continue
        sac = getattr(getattr(tr, "stats", None), "sac", None)
        if sac is None:
            continue
        try:
            lat = float(sac.get("stla"))
            lon = float(sac.get("stlo"))
        except Exception:
            continue
        if not (np.isfinite(lat) and np.isfinite(lon)):
            continue
        try:
            elev = float(sac.get("stel", 0.0) or 0.0)
        except Exception:
            elev = 0.0
        out[code] = Station(code=code,
                            network=str(getattr(tr.stats, "network", "") or ""),
                            latitude=lat, longitude=lon, elevation_m=elev,
                            source="waveform-header")
    return out


@dataclass
class _PlainOrigin:
    latitude: float
    longitude: float
    depth_km: float
    time: Any = None
    covariance_xyz: Any = None
    erh_km: float = float("nan")
    erz_km: float = float("nan")


# ==========================================================================
#  Publishing
# ==========================================================================
def publish_focal_mechanism(state: MutableMapping[str, Any], solution,
                            observations=None, event_id: str = "") -> None:
    """Make a focal mechanism available to the rest of the application."""
    state[KEY_FOCMEC_SOLUTION] = {
        "event_id": event_id,
        "solution": solution,
        "strike": float(solution.plane1.strike),
        "dip": float(solution.plane1.dip),
        "rake": float(solution.plane1.rake),
        "quality": str(solution.quality),
    }
    if observations is not None:
        state[KEY_FOCMEC_OBSERVATIONS] = observations
    append_to_catalogue(state, event_id, solution)


def read_focal_mechanism(state: Mapping[str, Any]):
    """The focal mechanism another module published, or ``None``."""
    d = state.get(KEY_FOCMEC_SOLUTION)
    return d.get("solution") if isinstance(d, dict) else d


def publish_moment_tensor(state: MutableMapping[str, Any], solution,
                          event_id: str = "") -> None:
    state[KEY_MT_SOLUTION] = {"event_id": event_id, "solution": solution}


def read_moment_tensor(state: Mapping[str, Any]):
    d = state.get(KEY_MT_SOLUTION)
    return d.get("solution") if isinstance(d, dict) else d


def append_to_catalogue(state: MutableMapping[str, Any], event_id: str,
                        solution) -> List[Dict[str, Any]]:
    """Accumulate mechanisms across events, for the stress inversion.

    Keyed by event id, so re-running one event replaces its entry instead of
    adding a duplicate that would then be counted twice by the stress
    inversion -- a mistake that is easy to make by hand and impossible to see
    afterwards.
    """
    cat = list(state.get(KEY_MECHANISM_CATALOGUE) or [])
    entry = {
        "event_id": event_id,
        "strike": float(solution.plane1.strike),
        "dip": float(solution.plane1.dip),
        "rake": float(solution.plane1.rake),
        "quality": str(getattr(solution, "quality", "?")),
        "rms_deg": float(max(getattr(solution, "rms_plane1_deg", float("nan")),
                             getattr(solution, "rms_plane2_deg", float("nan")))),
        "n_polarities": int(getattr(solution, "n_polarities", 0)),
        "n_ratios": int(getattr(solution, "n_ratios", 0)),
    }
    cat = [c for c in cat if c.get("event_id") != event_id or not event_id]
    cat.append(entry)
    state[KEY_MECHANISM_CATALOGUE] = cat
    return cat


def read_catalogue(state: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return list(state.get(KEY_MECHANISM_CATALOGUE) or [])
