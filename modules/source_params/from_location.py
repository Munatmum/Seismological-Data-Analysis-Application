"""
================================================================================
 from_location.py  --  Source Parameters reads the Location module's waveforms
================================================================================

The Source Parameters module works on the same event, and the same traces,
that the Earthquake Location module has just processed.  Nothing is uploaded a
second time: this file takes the Location session out of ``st.session_state``
(key ``eqloc_v2``), copies its working stream, writes the located hypocentre
and the phase picks into the SAC headers of that copy (``evla/evlo/evdp``,
``dist``, ``a``/``t0``, ...) with the Location module's own header writer, and
hands back the stream together with the instrument responses the Location
project already holds.

The Location project's stream is never modified: the headers are written into
a copy.

No Streamlit import here, so the same function works from a script with a
plain dictionary standing in for ``st.session_state``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

__all__ = ["LocationInput", "read_location_input", "location_status"]

KEY_LOCATION_SESSION = "eqloc_v2"
KEY_TRANSFERRED_STREAM = "eq_transferred_stream"


@dataclass
class LocationInput:
    """Waveforms and metadata for Source Parameters, taken from Location."""

    stream: Any = None                 # obspy Stream with stamped SAC headers
    inventory: Any = None              # obspy Inventory, if Location has one
    event_id: str = ""
    origin: Any = None
    n_picks_p: int = 0
    n_picks_s: int = 0
    signature: str = ""                # changes whenever the event/picks/origin change
    source: str = ""                   # where the waveforms came from, in words
    notes: List[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.stream is not None and len(self.stream) > 0

    def describe(self) -> str:
        if not self.ready:
            return "nothing from Earthquake Location"
        o = self.origin
        loc = (f"{o.latitude:.4f}°, {o.longitude:.4f}°, {o.depth_km:.1f} km"
               if o is not None else "no hypocentre")
        return (f"{self.event_id or 'current event'}: {len(self.stream)} trace(s), "
                f"{self.n_picks_p} P / {self.n_picks_s} S pick(s), {loc}")


def _project(state: Mapping[str, Any]):
    ss = state.get(KEY_LOCATION_SESSION)
    return getattr(ss, "project", None) if ss is not None else None


def _signature(event_id, origin, picks, stream) -> str:
    h = hashlib.sha1()
    h.update(str(event_id).encode())
    if origin is not None:
        h.update(f"{origin.latitude:.6f}{origin.longitude:.6f}"
                 f"{origin.depth_km:.4f}{origin.time}".encode())
    for p in sorted(picks or [], key=lambda q: (str(getattr(q, "station", "")),
                                                str(getattr(q, "phase", "")))):
        h.update(f"{getattr(p, 'station', '')}{getattr(p, 'phase', '')}"
                 f"{getattr(p, 'time', '')}{getattr(p, 'use', True)}".encode())
    if stream is not None:
        for tr in stream:
            h.update(f"{tr.id}{tr.stats.starttime}{tr.stats.npts}".encode())
    return h.hexdigest()[:16]


def location_status(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Cheap check (no copying) of what the Location module currently holds."""
    proj = _project(state)
    stream = getattr(proj, "stream", None) if proj is not None else None
    origins = list(getattr(proj, "origins", []) or []) if proj is not None else []
    picks = list(getattr(proj, "picks", []) or []) if proj is not None else []
    eid = str(getattr(proj, "current_event_id", "") or "") if proj is not None else ""
    origin = origins[0] if origins else None
    units, units_why = None, ""
    if stream is not None and len(stream) > 0:
        try:
            from modules.mechanism.components import guess_units
            units, units_why = guess_units(stream)
        except Exception:                                       # noqa: BLE001
            pass
    return {
        "units": units,
        "units_evidence": units_why,
        "has_project": proj is not None,
        "has_stream": stream is not None and len(stream) > 0,
        "has_origin": origin is not None,
        "n_traces": len(stream) if stream is not None else 0,
        "event_id": eid,
        "signature": _signature(eid, origin, picks, stream) if proj is not None else "",
    }


def read_location_input(state: Mapping[str, Any]) -> LocationInput:
    """The current Location event as a stamped stream plus responses.

    Order of preference
    1. the live Location project (stream + located origin + picks), stamped
       now into a copy -- always the latest picks and hypocentre;
    2. the stream the Location Export tab already stamped
       (``eq_transferred_stream``);
    3. the live Location stream without a located origin (its own SAC headers
       must then carry the hypocentre).
    """
    out = LocationInput()
    proj = _project(state)
    stream = getattr(proj, "stream", None) if proj is not None else None
    if proj is not None:
        out.inventory = getattr(proj, "inventory", None)
        out.event_id = str(getattr(proj, "current_event_id", "") or "")
        origins = list(getattr(proj, "origins", []) or [])
        out.origin = origins[0] if origins else None
        picks = list(getattr(proj, "picks", []) or [])
        out.n_picks_p = sum(1 for p in picks if getattr(p, "phase_type", "") == "P")
        out.n_picks_s = sum(1 for p in picks if getattr(p, "phase_type", "") == "S")
        out.signature = _signature(out.event_id, out.origin, picks, stream)

        if stream is not None and len(stream) and out.origin is not None:
            from modules.location import export as export_mod
            work = stream.copy()
            try:
                work, report = export_mod.stamp_event_into_sac_headers(
                    work, out.origin, picks=picks,
                    magnitudes=list(getattr(proj, "magnitudes", []) or []),
                    stations=dict(getattr(proj, "stations", {}) or {}),
                    event_id=out.event_id, write_picks=bool(picks),
                    all_components=True, overwrite=True,
                    polarity_on_vertical_only=True)
                out.stream = work
                out.source = "Earthquake Location (current event, located)"
                miss = report.get("missing_station_coordinates") or []
                if miss:
                    out.notes.append("No station coordinates for "
                                     + ", ".join(miss[:8])
                                     + (" ..." if len(miss) > 8 else "")
                                     + "; their distance falls back to the SAC header.")
                return out
            except Exception as exc:                            # noqa: BLE001
                out.notes.append(f"Writing the hypocentre into the headers failed "
                                 f"({exc}); using the Location Export stream instead.")

    s = state.get(KEY_TRANSFERRED_STREAM)
    if s is not None and len(s):
        out.stream = s.copy()
        out.source = "Earthquake Location (Export tab, stamped SAC headers)"
        if not out.signature:
            out.signature = _signature("export", None, [], s)
        return out

    if stream is not None and len(stream):
        out.stream = stream.copy()
        out.source = "Earthquake Location (waveforms; event not located yet)"
        out.notes.append("The event has not been located on the Earthquake Location "
                         "page, so distances come from whatever evla/evlo the SAC "
                         "headers already carry.")
    return out
