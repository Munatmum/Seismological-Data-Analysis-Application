"""
================================================================================
 fdsn_fetch.py  --  Find an earthquake, find who recorded it, look, then download
================================================================================

The download tab of the Data Processing page.  It does four things, in the
order a seismologist would do them by hand on the data centres' web pages:

1. **Event search** in a public catalogue (USGS, EMSC, ISC, GFZ) through
   the FDSN *event* service, or an event typed in by hand.
2. **Station search** around that event through the FDSN *station* service of
   one or several data centres.  Every station that was operating at the
   origin time is listed with its distance class, the sensors it has, and
   *suggestions*: which stations suit a regional dataset (location, moment
   tensor, focal mechanism) and which a teleseismic one (receiver functions,
   teleseismic body waves), chosen to spread evenly in azimuth.
3. **Preview** of the actual waveforms of the chosen stations, fetched into
   memory and drawn as a record section, before anything is written to disk
   (the idea is the "preview" of IRIS's PyWEED).  A station that returns no
   data in the preview will not return any in the download either.
4. **Download** of the chosen stations, resumable (files already on disk are
   skipped), with every failure kept and its reason, written as miniSEED,
   StationXML and SAC with the event and station headers this application
   reads everywhere else (the convention of ``modules/location/export.py``).

Data centres
------------
Requests go through ObsPy's FDSN clients.  ``iris-federator`` and
``eida-routing`` are *routing* services: they find which data centre holds
each network and send the request there, so one search covers many centres.
Single centres (IRIS, ORFEUS, GFZ, KOERI, ...) can be chosen as well, and any
FDSN base URL can be typed in (for example a national centre that is not in
ObsPy's list).  Restricted data need an account at that centre; such requests
fail with an authentication error, which is reported as such.

Rules of thumb used for suggestions
-----------------------------------
These are guides, shown as such in the interface, not physical limits:

* **Distance classes**: local < 2 deg; regional 2-13 deg; 13-30 deg is the
  upper-mantle triplication range (several P branches arrive together, poor
  for both regional waveform modelling and receiver functions); teleseismic
  30-95 deg; beyond 95 deg P is diffracted round the core.
* **Teleseismic**: the receiver-function practice of Mw >= 5.5 at 30-95 deg
  (the default of this application's Receiver Function page).
* **Regional moment tensor**: the usable distance grows with magnitude.  The
  suggestion uses <= 150 km below M 3.5, 300 km to M 4.5, 600 km to M 5.5,
  1200 km to M 6.5, and 1500 km above.
* **Clipping**: a broadband sensor close to a large earthquake usually clips.
  A broadband station closer than ``10**(0.5*M - 1.5)`` km (about 6 km at
  M 4.5, 50 km at M 6.5, 250 km at M 7.8) is flagged, and its strong-motion
  channels (HN?) are suggested instead when it has them.  This is a guide; the
  automatic screening in the mechanism pages checks the real records.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "CATALOGS", "SOURCES", "PURPOSES", "DISTANCE_CLASSES",
    "EventInfo", "StationRow", "DownloadOptions", "DownloadReport",
    "make_client", "search_events", "manual_event",
    "distance_class", "arrivals", "time_window",
    "search_stations", "suggest", "network_summary",
    "fetch_preview", "preview_section", "preview_quality", "download", "event_folder_name",
    "regional_max_km", "clip_radius_km", "clean_codes", "expand_sources", "ALL_CENTRES",
]

def clean_codes(text, default: str = "*") -> str:
    """'NP, CI' or 'NP;CI ' -> 'NP,CI'.  FDSN services reject spaces in code
    lists (HTTP 400 'Bad request'), so every typed list is cleaned first."""
    parts = [p.strip() for p in str(text or "").replace(";", ",").replace(" ", ",").split(",")]
    parts = [p for p in parts if p]
    return ",".join(parts) if parts else default


# ---------------------------------------------------------------------------
# Services
# ---------------------------------------------------------------------------

#: Event catalogues (ObsPy FDSN short names).  The IRIS (EarthScope) event
#: service is not listed: it was retired on 1 June 2026.
CATALOGS: Tuple[str, ...] = ("USGS", "EMSC", "ISC", "GFZ")

#: Waveform / station sources.  label -> (kind, name-or-url).
SOURCES: Dict[str, Tuple[str, str]] = {
    "All data centres (SCEDC, NCEDC, EIDA, IRIS federator)": ("group", ""),
    "IRIS federator (most centres; misses many CI stations)": ("routing", "iris-federator"),
    "European data centres (EIDA routing)": ("routing", "eida-routing"),
    "IRIS / EarthScope": ("fdsn", "IRIS"),
    "ORFEUS": ("fdsn", "ORFEUS"),
    "GFZ (GEOFON)": ("fdsn", "GFZ"),
    "KOERI (Kandilli, Turkey)": ("fdsn", "KOERI"),
    "INGV": ("fdsn", "INGV"),
    "RESIF": ("fdsn", "RESIF"),
    "ETH": ("fdsn", "ETH"),
    "BGR": ("fdsn", "BGR"),
    "NCEDC": ("fdsn", "NCEDC"),
    "SCEDC": ("fdsn", "SCEDC"),
    "AusPass": ("fdsn", "AUSPASS"),
}

#: What "All data centres" asks, in this order.  Stations are merged by
#: code and the first centre that lists a station supplies it, so the regional
#: archives come first, because the IRIS federator omits many regional
#: (e.g. CI) stations.
ALL_CENTRES: Tuple[str, ...] = ("SCEDC", "NCEDC", "European data centres (EIDA routing)",
                                "IRIS federator (most centres; misses many CI stations)")


def expand_sources(sources: Sequence[str]) -> List[str]:
    """Replace the 'All data centres' group by its members, without repeats."""
    out: List[str] = []
    for s in sources:
        for m in (ALL_CENTRES if SOURCES.get(s, ("", ""))[0] == "group" else (s,)):
            if m not in out:
                out.append(m)
    return out


#: Distance classes, degrees: key -> (label, min, max).
DISTANCE_CLASSES: Dict[str, Tuple[str, float, float]] = {
    "local": ("local (< 2°)", 0.0, 2.0),
    "regional": ("regional (2–13°)", 2.0, 13.0),
    "triplication": ("upper-mantle triplication (13–30°)", 13.0, 30.0),
    "teleseismic": ("teleseismic (30–95°)", 30.0, 95.0),
    "core": ("core-diffracted (> 95°)", 95.0, 180.0),
}

#: What a dataset is for.  key -> settings.
PURPOSES: Dict[str, Dict[str, Any]] = {
    "regional": {
        "label": "Regional dataset — location, moment tensor, focal mechanism",
        "min_deg": 0.0, "max_deg": 13.0,
        "channels": "HH?,BH?,HN?",
        "band_priority": ("HH", "BH", "EH", "SH", "HN", "BN", "EN"),
        "window": "regional",
        "use": "Location, local magnitude, focal mechanism (first motions) and "
               "regional moment tensor. Waveforms from 1 min before the origin to "
               "after the surface waves.",
    },
    "teleseismic": {
        "label": "Teleseismic dataset — receiver functions, teleseismic body waves",
        "min_deg": 30.0, "max_deg": 95.0,
        "channels": "BH?,HH?",
        "band_priority": ("BH", "HH", "LH", "EH", "SH"),
        "window": "teleseismic",
        "use": "Receiver functions and teleseismic body-wave work. Waveforms 100 s "
               "before to 300 s after the theoretical P arrival.",
    },
    "custom": {
        "label": "Custom distance range",
        "min_deg": 0.0, "max_deg": 180.0,
        "channels": "HH?,BH?",
        "band_priority": ("HH", "BH", "EH", "SH", "LH", "HN", "BN", "EN"),
        "window": "regional",
        "use": "Any distance range you set.",
    },
}

STRONG_MOTION_BANDS = ("HN", "BN", "EN", "HL", "BL")
BROADBAND_BANDS = ("HH", "BH", "LH", "MH")
_ROLE = {"Z": "Z", "3": "Z", "N": "N", "1": "N", "E": "E", "2": "E"}


def make_client(source: str, timeout: float = 120.0):
    """ObsPy client for a source label from :data:`SOURCES` or an FDSN base URL."""
    from obspy.clients.fdsn import Client, RoutingClient

    kind, name = SOURCES.get(source, ("fdsn", source.strip()))
    if kind == "routing":
        return RoutingClient(name, timeout=timeout)
    return Client(name, timeout=timeout)


def _catalog_client(name: str, timeout: float = 60.0):
    from obspy.clients.fdsn import Client
    return Client(name, timeout=timeout)


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


@dataclass
class EventInfo:
    """One earthquake, flattened from QuakeML for tables and headers."""

    event_id: str
    time: Any                     # UTCDateTime
    latitude: float
    longitude: float
    depth_km: float
    magnitude: Optional[float]
    magnitude_type: str = ""
    region: str = ""
    catalog: str = ""
    resource_id: str = ""
    event: Any = None             # obspy Event, when there is one

    def label(self) -> str:
        m = f"M{self.magnitude_type.replace('M', '').replace('m', '')} " if self.magnitude_type else "M "
        mag = f"{m}{self.magnitude:.1f}" if self.magnitude is not None else "M ?"
        where = self.region or f"{self.latitude:.2f}, {self.longitude:.2f}"
        return f"{str(self.time)[:19].replace('T', ' ')}  {mag}  {where}  ({self.depth_km:.0f} km)"

    def as_row(self) -> Dict[str, Any]:
        return {"time (UTC)": str(self.time)[:19].replace("T", " "),
                "magnitude": self.magnitude, "type": self.magnitude_type,
                "latitude": round(self.latitude, 4), "longitude": round(self.longitude, 4),
                "depth (km)": round(self.depth_km, 1), "region": self.region,
                "catalogue": self.catalog, "id": self.event_id}


def _time_id(t) -> str:
    return f"{t.year:04d}{t.month:02d}{t.day:02d}T{t.hour:02d}{t.minute:02d}{t.second:02d}"


def _event_info(ev, catalog: str) -> Optional[EventInfo]:
    origin = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
    if origin is None or origin.latitude is None or origin.longitude is None:
        return None
    mag = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
    region = ""
    for d in getattr(ev, "event_descriptions", []) or []:
        if getattr(d, "text", None):
            region = str(d.text)
            if getattr(d, "type", "") == "region name":
                break
    rid = str(getattr(ev.resource_id, "id", "") or "")
    return EventInfo(
        event_id=_time_id(origin.time), time=origin.time,
        latitude=float(origin.latitude), longitude=float(origin.longitude),
        depth_km=float(origin.depth or 0.0) / 1000.0,
        magnitude=float(mag.mag) if mag is not None and mag.mag is not None else None,
        magnitude_type=str(mag.magnitude_type or "") if mag is not None else "",
        region=region, catalog=catalog, resource_id=rid, event=ev)


def search_events(catalog: str, starttime, endtime, min_magnitude: Optional[float] = None,
                  max_magnitude: Optional[float] = None,
                  latitude: Optional[float] = None, longitude: Optional[float] = None,
                  max_radius_deg: Optional[float] = None,
                  box: Optional[Tuple[float, float, float, float]] = None,
                  min_depth_km: Optional[float] = None, max_depth_km: Optional[float] = None,
                  limit: int = 200, client=None) -> List[EventInfo]:
    """Events from an FDSN event service, largest first.

    ``box`` is ``(min_lat, max_lat, min_lon, max_lon)``; a radius search needs
    ``latitude``, ``longitude`` and ``max_radius_deg``.

    Raises:
        RuntimeError: with the service's message when the request fails.  An
        empty result is not an error and returns ``[]``.
    """
    from obspy import UTCDateTime

    kw: Dict[str, Any] = {"starttime": UTCDateTime(starttime), "endtime": UTCDateTime(endtime),
                          "limit": int(limit), "orderby": "magnitude"}
    if min_magnitude is not None:
        kw["minmagnitude"] = float(min_magnitude)
    if max_magnitude is not None:
        kw["maxmagnitude"] = float(max_magnitude)
    if min_depth_km is not None:
        kw["mindepth"] = float(min_depth_km)
    if max_depth_km is not None:
        kw["maxdepth"] = float(max_depth_km)
    if box is not None:
        kw.update(minlatitude=box[0], maxlatitude=box[1], minlongitude=box[2], maxlongitude=box[3])
    elif latitude is not None and longitude is not None and max_radius_deg:
        kw.update(latitude=float(latitude), longitude=float(longitude),
                  maxradius=float(max_radius_deg))
    c = client or _catalog_client(catalog)
    try:
        cat = c.get_events(**kw)
    except Exception as exc:                                     # noqa: BLE001
        msg = str(exc)
        if "No data" in msg or "204" in msg:
            return []
        raise RuntimeError(f"{catalog} event search failed: {msg.splitlines()[0][:200]}") from exc
    out = [e for e in (_event_info(ev, catalog) for ev in cat) if e is not None]
    out.sort(key=lambda e: (-(e.magnitude if e.magnitude is not None else -9), e.time))
    return out


def manual_event(time_utc, latitude: float, longitude: float, depth_km: float,
                 magnitude: Optional[float] = None, magnitude_type: str = "M",
                 name: str = "") -> EventInfo:
    """An event typed in by hand (for one missing from the catalogues)."""
    from obspy import UTCDateTime
    t = UTCDateTime(time_utc)
    return EventInfo(event_id=_time_id(t), time=t, latitude=float(latitude),
                     longitude=float(longitude), depth_km=float(depth_km),
                     magnitude=None if magnitude is None else float(magnitude),
                     magnitude_type=magnitude_type, region=name, catalog="manual")


def event_folder_name(ev: EventInfo) -> str:
    """Folder name for an event: time id plus magnitude, filesystem safe."""
    m = f"_M{ev.magnitude:.1f}" if ev.magnitude is not None else ""
    return f"{ev.event_id}{m}".replace(".", "p")


# ---------------------------------------------------------------------------
# Geometry, arrivals, windows, rules of thumb
# ---------------------------------------------------------------------------


def distance_class(deg: float) -> str:
    for key, (_, lo, hi) in DISTANCE_CLASSES.items():
        if lo <= deg < hi:
            return key
    return "core"


def regional_max_km(magnitude: Optional[float]) -> float:
    """Rule-of-thumb maximum distance for a regional moment tensor."""
    m = 4.0 if magnitude is None else float(magnitude)
    if m < 3.5:
        return 150.0
    if m < 4.5:
        return 300.0
    if m < 5.5:
        return 600.0
    if m < 6.5:
        return 1200.0
    return 1500.0


def clip_radius_km(magnitude: Optional[float]) -> float:
    """Rule-of-thumb distance inside which a broadband sensor may clip."""
    if magnitude is None:
        return 0.0
    return float(10.0 ** (0.5 * float(magnitude) - 1.5))


_TAUP: Dict[str, Any] = {}
#: Phases that can be the first P or the first S at some distance (depth
#: phases such as sP or pS are not: their name says how they left the source,
#: not how they arrive).
_P_FIRST = ("p", "P", "Pn", "Pg", "Pb", "Pdiff", "PKP", "PKIKP", "PKiKP")
_S_FIRST = ("s", "S", "Sn", "Sg", "Sb", "Sdiff", "SKS", "SKIKS")


def arrivals(distance_deg: float, depth_km: float, model: str = "iasp91") -> Tuple[Optional[float], Optional[float]]:
    """First P-type and first S-type travel times (s) from TauP, or None."""
    from obspy.taup import TauPyModel

    if model not in _TAUP:
        _TAUP[model] = TauPyModel(model=model)
    depth = max(0.0, float(depth_km))
    try:
        arr = _TAUP[model].get_travel_times(source_depth_in_km=depth,
                                            distance_in_degree=float(distance_deg),
                                            phase_list=["ttbasic"])
    except Exception:                                            # noqa: BLE001
        return None, None
    tp = [a.time for a in arr if a.name in _P_FIRST]
    ts = [a.time for a in arr if a.name in _S_FIRST]
    return (min(tp) if tp else None), (min(ts) if ts else None)


def time_window(kind: str, distance_km: float, tp: Optional[float],
                before_s: Optional[float] = None, after_s: Optional[float] = None) -> Tuple[float, float]:
    """Window (start, end) in seconds after the origin time.

    ``regional``: 60 s before the origin to 60 s after the 2.6 km/s surface
    wave (the moment tensor page fits up to distance/2.6 km/s + 60 s), at
    least 300 s long.  ``teleseismic``: 100 s before to 300 s after P.
    ``before_s``/``after_s`` override the defaults (relative to the origin for
    ``regional``, to P for ``teleseismic``).
    """
    if kind == "teleseismic":
        p = tp if tp is not None else distance_km / 8.0
        return p - (100.0 if before_s is None else before_s), p + (300.0 if after_s is None else after_s)
    t0 = -(60.0 if before_s is None else before_s)
    t1 = distance_km / 2.6 + 120.0 if after_s is None else after_s
    return t0, max(t1, t0 + 300.0)


# ---------------------------------------------------------------------------
# Stations
# ---------------------------------------------------------------------------


@dataclass
class StationRow:
    """One station near an event, with its sensors and the suggestion for it."""

    network: str
    station: str
    latitude: float
    longitude: float
    elevation: float
    distance_km: float
    distance_deg: float
    azimuth: float                # event -> station
    back_azimuth: float
    source: str                   # data source that listed it
    sensors: Dict[str, str] = field(default_factory=dict)   # "loc.BB" -> components, e.g. "ZNE"
    site: str = ""
    dist_class: str = ""
    sensor: str = ""              # chosen "loc.BB"
    strong_motion: str = ""       # "loc.BB" of a strong-motion sensor, if any
    flags: List[str] = field(default_factory=list)
    suggested: bool = False
    reason: str = ""
    selected: bool = False
    tp: Optional[float] = None
    ts: Optional[float] = None

    @property
    def code(self) -> str:
        return f"{self.network}.{self.station}"

    def sensor_list(self) -> str:
        return ", ".join(f"{(k.split('.')[0] or '--')}.{k.split('.')[1]}[{v}]"
                         for k, v in sorted(self.sensors.items()))

    def as_row(self) -> Dict[str, Any]:
        return {"use": self.selected, "suggested": self.suggested,
                "station": self.code, "distance (km)": round(self.distance_km, 1),
                "distance (°)": round(self.distance_deg, 2), "azimuth": round(self.azimuth),
                "class": DISTANCE_CLASSES.get(self.dist_class, ("", 0, 0))[0].split(" (")[0],
                "sensor": self.sensor.replace(".", " ").strip() or "—",
                "all sensors": self.sensor_list(),
                "notes": "; ".join(self.flags), "why suggested": self.reason,
                "source": self.source, "site": self.site}


def _sensor_key(cha) -> Tuple[str, str]:
    return (str(cha.location_code or ""), str(cha.code)[:2].upper())


def _operating(obj, t) -> bool:
    s = getattr(obj, "start_date", None)
    e = getattr(obj, "end_date", None)
    return (s is None or s <= t) and (e is None or e >= t)


def _rows_from_inventory(inv, ev: EventInfo, source: str, min_deg: float, max_deg: float,
                         rows: Dict[str, StationRow]) -> None:
    from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

    for net in inv:
        for sta in net:
            code = f"{net.code}.{sta.code}"
            if not _operating(sta, ev.time):
                continue
            sensors: Dict[str, set] = {}
            for cha in sta.channels:
                if not _operating(cha, ev.time):
                    continue
                role = _ROLE.get(str(cha.code)[-1:].upper())
                if role is None:
                    continue
                loc, band = _sensor_key(cha)
                sensors.setdefault(f"{loc}.{band}", set()).add(role)
            if not sensors and sta.channels:
                continue                      # channels listed, none operating then
            d_m, az, baz = gps2dist_azimuth(ev.latitude, ev.longitude,
                                            float(sta.latitude), float(sta.longitude))
            deg = float(kilometers2degrees(d_m / 1000.0))
            if not (min_deg <= deg <= max_deg):
                continue
            if code in rows:                  # first source in the list wins
                r = rows[code]
                for k, v in sensors.items():
                    r.sensors.setdefault(k, "".join(sorted(v, key="ZNE".index)))
                continue
            site = ""
            if getattr(sta, "site", None) is not None and getattr(sta.site, "name", None):
                site = str(sta.site.name)
            rows[code] = StationRow(
                network=net.code, station=sta.code, latitude=float(sta.latitude),
                longitude=float(sta.longitude), elevation=float(sta.elevation or 0.0),
                distance_km=d_m / 1000.0, distance_deg=deg, azimuth=float(az),
                back_azimuth=float(baz), source=source, site=site,
                sensors={k: "".join(sorted(v, key="ZNE".index)) for k, v in sensors.items()},
                dist_class=distance_class(deg))


def search_stations(ev: EventInfo, sources: Sequence[str], min_deg: float, max_deg: float,
                    channels: str = "HH?,BH?,HN?", network: str = "*",
                    only_with_data: bool = True, clients: Optional[Dict[str, Any]] = None,
                    progress: Optional[Callable[[float, str], None]] = None,
                    ) -> Tuple[List[StationRow], Dict[str, Any], List[str]]:
    """Stations that were operating at the origin time within a distance range.

    ``only_with_data`` asks the service to list only channels that have data
    (``matchtimeseries``) at the origin time; services that do not support it
    are asked again without it.  Returns ``(rows, inventories, messages)``.
    """
    from obspy import UTCDateTime

    rows: Dict[str, StationRow] = {}
    invs: Dict[str, Any] = {}
    msgs: List[str] = []
    t = UTCDateTime(ev.time)
    for i, src in enumerate(sources):
        if progress:
            progress(i / max(1, len(sources)), f"asking {src} ...")
        kw = dict(network=clean_codes(network), channel=clean_codes(channels, "HH?,BH?"),
                  level="channel",
                  latitude=ev.latitude, longitude=ev.longitude,
                  minradius=float(min_deg), maxradius=float(max_deg),
                  starttime=t - 60, endtime=t + 3600)
        c = (clients or {}).get(src) or make_client(src)
        inv = None
        failed = False
        for attempt in ((True,) if only_with_data else ()) + (False,):
            try:
                if attempt:
                    inv = c.get_stations(matchtimeseries=True, **kw)
                else:
                    inv = c.get_stations(**kw)
                if attempt is False and only_with_data:
                    msgs.append(f"{src}: the service ignored 'only stations with data'; "
                                "stations are listed from metadata only.")
                break
            except Exception as exc:                             # noqa: BLE001
                text = str(exc)
                if "No data" in text or "204" in text:
                    inv = None
                    if attempt:
                        continue                 # retry without matchtimeseries
                    break
                if attempt:
                    continue
                msgs.append(f"{src}: station search failed — {text.splitlines()[0][:200]}")
                inv = None
                failed = True
        if inv is None or len(inv) == 0:
            if not failed:
                msgs.append(f"{src}: no stations in this distance range.")
            continue
        invs[src] = inv
        before = len(rows)
        _rows_from_inventory(inv, ev, src, min_deg, max_deg, rows)
        listed = sum(len(n) for n in inv)
        new = len(rows) - before
        msgs.append(f"{src}: {new} station(s)" + (
            f" ({listed - new} more already listed by an earlier centre or outside "
            f"the distance range)." if listed > new else "."))
    out = sorted(rows.values(), key=lambda r: r.distance_km)
    depth = ev.depth_km
    for r in out:
        r.tp, r.ts = arrivals(r.distance_deg, depth)
    if progress:
        progress(1.0, f"{len(out)} station(s)")
    return out, invs, msgs


# ---------------------------------------------------------------------------
# Suggestions
# ---------------------------------------------------------------------------


def _choose_sensor(r: StationRow, band_priority: Sequence[str],
                   location_priority: Sequence[str] = ("00", "", "10", "20")) -> str:
    complete = [k for k, v in r.sensors.items() if set(v) >= {"Z", "N", "E"}]
    pool = complete or list(r.sensors)
    if not pool:
        return ""

    def rank(k):
        loc, band = k.split(".")
        b = list(band_priority).index(band) if band in band_priority else len(band_priority)
        lo = list(location_priority).index(loc) if loc in location_priority else len(location_priority)
        return (b, lo)
    return min(pool, key=rank)


def suggest(rows: Sequence[StationRow], ev: EventInfo, purpose: str = "regional",
            n_max: int = 30, n_bins: int = 12, min_deg: Optional[float] = None,
            max_deg: Optional[float] = None) -> Dict[str, Any]:
    """Mark the stations that suit the dataset and say why.

    Every row gets its chosen sensor and notes.  Then, among the usable rows
    (in range, three components, not flagged as likely clipped without a
    strong-motion alternative), up to ``n_max`` are suggested so that they
    spread over ``n_bins`` azimuth sectors: the nearest station in each sector
    first, then the next nearest, and so on.  Returns a summary dict.
    """
    p = PURPOSES.get(purpose, PURPOSES["regional"])
    lo = p["min_deg"] if min_deg is None else float(min_deg)
    hi = p["max_deg"] if max_deg is None else float(max_deg)
    mag = ev.magnitude
    reg_km = regional_max_km(mag)
    clip_km = clip_radius_km(mag)
    notes: List[str] = []
    if purpose == "teleseismic":
        if mag is not None and mag < 5.0:
            notes.append(f"M {mag:.1f} is small for teleseismic work: P will be at or "
                         "below the noise at most stations beyond 30°. Receiver-function "
                         "practice uses M ≥ 5.5.")
        elif mag is not None and mag < 5.5:
            notes.append(f"M {mag:.1f}: usable teleseismically only at quiet stations; "
                         "receiver-function practice uses M ≥ 5.5.")
    if purpose == "regional":
        notes.append(f"For M {mag if mag is not None else '?'}: regional moment tensors "
                     f"are usually computed within about {reg_km:.0f} km (rule of thumb).")
        if clip_km >= 5:
            notes.append(f"Broadband sensors within about {clip_km:.0f} km may clip "
                         "(rule of thumb); their strong-motion channels are chosen where "
                         "they exist.")

    usable: List[StationRow] = []
    for r in rows:
        r.flags, r.reason, r.suggested = [], "", False
        r.sensor = _choose_sensor(r, p["band_priority"])
        sm = [k for k in r.sensors if k.split(".")[1] in STRONG_MOTION_BANDS
              and set(r.sensors[k]) >= {"Z", "N", "E"}]
        r.strong_motion = sm[0] if sm else ""
        band = r.sensor.split(".")[1] if r.sensor else ""
        if not r.sensor:
            r.flags.append("no channels at the origin time")
        elif not set(r.sensors.get(r.sensor, "")) >= {"Z", "N", "E"}:
            r.flags.append(f"only {r.sensors.get(r.sensor, '')} component(s)")
        clipped = band in BROADBAND_BANDS and r.distance_km < clip_km
        if clipped:
            if r.strong_motion:
                r.flags.append(f"broadband may clip at {r.distance_km:.0f} km — "
                               f"strong-motion {r.strong_motion.split('.')[1]} chosen")
                r.sensor = r.strong_motion
                clipped = False
            else:
                r.flags.append(f"broadband may clip at {r.distance_km:.0f} km")
        if r.dist_class == "triplication":
            r.flags.append("13–30°: several P branches overlap")
        if r.dist_class == "core":
            r.flags.append("> 95°: P diffracted")
        in_range = lo <= r.distance_deg <= hi
        if purpose == "regional" and r.distance_km > reg_km:
            in_range = False
        complete = bool(r.sensor) and set(r.sensors.get(r.sensor, "")) >= {"Z", "N", "E"}
        if in_range and complete and not clipped:
            usable.append(r)

    # spread in azimuth: nearest first in every sector, round robin
    width = 360.0 / max(1, n_bins)
    sectors: Dict[int, List[StationRow]] = {}
    for r in sorted(usable, key=lambda r: r.distance_km):
        sectors.setdefault(int((r.azimuth % 360.0) // width), []).append(r)
    chosen: List[StationRow] = []
    depth = 0
    while len(chosen) < n_max and any(len(v) > depth for v in sectors.values()):
        for s in sorted(sectors):
            if len(sectors[s]) > depth and len(chosen) < n_max:
                r = sectors[s][depth]
                r.suggested = True
                rank = "nearest" if depth == 0 else f"{depth + 1}th nearest"
                r.reason = (f"{rank} usable station in the {s * width:.0f}–{(s + 1) * width:.0f}° "
                            f"azimuth sector")
                chosen.append(r)
        depth += 1
    gap = azimuthal_gap([r.azimuth for r in chosen])
    if chosen and gap > 180:
        notes.append(f"The suggested stations leave an azimuthal gap of {gap:.0f}°: the "
                     "network covers one side of the event only. Mechanisms will be less "
                     "well constrained; try adding another data centre.")
    return {"n_usable": len(usable), "n_suggested": len(chosen), "gap": gap,
            "notes": notes, "regional_max_km": reg_km, "clip_km": clip_km,
            "min_deg": lo, "max_deg": hi}


def azimuthal_gap(az: Iterable[float]) -> float:
    a = sorted(float(x) % 360.0 for x in az)
    if len(a) < 2:
        return 360.0
    gaps = [b - c for c, b in zip(a, a[1:])] + [a[0] + 360.0 - a[-1]]
    return float(max(gaps))


def network_summary(rows: Sequence[StationRow]) -> List[Dict[str, Any]]:
    """One line per network: how many stations in each distance class, and source."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        d = out.setdefault(r.network, {"network": r.network, "stations": 0, "suggested": 0,
                                       "nearest (km)": r.distance_km, "source": r.source,
                                       **{v[0].split(" (")[0]: 0 for v in DISTANCE_CLASSES.values()}})
        d["stations"] += 1
        d["suggested"] += int(r.suggested)
        d["nearest (km)"] = min(d["nearest (km)"], r.distance_km)
        d[DISTANCE_CLASSES[r.dist_class][0].split(" (")[0]] += 1
    res = sorted(out.values(), key=lambda d: (-d["suggested"], d["nearest (km)"]))
    for d in res:
        d["nearest (km)"] = round(d["nearest (km)"], 1)
    return res


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


def _request(r: StationRow, ev: EventInfo, window: Tuple[float, float],
             strong_motion_too: bool = False) -> List[Tuple[str, str, str, str, Any, Any]]:
    loc, band = (r.sensor.split(".") + [""])[:2] if r.sensor else ("*", "*")
    out = [(r.network, r.station, loc or "--", f"{band}?", ev.time + window[0], ev.time + window[1])]
    if strong_motion_too and r.strong_motion and r.strong_motion != r.sensor:
        sl, sb = r.strong_motion.split(".")
        out.append((r.network, r.station, sl or "--", f"{sb}?", ev.time + window[0], ev.time + window[1]))
    return out


def _window_for(r: StationRow, ev: EventInfo, kind: str,
                before_s: Optional[float], after_s: Optional[float]) -> Tuple[float, float]:
    return time_window(kind, r.distance_km, r.tp, before_s, after_s)


def _get(client, req) -> Any:
    from obspy import Stream
    net, sta, loc, cha, t0, t1 = req
    try:
        return client.get_waveforms(network=net, station=sta, location=loc, channel=cha,
                                    starttime=t0, endtime=t1)
    except Exception as exc:                                     # noqa: BLE001
        text = str(exc)
        if "No data" in text or "204" in text:
            return Stream()
        raise


def fetch_preview(rows: Sequence[StationRow], ev: EventInfo, kind: str = "regional",
                  before_s: Optional[float] = None, after_s: Optional[float] = None,
                  clients: Optional[Dict[str, Any]] = None, max_stations: int = 40,
                  progress: Optional[Callable[[float, str], None]] = None,
                  ) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Waveforms of up to ``max_stations`` rows, into memory only.

    Returns ``({station_code: Stream}, {station_code: reason})``; a station
    with an empty stream is reported with the reason "no data".
    """
    got: Dict[str, Any] = {}
    failed: Dict[str, str] = {}
    todo = list(rows)[:max_stations]
    for i, r in enumerate(todo):
        if progress:
            progress(i / max(1, len(todo)), f"preview {r.code}")
        c = (clients or {}).get(r.source) or make_client(r.source)
        w = _window_for(r, ev, kind, before_s, after_s)
        try:
            st = _get(c, _request(r, ev, w)[0])
        except Exception as exc:                                 # noqa: BLE001
            failed[r.code] = _reason(exc)
            continue
        if len(st) == 0:
            failed[r.code] = "no data"
            continue
        got[r.code] = st
    if progress:
        progress(1.0, f"{len(got)} of {len(todo)} returned data")
    return got, failed


def _reason(exc: Exception) -> str:
    t = str(exc)
    if "401" in t or "403" in t or "Unauthorized" in t or "Forbidden" in t:
        return "restricted: needs an account at this data centre"
    if "timed out" in t.lower() or "timeout" in t.lower():
        return "timed out"
    return f"{type(exc).__name__}: {t.splitlines()[0][:160]}" if t else type(exc).__name__


def preview_section(streams: Dict[str, Any], rows: Sequence[StationRow], ev: EventInfo,
                    band: Optional[Tuple[float, float]] = (0.05, 2.0), component: str = "Z",
                    max_hz: float = 20.0) -> List[Dict[str, Any]]:
    """Traces ready to plot as a record section.

    Every continuous segment of the chosen component is detrended, tapered,
    band-passed (if ``band``) and decimated for display on its own; segments
    are joined with NaN so a gap shows as a break, not as a record that stops.
    Each trace is normalised to its own peak; time is in seconds after the
    origin.  Returns dicts with ``code, distance_km, t, y, tp, ts, channel``.
    """
    by = {r.code: r for r in rows}
    want = {"Z": "Z3", "N": "N1", "E": "E2"}.get(component, component)
    out = []
    for code, st in streams.items():
        r = by.get(code)
        if r is None:
            continue
        sel = [tr for tr in st if tr.stats.channel[-1:].upper() in want]
        if not sel:
            continue
        # one channel id (the one with most samples), all of its segments
        ids: Dict[str, int] = {}
        for tr in sel:
            ids[tr.id] = ids.get(tr.id, 0) + tr.stats.npts
        tid = max(ids, key=ids.get)
        segs = sorted((tr.copy() for tr in sel if tr.id == tid), key=lambda t: t.stats.starttime)
        ts_all, ys_all = [], []
        for tr in segs:
            if tr.stats.npts < 10:
                continue
            try:
                tr.data = np.asarray(tr.data, dtype=float)
                tr.detrend("demean")
                tr.detrend("linear")
                tr.taper(0.05)
                if band is not None:
                    nyq = 0.5 * tr.stats.sampling_rate
                    hi = min(band[1], 0.45 * tr.stats.sampling_rate)
                    if band[0] < hi < nyq:
                        tr.filter("bandpass", freqmin=band[0], freqmax=hi, corners=4, zerophase=True)
                if tr.stats.sampling_rate > max_hz:
                    f = int(tr.stats.sampling_rate // max_hz)
                    if f > 1:
                        if band is None:
                            tr.filter("lowpass", freq=0.4 * tr.stats.sampling_rate / f, zerophase=True)
                        tr.data = tr.data[::f]
                        tr.stats.sampling_rate = tr.stats.sampling_rate / f
            except Exception:                                    # noqa: BLE001
                continue
            t = (tr.stats.starttime - ev.time) + np.arange(tr.stats.npts) / tr.stats.sampling_rate
            if ts_all:
                ts_all.append(np.array([np.nan]))
                ys_all.append(np.array([np.nan]))
            ts_all.append(t)
            ys_all.append(np.asarray(tr.data, dtype=float))
        if not ys_all:
            continue
        y = np.concatenate(ys_all)
        t = np.concatenate(ts_all)
        peak = float(np.nanmax(np.abs(y))) if y.size else 0.0
        if not np.isfinite(peak) or peak == 0:
            continue
        out.append({"code": code, "distance_km": r.distance_km, "t": t, "y": y / peak,
                    "tp": r.tp, "ts": r.ts, "channel": tid})
    out.sort(key=lambda d: d["distance_km"])
    return out


def preview_quality(streams: Dict[str, Any], rows: Sequence[StationRow], ev: EventInfo,
                    kind: str = "regional", before_s: Optional[float] = None,
                    after_s: Optional[float] = None) -> List[Dict[str, Any]]:
    """What is wrong with each previewed record, from the raw counts.

    * **clipped** -- three or more samples sit exactly at the trace's largest
      absolute value: the digitiser hit its rail.  A real waveform almost never
      repeats its peak value exactly; a clipped one does so for every
      saturated sample.
    * **coverage** -- the fraction of the requested window the record covers
      (gaps and early ends both lower it).
    * **components** -- which of Z, N, E came back.

    Returns one dict per station with a ``problems`` list (empty = fine).
    """
    by = {r.code: r for r in rows}
    out = []
    for code, st in streams.items():
        r = by.get(code)
        if r is None:
            continue
        w0, w1 = _window_for(r, ev, kind, before_s, after_s)
        span = max(1e-6, w1 - w0)
        comps, clipped, cover = set(), [], []
        per_id: Dict[str, float] = {}
        for tr in st:
            c = _ROLE.get(tr.stats.channel[-1:].upper())
            if c:
                comps.add(c)
            x = np.asarray(tr.data)
            if x.size >= 3:
                peak = float(np.max(np.abs(x)))
                if peak > 0 and int(np.count_nonzero(np.abs(x) >= peak * (1 - 1e-9))) >= 3:
                    clipped.append(tr.stats.channel)
            per_id[tr.id] = per_id.get(tr.id, 0.0) + tr.stats.npts / tr.stats.sampling_rate
        cov = min(per_id.values()) / span if per_id else 0.0
        probs = []
        if clipped:
            probs.append("clipped (" + ", ".join(sorted(set(clipped))) + ")")
        if cov < 0.8:
            probs.append(f"covers {100 * cov:.0f} % of the window (gaps or early end)")
        miss = {"Z", "N", "E"} - comps
        if miss:
            probs.append("missing " + "".join(sorted(miss, key="ZNE".index)))
        out.append({"station": code, "distance (km)": round(r.distance_km, 1),
                    "components": "".join(sorted(comps, key="ZNE".index)),
                    "coverage (%)": round(100 * min(1.0, cov)), "problems": probs})
    out.sort(key=lambda d: d["distance (km)"])
    return out


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


@dataclass
class DownloadOptions:
    destination: str
    kind: str = "regional"                 # window type
    before_s: Optional[float] = None
    after_s: Optional[float] = None
    write_mseed: bool = True
    write_sac: bool = True
    remove_response: bool = False          # write a velocity copy as well
    strong_motion_too: bool = False        # also the HN sensor where the chosen one is broadband
    overwrite: bool = False


@dataclass
class DownloadReport:
    event_folder: str = ""
    downloaded: List[Dict[str, Any]] = field(default_factory=list)
    skipped: List[Dict[str, Any]] = field(default_factory=list)
    failed: List[Dict[str, Any]] = field(default_factory=list)
    files: int = 0
    bytes: int = 0
    warnings: List[str] = field(default_factory=list)

    def failure_reasons(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for f in self.failed:
            out[f["reason"]] = out.get(f["reason"], 0) + 1
        return out


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)


def _sac_trace(tr, ev: EventInfo, r: StationRow, inv=None):
    """SACTrace with the event, station and theoretical-arrival headers.

    Reference time = first sample (b = 0), the layout used throughout the
    application.  ``o`` is the origin; ``t8``/``t9`` (``kt8`` "Ptheo", ``kt9``
    "Stheo") are the iasp91 first P and S -- ``a`` and ``t0`` are left free
    for real picks.
    """
    from obspy.io.sac import SACTrace

    s = SACTrace.from_obspy_trace(tr, keep_sac_header=False)
    ref = tr.stats.starttime
    s.o = float(ev.time - ref)
    s.evla, s.evlo, s.evdp = float(ev.latitude), float(ev.longitude), float(ev.depth_km)
    if ev.magnitude is not None:
        s.mag = float(ev.magnitude)
    s.kevnm = ev.event_id[:16]
    s.stla, s.stlo, s.stel = float(r.latitude), float(r.longitude), float(r.elevation)
    s.knetwk, s.kstnm = r.network[:8], r.station[:8]
    s.kcmpnm = tr.stats.channel[:8]
    s.khole = (tr.stats.location or "")[:8]
    s.lcalda = False
    s.dist, s.az, s.baz, s.gcarc = (float(r.distance_km), float(r.azimuth),
                                    float(r.back_azimuth), float(r.distance_deg))
    if r.tp is not None:
        s.t8, s.kt8 = float(ev.time + r.tp - ref), "Ptheo"
    if r.ts is not None:
        s.t9, s.kt9 = float(ev.time + r.ts - ref), "Stheo"
    if inv is not None:
        try:
            o = inv.get_orientation(tr.id, tr.stats.starttime)
            s.cmpaz = float(o["azimuth"]) % 360.0
            s.cmpinc = float(o["dip"]) + 90.0
        except Exception:                                        # noqa: BLE001
            pass
    return s


def _remove_response(st, inv):
    out, failed = st.__class__(), {}
    for tr in st:
        w = tr.copy()
        nyq = 0.5 * float(w.stats.sampling_rate)
        pre = (0.005, 0.01, min(8.0, 0.6 * nyq), min(10.0, 0.8 * nyq))
        try:
            w.detrend("demean")
            w.detrend("linear")
            w.taper(0.05, type="hann")
            w.remove_response(inventory=inv, output="VEL", pre_filt=pre, water_level=60.0)
            out.append(w)
        except Exception as exc:                                 # noqa: BLE001
            failed[tr.id] = str(exc).splitlines()[0][:120]
    return out, failed


def download(rows: Sequence[StationRow], ev: EventInfo, opts: DownloadOptions,
             clients: Optional[Dict[str, Any]] = None,
             progress: Optional[Callable[[float, str], None]] = None) -> DownloadReport:
    """Download the waveforms and metadata of ``rows``.

    Layout under ``opts.destination``::

        <event>/event.xml                QuakeML (when the event came from a catalogue)
        <event>/stations.xml             StationXML with responses, every station
        <event>/mseed/NET.STA.LOC.CHA.mseed
        <event>/SAC/<band>/NET.STA.LOC.CHA.<event>.sac       raw counts
        <event>/SAC_vel/<band>/...                           velocity, m/s (optional)
        <event>/download_report.csv, download_info.json

    A station whose miniSEED files already exist is skipped (re-running
    resumes).  Gappy records are kept: miniSEED keeps the gaps, SAC gets one
    file per continuous segment (``..._seg2.sac``), which the mechanism pages'
    screening detects as gaps.
    """
    from obspy import Inventory, Stream

    rep = DownloadReport()
    folder = os.path.join(opts.destination, event_folder_name(ev))
    rep.event_folder = folder
    os.makedirs(folder, exist_ok=True)
    if ev.event is not None:
        try:
            from obspy import Catalog
            Catalog(events=[ev.event]).write(os.path.join(folder, "event.xml"), format="QUAKEML")
        except Exception as exc:                                 # noqa: BLE001
            rep.warnings.append(f"event.xml not written: {exc}")

    inv_all = Inventory(networks=[], source="fdsn_fetch")
    xml_path = os.path.join(folder, "stations.xml")
    if os.path.exists(xml_path) and not opts.overwrite:
        try:
            from obspy import read_inventory
            inv_all = read_inventory(xml_path)
        except Exception:                                        # noqa: BLE001
            pass
    rows = list(rows)
    log: List[Dict[str, Any]] = []
    for i, r in enumerate(rows):
        if progress:
            progress(i / max(1, len(rows)), f"{r.code} ({i + 1}/{len(rows)})")
        c = (clients or {}).get(r.source) or make_client(r.source)
        w = _window_for(r, ev, opts.kind, opts.before_s, opts.after_s)
        reqs = _request(r, ev, w, opts.strong_motion_too)
        mdir = os.path.join(folder, "mseed")
        existing = [f for f in (os.listdir(mdir) if os.path.isdir(mdir) else [])
                    if f.startswith(f"{r.network}.{r.station}.")]
        if existing and not opts.overwrite:
            rep.skipped.append({"station": r.code, "reason": "already on disk"})
            log.append({"station": r.code, "status": "skipped (on disk)"})
            continue
        st = Stream()
        reason = ""
        for q in reqs:
            try:
                st += _get(c, q)
            except Exception as exc:                             # noqa: BLE001
                reason = _reason(exc)
        if len(st) == 0:
            rep.failed.append({"station": r.code, "reason": reason or "no data"})
            log.append({"station": r.code, "status": "failed", "reason": reason or "no data"})
            continue
        # metadata with responses, this station only
        inv = None
        try:
            loc_band = {(tr.stats.location, tr.stats.channel[:2]) for tr in st}
            chans = ",".join(sorted({f"{b}?" for _, b in loc_band}))
            inv = c.get_stations(network=r.network, station=r.station, channel=chans,
                                 level="response", starttime=ev.time - 60,
                                 endtime=ev.time + 3600)
            inv_all += inv
        except Exception as exc:                                 # noqa: BLE001
            rep.warnings.append(f"{r.code}: no response metadata ({_reason(exc)})")
        n_files = 0
        gaps = len(st.get_gaps()) > 0
        if opts.write_mseed:
            os.makedirs(mdir, exist_ok=True)
            for tid in sorted({tr.id for tr in st}):
                sub = st.select(id=tid)
                p = os.path.join(mdir, _safe(tid) + ".mseed")
                sub.write(p, format="MSEED")
                rep.bytes += os.path.getsize(p)
                n_files += 1
        if opts.write_sac:
            n_files += _write_sac(st, ev, r, inv, os.path.join(folder, "SAC"))
        vel_failed: Dict[str, str] = {}
        if opts.remove_response:
            if inv is None:
                vel_failed = {"*": "no response metadata"}
            else:
                vel, vel_failed = _remove_response(st, inv)
                if len(vel):
                    n_files += _write_sac(vel, ev, r, inv, os.path.join(folder, "SAC_vel"),
                                          units="ivel")
        rep.files += n_files
        entry = {"station": r.code, "channels": ",".join(sorted({tr.stats.channel for tr in st})),
                 "traces": len(st), "distance_km": round(r.distance_km, 1),
                 "azimuth": round(r.azimuth, 1), "gaps": gaps, "source": r.source}
        if vel_failed:
            entry["response"] = "failed: " + "; ".join(f"{k} {v}" for k, v in vel_failed.items())
        rep.downloaded.append(entry)
        log.append({**entry, "status": "downloaded"})
    if len(inv_all):
        try:
            inv_all.write(xml_path, format="STATIONXML")
        except Exception as exc:                                 # noqa: BLE001
            rep.warnings.append(f"stations.xml not written: {exc}")
    _write_log(folder, log, ev, opts)
    if progress:
        progress(1.0, f"{len(rep.downloaded)} downloaded, {len(rep.skipped)} skipped, "
                      f"{len(rep.failed)} failed")
    return rep


def _write_sac(st, ev: EventInfo, r: StationRow, inv, root: str, units: str = "") -> int:
    n = 0
    work = st.copy()
    try:
        work.merge(method=1)
    except Exception:                                            # noqa: BLE001
        pass
    segs = work.split() if any(np.ma.isMaskedArray(tr.data) for tr in work) else work
    seen: Dict[str, int] = {}
    for tr in segs:
        band = tr.stats.channel[:2]
        d = os.path.join(root, band)
        os.makedirs(d, exist_ok=True)
        k = seen.get(tr.id, 0) + 1
        seen[tr.id] = k
        suffix = "" if k == 1 else f"_seg{k}"
        s = _sac_trace(tr, ev, r, inv)
        if units:
            s.idep = units
        s.write(os.path.join(d, f"{_safe(tr.id)}.{ev.event_id}{suffix}.sac"))
        n += 1
    return n


def _write_log(folder: str, log: List[Dict[str, Any]], ev: EventInfo, opts: DownloadOptions) -> None:
    path = os.path.join(folder, "download_report.csv")
    old: List[Dict[str, Any]] = []
    if os.path.exists(path):
        with open(path, newline="") as fh:
            old = [r for r in csv.DictReader(fh)]
    done = {r["station"] for r in log}
    rows = [r for r in old if r.get("station") not in done] + log
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    info = {"event": ev.as_row(), "options": asdict(opts),
            "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "headers": "SAC: b=0 at first sample; o=origin; evla/evlo/evdp(km)/mag; "
                       "stla/stlo/stel; dist/az/baz/gcarc; t8/kt8=Ptheo, t9/kt9=Stheo "
                       "(iasp91); cmpaz/cmpinc from StationXML; SAC_vel has idep=IVEL (m/s)."}
    with open(os.path.join(folder, "download_info.json"), "w") as fh:
        json.dump(info, fh, indent=2, default=str)
