"""
Attach teleseismic event geometry to uploaded records.

miniSEED stores no event information, so a folder of event windows arrives without the
back-azimuth, distance and ray parameter that rotation and H-kappa need.  Rather than
asking the user to type them, each record is matched to the catalogue event whose
predicted P arrival falls inside the record, and the geometry is computed from the
station and event coordinates with TauP.

Pure functions; the catalogue query itself is done by the caller (UI or script), so this
module is testable without a network.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["EventCandidate", "events_from_catalog", "match_records_to_events"]

EventCandidate = Dict[str, Any]   # event_id, time (UTCDateTime), latitude, longitude, depth_km, magnitude


def events_from_catalog(catalog: Any) -> List[EventCandidate]:
    """ObsPy Catalog -> plain candidate dicts."""
    out: List[EventCandidate] = []
    for ev in catalog:
        o = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
        if o is None or o.latitude is None or o.longitude is None:
            continue
        m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        out.append({
            "event_id": o.time.strftime("%Y%m%dT%H%M%S"),
            "time": o.time, "latitude": float(o.latitude), "longitude": float(o.longitude),
            "depth_km": float(o.depth or 0.0) / 1000.0,
            "magnitude": float(m.mag) if m is not None and m.mag is not None else None,
            "mag_type": str(m.magnitude_type) if m is not None else None,
        })
    return out


def _p_arrival(model: Any, depth_km: float, dist_deg: float) -> Tuple[Optional[float], Optional[float]]:
    """(travel time s, ray parameter s/km) of first P, or (None, None)."""
    arr = model.get_travel_times(source_depth_in_km=max(depth_km, 0.0),
                                 distance_in_degree=dist_deg, phase_list=["P"])
    if not arr:
        return None, None
    a = arr[0]
    return float(a.time), float(a.ray_param_sec_degree) / 111.19492664455873


def _no_match_reason(in_time: Sequence[Tuple[float, Mapping[str, Any]]],
                     min_distance_deg: float, max_distance_deg: float) -> str:
    """Why a record has no usable event, from the events that fall in its time span."""
    if not in_time:
        return "no catalogue event above the minimum magnitude in the time span of this record"
    outside = [(d, ev) for d, ev in in_time
               if not (min_distance_deg <= d <= max_distance_deg)]
    if len(outside) == len(in_time):
        d, ev = max(outside, key=lambda x: x[1].get("magnitude") or 0.0)
        mag = ev.get("magnitude")
        m = f"M {mag:.1f} " if mag is not None else ""
        return (f"the event in this record ({m}{ev['event_id']}) is {d:.1f}° away; "
                f"receiver functions need {min_distance_deg:g}–{max_distance_deg:g}°")
    return "no catalogue event with a P arrival inside this record"


def match_records_to_events(
    entries: Sequence[Mapping[str, Any]],
    stations: Mapping[str, Tuple[float, float, float]],
    events: Sequence[EventCandidate],
    model_name: str = "iasp91",
    min_distance_deg: float = 25.0,
    max_distance_deg: float = 100.0,
    margin_s: float = 5.0,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Fill origin time, event id, distance, back-azimuth and ray parameter.

    Args:
        entries: draft manifest rows (``inspect_waveform_files``); each needs network,
            station, ``origin_time`` (which for miniSEED is the record START time) and
            ``npts``/``sampling_rate`` to know the record end.
        stations: ``{"NET.STA": (lat, lon, elevation_m)}``, e.g. from StationXML.
        events: catalogue candidates (:func:`events_from_catalog`).

    Returns:
        ``(rows, notes)``.  A record is matched to the largest event whose predicted P
        lies inside the record (with ``margin_s`` to spare at each end) and whose
        distance is within the teleseismic window.  Unmatched rows are returned
        unchanged with ``_match`` explaining why.
    """
    from obspy import UTCDateTime
    from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
    from obspy.taup import TauPyModel

    import bisect

    model = TauPyModel(model=model_name)
    out: List[Dict[str, Any]] = []
    notes: List[str] = []
    events = sorted(events, key=lambda e: float(e["time"].timestamp))
    times = [float(e["time"].timestamp) for e in events]
    for entry in entries:
        row = dict(entry)
        key = f"{str(row.get('network', '')).upper()}.{str(row.get('station', '')).upper()}"
        if key not in stations:
            row["_match"] = f"no coordinates for {key} (upload its StationXML)"
            out.append(row)
            continue
        slat, slon, selev = stations[key]
        try:
            start = UTCDateTime(str(row.get("_record_start") or row.get("origin_time")))
        except Exception:                                        # noqa: BLE001
            row["_match"] = "record start time unreadable"
            out.append(row)
            continue
        sr = float(row.get("sampling_rate") or 0.0)
        npts = int(row.get("npts") or 0)
        end = start + (npts / sr if sr > 0 and npts > 0 else 3600.0)

        best = None
        in_time = []
        lo = bisect.bisect_left(times, float(start.timestamp) - 1500.0)
        hi = bisect.bisect_right(times, float(end.timestamp))
        for ev in events[lo:hi]:
            t0 = ev["time"]
            if t0 > end or t0 < start - 1500.0:          # P takes < 25 min to 100 deg
                continue
            dist_m, az, baz = gps2dist_azimuth(ev["latitude"], ev["longitude"], slat, slon)
            dist_deg = kilometers2degrees(dist_m / 1000.0)
            in_time.append((dist_deg, ev))
            if not (min_distance_deg <= dist_deg <= max_distance_deg):
                continue
            tp, rayp = _p_arrival(model, ev["depth_km"], dist_deg)
            if tp is None:
                continue
            arrival = t0 + tp
            if not (start + margin_s <= arrival <= end - margin_s):
                continue
            mag = ev.get("magnitude") or 0.0
            if best is None or mag > best[0]:
                best = (mag, ev, dist_deg, baz, rayp, arrival)
        if best is None:
            row["_match"] = _no_match_reason(in_time, min_distance_deg, max_distance_deg)
            out.append(row)
            continue
        _, ev, dist_deg, baz, rayp, arrival = best
        row.update({
            "_record_start": str(start),
            "event_id": ev["event_id"], "origin_time": str(ev["time"]),
            "latitude": ev["latitude"], "longitude": ev["longitude"],
            "depth_km": round(ev["depth_km"], 2), "magnitude": ev.get("magnitude"),
            "mag_type": ev.get("mag_type"), "catalog": "matched",
            "distance_deg": round(dist_deg, 3), "baz": round(baz, 2),
            "rayp": round(rayp, 5),
            "station_latitude": slat, "station_longitude": slon, "elevation": selev,
            "_match": f"P predicted {arrival - start:.1f} s after record start",
        })
        out.append(row)
    n_ok = sum(1 for r in out if r.get("baz") is not None)
    notes.append(f"{n_ok} of {len(out)} record(s) matched to a catalogue event.")
    return out, notes
