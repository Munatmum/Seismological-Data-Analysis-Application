"""
SAC Header Inspection, Geodetics & Metadata Enrichment Module

Provides:
- Detailed SAC header inspection across ObsPy streams with diagnostic status flags.
- Geodetic distance, great-circle arc, azimuth, and backazimuth calculation from station
  (STLA, STLO) and event (EVLA, EVLO) coordinates using WGS84 geodesics.
- Automated missing header enrichment (EVLA, EVLO, EVDP, STLA, STLO, DIST, GCARC, AZ, BAZ).
- Dynamic header synchronization for downstream modules (Earthquake Location & Source Parameters).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from obspy import Inventory, Stream, Trace, UTCDateTime
from obspy.geodetics import gps2dist_azimuth, locations2degrees

__all__ = [
    "is_valid_coord",
    "compute_sac_geodetics",
    "inspect_sac_headers",
    "enrich_sac_headers",
    "update_single_trace_headers",
    "format_sac_lh",
    "get_all_sac_headers_df",
]


def is_valid_coord(lat: Any, lon: Any) -> bool:
    """Check if latitude and longitude are valid numeric coordinates."""
    if lat is None or lon is None:
        return False
    try:
        f_lat = float(lat)
        f_lon = float(lon)
        # Check for NaN, infinity, or SAC undefined placeholder (-12345.0)
        if math.isnan(f_lat) or math.isnan(f_lon) or math.isinf(f_lat) or math.isinf(f_lon):
            return False
        if abs(f_lat - (-12345.0)) < 1e-3 or abs(f_lon - (-12345.0)) < 1e-3:
            return False
        # Valid latitude [-90, 90] and longitude [-180, 180]
        return (-90.0 <= f_lat <= 90.0) and (-180.0 <= f_lon <= 180.0) and not (f_lat == 0.0 and f_lon == 0.0)
    except (ValueError, TypeError):
        return False


def compute_sac_geodetics(trace: Trace, force_recompute: bool = False) -> Trace:
    """
    Check and compute epicentral distance and geodetic angles for a SAC trace.

    Logic:
      1. If `dist` is already in SAC header and > 0 and not force_recompute: keep it.
      2. If missing or force_recompute: check if valid (stla, stlo) and (evla, evlo) exist.
      3. If coordinates exist, compute:
         - dist (km) via WGS84 geodesic gps2dist_azimuth
         - gcarc (deg) via locations2degrees
         - az (deg, event-to-station azimuth)
         - baz (deg, station-to-event backazimuth)
      4. Write these computed values directly into trace.stats.sac.
    """
    if not hasattr(trace.stats, "sac") or trace.stats.sac is None:
        trace.stats.sac = {}

    sac = trace.stats.sac

    # Step 1: Check existing DIST
    dist_val = sac.get("dist")
    has_valid_dist = (
        dist_val is not None
        and not math.isnan(float(dist_val))
        and float(dist_val) > 0.0
        and abs(float(dist_val) - (-12345.0)) > 1e-3
    )

    if has_valid_dist and not force_recompute:
        # Distance already valid; ensure GCARC / AZ / BAZ are filled if coordinates exist
        stla = sac.get("stla")
        stlo = sac.get("stlo")
        evla = sac.get("evla")
        evlo = sac.get("evlo")
        if is_valid_coord(stla, stlo) and is_valid_coord(evla, evlo):
            if "gcarc" not in sac or sac.get("gcarc") is None or float(sac.get("gcarc", 0.0)) <= 0.0:
                sac["gcarc"] = float(locations2degrees(float(evla), float(evlo), float(stla), float(stlo)))
            if "az" not in sac or "baz" not in sac:
                _, az, baz = gps2dist_azimuth(float(evla), float(evlo), float(stla), float(stlo))
                sac["az"] = float(az)
                sac["baz"] = float(baz)
        return trace

    # Step 2: Distance missing or forced recomputation -> check coordinates
    stla = sac.get("stla")
    stlo = sac.get("stlo")
    evla = sac.get("evla")
    evlo = sac.get("evlo")

    if is_valid_coord(stla, stlo) and is_valid_coord(evla, evlo):
        f_stla, f_stlo = float(stla), float(stlo)
        f_evla, f_evlo = float(evla), float(evlo)

        dist_m, az, baz = gps2dist_azimuth(f_evla, f_evlo, f_stla, f_stlo)
        gcarc_deg = locations2degrees(f_evla, f_evlo, f_stla, f_stlo)

        sac["dist"] = float(dist_m / 1000.0)
        sac["gcarc"] = float(gcarc_deg)
        sac["az"] = float(az)
        sac["baz"] = float(baz)
    elif sac.get("gcarc") is not None and float(sac.get("gcarc", 0.0)) > 0.0:
        # Fallback to converting GCARC to km if GCARC is present
        gcarc_val = float(sac["gcarc"])
        if abs(gcarc_val - (-12345.0)) > 1e-3:
            sac["dist"] = float(gcarc_val * 111.19)

    return trace


def inspect_sac_headers(stream: Stream) -> pd.DataFrame:
    """
    Extract and summarize SAC headers across all traces in a Stream into a DataFrame.
    Identifies missing values and flags readiness for source parameters & location.
    """
    rows = []

    for i, tr in enumerate(stream):
        stats = tr.stats
        sac = getattr(stats, "sac", {}) or {}

        # Basic ID
        net = sac.get("knetwk", stats.network or "XX")
        sta = sac.get("kstnm", stats.station or "STA")
        loc = sac.get("khole", stats.location or "--")
        cha = sac.get("kcmpnm", stats.channel or "CHA")

        # Timing
        b_val = sac.get("b", 0.0)
        e_val = sac.get("e", stats.delta * (stats.npts - 1) if stats.npts else None)
        delta_val = sac.get("delta", stats.delta)
        npts_val = sac.get("npts", stats.npts)
        o_val = sac.get("o", None)

        # Station coordinates
        stla = sac.get("stla")
        stlo = sac.get("stlo")
        stel = sac.get("stel")
        stdp = sac.get("stdp")

        # Event coordinates
        evla = sac.get("evla")
        evlo = sac.get("evlo")
        evdp = sac.get("evdp")
        mag = sac.get("mag")

        # Distance & Angles
        dist = sac.get("dist")
        gcarc = sac.get("gcarc")
        az = sac.get("az")
        baz = sac.get("baz")

        # Arrival picks
        a_val = sac.get("a")
        ka_val = sac.get("ka", "P" if a_val is not None else "")
        t0_val = sac.get("t0")
        kt0_val = sac.get("kt0", "S" if t0_val is not None else "")
        f_val = sac.get("f")

        # Clean null / placeholder checks
        def _fmt_float(val, precision=3):
            if val is None or val == -12345.0 or (isinstance(val, float) and math.isnan(val)):
                return None
            return round(float(val), precision)

        has_sta_coord = is_valid_coord(stla, stlo)
        has_ev_coord = is_valid_coord(evla, evlo)
        has_depth = evdp is not None and not math.isnan(float(evdp)) and abs(float(evdp) - (-12345.0)) > 1e-3
        has_dist = dist is not None and not math.isnan(float(dist)) and float(dist) > 0.0 and abs(float(dist) - (-12345.0)) > 1e-3
        has_picks = (a_val is not None and a_val != -12345.0) or (t0_val is not None and t0_val != -12345.0)

        # Diagnostic Status
        if not hasattr(stats, "sac") or not stats.sac:
            status = "⚠️ No SAC Header (Raw Trace)"
        else:
            issues = []
            if not has_dist:
                if has_sta_coord and has_ev_coord:
                    issues.append("Computeable (Coords Present)")
                else:
                    issues.append("Missing DIST")
            if not has_sta_coord:
                issues.append("Missing STLA/STLO")
            if not has_ev_coord:
                issues.append("Missing EVLA/EVLO")
            if not has_depth:
                issues.append("Missing EVDP")
            if not has_picks:
                issues.append("No Phase Picks (A/T0)")

            status = "✅ Complete" if not issues else "⚠️ " + " · ".join(issues)

        rows.append({
            "Index": i + 1,
            "Trace ID": tr.id,
            "Net": str(net).strip(),
            "Station": str(sta).strip(),
            "Channel": str(cha).strip(),
            "STLA": _fmt_float(stla, 4),
            "STLO": _fmt_float(stlo, 4),
            "STEL (m)": _fmt_float(stel, 1),
            "EVLA": _fmt_float(evla, 4),
            "EVLO": _fmt_float(evlo, 4),
            "EVDP (km/m)": _fmt_float(evdp, 2),
            "DIST (km)": _fmt_float(dist, 2),
            "GCARC (°)": _fmt_float(gcarc, 3),
            "AZ (°)": _fmt_float(az, 1),
            "BAZ (°)": _fmt_float(baz, 1),
            "MAG": _fmt_float(mag, 2),
            "P-Pick (A)": _fmt_float(a_val, 3),
            "S-Pick (T0)": _fmt_float(t0_val, 3),
            "Coda (F)": _fmt_float(f_val, 3),
            "Status": status,
        })

    return pd.DataFrame(rows)


def enrich_sac_headers(
    stream: Stream,
    event_info: Optional[Dict[str, Any]] = None,
    inventory: Optional[Inventory] = None,
    station_coords_dict: Optional[Dict[str, Dict[str, float]]] = None,
    force_recompute_dist: bool = False,
) -> Tuple[Stream, Dict[str, Any]]:
    """
    Enrich an ObsPy Stream with missing SAC headers and resolve distance.

    Args:
        stream: ObsPy Stream to update.
        event_info: Dict containing any of:
            'latitude' / 'evla': Event latitude
            'longitude' / 'evlo': Event longitude
            'depth' / 'evdp': Event depth (in km or m)
            'magnitude' / 'mag': Event magnitude
            'origin_time' / 'ot': Origin time (UTCDateTime or ISO string)
        inventory: Optional ObsPy Inventory to populate STLA, STLO, STEL, STDP, CMPAZ, CMPINC.
        station_coords_dict: Optional direct dict: {'STA': {'latitude': ..., 'longitude': ..., 'elevation': ...}}
        force_recompute_dist: If True, recalculates DIST even if one exists.

    Returns:
        (updated_stream, summary_report)
    """
    updated_stream = stream.copy()
    count_updated_dist = 0
    count_updated_ev = 0
    count_updated_sta = 0

    for tr in updated_stream:
        if not hasattr(tr.stats, "sac") or tr.stats.sac is None:
            tr.stats.sac = {}

        sac = tr.stats.sac
        stats = tr.stats

        # Basic timing defaults if missing
        if "delta" not in sac or sac["delta"] is None:
            sac["delta"] = float(stats.delta)
        if "b" not in sac or sac["b"] is None:
            sac["b"] = 0.0
        if "e" not in sac or sac["e"] is None:
            sac["e"] = float(stats.delta * (stats.npts - 1)) if stats.npts else 0.0
        if "npts" not in sac or sac["npts"] is None:
            sac["npts"] = int(stats.npts)
        if "iftype" not in sac or sac["iftype"] is None:
            sac["iftype"] = 1

        sac["kstnm"] = str(stats.station or "STA")[:8]
        sac["knetwk"] = str(stats.network or "XX")[:8]
        sac["kcmpnm"] = str(stats.channel or "CHA")[:8]
        sac["khole"] = str(stats.location or "")[:8]

        # 1. Attach Station Metadata from Inventory if available
        sta_code = stats.station.upper()
        if inventory is not None:
            try:
                coords = inventory.get_coordinates(
                    f"{stats.network}.{stats.station}.{stats.location}.{stats.channel}",
                    datetime=stats.starttime,
                )
                sac["stla"] = float(coords["latitude"])
                sac["stlo"] = float(coords["longitude"])
                sac["stel"] = float(coords.get("elevation", 0.0))
                sac["stdp"] = float(coords.get("local_depth", 0.0))
                count_updated_sta += 1
            except Exception:
                for net in inventory:
                    if net.code.upper() == stats.network.upper():
                        for sta in net:
                            if sta.code.upper() == sta_code:
                                sac["stla"] = float(sta.latitude)
                                sac["stlo"] = float(sta.longitude)
                                sac["stel"] = float(sta.elevation or 0.0)
                                count_updated_sta += 1
                                break

        # 2. Attach Station Metadata from direct dict if supplied
        elif station_coords_dict and sta_code in station_coords_dict:
            smeta = station_coords_dict[sta_code]
            if "latitude" in smeta or "lat" in smeta or "stla" in smeta:
                sac["stla"] = float(smeta.get("latitude", smeta.get("lat", smeta.get("stla", 0.0))))
            if "longitude" in smeta or "lon" in smeta or "stlo" in smeta:
                sac["stlo"] = float(smeta.get("longitude", smeta.get("lon", smeta.get("stlo", 0.0))))
            if "elevation" in smeta or "elev" in smeta or "stel" in smeta:
                sac["stel"] = float(smeta.get("elevation", smeta.get("elev", smeta.get("stel", 0.0))))
            count_updated_sta += 1

        # 3. Attach Event Information if supplied
        if event_info:
            ev_lat = event_info.get("latitude", event_info.get("evla"))
            ev_lon = event_info.get("longitude", event_info.get("evlo"))
            ev_depth = event_info.get("depth_km", event_info.get("depth", event_info.get("evdp")))
            ev_mag = event_info.get("magnitude", event_info.get("mag"))
            ev_ot = event_info.get("origin_time", event_info.get("o"))

            if ev_lat is not None:
                sac["evla"] = float(ev_lat)
            if ev_lon is not None:
                sac["evlo"] = float(ev_lon)
            if ev_depth is not None:
                sac["evdp"] = float(ev_depth)
            if ev_mag is not None:
                sac["mag"] = float(ev_mag)
            if ev_ot is not None:
                try:
                    ot_dt = UTCDateTime(ev_ot)
                    sac["o"] = float(ot_dt - stats.starttime)
                except Exception:
                    pass
            count_updated_ev += 1

        # 4. Compute Geodetic Distance & Azimuths
        prior_dist = sac.get("dist")
        compute_sac_geodetics(tr, force_recompute=force_recompute_dist)
        new_dist = sac.get("dist")

        if new_dist is not None and (prior_dist is None or abs(float(new_dist) - float(prior_dist or 0.0)) > 1e-4):
            count_updated_dist += 1

    summary = {
        "total_traces": len(updated_stream),
        "station_coords_updated": count_updated_sta,
        "event_coords_updated": count_updated_ev,
        "hypocenter_enriched": count_updated_ev,
        "distance_calculated": count_updated_dist,
        "dist_computed": count_updated_dist,
    }

    return updated_stream, summary


def update_single_trace_headers(trace: Trace, header_dict: Dict[str, Any]) -> Trace:
    """Manually apply a dictionary of header keys and values to a trace."""
    if not hasattr(trace.stats, "sac") or trace.stats.sac is None:
        trace.stats.sac = {}

    sac = trace.stats.sac
    for k, v in header_dict.items():
        if v is None or v == "":
            sac.pop(k, None)
        else:
            try:
                # Try float for numerical headers
                if k in ["stla", "stlo", "stel", "stdp", "evla", "evlo", "evdp", "dist", "gcarc", "az", "baz", "mag", "b", "e", "o", "a", "t0", "f"]:
                    sac[k] = float(v)
                elif k in ["npts", "iftype"]:
                    sac[k] = int(v)
                else:
                    sac[k] = str(v)
            except (ValueError, TypeError):
                sac[k] = v

    # Always re-check geodetics after manual edits
    compute_sac_geodetics(trace, force_recompute=False)
    return trace


def format_sac_lh(trace: Trace, file_index: int = 1, file_name: Optional[str] = None) -> str:
    """
    Format and dump all SAC headers of a trace matching authentic SAC 'lh' (list header) output.
    """
    stats = trace.stats
    sac = getattr(stats, "sac", {}) or {}
    fname = file_name or getattr(stats, "_sac_filename", None) or f"{stats.network or 'XX'}.{stats.station or 'STA'}.{stats.location or '--'}.{stats.channel or 'CHA'}.sac"

    # Compute data extrema if not in header
    depmin = sac.get("depmin")
    depmax = sac.get("depmax")
    depmen = sac.get("depmen")
    if (depmin is None or depmax is None or depmen is None) and trace.data is not None and len(trace.data) > 0:
        try:
            depmin = float(np.min(trace.data)) if depmin is None else float(depmin)
            depmax = float(np.max(trace.data)) if depmax is None else float(depmax)
            depmen = float(np.mean(trace.data)) if depmen is None else float(depmen)
        except Exception:
            pass

    st = stats.starttime
    kzdate_str = f"{st.strftime('%b').upper()} {st.day:02d} ({st.julday:03d}), {st.year}" if st else "JAN 01 (001), 2000"
    kztime_str = f"{st.hour:02d}:{st.minute:02d}:{st.second:02d}.{int(st.microsecond / 1000):03d}" if st else "00:00:00.000"

    lines = []
    lines.append(f"FILE: {fname} - {file_index}")
    lines.append("---------------------------------------------")

    def _fmt_exp(val: Any) -> str:
        if val is None:
            return "-1.234500e+04"
        try:
            return f"{float(val):.6e}"
        except Exception:
            return str(val)

    def _fmt_flt(val: Any, dec: int = 4) -> str:
        if val is None:
            return "-12345.0"
        try:
            return f"{float(val):.{dec}f}"
        except Exception:
            return str(val)

    def _val_defined(k: str) -> bool:
        if k not in sac or sac[k] is None:
            return False
        v = sac[k]
        if isinstance(v, (int, float)):
            if math.isnan(v) or abs(float(v) - (-12345.0)) < 1e-3:
                return False
        if isinstance(v, str):
            if v.strip() in ["-12345", "-12345   -12345", ""]:
                return False
        return True

    # 1. Fundamental time-series properties
    npts_val = sac.get("npts", stats.npts)
    b_val = sac.get("b", 0.0)
    e_val = sac.get("e", stats.delta * (stats.npts - 1) if stats.npts else 0.0)
    delta_val = sac.get("delta", stats.delta)
    iftype_code = sac.get("iftype", 1)
    iftype_str = "TIME SERIES FILE" if iftype_code == 1 else ("SPECTRAL FILE" if iftype_code in [2, 3] else str(iftype_code))
    leven_val = "TRUE" if sac.get("leven", 1) in [1, True] else "FALSE"

    lines.append(f"      NPTS = {npts_val}")
    lines.append(f"         B = {_fmt_exp(b_val)}")
    lines.append(f"         E = {_fmt_exp(e_val)}")
    lines.append(f"    IFTYPE = {iftype_str}")
    lines.append(f"     LEVEN = {leven_val}")
    lines.append(f"     DELTA = {_fmt_exp(delta_val)}")
    if depmin is not None:
        lines.append(f"    DEPMIN = {_fmt_exp(depmin)}")
    if depmax is not None:
        lines.append(f"    DEPMAX = {_fmt_exp(depmax)}")
    if depmen is not None:
        lines.append(f"    DEPMEN = {_fmt_exp(depmen)}")

    # 2. Pick Markers (AMARKER, T0MARKER, etc.)
    if _val_defined("a"):
        ka = str(sac.get("ka", "P")).strip() or "P"
        a_str = f"{float(sac['a']):.1f}" if abs(float(sac['a']) * 10 - round(float(sac['a']) * 10)) < 1e-4 else f"{float(sac['a']):.3f}"
        lines.append(f"   AMARKER = {a_str}          ({ka})")
    if _val_defined("t0"):
        kt0 = str(sac.get("kt0", "S")).strip() or "S"
        t0_str = f"{float(sac['t0']):.1f}" if abs(float(sac['t0']) * 10 - round(float(sac['t0']) * 10)) < 1e-4 else f"{float(sac['t0']):.3f}"
        lines.append(f"  T0MARKER = {t0_str}          ({kt0})")
    for i in range(1, 10):
        tk = f"t{i}"
        ktk = f"kt{i}"
        if _val_defined(tk):
            kti = str(sac.get(ktk, f"T{i}")).strip() or f"T{i}"
            ti_str = f"{float(sac[tk]):.1f}" if abs(float(sac[tk]) * 10 - round(float(sac[tk]) * 10)) < 1e-4 else f"{float(sac[tk]):.3f}"
            lines.append(f"  T{i}MARKER = {ti_str}          ({kti})")
    if _val_defined("f"):
        kf = str(sac.get("kf", "F")).strip() or "F"
        f_str = f"{float(sac['f']):.1f}" if abs(float(sac['f']) * 10 - round(float(sac['f']) * 10)) < 1e-4 else f"{float(sac['f']):.3f}"
        lines.append(f"   FMARKER = {f_str}          ({kf})")

    # 3. Date & Time
    lines.append(f"    KZDATE = {kzdate_str}")
    lines.append(f"    KZTIME = {kztime_str}")

    # 4. Identification
    lines.append(f"     KSTNM = {sac.get('kstnm', stats.station or 'STA')}")
    kevnm = sac.get("kevnm", "-12345   -12345")
    lines.append(f"     KEVNM = {kevnm}")
    lines.append(f"     KHOLE = {sac.get('khole', stats.location or '')}")
    lines.append(f"    LOVROK = {'TRUE' if sac.get('lovrok', 1) in [1, True] else 'FALSE'}")
    lines.append(f"     NVHDR = {sac.get('nvhdr', 6)}")
    lines.append(f"    LPSPOL = {'TRUE' if sac.get('lpspol', 0) in [1, True] else 'FALSE'}")
    lines.append(f"    LCALDA = {'TRUE' if sac.get('lcalda', 1) in [1, True] else 'FALSE'}")
    lines.append(f"    KCMPNM = {sac.get('kcmpnm', stats.channel or 'CHA')}")
    lines.append(f"    KNETWK = {sac.get('knetwk', stats.network or 'XX')}")

    # 5. Station & Event Coordinates
    if _val_defined("stla"):
        lines.append(f"      STLA = {_fmt_flt(sac['stla'], 5)}")
    if _val_defined("stlo"):
        lines.append(f"      STLO = {_fmt_flt(sac['stlo'], 5)}")
    if _val_defined("stel"):
        lines.append(f"      STEL = {_fmt_flt(sac['stel'], 1)}")
    if _val_defined("stdp"):
        lines.append(f"      STDP = {_fmt_flt(sac['stdp'], 1)}")
    if _val_defined("evla"):
        lines.append(f"      EVLA = {_fmt_flt(sac['evla'], 5)}")
    if _val_defined("evlo"):
        lines.append(f"      EVLO = {_fmt_flt(sac['evlo'], 5)}")
    if _val_defined("evdp"):
        lines.append(f"      EVDP = {_fmt_flt(sac['evdp'], 2)}")
    if _val_defined("mag"):
        lines.append(f"       MAG = {_fmt_flt(sac['mag'], 2)}")

    # 6. Geodetics
    if _val_defined("dist"):
        lines.append(f"      DIST = {_fmt_flt(sac['dist'], 2)}")
    if _val_defined("gcarc"):
        lines.append(f"     GCARC = {_fmt_flt(sac['gcarc'], 3)}")
    if _val_defined("az"):
        lines.append(f"        AZ = {_fmt_flt(sac['az'], 1)}")
    if _val_defined("baz"):
        lines.append(f"       BAZ = {_fmt_flt(sac['baz'], 1)}")
    if _val_defined("o"):
        lines.append(f"         O = {_fmt_flt(sac['o'], 3)}")

    # 7. Channel orientation
    if _val_defined("cmpaz"):
        lines.append(f"     CMPAZ = {_fmt_flt(sac['cmpaz'], 1)}")
    if _val_defined("cmpinc"):
        lines.append(f"    CMPINC = {_fmt_flt(sac['cmpinc'], 1)}")

    # 8. User defined fields if any exist
    for u in range(10):
        uk = f"user{u}"
        if _val_defined(uk):
            kuk = sac.get(f"kuser{u}", "")
            lbl = f"          ({kuk.strip()})" if kuk else ""
            lines.append(f"     USER{u} = {_fmt_flt(sac[uk], 4):<14}{lbl}")

    return "\n".join(lines)


def get_all_sac_headers_df(stream: Stream) -> pd.DataFrame:
    """
    Extract and compile a comprehensive table of all written SAC header fields
    across all traces in an ObsPy Stream.
    """
    records = []

    def _val_or_dash(val: Any, dec: Optional[int] = None) -> Any:
        if val is None:
            return "-"
        try:
            f = float(val)
            if math.isnan(f) or abs(f - (-12345.0)) < 1e-3:
                return "-"
            if dec is not None:
                return round(f, dec)
            return f
        except Exception:
            s = str(val).strip()
            return "-" if s in ["-12345", "-12345   -12345", ""] else s

    for i, tr in enumerate(stream):
        stats = tr.stats
        sac = getattr(stats, "sac", {}) or {}

        depmin = sac.get("depmin")
        depmax = sac.get("depmax")
        depmen = sac.get("depmen")
        if (depmin is None or depmax is None or depmen is None) and tr.data is not None and len(tr.data) > 0:
            try:
                depmin = float(np.min(tr.data)) if depmin is None else depmin
                depmax = float(np.max(tr.data)) if depmax is None else depmax
                depmen = float(np.mean(tr.data)) if depmen is None else depmen
            except Exception:
                pass

        st = stats.starttime
        kzdate_str = f"{st.strftime('%b').upper()} {st.day:02d} ({st.julday:03d}), {st.year}" if st else "-"
        kztime_str = f"{st.hour:02d}:{st.minute:02d}:{st.second:02d}.{int(st.microsecond / 1000):03d}" if st else "-"

        records.append({
            "Index": i + 1,
            "Trace ID": tr.id,
            "Net": str(sac.get("knetwk", stats.network or "XX")).strip(),
            "Station": str(sac.get("kstnm", stats.station or "STA")).strip(),
            "Location": str(sac.get("khole", stats.location or "--")).strip() or "--",
            "Channel": str(sac.get("kcmpnm", stats.channel or "CHA")).strip(),
            "NPTS": int(sac.get("npts", stats.npts)),
            "DELTA (s)": round(float(sac.get("delta", stats.delta)), 4),
            "B (s)": _val_or_dash(sac.get("b", 0.0), 3),
            "E (s)": _val_or_dash(sac.get("e", stats.delta * (stats.npts - 1) if stats.npts else None), 3),
            "DEPMIN": _val_or_dash(depmin, 2),
            "DEPMAX": _val_or_dash(depmax, 2),
            "DEPMEN": _val_or_dash(depmen, 2),
            "KZDATE": kzdate_str,
            "KZTIME": kztime_str,
            "STLA": _val_or_dash(sac.get("stla"), 4),
            "STLO": _val_or_dash(sac.get("stlo"), 4),
            "STEL (m)": _val_or_dash(sac.get("stel"), 1),
            "STDP (m)": _val_or_dash(sac.get("stdp"), 1),
            "EVLA": _val_or_dash(sac.get("evla"), 4),
            "EVLO": _val_or_dash(sac.get("evlo"), 4),
            "EVDP (km)": _val_or_dash(sac.get("evdp"), 2),
            "MAG": _val_or_dash(sac.get("mag"), 2),
            "DIST (km)": _val_or_dash(sac.get("dist"), 2),
            "GCARC (°)": _val_or_dash(sac.get("gcarc"), 3),
            "AZ (°)": _val_or_dash(sac.get("az"), 1),
            "BAZ (°)": _val_or_dash(sac.get("baz"), 1),
            "AMARKER (P)": _val_or_dash(sac.get("a"), 3),
            "KA (P label)": _val_or_dash(sac.get("ka")),
            "T0MARKER (S)": _val_or_dash(sac.get("t0"), 3),
            "KT0 (S label)": _val_or_dash(sac.get("kt0")),
            "T1MARKER": _val_or_dash(sac.get("t1"), 3),
            "KT1": _val_or_dash(sac.get("kt1")),
            "FMARKER (Coda)": _val_or_dash(sac.get("f"), 3),
            "O (Origin)": _val_or_dash(sac.get("o"), 3),
            "CMPAZ": _val_or_dash(sac.get("cmpaz"), 1),
            "CMPINC": _val_or_dash(sac.get("cmpinc"), 1),
            "LOVROK": "TRUE" if sac.get("lovrok", 1) in [1, True] else "FALSE",
            "NVHDR": sac.get("nvhdr", 6),
            "LEVEN": "TRUE" if sac.get("leven", 1) in [1, True] else "FALSE",
            "LPSPOL": "TRUE" if sac.get("lpspol", 0) in [1, True] else "FALSE",
            "LCALDA": "TRUE" if sac.get("lcalda", 1) in [1, True] else "FALSE",
        })

    return pd.DataFrame(records)

