"""
Waveform ingestion and instrument-response handling for the source-parameter module.

Pure computation: no Streamlit, no global state. Extracted from the Streamlit page so
that the response-removal and distance logic can be unit-tested and reused (the
Data Processing module and the test-suite both call these directly).

Units and conventions are documented per function; see README, "Source-Parameter
Methodology and Assumptions".
"""
from __future__ import annotations

import glob
import os
from typing import Any, List, Optional, Tuple

import numpy as np
from obspy import read
from obspy.core.inventory import Response
from obspy.core.inventory.response import InstrumentSensitivity, PolesZerosResponseStage

from .spectral import get_motion_config
from .util import print_with_callback

__all__ = [
    "FALLBACK_DIST_KM",
    "read_sac_pz",
    "build_response_from_paz",
    "parse_filename_intelligent",
    "extract_distance",
    "find_paz_file_smart",
    "load_corrected_traces",
]

# Fallback hypocentral distance (km) used only when SAC headers carry no distance.
# Emitting this is always accompanied by a warning: the resulting M0 is meaningless.
FALLBACK_DIST_KM: float = 10.0

def read_sac_pz(filepath: str) -> Tuple[List[complex], List[complex], Optional[float]]:
    """Parse SAC Pole-Zero (PAZ) file format."""
    poles = []
    zeros = []
    constant = None
    with open(filepath, 'r') as f:
        lines = f.readlines()

    current_section = None
    for line in lines:
        line = line.strip()
        if not line or line.startswith('*'):
            continue
        if line.startswith('ZEROS'):
            current_section = 'ZEROS'
            continue
        elif line.startswith('POLES'):
            current_section = 'POLES'
            continue
        elif line.startswith('CONSTANT'):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    constant = float(parts[1])
                except ValueError:
                    pass
            current_section = None
            continue

        if current_section in ('ZEROS', 'POLES'):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    val = complex(float(parts[0]), float(parts[1]))
                    if current_section == 'ZEROS':
                        zeros.append(val)
                    else:
                        poles.append(val)
                except ValueError:
                    pass
    return poles, zeros, constant


def build_response_from_paz(poles: List[complex], zeros: List[complex], sensitivity: float) -> Response:
    """Build ObsPy Response instance from poles, zeros, and sensitivity."""
    resp = Response()
    stage = PolesZerosResponseStage(
        stage_sequence_number=1,
        stage_gain=sensitivity,
        stage_gain_frequency=1.0,
        input_units="M/S",
        output_units="COUNTS",
        pz_transfer_function_type="LAPLACE (RADIANS/SECOND)",
        normalization_frequency=1.0,
        zeros=zeros,
        poles=poles
    )
    resp.response_stages.append(stage)
    resp.instrument_sensitivity = InstrumentSensitivity(
        value=sensitivity,
        frequency=1.0,
        input_units="M/S",
        output_units="COUNTS"
    )
    return resp


def parse_filename_intelligent(filename: str) -> Tuple[str, str, str]:
    """Parse network, station, and channel from SAC filename."""
    base = os.path.splitext(os.path.basename(filename))[0]
    parts = base.split('.')
    if len(parts) >= 3:
        return parts[0].upper(), parts[1].upper(), parts[2].upper()
    parts_under = base.split('_')
    if len(parts_under) >= 3:
        return parts_under[0].upper(), parts_under[1].upper(), parts_under[2].upper()
    return "XX", base[:6].upper(), "HHZ"


def extract_distance(tr, log_callback=None) -> float:
    """
    HYPOCENTRAL distance in km from SAC headers.

    The geometrical-spreading term R in M0 = 4*pi*rho*c^3*R*Omega0/(F*S) is the
    source-to-receiver (hypocentral) distance, not the epicentral distance.

    Distance resolution priority:
      1. Explicit SAC DIST (km), if present and > 0.
      2. Explicit SAC GCARC (deg) or USER0, if present and > 0 (converted via 111.19 km/deg).
      3. Calculated on-the-fly from (EVLA, EVLO) and (STLA, STLO) via WGS84 geodesics
         (gps2dist_azimuth). Automatically caches the calculated DIST, GCARC, AZ, BAZ into tr.stats.sac.
      4. Fallback to FALLBACK_DIST_KM (10.0 km) with a diagnostic warning if neither distance
         nor coordinates are present.
    """
    if hasattr(tr.stats, 'sac') and tr.stats.sac:
        epi_km = None
        for key in ['dist', 'gcarc', 'user0']:
            val = getattr(tr.stats.sac, key, None)
            if val is not None and not np.isnan(float(val)) and float(val) > 0 and abs(float(val) - (-12345.0)) > 1e-3:
                epi_km = float(val) * 111.19 if key == 'gcarc' else float(val)
                break

        # Fallback to computing from coordinates if DIST / GCARC missing
        if epi_km is None:
            stla = getattr(tr.stats.sac, 'stla', None)
            stlo = getattr(tr.stats.sac, 'stlo', None)
            evla = getattr(tr.stats.sac, 'evla', None)
            evlo = getattr(tr.stats.sac, 'evlo', None)

            def _valid_c(lat, lon):
                if lat is None or lon is None:
                    return False
                try:
                    flat, flon = float(lat), float(lon)
                    if np.isnan(flat) or np.isnan(flon) or np.isinf(flat) or np.isinf(flon):
                        return False
                    if abs(flat - (-12345.0)) < 1e-3 or abs(flon - (-12345.0)) < 1e-3:
                        return False
                    return (-90.0 <= flat <= 90.0) and (-180.0 <= flon <= 180.0) and not (flat == 0.0 and flon == 0.0)
                except (ValueError, TypeError):
                    return False

            if _valid_c(stla, stlo) and _valid_c(evla, evlo):
                from obspy.geodetics import gps2dist_azimuth, locations2degrees
                dist_m, az, baz = gps2dist_azimuth(float(evla), float(evlo), float(stla), float(stlo))
                epi_km = float(dist_m / 1000.0)
                gcarc_deg = float(locations2degrees(float(evla), float(evlo), float(stla), float(stlo)))
                tr.stats.sac['dist'] = epi_km
                tr.stats.sac['gcarc'] = gcarc_deg
                tr.stats.sac['az'] = float(az)
                tr.stats.sac['baz'] = float(baz)
                print_with_callback(
                    f"   ✓ Calculated epicentral distance: {epi_km:.2f} km (from EVLA/EVLO & STLA/STLO) for {getattr(tr.stats, 'station', '?')}",
                    log_callback
                )

        if epi_km is not None:
            depth_km = 0.0
            evdp = getattr(tr.stats.sac, 'evdp', None)
            if evdp is not None and not np.isnan(float(evdp)) and float(evdp) > 0 and abs(float(evdp) - (-12345.0)) > 1e-3:
                # SAC EVDP is metres in some writers, km in others; >1000 implies metres.
                depth_km = float(evdp) / 1000.0 if float(evdp) > 1000.0 else float(evdp)
            return float(np.hypot(epi_km, depth_km))

    print_with_callback(
        f"⚠️ No distance header (DIST/GCARC/USER0) and no valid coordinates (EVLA/EVLO & STLA/STLO) for {getattr(tr.stats, 'station', '?')}; "
        f"falling back to {FALLBACK_DIST_KM} km — M0 and Mw for this trace are NOT reliable.",
        log_callback
    )
    return FALLBACK_DIST_KM


def find_paz_file_smart(paz_dir: str, network: str, station: str, channel: str) -> Optional[str]:
    """Search for PAZ file matching station components."""
    if not paz_dir or not os.path.exists(paz_dir):
        return None
    paz_files = glob.glob(os.path.join(paz_dir, '*'))
    # Exact match
    for pf in paz_files:
        bn = os.path.basename(pf).upper()
        if station in bn and channel in bn:
            return pf
    # Station-only match
    for pf in paz_files:
        bn = os.path.basename(pf).upper()
        if station in bn:
            return pf
    return None


def load_corrected_traces(
    sac_dir: str,
    paz_dir: Optional[str] = None,
    f_min: float = 0.4,
    f_max: float = 40.0,
    motion_type: str = "Velocity",
    log_callback=None,
    already_deconvolved: bool = False,
    inventory=None
) -> Tuple[List[Tuple[Any, str, float]], List[Tuple[Any, str]]]:
    """
    Load SAC files and correct instrument response to specified motion type:
    - Displacement: output='DISP' (m)
    - Velocity: output='VEL' (m/s)
    - Acceleration: output='ACC' (m/s²)
    """
    traces = []
    raw_traces = []
    cfg = get_motion_config(motion_type)
    output_code = cfg["output_code"]

    if not os.path.exists(sac_dir):
        print_with_callback(f"❌ Waveform directory not found: {sac_dir}", log_callback)
        return traces, raw_traces

    sac_files = list(set(glob.glob(os.path.join(sac_dir, '*.SAC')) + glob.glob(os.path.join(sac_dir, '*.sac'))))
    if not sac_files:
        print_with_callback(f"❌ No SAC files found in {sac_dir}", log_callback)
        return traces, raw_traces

    print_with_callback(f"📂 Found {len(sac_files)} waveforms. Target motion: {motion_type} ({cfg['time_unit']})", log_callback)

    for sac_file in sac_files:
        try:
            fname_base = os.path.basename(sac_file)
            st_raw = read(sac_file)
            if len(st_raw) == 0:
                continue
            tr = st_raw[0]

            # Header metadata parsing
            network = None
            station = None
            channel = None
            if hasattr(tr.stats, 'sac') and tr.stats.sac:
                network = getattr(tr.stats.sac, 'knetwk', None)
                station = getattr(tr.stats.sac, 'kstnm', None)
                channel = getattr(tr.stats.sac, 'kcmpnm', None)

            if not station or not channel:
                p_net, p_sta, p_chan = parse_filename_intelligent(fname_base)
                network = network or p_net
                station = station or p_sta
                channel = channel or p_chan

            network = (network or tr.stats.network or 'XX').strip().upper()
            station = (station or tr.stats.station or 'STA').strip().upper()
            channel = (channel or tr.stats.channel or 'HHZ').strip().upper()

            fname = f"{network}.{station}.{channel} ({fname_base})"
            raw_tr_copy = tr.copy()
            dist = extract_distance(tr, log_callback)

            # A trace whose SAC IDEP header records ground motion (written by
            # Data Processing when it removes the response) is not corrected
            # a second time, whatever the page setting.
            _trace_corrected = False
            if hasattr(tr.stats, 'sac') and tr.stats.sac:
                _trace_corrected = tr.stats.sac.get('idep') in (6, 7, 8, "idisp", "ivel", "iacc")
            if _trace_corrected and not already_deconvolved:
                print_with_callback(f"   ℹ️ {fname}: SAC IDEP header records ground motion; "
                                    f"the instrument response is not removed again.", log_callback)

            # Response removal if needed
            tr_response = None
            if not already_deconvolved and not _trace_corrected:
                if inventory is not None:
                    try:
                        tr_response = inventory.get_response(tr.id, tr.stats.starttime)
                    except Exception:
                        try:
                            sub_inv = inventory.select(network=network, station=station, channel=channel)
                            for n in sub_inv:
                                for s in n:
                                    for c in s:
                                        if c.response:
                                            tr_response = c.response
                                            break
                        except Exception:
                            tr_response = None

                if tr_response is None and paz_dir:
                    paz_file = find_paz_file_smart(paz_dir, network, station, channel)
                    if paz_file:
                        poles, zeros, constant = read_sac_pz(paz_file)
                        if constant is not None:
                            tr_response = build_response_from_paz(poles, zeros, constant)

                if tr_response is None:
                    print_with_callback(f"⚠️ No Response for {fname} - skipping", log_callback)
                    continue

            # Signal preprocessing
            tr.detrend('linear')
            tr.detrend('demean')
            tr.taper(max_percentage=0.05, type='cosine')

            if not already_deconvolved and not _trace_corrected and tr_response is not None:
                tr.stats.response = tr_response
                tr.remove_response(
                    output=output_code,
                    pre_filt=[f_min * 0.25, f_min, f_max, f_max * 1.15],
                    water_level=60,
                    zero_mean=True,
                    taper=False
                )
                tr.stats.motion_domain = motion_type
                print_with_callback(f"   ✓ Deconvolved → {motion_type} ({cfg['time_unit']}) for {fname}", log_callback)
            else:
                # Already in ground motion.  The SAC IDEP header gives the units
                # (6 displacement, 7 velocity, 8 acceleration); without it the
                # traces are taken as velocity, as before.  Integrate or
                # differentiate to the requested motion.
                _order = {"DISP": 0, "VEL": 1, "ACC": 2}
                _idep = None
                if hasattr(tr.stats, 'sac') and tr.stats.sac:
                    _idep = {6: "DISP", 7: "VEL", 8: "ACC", "idisp": "DISP",
                             "ivel": "VEL", "iacc": "ACC"}.get(tr.stats.sac.get('idep'))
                _have = _idep or "VEL"
                _steps = _order[output_code] - _order[_have]
                for _ in range(abs(_steps)):
                    if _steps < 0:
                        tr.integrate()
                    else:
                        tr.differentiate()
                tr.stats.motion_domain = {"DISP": "Displacement", "VEL": "Velocity",
                                          "ACC": "Acceleration"}[output_code]
                print_with_callback(f"   ✓ Ground motion waveform ready: {motion_type} ({cfg['time_unit']}) for {fname}", log_callback)

            traces.append((tr, fname, dist))
            raw_traces.append((raw_tr_copy, fname))
        except Exception as e:
            print_with_callback(f"⚠️ Error processing {sac_file}: {e}", log_callback)

    return traces, raw_traces
