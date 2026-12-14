"""
Waveform Format Converter Module
Supports bidirectional conversion between MiniSEED, SAC, GSE2, ASCII, and other formats.
Populates standard SAC headers from station metadata/inventory.
"""
import os
import glob
from typing import List, Dict, Optional, Union, Tuple, Callable
import numpy as np
import obspy
from obspy import Stream, Trace, Inventory, UTCDateTime

def attach_sac_headers_from_inventory(
    trace: Trace,
    inventory: Optional[Inventory] = None,
    station_meta: Optional[Dict] = None,
    event_info: Optional[Dict] = None
) -> Trace:
    """
    Populate trace.stats.sac dictionary from inventory or station metadata.
    
    Args:
        trace: ObsPy Trace object.
        inventory: ObsPy Inventory object.
        station_meta: Optional dict with 'Lat', 'Lon', 'Elev', 'Depth', etc.
        event_info: Optional dict with 'latitude', 'longitude', 'depth', 'magnitude', 'origin_time'.
        
    Returns:
        Trace with updated trace.stats.sac headers.
    """
    if not hasattr(trace.stats, 'sac') or trace.stats.sac is None:
        trace.stats.sac = {}

    stats = trace.stats
    sac = trace.stats.sac

    # Basic timing headers
    sac['delta'] = float(stats.delta)
    sac['b'] = 0.0
    sac['e'] = float(stats.delta * (stats.npts - 1))
    sac['npts'] = int(stats.npts)
    sac['iftype'] = 1  # Time series file

    # Station & Channel identification strings
    sac['kstnm'] = str(stats.station)[:8]
    sac['knetwk'] = str(stats.network)[:8]
    sac['kcmpnm'] = str(stats.channel)[:8]
    if hasattr(stats, 'location') and stats.location:
        sac['khole'] = str(stats.location)[:8]
    else:
        sac['khole'] = ""

    # Look up station coordinates in Inventory
    if inventory is not None:
        try:
            coords = inventory.get_coordinates(
                f"{stats.network}.{stats.station}.{stats.location}.{stats.channel}",
                datetime=stats.starttime
            )
            sac['stla'] = float(coords['latitude'])
            sac['stlo'] = float(coords['longitude'])
            sac['stel'] = float(coords.get('elevation', 0.0))
            sac['stdp'] = float(coords.get('local_depth', 0.0))
        except Exception:
            # Fallback: search station directly
            for net in inventory:
                if net.code == stats.network:
                    for sta in net:
                        if sta.code == stats.station:
                            sac['stla'] = float(sta.latitude)
                            sac['stlo'] = float(sta.longitude)
                            sac['stel'] = float(sta.elevation or 0.0)
                            break

        # Look up channel azimuth & dip
        try:
            for net in inventory:
                if net.code == stats.network:
                    for sta in net:
                        if sta.code == stats.station:
                            for cha in sta:
                                if cha.code == stats.channel:
                                    sac['cmpaz'] = float(cha.azimuth) if cha.azimuth is not None else 0.0
                                    # In SAC: cmpinc is incident angle from vertical (0=up, 90=horiz, 180=down)
                                    # In SEED: dip is -90=down, 0=horiz, 90=up. ObsPy converts dip to cmpinc = 90 - dip
                                    if cha.dip is not None:
                                        sac['cmpinc'] = float(90.0 - cha.dip)
                                    break
        except Exception:
            pass

    # Direct station metadata fallback
    elif station_meta:
        if 'Lat' in station_meta or 'latitude' in station_meta:
            sac['stla'] = float(station_meta.get('Lat', station_meta.get('latitude', 0.0)))
        if 'Lon' in station_meta or 'longitude' in station_meta:
            sac['stlo'] = float(station_meta.get('Lon', station_meta.get('longitude', 0.0)))
        if 'Elev' in station_meta or 'elevation' in station_meta:
            sac['stel'] = float(station_meta.get('Elev', station_meta.get('elevation', 0.0)))

    # Event info headers if supplied
    if event_info:
        if 'latitude' in event_info or 'evla' in event_info:
            sac['evla'] = float(event_info.get('latitude', event_info.get('evla', 0.0)))
        if 'longitude' in event_info or 'evlo' in event_info:
            sac['evlo'] = float(event_info.get('longitude', event_info.get('evlo', 0.0)))
        if 'depth' in event_info or 'evdp' in event_info:
            sac['evdp'] = float(event_info.get('depth', event_info.get('evdp', 0.0)))
        if 'magnitude' in event_info or 'mag' in event_info:
            sac['mag'] = float(event_info.get('magnitude', event_info.get('mag', 0.0)))
        if 'origin_time' in event_info:
            ot = UTCDateTime(event_info['origin_time'])
            sac['o'] = float(ot - stats.starttime)

    # Compute missing geodetics (dist, gcarc, az, baz) if coordinates exist
    from .sac_header import compute_sac_geodetics
    compute_sac_geodetics(trace, force_recompute=False)

    return trace

def write_sac_files(
    stream: Stream,
    output_dir: str,
    inventory: Optional[Inventory] = None,
    filename_template: str = "{net}.{sta}.{loc}.{cha}.{starttime}.sac",
    subfolder_by: Optional[str] = None
) -> List[str]:
    """
    Export each trace in an ObsPy Stream as a standard binary SAC file.
    
    Args:
        stream: ObsPy Stream.
        output_dir: Destination folder.
        inventory: Optional StationXML inventory to populate SAC STLA/STLO headers.
        filename_template: Naming template using placeholders like {net}, {sta}, {loc}, {cha}, {starttime}.
        subfolder_by: None, 'station', 'event', or 'sds'.
        
    Returns:
        List of generated file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    generated_files = []

    for tr in stream:
        tr_copy = tr.copy()
        attach_sac_headers_from_inventory(tr_copy, inventory=inventory)

        net = tr_copy.stats.network or "XX"
        sta = tr_copy.stats.station or "STA"
        loc = tr_copy.stats.location if tr_copy.stats.location else "--"
        cha = tr_copy.stats.channel or "CHA"
        st_time = tr_copy.stats.starttime
        t_str = st_time.strftime("%Y.%j.%H%M%S")
        year = str(st_time.year)
        julday = f"{st_time.julday:03d}"

        # Handle formatting
        filename = filename_template.format(
            net=net,
            sta=sta,
            loc=loc,
            cha=cha,
            starttime=t_str,
            year=year,
            julday=julday
        )

        # Handle subfolders
        if subfolder_by == 'station':
            target_sub = os.path.join(output_dir, f"{net}.{sta}")
        elif subfolder_by == 'sds':
            target_sub = os.path.join(output_dir, year, net, sta, f"{cha}.D")
        elif subfolder_by == 'date':
            target_sub = os.path.join(output_dir, f"{year}-{st_time.month:02d}-{st_time.day:02d}")
        else:
            target_sub = output_dir

        os.makedirs(target_sub, exist_ok=True)
        file_path = os.path.join(target_sub, filename)

        tr_copy.write(file_path, format="SAC")
        generated_files.append(file_path)

    return generated_files

def write_mseed_files(
    stream: Stream,
    output_dir: str,
    filename_template: str = "{net}.{sta}.{loc}.{cha}.mseed",
    single_file: bool = False,
    single_filename: str = "combined_waveforms.mseed",
    subfolder_by: Optional[str] = None
) -> List[str]:
    """
    Export ObsPy Stream as MiniSEED file(s).
    
    Args:
        stream: ObsPy Stream.
        output_dir: Destination folder.
        filename_template: Naming template per trace.
        single_file: If True, writes all traces into one multiplexed MiniSEED file.
        single_filename: Filename if single_file=True.
        subfolder_by: None, 'station', 'date', 'sds'.
        
    Returns:
        List of generated file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    generated_files = []

    if single_file:
        file_path = os.path.join(output_dir, single_filename)
        stream.write(file_path, format="MSEED")
        return [file_path]

    for tr in stream:
        net = tr.stats.network or "XX"
        sta = tr.stats.station or "STA"
        loc = tr.stats.location if tr.stats.location else "--"
        cha = tr.stats.channel or "CHA"
        st_time = tr.stats.starttime
        t_str = st_time.strftime("%Y.%j.%H%M%S")
        year = str(st_time.year)
        julday = f"{st_time.julday:03d}"

        filename = filename_template.format(
            net=net,
            sta=sta,
            loc=loc,
            cha=cha,
            starttime=t_str,
            year=year,
            julday=julday
        )

        if subfolder_by == 'station':
            target_sub = os.path.join(output_dir, f"{net}.{sta}")
        elif subfolder_by == 'sds':
            target_sub = os.path.join(output_dir, year, net, sta, f"{cha}.D")
        elif subfolder_by == 'date':
            target_sub = os.path.join(output_dir, f"{year}-{st_time.month:02d}-{st_time.day:02d}")
        else:
            target_sub = output_dir

        os.makedirs(target_sub, exist_ok=True)
        file_path = os.path.join(target_sub, filename)
        tr.write(file_path, format="MSEED")
        generated_files.append(file_path)

    return generated_files

def convert_files(
    input_paths: List[str],
    output_dir: str,
    target_format: str = "SAC",
    inventory: Optional[Inventory] = None,
    subfolder_by: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None
) -> Tuple[List[str], List[str]]:
    """
    Batch convert a list of waveform files into the target format.
    
    Args:
        input_paths: List of input file paths.
        output_dir: Output directory.
        target_format: 'SAC', 'MSEED', 'ASCII', 'GSE2', 'WAV'.
        inventory: Optional StationXML inventory for SAC header embedding.
        subfolder_by: Subfolder grouping ('station', 'date', 'sds', None).
        progress_callback: Optional callback func(current_idx, total_count, current_filename).
        
    Returns:
        Tuple of (successful_file_paths, error_messages).
    """
    os.makedirs(output_dir, exist_ok=True)
    out_files = []
    errors = []
    total = len(input_paths)

    for i, in_path in enumerate(input_paths):
        base_name = os.path.basename(in_path)
        if progress_callback:
            progress_callback(i + 1, total, base_name)

        try:
            st = obspy.read(in_path)
            fmt = target_format.upper()

            if fmt == "SAC":
                res = write_sac_files(
                    st,
                    output_dir=output_dir,
                    inventory=inventory,
                    subfolder_by=subfolder_by
                )
                out_files.extend(res)
            elif fmt in ["MSEED", "MINISEED"]:
                res = write_mseed_files(
                    st,
                    output_dir=output_dir,
                    subfolder_by=subfolder_by
                )
                out_files.extend(res)
            elif fmt == "ASCII":
                for tr in st:
                    out_name = f"{tr.id}.{tr.stats.starttime.strftime('%Y%m%d_%H%M%S')}.ascii"
                    out_p = os.path.join(output_dir, out_name)
                    tr.write(out_p, format="TSPAIR")
                    out_files.append(out_p)
            elif fmt == "WAV":
                for tr in st:
                    out_name = f"{tr.id}.{tr.stats.starttime.strftime('%Y%m%d_%H%M%S')}.wav"
                    out_p = os.path.join(output_dir, out_name)
                    tr.write(out_p, format="WAV")
                    out_files.append(out_p)
            else:
                # General write
                for tr in st:
                    out_name = f"{tr.id}.{fmt.lower()}"
                    out_p = os.path.join(output_dir, out_name)
                    tr.write(out_p, format=fmt)
                    out_files.append(out_p)

        except Exception as e:
            errors.append(f"{base_name}: {str(e)}")

    return out_files, errors
