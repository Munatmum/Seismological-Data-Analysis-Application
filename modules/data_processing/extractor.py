"""
Advanced SEED / MiniSEED Extractor & Metadata Generator (rdseed Pro)
Performs deep container inspection, waveform demultiplexing, and response/metadata extraction.
Generates:
 - Individual SAC / MiniSEED waveform files
 - StationXML (.xml)
 - Response files (RESP.NET.STA.LOC.CHA)
 - SAC Poles & Zeros (SAC_PZs_NET_STA_LOC_CHA_...)
 - Station summary metadata (CSV / JSON)
 - Direct ZIP export bundles
"""
import os
import io
import tempfile
import warnings
import zipfile
import shutil
from typing import List, Dict, Any, Optional, Union, Tuple
import pandas as pd
import numpy as np
import obspy
from obspy import Stream, Trace, Inventory, UTCDateTime, read, read_inventory
from .converter import write_sac_files, write_mseed_files

def inspect_archive(
    source: Union[str, os.PathLike, io.BytesIO, Stream]
) -> Dict[str, Any]:
    """
    Perform deep inspection of a SEED / MiniSEED / SAC file or stream.
    
    Returns structured analysis:
      - stream: loaded ObsPy Stream
      - total_traces: int
      - total_samples: int
      - stations: list of unique stations
      - networks: list of unique networks
      - channels: list of unique channels
      - sampling_rates: list of unique sampling rates
      - start_time: earliest UTCDateTime
      - end_time: latest UTCDateTime
      - duration_sec: total timespan in seconds
      - traces_df: DataFrame of each trace's metadata
      - gaps_df: DataFrame of detected data gaps and overlaps
    """
    if isinstance(source, Stream):
        st = source
    else:
        st = read(source)

    # Check for embedded SEED inventory/metadata if source is a file/buffer
    embedded_inv = None
    if not isinstance(source, Stream):
        try:
            from .loader import extract_inventory_from_seed
            embedded_inv = extract_inventory_from_seed(source)
        except Exception:
            embedded_inv = None

    if len(st) == 0:
        return {
            "stream": st,
            "total_traces": 0,
            "total_samples": 0,
            "stations": [],
            "networks": [],
            "channels": [],
            "sampling_rates": [],
            "start_time": None,
            "end_time": None,
            "duration_sec": 0.0,
            "traces_df": pd.DataFrame(),
            "gaps_df": pd.DataFrame(),
            "has_embedded_inventory": embedded_inv is not None and len(embedded_inv) > 0,
            "embedded_inventory": embedded_inv,
            "embedded_stations": [sta.code for net in embedded_inv for sta in net] if embedded_inv else [],
            "has_responses": any(getattr(cha, 'response', None) is not None for net in embedded_inv for sta in net for cha in sta) if embedded_inv else False,
        }

    trace_records = []
    earliest = st[0].stats.starttime
    latest = st[0].stats.endtime
    total_samples = 0
    stations = set()
    networks = set()
    channels = set()
    sampling_rates = set()

    for idx, tr in enumerate(st):
        s = tr.stats
        stations.add(s.station)
        networks.add(s.network)
        channels.add(s.channel)
        sampling_rates.add(s.sampling_rate)
        total_samples += s.npts

        if s.starttime < earliest:
            earliest = s.starttime
        if s.endtime > latest:
            latest = s.endtime

        trace_records.append({
            "Index": idx + 1,
            "Network": s.network or "",
            "Station": s.station or "",
            "Location": s.location or "--",
            "Channel": s.channel or "",
            "ID": tr.id,
            "StartTime": s.starttime.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "EndTime": s.endtime.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "SamplingRate (Hz)": s.sampling_rate,
            "Delta (s)": round(s.delta, 4),
            "Samples": s.npts,
            "Duration (s)": round(s.endtime - s.starttime, 2),
            "Calib": getattr(s, 'calib', 1.0)
        })

    traces_df = pd.DataFrame(trace_records)

    # Compute gaps / overlaps
    gap_records = []
    try:
        gaps = st.get_gaps()
        for g in gaps:
            gap_records.append({
                "Network": g[0],
                "Station": g[1],
                "Location": g[2] or "--",
                "Channel": g[3],
                "StartTime": g[4].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "EndTime": g[5].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "Duration (s)": round(g[6], 4),
                "Missing Samples": g[7],
                "Type": "Gap" if g[6] > 0 else "Overlap"
            })
    except Exception:
        pass

    gaps_df = pd.DataFrame(gap_records)

    return {
        "stream": st,
        "total_traces": len(st),
        "total_samples": total_samples,
        "stations": sorted(list(stations)),
        "networks": sorted(list(networks)),
        "channels": sorted(list(channels)),
        "sampling_rates": sorted(list(sampling_rates)),
        "start_time": earliest,
        "end_time": latest,
        "duration_sec": float(latest - earliest),
        "traces_df": traces_df,
        "gaps_df": gaps_df,
        "has_embedded_inventory": embedded_inv is not None and len(embedded_inv) > 0,
        "embedded_inventory": embedded_inv,
        "embedded_stations": [sta.code for net in embedded_inv for sta in net] if embedded_inv else [],
        "has_responses": any(getattr(cha, 'response', None) is not None for net in embedded_inv for sta in net for cha in sta) if embedded_inv else False,
    }

def extract_sac_pzs_from_inventory(
    inventory: Inventory,
    output_dir: str
) -> List[str]:
    """
    Extract SAC Poles and Zeros (SAC_PZs) files from an ObsPy Inventory.
    Mimics rdseed -p output format.
    Automatically ensures station coordinates are backfilled from channel coordinates if missing.
    
    SAC_PZs filename format:
    SAC_PZs_NET_STA_LOC_CHA_STARTDATE_ENDDATE
    """
    os.makedirs(output_dir, exist_ok=True)
    created_files = []
    if inventory is None:
        return created_files

    from .metadata import harmonize_inventory_coordinates
    from .sac_header import is_valid_coord
    inventory = harmonize_inventory_coordinates(inventory)

    for net in inventory:
        for sta in net:
            for cha in sta:
                if not cha.response:
                    continue

                resp = cha.response
                paz = None
                try:
                    paz = resp.get_paz()
                except Exception:
                    if hasattr(resp, 'response_stages'):
                        for stage in resp.response_stages:
                            if hasattr(stage, 'poles') and hasattr(stage, 'zeros'):
                                paz = stage
                                break
                if not paz:
                    continue

                poles = getattr(paz, 'poles', [])
                zeros = getattr(paz, 'zeros', [])
                stage_gain = getattr(paz, 'stage_gain', 1.0) or 1.0
                a0 = getattr(paz, 'normalization_factor', getattr(paz, 'a0', 1.0)) or 1.0
                sensitivity = getattr(paz, 'stage_gain_factor', None) or (stage_gain * a0)
                if hasattr(resp, 'instrument_sensitivity') and resp.instrument_sensitivity and resp.instrument_sensitivity.value:
                    sensitivity = resp.instrument_sensitivity.value

                # Format dates
                st_str = cha.start_date.strftime("%Y_%j_%H%M%S") if cha.start_date else "0001_001_000000"
                if cha.end_date:
                    et_str = cha.end_date.strftime("%Y_%j_%H%M%S")
                else:
                    et_str = "2599_365_235959"

                loc = cha.location_code if cha.location_code else "--"
                filename = f"SAC_PZs_{net.code}_{sta.code}_{loc}_{cha.code}_{st_str}_{et_str}"
                filepath = os.path.join(output_dir, filename)

                site_desc = ""
                if hasattr(sta, 'site') and sta.site:
                    site_desc = getattr(sta.site, 'name', '') if not isinstance(sta.site, dict) else sta.site.get('name', '')

                sensor_desc = ""
                if hasattr(cha, 'sensor') and cha.sensor:
                    sensor_desc = getattr(cha.sensor, 'description', '') if not isinstance(cha.sensor, dict) else cha.sensor.get('description', '')

                input_units = "M/S"
                output_units = "COUNTS"
                if hasattr(resp, 'instrument_sensitivity') and resp.instrument_sensitivity:
                    input_units = getattr(resp.instrument_sensitivity, 'input_units', 'M/S') or 'M/S'
                    output_units = getattr(resp.instrument_sensitivity, 'output_units', 'COUNTS') or 'COUNTS'

                # Coordinate resolution: station coords -> channel coords -> fallback
                lat_val = sta.latitude if is_valid_coord(sta.latitude, sta.longitude) else (cha.latitude if is_valid_coord(cha.latitude, cha.longitude) else (sta.latitude or 0.0))
                lon_val = sta.longitude if is_valid_coord(sta.latitude, sta.longitude) else (cha.longitude if is_valid_coord(cha.latitude, cha.longitude) else (sta.longitude or 0.0))
                elev_val = sta.elevation if (sta.elevation is not None and sta.elevation != 0.0) else (getattr(cha, 'elevation', 0.0) or (sta.elevation or 0.0))

                with open(filepath, "w") as f:
                    f.write(f"* **********************************\n")
                    f.write(f"* NETWORK   (KNETWK): {net.code}\n")
                    f.write(f"* STATION   (KSTNM) : {sta.code}\n")
                    f.write(f"* LOCATION  (KHOLE) : {loc}\n")
                    f.write(f"* CHANNEL   (KCMPNM): {cha.code}\n")
                    f.write(f"* CREATED           : {UTCDateTime.now().isoformat()}\n")
                    f.write(f"* START             : {cha.start_date}\n")
                    f.write(f"* END               : {cha.end_date}\n")
                    f.write(f"* DESCRIPTION       : {site_desc}\n")
                    f.write(f"* LATITUDE          : {lat_val}\n")
                    f.write(f"* LONGITUDE         : {lon_val}\n")
                    f.write(f"* ELEVATION         : {elev_val}\n")
                    f.write(f"* DEPTH             : {getattr(cha, 'depth', 0.0)}\n")
                    f.write(f"* DIP               : {cha.dip}\n")
                    f.write(f"* AZIMUTH           : {cha.azimuth}\n")
                    f.write(f"* SAMPLE RATE       : {cha.sample_rate}\n")
                    f.write(f"* INPUT UNIT        : {input_units}\n")
                    f.write(f"* OUTPUT UNIT       : {output_units}\n")
                    f.write(f"* INSTTYPE          : {sensor_desc}\n")
                    f.write(f"* INSTGAIN          : {stage_gain:e}\n")
                    f.write(f"* SENSITIVITY       : {sensitivity:e}\n")
                    f.write(f"* A0                : {a0:e}\n")
                    f.write(f"* **********************************\n")
                    
                    # Zeros
                    f.write(f"ZEROS {len(zeros)}\n")
                    for z in zeros:
                        f.write(f"  {z.real:+.6e}  {z.imag:+.6e}\n")
                        
                    # Poles
                    f.write(f"POLES {len(poles)}\n")
                    for p in poles:
                        f.write(f"  {p.real:+.6e}  {p.imag:+.6e}\n")
                        
                    # Constant (Sensitivity * A0)
                    constant = float(a0 * sensitivity) if (a0 and sensitivity) else float(sensitivity)
                    f.write(f"CONSTANT {constant:+.6e}\n")

                created_files.append(filepath)

    return created_files

def extract_resp_from_seed(
    seed_source: Union[str, os.PathLike, io.BytesIO, bytes],
    output_dir: str
) -> List[str]:
    """
    Extract standard rdseed RESP files directly from a SEED / Dataless SEED container
    using ObsPy's xseed.Parser.write_resp.
    """
    os.makedirs(output_dir, exist_ok=True)
    created_files = []
    tmp_path = None
    try:
        from obspy.io.xseed import Parser
        if hasattr(seed_source, 'read'):
            raw_bytes = seed_source.read()
            if hasattr(seed_source, 'seek'):
                seed_source.seek(0)
            with tempfile.NamedTemporaryFile(suffix=".seed", delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            parser = Parser(tmp_path)
        elif isinstance(seed_source, bytes):
            with tempfile.NamedTemporaryFile(suffix=".seed", delete=False) as tmp:
                tmp.write(seed_source)
                tmp_path = tmp.name
            parser = Parser(tmp_path)
        else:
            parser = Parser(str(seed_source))

        parser.write_resp(folder=output_dir)
        for fname in os.listdir(output_dir):
            if fname.startswith("RESP."):
                created_files.append(os.path.join(output_dir, fname))
    except Exception as exc:
        # Report the failure instead of returning nothing silently.
        warnings.warn(f"RESP extraction from SEED failed: {exc}", stacklevel=2)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    return sorted(list(set(created_files)))


def extract_resp_from_inventory(
    inventory: Inventory,
    output_dir: str,
    seed_source: Optional[Union[str, os.PathLike, io.BytesIO, bytes]] = None
) -> List[str]:
    """
    Extract standard SEED RESP files from an ObsPy Inventory or direct SEED container.
    Mimics rdseed -R output format.
    RESP filename format: RESP.NET.STA.LOC.CHA
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. If direct SEED source is supplied, extract authentic RESP files via Parser
    if seed_source is not None:
        files = extract_resp_from_seed(seed_source, output_dir)
        if files:
            return files

    # 2. Format standard SEED RESP blockettes from Inventory
    created_files = []
    if inventory is None:
        return created_files

    for net in inventory:
        for sta in net:
            for cha in sta:
                if not getattr(cha, 'response', None):
                    continue
                resp = cha.response
                loc = cha.location_code if cha.location_code else "--"
                filename = f"RESP.{net.code}.{sta.code}.{loc}.{cha.code}"
                filepath = os.path.join(output_dir, filename)

                paz = None
                try:
                    paz = resp.get_paz()
                except Exception:
                    if hasattr(resp, 'response_stages'):
                        for stage in resp.response_stages:
                            if hasattr(stage, 'poles') and hasattr(stage, 'zeros'):
                                paz = stage
                                break

                poles = getattr(paz, 'poles', []) if paz else []
                zeros = getattr(paz, 'zeros', []) if paz else []
                stage_gain = getattr(paz, 'stage_gain', 1.0) or 1.0
                a0 = getattr(paz, 'normalization_factor', getattr(paz, 'a0', 1.0)) or 1.0
                sens = getattr(resp, 'instrument_sensitivity', None)
                sens_val = getattr(sens, 'value', 1.0) if sens else (stage_gain * a0)
                sens_freq = getattr(sens, 'frequency', 1.0) if sens else 1.0
                in_units = getattr(sens, 'input_units', 'M/S') if sens else 'M/S'
                out_units = getattr(sens, 'output_units', 'COUNTS') if sens else 'COUNTS'

                st_time = cha.start_date.strftime("%Y,%j,%H:%M:%S.0000") if cha.start_date else "2000,001,00:00:00.0000"
                et_time = cha.end_date.strftime("%Y,%j,%H:%M:%S.0000") if cha.end_date else "2599,365,23:59:59.0000"

                with open(filepath, "w") as f:
                    f.write("#\t\t<< obspy rdseed response >>\n#\n")
                    f.write("#\t\t======== CHANNEL RESPONSE DATA ========\n")
                    f.write(f"B050F03     Station:     {sta.code}\n")
                    f.write(f"B050F16     Network:     {net.code}\n")
                    f.write(f"B052F03     Location:    {loc}\n")
                    f.write(f"B052F04     Channel:     {cha.code}\n")
                    f.write(f"B052F22     Start date:  {st_time}\n")
                    f.write(f"B052F23     End date:    {et_time}\n")
                    f.write("#\t\t=======================================\n")
                    f.write("#\t\t+                  +--------------------------------------------------+\n")
                    f.write("#\t\t|                  |   Response (Poles & Zeros)                       |\n")
                    f.write("#\t\t|                  |   Stage: 1                                       |\n")
                    f.write("#\t\t+                  +--------------------------------------------------+\n")
                    f.write("B053F03     Transfer function type:                A [Laplace (Rad/sec)]\n")
                    f.write("B053F04     Stage sequence number:                 1\n")
                    f.write(f"B053F05     Response in units lookup:              {in_units}\n")
                    f.write(f"B053F06     Response out units lookup:             {out_units}\n")
                    f.write(f"B053F07     A0 normalization factor:               {a0:E}\n")
                    f.write(f"B053F08     Normalization frequency:               {sens_freq:E}\n")
                    f.write(f"B053F09     Number of zeroes:                      {len(zeros)}\n")
                    if len(zeros) > 0:
                        f.write("#           Complex zeroes:\n")
                        f.write("#             i  real          imag          real_error    imag_error\n")
                        for zi, z in enumerate(zeros):
                            f.write(f"B053F10-13  {zi}  {z.real:E}  {z.imag:E}  0.000000E+00  0.000000E+00\n")
                    f.write(f"B053F14     Number of poles:                       {len(poles)}\n")
                    if len(poles) > 0:
                        f.write("#           Complex poles:\n")
                        f.write("#             i  real          imag          real_error    imag_error\n")
                        for pi, p in enumerate(poles):
                            f.write(f"B053F15-18  {pi}  {p.real:E}  {p.imag:E}  0.000000E+00  0.000000E+00\n")
                    f.write("#\t\t+                  +--------------------------------------------------+\n")
                    f.write("#\t\t|                  |   Channel Sensitivity / Gain                     |\n")
                    f.write("#\t\t+                  +--------------------------------------------------+\n")
                    f.write("B058F03     Stage sequence number:                 0\n")
                    f.write(f"B058F04     Sensitivity:                           {sens_val:E}\n")
                    f.write(f"B058F05     Frequency of sensitivity:              {sens_freq:E}\n")

                created_files.append(filepath)

    return created_files

def extract_seed_bundle(
    stream: Stream,
    output_dir: str,
    inventory: Optional[Inventory] = None,
    seed_source: Optional[Union[str, os.PathLike, io.BytesIO, bytes]] = None,
    extract_waveforms: bool = True,
    waveform_format: str = "SAC",
    subfolder_scheme: Optional[str] = "station",
    extract_stationxml: bool = True,
    extract_pazs: bool = True,
    extract_resp: bool = True,
    extract_station_csv: bool = True,
    merge_continuous_traces: bool = False,
    gap_fill_value: Optional[float] = None
) -> Dict[str, Any]:
    """
    Comprehensive extraction pipeline combining waveforms, metadata, and responses (rdseed Super-Extractor).
    Supports extraction directly from SEED containers without external StationXML.
    
    Returns dict:
      - waveform_files: List[str]
      - response_files: List[str]
      - paz_files: List[str]
      - metadata_files: List[str]
      - total_files: int
      - summary: Dict[str, Any]
    """
    os.makedirs(output_dir, exist_ok=True)
    waveform_files = []
    response_files = []
    paz_files = []
    metadata_files = []

    # If inventory is not provided, attempt extraction from seed_source
    if inventory is None and seed_source is not None:
        try:
            from .loader import extract_inventory_from_seed
            inventory = extract_inventory_from_seed(seed_source)
        except Exception:
            inventory = None

    if inventory is not None:
        from .metadata import harmonize_inventory_coordinates
        from .sac_header import is_valid_coord
        inventory = harmonize_inventory_coordinates(inventory)

    # Prepare stream
    st = stream.copy() if stream else Stream()
    if merge_continuous_traces and len(st) > 1:
        from .preprocessing import merge_and_clean_gaps
        st = merge_and_clean_gaps(st, method=1, fill_value=gap_fill_value)

    # 1. Waveforms
    if extract_waveforms and len(st) > 0:
        if waveform_format.upper() == "SAC":
            wf_files = write_sac_files(
                st,
                output_dir=os.path.join(output_dir, "waveforms") if subfolder_scheme == "organized" else output_dir,
                inventory=inventory,
                subfolder_by=subfolder_scheme if subfolder_scheme != "organized" else "station"
            )
            waveform_files.extend(wf_files)
        else:
            wf_files = write_mseed_files(
                st,
                output_dir=os.path.join(output_dir, "waveforms") if subfolder_scheme == "organized" else output_dir,
                subfolder_by=subfolder_scheme if subfolder_scheme != "organized" else "station"
            )
            waveform_files.extend(wf_files)

    # 2. Metadata & Responses
    meta_dir = os.path.join(output_dir, "metadata") if subfolder_scheme == "organized" else output_dir
    resp_dir = os.path.join(output_dir, "responses") if subfolder_scheme == "organized" else output_dir
    paz_dir = os.path.join(output_dir, "sac_pzs") if subfolder_scheme == "organized" else output_dir
    os.makedirs(meta_dir, exist_ok=True)
    os.makedirs(resp_dir, exist_ok=True)
    os.makedirs(paz_dir, exist_ok=True)

    # Extract RESP files
    if extract_resp:
        if seed_source is not None:
            rf = extract_resp_from_seed(seed_source, output_dir=resp_dir)
            if not rf and inventory is not None:
                rf = extract_resp_from_inventory(inventory, output_dir=resp_dir)
            response_files.extend(rf)
        elif inventory is not None:
            response_files.extend(extract_resp_from_inventory(inventory, output_dir=resp_dir))

    # Extract SAC Poles and Zeros
    if extract_pazs and inventory is not None:
        paz_res = extract_sac_pzs_from_inventory(inventory, output_dir=paz_dir)
        paz_files.extend(paz_res)

    # Extract StationXML
    if extract_stationxml and inventory is not None:
        xml_path = os.path.join(meta_dir, "stations.xml")
        inventory.write(xml_path, format="STATIONXML")
        metadata_files.append(xml_path)

    # Station CSV Summary
    if extract_station_csv and inventory is not None:
        csv_records = []
        for net in inventory:
            for sta in net:
                for cha in sta:
                    sta_lat = sta.latitude if is_valid_coord(sta.latitude, sta.longitude) else getattr(cha, 'latitude', sta.latitude)
                    sta_lon = sta.longitude if is_valid_coord(sta.latitude, sta.longitude) else getattr(cha, 'longitude', sta.longitude)
                    sta_elev = sta.elevation if (sta.elevation is not None and sta.elevation != 0.0) else (getattr(cha, 'elevation', 0.0) or (sta.elevation or 0.0))
                    csv_records.append({
                        "Network": net.code,
                        "Station": sta.code,
                        "Location": cha.location_code or "--",
                        "Channel": cha.code,
                        "Latitude": sta_lat,
                        "Longitude": sta_lon,
                        "Elevation_m": sta_elev,
                        "Depth_m": getattr(cha, 'depth', 0.0),
                        "Azimuth_deg": cha.azimuth,
                        "Dip_deg": cha.dip,
                        "SampleRate_Hz": cha.sample_rate,
                        "StartDate": str(cha.start_date),
                        "EndDate": str(cha.end_date) if cha.end_date else "Active",
                        "Sensor": getattr(cha.sensor, 'description', '') if hasattr(cha, 'sensor') and cha.sensor else ''
                    })
        if csv_records:
            csv_path = os.path.join(meta_dir, "station_inventory.csv")
            pd.DataFrame(csv_records).to_csv(csv_path, index=False)
            metadata_files.append(csv_path)

    total_files = len(waveform_files) + len(response_files) + len(paz_files) + len(metadata_files)

    return {
        "waveform_files": waveform_files,
        "response_files": response_files,
        "paz_files": paz_files,
        "metadata_files": metadata_files,
        "total_files": total_files,
        "output_dir": output_dir,
        "inventory": inventory
    }


def extract_responses_and_pazs(
    source_or_inventory: Union[Inventory, str, os.PathLike, io.BytesIO, bytes],
    output_dir: str,
    extract_pazs: bool = True,
    extract_resp: bool = True,
    extract_stationxml: bool = True,
    extract_station_csv: bool = True,
    subfolder_scheme: Optional[str] = "organized",
) -> Dict[str, Any]:
    """
    Dedicated fast extractor for metadata, RESP, and SAC_PZs without requiring waveforms.
    """
    os.makedirs(output_dir, exist_ok=True)
    inv = None
    seed_src = None

    if isinstance(source_or_inventory, Inventory):
        inv = source_or_inventory
    else:
        seed_src = source_or_inventory
        try:
            from .loader import extract_inventory_from_seed
            inv = extract_inventory_from_seed(seed_src)
        except Exception:
            inv = None

    if inv is not None:
        from .metadata import harmonize_inventory_coordinates
        from .sac_header import is_valid_coord
        inv = harmonize_inventory_coordinates(inv)

    meta_dir = os.path.join(output_dir, "metadata") if subfolder_scheme == "organized" else output_dir
    resp_dir = os.path.join(output_dir, "responses") if subfolder_scheme == "organized" else output_dir
    paz_dir = os.path.join(output_dir, "sac_pzs") if subfolder_scheme == "organized" else output_dir
    os.makedirs(meta_dir, exist_ok=True)
    os.makedirs(resp_dir, exist_ok=True)
    os.makedirs(paz_dir, exist_ok=True)

    paz_files = []
    response_files = []
    metadata_files = []

    if extract_resp:
        if seed_src:
            rf = extract_resp_from_seed(seed_src, output_dir=resp_dir)
            if not rf and inv:
                rf = extract_resp_from_inventory(inv, output_dir=resp_dir)
            response_files.extend(rf)
        elif inv:
            response_files.extend(extract_resp_from_inventory(inv, output_dir=resp_dir))

    if extract_pazs and inv:
        paz_files.extend(extract_sac_pzs_from_inventory(inv, output_dir=paz_dir))

    if extract_stationxml and inv:
        xml_path = os.path.join(meta_dir, "stations.xml")
        inv.write(xml_path, format="STATIONXML")
        metadata_files.append(xml_path)

    if extract_station_csv and inv:
        csv_records = []
        for net in inv:
            for sta in net:
                for cha in sta:
                    sta_lat = sta.latitude if is_valid_coord(sta.latitude, sta.longitude) else getattr(cha, 'latitude', sta.latitude)
                    sta_lon = sta.longitude if is_valid_coord(sta.latitude, sta.longitude) else getattr(cha, 'longitude', sta.longitude)
                    sta_elev = sta.elevation if (sta.elevation is not None and sta.elevation != 0.0) else (getattr(cha, 'elevation', 0.0) or (sta.elevation or 0.0))
                    csv_records.append({
                        "Network": net.code,
                        "Station": sta.code,
                        "Location": cha.location_code or "--",
                        "Channel": cha.code,
                        "Latitude": sta_lat,
                        "Longitude": sta_lon,
                        "Elevation_m": sta_elev,
                        "Depth_m": getattr(cha, 'depth', 0.0),
                        "Azimuth_deg": cha.azimuth,
                        "Dip_deg": cha.dip,
                        "SampleRate_Hz": cha.sample_rate,
                        "StartDate": str(cha.start_date),
                        "EndDate": str(cha.end_date) if cha.end_date else "Active",
                        "Sensor": getattr(cha.sensor, 'description', '') if hasattr(cha, 'sensor') and cha.sensor else ''
                    })
        if csv_records:
            csv_path = os.path.join(meta_dir, "station_inventory.csv")
            pd.DataFrame(csv_records).to_csv(csv_path, index=False)
            metadata_files.append(csv_path)

    total_files = len(paz_files) + len(response_files) + len(metadata_files)
    return {
        "paz_files": paz_files,
        "response_files": response_files,
        "metadata_files": metadata_files,
        "total_files": total_files,
        "output_dir": output_dir,
        "inventory": inv
    }

def create_zip_archive(
    file_paths: List[str],
    base_dir: str
) -> io.BytesIO:
    """
    Compress a list of extracted files into an in-memory ZIP buffer.
    """
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in file_paths:
            if os.path.exists(file_path):
                rel_path = os.path.relpath(file_path, base_dir)
                zip_file.write(file_path, arcname=rel_path)

    zip_buffer.seek(0)
    return zip_buffer
