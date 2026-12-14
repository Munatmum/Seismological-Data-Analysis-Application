"""
Station and Event Metadata Management Module
Provides StationXML, RESP, SAC_PZs, and tabular metadata operations.
"""
import os
import io
from typing import List, Dict, Any, Optional, Union, Tuple
import pandas as pd
import numpy as np
import obspy
from obspy import Inventory, read_inventory, UTCDateTime
from .sac_header import is_valid_coord


def harmonize_inventory_coordinates(inventory: Optional[Inventory]) -> Optional[Inventory]:
    """
    Ensure stations and channels have consistent, non-zero coordinates.
    If station latitude/longitude are missing or 0.0/0.0, automatically populate
    them from the first channel that possesses valid coordinates.
    Conversely, if a channel lacks coordinates, populate from station.
    """
    if inventory is None:
        return inventory

    for net in inventory:
        for sta in net:
            sta_valid = is_valid_coord(getattr(sta, 'latitude', None), getattr(sta, 'longitude', None))

            # 1. Backfill station coordinates from channels if station is missing or 0.0, 0.0
            if not sta_valid:
                for cha in getattr(sta, 'channels', []):
                    if is_valid_coord(getattr(cha, 'latitude', None), getattr(cha, 'longitude', None)):
                        sta.latitude = float(cha.latitude)
                        sta.longitude = float(cha.longitude)
                        if getattr(cha, 'elevation', None) is not None:
                            if sta.elevation is None or sta.elevation == 0.0:
                                sta.elevation = float(cha.elevation)
                        sta_valid = True
                        break

            # 2. Backfill channel coordinates from station if channel is missing or 0.0, 0.0
            if sta_valid:
                for cha in getattr(sta, 'channels', []):
                    if not is_valid_coord(getattr(cha, 'latitude', None), getattr(cha, 'longitude', None)):
                        cha.latitude = float(sta.latitude)
                        cha.longitude = float(sta.longitude)
                        if (getattr(cha, 'elevation', None) is None or cha.elevation == 0.0) and sta.elevation is not None:
                            cha.elevation = float(sta.elevation)

    return inventory


class MetadataManager:
    """
    Manages station and network inventory metadata.
    Supports StationXML, SEED, SC3ML, RESP, and tabular formats.
    """
    def __init__(self, inventory: Optional[Inventory] = None):
        self.inventory: Optional[Inventory] = harmonize_inventory_coordinates(inventory)
        self.stations: List[Dict[str, Any]] = []
        if self.inventory is not None:
            self.stations = self.get_all_stations_metadata()

    def load_inventory(
        self,
        file_source: Union[str, os.PathLike, io.BytesIO, bytes],
        format: Optional[str] = None
    ) -> Inventory:
        """
        Load inventory from StationXML or other supported formats.
        """
        from .loader import load_inventory
        self.inventory = harmonize_inventory_coordinates(load_inventory(file_source, format=format))
        self.stations = self.get_all_stations_metadata()
        return self.inventory

    def get_all_stations_metadata(self) -> List[Dict[str, Any]]:
        """
        Extract station details into a list of station dictionaries.
        """
        if self.inventory is None:
            return []

        station_list = []
        seen = set()

        for net in self.inventory:
            net_code = net.code
            for sta in net:
                sta_code = sta.code
                key = (net_code, sta_code)
                if key in seen:
                    continue
                seen.add(key)

                channels = [cha.code for cha in sta.channels] if hasattr(sta, 'channels') else []
                channel_objs = list(sta.channels) if hasattr(sta, 'channels') else []
                sample_rates = list(set([cha.sample_rate for cha in channel_objs if cha.sample_rate]))

                station_dict = {
                    'Net': net_code,
                    'Sta': sta_code,
                    'Network': net_code,
                    'Station': sta_code,
                    'Lat': float(sta.latitude) if sta.latitude is not None else 0.0,
                    'Lon': float(sta.longitude) if sta.longitude is not None else 0.0,
                    'Elev': float(sta.elevation) if sta.elevation is not None else 0.0,
                    'Latitude': float(sta.latitude) if sta.latitude is not None else 0.0,
                    'Longitude': float(sta.longitude) if sta.longitude is not None else 0.0,
                    'Elevation': float(sta.elevation) if sta.elevation is not None else 0.0,
                    'Channels': channels,
                    'ChannelList': ", ".join(channels),
                    'SampleRates': sample_rates,
                    'SiteName': (getattr(sta.site, 'name', '') if not isinstance(sta.site, dict) else sta.site.get('name', '')) if hasattr(sta, 'site') and sta.site else "",
                    'CreationDate': str(sta.creation_date) if hasattr(sta, 'creation_date') else "",
                    'TotalChannels': len(channels)
                }
                station_list.append(station_dict)

        self.stations = station_list
        return station_list

    def get_channel_response(
        self,
        net_code: str,
        sta_code: str,
        cha_code: str,
        loc_code: str = ""
    ) -> Optional[Any]:
        """Find response object for specific channel."""
        if self.inventory is None:
            return None
        try:
            sub = self.inventory.select(
                network=net_code,
                station=sta_code,
                location=loc_code,
                channel=cha_code
            )
            for net in sub:
                for sta in net:
                    for cha in sta:
                        if cha.response:
                            return cha.response
        except Exception:
            pass
        return None

    def compute_bode_plot_data(
        self,
        net_code: str,
        sta_code: str,
        cha_code: str,
        loc_code: str = "",
        min_freq: float = 0.001,
        max_freq: float = 100.0,
        n_freqs: int = 300,
        output_unit: str = "VEL"
    ) -> Optional[Dict[str, np.ndarray]]:
        """
        Compute frequency, amplitude, and phase response curves for plotting.
        Supports full evalresp evaluation and mathematical Laplace PAZ evaluation.
        """
        resp = self.get_channel_response(net_code, sta_code, cha_code, loc_code)
        if resp is None:
            return None

        freqs = np.logspace(np.log10(min_freq), np.log10(max_freq), n_freqs)
        c_resp = None

        # 1. Try ObsPy get_evalresp_response_for_frequencies
        try:
            res = resp.get_evalresp_response_for_frequencies(
                frequencies=freqs,
                output=output_unit
            )
            if isinstance(res, tuple):
                c_resp = res[0]
            else:
                c_resp = res
        except Exception:
            c_resp = None

        # 2. Mathematical Poles & Zeros Evaluation Fallback
        if c_resp is None:
            try:
                paz = resp.get_paz()
                if paz:
                    s = 2j * np.pi * freqs
                    zeros = getattr(paz, 'zeros', []) or []
                    poles = getattr(paz, 'poles', []) or []
                    a0 = getattr(paz, 'normalization_factor', getattr(paz, 'a0', 1.0)) or 1.0
                    
                    sens_val = getattr(paz, 'stage_gain_factor', None)
                    if not sens_val and hasattr(resp, 'instrument_sensitivity') and resp.instrument_sensitivity:
                        sens_val = resp.instrument_sensitivity.value
                    if not sens_val:
                        sens_val = getattr(paz, 'stage_gain', 1.0) or 1.0

                    num = np.ones_like(s, dtype=complex)
                    for z in zeros:
                        num = num * (s - z)
                    den = np.ones_like(s, dtype=complex)
                    for p in poles:
                        den = den * (s - p)

                    # Velocity transfer function H(s) = A0 * Sensitivity * (num / den)
                    h = (num / den) * float(a0) * float(sens_val)

                    # Unit conversion relative to velocity
                    out_u = output_unit.upper()
                    if out_u.startswith("DISP"):
                        h = h * s
                    elif out_u.startswith("ACC"):
                        h = h / (s + 1e-20)

                    c_resp = h
            except Exception:
                c_resp = None

        if c_resp is None:
            return None

        amplitude = np.abs(c_resp)
        # Avoid log(0) or nan
        amplitude = np.nan_to_num(amplitude, nan=1e-20, posinf=1e20, neginf=1e-20)
        amplitude[amplitude <= 0] = 1e-20
        phase = np.angle(c_resp, deg=True)

        return {
            "frequencies": freqs,
            "amplitude": amplitude,
            "phase_deg": phase,
            "output_unit": output_unit
        }

    def get_station(self, net_code: str, sta_code: str) -> Optional[Dict[str, Any]]:
        """Find station info by network and station code."""
        for sta in self.stations:
            if sta['Net'] == net_code and sta['Sta'] == sta_code:
                return sta
        return None

    def get_station_coordinates(self, net_code: str, sta_code: str) -> Optional[Dict[str, float]]:
        """Return dict with latitude, longitude, elevation for a station."""
        sta = self.get_station(net_code, sta_code)
        if sta:
            return {
                'latitude': sta['Lat'],
                'longitude': sta['Lon'],
                'elevation': sta['Elev']
            }
        return None

    def to_dataframe(self) -> pd.DataFrame:
        """Return station metadata as a pandas DataFrame."""
        if not self.stations and self.inventory is not None:
            self.get_all_stations_metadata()
        return pd.DataFrame(self.stations)


def parse_sac_pz_content(content: str) -> Dict[str, Any]:
    """
    Parse the contents of a SAC Poles and Zeros (SAC_PZs) text file.
    Extracts header metadata (Net, Sta, Cha, Lat, Lon, Elev, Sensitivity, A0, etc.)
    as well as complex ZEROS and POLES and CONSTANT.
    """
    import re
    lines = content.splitlines()
    
    meta = {
        "network": "",
        "station": "",
        "location": "",
        "channel": "",
        "latitude": 0.0,
        "longitude": 0.0,
        "elevation": 0.0,
        "depth": 0.0,
        "dip": 0.0,
        "azimuth": 0.0,
        "sample_rate": 0.0,
        "input_unit": "M/S",
        "output_unit": "COUNTS",
        "insttype": "",
        "instgain": 1.0,
        "sensitivity": 1.0,
        "a0": 1.0,
        "constant": 1.0,
        "start_date": None,
        "end_date": None,
        "description": "",
        "zeros": [],
        "poles": []
    }
    
    mode = None
    expected_zeros = 0
    expected_poles = 0
    
    for line in lines:
        raw_line = line.strip()
        if not raw_line:
            continue
            
        # Parse comment header lines
        if raw_line.startswith("*"):
            # Header key: value
            match = re.search(r"\*\s*([A-Za-z0-9_\s\(\)]+)\s*:\s*(.*)", raw_line)
            if match:
                key = match.group(1).upper().strip()
                val = match.group(2).strip()
                
                if "NETWORK" in key or "KNETWK" in key:
                    meta["network"] = val
                elif "STATION" in key or "KSTNM" in key:
                    meta["station"] = val
                elif "LOCATION" in key or "KHOLE" in key:
                    meta["location"] = "" if val in ["--", "None", ""] else val
                elif "CHANNEL" in key or "KCMPNM" in key:
                    meta["channel"] = val
                elif "LATITUDE" in key:
                    try: meta["latitude"] = float(val.split()[0])
                    except: pass
                elif "LONGITUDE" in key:
                    try: meta["longitude"] = float(val.split()[0])
                    except: pass
                elif "ELEVATION" in key:
                    try: meta["elevation"] = float(val.split()[0])
                    except: pass
                elif "DEPTH" in key:
                    try: meta["depth"] = float(val.split()[0])
                    except: pass
                elif "DIP" in key:
                    try: meta["dip"] = float(val.split()[0])
                    except: pass
                elif "AZIMUTH" in key:
                    try: meta["azimuth"] = float(val.split()[0])
                    except: pass
                elif "SAMPLE RATE" in key or "SAMPLERATE" in key:
                    try: meta["sample_rate"] = float(val.split()[0])
                    except: pass
                elif "INPUT UNIT" in key:
                    meta["input_unit"] = val.split()[0].upper()
                elif "OUTPUT UNIT" in key:
                    meta["output_unit"] = val.split()[0].upper()
                elif "INSTTYPE" in key:
                    meta["insttype"] = val
                elif "INSTGAIN" in key:
                    try: meta["instgain"] = float(val.split()[0])
                    except: pass
                elif "SENSITIVITY" in key:
                    try: meta["sensitivity"] = float(val.split()[0])
                    except: pass
                elif "A0" in key:
                    try: meta["a0"] = float(val.split()[0])
                    except: pass
                elif "START" in key:
                    try: meta["start_date"] = UTCDateTime(val)
                    except: pass
                elif "END" in key:
                    try: meta["end_date"] = UTCDateTime(val)
                    except: pass
                elif "DESCRIPTION" in key:
                    meta["description"] = val
            continue
            
        # Parse ZEROS <N>
        if raw_line.upper().startswith("ZEROS"):
            parts = raw_line.split()
            expected_zeros = int(parts[1]) if len(parts) > 1 else 0
            mode = "ZEROS"
            continue
            
        # Parse POLES <N>
        if raw_line.upper().startswith("POLES"):
            parts = raw_line.split()
            expected_poles = int(parts[1]) if len(parts) > 1 else 0
            mode = "POLES"
            continue
            
        # Parse CONSTANT <val>
        if raw_line.upper().startswith("CONSTANT"):
            parts = raw_line.split()
            if len(parts) > 1:
                try:
                    meta["constant"] = float(parts[1])
                except Exception:
                    meta["constant"] = 1.0
            mode = None
            continue
            
        # Read numbers under ZEROS or POLES
        if mode == "ZEROS":
            parts = raw_line.split()
            if len(parts) >= 2:
                try:
                    real = float(parts[0])
                    imag = float(parts[1])
                    meta["zeros"].append(complex(real, imag))
                except Exception:
                    pass
        elif mode == "POLES":
            parts = raw_line.split()
            if len(parts) >= 2:
                try:
                    real = float(parts[0])
                    imag = float(parts[1])
                    meta["poles"].append(complex(real, imag))
                except Exception:
                    pass

    # Ensure consistent sensitivity & A0 values
    if meta["a0"] == 1.0 and meta["constant"] != 1.0 and meta["sensitivity"] != 1.0:
        if meta["sensitivity"] != 0:
            meta["a0"] = meta["constant"] / meta["sensitivity"]
    elif meta["sensitivity"] == 1.0 and meta["constant"] != 1.0 and meta["a0"] != 1.0:
        if meta["a0"] != 0:
            meta["sensitivity"] = meta["constant"] / meta["a0"]
    elif meta["constant"] != 1.0 and meta["sensitivity"] == 1.0 and meta["a0"] == 1.0:
        meta["sensitivity"] = meta["constant"]

    return meta


def sac_pzs_to_inventory(paz_sources: List[Union[str, bytes, io.IOBase]]) -> Inventory:
    """
    Convert one or more SAC_PZs files into a single unified ObsPy StationXML Inventory.
    Supports combining multiple stations and channels into a single Inventory.
    """
    from obspy.core.inventory import Inventory, Network, Station, Channel, Site
    from obspy.core.inventory.response import Response, PolesZerosResponseStage, InstrumentSensitivity
    
    # Store parsed metadata grouped by (Network, Station, Channel, Location)
    parsed_items = []
    
    for src in paz_sources:
        text = ""
        if isinstance(src, str):
            if os.path.exists(src):
                with open(src, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            else:
                text = src
        elif isinstance(src, bytes):
            text = src.decode("utf-8", errors="ignore")
        elif hasattr(src, "read"):
            content = src.read()
            text = content.decode("utf-8", errors="ignore") if isinstance(content, bytes) else str(content)
            
        if text.strip():
            meta = parse_sac_pz_content(text)
            if meta["station"] or meta["channel"]:
                parsed_items.append(meta)

    # Group by Network -> Station -> Channel
    networks_dict = {}
    
    for item in parsed_items:
        net_code = item["network"] or "XX"
        sta_code = item["station"] or "STAN"
        cha_code = item["channel"] or "HHZ"
        loc_code = item["location"] or ""
        
        # Build Response Stage
        paz_stage = PolesZerosResponseStage(
            stage_sequence_number=1,
            stage_gain=item["instgain"] or 1.0,
            stage_gain_frequency=1.0,
            input_units=item["input_unit"] or "M/S",
            output_units="V",
            pz_transfer_function_type="LAPLACE (RADIANS/SECOND)",
            normalization_frequency=1.0,
            zeros=item["zeros"],
            poles=item["poles"],
            normalization_factor=item["a0"] or 1.0
        )
        
        sens_val = item["sensitivity"] if item["sensitivity"] != 1.0 else (item["constant"] / (item["a0"] or 1.0))
        sens = InstrumentSensitivity(
            value=sens_val if sens_val != 0 else 1.0,
            frequency=1.0,
            input_units=item["input_unit"] or "M/S",
            output_units=item["output_unit"] or "COUNTS"
        )
        
        resp = Response(
            instrument_sensitivity=sens,
            response_stages=[paz_stage]
        )
        
        st_date = item["start_date"] or UTCDateTime("2000-01-01T00:00:00")
        et_date = item["end_date"]
        
        chan = Channel(
            code=cha_code,
            location_code=loc_code,
            latitude=item["latitude"],
            longitude=item["longitude"],
            elevation=item["elevation"],
            depth=item["depth"],
            azimuth=item["azimuth"],
            dip=item["dip"],
            sample_rate=item["sample_rate"] if item["sample_rate"] > 0 else 100.0,
            response=resp,
            start_date=st_date,
            end_date=et_date
        )
        
        if net_code not in networks_dict:
            networks_dict[net_code] = {}
        if sta_code not in networks_dict[net_code]:
            networks_dict[net_code][sta_code] = {
                "meta": item,
                "channels": []
            }
        networks_dict[net_code][sta_code]["channels"].append(chan)

    # Construct final Inventory
    networks = []
    for net_code, stas in networks_dict.items():
        stations = []
        for sta_code, sta_data in stas.items():
            s_meta = sta_data["meta"]
            sta = Station(
                code=sta_code,
                latitude=s_meta["latitude"],
                longitude=s_meta["longitude"],
                elevation=s_meta["elevation"],
                channels=sta_data["channels"],
                site=Site(name=s_meta["description"] or f"{sta_code} Seismic Station"),
                start_date=s_meta["start_date"] or UTCDateTime("2000-01-01T00:00:00"),
                end_date=s_meta["end_date"]
            )
            stations.append(sta)
        net = Network(code=net_code, stations=stations)
        networks.append(net)

    inv = Inventory(networks=networks, source="SAC_PZs to StationXML Pro Converter")
    return inv


def inventory_to_sac_pzs_dict(inventory: Inventory) -> Dict[str, str]:
    """
    Extract individual SAC Poles & Zeros text representations for all channels in an ObsPy Inventory.
    Returns:
      Dictionary of {filename: pzs_text_content}
    """
    if inventory is None:
        return {}
    harmonize_inventory_coordinates(inventory)
    pzs_dict = {}
    
    for net in inventory:
        for sta in net:
            for cha in sta:
                if not getattr(cha, 'response', None):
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
                if hasattr(resp, 'instrument_sensitivity') and resp.instrument_sensitivity:
                    if resp.instrument_sensitivity.value:
                        sensitivity = resp.instrument_sensitivity.value

                st_str = cha.start_date.strftime("%Y_%j_%H%M%S") if cha.start_date else "0001_001_000000"
                et_str = cha.end_date.strftime("%Y_%j_%H%M%S") if cha.end_date else "2599_365_235959"
                loc = cha.location_code if cha.location_code else "--"
                
                filename = f"SAC_PZs_{net.code}_{sta.code}_{loc}_{cha.code}_{st_str}_{et_str}"
                
                site_desc = ""
                if hasattr(sta, 'site') and sta.site:
                    site_desc = getattr(sta.site, 'name', '') if not isinstance(sta.site, dict) else sta.site.get('name', '')

                sensor_desc = "Unavailable"
                if hasattr(cha, 'sensor') and cha.sensor:
                    sensor_desc = getattr(cha.sensor, 'description', '') if not isinstance(cha.sensor, dict) else cha.sensor.get('description', 'Unavailable')

                input_units = "M/S"
                output_units = "COUNTS"
                if hasattr(resp, 'instrument_sensitivity') and resp.instrument_sensitivity:
                    input_units = getattr(resp.instrument_sensitivity, 'input_units', 'M/S') or 'M/S'
                    output_units = getattr(resp.instrument_sensitivity, 'output_units', 'COUNTS') or 'COUNTS'

                # Coordinate resolution: station coords -> channel coords -> fallback
                lat_val = sta.latitude if is_valid_coord(sta.latitude, sta.longitude) else (cha.latitude if is_valid_coord(cha.latitude, cha.longitude) else (sta.latitude or 0.0))
                lon_val = sta.longitude if is_valid_coord(sta.latitude, sta.longitude) else (cha.longitude if is_valid_coord(cha.latitude, cha.longitude) else (sta.longitude or 0.0))
                elev_val = sta.elevation if (sta.elevation is not None and sta.elevation != 0.0) else (getattr(cha, 'elevation', 0.0) or (sta.elevation or 0.0))

                lines = []
                lines.append("* **********************************")
                lines.append(f"* NETWORK   (KNETWK): {net.code}")
                lines.append(f"* STATION   (KSTNM) : {sta.code}")
                lines.append(f"* LOCATION  (KHOLE) : {loc}")
                lines.append(f"* CHANNEL   (KCMPNM): {cha.code}")
                lines.append(f"* CREATED           : {UTCDateTime.now().isoformat()}")
                lines.append(f"* START             : {cha.start_date or '2000-01-01T00:00:00'}")
                lines.append(f"* END               : {cha.end_date or '2599-12-31T23:59:59'}")
                lines.append(f"* DESCRIPTION       : {site_desc}")
                lines.append(f"* LATITUDE          : {lat_val:.6f}")
                lines.append(f"* LONGITUDE         : {lon_val:.6f}")
                lines.append(f"* ELEVATION         : {elev_val:.1f}")
                lines.append(f"* DEPTH             : {getattr(cha, 'depth', 0.0):.1f}")
                lines.append(f"* DIP               : {cha.dip:.1f}")
                lines.append(f"* AZIMUTH           : {cha.azimuth:.1f}")
                lines.append(f"* SAMPLE RATE       : {cha.sample_rate}")
                lines.append(f"* INPUT UNIT        : {input_units}")
                lines.append(f"* OUTPUT UNIT       : {output_units}")
                lines.append(f"* INSTTYPE          : {sensor_desc}")
                lines.append(f"* INSTGAIN          : {stage_gain:.6e} (M/S)")
                lines.append(f"* SENSITIVITY       : {sensitivity:.6e} (M/S)")
                lines.append(f"* A0                : {a0:.6e}")
                lines.append("* **********************************")
                
                # Zeros
                lines.append(f"ZEROS\t{len(zeros)}")
                for z in zeros:
                    lines.append(f"\t{z.real:+.6e}\t{z.imag:+.6e}")
                    
                # Poles
                lines.append(f"POLES\t{len(poles)}")
                for p in poles:
                    lines.append(f"\t{p.real:+.6e}\t{p.imag:+.6e}")
                    
                # Constant
                constant = float(a0 * sensitivity) if (a0 and sensitivity) else float(sensitivity)
                lines.append(f"CONSTANT\t{constant:+.6e}")
                
                pzs_dict[filename] = "\n".join(lines) + "\n"
                
    return pzs_dict


def extract_sac_pzs_from_stationxml(
    xml_source: Union[str, bytes, io.IOBase, Inventory],
    output_dir: Optional[str] = None
) -> Dict[str, str]:
    """
    Extract SAC_PZs files from a StationXML file or Inventory.
    If output_dir is specified, writes the individual files to disk.
    Returns:
      Dictionary of {filename: file_content}
    """
    if isinstance(xml_source, Inventory):
        inv = xml_source
    else:
        from .loader import load_inventory
        inv = load_inventory(xml_source)
        
    pzs_dict = inventory_to_sac_pzs_dict(inv)
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for fname, content in pzs_dict.items():
            fpath = os.path.join(output_dir, fname)
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(content)
                
    return pzs_dict

