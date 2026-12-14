"""
================================================================================
 project.py  --  Project container, waveform / metadata ingestion, persistence
================================================================================

A *project* is a directory on disk, not a pickle.  That choice is deliberate:
research projects are worked on for years,
across machine upgrades and library versions, and a pickled Python object stops
being readable the moment a class is renamed.  Everything here is JSON, CSV,
StationXML and MiniSEED, so the archive stays readable by any tool, forever,
and is safe to put under version control or in a data repository alongside a
paper.

Layout
------
::

    <name>.eqproj/
        project.json            manifest: name, author, CRS, defaults, history
        velocity_model.json     the layered model used for location
        stations.csv            station table (editable by hand)
        inventory.xml           StationXML, when instrument responses are loaded
        events/
            <event_id>/
                event.json      picks, origins, magnitudes, provenance
                waveforms.mseed the exact data the solution was computed from
                notes.md
        catalog.csv             one row per located event, regenerated on save
        exports/                QuakeML, NLLoc, HYPO71, figures

Reproducibility
---------------
Every saved origin records the software version, the velocity model
fingerprint, the full locator configuration and the reference epoch, so any
result in the catalogue can be recomputed exactly.
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .datamodel import Event, Magnitude, Origin, Pick, Station, StationResidual
from .velocity import LayeredVelocityModel, model_from_dict, model_to_dict

try:
    from obspy import Stream, UTCDateTime, read, read_inventory
    from obspy.core.inventory import Inventory
except Exception:  # pragma: no cover
    Stream = UTCDateTime = read = read_inventory = Inventory = None  # type: ignore

__all__ = [
    "PROJECT_FORMAT_VERSION",
    "SOFTWARE_VERSION",
    "LocationProject",
    "load_waveforms",
    "safe_merge_stream",
    "stations_from_inventory",
    "stations_from_stream",
    "stations_from_table",
]

PROJECT_FORMAT_VERSION = "2.0"
SOFTWARE_VERSION = "EarthquakeLocation 2.0"

_WAVEFORM_SUFFIXES = (
    ".mseed", ".msd", ".ms", ".miniseed", ".sac", ".SAC", ".seed", ".gse",
    ".gse2", ".segy", ".sgy", ".su", ".wav", ".dat", ".bhz", ".",
)


def safe_merge_stream(stream: "Stream", max_gap_s: float = 5.0) -> "Stream":
    """Safely merge traces with the same ID, preventing memory exhaustion.

    Standard ObsPy ``Stream.merge(method=1)`` fills gaps with masked arrays.
    If traces share an ID but are separated by hours, days or years (e.g.
    different events for the same station), standard merge tries to allocate
    billions of samples (tens of gigabytes of RAM), triggering an out-of-memory
    crash.

    This function:
    1. Runs ``Stream.merge(method=-1)`` to clean up exact duplicates and join
       strictly contiguous segments (0 gap) with zero memory overhead.
    2. Groups remaining traces by ID and start time.
    3. Merges adjacent traces only if their gap is <= ``max_gap_s``.
    4. Keeps widely separated traces as distinct traces without allocating
       empty gap arrays.
    """
    if stream is None or len(stream) <= 1:
        return stream

    st = stream.copy()
    try:
        st.merge(method=-1)
    except Exception:
        pass

    if len(st) <= 1:
        return st

    by_id: Dict[str, List[Any]] = {}
    for tr in st:
        by_id.setdefault(tr.id, []).append(tr)

    merged_stream = Stream()
    for tid, traces in by_id.items():
        if len(traces) == 1:
            merged_stream.append(traces[0])
            continue

        traces.sort(key=lambda t: t.stats.starttime)
        clusters: List[List[Any]] = [[traces[0]]]
        for tr in traces[1:]:
            prev = clusters[-1][-1]
            same_sr = abs(tr.stats.sampling_rate - prev.stats.sampling_rate) < 1e-4
            gap = float(tr.stats.starttime - prev.stats.endtime)
            if same_sr and gap <= max_gap_s:
                clusters[-1].append(tr)
            else:
                clusters.append([tr])

        for cluster in clusters:
            if len(cluster) == 1:
                merged_stream.append(cluster[0])
            else:
                sub_st = Stream(cluster)
                try:
                    sub_st.merge(method=1, fill_value=None)
                    for tr in sub_st:
                        merged_stream.append(tr)
                except Exception:
                    for tr in cluster:
                        merged_stream.append(tr)

    return merged_stream


# ==========================================================================
#  Ingestion
# ==========================================================================
def load_waveforms(
    sources: Sequence[Any],
    merge: bool = True,
    sort: bool = True,
    max_gap_s: float = 5.0,
) -> Tuple["Stream", List[str]]:
    """Read waveforms from paths, directories, ZIP archives or file-like objects.

    ``sources`` may mix: a path to a file, a path to a directory (searched
    recursively), a path to a ``.zip``, an open binary stream, or an object with
    ``.name`` and ``.getbuffer()`` (a Streamlit upload).  Anything ObsPy can
    read is accepted; formats are auto-detected, so SAC, MiniSEED, GSE2, SEG-Y
    and full SEED all work without the user selecting a format.

    Returns the merged stream and a list of human-readable messages describing
    what was read and what failed.
    """
    if read is None:
        raise RuntimeError("ObsPy is required to read waveforms")

    log: List[str] = []
    st = Stream()

    def _read_one(obj, label: str) -> None:
        nonlocal st
        try:
            s = read(obj)
            st += s
            log.append(f"read {len(s)} trace(s) from {label}")
        except Exception as exc:
            log.append(f"FAILED {label}: {exc}")

    for src in sources or []:
        if src is None:
            continue
        # Streamlit UploadedFile / file-like with a name
        if hasattr(src, "getbuffer") and hasattr(src, "name"):
            name = str(src.name)
            data = bytes(src.getbuffer())
            if name.lower().endswith(".zip"):
                _read_zip_bytes(data, st, log, name)
            else:
                _read_one(io.BytesIO(data), name)
            continue
        if hasattr(src, "read") and not isinstance(src, (str, bytes, os.PathLike)):
            _read_one(src, getattr(src, "name", "<stream>"))
            continue

        path = str(src)
        if os.path.isdir(path):
            found = 0
            for root, _dirs, files in os.walk(path):
                for fn in sorted(files):
                    if fn.startswith("."):
                        continue
                    full = os.path.join(root, fn)
                    try:
                        s = read(full)
                        st += s
                        found += len(s)
                    except Exception:
                        continue
            log.append(f"read {found} trace(s) from directory {path}")
        elif path.lower().endswith(".zip"):
            with open(path, "rb") as fh:
                _read_zip_bytes(fh.read(), st, log, path)
        else:
            _read_one(path, os.path.basename(path))

    if len(st) == 0:
        return st, log

    if merge:
        try:
            st = safe_merge_stream(st, max_gap_s=max_gap_s)
        except Exception as exc:
            log.append(f"merge skipped: {exc}")
    if sort:
        st.sort(keys=["network", "station", "location", "channel", "starttime"])
    log.append(f"total {len(st)} trace(s), "
               f"{len({tr.stats.station for tr in st})} station(s)")
    return st, log


def _read_zip_bytes(data: bytes, st, log, label: str) -> None:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except Exception as exc:
        log.append(f"FAILED {label}: not a valid zip ({exc})")
        return
    n = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        try:
            s = read(io.BytesIO(zf.read(info)))
            st += s
            n += len(s)
        except Exception:
            continue
    log.append(f"read {n} trace(s) from archive {label}")



def inventory_from_seed(path: str):
    """A complete inventory read out of a full SEED volume.

    ObsPy's ``read_inventory`` parses a SEED volume's response blockettes but
    leaves every station at latitude 0, longitude 0, elevation 0 -- the
    coordinates are in the volume, in blockette 50, but do not survive that
    path.  The failure is quiet and expensive: the responses are present, so
    magnitudes compute; the coordinates are *present but wrong*, so every
    station sits at Null Island, and the location either refuses to run or
    returns nonsense with no indication why.

    ``obspy.io.xseed.Parser`` does read them, so the two are merged here: the
    response-bearing inventory, with the coordinates filled in from the
    parser.  Returns ``(inventory, note)``; the note says what was repaired.
    """
    inv = read_inventory(path)
    note = "read from the SEED volume"
    try:
        from obspy.io.xseed import Parser
        parser = Parser(path)
        coords: Dict[str, Tuple[float, float, float]] = {}
        for ch in parser.get_inventory().get("channels", []):
            cid = str(ch.get("channel_id", ""))
            parts = cid.split(".")
            if len(parts) < 2:
                continue
            lat, lon = ch.get("latitude"), ch.get("longitude")
            if lat is None or lon is None:
                continue
            if abs(float(lat)) < 1e-9 and abs(float(lon)) < 1e-9:
                continue
            coords.setdefault(parts[1], (float(lat), float(lon),
                                         float(ch.get("elevation_in_m") or 0.0)))
    except Exception as exc:                                    # pragma: no cover
        return inv, f"{note} (coordinates could not be recovered: {exc})"

    fixed = 0
    for net in inv:
        for sta in net:
            c = coords.get(sta.code)
            if c is None:
                continue
            if abs(float(sta.latitude or 0.0)) > 1e-9 or abs(float(sta.longitude or 0.0)) > 1e-9:
                continue                      # already has real coordinates
            sta.latitude, sta.longitude, sta.elevation = c
            for cha in sta:
                cha.latitude, cha.longitude, cha.elevation = c
            fixed += 1
    if fixed:
        note += f", coordinates recovered for {fixed} station(s) via the SEED parser"
    return inv, note


def load_metadata(sources: Sequence[Any]) -> Tuple[Optional["Inventory"], List[str]]:
    """Read station metadata: StationXML, dataless SEED, RESP or SAC pole-zero.

    Returns a merged :class:`obspy.Inventory` (or ``None``) and a log.
    """
    if read_inventory is None:
        raise RuntimeError("ObsPy is required to read station metadata")
    log: List[str] = []
    inv: Optional[Inventory] = None

    def _merge(new, label):
        nonlocal inv
        if inv is None:
            inv = new
        else:
            inv += new
        n_sta = sum(len(net) for net in new)
        log.append(f"read {n_sta} station(s) from {label}")

    for src in sources or []:
        if src is None:
            continue
        try:
            if hasattr(src, "getbuffer") and hasattr(src, "name"):
                name = str(src.name)
                buf = io.BytesIO(bytes(src.getbuffer()))
                fmt = _guess_metadata_format(name)
                _merge(read_inventory(buf, format=fmt) if fmt else read_inventory(buf), name)
            else:
                path = str(src)
                fmt = _guess_metadata_format(path)
                _merge(read_inventory(path, format=fmt) if fmt else read_inventory(path),
                       os.path.basename(path))
        except Exception as exc:
            log.append(f"FAILED {getattr(src, 'name', src)}: {exc}")
    return inv, log


def _guess_metadata_format(name: str) -> Optional[str]:
    n = name.lower()
    if n.endswith(".xml"):
        return "STATIONXML"
    if n.endswith((".dataless", ".seed")):
        return "SEED"
    if n.endswith(".resp") or "resp." in os.path.basename(n):
        return "RESP"
    if n.startswith("sacpz") or n.endswith((".pz", ".paz", ".sacpz")):
        return "SACPZ"
    return None


def stations_from_inventory(inv) -> Dict[str, Station]:
    """Station table from a StationXML inventory, keeping channel lists."""
    out: Dict[str, Station] = {}
    if inv is None:
        return out
    for net in inv:
        for sta in net:
            chans = sorted({ch.code for ch in sta.channels}) if sta.channels else []
            elev = float(sta.elevation or 0.0)
            burial = 0.0
            if sta.channels:
                burial = float(np.median([float(ch.depth or 0.0) for ch in sta.channels]))
            s = Station(
                code=sta.code,
                network=net.code,
                latitude=float(sta.latitude),
                longitude=float(sta.longitude),
                elevation_m=elev,
                burial_m=burial,
                site_name=str(getattr(sta.site, "name", "") or ""),
                channels=chans,
                source="stationxml",
                meta={"start_date": str(sta.start_date) if sta.start_date else "",
                      "end_date": str(sta.end_date) if sta.end_date else "",
                      "has_response": any(ch.response is not None for ch in sta.channels)},
            )
            out[s.code] = s
    return out


def stations_from_stream(stream) -> Dict[str, Station]:
    """Station table built from SAC headers when no metadata file is available.

    SAC files written by most acquisition systems carry ``stla``/``stlo``/
    ``stel``; those are used when present.  Stations without coordinates are
    still listed -- with ``use = False`` and a note -- so the user can see
    exactly which ones need attention instead of silently losing them.
    """
    out: Dict[str, Station] = {}
    if stream is None:
        return out
    for tr in stream:
        code = tr.stats.station
        rec = out.get(code)
        lat = lon = elev = None
        sac = getattr(tr.stats, "sac", None)
        if sac is not None:
            def g(k):
                v = sac.get(k, None)
                if v is None:
                    return None
                v = float(v)
                return None if abs(v + 12345.0) < 1e-3 else v
            lat, lon, elev = g("stla"), g("stlo"), g("stel")
        if rec is None:
            rec = Station(
                code=code,
                network=tr.stats.network or "",
                latitude=float(lat) if lat is not None else 0.0,
                longitude=float(lon) if lon is not None else 0.0,
                elevation_m=float(elev) if elev is not None else 0.0,
                channels=[],
                source="waveform-header",
            )
            rec.use = rec.has_coordinates()
            if not rec.use:
                rec.meta["note"] = "no coordinates in SAC header -- supply metadata"
            out[code] = rec
        if tr.stats.channel and tr.stats.channel not in rec.channels:
            rec.channels.append(tr.stats.channel)
        if (not rec.has_coordinates()) and lat is not None and lon is not None:
            rec.latitude, rec.longitude = float(lat), float(lon)
            rec.elevation_m = float(elev or 0.0)
            rec.use = True
            rec.meta.pop("note", None)
    for rec in out.values():
        rec.channels = sorted(set(rec.channels))
    return out


def stations_from_table(data: Any) -> Dict[str, Station]:
    """Station table from a CSV/whitespace text file or an open file object.

    Recognised column names (case-insensitive, any order)::

        code|sta|station        net|network
        lat|latitude            lon|long|longitude
        elev|elevation|elev_m   burial|depth_m
        dtP|corr_p              dtS|corr_s     ml_corr

    Elevation is assumed to be in metres unless the header says ``elev_km``.
    """
    if hasattr(data, "getbuffer"):
        text = bytes(data.getbuffer()).decode("utf-8", "replace")
    elif hasattr(data, "read"):
        raw = data.read()
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    elif isinstance(data, (str, os.PathLike)) and os.path.exists(str(data)):
        with open(str(data), "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    else:
        text = str(data)

    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return {}
    delim = "," if lines[0].count(",") >= 1 else None
    rows = list(csv.reader(lines, delimiter=delim) if delim else
                (ln.split() for ln in lines))
    header = [h.strip().lower() for h in rows[0]]

    def find(*names, default=None):
        for n in names:
            if n in header:
                return header.index(n)
        return default

    i_code = find("code", "sta", "station", "name")
    if i_code is None:                     # headerless file: assume a fixed order
        header = ["code", "lat", "lon", "elev"]
        rows = [header] + rows
        i_code = 0
    i_net = find("net", "network")
    i_lat = find("lat", "latitude")
    i_lon = find("lon", "long", "longitude")
    i_elev = find("elev", "elevation", "elev_m", "elevation_m", "elev_km")
    elev_in_km = i_elev is not None and header[i_elev].endswith("_km")
    i_bur = find("burial", "burial_m", "depth_m")
    i_dtp = find("dtp", "corr_p", "p_corr")
    i_dts = find("dts", "corr_s", "s_corr")
    i_ml = find("ml_corr", "mlcorr", "ml")

    out: Dict[str, Station] = {}
    for row in rows[1:]:
        if not row or i_lat is None or i_lon is None or len(row) <= max(
                x for x in (i_code, i_lat, i_lon) if x is not None):
            continue
        try:
            code = str(row[i_code]).strip()
            s = Station(
                code=code,
                network=str(row[i_net]).strip() if i_net is not None and len(row) > i_net else "",
                latitude=float(row[i_lat]),
                longitude=float(row[i_lon]),
                elevation_m=(float(row[i_elev]) * (1000.0 if elev_in_km else 1.0))
                if i_elev is not None and len(row) > i_elev and row[i_elev] not in ("", "-") else 0.0,
                burial_m=float(row[i_bur]) if i_bur is not None and len(row) > i_bur
                and row[i_bur] not in ("", "-") else 0.0,
                source="table",
            )
            if i_dtp is not None and len(row) > i_dtp and row[i_dtp] not in ("", "-"):
                s.corrections_s["P"] = float(row[i_dtp])
            if i_dts is not None and len(row) > i_dts and row[i_dts] not in ("", "-"):
                s.corrections_s["S"] = float(row[i_dts])
            if i_ml is not None and len(row) > i_ml and row[i_ml] not in ("", "-"):
                s.magnitude_corrections["ML"] = float(row[i_ml])
            out[code] = s
        except Exception:
            continue
    return out


# ==========================================================================
#  The project
# ==========================================================================
@dataclass
class LocationProject:
    """A directory-backed earthquake-location project."""

    path: str = ""
    name: str = "Untitled"
    author: str = ""
    description: str = ""
    created: str = ""
    modified: str = ""
    format_version: str = PROJECT_FORMAT_VERSION
    software_version: str = SOFTWARE_VERSION

    stations: Dict[str, Station] = field(default_factory=dict)
    velocity_model: Optional[LayeredVelocityModel] = None
    defaults: Dict[str, Any] = field(default_factory=dict)
    history: List[str] = field(default_factory=list)

    # ---- volatile working state (never written to project.json) ----
    stream: Any = None
    inventory: Any = None
    picks: List[Pick] = field(default_factory=list)
    current_event_id: str = ""
    origins: List[Origin] = field(default_factory=list)
    magnitudes: List[Magnitude] = field(default_factory=list)

    # ------------------------------------------------------------ create
    @classmethod
    def create(
        cls,
        directory: str,
        name: str,
        author: str = "",
        description: str = "",
        velocity_model: Optional[Dict[str, Any] | LayeredVelocityModel] = None,
    ) -> "LocationProject":
        """Create a new project directory (or adopt an existing empty one)."""
        root = directory if directory.endswith(".eqproj") else os.path.join(
            directory, f"{_slug(name)}.eqproj")
        os.makedirs(os.path.join(root, "events"), exist_ok=True)
        os.makedirs(os.path.join(root, "exports"), exist_ok=True)
        now = _now()
        p = cls(
            path=root, name=name, author=author, description=description,
            created=now, modified=now,
        )
        if velocity_model is not None:
            p.velocity_model = (velocity_model if isinstance(velocity_model, LayeredVelocityModel)
                                else model_from_dict(velocity_model))
        p.history.append(f"{now}  project created by {author or 'unknown'}")
        p.save()
        return p

    # -------------------------------------------------------------- open
    @classmethod
    def open(cls, path: str) -> "LocationProject":
        root = path if path.endswith(".eqproj") else path
        manifest = os.path.join(root, "project.json")
        if not os.path.exists(manifest):
            raise FileNotFoundError(f"no project.json in {root}")
        with open(manifest, "r", encoding="utf-8") as fh:
            man = json.load(fh)

        p = cls(
            path=root,
            name=man.get("name", "Untitled"),
            author=man.get("author", ""),
            description=man.get("description", ""),
            created=man.get("created", ""),
            modified=man.get("modified", ""),
            format_version=man.get("format_version", "1.0"),
            software_version=man.get("software_version", ""),
            defaults=man.get("defaults", {}),
            history=man.get("history", []),
        )

        vm = os.path.join(root, "velocity_model.json")
        if os.path.exists(vm):
            with open(vm, "r", encoding="utf-8") as fh:
                p.velocity_model = model_from_dict(json.load(fh))

        sc = os.path.join(root, "stations.csv")
        if os.path.exists(sc):
            p.stations = stations_from_table(sc)
        # station corrections and flags live in a side-car so the CSV stays simple
        extra = os.path.join(root, "station_extra.json")
        if os.path.exists(extra):
            with open(extra, "r", encoding="utf-8") as fh:
                for code, d in json.load(fh).items():
                    if code in p.stations:
                        s = p.stations[code]
                        s.corrections_s.update(d.get("corrections_s", {}))
                        s.magnitude_corrections.update(d.get("magnitude_corrections", {}))
                        s.use = bool(d.get("use", True))
                        s.source = d.get("source", s.source)
                        s.channels = d.get("channels", s.channels)
                        s.meta.update(d.get("meta", {}))

        inv_path = os.path.join(root, "inventory.xml")
        if os.path.exists(inv_path) and read_inventory is not None:
            try:
                p.inventory = read_inventory(inv_path)
            except Exception:
                p.inventory = None
        return p

    # -------------------------------------------------------------- save
    def save(self) -> str:
        """Write the manifest, velocity model, station table and inventory."""
        if not self.path:
            raise ValueError("project has no path; use LocationProject.create first")
        os.makedirs(os.path.join(self.path, "events"), exist_ok=True)
        os.makedirs(os.path.join(self.path, "exports"), exist_ok=True)
        self.modified = _now()

        man = {
            "format_version": PROJECT_FORMAT_VERSION,
            "software_version": SOFTWARE_VERSION,
            "name": self.name,
            "author": self.author,
            "description": self.description,
            "created": self.created,
            "modified": self.modified,
            "defaults": _jsonable(self.defaults),
            "history": self.history[-500:],
            "n_stations": len(self.stations),
            "n_events": len(self.list_events()),
        }
        _atomic_write(os.path.join(self.path, "project.json"),
                      json.dumps(man, indent=2))

        if self.velocity_model is not None:
            _atomic_write(os.path.join(self.path, "velocity_model.json"),
                          json.dumps(model_to_dict(self.velocity_model), indent=2))

        self._write_stations()

        if self.inventory is not None:
            try:
                self.inventory.write(os.path.join(self.path, "inventory.xml"),
                                     format="STATIONXML")
            except Exception:
                pass
        return self.path

    def _write_stations(self) -> None:
        rows = ["code,net,lat,lon,elev_m,burial_m,dtP,dtS,ml_corr,use,site"]
        extra: Dict[str, Any] = {}
        for code in sorted(self.stations):
            s = self.stations[code]
            rows.append(
                f"{s.code},{s.network},{s.latitude:.6f},{s.longitude:.6f},"
                f"{s.elevation_m:.1f},{s.burial_m:.1f},"
                f"{s.corrections_s.get('P', 0.0):.4f},{s.corrections_s.get('S', 0.0):.4f},"
                f"{s.magnitude_corrections.get('ML', 0.0):.4f},"
                f"{int(bool(s.use))},\"{s.site_name}\""
            )
            extra[code] = {
                "corrections_s": s.corrections_s,
                "magnitude_corrections": s.magnitude_corrections,
                "use": bool(s.use),
                "channels": list(s.channels),
                "source": s.source,
                "meta": _jsonable(s.meta),
            }
        _atomic_write(os.path.join(self.path, "stations.csv"), "\n".join(rows) + "\n")
        _atomic_write(os.path.join(self.path, "station_extra.json"),
                      json.dumps(extra, indent=1))

    # ------------------------------------------------------------ events
    def events_dir(self) -> str:
        return os.path.join(self.path, "events")

    def list_events(self) -> List[str]:
        d = self.events_dir()
        if not os.path.isdir(d):
            return []
        return sorted(
            name for name in os.listdir(d)
            if os.path.isfile(os.path.join(d, name, "event.json"))
        )

    def save_event(
        self,
        event_id: Optional[str] = None,
        save_waveforms: bool = True,
        notes: str = "",
        update_catalog: bool = True,
    ) -> str:
        """Persist the current picks, origins and magnitudes as an event."""
        eid = event_id or self.current_event_id or self.suggest_event_id()
        self.current_event_id = eid
        edir = os.path.join(self.events_dir(), eid)
        os.makedirs(edir, exist_ok=True)

        ev = Event(
            event_id=eid,
            origin=self.origins[0] if self.origins else None,
            alternative_origins=self.origins[1:] if len(self.origins) > 1 else [],
            magnitudes=list(self.magnitudes),
            picks=list(self.picks),
            meta={
                "saved": _now(),
                "software_version": SOFTWARE_VERSION,
                "velocity_model": model_to_dict(self.velocity_model)
                if self.velocity_model else None,
                "velocity_model_fingerprint": self.velocity_model.fingerprint()
                if self.velocity_model else None,
                "n_traces": len(self.stream) if self.stream is not None else 0,
            },
        )
        _atomic_write(os.path.join(edir, "event.json"),
                      json.dumps(ev.to_dict(), indent=2))
        if notes:
            _atomic_write(os.path.join(edir, "notes.md"), notes)
        if save_waveforms and self.stream is not None and len(self.stream):
            try:
                self.stream.write(os.path.join(edir, "waveforms.mseed"), format="MSEED")
            except Exception:
                # SAC files with unusual encodings occasionally refuse MiniSEED
                try:
                    self.stream.write(os.path.join(edir, "waveforms.pickle"),
                                      format="PICKLE")
                except Exception:
                    pass

        self.history.append(f"{_now()}  saved event {eid}")
        # Rebuilding the catalogue re-reads every event ever saved, so doing it
        # inside each save makes a batch run quadratic: by a hundred events it
        # costs more than locating one.  A caller saving many events in a row
        # passes update_catalog=False and calls write_catalog() once at the end.
        if update_catalog:
            self.write_catalog()
        self.save()
        return edir

    def read_event(self, event_id: str, load_waveforms: bool = False) -> Event:
        """Read a saved event **without** touching the working session.

        :meth:`load_event` replaces the picks, origins and magnitudes currently
        in hand, which is right when the analyst asks for that event and wrong
        when they are only looking.  Reviewing a catalogue means opening one
        event after another to see what was picked and what came out; if each
        look discarded the event being worked on, the review would cost the
        work.  This returns a detached :class:`Event` instead, and the stream
        alongside it when asked, so a caller can display everything and decide
        afterwards whether to adopt it.
        """
        edir = os.path.join(self.events_dir(), event_id)
        with open(os.path.join(edir, "event.json"), "r", encoding="utf-8") as fh:
            d = json.load(fh)

        picks = [Pick.from_dict(p) for p in d.get("picks", [])]
        origins = []
        for od in ([d.get("origin")] if d.get("origin") else []) + d.get("alternative_origins", []):
            if od:
                origins.append(_origin_from_dict(od))
        mags = [_magnitude_from_dict(m) for m in d.get("magnitudes", [])]

        ev = Event(event_id=event_id, origin=origins[0] if origins else None,
                   alternative_origins=origins[1:], magnitudes=mags, picks=picks,
                   comments=list(d.get("comments", [])),
                   meta=d.get("meta", {}))

        if load_waveforms and read is not None:
            for fn in ("waveforms.mseed", "waveforms.pickle"):
                fp = os.path.join(edir, fn)
                if os.path.exists(fp):
                    try:
                        ev.meta = dict(ev.meta)
                        ev.meta["_stream"] = read(fp)
                        break
                    except Exception:
                        continue
        return ev

    def event_directory(self, event_id: str) -> str:
        return os.path.join(self.events_dir(), event_id)

    def load_event(self, event_id: str, load_waveforms: bool = True) -> Event:
        """Read a saved event and make it the working session."""
        ev = self.read_event(event_id, load_waveforms=False)
        origins = ([ev.origin] if ev.origin else []) + list(ev.alternative_origins)

        self.current_event_id = event_id
        self.picks = list(ev.picks)
        self.origins = origins
        self.magnitudes = list(ev.magnitudes)

        if load_waveforms and read is not None:
            edir = os.path.join(self.events_dir(), event_id)
            for fn in ("waveforms.mseed", "waveforms.pickle"):
                fp = os.path.join(edir, fn)
                if os.path.exists(fp):
                    try:
                        self.stream = read(fp)
                        break
                    except Exception:
                        continue
        return ev

    def update_event(
        self,
        event_id: str,
        picks: Optional[List[Pick]] = None,
        origin: Optional[Origin] = None,
        alternative_origins: Optional[List[Origin]] = None,
        magnitudes: Optional[List[Magnitude]] = None,
        note: str = "",
    ) -> str:
        """Change parts of a saved event in place, leaving the rest alone.

        Only the sections named are replaced, so revising the picks after a
        review does not silently discard the waveforms, the magnitudes or the
        record of which velocity model produced the solution.  Everything the
        event was saved with that is not passed here survives untouched.
        """
        edir = os.path.join(self.events_dir(), event_id)
        path = os.path.join(edir, "event.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"no saved event {event_id} in {self.path}")
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)

        if picks is not None:
            d["picks"] = [p.to_dict() for p in picks]
        if origin is not None:
            d["origin"] = origin.to_dict()
        if alternative_origins is not None:
            d["alternative_origins"] = [o.to_dict() for o in alternative_origins]
        if magnitudes is not None:
            d["magnitudes"] = [m.to_dict() for m in magnitudes]

        meta = dict(d.get("meta", {}))
        history = list(meta.get("revisions", []))
        history.append({"when": _now(), "note": note or "edited in the event inspector"})
        meta["revisions"] = history[-50:]
        meta["modified"] = _now()
        d["meta"] = _jsonable(meta)

        _atomic_write(path, json.dumps(d, indent=2))
        self.history.append(f"{_now()}  updated event {event_id}"
                            + (f" ({note})" if note else ""))
        self.write_catalog()
        self.save()
        return path

    def delete_event(self, event_id: str) -> None:
        edir = os.path.join(self.events_dir(), event_id)
        if os.path.isdir(edir):
            shutil.rmtree(edir)
            self.history.append(f"{_now()}  deleted event {event_id}")
            self.write_catalog()

    def suggest_event_id(self) -> str:
        """Event id from the earliest pick, or from the current time."""
        if self.picks:
            times = [p.time for p in self.picks if p.time is not None]
            if times:
                t = min(times)
                return t.strftime("%Y%m%d_%H%M%S")
        return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # ----------------------------------------------------------- catalog
    def write_catalog(self) -> str:
        """Regenerate ``catalog.csv`` from every saved event."""
        header = [
            "event_id", "origin_time_utc", "latitude", "longitude", "depth_km",
            "erh_km", "erz_km", "time_unc_s", "rms_s", "gap_deg", "sec_gap_deg",
            "dmin_km", "n_picks", "n_p", "n_s", "quality", "depth_type",
            "Mw", "Mw_unc", "M0_Nm", "ML", "ML_unc", "Md", "mb", "method",
        ]
        lines = [",".join(header)]
        for eid in self.list_events():
            try:
                with open(os.path.join(self.events_dir(), eid, "event.json"),
                          "r", encoding="utf-8") as fh:
                    d = json.load(fh)
            except Exception:
                continue
            o = d.get("origin") or {}
            mags = {m.get("magnitude_type"): m for m in d.get("magnitudes", [])}

            def g(dd, k, fmt="{:.4f}"):
                v = dd.get(k)
                try:
                    return fmt.format(float(v))
                except Exception:
                    return ""

            row = [
                eid, str(o.get("time", "")),
                g(o, "latitude"), g(o, "longitude"), g(o, "depth_km", "{:.3f}"),
                g(o, "erh_km", "{:.3f}"), g(o, "erz_km", "{:.3f}"),
                g(o, "time_uncertainty_s", "{:.3f}"), g(o, "rms_s", "{:.4f}"),
                g(o, "azimuthal_gap_deg", "{:.1f}"), g(o, "secondary_gap_deg", "{:.1f}"),
                g(o, "min_distance_km", "{:.2f}"),
                str(o.get("n_picks_used", "")), str(o.get("n_p", "")), str(o.get("n_s", "")),
                str(o.get("quality_code", "")), str(o.get("depth_type", "")),
                g(mags.get("Mw", {}), "value", "{:.2f}"),
                g(mags.get("Mw", {}), "uncertainty", "{:.2f}"),
                g(mags.get("Mw", {}), "moment_nm", "{:.4e}"),
                g(mags.get("ML", {}), "value", "{:.2f}"),
                g(mags.get("ML", {}), "uncertainty", "{:.2f}"),
                g(mags.get("Md", {}), "value", "{:.2f}"),
                g(mags.get("mb", {}), "value", "{:.2f}"),
                '"' + str(o.get("method", "")).replace('"', "'") + '"',
            ]
            lines.append(",".join(row))
        path = os.path.join(self.path, "catalog.csv")
        _atomic_write(path, "\n".join(lines) + "\n")
        return path

    def read_catalog(self) -> List[Dict[str, str]]:
        path = os.path.join(self.path, "catalog.csv")
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    # ------------------------------------------------------- convenience
    def merge_stations(self, new: Dict[str, Station], overwrite: bool = False) -> int:
        """Add or complete station records, respecting source precedence.

        A record read from StationXML is authoritative: it overrides
        coordinates that were scraped from SAC headers, because a header can
        be wrong, truncated, or simply absent, whereas an inventory is the
        network operator's own statement of where the instrument is.  A record
        the analyst edited by hand outranks everything.

        Manual edits to travel-time and magnitude corrections, and the ``use``
        flag, are always preserved -- those are the analyst's decisions, not
        metadata.  ``overwrite=True`` forces the incoming record to win
        regardless of source.

        Returns the number of records added or changed.
        """
        n = 0
        for code, s in new.items():
            old = self.stations.get(code)
            if old is None:
                self.stations[code] = s
                n += 1
                continue

            wins = overwrite or s.rank > old.rank or (
                s.rank == old.rank and not old.has_coordinates() and s.has_coordinates()
            )
            changed = False

            if wins and s.has_coordinates():
                if (abs(old.latitude - s.latitude) > 1e-9
                        or abs(old.longitude - s.longitude) > 1e-9
                        or abs(old.elevation_m - s.elevation_m) > 1e-6):
                    changed = True
                old.latitude, old.longitude = s.latitude, s.longitude
                old.elevation_m, old.burial_m = s.elevation_m, s.burial_m
                old.source = s.source
                old.use = True
                old.meta.pop("note", None)
            elif (not old.has_coordinates()) and s.has_coordinates():
                old.latitude, old.longitude = s.latitude, s.longitude
                old.elevation_m, old.burial_m = s.elevation_m, s.burial_m
                old.source = s.source
                old.use = True
                old.meta.pop("note", None)
                changed = True

            if s.network and not old.network:
                old.network = s.network
            if s.site_name and not old.site_name:
                old.site_name = s.site_name
            for ch in s.channels:
                if ch not in old.channels:
                    old.channels.append(ch)
                    changed = True
            for k, v in (s.meta or {}).items():
                old.meta.setdefault(k, v)

            if changed:
                n += 1
        return n

    def stations_with_data(self) -> Dict[str, Station]:
        """Stations that actually have waveforms loaded or picks made on them.

        The full inventory is always kept -- a station with no data today may
        have data tomorrow, and its coordinates are worth holding on to -- but
        an operator wants to see the stations in play, not the whole network.
        Falls back to the full table when nothing is loaded yet.
        """
        codes = set()
        if self.stream is not None:
            codes |= {tr.stats.station for tr in self.stream}
        codes |= {p.station for p in self.picks}
        if not codes:
            return dict(self.stations)
        return {c: s for c, s in self.stations.items() if c in codes}

    def network_geometry(self) -> Dict[str, float]:
        """Aperture and centroid of the stations that carry data.

        Used to size the search volume and to decide whether a flat-Earth
        travel-time engine is still defensible -- both of which depend on the
        recording geometry, never on which part of the world it is in.
        """
        from .geodesy import geodetic_distance_az

        pts = [(s.latitude, s.longitude) for s in self.stations_with_data().values()
               if s.has_coordinates()]
        if not pts:
            return {"n": 0, "aperture_km": float("nan"),
                    "radius_km": float("nan"), "lat": float("nan"),
                    "lon": float("nan")}
        lat0 = sum(p[0] for p in pts) / len(pts)
        lon0 = sum(p[1] for p in pts) / len(pts)
        radii = [geodetic_distance_az(lat0, lon0, la, lo)[0] for la, lo in pts]
        return {"n": len(pts), "aperture_km": 2.0 * max(radii),
                "radius_km": max(radii), "lat": lat0, "lon": lon0}

    def stations_without_coordinates(self) -> List[str]:
        return [c for c, s in self.stations.items() if not s.has_coordinates()]

    def summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "author": self.author,
            "created": self.created,
            "modified": self.modified,
            "stations": len(self.stations),
            "stations_without_coordinates": len(self.stations_without_coordinates()),
            "events": len(self.list_events()),
            "velocity_model": self.velocity_model.name if self.velocity_model else None,
            "traces_loaded": len(self.stream) if self.stream is not None else 0,
            "picks": len(self.picks),
            "format_version": self.format_version,
        }


# ==========================================================================
#  helpers
# ==========================================================================
def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(text: str) -> str:
    keep = "-_"
    return "".join(c if (c.isalnum() or c in keep) else "_" for c in text).strip("_") or "project"


def _atomic_write(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if UTCDateTime is not None and isinstance(obj, UTCDateTime):
        return str(obj)
    return obj


def _origin_from_dict(d: Dict[str, Any]) -> Origin:
    kw = {k: v for k, v in d.items()
          if k in Origin.__dataclass_fields__ and k not in
          ("covariance_xyz", "ellipsoid_vectors", "residuals", "time", "diagnostics")}
    o = Origin(latitude=float(d.get("latitude", 0.0)),
               longitude=float(d.get("longitude", 0.0)),
               depth_km=float(d.get("depth_km", 0.0)),
               time=UTCDateTime(d["time"]) if d.get("time") and UTCDateTime else None)
    for k, v in kw.items():
        if k in ("latitude", "longitude", "depth_km"):
            continue
        setattr(o, k, v)
    if d.get("covariance_xyz") is not None:
        o.covariance_xyz = np.asarray(d["covariance_xyz"], dtype=float)
    if d.get("ellipsoid_vectors") is not None:
        o.ellipsoid_vectors = np.asarray(d["ellipsoid_vectors"], dtype=float)
    o.diagnostics = d.get("diagnostics", {}) or {}
    o.residuals = [
        StationResidual(
            station=r.get("station", ""), phase=r.get("phase", ""),
            observed=UTCDateTime(r["observed"]) if r.get("observed") and UTCDateTime else None,
            predicted=UTCDateTime(r["predicted"]) if r.get("predicted") and UTCDateTime else None,
            residual_s=float(r.get("residual_s", np.nan)),
            weight=float(r.get("weight", 0.0)), sigma_s=float(r.get("sigma_s", np.nan)),
            distance_km=float(r.get("distance_km", np.nan)),
            azimuth_deg=float(r.get("azimuth_deg", np.nan)),
            takeoff_deg=float(r.get("takeoff_deg", np.nan)),
            branch=r.get("branch", ""), used=bool(r.get("used", True)),
        )
        for r in d.get("residuals", [])
    ]
    return o


def _magnitude_from_dict(d: Dict[str, Any]) -> Magnitude:
    return Magnitude(
        magnitude_type=d.get("magnitude_type", "?"),
        value=float(d.get("value", np.nan)),
        uncertainty=float(d.get("uncertainty", np.nan)),
        station_count=int(d.get("station_count", 0)),
        station_magnitudes=d.get("station_magnitudes", []),
        method=d.get("method", ""),
        scale_reference=d.get("scale_reference", ""),
        moment_nm=d.get("moment_nm"),
        moment_uncertainty_nm=d.get("moment_uncertainty_nm"),
        diagnostics=d.get("diagnostics", {}) or {},
    )
