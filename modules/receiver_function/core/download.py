"""
Data acquisition from FDSN web services.

Everything here is resumable and cached, because a teleseismic receiver-function
dataset is hundreds of requests over hours and the one thing that must never happen is
losing the lot to a dropped connection:

* station metadata is written to ``<project>/cache`` as StationXML and re-read from
  there on subsequent runs;
* a waveform file that already exists and is non-empty is skipped, so re-running the
  same download resumes rather than restarting;
* every failure is recorded per request with its reason and returned in the report, so a
  partial download can be understood and retried selectively instead of being repeated
  blindly.

Selection criteria follow standard teleseismic P receiver-function practice: epicentral
distance 30-95 degrees, so that the P arrival is a steeply incident, isolated first
arrival clear of upper-mantle triplications (below ~30 degrees) and of the core shadow
(beyond ~95 degrees).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .provenance import MODULE_VERSION, ProvenanceStamp
from .rf_db import RFProject, TraceRecord

__all__ = [
    "FDSN_PROVIDERS",
    "CATALOG_PROVIDERS",
    "DownloadParameters",
    "DownloadReport",
    "available_providers",
    "fetch_inventory",
    "fetch_events",
    "download_waveforms",
]

#: Waveform/metadata providers. Names are passed straight to ObsPy's FDSN client, which
#: also accepts any base URL, so this list is a convenience and not a restriction.
FDSN_PROVIDERS: Tuple[str, ...] = ("IRIS", "ORFEUS", "GFZ", "RESIF", "INGV", "ETH",
                                   "BGR", "KOERI", "NCEDC", "SCEDC", "AUSPASS")

#: Event catalogues. GCMT is served through ISC's mirror by ObsPy's "ISC" client;
#: "USGS" is the USGS FDSN event service; "ISC" is the ISC reviewed bulletin. The IRIS
#: (EarthScope) event service is not listed: it was retired on 1 June 2026.
CATALOG_PROVIDERS: Tuple[str, ...] = ("USGS", "ISC", "GFZ", "EMSC")


def available_providers() -> Dict[str, Tuple[str, ...]]:
    return {"waveform": FDSN_PROVIDERS, "catalog": CATALOG_PROVIDERS}


@dataclass
class DownloadParameters:
    """Station, event and waveform selection. Recorded verbatim in provenance."""

    # Stations
    network: str = "IU"
    station: str = "*"
    location: str = "*"
    channel: str = "BH?,HH?"
    waveform_provider: str = "IRIS"
    metadata_provider: Optional[str] = None        # defaults to waveform_provider

    # Events
    catalog_provider: str = "USGS"
    starttime: str = "2015-01-01"
    endtime: str = "2020-01-01"
    min_magnitude: float = 5.5
    max_magnitude: float = 9.5
    min_distance_deg: float = 30.0
    max_distance_deg: float = 95.0
    min_depth_km: float = 0.0
    max_depth_km: float = 700.0
    max_events: int = 500

    # Waveforms
    seconds_before_p: float = 100.0
    seconds_after_p: float = 300.0
    velocity_model: str = "iasp91"
    attach_response: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in (
            "network", "station", "location", "channel", "waveform_provider",
            "metadata_provider", "catalog_provider", "starttime", "endtime",
            "min_magnitude", "max_magnitude", "min_distance_deg", "max_distance_deg",
            "min_depth_km", "max_depth_km", "max_events", "seconds_before_p",
            "seconds_after_p", "velocity_model", "attach_response")}

    def validate(self) -> "DownloadParameters":
        # FDSN services reject spaces in code lists ("II, IU" -> HTTP 400).
        def _clean(text, default):
            parts = [p.strip() for p in str(text or "").replace(";", ",")
                     .replace(" ", ",").split(",")]
            parts = [p for p in parts if p]
            return ",".join(parts) if parts else default
        self.network = _clean(self.network, "*")
        self.station = _clean(self.station, "*")
        self.location = _clean(self.location, "*")
        self.channel = _clean(self.channel, "BH?,HH?")
        if self.max_distance_deg <= self.min_distance_deg:
            raise ValueError("max_distance_deg must exceed min_distance_deg")
        if not (0.0 <= self.min_distance_deg < 180.0):
            raise ValueError("min_distance_deg must lie in [0, 180)")
        if self.max_magnitude <= self.min_magnitude:
            raise ValueError("max_magnitude must exceed min_magnitude")
        if self.seconds_after_p <= 0 or self.seconds_before_p < 0:
            raise ValueError("invalid waveform window")
        if self.min_distance_deg < 28.0 or self.max_distance_deg > 98.0:
            # Not fatal: the user may know what they are doing, but they should be told.
            pass
        return self

    def distance_warnings(self) -> List[str]:
        out: List[str] = []
        if self.min_distance_deg < 28.0:
            out.append(
                f"Minimum distance {self.min_distance_deg:.0f} deg is inside the "
                "upper-mantle triplication range: P is not a clean isolated arrival "
                "below about 30 deg, and the deconvolution will absorb the extra phases.")
        if self.max_distance_deg > 98.0:
            out.append(
                f"Maximum distance {self.max_distance_deg:.0f} deg reaches into the core "
                "shadow, where P amplitudes are small and diffracted.")
        return out


@dataclass
class DownloadReport:
    """What was retrieved, what was skipped, and why."""

    parameters: Dict[str, Any] = field(default_factory=dict)
    n_stations: int = 0
    n_events: int = 0
    n_requested: int = 0
    downloaded: List[Dict[str, Any]] = field(default_factory=list)
    skipped_existing: List[Dict[str, Any]] = field(default_factory=list)
    failures: List[Dict[str, Any]] = field(default_factory=list)
    bytes_written: int = 0
    provenance_id: Optional[int] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def n_downloaded(self) -> int:
        return len(self.downloaded)

    def summary(self) -> str:
        return (f"{self.n_downloaded} new, {len(self.skipped_existing)} already present, "
                f"{len(self.failures)} failed out of {self.n_requested} requests "
                f"({self.bytes_written / 1e6:.1f} MB)")

    def failure_reasons(self) -> Dict[str, int]:
        """Failures grouped by reason, so a systematic problem is obvious at a glance."""
        counts: Dict[str, int] = {}
        for failure in self.failures:
            key = str(failure.get("reason", "unknown"))[:80]
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------------------
# Metadata and events
# ---------------------------------------------------------------------------


def _client(provider: str):
    from obspy.clients.fdsn import Client

    return Client(provider)


def fetch_inventory(params: DownloadParameters, project: RFProject,
                    force_refresh: bool = False) -> Any:
    """
    Station metadata, cached as StationXML inside the project.

    Args:
        params: selection parameters.
        project: destination project (the cache lives in ``<project>/cache``).
        force_refresh: ignore the cache and re-request.

    Returns:
        An ObsPy Inventory.

    Raises:
        RuntimeError: if the request fails and no cached copy exists, with the provider's
            message attached -- an empty inventory would silently produce zero downloads.
    """
    from obspy import read_inventory

    provider = params.metadata_provider or params.waveform_provider
    tag = f"{provider}_{params.network}_{params.station}_{params.channel}".replace("*", "x")
    tag = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in tag)
    cache_path = project.paths.cache / f"stations_{tag}.xml"

    if cache_path.exists() and not force_refresh:
        return read_inventory(str(cache_path))

    try:
        inventory = _client(provider).get_stations(
            network=params.network, station=params.station,
            location=params.location, channel=params.channel,
            starttime=params.starttime, endtime=params.endtime, level="response",
        )
    except Exception as exc:                                     # noqa: BLE001
        if cache_path.exists():
            return read_inventory(str(cache_path))
        raise RuntimeError(
            f"could not retrieve station metadata from {provider}: {exc}") from exc

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    inventory.write(str(cache_path), format="STATIONXML")

    for network in inventory:
        for station in network:
            project.upsert_station(network.code, station.code,
                                   latitude=float(station.latitude),
                                   longitude=float(station.longitude),
                                   elevation=float(station.elevation or 0.0))
    return inventory


def fetch_events(params: DownloadParameters, project: RFProject,
                 latitude: float, longitude: float) -> Any:
    """
    Event catalogue within the distance and magnitude window of one reference point.

    The distance filter is applied by the web service as a radial selection around
    ``(latitude, longitude)``, which is the station or network centroid. Events are
    written to the project catalogue as they arrive.

    Raises:
        RuntimeError: if the catalogue request fails.
    """
    try:
        catalog = _client(params.catalog_provider).get_events(
            starttime=params.starttime, endtime=params.endtime,
            minmagnitude=params.min_magnitude, maxmagnitude=params.max_magnitude,
            latitude=latitude, longitude=longitude,
            minradius=params.min_distance_deg, maxradius=params.max_distance_deg,
            mindepth=params.min_depth_km, maxdepth=params.max_depth_km,
            orderby="time", limit=int(params.max_events),
        )
    except Exception as exc:                                     # noqa: BLE001
        raise RuntimeError(
            f"could not retrieve events from {params.catalog_provider}: {exc}") from exc

    for event in catalog:
        origin = event.preferred_origin() or (event.origins[0] if event.origins else None)
        magnitude = event.preferred_magnitude() or (
            event.magnitudes[0] if event.magnitudes else None)
        if origin is None:
            continue
        project.upsert_event(
            event_id=_event_id(event, origin),
            origin_time=str(origin.time),
            latitude=float(origin.latitude) if origin.latitude is not None else None,
            longitude=float(origin.longitude) if origin.longitude is not None else None,
            depth_km=(float(origin.depth) / 1000.0 if origin.depth is not None else None),
            magnitude=float(magnitude.mag) if magnitude else None,
            mag_type=str(magnitude.magnitude_type) if magnitude else None,
            catalog=params.catalog_provider,
        )
    return catalog


def _event_id(event: Any, origin: Any) -> str:
    """
    A stable, filesystem-safe event identifier.

    Derived from the origin time rather than the provider's resource id, because the same
    earthquake carries different ids at different agencies and the identifier has to be
    the same whichever catalogue the user chose.
    """
    t = origin.time
    return f"{t.year:04d}{t.month:02d}{t.day:02d}T{t.hour:02d}{t.minute:02d}{t.second:02d}"


# ---------------------------------------------------------------------------
# Waveforms
# ---------------------------------------------------------------------------


def _write_station_xml(project: RFProject, inventory: Any, net: str, sta: str) -> None:
    """Write the station's StationXML into its waveform folder.

    The folder ``waveforms/NET.STA/`` then holds the records together with the station
    metadata and instrument response, so it can be uploaded or shared on its own.  The
    file is written only for a station whose folder holds records."""
    folder = project.paths.waveforms / f"{net}.{sta}"
    if not folder.is_dir() or not any(folder.glob("*.mseed")):
        return
    try:
        selected = inventory.select(network=net, station=sta)
        if len(selected):
            selected.write(str(folder / f"{net}.{sta}.xml"), format="STATIONXML")
    except Exception:                                            # noqa: BLE001
        pass


def download_waveforms(
    params: DownloadParameters,
    project: RFProject,
    inventory: Optional[Any] = None,
    catalog: Optional[Any] = None,
    progress: Optional[Any] = None,
) -> DownloadReport:
    """
    Download three-component records around the theoretical P arrival.

    Args:
        params: selection parameters.
        project: destination project.
        inventory: station metadata; fetched (and cached) if omitted.
        catalog: event catalogue; fetched if omitted, centred on the network centroid.
        progress: optional callback ``(fraction, message)``.

    Returns:
        A :class:`DownloadReport`. Existing files are reported as skipped, not
        re-downloaded, so calling this again after an interruption resumes.
    """
    from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

    from .preprocess import theoretical_p_arrival

    params = params.validate()
    report = DownloadReport(parameters=params.as_dict(),
                            warnings=params.distance_warnings())

    if inventory is None:
        inventory = fetch_inventory(params, project)

    stations: List[Tuple[str, str, float, float]] = []
    for network in inventory:
        for station in network:
            stations.append((network.code, station.code,
                             float(station.latitude), float(station.longitude)))
    report.n_stations = len(stations)
    if not stations:
        report.warnings.append("The station query matched nothing; nothing to download.")
        return report

    if catalog is None:
        centre_lat = float(np.mean([s[2] for s in stations]))
        centre_lon = float(np.mean([s[3] for s in stations]))
        catalog = fetch_events(params, project, centre_lat, centre_lon)
    report.n_events = len(catalog)

    stamp = ProvenanceStamp(module="modules.receiver_function.core.download",
                            function="download_waveforms",
                            params=params.as_dict(), version=MODULE_VERSION)
    report.provenance_id = stamp.record(project)

    client = _client(params.waveform_provider)
    total = len(stations) * len(catalog)
    report.n_requested = total
    done = 0

    with project.batch():
        for net, sta, sta_lat, sta_lon in stations:
            net_sta = f"{net}.{sta}"
            for event in catalog:
                done += 1
                project.checkpoint()
                if progress and total:
                    progress(done / total, f"{net_sta} {done}/{total}")

                origin = event.preferred_origin() or (event.origins[0] if event.origins else None)
                if origin is None:
                    report.failures.append({"station": net_sta, "reason": "event has no origin"})
                    continue
                event_id = _event_id(event, origin)
                destination = project.paths.waveform_file(net_sta, event_id)

                if destination.exists() and destination.stat().st_size > 0:
                    report.skipped_existing.append({"station": net_sta, "event_id": event_id})
                    continue

                try:
                    distance_m, azimuth, back_azimuth = gps2dist_azimuth(
                        float(origin.latitude), float(origin.longitude), sta_lat, sta_lon)
                    distance_deg = float(kilometers2degrees(distance_m / 1000.0))
                    if not (params.min_distance_deg <= distance_deg <= params.max_distance_deg):
                        report.failures.append({
                            "station": net_sta, "event_id": event_id,
                            "reason": f"distance {distance_deg:.1f} deg outside the window"})
                        continue

                    depth_km = float(origin.depth or 0.0) / 1000.0
                    travel_time, rayp = theoretical_p_arrival(
                        distance_deg, depth_km, model=params.velocity_model)
                    arrival = origin.time + travel_time

                    stream = client.get_waveforms(
                        network=net, station=sta, location=params.location,
                        channel=params.channel,
                        starttime=arrival - params.seconds_before_p,
                        endtime=arrival + params.seconds_after_p,
                    )
                    if len(stream) < 3:
                        report.failures.append({
                            "station": net_sta, "event_id": event_id,
                            "reason": f"only {len(stream)} component(s) returned"})
                        continue

                    destination.parent.mkdir(parents=True, exist_ok=True)
                    stream.write(str(destination), format="MSEED")
                    size = destination.stat().st_size
                    report.bytes_written += size

                    magnitude = event.preferred_magnitude() or (
                        event.magnitudes[0] if event.magnitudes else None)
                    trace_id = project.add_trace(TraceRecord(
                        network=net, station=sta, event_id=event_id, path=str(destination),
                        sampling_rate=float(stream[0].stats.sampling_rate),
                        npts=int(max(tr.stats.npts for tr in stream)),
                        starttime=str(stream[0].stats.starttime),
                        baz=float(back_azimuth), rayp=float(rayp),
                        distance_deg=distance_deg,
                        magnitude=float(magnitude.mag) if magnitude else None,
                        origin_time=str(origin.time),
                        components="".join(sorted({tr.stats.channel[-1] for tr in stream})),
                        source="fdsn", status="raw",
                    ))
                    report.downloaded.append({
                        "station": net_sta, "event_id": event_id, "trace_id": trace_id,
                        "bytes": size, "distance_deg": round(distance_deg, 2),
                        "baz": round(float(back_azimuth), 2), "rayp": round(float(rayp), 5),
                    })
                except Exception as exc:                             # noqa: BLE001
                    report.failures.append({"station": net_sta, "event_id": event_id,
                                            "reason": f"{type(exc).__name__}: {exc}"})
            _write_station_xml(project, inventory, net, sta)

    if report.n_downloaded == 0 and report.n_requested > 0 and not report.skipped_existing:
        report.warnings.append(
            "Nothing was downloaded. The most common causes are a channel pattern that "
            "does not match the station's channels, a date range outside the station's "
            "operating period, and a provider that does not hold this network's data. "
            "The grouped failure reasons below say which.")
    return report
