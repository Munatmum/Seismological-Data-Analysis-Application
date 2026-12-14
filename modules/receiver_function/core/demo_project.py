"""
Offline demo project generator.

Fabricates a small but complete dataset -- three-component miniSEED records with a
``traces.json`` manifest -- from a known crustal model, so that the whole workflow
(ingest, deconvolve, review, H-kappa, export) can be run end to end with no network
access and no real data. Because the crust is known, the demo also doubles as a
self-check: H-kappa on the demo project must return the model that generated it.

The waveforms are built by the same route as the deconvolution tests: a delta-spike
impulse response at the ray-theoretical phase delays, convolved with a source wavelet.
Each event gets its own wavelet frequency and noise realisation, so the deconvolution
has something real to remove and the QC thresholds have something to reject.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .rf_db import RFProject
from .rf_import import ingest_trace_bundle, write_manifest
from .synthetics import LayeredModel, synthetic_zr

__all__ = ["DemoStation", "DemoSpec", "build_demo_bundle", "create_demo_project"]


@dataclass
class DemoStation:
    """One synthetic station, with its own crust so a map has something to show."""

    network: str
    station: str
    latitude: float
    longitude: float
    h_km: float = 35.0
    vs: float = 3.6
    kappa: float = 1.75

    @property
    def code(self) -> str:
        return f"{self.network}.{self.station}"

    def model(self) -> LayeredModel:
        return LayeredModel.single_crust(self.h_km, self.vs * self.kappa, self.kappa)


@dataclass
class DemoSpec:
    """What the demo dataset contains."""

    stations: List[DemoStation] = field(default_factory=lambda: [
        DemoStation("XD", "DEMO1", 17.60, 42.75, h_km=32.0, vs=3.55, kappa=1.74),
        DemoStation("XD", "DEMO2", 17.95, 43.10, h_km=38.0, vs=3.65, kappa=1.78),
    ])
    n_events: int = 14
    dt: float = 0.05
    #: Long enough that the default preprocessing window (-10 to +120 s around P) fits
    #: inside the record with margin; a shorter record would be refused by prepare_record.
    npts: int = 4400
    #: Seconds of record before the theoretical P arrival. Deliberately generous: if the
    #: record began exactly at the requested window start, floating-point rounding in the
    #: trim comparison rejects it, so the demo would fail for a reason unrelated to the
    #: science.
    tshift: float = 40.0
    #: Epicentral distances, not ray parameters: the ray parameter is then taken from
    #: TauP for each distance, so the synthetic, the manifest and the preprocessing all
    #: agree about the slowness and the arrival time. Deriving one from the other by
    #: interpolation is what makes a demo that cannot be preprocessed.
    distance_range_deg: Tuple[float, float] = (33.0, 90.0)
    conversion_gain: float = 3.0
    noise: float = 0.02
    #: A few events are given heavy noise so the QC panel has something to reject.
    n_bad_events: int = 3
    bad_noise: float = 0.6
    seed: int = 20260913

    def validate(self) -> "DemoSpec":
        if not self.stations:
            raise ValueError("the demo needs at least one station")
        if self.n_events < 3:
            raise ValueError("the demo needs at least three events")
        if self.n_bad_events >= self.n_events:
            raise ValueError("n_bad_events must be fewer than n_events")
        return self


def _write_mseed(path: Path, components: Dict[str, np.ndarray], spec: DemoSpec,
                 network: str, station: str, starttime: Any) -> bool:
    """
    Write a three-component miniSEED file. Returns False if ObsPy is unavailable.

    A NumPy fallback is deliberately NOT provided: the point of the demo is to exercise
    the real ingest path, and that reads miniSEED.
    """
    try:
        from obspy import Stream, Trace, UTCDateTime
    except ImportError:
        return False

    traces = []
    for code, data in components.items():
        trace = Trace(data=np.asarray(data, dtype=np.float32))
        trace.stats.network = network
        trace.stats.station = station
        trace.stats.location = ""
        trace.stats.channel = f"BH{code}"
        trace.stats.sampling_rate = 1.0 / spec.dt
        trace.stats.starttime = UTCDateTime(starttime)
        traces.append(trace)
    path.parent.mkdir(parents=True, exist_ok=True)
    Stream(traces).write(str(path), format="MSEED")
    return True


def build_demo_bundle(bundle_dir: str | Path,
                      spec: Optional[DemoSpec] = None) -> Dict[str, Any]:
    """
    Write a synthetic trace bundle: miniSEED files plus ``traces.json``.

    Args:
        bundle_dir: destination directory (created if absent).
        spec: what to generate.

    Returns:
        A report dict with the file count, the ground-truth model per station, and the
        indices of the deliberately noisy events.

    Raises:
        RuntimeError: if ObsPy is not installed, since the bundle format is miniSEED.
    """
    spec = (spec or DemoSpec()).validate()
    bundle = Path(bundle_dir)
    bundle.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(spec.seed)

    try:
        from obspy import UTCDateTime                             # noqa: PLC0415
    except ImportError as exc:                                    # pragma: no cover
        raise RuntimeError("the demo generator needs ObsPy to write miniSEED") from exc

    from .preprocess import theoretical_p_arrival

    distances = np.linspace(spec.distance_range_deg[0], spec.distance_range_deg[1],
                            spec.n_events)
    # Spread back-azimuths as evenly as possible: patchy azimuthal coverage is the
    # commonest reason a real dataset cannot resolve dip, and the demo should not
    # accidentally reproduce that.
    bazs = (np.arange(spec.n_events) * (360.0 / spec.n_events) + 7.0) % 360.0
    bad_indices = set(rng.choice(spec.n_events, size=spec.n_bad_events, replace=False)
                      .tolist())

    entries: List[Dict[str, Any]] = []
    base_time = UTCDateTime(2018, 1, 1, 0, 0, 0)

    for event_index in range(spec.n_events):
        origin = base_time + event_index * 86400.0 * 11.0
        event_id = (f"{origin.year:04d}{origin.month:02d}{origin.day:02d}"
                    f"T{origin.hour:02d}{origin.minute:02d}{origin.second:02d}")
        distance_deg = float(distances[event_index])
        depth_km = float(rng.uniform(15.0, 120.0))
        travel_time, rayp = theoretical_p_arrival(distance_deg, depth_km)
        rayp = float(rayp)
        baz = float(bazs[event_index])
        magnitude = float(rng.uniform(5.6, 7.1))
        noise = spec.bad_noise if event_index in bad_indices else spec.noise
        wavelet_f0 = float(rng.uniform(1.1, 2.0))

        for station in spec.stations:
            z, r, _spikes, truth = synthetic_zr(
                station.model(), rayp=rayp, dt=spec.dt, npts=spec.npts,
                tshift=spec.tshift, wavelet_f0=wavelet_f0,
                conversion_gain=spec.conversion_gain, noise=noise,
                seed=int(rng.integers(0, 2 ** 31)),
            )
            # Invert the ZRT rotation: with T = 0, R = -N cos(baz) - E sin(baz).
            radians = np.radians(baz)
            north = -r * np.cos(radians)
            east = -r * np.sin(radians)

            filename = f"{station.code}.{event_id}.mseed"
            written = _write_mseed(
                bundle / filename, {"Z": z, "N": north, "E": east},
                spec, station.network, station.station,
                # The record starts tshift seconds before the theoretical P arrival, so
                # the synthetic's own time base and TauP's prediction coincide.
                origin + travel_time - spec.tshift,
            )
            if not written:
                raise RuntimeError("the demo generator needs ObsPy to write miniSEED")

            entries.append({
                "file": filename,
                "network": station.network,
                "station": station.station,
                "event_id": event_id,
                "origin_time": str(origin),
                "baz": round(baz, 3),
                "rayp": round(rayp, 5),
                "magnitude": round(magnitude, 2),
                "distance_deg": round(distance_deg, 3),
                "depth_km": round(depth_km, 2),
                "latitude": round(float(rng.uniform(-60.0, 60.0)), 3),
                "longitude": round(float(rng.uniform(-180.0, 180.0)), 3),
                "station_latitude": station.latitude,
                "station_longitude": station.longitude,
                "elevation": 120.0,
                "components": "ZNE",
                "catalog": "synthetic",
            })

    write_manifest(bundle, entries)
    return {
        "bundle_dir": str(bundle),
        "n_files": len(entries),
        "n_events": spec.n_events,
        "n_stations": len(spec.stations),
        "noisy_event_indices": sorted(bad_indices),
        "truth": {s.code: {"H_km": s.h_km, "kappa": s.kappa, "vs": s.vs,
                           "vp": s.vs * s.kappa} for s in spec.stations},
    }


def create_demo_project(
    project_root: str | Path,
    spec: Optional[DemoSpec] = None,
    keep_bundle: bool = True,
) -> Dict[str, Any]:
    """
    Build a demo bundle and ingest it, leaving a project ready to work in.

    Args:
        project_root: where the project directory goes.
        spec: what to generate.
        keep_bundle: keep the intermediate bundle under ``<project>/demo_bundle`` so the
            import panel can be demonstrated on it too.

    Returns:
        A report combining the generator's output with the ingest report, including the
        ground-truth crust per station so a user can check the numbers the pipeline
        produces against the model that made the data.
    """
    root = Path(project_root)
    project = RFProject(root)
    bundle_dir = (root / "demo_bundle") if keep_bundle else (root / "cache" / "_bundle")

    generated = build_demo_bundle(bundle_dir, spec)
    ingest = ingest_trace_bundle(bundle_dir, project, source_label="demo")

    project.write_config({
        "project": {"description": "Synthetic demo project (offline)"},
        # The generated records are already displacement-like synthetics with no
        # instrument response attached, so the project must not ask for one to be
        # removed. Writing it into the snapshot means the demo works end to end in the
        # UI without the user first having to know why response removal would fail.
        "preprocess": {"remove_response": False},
        "demo": {k: v for k, v in generated.items() if k != "truth"},
        "demo_truth": generated["truth"],
    })

    return {
        **generated,
        "project_root": str(root),
        "n_ingested": ingest.n_ingested,
        "n_skipped": ingest.n_skipped,
        "ingest_summary": ingest.summary(),
        "counts": project.counts(),
    }
