"""
Common-conversion-point (CCP) stacking: depth migration and 3-D binning.

Each receiver function is mapped from delay to depth through a 1D model
(:mod:`modules.receiver_function.core.models1d`), and each depth sample is placed at the horizontal
position where the conversion actually happened -- the piercing point -- rather than
beneath the station. Amplitudes from all stations and events that pierce the same cell
are then averaged (Dueker & Sheehan 1997, JGR 102, 8313-8327; Zhu 2000, EPSL 179, 183).

Why the piercing point matters
------------------------------
At 35 km depth a teleseismic conversion occurs 10-20 km from the station, and the offset
grows with both depth and ray parameter. Stacking at the station location therefore
smears any laterally varying interface and biases the apparent depth wherever the
interface dips. The offset is computed from Eq. 2 of :mod:`modules.receiver_function.core.models1d` and
applied along the back-azimuth, which is the direction of the source.

Coverage is not uniform, and the volume records it
--------------------------------------------------
A CCP volume is only as trustworthy as its illumination. Every cell carries its hit
count alongside its amplitude, and :meth:`CCPVolume.masked_amplitude` blanks cells below
a minimum count rather than displaying a bright artefact built from one trace.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models1d import EARTH_RADIUS_KM, VelocityModel1D, load_model

__all__ = [
    "CCPParameters",
    "CCPVolume",
    "PiercingPoint",
    "geodetic_step",
    "piercing_points",
    "build_ccp_volume",
    "export_netcdf",
    "CCPProfile",
    "project_to_profile",
    "build_ccp_profile",
    "best_fit_profile",
    "smooth_profile",
]


@dataclass
class CCPParameters:
    """Grid definition and binning rules."""

    depth_min: float = 0.0
    depth_max: float = 120.0
    depth_step: float = 1.0
    #: Horizontal cell size in degrees. 0.1 deg is about 11 km.
    lat_step: float = 0.1
    lon_step: float = 0.1
    #: Radius (km) within which a piercing point contributes to a cell. Cells are
    #: therefore overlapping smoothing kernels, not exclusive boxes.
    bin_radius_km: float = 25.0
    #: Cells with fewer hits than this are treated as unilluminated.
    min_hits: int = 3
    model_name: str = "iasp91"
    #: Inverse-distance weighting exponent within the bin radius; 0 gives a boxcar.
    distance_weight_power: float = 0.0
    lat_range: Optional[Tuple[float, float]] = None
    lon_range: Optional[Tuple[float, float]] = None

    def depth_axis(self) -> np.ndarray:
        return np.arange(self.depth_min, self.depth_max + 0.5 * self.depth_step,
                         self.depth_step, dtype=float)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "depth_min": self.depth_min, "depth_max": self.depth_max,
            "depth_step": self.depth_step, "lat_step": self.lat_step,
            "lon_step": self.lon_step, "bin_radius_km": self.bin_radius_km,
            "min_hits": self.min_hits, "model_name": self.model_name,
            "distance_weight_power": self.distance_weight_power,
            "lat_range": list(self.lat_range) if self.lat_range else None,
            "lon_range": list(self.lon_range) if self.lon_range else None,
        }

    def validate(self) -> "CCPParameters":
        if self.depth_max <= self.depth_min or self.depth_step <= 0:
            raise ValueError("invalid depth range")
        if self.lat_step <= 0 or self.lon_step <= 0:
            raise ValueError("cell size must be positive")
        if self.bin_radius_km <= 0:
            raise ValueError("bin_radius_km must be positive")
        if self.min_hits < 1:
            raise ValueError("min_hits must be at least 1")
        return self


@dataclass
class PiercingPoint:
    """Where one receiver function's conversions happen, depth by depth."""

    label: str
    depth: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    amplitude: np.ndarray
    rayp: float
    baz: float


@dataclass
class CCPVolume:
    """A migrated amplitude volume with its illumination."""

    latitude: np.ndarray                   # cell centres
    longitude: np.ndarray
    depth: np.ndarray
    amplitude: np.ndarray                  # (n_lat, n_lon, n_depth)
    hits: np.ndarray                       # same shape, integer counts
    parameters: Dict[str, Any] = field(default_factory=dict)
    n_traces: int = 0
    warnings: List[str] = field(default_factory=list)

    def masked_amplitude(self, min_hits: Optional[int] = None) -> np.ndarray:
        """Amplitudes with poorly illuminated cells set to NaN."""
        threshold = int(min_hits if min_hits is not None
                        else self.parameters.get("min_hits", 1))
        return np.where(self.hits >= threshold, self.amplitude, np.nan)

    def depth_section(self, along: str = "latitude", index: Optional[int] = None,
                      min_hits: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        A 2-D slice for plotting.

        Args:
            along: "latitude" to vary latitude at fixed longitude, or "longitude".
            index: which cell to slice at; defaults to the best-illuminated one, which
                is almost always what a user wants to look at first.
            min_hits: illumination threshold for masking.

        Returns:
            ``(axis_values, section)`` with ``section`` shaped (n_axis, n_depth).
        """
        masked = self.masked_amplitude(min_hits)
        if along == "latitude":
            if index is None:
                index = int(np.argmax(self.hits.sum(axis=(0, 2))))
            return self.latitude, masked[:, int(index), :]
        if along == "longitude":
            if index is None:
                index = int(np.argmax(self.hits.sum(axis=(1, 2))))
            return self.longitude, masked[int(index), :, :]
        raise ValueError(f"along must be 'latitude' or 'longitude', got {along!r}")

    def depth_of_extremum(self, depth_window: Tuple[float, float] = (20.0, 70.0),
                          min_hits: Optional[int] = None,
                          polarity: str = "positive") -> np.ndarray:
        """
        Map of the depth of the strongest conversion in a depth window.

        Use it as a first-order interface map, e.g. Moho depth. Cells without enough
        illumination come back as NaN.
        """
        masked = self.masked_amplitude(min_hits)
        lo, hi = depth_window
        sel = (self.depth >= lo) & (self.depth <= hi)
        if not np.any(sel):
            raise ValueError(f"no depths inside {depth_window}")
        block = masked[:, :, sel]
        depths = self.depth[sel]

        if polarity == "negative":
            block = -block
        elif polarity != "positive":
            raise ValueError("polarity must be 'positive' or 'negative'")

        with np.errstate(invalid="ignore"):
            valid = np.any(np.isfinite(block), axis=2)
            filled = np.where(np.isfinite(block), block, -np.inf)
            idx = np.argmax(filled, axis=2)
        return np.where(valid, depths[idx], np.nan)

    @property
    def illuminated_fraction(self) -> float:
        threshold = int(self.parameters.get("min_hits", 1))
        return float(np.mean(self.hits >= threshold))


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def geodetic_step(lat: float, lon: float, azimuth_deg: float,
                  distance_km: float | np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Move from a point along an azimuth by a great-circle distance (spherical Earth).

    Args:
        lat, lon: start point in degrees.
        azimuth_deg: direction to travel, degrees clockwise from north.
        distance_km: distance(s) to travel.

    Returns:
        ``(latitude, longitude)`` in degrees, arrays if ``distance_km`` is an array.
        Longitude is wrapped to (-180, 180].
    """
    phi1 = np.radians(float(lat))
    lam1 = np.radians(float(lon))
    theta = np.radians(float(azimuth_deg))
    delta = np.asarray(distance_km, dtype=float) / EARTH_RADIUS_KM

    sin_phi2 = np.sin(phi1) * np.cos(delta) + np.cos(phi1) * np.sin(delta) * np.cos(theta)
    phi2 = np.arcsin(np.clip(sin_phi2, -1.0, 1.0))
    lam2 = lam1 + np.arctan2(
        np.sin(delta) * np.sin(theta) * np.cos(phi1),
        np.cos(delta) - np.sin(phi1) * sin_phi2,
    )
    lon_out = (np.degrees(lam2) + 180.0) % 360.0 - 180.0
    return np.degrees(phi2), lon_out


def piercing_points(
    rf: np.ndarray,
    time: np.ndarray,
    rayp: float,
    baz: float,
    station_lat: float,
    station_lon: float,
    depths: np.ndarray,
    model: Optional[VelocityModel1D] = None,
    label: str = "",
) -> PiercingPoint:
    """
    Migrate one receiver function to depth and locate each conversion.

    Args:
        rf: amplitudes.
        time: seconds relative to the direct P.
        rayp: ray parameter, s/km.
        baz: back-azimuth in degrees; the conversion points lie in this direction from
            the station, because that is where the incoming ray came from.
        station_lat, station_lon: station position, degrees.
        depths: output depth axis, km.
        model: 1D velocity model; defaults to iasp91.
        label: carried through for provenance.

    Returns:
        A :class:`PiercingPoint`. Amplitudes for depths whose delay falls outside the
        trace come back as NaN, never as zero, so that "no data" and "zero amplitude"
        stay distinguishable in the stack.
    """
    model = model or load_model("iasp91")
    z = np.asarray(depths, dtype=float)

    delays = model.ps_delay(float(rayp), z)
    offsets = model.piercing_offsets(float(rayp), z)

    data = np.asarray(rf, dtype=float)
    t = np.asarray(time, dtype=float)
    if data.size != t.size:
        raise ValueError(f"{data.size} samples but {t.size} times")

    inside = (delays >= t[0]) & (delays <= t[-1])
    amplitude = np.full(z.size, np.nan)
    amplitude[inside] = np.interp(delays[inside], t, data)

    lat, lon = geodetic_step(station_lat, station_lon, baz, offsets)
    return PiercingPoint(label=label, depth=z, latitude=np.atleast_1d(lat),
                         longitude=np.atleast_1d(lon), amplitude=amplitude,
                         rayp=float(rayp), baz=float(baz))


# ---------------------------------------------------------------------------
# Volume assembly
# ---------------------------------------------------------------------------


def build_ccp_volume(
    records: Sequence[Dict[str, Any]],
    params: Optional[CCPParameters] = None,
) -> CCPVolume:
    """
    Migrate and 3-D bin a set of receiver functions.

    Args:
        records: one dict per receiver function with keys ``rf``, ``time``, ``rayp``,
            ``baz``, ``station_lat``, ``station_lon`` and optionally ``label`` and
            ``weight``.
        params: grid and binning rules.

    Returns:
        A :class:`CCPVolume`.

    Raises:
        ValueError: if no records are supplied, or none carry usable geometry -- an
            empty volume would otherwise look like a legitimate null result.
    """
    params = (params or CCPParameters()).validate()
    if not records:
        raise ValueError("CCP stacking requires at least one receiver function")

    model = load_model(params.model_name)
    depths = params.depth_axis()
    warnings: List[str] = []

    points: List[PiercingPoint] = []
    weights: List[float] = []
    skipped = 0
    for i, rec in enumerate(records):
        try:
            lat = float(rec["station_lat"])
            lon = float(rec["station_lon"])
            rayp = float(rec["rayp"])
            baz = float(rec["baz"])
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if not all(np.isfinite([lat, lon, rayp, baz])) or rayp <= 0:
            skipped += 1
            continue

        points.append(piercing_points(
            rec["rf"], rec["time"], rayp, baz, lat, lon, depths, model=model,
            label=str(rec.get("label", f"rf{i}")),
        ))
        weights.append(float(rec.get("weight", 1.0)))

    if skipped:
        warnings.append(f"{skipped} record(s) skipped for missing or invalid geometry "
                        "(station position, ray parameter or back-azimuth).")
    if not points:
        raise ValueError("no receiver function carried usable geometry for CCP stacking")

    all_lat = np.concatenate([p.latitude for p in points])
    all_lon = np.concatenate([p.longitude for p in points])
    lat_lo, lat_hi = (params.lat_range if params.lat_range
                      else (float(np.nanmin(all_lat)), float(np.nanmax(all_lat))))
    lon_lo, lon_hi = (params.lon_range if params.lon_range
                      else (float(np.nanmin(all_lon)), float(np.nanmax(all_lon))))
    # Pad by one cell so edge piercing points are not clipped.
    lat_axis = np.arange(lat_lo - params.lat_step, lat_hi + 1.5 * params.lat_step,
                         params.lat_step)
    lon_axis = np.arange(lon_lo - params.lon_step, lon_hi + 1.5 * params.lon_step,
                         params.lon_step)

    amplitude = np.zeros((lat_axis.size, lon_axis.size, depths.size))
    weight_sum = np.zeros_like(amplitude)
    hits = np.zeros_like(amplitude, dtype=int)

    # Degrees of latitude/longitude within the bin radius, so the search window in cells
    # is correct at any latitude (a degree of longitude shrinks towards the poles).
    km_per_deg_lat = EARTH_RADIUS_KM * np.pi / 180.0
    lat_grid, lon_grid = np.meshgrid(lat_axis, lon_axis, indexing="ij")

    for point, weight in zip(points, weights):
        if weight <= 0:
            continue
        finite = np.isfinite(point.amplitude)
        for k in np.where(finite)[0]:
            plat = float(point.latitude[k] if point.latitude.size > 1 else point.latitude[0])
            plon = float(point.longitude[k] if point.longitude.size > 1 else point.longitude[0])

            d_lat_deg = params.bin_radius_km / km_per_deg_lat
            cos_lat = max(np.cos(np.radians(plat)), 1e-6)
            d_lon_deg = params.bin_radius_km / (km_per_deg_lat * cos_lat)

            i0 = int(np.searchsorted(lat_axis, plat - d_lat_deg, side="left"))
            i1 = int(np.searchsorted(lat_axis, plat + d_lat_deg, side="right"))
            j0 = int(np.searchsorted(lon_axis, plon - d_lon_deg, side="left"))
            j1 = int(np.searchsorted(lon_axis, plon + d_lon_deg, side="right"))
            if i1 <= i0 or j1 <= j0:
                continue

            dy = (lat_grid[i0:i1, j0:j1] - plat) * km_per_deg_lat
            dx = (lon_grid[i0:i1, j0:j1] - plon) * km_per_deg_lat * cos_lat
            dist = np.hypot(dx, dy)
            within = dist <= params.bin_radius_km
            if not np.any(within):
                continue

            if params.distance_weight_power > 0:
                cell_weight = np.where(
                    within,
                    1.0 / (1.0 + dist) ** params.distance_weight_power,
                    0.0,
                )
            else:
                cell_weight = within.astype(float)
            cell_weight = cell_weight * weight

            amplitude[i0:i1, j0:j1, k] += cell_weight * point.amplitude[k]
            weight_sum[i0:i1, j0:j1, k] += cell_weight
            hits[i0:i1, j0:j1, k] += within.astype(int)

    with np.errstate(invalid="ignore", divide="ignore"):
        amplitude = np.where(weight_sum > 0, amplitude / weight_sum, 0.0)

    volume = CCPVolume(
        latitude=lat_axis, longitude=lon_axis, depth=depths,
        amplitude=amplitude, hits=hits,
        parameters=params.as_dict(), n_traces=len(points), warnings=warnings,
    )

    if volume.illuminated_fraction < 0.05:
        volume.warnings.append(
            f"Only {volume.illuminated_fraction:.1%} of cells reach {params.min_hits} "
            "hits. The volume is mostly empty: widen the bin radius, coarsen the grid, "
            "or add stations before interpreting any structure."
        )
    return volume


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_netcdf(volume: CCPVolume, path: str) -> str:
    """
    Write the migrated volume to netCDF (amplitude and hit count).

    Tries ``netCDF4``, then SciPy's NetCDF-3 writer. If neither is installed the volume
    is written as a compressed ``.npz`` instead and the returned path says so, rather
    than failing at the end of a long computation.

    Returns:
        The path actually written.
    """
    lat, lon, dep = volume.latitude, volume.longitude, volume.depth
    amp = np.asarray(volume.amplitude, dtype="float32")
    hit = np.asarray(volume.hits, dtype="int32")

    try:
        import netCDF4                                              # type: ignore

        with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
            ds.createDimension("latitude", lat.size)
            ds.createDimension("longitude", lon.size)
            ds.createDimension("depth", dep.size)
            for name, values, units in (("latitude", lat, "degrees_north"),
                                        ("longitude", lon, "degrees_east"),
                                        ("depth", dep, "km")):
                var = ds.createVariable(name, "f8", (name,))
                var[:] = values
                var.units = units
            a = ds.createVariable("amplitude", "f4",
                                  ("latitude", "longitude", "depth"), zlib=True)
            a[:] = amp
            a.long_name = "CCP-stacked receiver function amplitude"
            h = ds.createVariable("hits", "i4",
                                  ("latitude", "longitude", "depth"), zlib=True)
            h[:] = hit
            h.long_name = "number of contributing piercing points"
            ds.title = "Receiver-function CCP volume"
            for key, value in volume.parameters.items():
                if value is not None:
                    setattr(ds, f"param_{key}", str(value))
            ds.n_traces = int(volume.n_traces)
        return path
    except ImportError:
        pass

    try:
        from scipy.io import netcdf_file                             # type: ignore

        with netcdf_file(path, "w") as ds:
            ds.createDimension("latitude", lat.size)
            ds.createDimension("longitude", lon.size)
            ds.createDimension("depth", dep.size)
            for name, values, units in (("latitude", lat, "degrees_north"),
                                        ("longitude", lon, "degrees_east"),
                                        ("depth", dep, "km")):
                var = ds.createVariable(name, "d", (name,))
                var[:] = values
                var.units = units.encode()
            a = ds.createVariable("amplitude", "f",
                                  ("latitude", "longitude", "depth"))
            a[:] = amp
            h = ds.createVariable("hits", "i",
                                  ("latitude", "longitude", "depth"))
            h[:] = hit
            ds.title = b"Receiver-function CCP volume"
        return path
    except (ImportError, AttributeError):
        pass

    fallback = str(path)
    if fallback.endswith(".nc"):
        fallback = fallback[:-3] + ".npz"
    np.savez_compressed(fallback, latitude=lat, longitude=lon, depth=dep,
                        amplitude=amp, hits=hit,
                        parameters=np.array([str(volume.parameters)]))
    return fallback


# ---------------------------------------------------------------------------
# 2-D profile (cross-section) along an arbitrary great circle
# ---------------------------------------------------------------------------


def _gc_distance_az(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Great-circle distance (radians) and azimuth (radians) from point 1 to points 2."""
    p1, l1 = np.radians(lat1), np.radians(lon1)
    p2, l2 = np.radians(np.asarray(lat2, float)), np.radians(np.asarray(lon2, float))
    dl = l2 - l1
    cosd = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    d = np.arccos(np.clip(cosd, -1.0, 1.0))
    az = np.arctan2(np.sin(dl) * np.cos(p2),
                    np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))
    return d, az


def project_to_profile(lat: np.ndarray, lon: np.ndarray, start: Tuple[float, float],
                       end: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Along-profile and cross-profile distance (km) of points relative to the great circle
    from ``start`` to ``end`` (each ``(lat, lon)``).

    ``along`` is measured from ``start`` towards ``end`` (negative behind ``start``);
    ``across`` is positive to the right of the direction of travel.
    """
    (la0, lo0), (la1, lo1) = start, end
    _d01, az01 = _gc_distance_az(la0, lo0, np.array([la1]), np.array([lo1]))
    d0p, az0p = _gc_distance_az(la0, lo0, lat, lon)
    xt = np.arcsin(np.clip(np.sin(d0p) * np.sin(az0p - az01[0]), -1.0, 1.0))
    with np.errstate(invalid="ignore"):
        at = np.arccos(np.clip(np.cos(d0p) / np.maximum(np.cos(xt), 1e-12), -1.0, 1.0))
    at = np.where(np.cos(az0p - az01[0]) < 0, -at, at)
    return at * EARTH_RADIUS_KM, xt * EARTH_RADIUS_KM


@dataclass
class CCPProfile:
    """A depth cross-section along a great-circle profile, with its illumination."""

    distance: np.ndarray                  # bin centres along the profile, km
    depth: np.ndarray                     # km
    amplitude: np.ndarray                 # (n_distance, n_depth)
    hits: np.ndarray                      # same shape, receiver functions per cell
    start: Tuple[float, float]
    end: Tuple[float, float]
    length_km: float
    half_width_km: float
    stations: List[Dict[str, Any]] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    n_traces: int = 0
    n_used: int = 0
    warnings: List[str] = field(default_factory=list)

    def masked_amplitude(self, min_hits: int = 3) -> np.ndarray:
        return np.where(self.hits >= int(min_hits), self.amplitude, np.nan)


def build_ccp_profile(
    records: Sequence[Dict[str, Any]],
    start: Tuple[float, float],
    end: Tuple[float, float],
    half_width_km: float = 50.0,
    bin_width_km: float = 20.0,
    spacing_km: float = 5.0,
    depth_max: float = 120.0,
    depth_step: float = 0.5,
    model_name: str = "iasp91",
    stations: Optional[Sequence[Dict[str, Any]]] = None,
) -> CCPProfile:
    """
    Common-conversion-point stack onto a vertical plane along a great circle.

    Every receiver function is migrated to depth (Ps delay -> depth with the 1-D model)
    and each depth sample is placed at its piercing point (Dueker & Sheehan 1997).
    Samples whose piercing point lies within ``half_width_km`` of the profile line are
    projected onto it and averaged in overlapping bins ``bin_width_km`` wide, centred
    every ``spacing_km`` along the profile.  Each cell keeps its hit count, so poorly
    illuminated parts of the section can be blanked rather than over-interpreted.

    Args:
        records: one dict per receiver function with ``rf``, ``time``, ``rayp`` (s/km),
            ``baz`` (deg), ``station_lat``, ``station_lon`` and optionally ``label``.
        start, end: profile end points ``(lat, lon)``.
        stations: optional ``[{"code", "lat", "lon"}]`` projected for annotation.

    Raises:
        ValueError: when no receiver function carries usable geometry, or the profile
            has zero length.
    """
    if not records:
        raise ValueError("CCP stacking requires at least one receiver function")
    if half_width_km <= 0 or bin_width_km <= 0 or spacing_km <= 0:
        raise ValueError("half-width, bin width and spacing must be positive")
    length_rad, _ = _gc_distance_az(start[0], start[1], np.array([end[0]]),
                                    np.array([end[1]]))
    length = float(length_rad[0] * EARTH_RADIUS_KM)
    if length < 1.0:
        raise ValueError("the profile start and end points coincide")

    model = load_model(model_name)
    depths = np.arange(0.0, float(depth_max) + 0.5 * depth_step, float(depth_step))
    centres = np.arange(0.0, length + 0.5 * spacing_km, float(spacing_km))
    amp = np.zeros((centres.size, depths.size))
    hits = np.zeros_like(amp, dtype=int)
    half_bin = 0.5 * float(bin_width_km)
    reach = int(np.ceil(half_bin / spacing_km)) + 1
    warnings: List[str] = []
    used = skipped = 0

    for i, rec in enumerate(records):
        try:
            lat, lon = float(rec["station_lat"]), float(rec["station_lon"])
            rayp, baz = float(rec["rayp"]), float(rec["baz"])
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if not all(np.isfinite([lat, lon, rayp, baz])) or rayp <= 0:
            skipped += 1
            continue
        pp = piercing_points(rec["rf"], rec["time"], rayp, baz, lat, lon, depths,
                             model=model, label=str(rec.get("label", f"rf{i}")))
        along, across = project_to_profile(pp.latitude, pp.longitude, start, end)
        ok = (np.isfinite(pp.amplitude) & (np.abs(across) <= half_width_km)
              & (along >= -half_bin) & (along <= length + half_bin))
        if not ok.any():
            continue
        used += 1
        k_idx = np.where(ok)[0]
        a_ok, amp_ok = along[ok], pp.amplitude[ok]
        nearest = np.rint(a_ok / spacing_km).astype(int)
        for o in range(-reach, reach + 1):
            j = nearest + o
            inside = (j >= 0) & (j < centres.size)
            inside &= np.abs(a_ok - j.clip(0, centres.size - 1) * spacing_km) <= half_bin
            if inside.any():
                np.add.at(amp, (j[inside], k_idx[inside]), amp_ok[inside])
                np.add.at(hits, (j[inside], k_idx[inside]), 1)

    if skipped:
        warnings.append(f"{skipped} receiver function(s) skipped for missing geometry.")
    if used == 0:
        raise ValueError("no piercing point falls within the profile swath: move the "
                         "profile closer to the stations or widen the half-width")
    with np.errstate(invalid="ignore", divide="ignore"):
        amp = np.where(hits > 0, amp / np.maximum(hits, 1), 0.0)

    st_rows: List[Dict[str, Any]] = []
    for s in stations or []:
        a, x = project_to_profile(np.array([s["lat"]]), np.array([s["lon"]]), start, end)
        st_rows.append({**dict(s), "along_km": float(a[0]), "across_km": float(x[0])})
    covered = float(np.mean(hits.max(axis=1) >= 3)) if hits.size else 0.0
    if covered < 0.3:
        warnings.append(f"Only {covered:.0%} of the profile is illuminated by at least "
                        "3 receiver functions; most of the section has no data.")
    return CCPProfile(
        distance=centres, depth=depths, amplitude=amp, hits=hits, start=tuple(start),
        end=tuple(end), length_km=length, half_width_km=float(half_width_km),
        stations=st_rows,
        parameters={"half_width_km": half_width_km, "bin_width_km": bin_width_km,
                    "spacing_km": spacing_km, "depth_max": depth_max,
                    "depth_step": depth_step, "model": model_name},
        n_traces=len(records), n_used=used, warnings=warnings)


def best_fit_profile(lats: Sequence[float], lons: Sequence[float],
                     extend_km: float = 50.0) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    A profile through a set of stations: the principal axis of their positions
    (local flat projection), extended by ``extend_km`` beyond the outermost stations.
    A single station gets a north-south line through it.
    """
    lat = np.asarray(lats, float)
    lon = np.asarray(lons, float)
    lat0, lon0 = float(lat.mean()), float(lon.mean())
    kx = EARTH_RADIUS_KM * np.pi / 180.0 * np.cos(np.radians(lat0))
    ky = EARTH_RADIUS_KM * np.pi / 180.0
    xy = np.column_stack([(lon - lon0) * kx, (lat - lat0) * ky])
    if lat.size < 2 or np.allclose(xy, 0):
        direction = np.array([0.0, 1.0])
        lo, hi = -extend_km * 2, extend_km * 2
    else:
        _u, _s, vt = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)
        direction = vt[0] / np.linalg.norm(vt[0])
        if direction[0] < 0 or (abs(direction[0]) < 1e-9 and direction[1] < 0):
            direction = -direction                       # run west -> east (or S -> N)
        proj = xy @ direction
        lo, hi = proj.min() - extend_km, proj.max() + extend_km
    a = xy.mean(axis=0) + lo * direction
    b = xy.mean(axis=0) + hi * direction
    return ((lat0 + a[1] / ky, lon0 + a[0] / kx), (lat0 + b[1] / ky, lon0 + b[0] / kx))


def smooth_profile(prof: CCPProfile, sigma_km: float, fill_km: Optional[float] = None,
                   min_hits: int = 3) -> CCPProfile:
    """
    Lateral smoothing of a CCP section by normalised convolution along the profile.

    Each column is replaced by the hit-weighted Gaussian average of its neighbours
    (``sigma_km``).  The Gaussian has a peak of 1, so a cell's new hit count is the
    weighted number of receiver functions that reach it: well-sampled columns spread
    into gaps up to roughly two to three sigma wide, and wider gaps stay below the
    minimum-hit threshold and remain blank.  The vertical resolution is untouched.

    ``fill_km`` limits the interpolation: a cell is kept only if, at that depth, a
    column with at least ``min_hits`` real receiver functions lies within ``fill_km``
    along the profile.  Without the limit, a station with hundreds of receiver functions
    would paint its structure ~3 sigma into the neighbouring gap.

    This is the usual way regional CCP sections are presented (sparse stations,
    continuous image), but it is an interpolation: the illumination panel shows where
    the section rests on few receiver functions.
    """
    if sigma_km <= 0:
        return prof
    spacing = float(prof.distance[1] - prof.distance[0]) if prof.distance.size > 1 else 1.0
    half = int(np.ceil(3.0 * sigma_km / spacing))
    offsets = np.arange(-half, half + 1) * spacing
    kernel = np.exp(-0.5 * (offsets / sigma_km) ** 2)
    w = prof.hits.astype(float)
    num = np.zeros_like(prof.amplitude)
    den = np.zeros_like(prof.amplitude)
    n = prof.distance.size
    for k, o in zip(kernel, range(-half, half + 1)):
        lo, hi = max(0, -o), min(n, n - o)
        if lo >= hi:
            continue
        num[lo:hi] += k * (prof.amplitude[lo + o:hi + o] * w[lo + o:hi + o])
        den[lo:hi] += k * w[lo + o:hi + o]
    with np.errstate(invalid="ignore", divide="ignore"):
        amp = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    hits = np.rint(den).astype(int)
    if fill_km is not None:
        # distance (along the profile) from each cell to the nearest column that is
        # really illuminated at the same depth: forward and backward sweeps
        real = prof.hits >= int(min_hits)
        dist = np.full(real.shape, np.inf)
        last = np.full(real.shape[1], -np.inf)
        for i in range(n):
            last = np.where(real[i], prof.distance[i], last)
            dist[i] = prof.distance[i] - last
        nxt = np.full(real.shape[1], np.inf)
        for i in range(n - 1, -1, -1):
            nxt = np.where(real[i], prof.distance[i], nxt)
            dist[i] = np.minimum(dist[i], nxt - prof.distance[i])
        hits = np.where(dist <= float(fill_km), hits, 0)
    out = CCPProfile(distance=prof.distance, depth=prof.depth, amplitude=amp,
                     hits=hits, start=prof.start, end=prof.end,
                     length_km=prof.length_km, half_width_km=prof.half_width_km,
                     stations=prof.stations,
                     parameters={**prof.parameters, "smoothing_km": float(sigma_km),
                                 "fill_km": fill_km},
                     n_traces=prof.n_traces, n_used=prof.n_used,
                     warnings=list(prof.warnings))
    return out
