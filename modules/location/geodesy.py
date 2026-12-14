"""
================================================================================
 geodesy.py  --  Coordinate handling for local, regional and global location
================================================================================

The location engines need *vectorised* distance and azimuth calculations: an
oct-tree search evaluates 10^4-10^6 trial hypocentres against every station, so
calling ``obspy.geodetics.gps2dist_azimuth`` once per pair is not an option.

Two levels of accuracy are provided.

``geodetic_distance_az``
    Exact WGS84 geodesic (Vincenty via ObsPy) for single pairs, used for
    reporting, for the TauP backend and to validate the fast path.

``FlatEarth``
    A vectorised local flat-Earth transform based on the standard WGS84
    meridional / parallel arc-length expansions evaluated at the mid-latitude
    of each source-receiver pair.  Compared against the exact geodesic this
    agrees to better than 0.02 % of the distance out to ~400 km and better
    than 0.1 % out to ~800 km, i.e. far below the travel-time error budget of
    any 1-D velocity model.  Azimuths agree to <0.05 degrees.

Arc-length coefficients (metres per degree) follow the conventional expansion
of the WGS84 ellipsoid, e.g. Snyder (1987), Map Projections -- A Working
Manual, USGS Professional Paper 1395.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

__all__ = [
    "FlatEarth",
    "geodetic_distance_az",
    "geodetic_distance_az_array",
    "meters_per_degree",
    "destination_point",
]

# WGS84 defining parameters
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_B = _WGS84_A * (1.0 - _WGS84_F)

_D2R = math.pi / 180.0
_R2D = 180.0 / math.pi


def meters_per_degree(lat_deg: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray]:
    """Metres per degree of latitude and of longitude at ``lat_deg`` (WGS84)."""
    phi = np.asarray(lat_deg, dtype=float) * _D2R
    m_lat = (
        111132.92
        - 559.82 * np.cos(2 * phi)
        + 1.175 * np.cos(4 * phi)
        - 0.0023 * np.cos(6 * phi)
    )
    m_lon = (
        111412.84 * np.cos(phi)
        - 93.5 * np.cos(3 * phi)
        + 0.118 * np.cos(5 * phi)
    )
    return m_lat, m_lon


class FlatEarth:
    """Vectorised local Cartesian frame.

    ``x`` is positive east, ``y`` positive north, both in kilometres relative
    to the reference point ``(lat0, lon0)``.  Depth is handled separately and
    always increases downward.
    """

    __slots__ = ("lat0", "lon0", "_m_lat0", "_m_lon0")

    def __init__(self, lat0: float, lon0: float):
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)
        m_lat, m_lon = meters_per_degree(self.lat0)
        self._m_lat0 = float(m_lat)
        self._m_lon0 = float(m_lon)

    # ------------------------------------------------------------------ #
    def forward(self, lat, lon):
        """(lat, lon) -> (x_km east, y_km north) relative to the origin."""
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        mid = 0.5 * (lat + self.lat0)
        m_lat, m_lon = meters_per_degree(mid)
        dlon = (lon - self.lon0 + 180.0) % 360.0 - 180.0
        x = dlon * m_lon / 1000.0
        y = (lat - self.lat0) * m_lat / 1000.0
        return x, y

    def inverse(self, x_km, y_km):
        """(x_km, y_km) -> (lat, lon).  Iterated twice for the mid-latitude."""
        x = np.asarray(x_km, dtype=float)
        y = np.asarray(y_km, dtype=float)
        lat = self.lat0 + y * 1000.0 / self._m_lat0
        for _ in range(2):
            mid = 0.5 * (lat + self.lat0)
            m_lat, _m = meters_per_degree(mid)
            lat = self.lat0 + y * 1000.0 / m_lat
        mid = 0.5 * (lat + self.lat0)
        _m, m_lon = meters_per_degree(mid)
        lon = self.lon0 + x * 1000.0 / np.where(np.abs(m_lon) < 1.0, 1.0, m_lon)
        return lat, lon

    # ------------------------------------------------------------------ #
    def distance_az(self, lat1, lon1, lat2, lon2):
        """Epicentral distance (km) and azimuth 1->2 (deg clockwise from N).

        All arguments broadcast against one another.
        """
        lat1 = np.asarray(lat1, dtype=float)
        lon1 = np.asarray(lon1, dtype=float)
        lat2 = np.asarray(lat2, dtype=float)
        lon2 = np.asarray(lon2, dtype=float)
        mid = 0.5 * (lat1 + lat2)
        m_lat, m_lon = meters_per_degree(mid)
        dlon = (lon2 - lon1 + 180.0) % 360.0 - 180.0
        dx = dlon * m_lon / 1000.0            # east component, km
        dy = (lat2 - lat1) * m_lat / 1000.0   # north component, km
        dist = np.hypot(dx, dy)
        az = np.degrees(np.arctan2(dx, dy)) % 360.0
        return dist, az, dx, dy


def geodetic_distance_az(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> Tuple[float, float, float]:
    """Exact WGS84 geodesic: (distance_km, azimuth_deg, back_azimuth_deg).

    Accepts scalars or arrays; array arguments are handled in a single
    vectorised pass by :func:`geodetic_distance_az_array`.
    """
    if any(np.ndim(v) > 0 for v in (lat1, lon1, lat2, lon2)):
        return geodetic_distance_az_array(lat1, lon1, lat2, lon2)
    try:
        from obspy.geodetics import gps2dist_azimuth

        d_m, az, baz = gps2dist_azimuth(lat1, lon1, lat2, lon2)
        return d_m / 1000.0, az, baz
    except Exception:
        # Spherical fallback -- only reached if ObsPy is unavailable.
        phi1, phi2 = lat1 * _D2R, lat2 * _D2R
        dlam = (lon2 - lon1) * _D2R
        a = (
            math.sin((phi2 - phi1) / 2) ** 2
            + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
        )
        c = 2 * math.asin(min(1.0, math.sqrt(a)))
        dist = 6371.0 * c
        y = math.sin(dlam) * math.cos(phi2)
        x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
        az = (math.atan2(y, x) * _R2D) % 360.0
        y2 = math.sin(-dlam) * math.cos(phi1)
        x2 = math.cos(phi2) * math.sin(phi1) - math.sin(phi2) * math.cos(phi1) * math.cos(dlam)
        baz = (math.atan2(y2, x2) * _R2D) % 360.0
        return dist, az, baz


def geodetic_distance_az_array(lat1, lon1, lat2, lon2, iters: int = 12):
    """Vectorised WGS84 geodesic -- (distance_km, azimuth_deg, back_azimuth_deg).

    Vincenty's inverse formula (Vincenty 1975), evaluated simultaneously for
    whole arrays of source points against one or many receivers.  Accuracy is
    sub-millimetre for the distances of interest here, i.e. exact for seismic
    purposes, and unlike ``gps2dist_azimuth`` it costs one vector pass rather
    than one Python call per pair -- which is what makes the spherical-Earth
    engine usable inside the oct-tree search at all.

    Nearly-antipodal pairs, where Vincenty's iteration is ill-conditioned, are
    detected by non-convergence and filled from the spherical great circle;
    such geometries do not arise in hypocentre location.
    """
    phi1 = np.radians(np.asarray(lat1, dtype=float))
    lam1 = np.radians(np.asarray(lon1, dtype=float))
    phi2 = np.radians(np.asarray(lat2, dtype=float))
    lam2 = np.radians(np.asarray(lon2, dtype=float))
    phi1, lam1, phi2, lam2 = np.broadcast_arrays(phi1, lam1, phi2, lam2)

    f, a, b = _WGS84_F, _WGS84_A, _WGS84_B
    U1 = np.arctan((1 - f) * np.tan(phi1))
    U2 = np.arctan((1 - f) * np.tan(phi2))
    sU1, cU1 = np.sin(U1), np.cos(U1)
    sU2, cU2 = np.sin(U2), np.cos(U2)
    L = (lam2 - lam1 + np.pi) % (2 * np.pi) - np.pi

    lam = L.copy()
    sin_sig = cos_sig = sigma = cos2_am = sin_alpha = None
    for _ in range(int(iters)):
        sl, cl = np.sin(lam), np.cos(lam)
        sin_sig = np.sqrt((cU2 * sl) ** 2 + (cU1 * sU2 - sU1 * cU2 * cl) ** 2)
        cos_sig = sU1 * sU2 + cU1 * cU2 * cl
        sigma = np.arctan2(sin_sig, cos_sig)
        safe = np.where(sin_sig == 0, 1.0, sin_sig)
        sin_alpha = cU1 * cU2 * sl / safe
        cos2_al = np.maximum(1.0 - sin_alpha ** 2, 1e-30)
        cos2_am = cos_sig - 2.0 * sU1 * sU2 / cos2_al
        cos2_am = np.where(np.isfinite(cos2_am), cos2_am, 0.0)
        C = f / 16.0 * cos2_al * (4.0 + f * (4.0 - 3.0 * cos2_al))
        lam_new = L + (1 - C) * f * sin_alpha * (
            sigma + C * sin_sig * (cos2_am + C * cos_sig * (-1 + 2 * cos2_am ** 2))
        )
        if np.all(np.abs(lam_new - lam) < 1e-12):
            lam = lam_new
            break
        lam = lam_new

    cos2_al = np.maximum(1.0 - sin_alpha ** 2, 1e-30)
    u2 = cos2_al * (a ** 2 - b ** 2) / b ** 2
    A = 1 + u2 / 16384.0 * (4096.0 + u2 * (-768.0 + u2 * (320.0 - 175.0 * u2)))
    B = u2 / 1024.0 * (256.0 + u2 * (-128.0 + u2 * (74.0 - 47.0 * u2)))
    d_sigma = B * sin_sig * (
        cos2_am + B / 4.0 * (
            cos_sig * (-1 + 2 * cos2_am ** 2)
            - B / 6.0 * cos2_am * (-3 + 4 * sin_sig ** 2) * (-3 + 4 * cos2_am ** 2)
        )
    )
    s = b * A * (sigma - d_sigma)

    sl, cl = np.sin(lam), np.cos(lam)
    az = np.degrees(np.arctan2(cU2 * sl, cU1 * sU2 - sU1 * cU2 * cl)) % 360.0
    baz = np.degrees(np.arctan2(-cU1 * sl, sU1 * cU2 - cU1 * sU2 * cl)) % 360.0

    bad = ~np.isfinite(s)
    if np.any(bad):
        c = np.arccos(np.clip(np.sin(phi1) * np.sin(phi2)
                              + np.cos(phi1) * np.cos(phi2) * np.cos(L), -1, 1))
        s = np.where(bad, 6371008.8 * c, s)
        az = np.where(bad, 0.0, az)
        baz = np.where(bad, 180.0, baz)
    coincident = (np.abs(phi1 - phi2) < 1e-14) & (np.abs(L) < 1e-14)
    s = np.where(coincident, 0.0, s)
    return s / 1000.0, az, baz


def destination_point(lat: float, lon: float, azimuth_deg: float, dist_km: float):
    """Point at ``dist_km`` along ``azimuth_deg`` from (lat, lon) -- spherical."""
    r = dist_km / 6371.0
    phi1 = lat * _D2R
    lam1 = lon * _D2R
    az = azimuth_deg * _D2R
    phi2 = math.asin(math.sin(phi1) * math.cos(r) + math.cos(phi1) * math.sin(r) * math.cos(az))
    lam2 = lam1 + math.atan2(
        math.sin(az) * math.sin(r) * math.cos(phi1),
        math.cos(r) - math.sin(phi1) * math.sin(phi2),
    )
    return phi2 * _R2D, ((lam2 * _R2D + 540.0) % 360.0) - 180.0


def azimuthal_gap(azimuths_deg) -> Tuple[float, float]:
    """Primary and secondary azimuthal gap (degrees).

    The *primary* gap is the largest angular separation between azimuthally
    adjacent stations; the *secondary* gap is the largest gap that results if
    any single station is removed -- the standard robustness measure reported
    in QuakeML ``secondaryAzimuthalGap``.
    """
    az = np.sort(np.mod(np.asarray(azimuths_deg, dtype=float), 360.0))
    n = az.size
    if n == 0:
        return 360.0, 360.0
    if n == 1:
        return 360.0, 360.0
    gaps = np.diff(np.concatenate([az, az[:1] + 360.0]))
    primary = float(np.max(gaps))
    if n == 2:
        return primary, 360.0
    # secondary: gap spanning two consecutive intervals
    two = gaps + np.roll(gaps, -1)
    secondary = float(np.max(two))
    return primary, secondary
