"""
================================================================================
 datamodel.py  --  Typed objects exchanged by the earthquake-location module
================================================================================

Everything the location workflow touches -- stations, phase picks, origins,
magnitudes, the assembled event -- is represented here as a plain dataclass
with explicit units, an unambiguous time base and lossless (de)serialisation.

Design rules
------------
1.  **Times are absolute.**  A pick carries an ``obspy.UTCDateTime``, never a
    number of seconds relative to whichever trace happened to be first in a
    Stream.  Relative times exist only inside the plotting layer.
2.  **Uncertainties are explicit.**  Every pick has a one-standard-deviation
    time uncertainty in seconds.  Quality/weight codes are a *user interface*
    convenience that maps onto that number through a documented table; the
    inversion never sees the code.
3.  **Nothing is silently dropped.**  A pick that is excluded from a location
    keeps ``use = False`` and a reason, so the residual table can show it.
4.  Objects round-trip through ``to_dict`` / ``from_dict`` with JSON-safe
    primitives so a project can be written to disk and reopened years later.

Pick dictionaries in the simple format (relative ``time`` in seconds, ``weight``
0-4, ``polarity`` '+'/'-'/'?') are accepted by :func:`Pick.from_legacy`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from obspy import UTCDateTime
except Exception:  # pragma: no cover
    UTCDateTime = None  # type: ignore

__all__ = [
    "WEIGHT_TO_SIGMA",
    "Station",
    "Pick",
    "Origin",
    "Magnitude",
    "StationResidual",
    "Event",
    "sigma_from_weight",
    "weight_from_sigma",
]


# --------------------------------------------------------------------------
#  Quality code  <->  timing uncertainty
# --------------------------------------------------------------------------
#: HYPOINVERSE / HYPO71-style weight codes mapped to a 1-sigma reading error.
#: Code 4 marks a pick the analyst wants kept on record but excluded from the
#: inversion.  The table is deliberately explicit -- it is reported in the
#: method section of any paper produced with this module.
WEIGHT_TO_SIGMA: Dict[int, float] = {
    0: 0.02,
    1: 0.05,
    2: 0.10,
    3: 0.20,
    4: float("inf"),
}


def sigma_from_weight(code: int, table: Optional[Dict[int, float]] = None) -> float:
    tab = table or WEIGHT_TO_SIGMA
    try:
        return float(tab[int(code)])
    except Exception:
        return float(tab.get(2, 0.10))


def weight_from_sigma(sigma: float, table: Optional[Dict[int, float]] = None) -> int:
    tab = table or WEIGHT_TO_SIGMA
    best, best_d = 2, float("inf")
    for code, s in tab.items():
        if not math.isfinite(s):
            continue
        d = abs(math.log(max(sigma, 1e-6)) - math.log(s))
        if d < best_d:
            best, best_d = int(code), d
    return best


# --------------------------------------------------------------------------
#  Station
# --------------------------------------------------------------------------
@dataclass
class Station:
    """A seismic station with everything the locator and the magnitude codes need."""

    code: str
    network: str = ""
    latitude: float = 0.0
    longitude: float = 0.0
    elevation_m: float = 0.0
    #: Depth of the sensor below the surface, metres (borehole installations).
    burial_m: float = 0.0
    site_name: str = ""
    channels: List[str] = field(default_factory=list)
    #: Static travel-time corrections, seconds, keyed by 'P'/'S'.
    corrections_s: Dict[str, float] = field(default_factory=dict)
    #: Magnitude station corrections, keyed by magnitude type ('ML','Mw',...).
    magnitude_corrections: Dict[str, float] = field(default_factory=dict)
    use: bool = True
    #: Where the coordinates came from.  Precedence when merging is
    #: ``stationxml`` > ``table`` > ``waveform-header``, so an authoritative
    #: inventory always overrides coordinates scraped from SAC headers.
    source: str = "unknown"
    meta: Dict[str, Any] = field(default_factory=dict)

    #: Merge precedence of each source, highest wins.
    SOURCE_RANK = {"manual": 40, "stationxml": 30, "table": 20,
                   "waveform-header": 10, "unknown": 0}

    @property
    def key(self) -> str:
        return f"{self.network}.{self.code}" if self.network else self.code

    @property
    def rank(self) -> int:
        return Station.SOURCE_RANK.get(self.source, 0)

    @property
    def depth_km(self) -> float:
        """Sensor depth below the datum, positive down."""
        return -(self.elevation_m - self.burial_m) / 1000.0

    def has_coordinates(self) -> bool:
        return (
            np.isfinite(self.latitude)
            and np.isfinite(self.longitude)
            and not (abs(self.latitude) < 1e-9 and abs(self.longitude) < 1e-9)
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Station":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_legacy(cls, d: Dict[str, Any]) -> "Station":
        """Accept the loose dictionaries used elsewhere in the application."""
        def pick(*names, default=None):
            for n in names:
                if n in d and d[n] not in (None, ""):
                    return d[n]
            return default

        elev = pick("Elev", "elevation", "elevation_m", "ELEV", default=0.0)
        return cls(
            code=str(pick("Sta", "code", "station", "Code", "sta", default="???")),
            network=str(pick("Net", "network", "net", default="") or ""),
            latitude=float(pick("Lat", "latitude", "lat", default=0.0) or 0.0),
            longitude=float(pick("Lon", "longitude", "lon", default=0.0) or 0.0),
            elevation_m=float(elev or 0.0),
            site_name=str(pick("Site", "site", "description", default="") or ""),
        )


# --------------------------------------------------------------------------
#  Pick
# --------------------------------------------------------------------------
@dataclass
class Pick:
    """A phase arrival reading."""

    station: str
    phase: str                      # 'P', 'S', 'Pg', 'Pn', 'PmP', ...
    time: Any                       # UTCDateTime (absolute)
    uncertainty_s: float = 0.10
    network: str = ""
    location: str = ""
    channel: str = ""
    polarity: str = "?"             # '+', '-', '?'
    onset: str = "e"                # 'i' impulsive, 'e' emergent, 'q' questionable
    weight_code: int = 2
    #: Analyst/algorithm confidence in [0, 1]; ML pickers write their probability.
    confidence: float = 1.0
    author: str = "manual"
    method: str = "manual"          # 'manual', 'phasenet', 'eqtransformer', 'stalta'
    evaluation_mode: str = "manual"  # QuakeML vocabulary: 'manual' | 'automatic'
    snr: Optional[float] = None
    amplitude: Optional[float] = None
    #: False excludes the pick from the inversion but keeps it on record.
    use: bool = True
    exclude_reason: str = ""
    trace_id: str = ""
    created: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    @property
    def phase_type(self) -> str:
        """'P' or 'S' -- the elastic wave type regardless of the branch label."""
        return "S" if str(self.phase).strip().upper().startswith("S") else "P"

    @property
    def key(self) -> str:
        return f"{self.station}.{self.phase}"

    def sigma(self) -> float:
        s = float(self.uncertainty_s)
        return s if np.isfinite(s) and s > 0 else 0.1

    def is_usable(self) -> bool:
        return bool(self.use) and np.isfinite(self.sigma()) and int(self.weight_code) != 4

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["time"] = str(self.time) if self.time is not None else None
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Pick":
        known = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in d.items() if k in known}
        t = kw.get("time")
        if isinstance(t, str) and UTCDateTime is not None:
            kw["time"] = UTCDateTime(t)
        return cls(**kw)

    @classmethod
    def from_legacy(cls, d: Dict[str, Any], reference_time=None) -> "Pick":
        """Convert a pick dictionary in the simple relative-time format.

        That format stores ``time`` as seconds after the first trace of the
        stream.  ``reference_time`` supplies that origin; when the dictionary
        also carries ``trace_starttime`` that is preferred, because it is
        unambiguous even when traces start at different times.
        """
        t = d.get("time")
        abs_time = None
        if UTCDateTime is not None:
            if isinstance(t, (int, float)):
                base = d.get("trace_starttime") or reference_time
                if base is not None:
                    base = UTCDateTime(base) if not isinstance(base, UTCDateTime) else base
                    abs_time = base + float(t)
            elif isinstance(t, str):
                try:
                    abs_time = UTCDateTime(t)
                except Exception:
                    abs_time = None
            elif isinstance(t, UTCDateTime):
                abs_time = t
        wc = int(d.get("weight", d.get("weight_code", 2)) or 0)
        return cls(
            station=str(d.get("station", "???")),
            phase=str(d.get("phase", "P")),
            time=abs_time,
            uncertainty_s=float(d.get("uncertainty_s", sigma_from_weight(wc))),
            network=str(d.get("network", "") or ""),
            location=str(d.get("location", "") or ""),
            channel=str(d.get("channel", "") or ""),
            polarity=str(d.get("polarity", "?") or "?"),
            weight_code=wc,
            confidence=float(d.get("confidence", 1.0) or 1.0),
            author=str(d.get("author", "manual")),
            method=str(d.get("author", "manual")),
            evaluation_mode="manual" if str(d.get("author", "manual")) == "manual" else "automatic",
            trace_id=str(d.get("trace_id", "") or ""),
            created=str(d.get("timestamp", "") or ""),
        )


# --------------------------------------------------------------------------
#  Residuals and origins
# --------------------------------------------------------------------------
@dataclass
class StationResidual:
    station: str
    phase: str
    observed: Any                  # UTCDateTime
    predicted: Any                 # UTCDateTime
    residual_s: float
    weight: float
    sigma_s: float
    distance_km: float
    azimuth_deg: float
    takeoff_deg: float
    branch: str = ""
    used: bool = True

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["observed"] = str(self.observed)
        d["predicted"] = str(self.predicted)
        return d


@dataclass
class Origin:
    """A hypocentre with its full uncertainty description."""

    latitude: float
    longitude: float
    depth_km: float
    time: Any                       # UTCDateTime

    # --- uncertainty -----------------------------------------------------
    #: 3x3 covariance of (x_east, y_north, z_down) in km^2, from the posterior.
    covariance_xyz: Optional[np.ndarray] = None
    time_uncertainty_s: float = float("nan")
    #: 68 % confidence ellipsoid: semi-axis lengths (km) and unit vectors.
    ellipsoid_semi_axes_km: Optional[Tuple[float, float, float]] = None
    ellipsoid_vectors: Optional[np.ndarray] = None
    #: Horizontal / vertical 68 % errors in the HYPOINVERSE sense.
    erh_km: float = float("nan")
    erz_km: float = float("nan")
    #: Horizontal error ellipse: semi-major, semi-minor (km), azimuth of major.
    ellipse_major_km: float = float("nan")
    ellipse_minor_km: float = float("nan")
    ellipse_azimuth_deg: float = float("nan")

    # --- fit -------------------------------------------------------------
    rms_s: float = float("nan")
    weighted_rms_s: float = float("nan")
    n_picks_used: int = 0
    n_p: int = 0
    n_s: int = 0
    azimuthal_gap_deg: float = float("nan")
    secondary_gap_deg: float = float("nan")
    min_distance_km: float = float("nan")
    max_distance_km: float = float("nan")
    quality_code: str = "?"
    depth_type: str = "free"        # 'free' | 'fixed' | 'poorly constrained'
    condition_number: float = float("nan")

    # --- provenance ------------------------------------------------------
    method: str = ""
    velocity_model: str = ""
    engine: str = ""
    residuals: List[StationResidual] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("covariance_xyz", "ellipsoid_vectors", "residuals", "time")
        }
        d["time"] = str(self.time) if self.time is not None else None
        d["covariance_xyz"] = (
            np.asarray(self.covariance_xyz).tolist() if self.covariance_xyz is not None else None
        )
        d["ellipsoid_vectors"] = (
            np.asarray(self.ellipsoid_vectors).tolist()
            if self.ellipsoid_vectors is not None
            else None
        )
        d["residuals"] = [r.to_dict() for r in self.residuals]
        d["diagnostics"] = _jsonify(self.diagnostics)
        return d


@dataclass
class Magnitude:
    """A network magnitude with its station-level detail."""

    magnitude_type: str             # 'Mw', 'ML', 'mb', 'Md'
    value: float
    uncertainty: float = float("nan")
    station_count: int = 0
    #: Per-station values: {'station':..., 'value':..., 'used':bool, ...}
    station_magnitudes: List[Dict[str, Any]] = field(default_factory=list)
    method: str = ""
    scale_reference: str = ""
    #: Seismic moment in N m and its uncertainty, when the type is Mw.
    moment_nm: Optional[float] = None
    moment_uncertainty_nm: Optional[float] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["diagnostics"] = _jsonify(self.diagnostics)
        return d


@dataclass
class Event:
    """The complete located event."""

    event_id: str = ""
    origin: Optional[Origin] = None
    magnitudes: List[Magnitude] = field(default_factory=list)
    picks: List[Pick] = field(default_factory=list)
    alternative_origins: List[Origin] = field(default_factory=list)
    comments: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def preferred_magnitude(self, mtype: str = "Mw") -> Optional[Magnitude]:
        for m in self.magnitudes:
            if m.magnitude_type.lower() == mtype.lower():
                return m
        return self.magnitudes[0] if self.magnitudes else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "origin": self.origin.to_dict() if self.origin else None,
            "magnitudes": [m.to_dict() for m in self.magnitudes],
            "picks": [p.to_dict() for p in self.picks],
            "alternative_origins": [o.to_dict() for o in self.alternative_origins],
            "comments": list(self.comments),
            "meta": _jsonify(self.meta),
        }


# --------------------------------------------------------------------------
def _jsonify(obj):
    """Recursively convert numpy types so ``json.dump`` never chokes."""
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if UTCDateTime is not None and isinstance(obj, UTCDateTime):
        return str(obj)
    return obj
