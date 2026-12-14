"""
Waveform conditioning: response removal, rotation, and trimming around the P arrival.

This is the one core module that depends on ObsPy, because response removal, rotation
and travel-time prediction are exactly the well-tested I/O-adjacent operations it should
be trusted with. The deconvolution, stacking and inversion code deliberately does not:
those are the science and are implemented natively so they can be inspected.

Coordinate systems
------------------
* **ZNE** -- as recorded (vertical, north, east).
* **ZRT** -- rotated by back-azimuth. R points from the station towards the source along
  the great circle; T completes a right-handed set. The P-to-S conversion appears on R.
* **LQT** -- additionally rotated by the incidence angle, so L follows the P ray and Q
  carries the SV energy. LQT separates P from SV better than ZRT for steep incidence,
  at the cost of depending on a velocity assumption at the receiver.

The incidence angle is computed from the ray parameter and the near-surface P velocity,
``sin i = p * Vp``, rather than from particle motion, so it is reproducible from stored
parameters alone. When ``p * Vp > 1`` the geometry is inconsistent (the ray would be
evanescent) and the rotation is refused rather than silently clipped.

Sign and unit conventions that bite
-----------------------------------
* Ray parameters are carried in **s/km** everywhere in this module and in the database.
  ObsPy's TauP returns s/deg; :func:`ray_parameter_s_per_km` does the conversion once,
  in one place.
* Back-azimuth is the azimuth FROM the station TO the epicentre, degrees clockwise from
  north.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "PreprocessParameters",
    "PreparedRecord",
    "KM_PER_DEGREE",
    "ray_parameter_s_per_km",
    "incidence_angle_deg",
    "rotate_to",
    "theoretical_p_arrival",
    "prepare_record",
]

#: Great-circle kilometres per degree at the Earth's surface, the constant TauP's
#: s/deg ray parameters must be divided by to become s/km.
KM_PER_DEGREE: float = 111.1949


@dataclass
class PreprocessParameters:
    """Everything that controls conditioning; recorded verbatim in provenance."""

    # Response removal
    remove_response: bool = True
    output_units: str = "VEL"                 # "DISP" | "VEL" | "ACC"
    water_level: Optional[float] = 60.0
    pre_filt: Tuple[float, float, float, float] = (0.01, 0.02, 8.0, 10.0)

    # Conditioning
    detrend_type: str = "linear"
    taper_fraction: float = 0.05
    target_sampling_rate: float = 20.0
    bandpass: Optional[Tuple[float, float]] = (0.05, 2.0)
    corners: int = 2
    zerophase: bool = True

    # Geometry
    rotation: str = "ZRT"                     # "ZNE" | "ZRT" | "LQT"
    surface_vp: float = 6.0                   # km/s, only used for LQT
    velocity_model: str = "iasp91"

    # Window around the theoretical P arrival
    window_start: float = -10.0               # s relative to P
    window_end: float = 120.0

    #: When a record holds several co-located sensors (GSN stations such as II.RAYN
    #: carry location 00 and 10), use the first location code in this list that has a
    #: complete three-component set.  "" is the blank location code.
    location_priority: Tuple[str, ...] = ("00", "10", "", "20")
    #: Within a sensor, the band/instrument code to use when several are recorded
    #: (e.g. BH at 20-40 Hz and HH at 100-200 Hz from the same seismometer).  BH is
    #: preferred: receiver functions use < 2 Hz, so HH only adds samples.
    band_priority: Tuple[str, ...] = ("BH", "HH", "EH", "SH", "MH", "LH")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "remove_response": self.remove_response,
            "output_units": self.output_units,
            "water_level": self.water_level,
            "pre_filt": list(self.pre_filt),
            "detrend_type": self.detrend_type,
            "taper_fraction": self.taper_fraction,
            "target_sampling_rate": self.target_sampling_rate,
            "bandpass": list(self.bandpass) if self.bandpass else None,
            "corners": self.corners,
            "zerophase": self.zerophase,
            "rotation": self.rotation,
            "surface_vp": self.surface_vp,
            "velocity_model": self.velocity_model,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "location_priority": list(self.location_priority),
            "band_priority": list(self.band_priority),
        }

    def validate(self) -> "PreprocessParameters":
        if self.window_end <= self.window_start:
            raise ValueError("window_end must be greater than window_start")
        if self.window_start > 0:
            raise ValueError(
                "window_start must be negative: the window needs pre-arrival samples "
                "both for the noise measurement and for the deconvolution time shift"
            )
        if self.target_sampling_rate <= 0:
            raise ValueError("target_sampling_rate must be positive")
        if self.bandpass is not None:
            lo, hi = self.bandpass
            if not (0 < lo < hi):
                raise ValueError(f"invalid bandpass {self.bandpass}")
            if hi >= 0.5 * self.target_sampling_rate:
                raise ValueError(
                    f"bandpass upper corner {hi} Hz is at or above the Nyquist frequency "
                    f"{0.5 * self.target_sampling_rate} Hz of the target sampling rate"
                )
        if self.rotation not in ("ZNE", "ZRT", "LQT"):
            raise ValueError(f"unknown rotation {self.rotation!r}")
        return self


@dataclass
class PreparedRecord:
    """Conditioned, rotated, trimmed components ready for deconvolution."""

    components: Dict[str, np.ndarray]
    dt: float
    arrival_index: int
    time: np.ndarray                      # seconds relative to the P arrival
    baz: float
    rayp: float                           # s/km
    distance_deg: float
    incidence_deg: float
    rotation: str
    parent: str                           # "Z" or "L"
    daughter: str                         # "R" or "Q"
    notes: List[str] = field(default_factory=list)

    @property
    def npts(self) -> int:
        return int(next(iter(self.components.values())).size) if self.components else 0


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def ray_parameter_s_per_km(rayp_s_per_deg: float) -> float:
    """
    Convert TauP's ray parameter (s/deg) to the s/km used throughout this module.

    Getting this wrong by the 111.19 factor is the classic receiver-function unit bug:
    it leaves H-kappa stacking with ray parameters ~100x too large, every S leg
    evanescent, and an empty stack.
    """
    return float(rayp_s_per_deg) / KM_PER_DEGREE


def incidence_angle_deg(rayp_s_per_km: float, surface_vp: float) -> float:
    """
    Incidence angle from Snell's law, ``sin i = p Vp``.

    Raises:
        ValueError: if ``p * Vp > 1``, which has no real solution -- the ray parameter
            and the assumed surface velocity are inconsistent. Clipping to 90 degrees
            would silently produce a meaningless LQT rotation.
    """
    s = float(rayp_s_per_km) * float(surface_vp)
    if not np.isfinite(s) or s <= 0:
        raise ValueError(f"invalid ray parameter {rayp_s_per_km} or velocity {surface_vp}")
    if s > 1.0:
        raise ValueError(
            f"p*Vp = {s:.3f} > 1: ray parameter {rayp_s_per_km:.4f} s/km is inconsistent "
            f"with a surface Vp of {surface_vp} km/s (is the ray parameter in s/deg?)"
        )
    return float(np.degrees(np.arcsin(s)))


def rotate_to(
    z: np.ndarray,
    n: np.ndarray,
    e: np.ndarray,
    baz: float,
    rotation: str = "ZRT",
    rayp_s_per_km: Optional[float] = None,
    surface_vp: float = 6.0,
) -> Tuple[Dict[str, np.ndarray], float]:
    """
    Rotate a ZNE record into the requested frame.

    Args:
        z, n, e: equal-length component arrays.
        baz: back-azimuth in degrees.
        rotation: "ZNE", "ZRT" or "LQT".
        rayp_s_per_km: required for LQT.
        surface_vp: near-surface P velocity for the LQT incidence angle.

    Returns:
        ``(components, incidence_deg)``; ``incidence_deg`` is 0.0 for ZNE and ZRT.

    Raises:
        ValueError: for an unknown rotation, mismatched lengths, or LQT without a ray
            parameter.
    """
    z = np.asarray(z, dtype=float)
    n = np.asarray(n, dtype=float)
    e = np.asarray(e, dtype=float)
    if not (z.size == n.size == e.size):
        raise ValueError(f"components differ in length: {z.size}, {n.size}, {e.size}")

    mode = str(rotation).upper()
    if mode == "ZNE":
        return {"Z": z, "N": n, "E": e}, 0.0

    ba = np.radians(float(baz))
    # R points from the station towards the source; T completes the right-handed set.
    r = -n * np.cos(ba) - e * np.sin(ba)
    t = n * np.sin(ba) - e * np.cos(ba)

    if mode == "ZRT":
        return {"Z": z, "R": r, "T": t}, 0.0

    if mode == "LQT":
        if rayp_s_per_km is None:
            raise ValueError("LQT rotation requires a ray parameter")
        inc = incidence_angle_deg(rayp_s_per_km, surface_vp)
        i = np.radians(inc)
        # L along the P ray, Q perpendicular to it in the vertical plane, T unchanged.
        l_comp = z * np.cos(i) - r * np.sin(i)
        q_comp = z * np.sin(i) + r * np.cos(i)
        return {"L": l_comp, "Q": q_comp, "T": t}, float(inc)

    raise ValueError(f"unknown rotation {rotation!r}; expected ZNE, ZRT or LQT")


# ---------------------------------------------------------------------------
# Travel times
# ---------------------------------------------------------------------------

_TAUP_CACHE: Dict[str, Any] = {}


def _taup_model(name: str):
    """Cached TauPyModel; building one is slow and they are immutable."""
    if name not in _TAUP_CACHE:
        from obspy.taup import TauPyModel

        _TAUP_CACHE[name] = TauPyModel(model=name)
    return _TAUP_CACHE[name]


def theoretical_p_arrival(
    distance_deg: float,
    depth_km: float,
    model: str = "iasp91",
    phases: Sequence[str] = ("P", "Pdiff", "PKIKP"),
) -> Tuple[float, float]:
    """
    Travel time and ray parameter of the first arriving P phase.

    Args:
        distance_deg: epicentral distance.
        depth_km: source depth.
        model: TauP model name ("iasp91", "ak135", ...).
        phases: phase names to consider, in preference order of arrival time.

    Returns:
        ``(travel_time_s, ray_parameter_s_per_km)``.

    Raises:
        ValueError: if no listed phase arrives at that distance, which is a real
            condition at some distances rather than something to paper over with a
            default.
    """
    arrivals = _taup_model(model).get_travel_times(
        source_depth_in_km=float(depth_km),
        distance_in_degree=float(distance_deg),
        phase_list=list(phases),
    )
    if not arrivals:
        raise ValueError(
            f"no {'/'.join(phases)} arrival at {distance_deg:.2f} deg for a "
            f"{depth_km:.1f} km source in {model}"
        )
    first = min(arrivals, key=lambda a: a.time)
    return float(first.time), ray_parameter_s_per_km(first.ray_param_sec_degree)


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


def _select_sensor(stream: Any, priority: Tuple[str, ...], notes: List[str],
                   band_priority: Tuple[str, ...] = ("BH", "HH", "EH", "SH", "MH", "LH"),
                   ) -> Any:
    """
    Keep one complete channel set -- one location code AND one band code -- from a
    record that holds several.

    A set is complete when it has a vertical and two horizontal channels at one sampling
    rate.  Mixing channels of two instruments (location 00 vs 10) or of two bands of one
    instrument (BH vs HH: different rates, sometimes different responses) corrupts the
    rotation and the deconvolution.  Locations are tried in ``priority`` order and, within
    a location, bands in ``band_priority`` order; the first complete set wins.
    """
    from obspy import Stream

    groups: Dict[Tuple[str, str], List[Any]] = {}
    for tr in stream:
        groups.setdefault((tr.stats.location or "", tr.stats.channel[:2].upper()),
                          []).append(tr)
    if len(groups) <= 1:
        return stream

    def complete(traces: List[Any]) -> bool:
        codes = {t.stats.channel[-1].upper() for t in traces}
        rates = {t.stats.sampling_rate for t in traces}
        horizontals = codes & {"N", "E", "1", "2"}
        return ("Z" in codes or "3" in codes) and len(horizontals) >= 2 and len(rates) == 1

    locations = sorted({loc for loc, _ in groups})
    bands = sorted({band for _, band in groups})
    loc_order = [x for x in priority if x in locations] + \
        [x for x in locations if x not in priority]
    band_order = [b for b in band_priority if b in bands] + \
        [b for b in bands if b not in band_priority]

    def label(key: Tuple[str, str]) -> str:
        return f"{key[0] or '--'}.{key[1]}"

    for loc in loc_order:
        for band in band_order:
            key = (loc, band)
            if key in groups and complete(groups[key]):
                others = ", ".join(label(k) for k in sorted(groups) if k != key)
                notes.append(f"Record holds several channel sets; used {label(key)}? "
                             f"(also present: {others}).")
                return Stream(groups[key])
    raise ValueError("none of the channel sets in this record ("
                     + ", ".join(label(k) for k in sorted(groups))
                     + ") has a complete three-component set at one sampling rate")


def prepare_record(
    stream: Any,
    origin_time: Any,
    distance_deg: float,
    depth_km: float,
    baz: float,
    params: Optional[PreprocessParameters] = None,
    inventory: Any = None,
) -> PreparedRecord:
    """
    Condition, rotate and trim one three-component record.

    Order of operations, and why:
      1. merge and sanity-check the three components;
      2. detrend and taper BEFORE response removal, so the deconvolution of the
         instrument does not amplify a linear trend into a long-period ramp;
      3. remove the instrument response (or skip, if the data are already physical);
      4. resample, then band-pass strictly below the new Nyquist frequency;
      5. rotate, using the ray parameter for LQT;
      6. trim relative to the TauP P arrival.

    Args:
        stream: an ObsPy Stream with three components for one station/event.
        origin_time: event origin time (ObsPy UTCDateTime).
        distance_deg: epicentral distance.
        depth_km: source depth.
        baz: back-azimuth in degrees.
        params: conditioning parameters.
        inventory: station metadata for response removal; required when
            ``params.remove_response`` is set.

    Returns:
        A :class:`PreparedRecord`.

    Raises:
        ValueError: for a record that cannot be prepared -- wrong number of components,
            no P arrival, a window that does not fit inside the record.
    """
    params = (params or PreprocessParameters()).validate()
    notes: List[str] = []

    work = _select_sensor(stream.copy(), tuple(params.location_priority), notes,
                          tuple(params.band_priority))
    work.merge(method=1, fill_value="interpolate")
    if len(work) < 3:
        raise ValueError(f"expected three components, found {len(work)}")
    if len({tr.stats.sampling_rate for tr in work}) != 1:
        raise ValueError("components have different sampling rates")

    work.detrend("demean")
    work.detrend(params.detrend_type)
    work.taper(max_percentage=params.taper_fraction, type="cosine")

    if params.remove_response:
        if inventory is None:
            raise ValueError("remove_response is set but no inventory was supplied")
        work.remove_response(
            inventory=inventory,
            output=params.output_units,
            pre_filt=params.pre_filt,
            water_level=params.water_level,
            zero_mean=True,
            taper=False,
        )
    else:
        notes.append("Instrument response was not removed; amplitudes are in raw counts.")

    # Orient the horizontals.  Many stations record on "1"/"2" channels whose azimuths
    # are NOT north/east and change between epochs (II.RAYN location 10 has BH1 at 2.9 deg
    # in 2010-2016 but 176.2 deg from 2018).  Treating 1/2 as N/E then flips or skews
    # the radial component.  With station metadata, rotate to true Z/N/E using each
    # channel's azimuth and dip at the time of the record.
    codes = {tr.stats.channel[-1].upper() for tr in work}
    group = "123" if {"1", "2", "3"} <= codes else ("Z12" if {"1", "2"} <= codes else None)
    if group is not None and inventory is not None:
        try:
            work.rotate("->ZNE", inventory=inventory, components=(group,))
        except Exception as exc:                                 # noqa: BLE001
            raise ValueError(
                "the horizontal channels are 1/2 (not N/E) and could not be oriented "
                f"with the station metadata: {exc}") from exc
        notes.append("Channels " + "/".join(sorted(codes)) + " rotated to Z/N/E with the "
                     "StationXML azimuths and dips.")
    elif not codes <= {"Z", "N", "E"}:
        notes.append("Channels 1/2 were taken as north/east because no station metadata "
                     "is available; if the sensor is not aligned north, R and T are wrong.")

    current_rate = float(work[0].stats.sampling_rate)
    if abs(current_rate - params.target_sampling_rate) > 1e-9:
        if params.target_sampling_rate < current_rate:
            # Anti-alias before decimating, or energy above the new Nyquist folds back.
            work.filter("lowpass", freq=0.4 * params.target_sampling_rate,
                        corners=4, zerophase=True)
        work.resample(params.target_sampling_rate, window="hann", no_filter=True)

    if params.bandpass:
        work.filter("bandpass", freqmin=params.bandpass[0], freqmax=params.bandpass[1],
                    corners=params.corners, zerophase=params.zerophase)

    travel_time, rayp = theoretical_p_arrival(distance_deg, depth_km,
                                              model=params.velocity_model)
    arrival_time = origin_time + travel_time

    start = arrival_time + params.window_start
    end = arrival_time + params.window_end
    if start < work[0].stats.starttime or end > work[0].stats.endtime:
        raise ValueError(
            f"the {params.window_start:+.0f} to {params.window_end:+.0f} s window around "
            f"the P arrival is not fully contained in the record"
        )
    work.trim(start, end, pad=False)

    picked = {}
    for tr in work:
        code = tr.stats.channel[-1].upper()
        picked[{"1": "N", "2": "E", "3": "Z"}.get(code, code)] = np.asarray(tr.data, float)
    missing = {"Z", "N", "E"} - set(picked)
    if missing:
        raise ValueError(f"missing component(s) after trimming: {sorted(missing)}")

    n = min(arr.size for arr in picked.values())
    picked = {k: v[:n] for k, v in picked.items()}

    components, incidence = rotate_to(
        picked["Z"], picked["N"], picked["E"], baz,
        rotation=params.rotation, rayp_s_per_km=rayp, surface_vp=params.surface_vp,
    )

    dt = 1.0 / float(work[0].stats.sampling_rate)
    arrival_index = int(round(-params.window_start / dt))
    time = np.arange(n, dtype=float) * dt + params.window_start

    parent, daughter = ("L", "Q") if params.rotation == "LQT" else ("Z", "R")
    if params.rotation == "ZNE":
        parent, daughter = "Z", "N"
        notes.append("ZNE was requested: the 'daughter' component is N, which is not a "
                     "converted-wave component. Rotate to ZRT or LQT before deconvolving.")

    return PreparedRecord(
        components=components,
        dt=dt,
        arrival_index=arrival_index,
        time=time,
        baz=float(baz),
        rayp=float(rayp),
        distance_deg=float(distance_deg),
        incidence_deg=float(incidence),
        rotation=params.rotation,
        parent=parent,
        daughter=daughter,
        notes=notes,
    )
