"""
================================================================================
 observations.py  --  The data a focal-mechanism inversion is fitted to
================================================================================

Two kinds of observation constrain a first-motion focal mechanism:

**Polarities.**  The sign of the first P motion at a station tells you which
side of the two nodal planes that station's take-off direction lies on.  A
polarity is a single bit, but it is a very robust bit: it does not care about
the instrument gain, the source time function, attenuation or the geometrical
spreading.  What it does care about is the take-off angle, which is why
:mod:`modules.mechanism.geometry` carries an ensemble of them.

**Amplitude ratios.**  S/P, SH/P and SV/P amplitude ratios add information
exactly where polarities are weakest -- close to the nodal planes, where the P
amplitude is small and its sign is unreliable, the S/P ratio is large and well
determined.  Hardebeck & Shearer (2003) showed that adding them to a sparse
network typically halves the fault-plane uncertainty.  Ratios are used, rather
than absolute amplitudes, because everything that is hard to know (the moment,
the source time function, the site response to first order) cancels.

This file defines the two observation types and the readers that build them
from the objects the rest of the application already has: the
:class:`~modules.location.datamodel.Pick` list produced by the Data Processing
and Earthquake Location modules, and SAC headers written by the picker.

References
----------
Reasenberg, P. & Oppenheimer, D. (1985). FPFIT, FPPLOT and FPPAGE: Fortran
    computer programs for calculating and displaying earthquake fault-plane
    solutions. *USGS Open-File Report* 85-739.
Hardebeck, J.L. & Shearer, P.M. (2002, 2003). *BSSA* 92, 2264-2276; 93,
    2434-2444.
Snoke, J.A. (2003). FOCMEC: FOCal MEChanism determinations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "PolarityObservation", "AmplitudeRatio", "ObservationSet",
    "POLARITY_SYMBOLS", "parse_polarity", "quality_weight",
    "polarities_from_picks", "polarities_from_sac", "attach_geometry",
]

#: Everything a picker, a SAC header or an analyst might write for "up".
POLARITY_SYMBOLS = {
    1: ("+", "u", "up", "c", "compression", "compressional", "1", "+1", "d+"),
    -1: ("-", "d", "down", "r", "dilatation", "dilatational", "rarefaction",
         "-1"),
}

_UP = {s.lower() for s in POLARITY_SYMBOLS[1]}
_DOWN = {s.lower() for s in POLARITY_SYMBOLS[-1]}


def parse_polarity(value: Any) -> int:
    """Map whatever the pick carries onto ``+1``, ``-1`` or ``0`` (unknown).

    ``'D'`` is the one genuinely ambiguous symbol in the wild: FOCMEC and SAC
    use it for *down*, while a few pickers use it for *dilatational* (the same
    thing) and, very occasionally, for "**d**own-weighted".  It is read as down
    here, which is what every format this application writes means by it.
    """
    if value is None:
        return 0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
        if not np.isfinite(v) or v == 0:
            return 0
        return 1 if v > 0 else -1
    s = str(value).strip().lower()
    if s in _UP:
        return 1
    if s in _DOWN:
        return -1
    return 0


def quality_weight(weight_code: Optional[int] = None,
                   onset: str = "", confidence: Optional[float] = None,
                   snr: Optional[float] = None) -> float:
    """A single 0..1 weight for one polarity reading.

    Built from whatever evidence there is, in decreasing order of reliability:

    * the analyst's HYPO71 weight code (0 best .. 4 unused), which is what a
      picker actually records;
    * the onset description, an impulsive onset being worth more than an
      emergent one -- an emergent P has no well-defined first swing, which is
      precisely when a polarity reading goes wrong;
    * an automatic picker's confidence, and the signal-to-noise ratio.

    The combination is multiplicative and capped at 1.  A reading with no
    information at all gets 0.5, so it counts, but half as much as a confident
    impulsive reading.
    """
    w = 1.0
    if weight_code is not None:
        try:
            wc = int(weight_code)
        except Exception:
            wc = 2
        w *= {0: 1.0, 1: 0.9, 2: 0.7, 3: 0.4, 4: 0.0}.get(max(0, min(4, wc)), 0.5)
    o = str(onset or "").strip().lower()
    if o.startswith("i"):
        w *= 1.0
    elif o.startswith("e"):
        w *= 0.7
    elif o.startswith("q"):
        w *= 0.4
    if confidence is not None and np.isfinite(confidence):
        w *= float(np.clip(confidence, 0.05, 1.0))
    if snr is not None and np.isfinite(snr) and snr > 0:
        # A polarity is only as good as the first swing is above the noise.
        # 3 is the usual floor for a readable first motion; the factor
        # saturates by SNR 10 because beyond that the reading is limited by
        # the analyst, not the noise.
        w *= float(np.clip((snr - 1.5) / 8.5, 0.05, 1.0))
    return float(np.clip(w, 0.0, 1.0))


# ==========================================================================
@dataclass
class PolarityObservation:
    """One first-motion reading, with the ray geometry attached."""

    station: str
    polarity: int                    # +1 up/compression, -1 down/dilatation
    weight: float = 1.0
    phase: str = "P"
    network: str = ""
    channel: str = ""
    source: str = "pick"             # 'pick' | 'sac-header' | 'manual'
    use: bool = True
    exclude_reason: str = ""

    # --- filled by attach_geometry --------------------------------------
    azimuth_deg: float = float("nan")
    takeoff_deg: float = float("nan")
    distance_km: float = float("nan")
    branch: str = ""
    head_wave: bool = False

    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return (bool(self.use) and self.polarity != 0 and self.weight > 0
                and np.isfinite(self.azimuth_deg) and np.isfinite(self.takeoff_deg))

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["meta"] = dict(self.meta)
        return d


@dataclass
class AmplitudeRatio:
    """One logarithmic amplitude ratio, already corrected for propagation.

    ``value`` is ``log10`` of the **observed** ratio after the free-surface,
    geometrical-spreading, density and velocity factors have been divided out,
    so that it can be compared directly with ``log10 |F_num / F_den|`` computed
    from a trial moment tensor.  ``kind`` is one of ``'S/P'``, ``'SH/P'``,
    ``'SV/P'`` or ``'SH/SV'``.
    """

    station: str
    kind: str
    value: float                     # log10 of the corrected ratio
    uncertainty: float = 0.2         # log10 units, 1 sigma
    weight: float = 1.0
    use: bool = True
    exclude_reason: str = ""

    azimuth_deg: float = float("nan")
    takeoff_deg: float = float("nan")
    distance_km: float = float("nan")

    #: The propagation correction that was applied, in log10 units, kept so the
    #: user can see (and audit) what was done to the raw measurement.
    correction_log10: float = 0.0
    raw_ratio: float = float("nan")
    snr_num: float = float("nan")
    snr_den: float = float("nan")
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return (bool(self.use) and np.isfinite(self.value) and self.weight > 0
                and np.isfinite(self.azimuth_deg) and np.isfinite(self.takeoff_deg))

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["meta"] = dict(self.meta)
        return d


@dataclass
class ObservationSet:
    """Everything that constrains one event's mechanism."""

    polarities: List[PolarityObservation] = field(default_factory=list)
    ratios: List[AmplitudeRatio] = field(default_factory=list)
    event_id: str = ""
    warnings: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    def usable_polarities(self) -> List[PolarityObservation]:
        return [p for p in self.polarities if p.usable]

    def usable_ratios(self) -> List[AmplitudeRatio]:
        return [r for r in self.ratios if r.usable]

    def azimuthal_gap(self) -> float:
        """Largest azimuthal gap between the *usable* observations, in degrees."""
        az = sorted(p.azimuth_deg for p in self.usable_polarities())
        az += [r.azimuth_deg for r in self.usable_ratios()]
        az = sorted(a % 360.0 for a in az if np.isfinite(a))
        if len(az) < 2:
            return 360.0
        gaps = [b - a for a, b in zip(az, az[1:])]
        gaps.append(360.0 - az[-1] + az[0])
        return float(max(gaps))

    def takeoff_range(self) -> Tuple[float, float]:
        t = [p.takeoff_deg for p in self.usable_polarities()
             if np.isfinite(p.takeoff_deg)]
        return (float(min(t)), float(max(t))) if t else (float("nan"), float("nan"))

    def summary(self) -> Dict[str, Any]:
        pol = self.usable_polarities()
        up = sum(1 for p in pol if p.polarity > 0)
        lo, hi = self.takeoff_range()
        return {
            "n_polarities": len(pol),
            "n_polarities_total": len(self.polarities),
            "n_up": up,
            "n_down": len(pol) - up,
            "n_ratios": len(self.usable_ratios()),
            "n_ratios_total": len(self.ratios),
            "azimuthal_gap_deg": self.azimuthal_gap(),
            "takeoff_min_deg": lo,
            "takeoff_max_deg": hi,
            "n_head_wave": sum(1 for p in pol if p.head_wave),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {"event_id": self.event_id,
                "polarities": [p.to_dict() for p in self.polarities],
                "ratios": [r.to_dict() for r in self.ratios],
                "warnings": list(self.warnings),
                "summary": self.summary()}


# ==========================================================================
#  Readers
# ==========================================================================
def polarities_from_picks(picks: Iterable[Any],
                          phase: str = "P") -> List[PolarityObservation]:
    """Collect first-motion readings from the application's ``Pick`` objects.

    Only picks of the requested elastic phase that carry a polarity are
    returned; a pick with ``polarity = '?'`` produces nothing rather than a
    zero-weight observation, because an unread polarity and an unreadable one
    are different things and only the latter is worth showing the analyst.
    """
    out: List[PolarityObservation] = []
    want = "S" if str(phase).upper().startswith("S") else "P"
    for pk in picks or []:
        ptype = getattr(pk, "phase_type", None)
        if ptype is None:
            ptype = "S" if str(getattr(pk, "phase", "P")).upper().startswith("S") else "P"
        if ptype != want:
            continue
        pol = parse_polarity(getattr(pk, "polarity", None))
        if pol == 0:
            continue
        # A deep-learning polarity (e.g. EQTP) carries its own probability of
        # being right; that, not the pick-time confidence, is what should
        # weight a first-motion reading.
        pmeta = getattr(pk, "meta", None) or {}
        conf = pmeta.get("polarity_prob", getattr(pk, "confidence", None))
        w = quality_weight(weight_code=getattr(pk, "weight_code", None),
                           onset=getattr(pk, "onset", ""),
                           confidence=conf,
                           snr=getattr(pk, "snr", None))
        out.append(PolarityObservation(
            station=str(getattr(pk, "station", "?")),
            polarity=pol, weight=w, phase=want,
            network=str(getattr(pk, "network", "") or ""),
            channel=str(getattr(pk, "channel", "") or ""),
            source="pick",
            use=bool(getattr(pk, "use", True)),
            meta={"author": str(getattr(pk, "author", "")),
                  "method": str(getattr(pk, "method", "")),
                  "time": str(getattr(pk, "time", ""))},
        ))
    return out


def polarities_from_sac(stream, phase: str = "P",
                        vertical_only: bool = True) -> List[PolarityObservation]:
    """Read first motions from SAC headers written by the picker.

    The application's picker writes the P arrival to ``a`` with its label in
    ``ka``; the polarity travels in ``ka`` (as a trailing ``+``/``-``/``u``/
    ``d``) or in the dedicated header ``user7`` when the writer used one.  Both
    are accepted.  Only vertical components are read by default, because a
    first motion on a horizontal component is a projection whose sign depends
    on the back azimuth and is not a P polarity at all.
    """
    out: List[PolarityObservation] = []
    want = "S" if str(phase).upper().startswith("S") else "P"
    for tr in stream or []:
        sac = getattr(getattr(tr, "stats", None), "sac", None)
        if sac is None:
            continue
        chan = str(getattr(tr.stats, "channel", ""))
        if vertical_only and chan and chan[-1].upper() not in ("Z", "3"):
            continue
        key = "ka" if want == "P" else "kt0"
        label = str(sac.get(key, "") or "") if hasattr(sac, "get") else ""
        pol = 0
        onset = ""
        if label:
            tail = label.strip()[-1:]
            pol = parse_polarity(tail)
            head = label.strip().upper().rstrip("+-UDCR")
            # A label may carry an onset letter in front -- HYPO71 and SAC's own
            # PPK write "IPU", "EPD" -- so strip it before identifying the phase,
            # and keep it: an emergent arrival deserves less weight than an
            # impulsive one, and reading every SAC polarity as impulsive
            # overstates the constraint the first motion actually provides.
            if len(head) > 1 and head[0] in ("I", "E", "Q"):
                onset = head[0].lower()
                head = head[1:]
            if head and not head.startswith(want):
                continue
        if pol == 0 and hasattr(sac, "get"):
            pol = parse_polarity(sac.get("user7", None))
        if pol == 0:
            continue

        # The dedicated onset header this application writes wins over the
        # letter inferred from the label.
        if hasattr(sac, "get"):
            explicit = str(sac.get("kuser1" if want == "P" else "kuser2", "") or "")
            explicit = explicit.strip().lower()[:1]
            if explicit in ("i", "e", "q"):
                onset = explicit
        sigma = None
        if hasattr(sac, "get"):
            try:
                s = float(sac.get("user5" if want == "P" else "user6", np.nan))
                if np.isfinite(s) and s > 0 and abs(s + 12345.0) > 1e-3:
                    sigma = s
            except (TypeError, ValueError):
                sigma = None

        out.append(PolarityObservation(
            station=str(getattr(tr.stats, "station", "?")),
            polarity=pol, weight=quality_weight(onset=onset or "i"), phase=want,
            network=str(getattr(tr.stats, "network", "") or ""),
            channel=chan, source="sac-header",
            meta={"ka": label, "onset": onset, "uncertainty_s": sigma,
                  "picker": str(sac.get("kuser0", "") or "").strip()
                  if hasattr(sac, "get") else "",
                  "trace_id": str(getattr(tr, "id", ""))},
        ))
    return out


def attach_geometry(observations: ObservationSet, geometry) -> ObservationSet:
    """Fill in azimuth, take-off angle and distance from a
    :class:`~modules.mechanism.geometry.GeometrySet`.

    Observations whose station has no ray -- no coordinates, or the travel-time
    engine could not reach it -- are marked unusable with the reason recorded,
    rather than dropped, so the analyst can see why the count on the screen is
    smaller than the number of picks.
    """
    for ob in observations.polarities:
        ray = geometry.get(ob.station, ob.phase)
        if ray is None or not ray.valid:
            ob.use = False
            ob.exclude_reason = "no ray to this station"
            continue
        ob.azimuth_deg = ray.azimuth_deg
        ob.takeoff_deg = ray.takeoff_deg
        ob.distance_km = ray.distance_km
        ob.branch = ray.branch
        ob.head_wave = ray.head_wave

    for r in observations.ratios:
        ray = geometry.get(r.station, "P")
        if ray is None or not ray.valid:
            r.use = False
            r.exclude_reason = "no ray to this station"
            continue
        r.azimuth_deg = ray.azimuth_deg
        r.takeoff_deg = ray.takeoff_deg
        r.distance_km = ray.distance_km
    return observations
