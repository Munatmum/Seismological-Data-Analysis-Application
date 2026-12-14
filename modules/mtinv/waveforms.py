"""
================================================================================
 waveforms.py  --  Turning recorded traces into inversion input
================================================================================

The step between "an ObsPy stream" and "something a moment-tensor inversion
can use", and the place where the two mistakes that silently ruin a moment
tensor are caught:

**The vertical sign.**  A seismometer's Z component is positive *up*; the
Green's functions of :mod:`modules.mtinv.greens` are in NED, with the third
component positive *down*.  Getting this wrong flips the vertical and turns a
thrust into a normal fault while fitting the horizontals perfectly.  The
conversion happens here, once.

**The units.**  The Green's functions are displacement in metres per newton
metre of moment, so the data must be displacement in metres with the
instrument response removed.  A record in counts gives a moment tensor in
counts and an Mw that is meaningless but looks plausible.  This module
refuses to guess: the caller states what the data are, and integration from
velocity is done here (in the frequency domain, with the same high-pass the
inversion will use, so the integration constant cannot walk away).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .inversion import TraceData, bandpass

__all__ = ["PreparationReport", "traces_from_stream", "integrate_to_displacement"]


@dataclass
class PreparationReport:
    used: List[str]
    skipped: Dict[str, str]
    warnings: List[str]
    sampling_rate: float
    units: str

    def to_dict(self) -> Dict[str, Any]:
        return {"used": list(self.used), "skipped": dict(self.skipped),
                "warnings": list(self.warnings),
                "sampling_rate": float(self.sampling_rate), "units": self.units}


def integrate_to_displacement(x: np.ndarray, dt: float, highpass_hz: float
                              ) -> np.ndarray:
    """Integrate velocity to displacement in the frequency domain.

    Dividing by ``i omega`` and zeroing everything below ``highpass_hz`` is
    both the integration and the removal of the constant of integration; a
    cumulative sum in the time domain would leave a drift that the inversion
    would try to fit with an isotropic component.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    f = np.fft.rfftfreq(n, dt)
    w = 2.0 * math.pi * f
    X = np.fft.rfft(x, axis=0)
    scale = np.zeros_like(w)
    ok = f >= float(highpass_hz)
    scale[ok] = 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        Y = np.where(w[:, None] > 0, X / (1j * np.where(w[:, None] > 0, w[:, None], 1.0)), 0.0)
    Y = Y * scale[:, None]
    return np.fft.irfft(Y, n=n, axis=0)


def traces_from_stream(stream, origin, geometry, units: str = "displacement",
                       target_sampling_rate: float = 2.5,
                       highpass_hz: float = 0.01,
                       max_distance_km: float = 600.0,
                       min_distance_km: float = 0.0,
                       stations: Optional[Sequence[str]] = None,
                       inventory=None,
                       ) -> Tuple[List[TraceData], PreparationReport]:
    """Build :class:`~modules.mtinv.inversion.TraceData` from a stream.

    Parameters
    ----------
    stream
        ObsPy ``Stream`` with three components per station, response removed.
    origin
        Anything with ``time``; the trace start offsets are measured from it.
    geometry
        A :class:`~modules.mechanism.geometry.GeometrySet`, which supplies the
        distance and azimuth of each station consistently with everything
        else in the application.
    units
        ``'displacement'`` (metres), ``'velocity'`` (m/s, integrated here) or
        ``'counts'`` -- the last is accepted so the shapes can be inspected,
        but the report says loudly that the moment will be meaningless.
    """
    from obspy import Stream
    from modules.mechanism.components import zne_stream

    warnings: List[str] = []
    skipped: Dict[str, str] = {}
    used: List[str] = []
    out: List[TraceData] = []

    if units == "counts":
        warnings.append(
            "the data are in counts: the mechanism may still be right but the "
            "scalar moment and Mw will be meaningless.  Remove the instrument "
            "response on the Data Processing page first.")

    by_station: Dict[str, List[Any]] = {}
    for tr in stream or []:
        by_station.setdefault(str(tr.stats.station), []).append(tr)

    want = {str(s).upper() for s in stations} if stations else None

    for code, traces in sorted(by_station.items()):
        if want is not None and code.upper() not in want:
            continue
        ray = geometry.get(code, "P") if geometry is not None else None
        if ray is None or not ray.valid:
            skipped[code] = "no ray geometry (missing coordinates?)"
            continue
        if not (min_distance_km <= ray.distance_km <= max_distance_km):
            skipped[code] = (f"{ray.distance_km:.0f} km is outside "
                             f"{min_distance_km:.0f}-{max_distance_km:.0f} km")
            continue

        # One sensor (location/band priority) rotated to true Z/N/E with the
        # StationXML or SAC orientation -- see modules.mechanism.components.
        zne, notes = zne_stream(traces, inventory=inventory)
        if zne is None:
            skipped[code] = "; ".join(notes)
            continue
        for nt_ in notes:
            warnings.append(f"{code}: {nt_}")
        st = Stream([zne[1], zne[2], zne[0]])
        try:
            st.detrend("linear")
            st.taper(0.05, type="hann")
            if target_sampling_rate and st[0].stats.sampling_rate > target_sampling_rate * 1.01:
                st.filter("lowpass", freq=0.4 * target_sampling_rate,
                          corners=4, zerophase=True)
                st.resample(float(target_sampling_rate), window="hann",
                            no_filter=True)
            start = max(t.stats.starttime for t in st)
            end = min(t.stats.endtime for t in st)
            st.trim(start, end)
        except Exception as exc:
            skipped[code] = f"pre-processing failed: {exc}"
            continue

        n = min(len(t.data) for t in st)
        if n < 32:
            skipped[code] = "too few samples after trimming"
            continue
        dt = float(st[0].stats.delta)
        # NED: north, east, DOWN -- the vertical is negated because a
        # seismometer's Z is positive up.
        data = np.stack([np.asarray(st[0].data[:n], dtype=float),
                         np.asarray(st[1].data[:n], dtype=float),
                         -np.asarray(st[2].data[:n], dtype=float)], axis=-1)

        if units == "velocity":
            data = integrate_to_displacement(data, dt, highpass_hz)

        offset = 0.0
        if origin is not None and getattr(origin, "time", None) is not None:
            try:
                offset = float(st[0].stats.starttime - origin.time)
            except Exception:
                offset = 0.0

        out.append(TraceData(
            station=code, data=data, dt=dt,
            distance_km=float(ray.distance_km),
            azimuth_deg=float(ray.azimuth_deg),
            start_offset_s=offset,
            network=str(getattr(st[0].stats, "network", "") or ""),
            meta={"channels": [str(t.stats.channel) for t in st],
                  "sampling_rate": 1.0 / dt, "units": units}))
        used.append(code)

    if not out:
        warnings.append("no station produced usable data; see the reasons "
                        "listed above")
    elif len(out) < 4:
        warnings.append(
            f"only {len(out)} stations.  A deviatoric moment tensor has five "
            f"free parameters; with fewer than about four three-component "
            f"stations the solution is not over-determined and the "
            f"uncertainty estimates below will say so.")

    rate = float(1.0 / out[0].dt) if out else float("nan")
    return out, PreparationReport(used=used, skipped=skipped, warnings=warnings,
                                  sampling_rate=rate, units=units)
