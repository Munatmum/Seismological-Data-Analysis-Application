"""
================================================================================
 amplitude.py  --  Measuring P and S amplitudes and turning them into ratios
================================================================================

An S/P amplitude ratio is worth several polarities, and it is most informative
exactly where polarities fail -- near a nodal plane, where the P amplitude is
small and its sign unreliable but the ratio is large and stable.  The price is
that an amplitude, unlike a polarity, has to be corrected for everything that
happened between the source and the sensor.  This file does the measuring and
the correcting, and records both so that neither is hidden.

What is measured
----------------
Three components are rotated to ZRT with the back azimuth of the ray, band-pass
filtered, and the peak absolute amplitude taken in a window around each
arrival:

    P   on the vertical
    SV  on the radial
    SH  on the transverse

with a noise window before P giving the signal-to-noise ratio of each.

What is corrected
-----------------
Writing the far-field displacement of a body wave as
``u = F / (4 pi rho c^3 L) * Mdot`` and the free-surface response as ``C``,

    A_obs = C * F / (4 pi rho c^3 L) * exp(-pi f T / Q) * |Mdot|

so the radiation-coefficient ratio implied by two measurements is

    |F_S / F_P| = (A_S / A_P) (C_P / C_S) (beta / alpha)^3 (L_S / L_P)
                  exp(+pi f (T_S/Q_S - T_P/Q_P))

Everything on the right except the measured amplitudes is computed by
:mod:`modules.mechanism`: ``C`` from the exact free-surface solution at the
station's own velocities, ``L`` from the exact 1-D ray-tube spreading, and the
velocities from the same model the event was located with.  The source terms --
the moment, the source time function, the radiation-independent site response
-- cancel in the ratio, which is why ratios are used and absolute amplitudes
are not.

Where this can still go wrong, stated plainly
---------------------------------------------
* **Instrument response.**  The ratio only cancels the response if it is flat
  across the band where both phases have their energy.  For a short-period
  sensor and an event whose S corner is below the instrument corner it is not,
  and the ratio is biased.  ``measure_amplitude_ratios`` warns when the traces
  do not carry a removed response, and the default band is chosen to sit above
  the corner of a 1 s sensor.
* **Head waves.**  A refracted first arrival is not a geometrical ray and its
  spreading does not obey the formula above.  Its ratio is nevertheless kept
  by default (``exclude_head_waves = False``), as HASH does (Hardebeck &
  Shearer 2003): the radiation pattern at the take-off angle still controls
  the ratio, and dropping these stations discards most of a local network
  beyond ~30 km in a sharp-layered model.  On the 54 Ridgecrest events with
  SCEDC HASH mechanisms, keeping them raised the median number of ratios from
  11 to 30 per event and lowered the median Kagan angle to HASH from 27.8 to
  24.3 deg (polarities alone: 30.4 deg).  Set ``exclude_head_waves = True`` to
  use direct waves only.
* **Attenuation.**  Applied only when a ``Q`` is supplied.  With ``Q_P`` and
  ``Q_S`` unknown the elastic ratio is used and the residual bias is of order
  ``pi f (T_S/Q_S - T_P/Q_P) / ln 10``, which at 5 Hz, 10 s and Q = 200-400 is
  a few tenths of a log unit -- the reason ``ratio_sigma_log10`` defaults to
  0.2 rather than to the measurement precision.
* **Scattering.**  S coda and converted phases inside the S window inflate the
  ratio.  A short window and a peak (not RMS) measurement limit this; the
  measured window is reported so it can be checked.

References
----------
Hardebeck, J.L. & Shearer, P.M. (2003). Using S/P amplitude ratios to constrain
    the focal mechanisms of small earthquakes. *BSSA* 93, 2434-2444.
Kisslinger, C. (1980). *BSSA* 70, 999-1014.
Julian, B.R. & Foulger, G.R. (1996). Earthquake mechanisms from linear-
    programming inversion of seismic-wave amplitude ratios. *BSSA* 86, 972-980.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .observations import AmplitudeRatio, ObservationSet

__all__ = [
    "AmplitudeConfig", "AmplitudeMeasurement",
    "rotate_to_zrt", "measure_component_amplitudes", "measure_amplitude_ratios",
]

_EPS = 1.0e-30
_LN10 = math.log(10.0)


# ==========================================================================
@dataclass
class AmplitudeConfig:
    """Windows, filters and quality thresholds for amplitude measurement."""

    # --- windows, seconds relative to the arrival -------------------------
    p_pre_s: float = 0.10
    p_post_s: float = 0.80
    s_pre_s: float = 0.20
    s_post_s: float = 1.50
    #: When the S-P time is short, the fixed windows above would overlap.  The
    #: P window is then truncated to this fraction of the S-P interval, which
    #: is what keeps a close-in station usable at all.
    p_window_fraction_of_sp: float = 0.75
    noise_length_s: float = 3.0
    noise_gap_s: float = 0.5

    # --- preprocessing ----------------------------------------------------
    bandpass_hz: Tuple[float, float] = (1.0, 15.0)
    corners: int = 4
    zerophase: bool = True
    taper_fraction: float = 0.05
    measure: str = "peak"                # 'peak' | 'rms'
    reference_frequency_hz: float = 5.0

    # --- quality ----------------------------------------------------------
    min_snr: float = 3.0
    max_distance_km: float = 200.0
    require_three_components: bool = True
    #: Keep ratios at stations whose first arrival is a refracted wave (HASH
    #: practice; see the module notes).  True restricts ratios to direct waves.
    exclude_head_waves: bool = False
    #: Attenuation.  Left at None the elastic ratio is used and the omission is
    #: recorded in every measurement's correction breakdown.
    q_p: Optional[float] = None
    q_s: Optional[float] = None

    # --- ratio construction ----------------------------------------------
    kinds: Tuple[str, ...] = ("S/P",)
    sigma_floor_log10: float = 0.15

    def to_dict(self) -> Dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in self.__dict__.items()}


@dataclass
class AmplitudeMeasurement:
    """Raw and corrected amplitudes at one station."""

    station: str
    a_p: float = float("nan")            # vertical, free-surface corrected
    a_sv: float = float("nan")           # radial,   free-surface corrected
    a_sh: float = float("nan")           # transverse, free-surface corrected
    a_s: float = float("nan")
    snr_p: float = float("nan")
    snr_sv: float = float("nan")
    snr_sh: float = float("nan")
    noise_rms: float = float("nan")

    p_window: Tuple[float, float] = (float("nan"), float("nan"))
    s_window: Tuple[float, float] = (float("nan"), float("nan"))
    free_surface_p: float = float("nan")
    free_surface_sv: float = float("nan")
    free_surface_sh: float = 2.0
    used: bool = True
    reason: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["p_window"] = list(self.p_window)
        d["s_window"] = list(self.s_window)
        d["meta"] = dict(self.meta)
        return d


# ==========================================================================
#  Signal handling
# ==========================================================================
def _bandpass(data: np.ndarray, dt: float, band: Tuple[float, float],
              corners: int = 4, zerophase: bool = True) -> np.ndarray:
    from scipy.signal import butter, sosfilt, sosfiltfilt

    nyq = 0.5 / dt
    lo = max(float(band[0]) / nyq, 1e-6)
    hi = min(float(band[1]) / nyq, 0.999)
    if hi <= lo:
        return np.asarray(data, dtype=float)
    sos = butter(int(corners), [lo, hi], btype="bandpass", output="sos")
    x = np.asarray(data, dtype=float)
    return sosfiltfilt(sos, x) if zerophase else sosfilt(sos, x)


def rotate_to_zrt(stream, back_azimuth_deg: float, inventory=None):
    """Rotate a three-component record to (Z, R, T) about the back azimuth.

    Done here rather than with ObsPy's rotate so the convention is explicit and
    testable: ``R`` points **from the station towards the source is negative**
    -- that is, R is positive in the direction of propagation, away from the
    source -- and ``(R, T, Z_up)`` is right handed, which is the convention
    :mod:`modules.mechanism.radiation` assumes.

        R =  N cos(baz + 180) + E sin(baz + 180) = -(N cos baz + E sin baz)
        T = -N sin(baz + 180) + E cos(baz + 180) =   N sin baz - E cos baz

    Returns ``(z, r, t, dt, start)`` as plain arrays, or ``None`` when the three
    components are not all present and aligned.
    """
    from modules.mechanism.components import zne_stream

    zne, _notes = zne_stream(list(stream), inventory=inventory)
    if zne is None:
        return None
    z, n, e = zne[0], zne[1], zne[2]
    dt = float(z.stats.delta)
    if not (abs(float(n.stats.delta) - dt) < 1e-9 and abs(float(e.stats.delta) - dt) < 1e-9):
        return None
    start = max(tr.stats.starttime for tr in (z, n, e))
    end = min(tr.stats.endtime for tr in (z, n, e))
    if end - start <= 0:
        return None

    def cut(tr):
        i0 = int(round(float(start - tr.stats.starttime) / dt))
        i1 = i0 + int(round(float(end - start) / dt)) + 1
        return np.asarray(tr.data, dtype=float)[max(i0, 0):i1]

    zz, nn, ee = cut(z), cut(n), cut(e)
    m = min(len(zz), len(nn), len(ee))
    zz, nn, ee = zz[:m], nn[:m], ee[:m]

    b = math.radians(float(back_azimuth_deg))
    r = -(nn * math.cos(b) + ee * math.sin(b))
    t = (nn * math.sin(b) - ee * math.cos(b))
    return zz, r, t, dt, start


def _window_amplitude(x: np.ndarray, dt: float, t0: float, t1: float,
                      how: str = "peak") -> float:
    i0 = max(0, int(math.floor(t0 / dt)))
    i1 = min(len(x), int(math.ceil(t1 / dt)) + 1)
    if i1 - i0 < 2:
        return float("nan")
    seg = x[i0:i1]
    if how == "rms":
        return float(np.sqrt(np.mean(seg ** 2)))
    return float(np.max(np.abs(seg)))


# ==========================================================================
def measure_component_amplitudes(stream, ray_p, ray_s,
                                 p_time_s: float, s_time_s: Optional[float],
                                 config: Optional[AmplitudeConfig] = None,
                                 station: str = "", inventory=None,
                                 time_ref=None) -> AmplitudeMeasurement:
    """Measure P, SV and SH at one station.

    ``p_time_s`` and ``s_time_s`` are arrival times **relative to the start of
    the rotated record**.  ``ray_p`` and ``ray_s`` are the corresponding
    :class:`~modules.mechanism.geometry.RayGeometry` entries, which supply the
    free-surface response and (for the caller) the spreading.
    """
    cfg = config or AmplitudeConfig()
    m = AmplitudeMeasurement(station=station or str(getattr(ray_p, "station", "")))

    rot = rotate_to_zrt(stream, ray_p.back_azimuth_deg, inventory=inventory)
    if rot is None:
        m.used = False
        m.reason = "three aligned components are required to rotate to ZRT"
        return m
    z, r, t, dt, _start = rot
    # The arrival times were given relative to ``time_ref``; the rotated
    # arrays begin at the common start of the three components, which is
    # later whenever the components do not start together.
    if time_ref is not None:
        off = float(time_ref - _start)
        p_time_s = float(p_time_s) + off
        if s_time_s is not None:
            s_time_s = float(s_time_s) + off

    z = _bandpass(z, dt, cfg.bandpass_hz, cfg.corners, cfg.zerophase)
    r = _bandpass(r, dt, cfg.bandpass_hz, cfg.corners, cfg.zerophase)
    t = _bandpass(t, dt, cfg.bandpass_hz, cfg.corners, cfg.zerophase)

    # ---- windows ---------------------------------------------------------
    p0 = p_time_s - cfg.p_pre_s
    p1 = p_time_s + cfg.p_post_s
    if s_time_s is not None and np.isfinite(s_time_s):
        sp = float(s_time_s) - float(p_time_s)
        if sp > 0:
            p1 = min(p1, p_time_s + cfg.p_window_fraction_of_sp * sp)
        s0 = s_time_s - cfg.s_pre_s
        s1 = s_time_s + cfg.s_post_s
    else:
        s0 = s1 = float("nan")

    n1 = p_time_s - cfg.noise_gap_s
    n0 = n1 - cfg.noise_length_s
    if n0 < 0:
        n0 = 0.0
        n1 = max(min(n1, p_time_s - 0.2), 0.1)

    noise = _window_amplitude(z, dt, n0, n1, "rms")
    noise_r = _window_amplitude(r, dt, n0, n1, "rms")
    noise_t = _window_amplitude(t, dt, n0, n1, "rms")
    m.noise_rms = noise

    a_p = _window_amplitude(z, dt, p0, p1, cfg.measure)
    m.p_window = (p0, p1)
    if np.isfinite(s0):
        a_sv = _window_amplitude(r, dt, s0, s1, cfg.measure)
        a_sh = _window_amplitude(t, dt, s0, s1, cfg.measure)
        m.s_window = (s0, s1)
    else:
        a_sv = a_sh = float("nan")

    m.snr_p = a_p / noise if (noise and np.isfinite(noise) and noise > 0) else float("nan")
    m.snr_sv = a_sv / noise_r if (noise_r and noise_r > 0) else float("nan")
    m.snr_sh = a_sh / noise_t if (noise_t and noise_t > 0) else float("nan")

    # ---- free-surface correction ----------------------------------------
    fs_p = getattr(ray_p, "free_surface", None)
    fs_s = getattr(ray_s, "free_surface", None) if ray_s is not None else None
    cp = abs(fs_p.p_vertical) if fs_p is not None else 2.0
    csv = abs(fs_s.sv_radial) if fs_s is not None else 2.0
    csh = 2.0
    m.free_surface_p, m.free_surface_sv, m.free_surface_sh = cp, csv, csh

    m.a_p = a_p / cp if cp > 1e-6 else float("nan")
    m.a_sv = a_sv / csv if csv > 1e-6 else float("nan")
    m.a_sh = a_sh / csh
    m.a_s = float(np.hypot(m.a_sv, m.a_sh)) if np.isfinite(m.a_sv) and np.isfinite(m.a_sh) \
        else float("nan")
    return m


# ==========================================================================
def measure_amplitude_ratios(stream, geometry, picks=None,
                             origin_time=None,
                             config: Optional[AmplitudeConfig] = None,
                             response_removed: Optional[bool] = None,
                             inventory=None,
                             ) -> Tuple[List[AmplitudeRatio], List[AmplitudeMeasurement],
                                        List[str]]:
    """Measure every usable amplitude ratio for one event.

    Parameters
    ----------
    stream
        An ObsPy ``Stream`` holding three components per station.
    geometry
        The :class:`~modules.mechanism.geometry.GeometrySet` for this event.
    picks
        Observed :class:`~modules.location.datamodel.Pick` objects.  Where a
        pick exists it is used; otherwise the predicted arrival from the ray
        geometry and ``origin_time`` is used, and the measurement is marked as
        resting on a predicted arrival.
    origin_time
        ``UTCDateTime`` of the origin; required when any arrival has to be
        predicted.
    response_removed
        Pass ``True`` when the traces are in displacement or velocity with the
        instrument response removed.  ``None`` means "unknown", and a warning
        is issued, because an unremoved response biases the ratio whenever it
        is not flat across the measurement band.

    Returns
    -------
    ``(ratios, measurements, warnings)``
    """
    cfg = config or AmplitudeConfig()
    warnings: List[str] = []
    if response_removed is not True:
        warnings.append(
            "instrument response not confirmed as removed: an S/P ratio is "
            "only response-free where the response is flat across the "
            f"{cfg.bandpass_hz[0]:g}-{cfg.bandpass_hz[1]:g} Hz band.  Remove "
            "the response in Data Processing so that the ratio is not biased by it.")

    pick_map: Dict[Tuple[str, str], Any] = {}
    for pk in picks or []:
        ph = "S" if str(getattr(pk, "phase", "P")).upper().startswith("S") else "P"
        if not getattr(pk, "use", True):
            continue
        key = (str(pk.station), ph)
        if key not in pick_map:
            pick_map[key] = pk

    by_station: Dict[str, List[Any]] = {}
    for tr in stream or []:
        by_station.setdefault(str(tr.stats.station), []).append(tr)

    ratios: List[AmplitudeRatio] = []
    measurements: List[AmplitudeMeasurement] = []

    for code, traces in sorted(by_station.items()):
        ray_p = geometry.get(code, "P")
        ray_s = geometry.get(code, "S")
        if ray_p is None or not ray_p.valid:
            continue
        if ray_p.distance_km > cfg.max_distance_km:
            measurements.append(AmplitudeMeasurement(
                station=code, used=False,
                reason=f"beyond the {cfg.max_distance_km:g} km amplitude limit"))
            continue
        if cfg.exclude_head_waves and (ray_p.head_wave
                                       or (ray_s is not None and ray_s.head_wave)):
            measurements.append(AmplitudeMeasurement(
                station=code, used=False,
                reason=ray_p.amplitude_note or "refracted arrival"))
            continue

        rot_ref = min(tr.stats.starttime for tr in traces)
        pk_p = pick_map.get((code, "P"))
        pk_s = pick_map.get((code, "S"))
        predicted = []
        if pk_p is not None:
            t_p = float(pk_p.time - rot_ref)
        elif origin_time is not None:
            t_p = float(origin_time - rot_ref) + ray_p.travel_time_s
            predicted.append("P")
        else:
            measurements.append(AmplitudeMeasurement(
                station=code, used=False, reason="no P arrival time available"))
            continue
        if pk_s is not None:
            t_s = float(pk_s.time - rot_ref)
        elif origin_time is not None and ray_s is not None and ray_s.valid:
            t_s = float(origin_time - rot_ref) + ray_s.travel_time_s
            predicted.append("S")
        else:
            t_s = float("nan")

        m = measure_component_amplitudes(traces, ray_p, ray_s, t_p, t_s, cfg, code,
                                         inventory=inventory, time_ref=rot_ref)
        if predicted:
            m.meta["predicted_arrivals"] = predicted
        measurements.append(m)
        if not m.used:
            continue

        if not np.isfinite(m.a_p) or not np.isfinite(m.a_s) or m.a_p <= 0 or m.a_s <= 0:
            m.used = False
            m.reason = "amplitude could not be measured in the windows"
            continue
        snr_ok = (np.isfinite(m.snr_p) and m.snr_p >= cfg.min_snr
                  and np.isfinite(m.snr_sv) and np.isfinite(m.snr_sh)
                  and max(m.snr_sv, m.snr_sh) >= cfg.min_snr)
        if not snr_ok:
            m.used = False
            m.reason = (f"signal-to-noise below {cfg.min_snr:g} "
                        f"(P {m.snr_p:.1f}, SV {m.snr_sv:.1f}, SH {m.snr_sh:.1f})")
            continue

        # ---- propagation correction -------------------------------------
        alpha = ray_p.vp_source_kms
        beta = ray_p.vs_source_kms
        Lp = ray_p.spreading_km
        Ls = ray_s.spreading_km if ray_s is not None and ray_s.valid else Lp
        if not all(np.isfinite([alpha, beta, Lp, Ls])) or min(alpha, beta, Lp, Ls) <= 0:
            m.used = False
            m.reason = "velocity model or spreading unavailable at the source"
            continue

        corr = 3.0 * math.log10(beta / alpha) + math.log10(Ls / Lp)
        q_note = "elastic (no Q applied)"
        if cfg.q_p and cfg.q_s and ray_s is not None:
            corr += (math.pi * cfg.reference_frequency_hz / _LN10) * (
                ray_s.travel_time_s / float(cfg.q_s)
                - ray_p.travel_time_s / float(cfg.q_p))
            q_note = f"Qp {cfg.q_p:g}, Qs {cfg.q_s:g} at {cfg.reference_frequency_hz:g} Hz"

        sigma = math.sqrt(cfg.sigma_floor_log10 ** 2
                          + (1.0 / _LN10) ** 2
                          * (1.0 / max(m.snr_p, 1.0) ** 2
                             + 1.0 / max(max(m.snr_sv, m.snr_sh), 1.0) ** 2))

        for kind in cfg.kinds:
            k = kind.upper().replace(" ", "")
            if k in ("S/P", "SP"):
                num, dn = m.a_s, m.a_p
            elif k in ("SH/P", "SHP"):
                num, dn = m.a_sh, m.a_p
            elif k in ("SV/P", "SVP"):
                num, dn = m.a_sv, m.a_p
            elif k in ("SH/SV", "SHSV"):
                num, dn = m.a_sh, m.a_sv
            else:
                continue
            if not (np.isfinite(num) and np.isfinite(dn)) or num <= 0 or dn <= 0:
                continue
            this_corr = corr if k not in ("SH/SV", "SHSV") else 0.0
            ratios.append(AmplitudeRatio(
                station=code, kind=kind,
                value=math.log10(num / dn) + this_corr,
                uncertainty=sigma,
                weight=float(np.clip(cfg.sigma_floor_log10 / max(sigma, 1e-6), 0.1, 1.0)),
                correction_log10=this_corr,
                raw_ratio=float(num / dn),
                snr_num=float(m.snr_sv if k.startswith("SV") else
                              (m.snr_sh if k.startswith("SH") else
                               max(m.snr_sv, m.snr_sh))),
                snr_den=float(m.snr_p),
                meta={"free_surface_p": m.free_surface_p,
                      "free_surface_sv": m.free_surface_sv,
                      "spreading_p_km": Lp, "spreading_s_km": Ls,
                      "alpha_kms": alpha, "beta_kms": beta,
                      "attenuation": q_note,
                      "predicted_arrivals": m.meta.get("predicted_arrivals", []),
                      "p_window_s": list(m.p_window),
                      "s_window_s": list(m.s_window)},
            ))

    if not ratios:
        warnings.append("no amplitude ratio passed the quality checks; the "
                        "mechanism will rest on polarities alone")
    return ratios, measurements, warnings
