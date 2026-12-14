"""
================================================================================
 magnitude.py  --  Moment and network magnitudes for a located event
================================================================================

Four magnitude scales, each computed per station and then combined into a
network value with explicit uncertainty and outlier rejection.

Mw  (moment magnitude, the preferred scale)
    Displacement spectra of the response-corrected P or S arrival are fitted
    with the omega-square source model including an attenuation operator,

        Omega(f) = Omega0 * exp(-pi f t*) / (1 + (f/fc)^(gamma*n))^(1/gamma)

    (n = 2, gamma = 1 gives Brune 1970; gamma = 2 gives Boatwright 1980).  The
    low-frequency plateau Omega0 gives the seismic moment through

        M0 = 4 pi rho c^3 L Omega0 / (R_theta_phi * F)

    with rho and c the density and wave speed **at the source depth taken from
    the velocity model**, L the geometrical spreading, R_theta_phi the
    radiation-pattern coefficient and F the free-surface factor.  Finally

        Mw = (2/3) (log10 M0 - 9.1)          [M0 in N m]

    (Hanks & Kanamori 1979 with the IASPEI constant).

    Geometrical spreading may be the hypocentral distance (the usual
    approximation) or the exact ray-theoretical spreading of the 1-D model,

        L^2 = X (dX/dp) cos(i_s) cos(i_r) / (p c^2)

    which reduces to the hypocentral distance in a homogeneous medium and is
    verified to do so in the test suite.  Head-wave (Pn/Sn) arrivals are
    excluded from the spectral fit because their amplitude decay does not
    follow body-wave spreading.

ML  Wood-Anderson displacement amplitude with a selectable attenuation
    relation (IASPEI 2013 standard, Hutton & Boore 1987, or a user-supplied
    log A0 table), plus per-station corrections.

mb  Short-period P amplitude/period with the Gutenberg-Richter Q(Delta, h)
    calibration.  Only meaningful for teleseismic distances; the built-in
    calibration table is a coarse digitisation and should be replaced by an
    authoritative table before publication -- the code says so at run time.

Md  Coda duration magnitude with configurable coefficients (Lee et al. 1972
    defaults), the duration measured automatically from the smoothed envelope
    relative to the pre-event noise level.

References
----------
Brune, J.N. (1970). Tectonic stress and the spectra of seismic shear waves.
    JGR 75, 4997-5009.
Boatwright, J. (1980). A spectral theory for circular seismic sources. BSSA 70.
Boore, D.M. & Boatwright, J. (1984). Average body-wave radiation coefficients.
    BSSA 74, 1615-1621.
Hanks, T.C. & Kanamori, H. (1979). A moment magnitude scale. JGR 84, 2348-2350.
Madariaga, R. (1976). Dynamics of an expanding circular fault. BSSA 66, 639-666.
Hutton, L.K. & Boore, D.M. (1987). The ML scale in southern California.
    BSSA 77, 2074-2094.
IASPEI (2013). Summary of Magnitude Working Group recommendations on standard
    procedures for determining earthquake magnitudes from digital data.
Lee, W.H.K. et al. (1972). A method of estimating magnitude of local
    earthquakes from signal duration. USGS Open-File Report.
Eaton, J.P. (1992). Determination of amplitude and duration magnitudes.
    USGS Open-File Report 92-183.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .datamodel import Magnitude, Origin, Pick, Station
from .geodesy import geodetic_distance_az
from .velocity import LayeredVelocityModel

try:
    from obspy import Stream, Trace, UTCDateTime
    from obspy.signal.invsim import corn_freq_2_paz
except Exception:  # pragma: no cover
    Stream = Trace = UTCDateTime = None  # type: ignore

__all__ = [
    "MagnitudeConfig",
    "compute_magnitudes",
    "brune_spectrum",
    "fit_source_spectrum",
    "geometrical_spreading",
    "WOOD_ANDERSON",
]


# --------------------------------------------------------------------------
#  Wood-Anderson torsion seismometer
# --------------------------------------------------------------------------
#: IASPEI (2013) standard Wood-Anderson response: free period 0.8 s, damping
#: 0.8, **static magnification 1**.  Simulating with magnification 1 means the
#: simulated trace is displacement in metres, so amplitudes are converted to
#: nanometres before entering the ML formula -- this is the modern convention
#: and differs from the historical 2800x magnification by a constant 3.45 in
#: log units.
WOOD_ANDERSON = {
    "poles": [-6.2831853 - 4.71238898j, -6.2831853 + 4.71238898j],
    "zeros": [0j, 0j],
    "gain": 1.0,
    "sensitivity": 1.0,
}


# --------------------------------------------------------------------------
#  Configuration
# --------------------------------------------------------------------------
@dataclass
class MagnitudeConfig:
    # ---- which scales to compute ----
    compute_mw: bool = True
    compute_ml: bool = True
    compute_mb: bool = False
    compute_md: bool = True

    # ---- spectral Mw ----
    mw_phase: str = "S"                  # 'P' | 'S' | 'both'
    signal_window_s: float = 5.0         # window length after the pick
    signal_lead_s: float = 0.2           # start this far before the pick
    noise_window_s: float = 5.0
    min_snr: float = 3.0
    fmin_hz: float = 0.5
    fmax_hz: float = 25.0
    n_log_bins: int = 60
    spectral_model: str = "brune"        # 'brune' | 'boatwright'
    #: 'hypocentral' or 'ray' (exact 1-D geometrical spreading)
    spreading: str = "ray"
    radiation_p: float = 0.52
    radiation_s: float = 0.63
    free_surface: float = 2.0
    #: Fixed source-region density/velocity override (g/cm3, km/s); None means
    #: take them from the velocity model at the hypocentre.
    source_density_gcm3: Optional[float] = None
    source_velocity_kms: Optional[float] = None
    #: Corner-frequency to source-radius constant: Brune 0.37, Madariaga
    #: 0.32 (P) / 0.21 (S).
    stress_drop_k: float = 0.37
    #: Constant used for P-wave corner frequencies.  P corners sit higher than
    #: S corners for the same source, so the S constant above must not be
    #: reused for P.  Default: Madariaga (1976) P, 0.32.
    #: For an all-Madariaga analysis set stress_drop_k = 0.21 as well.
    stress_drop_k_p: float = 0.32
    fit_tstar: bool = True
    tstar_bounds: Tuple[float, float] = (0.0, 0.2)
    fc_bounds: Tuple[float, float] = (0.2, 40.0)
    #: Drop a station whose fitted corner frequency has walked onto one of
    #: ``fc_bounds``.  Such a fit has not converged -- the optimiser ran into
    #: the edge of the box -- so fc, t* and the moment that follows from them
    #: are meaningless, and averaging it in moves the network magnitude.
    reject_fc_on_bound: bool = True
    #: Use one geometrical-spreading law across the whole network.  The exact
    #: ray-tube result is unavailable at some stations (a degenerate dX/dp at a
    #: branch cross-over) and the code then falls back to the hypocentral
    #: approximation for that station alone.  On a 100 km path the two differ
    #: by a factor of several, so a network that mixes them is averaging
    #: moments that are not comparable.
    require_consistent_spreading: bool = True

    # ---- ML ----
    ml_relation: str = "iaspei"          # 'iaspei' | 'hutton_boore' | 'richter'
    ml_max_distance_km: float = 1000.0
    ml_components: str = "horizontal"    # 'horizontal' | 'vertical' | 'all'

    # ---- mb ----
    mb_period_band: Tuple[float, float] = (0.5, 3.0)
    mb_window_s: float = 20.0

    # ---- Md ----
    md_coefficients: Tuple[float, float, float] = (-0.87, 2.00, 0.0035)
    md_filter_hz: Tuple[float, float] = (1.0, 10.0)
    md_noise_factor: float = 2.0
    md_max_duration_s: float = 300.0

    # ---- units of the waveforms ----
    #: 'auto' reads them from the processing history or the SAC IDEP header
    #: (see ``resolve_input_units``); otherwise 'counts', 'displacement',
    #: 'velocity' or 'acceleration'.  The instrument response is removed only
    #: from counts, so waveforms corrected elsewhere (for example on the Data
    #: Processing page) are not corrected a second time.
    input_units: str = "auto"

    # ---- network averaging ----
    outlier_mad_factor: float = 3.0
    min_stations: int = 1

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["tstar_bounds"] = list(self.tstar_bounds)
        d["fc_bounds"] = list(self.fc_bounds)
        d["mb_period_band"] = list(self.mb_period_band)
        d["md_coefficients"] = list(self.md_coefficients)
        d["md_filter_hz"] = list(self.md_filter_hz)
        return d


# ==========================================================================
#  Units of the input waveforms
# ==========================================================================
_PHYSICAL_ORDER = {"displacement": 0, "velocity": 1, "acceleration": 2}
_UNIT_NAMES = ("counts", "displacement", "velocity", "acceleration")


def resolve_input_units(stream, inventory, config: "MagnitudeConfig") -> Tuple[str, str]:
    """Units of ``stream`` for the magnitude calculation, with the evidence.

    With ``config.input_units == 'auto'`` the units are read from ObsPy's
    processing history or the SAC IDEP header; a median peak above 1 can only
    be counts.  Raises ``ValueError`` when the units cannot be established and
    the result would depend on them: removing a response from waveforms that
    are already in ground motion divides them by the instrument gain (about
    10^9 for a broadband sensor), and treating counts as ground motion is
    equally wrong.
    """
    u = str(getattr(config, "input_units", "auto") or "auto").lower()
    if u in _UNIT_NAMES:
        units, why = u, "selected in the magnitude settings"
    else:
        try:
            from ..mechanism.components import guess_units
        except ImportError:                                     # pragma: no cover
            from modules.mechanism.components import guess_units
        units, why = guess_units(stream)
        if units is None:
            if inventory is None:
                # Without metadata and without a processing history the
                # traces are taken as ground displacement.
                return "displacement", ("no processing history and no StationXML; "
                                        "the traces are taken as displacement")
            raise ValueError(
                "The units of the waveforms could not be determined (" + why + "). "
                "Select them under 'Waveform units' in the magnitude settings.")
    if units == "counts" and inventory is None:
        raise ValueError(
            "The waveforms are raw counts and no StationXML with instrument "
            "responses is loaded, so no amplitude magnitude can be computed. Load "
            "the station metadata in the Data tab.")
    return units, why


def _to_displacement_spectrum(freqs, amps, units: str):
    """Divide a velocity or acceleration amplitude spectrum by (2 pi f)^n."""
    n = _PHYSICAL_ORDER.get(units, 0)
    if n == 0 or freqs is None:
        return amps
    w = 2.0 * np.pi * np.asarray(freqs, dtype=float)
    out = np.zeros_like(np.asarray(amps, dtype=float))
    pos = w > 0
    out[pos] = np.asarray(amps, dtype=float)[pos] / w[pos] ** n
    return out


def _wood_anderson_for(units: str) -> Dict[str, Any]:
    """Wood-Anderson response for an input in displacement, velocity or
    acceleration: each order of differentiation in the input removes one zero
    at the origin, so the output is the same Wood-Anderson displacement."""
    n = _PHYSICAL_ORDER.get(units, 0)
    wa = dict(WOOD_ANDERSON)
    wa["zeros"] = list(WOOD_ANDERSON["zeros"])[: max(0, 2 - n)]
    return wa


# ==========================================================================
#  Source spectrum
# ==========================================================================
def brune_spectrum(f, omega0, fc, tstar=0.0, n=2.0, gamma=1.0):
    """Omega-square displacement spectrum with a whole-path attenuation operator."""
    f = np.asarray(f, dtype=float)
    shape = 1.0 / (1.0 + (f / fc) ** (gamma * n)) ** (1.0 / gamma)
    return omega0 * shape * np.exp(-math.pi * f * tstar)


def fit_source_spectrum(
    freq: np.ndarray,
    amp: np.ndarray,
    weights: Optional[np.ndarray] = None,
    model: str = "brune",
    fc_bounds: Tuple[float, float] = (0.2, 40.0),
    tstar_bounds: Tuple[float, float] = (0.0, 0.2),
    fit_tstar: bool = True,
) -> Dict[str, Any]:
    """Fit ``(Omega0, fc, t*)`` to a displacement amplitude spectrum.

    The misfit is the weighted sum of squares of ``log10(observed/model)``,
    which weights every decade of the spectrum equally and is the standard
    choice for source-parameter work.  A coarse grid over ``(fc, t*)`` -- over
    which the problem is only two dimensional because ``Omega0`` is linear in
    log space and can be eliminated analytically -- is followed by a
    Nelder-Mead polish.  Parameter uncertainties come from a delete-one
    jackknife over frequency bins, which makes no Gaussian assumption.
    """
    f = np.asarray(freq, dtype=float)
    a = np.asarray(amp, dtype=float)
    ok = np.isfinite(f) & np.isfinite(a) & (f > 0) & (a > 0)
    f, a = f[ok], a[ok]
    w = np.ones_like(f) if weights is None else np.asarray(weights, dtype=float)[ok]
    if f.size < 8:
        return {"ok": False, "reason": f"only {f.size} usable spectral points"}

    log_a = np.log10(a)
    n_exp, gamma = (2.0, 1.0) if model == "brune" else (2.0, 2.0)

    def misfit(fc, tstar):
        shape = np.log10(brune_spectrum(f, 1.0, fc, tstar, n_exp, gamma))
        # Omega0 eliminated analytically: it is the weighted mean offset
        off = np.sum(w * (log_a - shape)) / np.sum(w)
        r = log_a - shape - off
        return float(np.sum(w * r ** 2)), off

    fcs = np.logspace(np.log10(fc_bounds[0]), np.log10(fc_bounds[1]), 60)
    ts = np.linspace(tstar_bounds[0], tstar_bounds[1], 21) if fit_tstar else np.array([0.0])
    best = (np.inf, fcs[0], 0.0, 0.0)
    for fc in fcs:
        for t in ts:
            m, off = misfit(fc, t)
            if m < best[0]:
                best = (m, fc, t, off)

    _m, fc0, t0, off0 = best
    try:
        from scipy.optimize import minimize

        def obj(p):
            fc = math.exp(p[0])
            t = p[1] if fit_tstar else 0.0
            if not (fc_bounds[0] <= fc <= fc_bounds[1]):
                return 1e6
            if fit_tstar and not (tstar_bounds[0] <= t <= tstar_bounds[1]):
                return 1e6
            return misfit(fc, t)[0]

        r = minimize(obj, [math.log(fc0), t0], method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 400})
        fc_fit = float(math.exp(r.x[0]))
        t_fit = float(r.x[1]) if fit_tstar else 0.0
    except Exception:
        fc_fit, t_fit = float(fc0), float(t0)

    mis, off = misfit(fc_fit, t_fit)
    omega0 = 10.0 ** off
    dof = max(f.size - (3 if fit_tstar else 2), 1)
    rms_log = math.sqrt(mis / dof)

    # delete-one jackknife over frequency bins
    jack_o, jack_f, jack_t = [], [], []
    idx = np.arange(f.size)
    step = max(1, f.size // 20)
    for k in range(0, f.size, step):
        keep = idx != k
        if keep.sum() < 6:
            continue
        fk, ak, wk = f[keep], a[keep], w[keep]

        def mis_k(fc, tstar):
            shape = np.log10(brune_spectrum(fk, 1.0, fc, tstar, n_exp, gamma))
            o = np.sum(wk * (np.log10(ak) - shape)) / np.sum(wk)
            r_ = np.log10(ak) - shape - o
            return float(np.sum(wk * r_ ** 2)), o

        bb = (np.inf, fc_fit, t_fit, off)
        for fc in np.logspace(np.log10(max(fc_bounds[0], fc_fit / 3)),
                              np.log10(min(fc_bounds[1], fc_fit * 3)), 25):
            for t in (ts if fit_tstar else np.array([0.0])):
                mm, oo = mis_k(fc, t)
                if mm < bb[0]:
                    bb = (mm, fc, t, oo)
        jack_o.append(bb[3])
        jack_f.append(math.log10(bb[1]))
        jack_t.append(bb[2])

    def jack_sd(vals, full):
        vals = np.asarray(vals, dtype=float)
        n = vals.size
        if n < 3:
            return float("nan")
        return float(math.sqrt((n - 1) / n * np.sum((vals - vals.mean()) ** 2)))

    return {
        "ok": True,
        "omega0": float(omega0),
        "log10_omega0": float(off),
        "fc_hz": float(fc_fit),
        "tstar_s": float(t_fit),
        "rms_log10": float(rms_log),
        "n_points": int(f.size),
        "sd_log10_omega0": jack_sd(jack_o, off),
        "sd_log10_fc": jack_sd(jack_f, math.log10(fc_fit)),
        "sd_tstar": jack_sd(jack_t, t_fit),
        "model": model,
        "freq": f,
        "amp": a,
        "fit": brune_spectrum(f, omega0, fc_fit, t_fit, n_exp, gamma),
    }


# ==========================================================================
#  Geometrical spreading
# ==========================================================================
def geometrical_spreading(
    engine,
    phase: str,
    src_lat: float, src_lon: float, src_depth_km: float,
    sta_lat: float, sta_lon: float, sta_elev_m: float,
    mode: str = "ray",
) -> Dict[str, float]:
    r"""Body-wave geometrical spreading factor ``L`` in km.

    ``mode='hypocentral'`` returns the hypocentral distance, the usual
    approximation.  ``mode='ray'`` evaluates the exact 1-D result

        L^2 = X (dX/dp) cos(i_s) cos(i_r) / (p c_s^2)

    obtained from the ray-tube area of a point source in a laterally
    homogeneous medium.  ``dX/dp`` is evaluated by central differences on the
    exact two-point ray solver.  In a homogeneous medium the expression
    reduces identically to the hypocentral distance, which the test suite
    checks.
    """
    a = engine.compute(phase, src_lat, src_lon, src_depth_km,
                       sta_lat, sta_lon, sta_elev_m)
    dist = float(np.asarray(a.distance_km).ravel()[0])
    depth_diff = float(src_depth_km) + float(sta_elev_m) / 1000.0
    hypo = math.hypot(dist, depth_diff)
    out = {
        "distance_km": dist,
        "hypocentral_km": hypo,
        "branch": str(np.asarray(a.phase_name).ravel()[0]) if a.phase_name is not None else "",
        "takeoff_deg": float(np.asarray(a.takeoff_deg).ravel()[0]),
        "p_skm": float(np.asarray(a.p).ravel()[0]),
    }
    if mode != "ray" or not hasattr(engine, "compute_local"):
        out["spreading_km"] = hypo
        out["mode"] = "hypocentral"
        return out

    ph = "S" if str(phase).upper().startswith("S") else "P"
    recv_depth = -float(sta_elev_m) / 1000.0
    h = max(0.02, 0.002 * max(dist, 1.0))
    r1 = engine.compute_local(ph, np.array([src_depth_km]), np.array([dist - h]), recv_depth)
    r2 = engine.compute_local(ph, np.array([src_depth_km]), np.array([dist + h]), recv_depth)
    p1, p2 = float(r1["p"][0]), float(r2["p"][0])
    dpdx = (p2 - p1) / (2 * h)
    if not np.isfinite(dpdx) or abs(dpdx) < 1e-12:
        out["spreading_km"] = hypo
        out["mode"] = "hypocentral (dp/dX degenerate)"
        return out
    dxdp = 1.0 / dpdx

    p = out["p_skm"]
    v_src = float(engine.model.velocity_at(src_depth_km, ph))
    v_rec = float(engine.model.velocity_at(recv_depth, ph))
    sin_is = min(1.0, p * v_src)
    sin_ir = min(1.0, p * v_rec)
    cos_is = math.sqrt(max(1.0 - sin_is ** 2, 1e-9))
    cos_ir = math.sqrt(max(1.0 - sin_ir ** 2, 1e-9))
    val = dist * abs(dxdp) * cos_is * cos_ir / max(p * v_src ** 2, 1e-12)
    L = math.sqrt(max(val, 1e-12))
    out["spreading_km"] = float(L)
    out["mode"] = "ray-theoretical 1-D"
    out["dXdp"] = float(dxdp)
    return out


# ==========================================================================
#  Helpers
# ==========================================================================
def _amplitude_spectrum(tr, taper=0.05):
    """Single-taper amplitude spectrum of a trace: (freq, |A(f)| in units*s)."""
    data = np.asarray(tr.data, dtype=float)
    n = data.size
    if n < 16:
        return None, None
    data = data - data.mean()
    w = np.ones(n)
    m = max(1, int(taper * n))
    ramp = 0.5 * (1 - np.cos(np.pi * np.arange(m) / m))
    w[:m] = ramp
    w[-m:] = ramp[::-1]
    # correct for the power lost to the taper
    norm = math.sqrt(n / np.sum(w ** 2))
    spec = np.fft.rfft(data * w * norm)
    freq = np.fft.rfftfreq(n, d=tr.stats.delta)
    return freq, np.abs(spec) * tr.stats.delta


def _log_bin(freq, amp, fmin, fmax, n_bins):
    """Average a spectrum in logarithmically spaced frequency bins."""
    m = (freq >= fmin) & (freq <= fmax) & np.isfinite(amp) & (amp > 0)
    if m.sum() < 5:
        return None, None, None
    edges = np.logspace(np.log10(fmin), np.log10(fmax), n_bins + 1)
    idx = np.digitize(freq[m], edges) - 1
    f_out, a_out, n_out = [], [], []
    for b in range(n_bins):
        sel = idx == b
        if not np.any(sel):
            continue
        f_out.append(float(np.exp(np.mean(np.log(freq[m][sel])))))
        a_out.append(float(np.exp(np.mean(np.log(amp[m][sel])))))
        n_out.append(int(sel.sum()))
    if len(f_out) < 6:
        return None, None, None
    return np.array(f_out), np.array(a_out), np.array(n_out)


def _select_traces(stream, station, components):
    sel = [tr for tr in stream if tr.stats.station == station]
    if components == "vertical":
        return [tr for tr in sel if tr.stats.channel.endswith("Z")]
    if components == "horizontal":
        return [tr for tr in sel if not tr.stats.channel.endswith("Z")]
    return sel


def _robust_mean(values, mad_factor=3.0):
    """Median-centred mean after MAD outlier rejection."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), np.array([], dtype=bool), 0
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    scale = 1.4826 * mad
    if scale <= 0 or v.size < 4:
        keep = np.ones(v.size, dtype=bool)
    else:
        keep = np.abs(v - med) <= mad_factor * scale
        if keep.sum() < 2:
            keep = np.ones(v.size, dtype=bool)
    kept = v[keep]
    mean = float(np.mean(kept))
    sd = float(np.std(kept, ddof=1)) if kept.size > 1 else float("nan")
    se = sd / math.sqrt(kept.size) if kept.size > 1 else float("nan")
    return mean, se, keep, int(kept.size)


# ==========================================================================
#  Mw
# ==========================================================================
def compute_mw_spectral(
    stream,
    inventory,
    origin: Origin,
    picks: Sequence[Pick],
    stations: Dict[str, Station],
    engine,
    config: MagnitudeConfig,
) -> Optional[Magnitude]:
    """Spectral moment magnitude from displacement spectra."""
    if stream is None or len(stream) == 0:
        return None
    model: LayeredVelocityModel = getattr(engine, "model", None)

    phases = ["P", "S"] if config.mw_phase == "both" else [config.mw_phase.upper()]
    per_station: List[Dict[str, Any]] = []
    warnings: List[str] = []
    units, _units_why = resolve_input_units(stream, inventory, config)

    for pick in picks:
        ph = pick.phase_type
        if ph not in phases or not pick.use or pick.time is None:
            continue
        sta = stations.get(pick.station)
        if sta is None or not sta.has_coordinates():
            continue

        geom = geometrical_spreading(
            engine, ph, origin.latitude, origin.longitude, origin.depth_km,
            sta.latitude, sta.longitude, sta.elevation_m, config.spreading
        )
        branch = geom.get("branch", "")
        if branch.endswith("n"):
            warnings.append(f"{pick.station}: {branch} is a head wave -- excluded from Mw")
            continue

        traces = _select_traces(stream, pick.station,
                                "vertical" if ph == "P" else "horizontal")
        if not traces:
            traces = _select_traces(stream, pick.station, "all")
        if not traces:
            continue

        t1 = pick.time - config.signal_lead_s
        t2 = pick.time + config.signal_window_s
        tn2 = pick.time - config.signal_lead_s - 0.5
        tn1 = tn2 - config.noise_window_s

        comp_spectra = []
        comp_noise = []
        for tr in traces:
            try:
                w = tr.copy().trim(t1, t2)
                nz = tr.copy().trim(tn1, tn2)
                if w.stats.npts < 32 or nz.stats.npts < 32:
                    continue
                if units == "counts":
                    w.remove_response(inventory=inventory, output="DISP",
                                      water_level=60, pre_filt=None, plot=False)
                    nz.remove_response(inventory=inventory, output="DISP",
                                       water_level=60, pre_filt=None, plot=False)
                fs, as_ = _amplitude_spectrum(w)
                fn, an = _amplitude_spectrum(nz)
                if fs is None or fn is None:
                    continue
                # waveforms already in velocity or acceleration
                as_ = _to_displacement_spectrum(fs, as_, units)
                an = _to_displacement_spectrum(fn, an, units)
                comp_spectra.append((fs, as_))
                comp_noise.append((fn, an))
            except Exception as exc:  # pragma: no cover -- data dependent
                warnings.append(f"{pick.station}.{tr.stats.channel}: {exc}")
                continue

        if not comp_spectra:
            continue

        # vector amplitude spectrum over available components
        f_ref = comp_spectra[0][0]
        sig = np.zeros_like(f_ref)
        noi = np.zeros_like(f_ref)
        for (f_, a_), (fn_, an_) in zip(comp_spectra, comp_noise):
            sig += np.interp(f_ref, f_, a_) ** 2
            noi += np.interp(f_ref, fn_, an_) ** 2
        sig = np.sqrt(sig)
        noi = np.sqrt(noi)

        snr = np.where(noi > 0, sig / noi, np.inf)
        good = snr >= config.min_snr
        fmax_eff = min(config.fmax_hz, 0.4 / traces[0].stats.delta)
        band = (f_ref >= config.fmin_hz) & (f_ref <= fmax_eff) & good
        if band.sum() < 10:
            warnings.append(f"{pick.station}: SNR below {config.min_snr} over the fit band")
            continue

        fb, ab, nb = _log_bin(f_ref[band], sig[band], config.fmin_hz, fmax_eff,
                              config.n_log_bins)
        if fb is None:
            continue

        fit = fit_source_spectrum(
            fb, ab, weights=np.sqrt(nb), model=config.spectral_model,
            fc_bounds=config.fc_bounds, tstar_bounds=config.tstar_bounds,
            fit_tstar=config.fit_tstar,
        )
        if not fit.get("ok"):
            continue

        # --- moment ---
        if config.source_density_gcm3 is not None:
            rho = float(config.source_density_gcm3)
        else:
            rho = float(model.density_at(origin.depth_km)) if model else 2.7
        if config.source_velocity_kms is not None:
            c = float(config.source_velocity_kms)
        else:
            c = float(model.velocity_at(origin.depth_km, ph)) if model else (6.0 if ph == "P" else 3.5)

        radiation = config.radiation_p if ph == "P" else config.radiation_s
        L_km = geom["spreading_km"]
        # SI: rho kg/m3, c m/s, L m, Omega0 m*s
        rho_si = rho * 1000.0
        c_si = c * 1000.0
        L_si = L_km * 1000.0
        m0 = (4.0 * math.pi * rho_si * c_si ** 3 * L_si * fit["omega0"]) / (
            radiation * config.free_surface
        )
        mw = (2.0 / 3.0) * (math.log10(m0) - 9.1)
        sd_log_m0 = fit["sd_log10_omega0"]
        sd_mw = (2.0 / 3.0) * sd_log_m0 if np.isfinite(sd_log_m0) else float("nan")

        # source radius and stress drop
        beta = float(model.velocity_at(origin.depth_km, "S")) if model else 3.5
        k_corner = config.stress_drop_k_p if ph == "P" else config.stress_drop_k
        r_src = k_corner * beta * 1000.0 / max(fit["fc_hz"], 1e-6)
        stress_drop_pa = 7.0 * m0 / (16.0 * r_src ** 3) if r_src > 0 else float("nan")

        per_station.append({
            "station": pick.station,
            "phase": ph,
            "branch": branch,
            "distance_km": geom["distance_km"],
            "hypocentral_km": geom["hypocentral_km"],
            "spreading_km": L_km,
            "spreading_mode": geom["mode"],
            "omega0_ms": fit["omega0"],
            "fc_hz": fit["fc_hz"],
            "tstar_s": fit["tstar_s"],
            "Q_path": (geom["hypocentral_km"] / c / fit["tstar_s"])
            if fit["tstar_s"] > 1e-6 else float("inf"),
            "moment_nm": m0,
            "log10_moment": math.log10(m0),
            "value": mw,
            "uncertainty": sd_mw,
            "source_radius_m": r_src,
            "stress_drop_mpa": stress_drop_pa / 1e6,
            "rms_log10": fit["rms_log10"],
            "n_spectral_points": fit["n_points"],
            "used": True,
            "spectrum": {"freq": fb.tolist(), "amp": ab.tolist(),
                         "fit": fit["fit"].tolist()},
        })

    # ---- screen the per-station fits before averaging them ---------------
    # A fit whose corner frequency has walked onto its bound has not
    # converged, and every quantity derived from it is an artefact of the box.
    if config.reject_fc_on_bound:
        lo, hi = float(config.fc_bounds[0]), float(config.fc_bounds[1])
        for s in per_station:
            fc = float(s["fc_hz"])
            if not np.isfinite(fc) or fc <= lo * 1.001 or fc >= hi * 0.999:
                edge = "lower" if np.isfinite(fc) and fc <= lo * 1.001 else "upper"
                s["used"] = False
                s["exclude_reason"] = (
                    f"corner frequency pinned at the {edge} bound ({fc:.2f} Hz)"
                    " -- the spectral fit did not converge"
                )
                warnings.append(f"{s['station']}: {s['exclude_reason']}")

    # One spreading law for the whole network, or the moments are not
    # comparable.  Rescaling is exact: M0 is linear in the spreading factor.
    if config.require_consistent_spreading:
        live = [s for s in per_station if s["used"]]
        if len({s["spreading_mode"] for s in live}) > 1:
            n_exact = sum(1 for s in live
                          if abs(s["spreading_km"] - s["hypocentral_km"]) > 1e-9)
            for s in live:
                scale = s["hypocentral_km"] / max(s["spreading_km"], 1e-9)
                if abs(scale - 1.0) > 1e-12:
                    s["moment_nm"] *= scale
                    s["log10_moment"] = math.log10(s["moment_nm"])
                    s["value"] = (2.0 / 3.0) * (s["log10_moment"] - 9.1)
                    s["stress_drop_mpa"] *= scale
                s["spreading_km"] = s["hypocentral_km"]
                s["spreading_mode"] = "hypocentral (imposed for consistency)"
            warnings.append(
                f"the exact ray-tube spreading was available at only {n_exact} of "
                f"{len(live)} stations, so the hypocentral approximation was "
                "applied at all of them -- mixing the two laws biases the "
                "network moment by the ratio between them"
            )

    live = [s for s in per_station if s["used"]]
    if len(live) < config.min_stations:
        return None

    log_m0 = [s["log10_moment"] for s in live]
    mean_log_m0, se_log_m0, keep, n_keep = _robust_mean(log_m0, config.outlier_mad_factor)
    for s, k in zip(live, keep):
        s["used"] = bool(k)

    m0_net = 10.0 ** mean_log_m0
    mw_net = (2.0 / 3.0) * (mean_log_m0 - 9.1)
    sd_mw = (2.0 / 3.0) * se_log_m0 if np.isfinite(se_log_m0) else float("nan")
    fcs = [s["fc_hz"] for s, k in zip(live, keep) if k]
    sds = [s["stress_drop_mpa"] for s, k in zip(live, keep) if k]

    return Magnitude(
        magnitude_type="Mw",
        value=float(mw_net),
        uncertainty=float(sd_mw),
        station_count=n_keep,
        station_magnitudes=per_station,
        method=f"Spectral {config.spectral_model} fit of {config.mw_phase}-wave "
               f"displacement spectra; {config.spreading} geometrical spreading",
        scale_reference="Hanks & Kanamori (1979), Mw = 2/3 (log10 M0 - 9.1), M0 in N m",
        moment_nm=float(m0_net),
        moment_uncertainty_nm=float(m0_net * math.log(10) * se_log_m0)
        if np.isfinite(se_log_m0) else None,
        diagnostics={
            "median_fc_hz": float(np.median(fcs)) if fcs else float("nan"),
            "median_stress_drop_mpa": float(np.median(sds)) if sds else float("nan"),
            "scatter_log10_m0": float(np.std([v for v, k in zip(log_m0, keep) if k], ddof=1))
            if n_keep > 1 else float("nan"),
            "warnings": warnings[:40],
            "config": config.to_dict(),
        },
    )


# ==========================================================================
#  ML
# ==========================================================================
#: log10 of the factor converting a peak amplitude in nm on a magnification-1
#: Wood-Anderson into mm on the historical x2800 instrument: log10(2800) - 6.
_WA_NM_TO_MM_2800 = math.log10(2800.0) - 6.0


def _log_a0(distance_km: float, relation: str) -> float:
    """Return ``-log10 A0``, the distance attenuation term of the ML scale."""
    r = max(float(distance_km), 1.0)
    rel = (relation or "iaspei").lower()
    if rel.startswith("iaspei"):
        # IASPEI (2013) standard: ML = log10 A[nm] + 1.11 log10 R + 0.00189 R - 2.09
        return 1.11 * math.log10(r) + 0.00189 * r - 2.09
    if rel.startswith("hutton"):
        # Hutton & Boore (1987), southern California:
        #   ML = log10 A[mm, WA x2800] + 1.110 log10(r/100) + 0.00189 (r-100) + 3.0
        # Our amplitude is nm on a magnification-1 Wood-Anderson, so
        #   log10 A[mm, x2800] = log10 A[nm] + log10(2800) - 6.
        return (1.110 * math.log10(r / 100.0) + 0.00189 * (r - 100.0) + 3.0
                + _WA_NM_TO_MM_2800)
    # Richter's original tabulation, interpolated in log distance
    d = np.array([5, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 600])
    a = np.array([1.4, 1.5, 1.7, 2.1, 2.4, 2.6, 2.8, 3.0, 3.0, 3.3, 3.5, 3.9, 4.3, 4.5, 4.7])
    # Richter's -log A0 is tabulated for A in mm on a x2800 Wood-Anderson;
    # convert from nm at magnification 1.
    return float(np.interp(math.log10(r), np.log10(d), a)) + _WA_NM_TO_MM_2800


def compute_ml(
    stream, inventory, origin: Origin, picks, stations, config: MagnitudeConfig
) -> Optional[Magnitude]:
    """Local (Richter) magnitude from simulated Wood-Anderson displacement."""
    if stream is None or len(stream) == 0:
        return None
    units, _units_why = resolve_input_units(stream, inventory, config)

    per_station: List[Dict[str, Any]] = []
    seen = set()
    for pick in picks:
        if pick.station in seen:
            continue
        sta = stations.get(pick.station)
        if sta is None or not sta.has_coordinates():
            continue
        dist, _az, _b = geodetic_distance_az(origin.latitude, origin.longitude,
                                             sta.latitude, sta.longitude)
        hypo = math.hypot(dist, origin.depth_km + sta.elevation_m / 1000.0)
        if hypo > config.ml_max_distance_km:
            continue
        traces = _select_traces(stream, pick.station, config.ml_components)
        if not traces:
            continue
        seen.add(pick.station)

        amps_nm = []
        for tr in traces:
            try:
                w = tr.copy()
                w.detrend("demean")
                if units == "counts":
                    w.remove_response(inventory=inventory, output="DISP",
                                      water_level=60, plot=False)
                    w.simulate(paz_simulate=WOOD_ANDERSON, water_level=10.0)
                else:
                    w.simulate(paz_simulate=_wood_anderson_for(units), water_level=10.0)
                # peak displacement in nanometres
                amps_nm.append(float(np.max(np.abs(w.data))) * 1e9)
            except Exception:
                continue
        if not amps_nm:
            continue

        # IASPEI: use the maximum of the two horizontals (not their vector sum)
        amp = float(np.max(amps_nm))
        if amp <= 0:
            continue
        corr = float((sta.magnitude_corrections or {}).get("ML", 0.0))
        ml = math.log10(amp) + _log_a0(hypo, config.ml_relation) + corr
        per_station.append({
            "station": pick.station,
            "amplitude_nm": amp,
            "distance_km": dist,
            "hypocentral_km": hypo,
            "station_correction": corr,
            "value": ml,
            "used": True,
        })

    if len(per_station) < config.min_stations:
        return None
    vals = [s["value"] for s in per_station]
    mean, se, keep, n_keep = _robust_mean(vals, config.outlier_mad_factor)
    for s, k in zip(per_station, keep):
        s["used"] = bool(k)
    return Magnitude(
        magnitude_type="ML", value=float(mean), uncertainty=float(se),
        station_count=n_keep, station_magnitudes=per_station,
        method=f"Wood-Anderson simulated displacement, {config.ml_components} components",
        scale_reference={
            "iaspei": "IASPEI (2013) standard ML",
            "hutton_boore": "Hutton & Boore (1987)",
            "richter": "Richter (1935) -log A0 table",
        }.get(config.ml_relation, config.ml_relation),
        diagnostics={"scatter": float(np.std([v for v, k in zip(vals, keep) if k], ddof=1))
                     if n_keep > 1 else float("nan")},
    )


# ==========================================================================
#  mb
# ==========================================================================
#: Coarse digitisation of the Gutenberg-Richter P-wave calibration Q(Delta, h).
#: Rows are focal depths in km, columns epicentral distances in degrees.
#: THIS TABLE IS APPROXIMATE.  It reproduces the shape of the published
#: calibration to about +-0.15 magnitude units and is provided so the code path
#: is complete; replace it with an authoritative digitisation before using mb
#: in a publication.  ``compute_mb`` emits a warning saying exactly this.
_MB_DELTAS = np.array([20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100],
                      dtype=float)
_MB_DEPTHS = np.array([0, 15, 40, 100, 200, 300, 400, 500, 600], dtype=float)
_MB_Q = np.array([
    [6.60, 6.62, 6.65, 6.68, 6.72, 6.76, 6.80, 6.84, 6.88, 6.92, 6.96, 7.00, 7.05, 7.10, 7.16, 7.22, 7.28],
    [6.62, 6.64, 6.67, 6.70, 6.74, 6.78, 6.82, 6.86, 6.90, 6.94, 6.98, 7.02, 7.07, 7.12, 7.18, 7.24, 7.30],
    [6.68, 6.70, 6.73, 6.76, 6.80, 6.84, 6.87, 6.91, 6.95, 6.99, 7.03, 7.07, 7.12, 7.17, 7.22, 7.28, 7.34],
    [6.80, 6.82, 6.84, 6.87, 6.90, 6.93, 6.96, 7.00, 7.04, 7.08, 7.12, 7.16, 7.20, 7.25, 7.30, 7.35, 7.41],
    [6.95, 6.96, 6.98, 7.00, 7.03, 7.06, 7.09, 7.12, 7.16, 7.20, 7.24, 7.28, 7.32, 7.36, 7.41, 7.46, 7.52],
    [7.02, 7.03, 7.05, 7.07, 7.10, 7.13, 7.16, 7.19, 7.22, 7.26, 7.30, 7.34, 7.38, 7.42, 7.47, 7.52, 7.57],
    [7.06, 7.07, 7.09, 7.11, 7.14, 7.17, 7.20, 7.23, 7.26, 7.30, 7.34, 7.38, 7.42, 7.46, 7.50, 7.55, 7.60],
    [7.08, 7.09, 7.11, 7.13, 7.16, 7.19, 7.22, 7.25, 7.28, 7.32, 7.36, 7.40, 7.44, 7.48, 7.52, 7.57, 7.62],
    [7.08, 7.09, 7.11, 7.14, 7.17, 7.20, 7.23, 7.26, 7.29, 7.33, 7.37, 7.41, 7.45, 7.49, 7.53, 7.58, 7.63],
])


def _mb_q(delta_deg: float, depth_km: float) -> float:
    d = float(np.clip(delta_deg, _MB_DELTAS[0], _MB_DELTAS[-1]))
    h = float(np.clip(depth_km, _MB_DEPTHS[0], _MB_DEPTHS[-1]))
    i = int(np.clip(np.searchsorted(_MB_DEPTHS, h) - 1, 0, _MB_DEPTHS.size - 2))
    wz = (h - _MB_DEPTHS[i]) / (_MB_DEPTHS[i + 1] - _MB_DEPTHS[i])
    row = (1 - wz) * _MB_Q[i] + wz * _MB_Q[i + 1]
    return float(np.interp(d, _MB_DELTAS, row))


def compute_mb(
    stream, inventory, origin: Origin, picks, stations, config: MagnitudeConfig
) -> Optional[Magnitude]:
    """Short-period body-wave magnitude (teleseismic distances only)."""
    if stream is None or len(stream) == 0:
        return None
    units, _units_why = resolve_input_units(stream, inventory, config)
    per_station: List[Dict[str, Any]] = []
    for pick in picks:
        if pick.phase_type != "P" or pick.time is None:
            continue
        sta = stations.get(pick.station)
        if sta is None or not sta.has_coordinates():
            continue
        dist_km, _az, _b = geodetic_distance_az(origin.latitude, origin.longitude,
                                                sta.latitude, sta.longitude)
        delta = dist_km / 111.19492664455873
        if delta < 20.0 or delta > 100.0:
            continue
        traces = _select_traces(stream, pick.station, "vertical")
        if not traces:
            continue
        tr = traces[0].copy()
        try:
            tr.trim(pick.time - 1.0, pick.time + config.mb_window_s)
            if units == "counts":
                tr.remove_response(inventory=inventory, output="VEL",
                                   water_level=60, plot=False)
            elif units == "displacement":
                tr.detrend("demean")
                tr.differentiate()
            elif units == "acceleration":
                tr.detrend("demean")
                tr.integrate()
            tr.filter("bandpass", freqmin=1.0 / config.mb_period_band[1],
                      freqmax=1.0 / config.mb_period_band[0], corners=4, zerophase=True)
        except Exception:
            continue
        data = np.asarray(tr.data, dtype=float)
        if data.size < 16:
            continue
        # amplitude and period of the largest cycle (zero-crossing based)
        i_max = int(np.argmax(np.abs(data)))
        amp_m = float(np.abs(data[i_max]))
        zc = np.flatnonzero(np.diff(np.signbit(data)))
        period = float(config.mb_period_band[0])
        if zc.size >= 2:
            before = zc[zc < i_max]
            after = zc[zc > i_max]
            if before.size and after.size:
                period = 2.0 * (after[0] - before[-1]) * tr.stats.delta
        period = float(np.clip(period, config.mb_period_band[0], config.mb_period_band[1]))
        amp_um = amp_m * 1e6 / (2 * math.pi / period)   # velocity -> displacement
        if amp_um <= 0:
            continue
        q = _mb_q(delta, origin.depth_km)
        corr = float((sta.magnitude_corrections or {}).get("mb", 0.0))
        per_station.append({
            "station": pick.station, "delta_deg": delta,
            "amplitude_um": amp_um, "period_s": period,
            "Q": q, "station_correction": corr,
            "value": math.log10(amp_um / period) + q + corr, "used": True,
        })

    if not per_station:
        return None
    vals = [s["value"] for s in per_station]
    mean, se, keep, n_keep = _robust_mean(vals, config.outlier_mad_factor)
    for s, k in zip(per_station, keep):
        s["used"] = bool(k)
    return Magnitude(
        magnitude_type="mb", value=float(mean), uncertainty=float(se),
        station_count=n_keep, station_magnitudes=per_station,
        method="log10(A/T) + Q(Delta, h), vertical short-period P",
        scale_reference="Gutenberg & Richter (1956) calibration",
        diagnostics={
            "calibration_warning":
                "The built-in Q(Delta, h) table is an approximate digitisation "
                "(about +-0.15 m.u.).  Load an authoritative table before "
                "reporting mb values.",
        },
    )


# ==========================================================================
#  Md
# ==========================================================================
def compute_md(
    stream, origin: Origin, picks, stations, config: MagnitudeConfig
) -> Optional[Magnitude]:
    """Coda duration magnitude with an automatic duration measurement."""
    if stream is None or len(stream) == 0 or origin.time is None:
        return None
    a, b, c = config.md_coefficients
    per_station: List[Dict[str, Any]] = []
    seen = set()

    for pick in picks:
        if pick.station in seen or pick.time is None:
            continue
        sta = stations.get(pick.station)
        if sta is None or not sta.has_coordinates():
            continue
        traces = _select_traces(stream, pick.station, "vertical") or \
            _select_traces(stream, pick.station, "all")
        if not traces:
            continue
        tr = traces[0].copy()
        try:
            tr.detrend("demean")
            tr.filter("bandpass", freqmin=config.md_filter_hz[0],
                      freqmax=min(config.md_filter_hz[1], 0.45 / tr.stats.delta),
                      corners=4, zerophase=True)
        except Exception:
            continue

        t0 = tr.stats.starttime
        noise_end = pick.time - 1.0
        if noise_end <= t0 + 1.0:
            continue
        seen.add(pick.station)
        noise = tr.copy().trim(t0, noise_end)
        if noise.stats.npts < 20:
            continue
        rms_noise = float(np.sqrt(np.mean(np.asarray(noise.data, dtype=float) ** 2)))
        if rms_noise <= 0:
            continue

        data = np.abs(np.asarray(tr.data, dtype=float))
        win = max(3, int(round(1.0 / tr.stats.delta)))
        kern = np.ones(win) / win
        env = np.convolve(data, kern, mode="same")
        thr = config.md_noise_factor * rms_noise
        above = np.flatnonzero(env > thr)
        i_pick = int((pick.time - t0) / tr.stats.delta)
        above = above[above > i_pick]
        if above.size == 0:
            continue
        t_end = t0 + float(above[-1]) * tr.stats.delta
        tau = float(t_end - origin.time)
        if tau <= 1.0 or tau > config.md_max_duration_s:
            continue

        dist, _az, _b = geodetic_distance_az(origin.latitude, origin.longitude,
                                             sta.latitude, sta.longitude)
        corr = float((sta.magnitude_corrections or {}).get("Md", 0.0))
        md = a + b * math.log10(tau) + c * dist + corr
        per_station.append({
            "station": pick.station, "duration_s": tau, "distance_km": dist,
            "noise_rms": rms_noise, "threshold_factor": config.md_noise_factor,
            "station_correction": corr, "value": md, "used": True,
        })

    if not per_station:
        return None
    vals = [s["value"] for s in per_station]
    mean, se, keep, n_keep = _robust_mean(vals, config.outlier_mad_factor)
    for s, k in zip(per_station, keep):
        s["used"] = bool(k)
    return Magnitude(
        magnitude_type="Md", value=float(mean), uncertainty=float(se),
        station_count=n_keep, station_magnitudes=per_station,
        method=f"Md = {a} + {b} log10(tau) + {c} * Delta_km, "
               f"tau measured where the {config.md_filter_hz[0]}-{config.md_filter_hz[1]} Hz "
               f"envelope falls to {config.md_noise_factor}x the pre-event RMS",
        scale_reference="Lee et al. (1972) form; coefficients configurable",
        diagnostics={},
    )


# ==========================================================================
#  Driver
# ==========================================================================
def compute_magnitudes(
    stream,
    inventory,
    origin: Origin,
    picks: Sequence[Pick],
    stations: Dict[str, Station],
    engine=None,
    config: Optional[MagnitudeConfig] = None,
) -> List[Magnitude]:
    """Compute every enabled magnitude scale and return them, Mw first."""
    cfg = config or MagnitudeConfig()
    out: List[Magnitude] = []
    units, units_why = (None, "")
    if cfg.compute_mw or cfg.compute_ml or cfg.compute_mb:
        units, units_why = resolve_input_units(stream, inventory, cfg)
    if cfg.compute_mw and engine is not None:
        m = compute_mw_spectral(stream, inventory, origin, picks, stations, engine, cfg)
        if m:
            out.append(m)
    if cfg.compute_ml:
        m = compute_ml(stream, inventory, origin, picks, stations, cfg)
        if m:
            out.append(m)
    if cfg.compute_mb:
        m = compute_mb(stream, inventory, origin, picks, stations, cfg)
        if m:
            out.append(m)
    if cfg.compute_md:
        m = compute_md(stream, origin, picks, stations, cfg)
        if m:
            out.append(m)
    for m in out:
        if m.magnitude_type != "Md" and units:
            m.diagnostics["input_units"] = units
            m.diagnostics["input_units_evidence"] = units_why
    return out
