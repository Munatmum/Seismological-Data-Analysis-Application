"""
================================================================================
 inversion.py  --  Waveform inversion for the moment tensor
================================================================================

The Green's functions of :mod:`modules.mtinv.greens` are linear in the moment
tensor, so a full or deviatoric moment tensor is a linear least-squares
problem and there is no excuse for solving it approximately.  What is *not*
linear is everything around it -- the source depth, the alignment of the
synthetics with the data, and the double-couple constraint -- and those are
searched.

The scheme
----------
1. **Design matrix.**  Six columns, one per independent tensor component, each
   the concatenation over stations and components of the corresponding
   Green's function, filtered exactly as the data are and resampled onto the
   data's own time base.  Filtering the synthetics with the *same* filter as
   the data, rather than comparing a filtered record with an unfiltered
   synthetic, is not a detail: a causal filter shifts the waveform and the
   inversion would absorb the shift into the mechanism.
2. **Alignment.**  Each station gets one time shift, found by cross-
   correlation against the current synthetic and bounded by
   ``max_shift_s``.  The shift is a statement about the velocity model, not
   about the source, so it is reported per station and a large one is a
   warning rather than a success.
3. **Solve.**  ``full`` is a plain least-squares fit of six parameters;
   ``deviatoric`` imposes ``tr(M) = 0`` by eliminating one parameter exactly
   (not by penalising it); ``dc`` searches orientations and solves the scalar
   moment linearly for each, which is exact because a double couple of fixed
   orientation is a one-parameter family.
4. **Depth.**  The whole thing is repeated over a set of depths; the misfit
   curve against depth is the most informative single output of a regional
   moment-tensor inversion and is returned in full, not just its minimum.
5. **Uncertainty.**  A leave-one-station-out jackknife and a bootstrap over
   stations, both reported as the spread of the resulting mechanisms (Kagan
   angle) and of the source type on the lune -- which is the honest way to say
   whether a non-double-couple component is required by the data or is an
   artefact of one noisy station.

Misfit
------
Variance reduction, in percent, over all used samples:

    VR = 100 (1 - SUM (d - s)^2 / SUM d^2)

reported in total, per station and per component.  The L2 norm is what makes
the problem linear; an L1 or a correlation-based misfit would be more robust
but would forfeit that, so robustness is obtained instead by down-weighting
stations whose individual variance reduction is poor and by the jackknife.

References
----------
Dreger, D.S. (2003). TDMT_INV: Time domain seismic moment tensor inversion.
    *International Handbook of Earthquake and Engineering Seismology*.
Minson, S.E. & Dreger, D.S. (2008). Stable inversions for complete moment
    tensors. *GJI* 174, 585-592.
Vavrycuk, V. (2015). Moment tensor decompositions revisited. *J. Seismol.* 19,
    231-252.
Tape, W. & Tape, C. (2012). A geometric setting for moment tensors. *GJI* 190,
    476-498.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from modules.mechanism.tensor import (
    MomentTensor, kagan_angle, matrix_from_voigt, mt_from_sdr, mw_from_m0,
    voigt_from_matrix,
)

from .greens import GreensResult, VOIGT_LABELS

__all__ = [
    "TraceData", "InversionConfig", "MTSolution", "DepthScan",
    "bandpass", "build_design", "invert_moment_tensor", "depth_scan",
    "jackknife_stations", "bootstrap_stations",
]

_EPS = 1.0e-30
COMPONENTS = ("N", "E", "Z")            # Z is positive DOWN, as in the Green's


# ==========================================================================
@dataclass
class TraceData:
    """One station's three-component record, ready for inversion.

    ``data`` has shape ``(nt, 3)`` in **NED** (north, east, down) and must be
    **displacement in metres** with the instrument response removed -- the
    moment tensor is in N m and the Green's functions are displacement per
    unit moment, so a record in counts produces a moment tensor in counts.
    """

    station: str
    data: np.ndarray
    dt: float
    distance_km: float
    azimuth_deg: float
    #: Time of the first sample relative to the origin time, seconds.
    start_offset_s: float = 0.0
    network: str = ""
    weight: float = 1.0
    use_components: Tuple[bool, bool, bool] = (True, True, True)
    use: bool = True
    exclude_reason: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=float)
        if self.data.ndim != 2 or self.data.shape[1] != 3:
            raise ValueError("data must have shape (nt, 3) in NED")

    @property
    def nt(self) -> int:
        return int(self.data.shape[0])


@dataclass
class InversionConfig:
    """Bands, windows, weights and what is being solved for."""

    bandpass_hz: Tuple[float, float] = (0.02, 0.10)
    corners: int = 3
    zerophase: bool = True
    #: ``'station'`` (default): every station gets its own window, from
    #: ``window_pre_s`` before the fastest arrival (distance / ``window_vmax_kms``)
    #: to ``window_post_s`` after the slowest (distance / ``window_vmin_kms``), so
    #: the surface waves are inside the window at every distance.
    #: ``'fixed'``: the same ``window_start_s`` .. ``+window_s`` after the origin
    #: for every station -- which drops the surface waves of distant stations.
    window_mode: str = "station"
    window_vmax_kms: float = 8.0
    window_vmin_kms: float = 2.6
    window_pre_s: float = 10.0
    #: 60 s: at the low corner of a regional band (0.02-0.05 Hz) a shorter
    #: tail leaves less than two periods of the surface wave in the window.
    window_post_s: float = 60.0
    #: Length of the window used, in seconds from the window start (fixed mode).
    window_s: float = 120.0
    #: Where the window starts, relative to the origin time (fixed mode).
    window_start_s: float = 0.0
    constraint: str = "deviatoric"          # 'full' | 'deviatoric' | 'dc'
    max_shift_s: float = 8.0
    n_shift_iterations: int = 3
    #: Distance weighting exponent: each station is scaled by
    #: ``(distance / reference)^exponent`` so that the far stations are not
    #: swamped by the near ones.  1.0 undoes geometrical spreading to first
    #: order; 0 leaves the amplitudes alone.
    distance_weight_exponent: float = 1.0
    reference_distance_km: float = 100.0
    #: Stations whose own variance reduction is below this are down-weighted
    #: on the second pass, and reported.
    station_vr_floor: float = -20.0
    downweight_bad_stations: bool = True
    #: Double-couple grid, degrees.
    dc_d_strike: float = 10.0
    dc_d_dip: float = 10.0
    dc_d_rake: float = 10.0
    dc_refine_deg: float = 2.0
    seed: int = 20260920

    def to_dict(self) -> Dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in self.__dict__.items()}


@dataclass
class MTSolution:
    """A moment tensor with its fit, its alignment and its uncertainty."""

    moment_tensor: MomentTensor
    depth_km: float
    variance_reduction: float
    station_vr: Dict[str, float] = field(default_factory=dict)
    component_vr: Dict[str, float] = field(default_factory=dict)
    time_shifts_s: Dict[str, float] = field(default_factory=dict)
    correlation: Dict[str, float] = field(default_factory=dict)
    n_stations: int = 0
    n_samples: int = 0
    constraint: str = ""
    condition_number: float = float("nan")
    covariance: Optional[np.ndarray] = None
    synthetics: Dict[str, np.ndarray] = field(default_factory=dict)
    observed: Dict[str, np.ndarray] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def mw(self) -> float:
        return self.moment_tensor.mw

    @property
    def magnitude_valid(self) -> bool:
        """False when the data were not ground motion in SI units (e.g. raw
        counts): the mechanism may still be usable, the moment is not."""
        return bool(self.diagnostics.get("magnitude_valid", True))

    @property
    def magnitude_note(self) -> str:
        return str(self.diagnostics.get("magnitude_note", ""))

    @property
    def mw_text(self) -> str:
        """``Mw`` for display: the number, or 'n/a' with the reason."""
        if not self.magnitude_valid:
            return "n/a (counts)" if "counts" in self.magnitude_note else "n/a"
        return f"{self.mw:.2f}"

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items()
             if k not in ("moment_tensor", "covariance", "synthetics", "observed")}
        d["moment_tensor"] = self.moment_tensor.to_dict()
        d["covariance"] = (np.asarray(self.covariance).tolist()
                           if self.covariance is not None else None)
        return d

    def __repr__(self) -> str:       # pragma: no cover -- cosmetic
        dec = self.moment_tensor.decomposition
        return (f"<MT Mw {self.mw_text} at {self.depth_km:.1f} km, "
                f"VR {self.variance_reduction:.1f} %, "
                f"DC {dec.dc_percent:.0f} % CLVD {dec.clvd_percent:+.0f} % "
                f"ISO {dec.iso_percent:+.0f} %>")


@dataclass
class DepthScan:
    depths_km: List[float]
    solutions: List[MTSolution]
    best_index: int = 0

    @property
    def best(self) -> MTSolution:
        return self.solutions[self.best_index]

    def curve(self) -> Tuple[np.ndarray, np.ndarray]:
        return (np.asarray(self.depths_km),
                np.asarray([s.variance_reduction for s in self.solutions]))


# ==========================================================================
#  Signal handling
# ==========================================================================
def bandpass(x: np.ndarray, dt: float, band: Tuple[float, float],
             corners: int = 3, zerophase: bool = True) -> np.ndarray:
    """Butterworth band-pass along the first axis.

    The *same* function is applied to the data and to every Green's function,
    which is what makes the comparison meaningful; a zero-phase filter is the
    default because a causal one would delay the synthetics and the inversion
    would pay for it with a rotated mechanism.
    """
    from scipy.signal import butter, sosfilt, sosfiltfilt

    nyq = 0.5 / float(dt)
    lo = max(float(band[0]) / nyq, 1e-8)
    hi = min(float(band[1]) / nyq, 0.999999)
    x = np.asarray(x, dtype=float)
    if hi <= lo:
        return x
    sos = butter(int(corners), [lo, hi], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=0) if zerophase else sosfilt(sos, x, axis=0)


def _resample(y: np.ndarray, dt_in: float, t0_in: float,
              n_out: int, dt_out: float, t0_out: float) -> np.ndarray:
    """Interpolate a series onto another time base (linear in time)."""
    t_in = t0_in + np.arange(y.shape[0]) * dt_in
    t_out = t0_out + np.arange(n_out) * dt_out
    if y.ndim == 1:
        return np.interp(t_out, t_in, y, left=0.0, right=0.0)
    return np.stack([np.interp(t_out, t_in, y[:, c], left=0.0, right=0.0)
                     for c in range(y.shape[1])], axis=-1)


def _shift_series(y: np.ndarray, samples: float) -> np.ndarray:
    """Delay by a fractional number of samples (cubic, local, no wrap)."""
    n = y.shape[0]
    i = np.arange(n, dtype=float) - float(samples)
    lo = np.floor(i).astype(int)
    frac = (i - lo)

    def at(j):
        return y[np.clip(j, 0, n - 1)]

    p0, p1, p2, p3 = at(lo - 1), at(lo), at(lo + 1), at(lo + 2)
    tt = frac if y.ndim == 1 else frac[:, None]
    out = 0.5 * ((2.0 * p1) + (-p0 + p2) * tt
                 + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * tt ** 2
                 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * tt ** 3)
    mask = (i < 0) if y.ndim == 1 else (i < 0)[:, None]
    return np.where(mask, 0.0, out)


# ==========================================================================
#  Design matrix
# ==========================================================================
class _Rows(list):
    """``(station, component)`` per data block, plus each block's length.

    The blocks are NOT all the same length: every station has its own window
    (and a record may cut one short), so anything that walks the data vector
    block by block must use these lengths, never ``len(d) // len(rows)``.
    """

    def __init__(self, *a):
        super().__init__(*a)
        self.lengths: List[int] = []


def _blocks(rows, n_total: int):
    """Yield ``(row, start, stop)`` for each data block."""
    lengths = getattr(rows, "lengths", None)
    if not lengths or len(lengths) != len(rows):
        n = n_total // max(len(rows), 1)
        lengths = [n] * len(rows)
    off = 0
    for row, n in zip(rows, lengths):
        yield row, off, off + int(n)
        off += int(n)


def _greens_index(tr, g_r, g_az, pos: int, n_rec: int) -> int:
    """Receiver index in a GreensResult that matches ``tr``'s distance and azimuth."""
    if g_r.size == n_rec and n_rec > 0:
        daz = np.abs(((g_az - float(tr.azimuth_deg)) + 180.0) % 360.0 - 180.0)
        mis = np.abs(g_r - float(tr.distance_km)) + 0.01 * daz
        k = int(np.argmin(mis))
        if mis[k] < 0.05:
            return k
        raise ValueError(
            f"no Green's functions for {tr.station} at {tr.distance_km:.1f} km, "
            f"az {tr.azimuth_deg:.1f} deg -- recompute them for the current "
            f"station selection")
    if pos < n_rec:                    # no geometry recorded: positional lookup
        return pos
    raise ValueError(f"no Green's functions for {tr.station}")


def station_window(distance_km: float, config: "InversionConfig",
                   greens_length_s: Optional[float] = None) -> Tuple[float, float]:
    """``(t0, t1)`` in seconds after the origin of the window fitted at one station.

    In ``'station'`` mode the window follows the move-out: it opens
    ``window_pre_s`` before ``distance / window_vmax_kms`` (ahead of P) and
    closes ``window_post_s`` after ``distance / window_vmin_kms`` (behind the
    Rayleigh and Love waves).  It is clipped to the Green's function record,
    beyond which the synthetics do not exist.
    """
    if str(getattr(config, "window_mode", "fixed")) == "station":
        dkm = max(float(distance_km), 0.0)
        t0 = max(0.0, dkm / float(config.window_vmax_kms) - float(config.window_pre_s))
        t1 = dkm / float(config.window_vmin_kms) + float(config.window_post_s)
    else:
        t0 = float(config.window_start_s)
        t1 = t0 + float(config.window_s)
    if greens_length_s is not None and np.isfinite(greens_length_s):
        t1 = min(t1, float(greens_length_s))
    return t0, max(t1, t0)

def build_design(greens: GreensResult, traces: Sequence[TraceData],
                 config: InversionConfig, moment_history: np.ndarray,
                 shifts_s: Optional[Dict[str, float]] = None
                 ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, int]], np.ndarray]:
    """Assemble ``(A, d, rows, weights)`` for the least-squares problem.

    ``A`` has shape ``(n_rows, 6)``, ``d`` the data vector, ``rows`` labels
    each block as ``(station, component index)`` and ``weights`` gives the
    per-sample weight actually applied (already folded into ``A`` and ``d``).

    The Green's functions are convolved with ``moment_history`` -- the source
    time function -- band-passed with the data's filter, and interpolated onto
    each station's own sampling before any comparison is made.
    """
    gt = greens.to_time(moment_history)            # (n_rec, 6, nt, 3)
    g_dt = float(greens.config.get("dt", 1.0))
    n_g = gt.shape[2]
    # The Green's functions start at the origin time by construction.
    g_t0 = 0.0

    shifts_s = dict(shifts_s or {})
    A_blocks, d_blocks, w_blocks = [], [], []
    rows = _Rows()

    g_len_s = n_g * g_dt
    g_r = np.asarray(getattr(greens, "distances_km", []), dtype=float).ravel()
    g_az = np.asarray(getattr(greens, "azimuths_deg", []), dtype=float).ravel()
    for pos, tr in enumerate(traces):
        if not tr.use:
            continue
        # Pair the trace with ITS Green's functions by geometry, never by list
        # position: the bootstrap reorders and duplicates stations, and the
        # Green's functions are computed for the used stations only, so the
        # n-th trace is not in general the n-th receiver.
        idx = _greens_index(tr, g_r, g_az, pos, gt.shape[0])
        t0, t1 = station_window(tr.distance_km, config, g_len_s)
        n_win = int(round((t1 - t0) / tr.dt))
        i0 = int(round((t0 - tr.start_offset_s) / tr.dt))
        # Snap the window start onto the trace's own samples, so the synthetic
        # is interpolated at exactly the times the data were recorded.
        if i0 < 0:                       # record starts after the window opens
            n_win += i0
            i0 = 0
        n_win = min(n_win, tr.nt - i0)
        t0 = tr.start_offset_s + i0 * tr.dt
        if n_win < 8:
            continue

        # Filter the whole record and then cut the window, never the other
        # way round: filtering a short window puts the filter's own edge
        # transient inside the data being fitted, and because the Green's
        # functions are filtered over their full length the two would no
        # longer be treated identically.
        obs = bandpass(tr.data, tr.dt, config.bandpass_hz,
                       config.corners, config.zerophase)[i0:i0 + n_win]
        shift = float(shifts_s.get(tr.station, 0.0))
        wgt = float(tr.weight) * (max(tr.distance_km, 1.0)
                                  / config.reference_distance_km) ** config.distance_weight_exponent

        for c in range(3):
            if not tr.use_components[c]:
                continue
            cols = []
            for b in range(6):
                g = gt[idx, b, :, c]
                g = bandpass(g, g_dt, config.bandpass_hz, config.corners,
                             config.zerophase)
                # A positive shift means the observed arrival is LATER than
                # the prediction -- the model is too fast for this path -- so
                # the synthetic is delayed by moving its time origin forward.
                # The opposite sign converges just as smoothly onto a wrong
                # answer, so the sign is fixed here and checked by the test
                # that plants known shifts and requires them back.
                g = _resample(g, g_dt, g_t0 + shift, n_win, tr.dt, t0)
                cols.append(g)
            A_blocks.append(np.stack(cols, axis=-1) * wgt)
            d_blocks.append(obs[:, c] * wgt)
            rows.append((tr.station, c))
            rows.lengths.append(int(n_win))
            w_blocks.append(np.full(n_win, wgt))

    if not A_blocks:
        raise ValueError("no usable data: check the window, the components "
                         "and the station selection")
    return (np.concatenate(A_blocks, axis=0), np.concatenate(d_blocks),
            rows, np.concatenate(w_blocks))


# ==========================================================================
#  Solving
# ==========================================================================
#: Basis of the five-dimensional deviatoric subspace, expressed in the same
#: Voigt order as everything else.  Imposing the trace constraint by
#: projecting onto this basis is exact; adding a penalty term instead would
#: leave a trace that depends on the penalty weight.
_DEV_BASIS = np.array([
    [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, -2.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
]).T                                     # (6, 5)


def _solve_linear(A: np.ndarray, d: np.ndarray, constraint: str
                  ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Least squares for the six components under the chosen constraint."""
    if constraint == "deviatoric":
        Ar = A @ _DEV_BASIS
        x, *_ = np.linalg.lstsq(Ar, d, rcond=None)
        m = _DEV_BASIS @ x
        Aeff = Ar
        basis = _DEV_BASIS
    else:
        Aeff = A
        x, *_ = np.linalg.lstsq(A, d, rcond=None)
        m = x
        basis = np.eye(6)
    sv = np.linalg.svd(Aeff, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-300))
    return m, basis, cond


def _variance_reduction(d: np.ndarray, s: np.ndarray) -> float:
    den = float(np.sum(d ** 2))
    if den <= 0:
        return float("nan")
    return 100.0 * (1.0 - float(np.sum((d - s) ** 2)) / den)


def _dc_grid(cfg: InversionConfig):
    ns = max(1, int(round(360.0 / cfg.dc_d_strike)))
    nd = max(1, int(round(90.0 / cfg.dc_d_dip)))
    nr = max(1, int(round(360.0 / cfg.dc_d_rake)))
    strike = np.arange(ns) * (360.0 / ns)
    dip = np.degrees(np.arccos((np.arange(nd) + 0.5) / nd))
    rake = -180.0 + np.arange(nr) * (360.0 / nr)
    S, D, R = np.meshgrid(strike, dip, rake, indexing="ij")
    return S.ravel(), D.ravel(), R.ravel()


def _solve_dc(A: np.ndarray, d: np.ndarray, cfg: InversionConfig
              ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Best pure double couple: a grid over orientation, exact in moment.

    For a fixed orientation the tensor is ``M0 * U`` with ``U`` the unit
    double couple, so the predicted data are ``M0 (A u)`` and the optimal
    ``M0`` is a one-line projection.  The grid therefore costs one matrix
    product for the whole search, not one least-squares solve per node.
    """
    from .greens import basis_tensors
    S, D, R = _dc_grid(cfg)
    U = np.stack([voigt_from_matrix(mt_from_sdr(s, dd, r, 1.0))
                  for s, dd, r in zip(S, D, R)], axis=0)       # (n, 6)
    P = A @ U.T                                                 # (n_rows, n)
    num = P.T @ d
    den = np.einsum("ij,ij->j", P, P)
    m0 = num / np.maximum(den, 1e-300)
    resid = float(np.sum(d ** 2))
    misfit = resid - 2.0 * m0 * num + m0 ** 2 * den
    best = int(np.argmin(misfit))

    # local refinement
    step = cfg.dc_refine_deg
    if step > 0:
        off = np.arange(-2, 3) * step
        Sg, Dg, Rg = np.meshgrid(S[best] + off, np.clip(D[best] + off, 0.5, 90.0),
                                 R[best] + off, indexing="ij")
        Sg, Dg, Rg = Sg.ravel() % 360.0, Dg.ravel(), ((Rg.ravel() + 180) % 360) - 180
        U2 = np.stack([voigt_from_matrix(mt_from_sdr(s, dd, r, 1.0))
                       for s, dd, r in zip(Sg, Dg, Rg)], axis=0)
        P2 = A @ U2.T
        num2 = P2.T @ d
        den2 = np.einsum("ij,ij->j", P2, P2)
        m02 = num2 / np.maximum(den2, 1e-300)
        mis2 = resid - 2.0 * m02 * num2 + m02 ** 2 * den2
        b2 = int(np.argmin(mis2))
        if mis2[b2] <= misfit[best]:
            return m02[b2] * U2[b2], {"strike": float(Sg[b2]), "dip": float(Dg[b2]),
                                      "rake": float(Rg[b2]),
                                      "n_grid": int(U.shape[0] + U2.shape[0])}
    return m0[best] * U[best], {"strike": float(S[best]), "dip": float(D[best]),
                                "rake": float(R[best]), "n_grid": int(U.shape[0])}


# ==========================================================================
#: Ground displacement of a local or regional earthquake is far below this
#: (a few mm even for M6 at 50 km); a larger peak can only be counts.
MAX_PLAUSIBLE_DISPLACEMENT_M = 0.5
#: Above this the "magnitude" is not an earthquake.
MAX_PLAUSIBLE_MW = 9.6


def check_data_units(traces: Sequence[TraceData], mw: float) -> Tuple[bool, str]:
    """Is the scalar moment meaningful?  ``(valid, reason)``.

    Three independent tests, any one of which is decisive: the data are
    declared as counts; the displacement passed to the inversion has a peak
    no real earthquake can produce; or the resulting Mw is impossible.
    """
    units = sorted({str(t.meta.get("units", "")) for t in traces if t.use} - {""})
    if "counts" in units:
        return False, ("the data are in counts (instrument response not removed): the "
                       "moment and Mw are in counts and meaningless")
    peaks = [float(np.nanmax(np.abs(t.data))) for t in traces if t.use and t.data.size]
    if peaks and max(peaks) > MAX_PLAUSIBLE_DISPLACEMENT_M:
        return False, (f"a peak displacement of {max(peaks):.3g} m is not ground motion; "
                       "these look like counts (instrument response not removed) "
                       "although the units were set to "
                       f"{', '.join(units) or 'displacement'}")
    if np.isfinite(mw) and mw > MAX_PLAUSIBLE_MW:
        return False, (f"Mw {mw:.1f} is physically impossible; the data are almost "
                       "certainly not in metres (counts, or a wrong unit setting)")
    return True, ""


def invert_moment_tensor(greens: GreensResult, traces: Sequence[TraceData],
                         config: Optional[InversionConfig] = None,
                         moment_history: Optional[np.ndarray] = None,
                         depth_km: Optional[float] = None) -> MTSolution:
    """Solve for the moment tensor at one depth, aligning as it goes."""
    cfg = config or InversionConfig()
    t_start = time.time()
    nt_g = int(greens.config.get("nt", 1024))
    if moment_history is None:
        moment_history = np.ones(nt_g)          # a step: the usual choice
    warnings: List[str] = []

    shifts: Dict[str, float] = {tr.station: 0.0 for tr in traces}
    weights: Dict[str, float] = {tr.station: float(tr.weight) for tr in traces}
    m = None
    A = d = None
    rows: List[Tuple[str, int]] = []

    for it in range(max(1, int(cfg.n_shift_iterations))):
        for tr in traces:
            tr.weight = weights.get(tr.station, tr.weight)
        A, d, rows, _w = build_design(greens, traces, cfg, moment_history, shifts)
        if cfg.constraint == "dc":
            m, dc_info = _solve_dc(A, d, cfg)
            cond = float("nan")
            basis = np.eye(6)
        else:
            m, basis, cond = _solve_linear(A, d, cfg.constraint)
            dc_info = {}
        s = A @ m
        if it == cfg.n_shift_iterations - 1:
            break
        # --- realign -----------------------------------------------------
        shifts = _update_shifts(rows, d, s, traces, cfg, shifts)
        if cfg.downweight_bad_stations:
            weights = _update_weights(rows, d, s, traces, cfg, weights, warnings)

    # ------------------------------------------------------------------ #
    M = matrix_from_voigt(m)
    mt = MomentTensor(M, source=f"waveform inversion ({cfg.constraint})")
    total_vr = _variance_reduction(d, A @ m)

    station_vr, component_vr, corr, syn, obs = _per_block(rows, d, A @ m)

    cov = None
    if cfg.constraint != "dc":
        resid = d - A @ m
        dof = max(len(d) - basis.shape[1], 1)
        sigma2 = float(np.sum(resid ** 2)) / dof
        Aeff = A @ basis
        try:
            cinv = np.linalg.pinv(Aeff.T @ Aeff)
            cov = basis @ (sigma2 * cinv) @ basis.T
        except np.linalg.LinAlgError:              # pragma: no cover
            cov = None

    if str(cfg.window_mode) == "station":
        g_len = nt_g * float(greens.config.get("dt", 1.0))
        cut = [tr.station for tr in traces if tr.use and
               tr.distance_km / cfg.window_vmin_kms + cfg.window_post_s > g_len + 1e-6]
        if cut:
            warnings.append(
                f"the Green's functions are only {g_len:.0f} s long, which ends "
                f"the window before the surface waves have passed at "
                f"{', '.join(sorted(cut))}.  Lengthen the record (more samples "
                f"or a larger time step) on the Green's functions tab.")
    mag_ok, mag_note = check_data_units(traces, mt.mw)
    if not mag_ok:
        warnings.insert(0, "Mw is not meaningful: " + mag_note + ".  Non-double-couple "
                        "percentages are also unreliable, because each station's gain "
                        "distorts its amplitudes differently.  Remove the instrument "
                        "response (Data tab) and invert again.")
    if total_vr < 40.0:
        warnings.append(
            f"variance reduction is only {total_vr:.0f} %.  Below about 40 % "
            f"the mechanism is not constrained by the waveforms; check the "
            f"depth, the alignment (the time shifts below), the band, and "
            f"whether the instrument response was in fact removed.")
    big = [k for k, v in shifts.items() if abs(v) > 0.8 * cfg.max_shift_s]
    if big:
        warnings.append(
            f"time shifts at the limit for {', '.join(sorted(big))}: the "
            f"velocity model does not predict the travel times to these "
            f"stations, so their contribution to the mechanism is suspect.")

    return MTSolution(
        moment_tensor=mt,
        depth_km=float(depth_km if depth_km is not None else greens.source_depth_km),
        variance_reduction=total_vr,
        station_vr=station_vr, component_vr=component_vr,
        time_shifts_s=dict(shifts), correlation=corr,
        n_stations=len({r[0] for r in rows}), n_samples=int(len(d)),
        constraint=cfg.constraint, condition_number=cond,
        covariance=cov, synthetics=syn, observed=obs,
        config=cfg.to_dict(),
        diagnostics={"elapsed_s": time.time() - t_start,
                     "windows": {tr.station: list(station_window(
                         tr.distance_km, cfg, nt_g * float(greens.config.get("dt", 1.0))))
                         for tr in traces if tr.use},
                     "voigt": list(VOIGT_LABELS),
                     "m_voigt": [float(x) for x in m],
                     "magnitude_valid": bool(mag_ok), "magnitude_note": mag_note,
                     "data_units": sorted({str(t.meta.get("units", "")) for t in traces
                                           if t.use} - {""}),
                     **({"dc": dc_info} if cfg.constraint == "dc" else {})},
        warnings=warnings,
    )


def _update_shifts(rows, d, s, traces, cfg, shifts):
    """One cross-correlation time shift per station, bounded."""
    by_station: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for (sta, _c), a, b in _blocks(rows, len(d)):
        by_station.setdefault(sta, []).append((d[a:b], s[a:b]))
    dt_map = {tr.station: tr.dt for tr in traces}
    out = dict(shifts)
    for sta, blocks in by_station.items():
        dt = dt_map.get(sta, 1.0)
        lim = int(round(cfg.max_shift_s / dt))
        if lim < 1:
            continue
        best_lag, best_cc = 0, -np.inf
        for lag in range(-lim, lim + 1):
            num = 0.0
            for dd, ss in blocks:
                sh = np.roll(ss, lag)
                if lag > 0:
                    sh[:lag] = 0.0
                elif lag < 0:
                    sh[lag:] = 0.0
                num += float(np.dot(dd, sh))
            if num > best_cc:
                best_cc, best_lag = num, lag
        out[sta] = float(np.clip(shifts.get(sta, 0.0) + best_lag * dt,
                                 -cfg.max_shift_s, cfg.max_shift_s))
    return out


def _update_weights(rows, d, s, traces, cfg, weights, warnings):
    """Halve the weight of any station whose own fit is poor."""
    vr, _c, _corr, _syn, _obs = _per_block(rows, d, s)
    out = dict(weights)
    for sta, v in vr.items():
        if v < cfg.station_vr_floor:
            out[sta] = max(0.1, 0.5 * out.get(sta, 1.0))
            msg = (f"{sta} fits poorly (variance reduction {v:.0f} %) and was "
                   f"down-weighted; consider excluding it and saying so.")
            if msg not in warnings:
                warnings.append(msg)
    return out


def _per_block(rows, d, s):
    station_num: Dict[str, float] = {}
    station_den: Dict[str, float] = {}
    comp_num: Dict[str, float] = {}
    comp_den: Dict[str, float] = {}
    corr: Dict[str, float] = {}
    syn: Dict[str, np.ndarray] = {}
    obs: Dict[str, np.ndarray] = {}
    for (sta, c), a, b in _blocks(rows, len(d)):
        dd = d[a:b]
        ss = s[a:b]
        key = f"{sta}.{COMPONENTS[c]}"
        syn[key] = ss
        obs[key] = dd
        station_num[sta] = station_num.get(sta, 0.0) + float(np.sum((dd - ss) ** 2))
        station_den[sta] = station_den.get(sta, 0.0) + float(np.sum(dd ** 2))
        cn = COMPONENTS[c]
        comp_num[cn] = comp_num.get(cn, 0.0) + float(np.sum((dd - ss) ** 2))
        comp_den[cn] = comp_den.get(cn, 0.0) + float(np.sum(dd ** 2))
        den = math.sqrt(float(np.sum(dd ** 2)) * float(np.sum(ss ** 2)))
        corr[key] = float(np.sum(dd * ss) / den) if den > 0 else float("nan")
    svr = {k: 100.0 * (1.0 - station_num[k] / max(station_den[k], 1e-300))
           for k in station_num}
    cvr = {k: 100.0 * (1.0 - comp_num[k] / max(comp_den[k], 1e-300))
           for k in comp_num}
    return svr, cvr, corr, syn, obs


# ==========================================================================
def depth_scan(greens_factory: Callable[[float], GreensResult],
               traces: Sequence[TraceData], depths_km: Sequence[float],
               config: Optional[InversionConfig] = None,
               moment_history: Optional[np.ndarray] = None,
               progress=None) -> DepthScan:
    """Invert at each depth and keep the whole curve.

    The depth of a regional moment tensor is determined by the waveforms, not
    by the hypocentre: the surface-wave excitation and the relative size of
    the body and surface waves are strongly depth dependent, while the
    location's depth is often the least well constrained of its coordinates.
    The variance-reduction curve is therefore the primary output, and a flat
    curve is itself the answer -- it means the depth is not resolved.
    """
    cfg = config or InversionConfig()
    sols: List[MTSolution] = []
    for i, z in enumerate(depths_km):
        if progress:
            progress(i, len(depths_km), f"depth {z:.1f} km")
        g = greens_factory(float(z))
        sols.append(invert_moment_tensor(g, traces, cfg, moment_history,
                                         depth_km=float(z)))
    best = int(np.argmax([s.variance_reduction for s in sols]))
    return DepthScan(depths_km=[float(z) for z in depths_km], solutions=sols,
                     best_index=best)


# ==========================================================================
def jackknife_stations(greens: GreensResult, traces: Sequence[TraceData],
                       config: Optional[InversionConfig] = None,
                       moment_history: Optional[np.ndarray] = None
                       ) -> Dict[str, Any]:
    """Leave-one-station-out: how much does each station carry the answer?

    Reported as the Kagan angle from the all-station solution and the shift
    in source type.  A single station that moves the mechanism by more than
    about 20 degrees, or the CLVD by tens of percent, is carrying the
    solution.
    """
    cfg = config or InversionConfig()
    base = invert_moment_tensor(greens, traces, cfg, moment_history)
    base_p = base.moment_tensor.planes[0].as_tuple()
    base_dec = base.moment_tensor.decomposition

    out = []
    stations = [t.station for t in traces if t.use]
    for drop in stations:
        subset = [TraceData(**{**t.__dict__}) for t in traces]
        for t in subset:
            if t.station == drop:
                t.use = False
        try:
            s = invert_moment_tensor(greens, subset, cfg, moment_history)
        except Exception:
            continue
        out.append({
            "dropped": drop,
            "kagan_deg": kagan_angle(base_p, s.moment_tensor.planes[0].as_tuple()),
            "d_mw": float(s.mw - base.mw),
            "d_dc_percent": float(s.moment_tensor.decomposition.dc_percent
                                  - base_dec.dc_percent),
            "d_clvd_percent": float(s.moment_tensor.decomposition.clvd_percent
                                    - base_dec.clvd_percent),
            "d_iso_percent": float(s.moment_tensor.decomposition.iso_percent
                                   - base_dec.iso_percent),
            "variance_reduction": s.variance_reduction,
        })
    worst = max(out, key=lambda r: r["kagan_deg"]) if out else None
    return {"base": base, "leave_one_out": out, "worst": worst,
            "max_kagan_deg": float(worst["kagan_deg"]) if worst else float("nan")}


def bootstrap_stations(greens: GreensResult, traces: Sequence[TraceData],
                       n: int = 200, config: Optional[InversionConfig] = None,
                       moment_history: Optional[np.ndarray] = None,
                       progress=None) -> Dict[str, Any]:
    """Resample the stations with replacement and collect the mechanisms.

    The spread of the bootstrap is the uncertainty that matters for a
    published moment tensor, and in particular it is what decides whether a
    non-double-couple component is required: if the bootstrap CLVD straddles
    zero, it is not.
    """
    cfg = config or InversionConfig()
    rng = np.random.default_rng(cfg.seed)
    usable = [t for t in traces if t.use]
    if len(usable) < 3:
        raise ValueError("at least three usable stations are needed to bootstrap")
    base = invert_moment_tensor(greens, traces, cfg, moment_history)
    base_p = base.moment_tensor.planes[0].as_tuple()

    kag, dcs, clvds, isos, mws, planes, lune = [], [], [], [], [], [], []
    for i in range(int(n)):
        if progress and i % 20 == 0:
            progress(i, n, "bootstrap")
        pick = rng.integers(0, len(usable), len(usable))
        subset = []
        for j, k in enumerate(pick):
            t = usable[int(k)]
            copy = TraceData(**{**t.__dict__})
            copy.station = f"{t.station}#{j}"
            subset.append(copy)
        try:
            s = invert_moment_tensor(greens, subset, cfg, moment_history)
        except Exception:                                   # pragma: no cover
            continue
        dec = s.moment_tensor.decomposition
        kag.append(kagan_angle(base_p, s.moment_tensor.planes[0].as_tuple()))
        dcs.append(dec.dc_percent)
        clvds.append(dec.clvd_percent)
        isos.append(dec.iso_percent)
        mws.append(s.mw)
        planes.append(s.moment_tensor.planes[0].as_tuple())
        lune.append((dec.lune_gamma, dec.lune_delta))

    def stat(v):
        a = np.asarray(v, dtype=float)
        return {"mean": float(np.mean(a)), "std": float(np.std(a)),
                "p5": float(np.percentile(a, 5)),
                "p95": float(np.percentile(a, 95))}

    return {"base": base, "n": len(kag), "planes": planes, "lune": lune,
            "kagan": stat(kag), "dc_percent": stat(dcs),
            "clvd_percent": stat(clvds), "iso_percent": stat(isos),
            "mw": stat(mws), "magnitude_valid": base.magnitude_valid,
            "clvd_significant": bool(np.percentile(clvds, 5) > 0
                                     or np.percentile(clvds, 95) < 0),
            "iso_significant": bool(np.percentile(isos, 5) > 0
                                    or np.percentile(isos, 95) < 0)}
