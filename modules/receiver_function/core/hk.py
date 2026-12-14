"""
H-kappa stacking: crustal thickness and Vp/Vs from P-to-S converted phases.

Implements Zhu & Kanamori (2000), JGR 105(B2), 2969-2980. For a single layer over a
half space with crustal thickness ``H``, P velocity ``Vp`` and ``kappa = Vp/Vs``, the
delays of the direct conversion and the first two crustal multiples behind the direct P
are, for a wave of ray parameter ``p`` (s/km):

    eta_p = sqrt(1/Vp^2 - p^2)
    eta_s = sqrt(1/Vs^2 - p^2),      Vs = Vp / kappa

    t_Ps        = H (eta_s - eta_p)                                            (1)
    t_PpPs      = H (eta_s + eta_p)                                            (2)
    t_PsPs+PpSs = 2 H eta_s                                                    (3)

Summing receiver-function amplitudes at those three predicted times over a grid in
(H, kappa) concentrates energy where the predictions are consistent across events with
different ray parameters, which is what breaks the depth/velocity trade-off that any
single conversion time leaves unresolved:

    s(H, kappa) = w1 <r(t_Ps)> + w2 <r(t_PpPs)> - w3 <r(t_PsPs+PpSs)>          (4)

The minus sign on the third term is physical, not a convention: the PsPs+PpSs multiple
arrives with reversed polarity for a velocity increase at the Moho.

Uncertainty
-----------
Two independent estimates are produced, and they answer different questions:

* **Bootstrap** (default, >= 200 resamples): resample the receiver functions with
  replacement, re-run the grid search on each resample, and take percentiles of the
  resulting cloud. This propagates the event-to-event scatter -- the dominant term in
  practice -- and makes no assumption about the shape of the stack surface.
* **Curvature**, following Zhu & Kanamori (2000), Eq. 9-10: the second derivatives of
  the stack at its maximum give a local Gaussian approximation. Cheap, but it measures
  only the sharpness of the peak and will look confident when the RFs disagree.

Nothing here imports Streamlit, ObsPy or the project database.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: A stack value on the grid border above this fraction of the peak means the solution
#: ridge is leaving the search range; see hk_stack() for why the peak itself may not be
#: on the edge when that happens.
BORDER_ENERGY_FRACTION: float = 0.90

__all__ = [
    "BORDER_ENERGY_FRACTION",
    "HKParameters",
    "HKResult",
    "RFTrace",
    "predicted_times",
    "stack_grid",
    "hk_stack",
    "bootstrap_hk",
    "curvature_uncertainty",
]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class RFTrace:
    """One receiver function as H-kappa needs to see it."""

    data: np.ndarray          # amplitudes
    time: np.ndarray          # seconds relative to direct P (may start negative)
    rayp: float               # ray parameter, s/km
    label: str = ""
    weight: float = 1.0

    def amplitude_at(self, times: np.ndarray) -> np.ndarray:
        """
        Linear interpolation of the RF at arbitrary times.

        Times outside the trace return 0.0 rather than the edge value, so a prediction
        that falls off the end contributes nothing instead of contributing the last
        sample repeatedly -- which would otherwise build a spurious ridge at the edge of
        the grid.
        """
        return np.interp(times, self.time, self.data, left=0.0, right=0.0)


@dataclass
class HKParameters:
    """Grid definition and phase weights."""

    h_min: float = 20.0
    h_max: float = 60.0
    h_step: float = 0.25          # km
    k_min: float = 1.60
    k_max: float = 2.00
    k_step: float = 0.005
    vp: float = 6.30              # km/s
    w1: float = 0.70              # Ps
    w2: float = 0.20              # PpPs
    w3: float = 0.10              # PsPs+PpSs (subtracted)
    #: When set, Vp is grid-searched over these values and the best is reported.
    vp_grid: Optional[Sequence[float]] = None
    n_bootstrap: int = 300
    confidence: float = 95.0
    random_seed: Optional[int] = 20260912

    def h_axis(self) -> np.ndarray:
        return np.arange(self.h_min, self.h_max + 0.5 * self.h_step, self.h_step, dtype=float)

    def k_axis(self) -> np.ndarray:
        return np.arange(self.k_min, self.k_max + 0.5 * self.k_step, self.k_step, dtype=float)

    def normalised_weights(self) -> Tuple[float, float, float]:
        """Weights scaled to sum to one, so the stack amplitude is interpretable."""
        total = float(self.w1) + float(self.w2) + float(self.w3)
        if total <= 0:
            raise ValueError("phase weights must sum to a positive number")
        return self.w1 / total, self.w2 / total, self.w3 / total

    def validate(self) -> "HKParameters":
        if self.h_max <= self.h_min or self.h_step <= 0:
            raise ValueError("invalid H range")
        if self.k_max <= self.k_min or self.k_step <= 0:
            raise ValueError("invalid kappa range")
        if self.k_min <= 1.0:
            raise ValueError("kappa = Vp/Vs must exceed 1")
        if self.vp <= 0:
            raise ValueError("Vp must be positive")
        if not (0.0 < self.confidence < 100.0):
            raise ValueError("confidence must be a percentage in (0, 100)")
        return self


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class HKResult:
    """Outcome of one H-kappa search, including the full stack surface."""

    h: float
    kappa: float
    vp: float
    stack_max: float
    h_axis: np.ndarray
    k_axis: np.ndarray
    stack: np.ndarray                      # shape (n_h, n_kappa)
    n_traces: int
    #: Bootstrap percentile intervals; (nan, nan) when bootstrapping was disabled.
    h_ci: Tuple[float, float] = (float("nan"), float("nan"))
    k_ci: Tuple[float, float] = (float("nan"), float("nan"))
    h_bootstrap: np.ndarray = field(default_factory=lambda: np.array([]))
    k_bootstrap: np.ndarray = field(default_factory=lambda: np.array([]))
    #: Local curvature standard deviations (Zhu & Kanamori 2000, Eq. 9-10).
    h_sigma_curvature: float = float("nan")
    k_sigma_curvature: float = float("nan")
    parameters: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def vs(self) -> float:
        """Shear velocity implied by the preferred kappa."""
        return self.vp / self.kappa if self.kappa else float("nan")

    @property
    def moho_times(self) -> Dict[str, float]:
        """Predicted phase delays at the preferred solution, for a mean ray parameter."""
        p = float(self.parameters.get("mean_rayp", 0.06))
        tp, tpp, tps = predicted_times(self.h, self.kappa, self.vp, np.array([p]))
        return {"Ps": float(tp[0]), "PpPs": float(tpp[0]), "PsPs+PpSs": float(tps[0])}

    def as_row(self, station: str = "") -> Dict[str, float]:
        """Flat record for a results table or CSV export."""
        return {
            "station": station,
            "H_km": round(float(self.h), 3),
            "H_lo": round(float(self.h_ci[0]), 3),
            "H_hi": round(float(self.h_ci[1]), 3),
            "kappa": round(float(self.kappa), 4),
            "kappa_lo": round(float(self.k_ci[0]), 4),
            "kappa_hi": round(float(self.k_ci[1]), 4),
            "Vp_km_s": round(float(self.vp), 3),
            "Vs_km_s": round(float(self.vs), 3),
            "stack_max": round(float(self.stack_max), 5),
            "n_rfs": int(self.n_traces),
            "H_sigma_curv": round(float(self.h_sigma_curvature), 3),
            "kappa_sigma_curv": round(float(self.k_sigma_curvature), 4),
        }


# ---------------------------------------------------------------------------
# Forward times
# ---------------------------------------------------------------------------


def predicted_times(
    h: float | np.ndarray,
    kappa: float | np.ndarray,
    vp: float,
    rayp: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Delays of Ps, PpPs and PsPs+PpSs behind the direct P (Eq. 1-3).

    Broadcasting: ``h``, ``kappa`` and ``rayp`` may be arrays of any mutually
    broadcastable shape, which is what lets the grid search be fully vectorised.

    Values for which the S leg is evanescent (``p >= 1/Vs``) come back as NaN; callers
    must treat NaN as "no contribution", never as zero delay.
    """
    h_arr = np.asarray(h, dtype=float)
    k_arr = np.asarray(kappa, dtype=float)
    p = np.asarray(rayp, dtype=float)

    vs = vp / k_arr
    eta_p_sq = 1.0 / (vp * vp) - p * p
    eta_s_sq = 1.0 / (vs * vs) - p * p

    with np.errstate(invalid="ignore"):
        eta_p = np.sqrt(np.where(eta_p_sq > 0, eta_p_sq, np.nan))
        eta_s = np.sqrt(np.where(eta_s_sq > 0, eta_s_sq, np.nan))

    t_ps = h_arr * (eta_s - eta_p)
    t_ppps = h_arr * (eta_s + eta_p)
    t_psps = 2.0 * h_arr * eta_s
    return t_ps, t_ppps, t_psps


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------


def stack_grid(
    traces: Sequence[RFTrace],
    params: HKParameters,
    vp: Optional[float] = None,
) -> np.ndarray:
    """
    Weighted amplitude stack over the (H, kappa) grid, Eq. 4.

    Args:
        traces: receiver functions, each carrying its own ray parameter.
        params: grid definition and weights.
        vp: overrides ``params.vp`` (used by the Vp grid search).

    Returns:
        Array of shape ``(len(h_axis), len(k_axis))``, normalised by the total trace
        weight so that values are mean amplitudes and are comparable between stations
        with different numbers of events.
    """
    if not traces:
        raise ValueError("no receiver functions supplied to the H-kappa stack")

    params.validate()
    w1, w2, w3 = params.normalised_weights()
    vp_used = float(vp if vp is not None else params.vp)

    h_axis = params.h_axis()
    k_axis = params.k_axis()
    H = h_axis[:, None]                     # (n_h, 1)
    K = k_axis[None, :]                     # (1, n_k)

    stack = np.zeros((h_axis.size, k_axis.size), dtype=float)
    total_weight = 0.0

    for tr in traces:
        weight = float(tr.weight)
        if weight <= 0:
            continue
        t_ps, t_ppps, t_psps = predicted_times(H, K, vp_used, np.asarray(float(tr.rayp)))

        valid = np.isfinite(t_ps) & np.isfinite(t_ppps) & np.isfinite(t_psps)
        a_ps = np.where(valid, tr.amplitude_at(np.nan_to_num(t_ps)), 0.0)
        a_ppps = np.where(valid, tr.amplitude_at(np.nan_to_num(t_ppps)), 0.0)
        a_psps = np.where(valid, tr.amplitude_at(np.nan_to_num(t_psps)), 0.0)

        stack += weight * (w1 * a_ps + w2 * a_ppps - w3 * a_psps)
        total_weight += weight

    if total_weight <= 0:
        raise ValueError("all receiver functions had non-positive weight")
    return stack / total_weight


def _grid_argmax(stack: np.ndarray, h_axis: np.ndarray, k_axis: np.ndarray) -> Tuple[float, float, float]:
    """Location and value of the stack maximum, refined to sub-grid precision."""
    flat = int(np.nanargmax(stack))
    i, j = np.unravel_index(flat, stack.shape)
    h_best = float(h_axis[i])
    k_best = float(k_axis[j])

    # Parabolic refinement along each axis: exact for a quadratic peak, and it removes
    # the quantisation that would otherwise dominate a coarse grid.
    if 0 < i < stack.shape[0] - 1:
        y0, y1, y2 = stack[i - 1, j], stack[i, j], stack[i + 1, j]
        denom = y0 - 2.0 * y1 + y2
        if denom < 0:
            h_best += float(0.5 * (y0 - y2) / denom) * (h_axis[1] - h_axis[0])
    if 0 < j < stack.shape[1] - 1:
        y0, y1, y2 = stack[i, j - 1], stack[i, j], stack[i, j + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom < 0:
            k_best += float(0.5 * (y0 - y2) / denom) * (k_axis[1] - k_axis[0])

    return h_best, k_best, float(stack[i, j])


def curvature_uncertainty(
    stack: np.ndarray, h_axis: np.ndarray, k_axis: np.ndarray,
) -> Tuple[float, float]:
    """
    Standard deviations from the curvature of the stack at its maximum.

    Zhu & Kanamori (2000), Eq. 9-10: with ``s`` the stack and ``sigma_s`` the estimated
    amplitude error, ``sigma_H^2 = 2 sigma_s / |d2s/dH2|``. Here ``sigma_s`` is taken as
    the standard deviation of the stack surface away from the peak, which makes the
    result a description of how sharp the peak is relative to the background.

    Returns (nan, nan) if the maximum sits on the edge of the grid, where no curvature
    can be measured -- a genuine "cannot tell", not a small number.
    """
    flat = int(np.nanargmax(stack))
    i, j = np.unravel_index(flat, stack.shape)
    if not (0 < i < stack.shape[0] - 1 and 0 < j < stack.shape[1] - 1):
        return float("nan"), float("nan")

    dh = float(h_axis[1] - h_axis[0])
    dk = float(k_axis[1] - k_axis[0])
    d2_h = (stack[i - 1, j] - 2.0 * stack[i, j] + stack[i + 1, j]) / (dh * dh)
    d2_k = (stack[i, j - 1] - 2.0 * stack[i, j] + stack[i, j + 1]) / (dk * dk)

    sigma_s = float(np.nanstd(stack))
    if sigma_s <= 0 or d2_h >= 0 or d2_k >= 0:
        return float("nan"), float("nan")

    return (float(np.sqrt(2.0 * sigma_s / abs(d2_h))),
            float(np.sqrt(2.0 * sigma_s / abs(d2_k))))


def bootstrap_hk(
    traces: Sequence[RFTrace],
    params: HKParameters,
    vp: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resample the receiver functions with replacement and re-run the grid search.

    Returns:
        Arrays of bootstrap H and kappa estimates, one per resample.

    Notes:
        With fewer than three traces the resampling distribution is degenerate and the
        interval it produces is meaningless, so empty arrays are returned and the caller
        reports NaN limits rather than a falsely narrow interval.
    """
    n = len(traces)
    n_boot = int(params.n_bootstrap)
    if n < 3 or n_boot < 1:
        return np.array([]), np.array([])

    rng = np.random.default_rng(params.random_seed)
    h_axis, k_axis = params.h_axis(), params.k_axis()
    h_out = np.empty(n_boot)
    k_out = np.empty(n_boot)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = [traces[int(i)] for i in idx]
        stack = stack_grid(sample, params, vp=vp)
        h_out[b], k_out[b], _ = _grid_argmax(stack, h_axis, k_axis)

    return h_out, k_out


def hk_stack(
    traces: Sequence[RFTrace],
    params: Optional[HKParameters] = None,
) -> HKResult:
    """
    Full H-kappa analysis: grid search, optional Vp search, bootstrap and curvature.

    Args:
        traces: accepted receiver functions for one station.
        params: grid and weights; defaults are a 20-60 km, 1.60-2.00 search at
            Vp = 6.3 km/s with weights 0.7/0.2/0.1 (Zhu & Kanamori 2000).

    Returns:
        HKResult carrying the preferred (H, kappa), the whole stack surface for
        plotting, bootstrap confidence limits and diagnostic warnings.

    Raises:
        ValueError: if no traces are supplied or the grid definition is invalid.
    """
    params = (params or HKParameters()).validate()
    if not traces:
        raise ValueError("H-kappa stacking requires at least one receiver function")

    warnings: List[str] = []
    h_axis, k_axis = params.h_axis(), params.k_axis()

    # Optional Vp search: pick the Vp whose stack reaches the highest maximum.
    vp_candidates = [float(params.vp)] if not params.vp_grid else [float(v) for v in params.vp_grid]
    best = None
    for vp_try in vp_candidates:
        stack_try = stack_grid(traces, params, vp=vp_try)
        h_try, k_try, peak = _grid_argmax(stack_try, h_axis, k_axis)
        if best is None or peak > best[3]:
            best = (vp_try, h_try, k_try, peak, stack_try)
    vp_best, h_best, k_best, peak, stack = best  # type: ignore[misc]

    if len(vp_candidates) > 1:
        warnings.append(
            "Vp was grid-searched; H and Vp trade off strongly, so treat the Vp value "
            "as a fitting parameter rather than a measurement."
        )

    # Edge-of-grid checks.
    #
    # The obvious case is a maximum pinned to the boundary. The dangerous case is
    # subtler: because H and kappa trade off along the Ps delay, truncating the grid
    # does not usually leave the peak on the edge -- it migrates INWARD to a
    # plausible-looking interior maximum with a compensating kappa. Truncating a true
    # 45 km crust at 40 km, for example, returns H = 38.5 km, kappa = 1.88 with the peak
    # comfortably inside the grid and no edge to notice.
    #
    # The reliable signal is that the stack is still strong AT the boundary: if the
    # border carries a value close to the global maximum, the ridge is leaving the grid
    # and the reported solution is an artefact of where the search was stopped.
    edge = 1.5
    if h_best <= params.h_min + edge * params.h_step or h_best >= params.h_max - edge * params.h_step:
        warnings.append(f"H = {h_best:.2f} km sits at the edge of the search range; widen it.")
    if k_best <= params.k_min + edge * params.k_step or k_best >= params.k_max - edge * params.k_step:
        warnings.append(f"kappa = {k_best:.3f} sits at the edge of the search range; widen it.")

    border = np.concatenate([stack[0, :], stack[-1, :], stack[:, 0], stack[:, -1]])
    border_max = float(np.nanmax(border)) if border.size else -np.inf
    if np.isfinite(border_max) and peak > 0 and border_max >= BORDER_ENERGY_FRACTION * peak:
        warnings.append(
            f"The stack still reaches {border_max / peak:.0%} of its maximum on the edge "
            "of the search grid: the solution ridge is leaving the grid, so H and kappa "
            "may be artefacts of the search range rather than measurements. Widen it and "
            "re-run before using these values."
        )

    if len(traces) < 10:
        warnings.append(
            f"Only {len(traces)} receiver functions: the bootstrap interval is wide and "
            "the multiples are poorly averaged."
        )

    rayps = np.array([float(t.rayp) for t in traces], dtype=float)
    if rayps.size and float(np.ptp(rayps)) < 0.005:
        warnings.append(
            "Ray parameters span less than 0.005 s/km; H and kappa are poorly separated "
            "without a range of epicentral distances."
        )

    h_boot, k_boot = bootstrap_hk(traces, params, vp=vp_best)
    if h_boot.size:
        lo = (100.0 - params.confidence) / 2.0
        hi = 100.0 - lo
        h_ci = (float(np.percentile(h_boot, lo)), float(np.percentile(h_boot, hi)))
        k_ci = (float(np.percentile(k_boot, lo)), float(np.percentile(k_boot, hi)))
    else:
        h_ci = (float("nan"), float("nan"))
        k_ci = (float("nan"), float("nan"))
        if len(traces) >= 3:
            warnings.append("Bootstrapping was disabled (n_bootstrap < 1).")
        else:
            warnings.append("Fewer than three receiver functions: no confidence interval.")

    h_sig, k_sig = curvature_uncertainty(stack, h_axis, k_axis)

    return HKResult(
        h=h_best,
        kappa=k_best,
        vp=vp_best,
        stack_max=peak,
        h_axis=h_axis,
        k_axis=k_axis,
        stack=stack,
        n_traces=len(traces),
        h_ci=h_ci,
        k_ci=k_ci,
        h_bootstrap=h_boot,
        k_bootstrap=k_boot,
        h_sigma_curvature=h_sig,
        k_sigma_curvature=k_sig,
        parameters={
            "h_min": params.h_min, "h_max": params.h_max, "h_step": params.h_step,
            "k_min": params.k_min, "k_max": params.k_max, "k_step": params.k_step,
            "vp": vp_best, "w1": params.w1, "w2": params.w2, "w3": params.w3,
            "n_bootstrap": float(params.n_bootstrap), "confidence": params.confidence,
            "mean_rayp": float(np.mean(rayps)) if rayps.size else float("nan"),
            "vp_searched": float(len(vp_candidates) > 1),
            # The bootstrap draws are seeded, so the seed is part of what produced these
            # confidence limits. Omitting it makes the interval unreproducible even
            # though H and kappa themselves come back exactly -- which is precisely the
            # kind of gap provenance.reproduce() exists to surface.
            "random_seed": params.random_seed,
        },
        warnings=warnings,
    )


def batch_hk(
    traces_by_station: Dict[str, Sequence[RFTrace]],
    params: Optional[HKParameters] = None,
) -> Tuple[List[Dict[str, float]], Dict[str, HKResult]]:
    """
    Run :func:`hk_stack` for every station and return a table plus the full results.

    Stations that raise (too few traces, degenerate grid) are reported in the table with
    NaN values and the error text, never silently dropped.
    """
    rows: List[Dict[str, float]] = []
    results: Dict[str, HKResult] = {}
    for station, traces in sorted(traces_by_station.items()):
        try:
            res = hk_stack(list(traces), params)
        except Exception as exc:                     # noqa: BLE001 - reported, not hidden
            rows.append({"station": station, "H_km": float("nan"), "kappa": float("nan"),
                         "n_rfs": len(traces), "error": str(exc)})
            continue
        results[station] = res
        row = res.as_row(station)
        row["warnings"] = "; ".join(res.warnings)
        rows.append(row)
    return rows, results


# ---------------------------------------------------------------------------
# Interactive re-weighting
# ---------------------------------------------------------------------------


def phase_grids(traces: Sequence[RFTrace], params: HKParameters,
                vp: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The three per-phase mean amplitude surfaces (Ps, PpPs, PsPs+PpSs) on the H-kappa grid.

    The stack of :func:`stack_grid` is linear in the weights,
    ``S = (w1*A_ps + w2*A_ppps - w3*A_psps) / (w1+w2+w3)``, so once these three
    surfaces are computed any weight combination is a weighted sum -- which is what lets
    the interface move the weight sliders and redraw the surface instantly.  Use
    :func:`combine_phase_grids` to form the stack; it equals :func:`stack_grid` exactly.
    """
    if not traces:
        raise ValueError("no receiver functions supplied to the H-kappa stack")
    params.validate()
    vp_used = float(vp if vp is not None else params.vp)
    H = params.h_axis()[:, None]
    K = params.k_axis()[None, :]
    shape = (H.size, K.size)
    a1, a2, a3 = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    total = 0.0
    for tr in traces:
        w = float(tr.weight)
        if w <= 0:
            continue
        t1, t2, t3 = predicted_times(H, K, vp_used, np.asarray(float(tr.rayp)))
        ok = np.isfinite(t1) & np.isfinite(t2) & np.isfinite(t3)
        a1 += w * np.where(ok, tr.amplitude_at(np.nan_to_num(t1)), 0.0)
        a2 += w * np.where(ok, tr.amplitude_at(np.nan_to_num(t2)), 0.0)
        a3 += w * np.where(ok, tr.amplitude_at(np.nan_to_num(t3)), 0.0)
        total += w
    if total <= 0:
        raise ValueError("all receiver functions had non-positive weight")
    return a1 / total, a2 / total, a3 / total


def combine_phase_grids(grids: Tuple[np.ndarray, np.ndarray, np.ndarray],
                        w1: float, w2: float, w3: float) -> np.ndarray:
    """Weighted H-kappa stack from :func:`phase_grids` (weights normalised to sum 1)."""
    total = float(w1) + float(w2) + float(w3)
    if total <= 0:
        raise ValueError("phase weights must sum to a positive number")
    a1, a2, a3 = grids
    return (w1 * a1 + w2 * a2 - w3 * a3) / total
