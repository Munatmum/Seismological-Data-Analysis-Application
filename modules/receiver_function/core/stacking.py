"""
Stacking and moveout correction.

Two stack types, which answer different questions:

* **Linear** -- the plain mean. Unbiased, and its amplitudes remain physically
  interpretable, so it is what H-kappa and any amplitude-based interpretation should
  use.
* **Phase-weighted** (Schimmel & Paulssen 1997, GJI 130, 497-505) -- the linear stack
  multiplied by the ``nu``-th power of the instantaneous-phase coherence,

      c(t) = | (1/N) sum_j exp(i phi_j(t)) |                                   (1)
      pws(t) = linear(t) * c(t)^nu                                             (2)

  Incoherent arrivals are suppressed far more effectively than by amplitude averaging
  alone, which makes weak conversions visible. The cost is that it is NON-LINEAR:
  amplitudes no longer mean what they mean in a linear stack and must not be fed to
  H-kappa or to an amplitude inversion. The functions here return the coherence
  separately so the weighting is always visible rather than baked in silently.

Moveout correction maps each receiver function to the delay it would have had at a
reference ray parameter, via the depth implied by a 1D model
(:mod:`modules.receiver_function.core.models1d`). Without it, stacking a range of epicentral distances
smears every conversion deeper than a few kilometres.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import hilbert

from .models1d import VelocityModel1D, load_model

__all__ = [
    "StackResult",
    "BinnedStacks",
    "REFERENCE_RAYP",
    "linear_stack",
    "phase_weighted_stack",
    "instantaneous_phase_coherence",
    "moveout_correct",
    "stack_traces",
    "bin_by",
]

#: Reference ray parameter for moveout, s/km. 0.0618 s/km is the teleseismic P slowness
#: at about 67 degrees, the middle of the usable 30-95 degree window.
REFERENCE_RAYP: float = 0.0618


@dataclass
class StackResult:
    """A stack together with everything needed to judge it."""

    time: np.ndarray
    linear: np.ndarray
    coherence: np.ndarray
    phase_weighted: np.ndarray
    n_traces: int
    std_error: np.ndarray = field(default_factory=lambda: np.array([]))
    bootstrap_lo: Optional[np.ndarray] = None
    bootstrap_hi: Optional[np.ndarray] = None
    parameters: Dict[str, float] = field(default_factory=dict)

    def preferred(self, kind: str = "linear") -> np.ndarray:
        """
        The requested stack.

        ``kind="linear"`` is the default deliberately: phase weighting is non-linear and
        its amplitudes must not be used quantitatively.
        """
        key = str(kind).lower()
        if key.startswith("phase") or key == "pws":
            return self.phase_weighted
        if key == "linear":
            return self.linear
        raise ValueError(f"unknown stack kind {kind!r}; expected 'linear' or 'phase'")


@dataclass
class BinnedStacks:
    """Stacks formed in overlapping bins of some property."""

    centres: np.ndarray
    stacks: List[StackResult]
    counts: np.ndarray
    variable: str
    bin_width: float
    overlap: float

    def matrix(self, kind: str = "linear") -> np.ndarray:
        """Bins as rows, for an image or a section plot."""
        if not self.stacks:
            return np.zeros((0, 0))
        return np.vstack([s.preferred(kind) for s in self.stacks])


# ---------------------------------------------------------------------------
# Stacks
# ---------------------------------------------------------------------------


def _as_matrix(traces: Sequence[np.ndarray]) -> np.ndarray:
    matrix = np.atleast_2d(np.asarray(traces, dtype=float))
    if matrix.size == 0:
        raise ValueError("no traces to stack")
    if not np.isfinite(matrix).all():
        raise ValueError("traces contain non-finite samples; clean or reject them first")
    return matrix


def linear_stack(traces: Sequence[np.ndarray],
                 weights: Optional[Sequence[float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Weighted mean and standard error of the mean.

    Returns:
        ``(stack, standard_error)``. The standard error is the population standard
        deviation divided by sqrt(N), and is zero-length-safe.
    """
    matrix = _as_matrix(traces)
    n = matrix.shape[0]
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if w.size != n:
        raise ValueError(f"{n} traces but {w.size} weights")
    if np.sum(w) <= 0:
        raise ValueError("weights must sum to a positive number")

    w = w / np.sum(w)
    stack = np.sum(matrix * w[:, None], axis=0)
    if n > 1:
        residual = matrix - stack[None, :]
        variance = np.sum(w[:, None] * residual ** 2, axis=0) * n / (n - 1)
        stderr = np.sqrt(variance / n)
    else:
        stderr = np.zeros_like(stack)
    return stack, stderr


def instantaneous_phase_coherence(traces: Sequence[np.ndarray]) -> np.ndarray:
    """
    Phase-stack coherence, Eq. 1: 1 where every trace agrees in phase, 0 where random.
    """
    matrix = _as_matrix(traces)
    analytic = hilbert(matrix, axis=1)
    magnitude = np.abs(analytic)
    # Guard the zero-amplitude samples: their phase is undefined, not zero.
    unit = np.divide(analytic, magnitude, out=np.zeros_like(analytic),
                     where=magnitude > 0)
    return np.abs(np.mean(unit, axis=0))


def phase_weighted_stack(traces: Sequence[np.ndarray], nu: float = 2.0,
                         weights: Optional[Sequence[float]] = None
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phase-weighted stack, Eq. 2, and the coherence used to form it.

    Args:
        traces: equal-length receiver functions.
        nu: sharpness exponent. 0 reduces to the linear stack; 1-2 is usual; large
            values suppress everything that is not near-perfectly coherent.

    Returns:
        ``(pws, coherence)``.
    """
    if nu < 0:
        raise ValueError("nu must be non-negative")
    stack, _stderr = linear_stack(traces, weights)
    coherence = instantaneous_phase_coherence(traces)
    return stack * coherence ** float(nu), coherence


# ---------------------------------------------------------------------------
# Moveout
# ---------------------------------------------------------------------------


def moveout_correct(
    rf: np.ndarray,
    time: np.ndarray,
    rayp: float,
    reference_rayp: float = REFERENCE_RAYP,
    model: Optional[VelocityModel1D] = None,
    max_depth: float = 300.0,
) -> np.ndarray:
    """
    Re-time one receiver function to a reference ray parameter.

    Each sample's delay is converted to a conversion depth through the 1D model at the
    trace's own ray parameter, then back to a delay at ``reference_rayp``. Samples whose
    depth falls outside the model return zero rather than being clamped, so a late
    arrival disappears instead of piling up at the bottom of the section.

    The pre-arrival part of the trace (t < 0) is passed through unchanged: it contains no
    conversion and must keep its noise character for later SNR checks.

    Args:
        rf: receiver-function amplitudes.
        time: seconds relative to the direct P.
        rayp: the trace's own ray parameter, s/km.
        reference_rayp: the slowness to map onto.
        model: 1D model; defaults to iasp91.
        max_depth: deepest conversion considered.

    Returns:
        The corrected trace on the SAME time axis.
    """
    model = model or load_model("iasp91")
    t = np.asarray(time, dtype=float)
    data = np.asarray(rf, dtype=float)
    if t.size != data.size:
        raise ValueError(f"{data.size} samples but {t.size} times")

    depths = np.arange(0.0, float(max_depth) + 0.5, 0.5)
    t_own = model.ps_delay(float(rayp), depths)
    t_ref = model.ps_delay(float(reference_rayp), depths)

    positive = t >= 0
    # For each output time (at the reference slowness), find the depth it corresponds to,
    # then the time that depth had in the original trace, and sample there.
    depth_of_output = np.interp(t[positive], t_ref, depths, left=np.nan, right=np.nan)
    time_in_original = np.interp(depth_of_output, depths, t_own,
                                 left=np.nan, right=np.nan)

    corrected = data.copy()
    valid = np.isfinite(time_in_original)
    resampled = np.zeros(int(np.count_nonzero(positive)))
    resampled[valid] = np.interp(time_in_original[valid], t, data, left=0.0, right=0.0)
    corrected[positive] = resampled
    return corrected


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def stack_traces(
    traces: Sequence[np.ndarray],
    time: np.ndarray,
    rayps: Optional[Sequence[float]] = None,
    weights: Optional[Sequence[float]] = None,
    apply_moveout: bool = False,
    reference_rayp: float = REFERENCE_RAYP,
    model_name: str = "iasp91",
    nu: float = 2.0,
    n_bootstrap: int = 0,
    confidence: float = 95.0,
    random_seed: Optional[int] = 20260912,
) -> StackResult:
    """
    Stack a gather, optionally after moveout correction, with optional bootstrap bounds.

    Args:
        traces: equal-length receiver functions on a common time base.
        time: the shared time axis, seconds relative to P.
        rayps: per-trace ray parameters; required when ``apply_moveout`` is set.
        weights: per-trace weights for the linear stack.
        apply_moveout: re-time every trace to ``reference_rayp`` first.
        reference_rayp: the reference slowness.
        model_name: 1D model used for moveout.
        nu: phase-weighting exponent.
        n_bootstrap: resamples for the confidence band; 0 disables it.
        confidence: percentile width of the band.
        random_seed: for reproducibility.

    Returns:
        A :class:`StackResult` carrying both stack types and the coherence.

    Raises:
        ValueError: if moveout is requested without ray parameters, or lengths disagree.
    """
    matrix = _as_matrix(traces)
    t = np.asarray(time, dtype=float)
    if matrix.shape[1] != t.size:
        raise ValueError(f"traces have {matrix.shape[1]} samples but time has {t.size}")

    if apply_moveout:
        if rayps is None:
            raise ValueError("moveout correction requires a ray parameter per trace")
        if len(rayps) != matrix.shape[0]:
            raise ValueError(f"{matrix.shape[0]} traces but {len(rayps)} ray parameters")
        model = load_model(model_name)
        matrix = np.vstack([
            moveout_correct(row, t, float(p), reference_rayp, model)
            for row, p in zip(matrix, rayps)
        ])

    stack, stderr = linear_stack(matrix, weights)
    pws, coherence = phase_weighted_stack(matrix, nu=nu, weights=weights)

    lo = hi = None
    if n_bootstrap and matrix.shape[0] >= 3:
        rng = np.random.default_rng(random_seed)
        draws = np.empty((int(n_bootstrap), matrix.shape[1]))
        for b in range(int(n_bootstrap)):
            idx = rng.integers(0, matrix.shape[0], matrix.shape[0])
            draws[b] = matrix[idx].mean(axis=0)
        edge = (100.0 - float(confidence)) / 2.0
        lo = np.percentile(draws, edge, axis=0)
        hi = np.percentile(draws, 100.0 - edge, axis=0)

    return StackResult(
        time=t, linear=stack, coherence=coherence, phase_weighted=pws,
        n_traces=int(matrix.shape[0]), std_error=stderr,
        bootstrap_lo=lo, bootstrap_hi=hi,
        parameters={"nu": float(nu), "apply_moveout": float(apply_moveout),
                    "reference_rayp": float(reference_rayp),
                    "n_bootstrap": float(n_bootstrap), "confidence": float(confidence)},
    )


def bin_by(
    traces: Sequence[np.ndarray],
    time: np.ndarray,
    values: Sequence[float],
    bin_width: float,
    overlap: float = 0.0,
    variable: str = "baz",
    value_range: Optional[Tuple[float, float]] = None,
    wrap_360: bool = False,
    min_per_bin: int = 1,
    **stack_kwargs,
) -> BinnedStacks:
    """
    Overlapping-bin stacks in back-azimuth or ray parameter.

    Args:
        traces: receiver functions on a common time base.
        time: the shared time axis.
        values: the binning variable for each trace.
        bin_width: full width of each bin, in the units of ``values``.
        overlap: how much neighbouring bins share, same units. Must be < ``bin_width``.
        variable: label stored on the result ("baz" or "rayp").
        value_range: explicit (low, high); defaults to the data range, or 0-360 when
            ``wrap_360``.
        wrap_360: treat the variable as an angle, so a bin near 0 also collects values
            near 360. Without this, back-azimuth bins are silently truncated at north.
        min_per_bin: bins with fewer members are dropped rather than stacked.

    Returns:
        A :class:`BinnedStacks`. Empty bins are omitted, and ``counts`` records how many
        traces went into each surviving bin.
    """
    matrix = _as_matrix(traces)
    vals = np.asarray(values, dtype=float)
    if vals.size != matrix.shape[0]:
        raise ValueError(f"{matrix.shape[0]} traces but {vals.size} values")
    if bin_width <= 0:
        raise ValueError("bin_width must be positive")
    if overlap >= bin_width:
        raise ValueError("overlap must be smaller than bin_width")

    if wrap_360:
        vals = vals % 360.0
        lo, hi = 0.0, 360.0
    elif value_range is not None:
        lo, hi = float(value_range[0]), float(value_range[1])
    else:
        lo, hi = float(vals.min()), float(vals.max())

    step = bin_width - overlap
    if wrap_360:
        # Centres must start AT north, not half a bin above it. Starting at
        # lo + bin_width/2 leaves no bin straddling 0, so the wrap-around logic below
        # never fires and events either side of north land in different bins -- exactly
        # the truncation `wrap_360` exists to prevent.
        centres = np.arange(0.0, 360.0, step)
    else:
        centres = np.arange(lo + 0.5 * bin_width, hi + 0.5 * step, step)

    kept_centres: List[float] = []
    stacks: List[StackResult] = []
    counts: List[int] = []

    for centre in centres:
        if wrap_360:
            delta = np.abs((vals - centre + 180.0) % 360.0 - 180.0)
        else:
            delta = np.abs(vals - centre)
        members = np.where(delta <= 0.5 * bin_width)[0]
        if members.size < max(1, int(min_per_bin)):
            continue

        subset_rayps = stack_kwargs.get("rayps")
        kwargs = dict(stack_kwargs)
        if subset_rayps is not None:
            kwargs["rayps"] = [subset_rayps[int(i)] for i in members]
        stacks.append(stack_traces(matrix[members], time, **kwargs))
        kept_centres.append(float(centre % 360.0 if wrap_360 else centre))
        counts.append(int(members.size))

    return BinnedStacks(
        centres=np.array(kept_centres), stacks=stacks, counts=np.array(counts),
        variable=str(variable), bin_width=float(bin_width), overlap=float(overlap),
    )
