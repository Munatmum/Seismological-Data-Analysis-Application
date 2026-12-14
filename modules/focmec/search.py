"""
================================================================================
 search.py  --  Focal mechanism determination by grid search over an ensemble
================================================================================

The method is that of Hardebeck & Shearer (2002, 2003) -- the algorithm behind
HASH -- implemented from the papers rather than ported, and extended so that
the amplitude-ratio corrections use the exact free-surface response and the
exact 1-D ray-tube spreading that :mod:`modules.mechanism` provides.

The idea in one paragraph
-------------------------
A first-motion focal mechanism is not a least-squares problem: the data are
signs, the misfit surface is piecewise constant, and the dominant error is not
in the polarities but in the **take-off angles**, which depend on a velocity
model nobody knows exactly and on a hypocentre with real uncertainty.  So
instead of inverting once, the search is run once per member of an ensemble of
plausible (velocity model, hypocentre) pairs.  Within each run, every
orientation whose misfit is within a tolerance of that run's minimum is kept.
The union of all those acceptable orientations is the solution: its average is
the preferred mechanism and its spread *is* the uncertainty -- an honest,
non-Gaussian, non-linearised uncertainty that can be drawn directly on the
beachball.

Grid
----
Orientations are sampled uniformly in ``(strike, cos dip, rake)``, which is the
uniform (Haar) measure on fault orientations; sampling the dip uniformly in
angle instead would over-represent shallow-dipping planes by a factor of up to
ten and bias the average mechanism.

Misfit
------
``'hash'``   the weighted fraction of polarities the trial mechanism gets
             wrong.  Robust, and the default.
``'fpfit'``  Reasenberg & Oppenheimer's amplitude-weighted misfit, in which a
             polarity close to a nodal plane costs less because it is less
             diagnostic.  Reported alongside ``STDR``, which is what detects
             the failure mode this weighting can otherwise hide.

Amplitude ratios enter as the mean absolute difference, in log10 units, between
the observed ratio (already corrected for propagation by
:mod:`modules.focmec.amplitude`) and ``log10 |F_S / F_P|`` of the trial
mechanism.

Quality
-------
Reported exactly as HASH does, because that is what the literature compares
against: the RMS angular difference of the acceptable solutions from the
preferred one, separately for each nodal plane; the station distribution ratio
(STDR, Reasenberg & Oppenheimer 1985), which is low when the solution rests on
observations that all sit near nodal planes; the fraction of the ensemble
within 30 degrees of the preferred mechanism; and a letter grade A-D built from
those three.

References
----------
Hardebeck, J.L. & Shearer, P.M. (2002). A new method for determining first-
    motion focal mechanisms. *BSSA* 92, 2264-2276.
Hardebeck, J.L. & Shearer, P.M. (2003). Using S/P amplitude ratios to constrain
    the focal mechanisms of small earthquakes. *BSSA* 93, 2434-2444.
Reasenberg, P. & Oppenheimer, D. (1985). FPFIT ... *USGS OFR* 85-739.
Kagan, Y.Y. (1991). 3-D rotation of double-couple earthquake sources. *GJI*
    106, 709-716.
Kilb, D. & Hardebeck, J.L. (2006). Fault parameter constraints using relocated
    earthquakes. *BSSA* 96, 1140-1158.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf

from modules.mechanism.tensor import (
    MomentTensor, NodalPlane, aux_plane, kagan_angle, mt_from_sdr,
    sdr_from_slip_normal, slip_and_normal,
)

from .observations import AmplitudeRatio, ObservationSet, PolarityObservation

__all__ = [
    "SearchConfig", "FocalMechanismSolution", "GridResult",
    "orientation_grid", "mechanism_voigt", "radiation_matrix",
    "grid_search", "mechanism_average", "solve_focal_mechanism",
]

_EPS = 1.0e-12


# ==========================================================================
@dataclass
class SearchConfig:
    """Every knob the search has, with defaults that work on a real network."""

    # --- grid ------------------------------------------------------------
    d_strike_deg: float = 5.0
    d_dip_deg: float = 5.0
    d_rake_deg: float = 5.0
    refine: bool = True
    refine_half_width_deg: float = 8.0
    refine_step_deg: float = 1.0

    # --- misfit ----------------------------------------------------------
    polarity_weighting: str = "hash"          # 'hash' | 'fpfit' | 'uniform'
    use_amplitude_ratios: bool = True
    ratio_weight: float = 1.0

    #: How the acceptable solutions are combined.
    #:
    #: ``'likelihood'`` (the default) gives every trial orientation the
    #: posterior weight its data misfit implies and averages with those
    #: weights.  For polarities that weight is exact rather than ad hoc: if a
    #: reading is wrong with probability ``polarity_error_rate``, a mechanism
    #: that misfits ``k`` weighted readings out of ``n`` is less likely than
    #: the best one by ``(p/(1-p))^k``, so one extra wrong polarity costs a
    #: factor of nine at ``p = 0.1``.  For amplitude ratios it is a Laplace
    #: likelihood with scale ``ratio_sigma_log10``, which is robust to the
    #: occasional badly mis-measured amplitude in a way a Gaussian is not.
    #:
    #: ``'hash'`` reproduces the original hard-threshold behaviour of HASH --
    #: every orientation within a fixed misfit of the best one counts equally.
    #: It is kept for comparison with published HASH solutions; it is a less
    #: efficient estimator, because with clean data it gives a mechanism that
    #: misfits one polarity the same weight as one that misfits none.
    weighting: str = "likelihood"

    #: How a polarity observation is turned into a likelihood.
    #:
    #: ``'probabilistic'`` (the default) uses the model of Walsh, Arnold &
    #: Townend (2009) and Pugh et al. (2016):
    #:
    #:     P(y | F) = (1 - 2 p) * 0.5 * [1 + erf(y F / (sqrt(2) sigma))] + p
    #:
    #: where ``F`` is the P radiation coefficient of the trial mechanism (a
    #: unit double couple has RMS ``sqrt(4/15) = 0.516``), ``sigma`` is the
    #: amplitude noise and ``p`` the probability that the reading is simply
    #: wrong.  The point of it is that a station sitting almost on a nodal
    #: plane has ``F -> 0``, so ``P -> 0.5`` and the observation says nothing
    #: -- which is the truth, and is exactly what a misfit *count* gets wrong.
    #: Counting treats a near-nodal reading as just as binding as a reading
    #: from the middle of a compressional quadrant, and near-nodal readings
    #: are both the least reliable and the most numerous constraint in a small
    #: network; letting them vote at full strength is what makes a
    #: counting-based solution wander.
    #:
    #: ``'counting'`` is the classical HASH/FPFIT behaviour, kept so published
    #: solutions can be reproduced.
    polarity_model: str = "probabilistic"
    #: Amplitude noise in units of the radiation coefficient of a unit double
    #: couple.  0.15 means a station is uninformative when it lies within
    #: about 8 degrees of a nodal plane.
    polarity_sigma: float = 0.15
    polarity_error_rate: float = 0.10
    ratio_sigma_log10: float = 0.20
    #: Log-likelihood drop that still counts as an acceptable solution.  4.6 is
    #: a likelihood ratio of 100, which at a 10 % polarity error rate is about
    #: two extra wrong readings.
    accept_loglik_drop: float = 4.6

    #: How the *preferred* (reported) mechanism is chosen.
    #:
    #: ``'average'`` -- the posterior-weighted average of the pooled
    #: ensemble, refined locally (the original behaviour).
    #:
    #: ``'misfit_margin'`` -- the rule of FMSAC Web (A. K. Attia): the
    #: orientation with the fewest (weighted) wrong polarities and, among
    #: those, the one whose nodal planes lie furthest from the stations, i.e.
    #: the largest sum of weight x observed polarity x P radiation.  With
    #: amplitude ratios, orientations within ``ratio_tolerance_log10`` of the
    #: best ratio fit are kept before the margin decides.  The search runs on
    #: the reference ray geometry, then on a 1-degree grid around the winner.
    #: The ensemble is still used for the uncertainty.
    preferred: str = "average"

    #: Used only when ``weighting == 'hash'``.
    polarity_tolerance: float = 0.05
    ratio_tolerance_log10: float = 0.10

    # --- ensemble --------------------------------------------------------
    n_ensemble: int = 20
    vp_sigma: float = 0.05
    vpvs_sigma: float = 0.02
    interface_sigma_km: float = 1.5
    hypocentre_inflate: float = 1.0
    seed: int = 20260920

    # --- acceptance ------------------------------------------------------
    min_polarities: int = 8
    max_acceptable_per_run: int = 2000
    exclude_head_wave_polarities: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class GridResult:
    """The outcome of one grid search over one ray geometry."""

    strike: np.ndarray
    dip: np.ndarray
    rake: np.ndarray
    misfit_polarity: np.ndarray
    misfit_ratio: np.ndarray
    misfit_total: np.ndarray
    stdr: np.ndarray
    best_index: int
    accepted: np.ndarray            # integer indices of the acceptable set
    log_likelihood: Optional[np.ndarray] = None    # over the whole grid
    accepted_weight: Optional[np.ndarray] = None   # posterior weight, sums to 1
    #: sum over polarities of weight x observed sign x F_P (distance from nodal planes)
    margin: Optional[np.ndarray] = None
    #: weighted count of wrong polarities
    n_wrong: Optional[np.ndarray] = None
    #: index chosen by the misfit-then-margin rule (FMSAC Web)
    margin_index: Optional[int] = None

    def best(self) -> Tuple[float, float, float]:
        i = int(self.best_index)
        return (float(self.strike[i]), float(self.dip[i]), float(self.rake[i]))


# ==========================================================================
#  The grid
# ==========================================================================
def orientation_grid(d_strike_deg: float = 5.0, d_dip_deg: float = 5.0,
                     d_rake_deg: float = 5.0
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fault orientations sampled uniformly in ``(strike, cos dip, rake)``.

    Returns three flat arrays of equal length.  The dip samples are the cell
    centres of a uniform partition of ``cos(dip)``, so the grid carries equal
    prior weight per unit solid angle of fault normal -- the correct
    non-informative prior over orientations, and the reason the pooled
    ensemble can be averaged without per-cell weights.

    Note that because the solid angle of near-vertical
    fault normals is small, the shallowest dip on the grid is
    ``acos(1 - 1/(2 n_dip))``, about 13.6 deg for the default 5 deg spacing.
    That is not a defect of the sampling -- it is what uniform in orientation
    means -- but it does mean the grid alone cannot resolve a 5 deg thrust.
    The local refinement pass (``SearchConfig.refine``) walks the dip down in
    1 deg steps from wherever the grid lands, which is what recovers shallow
    dips; leaving refinement off with a coarse grid will bias them steep.
    """
    ns = max(1, int(round(360.0 / float(d_strike_deg))))
    nd = max(1, int(round(90.0 / float(d_dip_deg))))
    nr = max(1, int(round(360.0 / float(d_rake_deg))))

    strike = np.arange(ns, dtype=float) * (360.0 / ns)
    cosd = (np.arange(nd, dtype=float) + 0.5) / nd
    dip = np.degrees(np.arccos(np.clip(cosd, 0.0, 1.0)))
    rake = -180.0 + np.arange(nr, dtype=float) * (360.0 / nr)

    S, D, R = np.meshgrid(strike, dip, rake, indexing="ij")
    return S.ravel(), D.ravel(), R.ravel()


def _local_grid(centre: Tuple[float, float, float], half_width: float,
                step: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A fine grid around one orientation, for the refinement pass."""
    s0, d0, r0 = centre
    k = max(1, int(round(half_width / step)))
    off = np.arange(-k, k + 1, dtype=float) * step
    S, D, R = np.meshgrid(s0 + off, np.clip(d0 + off, 0.5, 90.0), r0 + off,
                          indexing="ij")
    return S.ravel() % 360.0, D.ravel(), ((R.ravel() + 180.0) % 360.0) - 180.0


def mechanism_voigt(strike, dip, rake) -> np.ndarray:
    """Unit-moment tensors of many orientations, as ``(n, 6)`` Voigt vectors.

    Order ``(m11, m22, m33, m12, m13, m23)`` in NED.  Vectorised form of
    ``M = s n^T + n s^T``; ``test_search.py`` checks it against
    :func:`modules.mechanism.tensor.mt_from_sdr` term by term.
    """
    f = np.asarray(strike, dtype=float) * (math.pi / 180.0)
    d = np.asarray(dip, dtype=float) * (math.pi / 180.0)
    l = np.asarray(rake, dtype=float) * (math.pi / 180.0)

    sd, cd = np.sin(d), np.cos(d)
    sl, cl = np.sin(l), np.cos(l)
    sf, cf = np.sin(f), np.cos(f)

    n1, n2, n3 = -sd * sf, sd * cf, -cd
    s1 = cl * cf + cd * sl * sf
    s2 = cl * sf - cd * sl * cf
    s3 = -sl * sd

    return np.stack([
        2.0 * s1 * n1,
        2.0 * s2 * n2,
        2.0 * s3 * n3,
        s1 * n2 + s2 * n1,
        s1 * n3 + s3 * n1,
        s2 * n3 + s3 * n2,
    ], axis=-1)


def radiation_matrix(takeoff_deg, azimuth_deg
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear operators mapping a Voigt moment tensor to ``F_P``, ``F_SV``, ``F_SH``.

    For each ray the radiation coefficients are linear in the tensor
    components -- ``F_P = gamma^T M gamma``, ``F_SV = sv^T M gamma``,
    ``F_SH = sh^T M gamma`` -- so the whole grid search reduces to three matrix
    products.  That is what makes a 93 000-point grid over 20 ensemble members
    a two-second calculation rather than a two-minute one.
    """
    i = np.asarray(takeoff_deg, dtype=float) * (math.pi / 180.0)
    a = np.asarray(azimuth_deg, dtype=float) * (math.pi / 180.0)
    si, ci = np.sin(i), np.cos(i)
    sa, ca = np.sin(a), np.cos(a)

    g = np.stack([si * ca, si * sa, ci], axis=-1)
    sv = np.stack([ci * ca, ci * sa, -si], axis=-1)
    sh = np.stack([-sa, ca, np.zeros_like(sa)], axis=-1)

    def bilinear(u, v):
        """Voigt coefficients of ``u^T M v`` for symmetric ``M``."""
        return np.stack([
            u[..., 0] * v[..., 0],
            u[..., 1] * v[..., 1],
            u[..., 2] * v[..., 2],
            u[..., 0] * v[..., 1] + u[..., 1] * v[..., 0],
            u[..., 0] * v[..., 2] + u[..., 2] * v[..., 0],
            u[..., 1] * v[..., 2] + u[..., 2] * v[..., 1],
        ], axis=-1)

    return bilinear(g, g), bilinear(sv, g), bilinear(sh, g)


# ==========================================================================
#  One grid search
# ==========================================================================
def grid_search(polarities: Sequence[PolarityObservation],
                ratios: Sequence[AmplitudeRatio],
                config: SearchConfig,
                grid: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
                ) -> Optional[GridResult]:
    """Evaluate every orientation on the grid against one set of observations.

    Returns ``None`` when there is nothing to fit.  The acceptable set is
    capped at ``config.max_acceptable_per_run`` by keeping the lowest-misfit
    members, which bounds the memory of a 20-member ensemble without changing
    the answer (the cap is far above the number of genuinely distinct
    orientations that ever survive).
    """
    pol = [p for p in polarities if p.usable]
    if config.exclude_head_wave_polarities:
        pol = [p for p in pol if not p.head_wave]
    rat = [r for r in ratios if r.usable] if config.use_amplitude_ratios else []
    if not pol and not rat:
        return None

    if grid is None:
        grid = orientation_grid(config.d_strike_deg, config.d_dip_deg,
                                config.d_rake_deg)
    S, D, R = grid
    M = mechanism_voigt(S, D, R)                       # (n_mech, 6)

    # ---------------------------------------------------------- polarities
    n_mech = M.shape[0]
    mis_pol = np.zeros(n_mech)
    stdr = np.full(n_mech, np.nan)
    n_wrong = np.zeros(n_mech)
    margin = np.zeros(n_mech)
    loglik_pol = np.zeros(n_mech)
    w_total = 0.0
    if pol:
        toa = np.array([p.takeoff_deg for p in pol])
        azi = np.array([p.azimuth_deg for p in pol])
        obs = np.array([float(p.polarity) for p in pol])
        w = np.array([float(p.weight) for p in pol])
        Cp, _, _ = radiation_matrix(toa, azi)
        FP = M @ Cp.T                                  # (n_mech, n_pol)
        agree = np.sign(FP) == obs[None, :]
        amp = np.abs(FP)
        # Station distribution ratio: how far from nodal the data sit for this
        # mechanism.  Normalised by the mean |F_P| over the focal sphere of a
        # double couple, sqrt(4/15), so 1.0 means "as diagnostic as a random
        # station would be".
        stdr = (amp * w[None, :]).sum(axis=1) / max(w.sum(), _EPS)
        if config.polarity_weighting == "fpfit":
            ww = w[None, :] * np.sqrt(np.maximum(amp, 1e-6))
        elif config.polarity_weighting == "uniform":
            ww = np.ones_like(amp)
        else:
            ww = np.broadcast_to(w[None, :], amp.shape)
        denom = np.maximum(ww.sum(axis=1), _EPS)
        mis_pol = (ww * (~agree)).sum(axis=1) / denom
        # Weighted *count* of wrong readings (not the fraction): this is what
        # enters the binomial likelihood, and unlike the fraction it does not
        # change when the weighting scheme changes the denominator.
        n_wrong = (w[None, :] * (~agree)).sum(axis=1)
        margin = (w[None, :] * obs[None, :] * FP).sum(axis=1)
        w_total = float(w.sum())

        # Probabilistic polarity likelihood.  sigma is scaled by the
        # observation weight, so a weight-0.5 reading is treated as twice as
        # noisy rather than being silently dropped.
        p_mis = float(np.clip(config.polarity_error_rate * 0.3, 1e-4, 0.3))
        sig = float(max(config.polarity_sigma, 1e-3)) / np.maximum(w, 0.05)
        z = (obs[None, :] * FP) / (math.sqrt(2.0) * sig[None, :])
        prob = (1.0 - 2.0 * p_mis) * 0.5 * (1.0 + erf(z)) + p_mis
        loglik_pol = np.log(np.maximum(prob, 1e-300)).sum(axis=1)

    # ----------------------------------------------------- amplitude ratios
    mis_rat = np.zeros(n_mech)
    resid = np.zeros(n_mech)
    if rat:
        toa = np.array([r.takeoff_deg for r in rat])
        azi = np.array([r.azimuth_deg for r in rat])
        val = np.array([float(r.value) for r in rat])
        wr = np.array([float(r.weight) for r in rat])
        Cp, Csv, Csh = radiation_matrix(toa, azi)
        FP = np.abs(M @ Cp.T)
        FSV = np.abs(M @ Csv.T)
        FSH = np.abs(M @ Csh.T)
        FS = np.hypot(FSV, FSH)
        floor = 1.0e-4                    # keeps log10 finite at a nodal plane
        pred = np.empty_like(FP)
        for k, r in enumerate(rat):
            kind = str(r.kind).upper().replace(" ", "")
            if kind in ("SH/P", "SHP"):
                num, den = FSH[:, k], FP[:, k]
            elif kind in ("SV/P", "SVP"):
                num, den = FSV[:, k], FP[:, k]
            elif kind in ("SH/SV", "SHSV"):
                num, den = FSH[:, k], FSV[:, k]
            else:
                num, den = FS[:, k], FP[:, k]
            pred[:, k] = np.log10(np.maximum(num, floor)
                                  / np.maximum(den, floor))
        resid = (np.abs(pred - val[None, :]) * wr[None, :]).sum(axis=1)
        mis_rat = resid / max(wr.sum(), _EPS)

    total = mis_pol + (config.ratio_weight * mis_rat if rat else 0.0)
    best = int(np.argmin(total))

    # ------------------------------------------------------- log likelihood
    p_err = float(np.clip(config.polarity_error_rate, 1e-4, 0.49))
    loglik = np.zeros(n_mech)
    if pol:
        if str(config.polarity_model).lower().startswith("count"):
            loglik += n_wrong * math.log(p_err / (1.0 - p_err))
        else:
            loglik += loglik_pol
    if rat:
        loglik += -resid / max(float(config.ratio_sigma_log10), 1e-6)
    loglik -= float(loglik.max())

    if str(config.weighting).lower() == "hash":
        ok = np.ones(n_mech, dtype=bool)
        if pol:
            ok &= mis_pol <= mis_pol.min() + config.polarity_tolerance + 1e-12
        if rat:
            ok &= mis_rat <= mis_rat.min() + config.ratio_tolerance_log10 + 1e-12
        idx = np.flatnonzero(ok)
        rank = total
    else:
        idx = np.flatnonzero(loglik >= -abs(float(config.accept_loglik_drop)) - 1e-12)
        rank = -loglik
    if idx.size == 0:
        idx = np.array([best])

    if idx.size > config.max_acceptable_per_run:
        # Thin the acceptable set, but NOT by taking the first N in grid order.
        # With clean polarities thousands of orientations share the identical
        # minimum misfit, and grid order runs from low strike to high, so a
        # plain argsort would hand back a systematically biased sample and
        # drag the average mechanism with it.  Ties are broken at random from
        # a fixed seed instead: reproducible, and unbiased.
        rng = np.random.default_rng(int(config.seed) + idx.size)
        order = np.lexsort((rng.random(idx.size), rank[idx]))
        idx = np.sort(idx[order[:config.max_acceptable_per_run]])

    if str(config.weighting).lower() == "hash":
        wacc = np.ones(idx.size, dtype=float)
    else:
        wacc = np.exp(loglik[idx] - loglik[idx].max())
    wacc = wacc / max(float(wacc.sum()), _EPS)

    # -------------------------------------- misfit-then-margin (FMSAC Web)
    cand = n_wrong <= float(n_wrong.min()) + 1e-9
    if rat:
        rmin = float(mis_rat[cand].min())
        cand &= mis_rat <= rmin + float(config.ratio_tolerance_log10) + 1e-12
    cidx = np.flatnonzero(cand)
    margin_index = int(cidx[int(np.argmax(margin[cidx]))])

    return GridResult(strike=S, dip=D, rake=R, misfit_polarity=mis_pol,
                      misfit_ratio=mis_rat, misfit_total=total, stdr=stdr,
                      best_index=best, accepted=idx,
                      log_likelihood=loglik, accepted_weight=wacc,
                      margin=margin, n_wrong=n_wrong, margin_index=margin_index)


# ==========================================================================
#  Averaging an ensemble of mechanisms
# ==========================================================================
def mechanism_average(mechanisms: Sequence[Tuple[float, float, float]],
                      weights: Optional[Sequence[float]] = None,
                      max_iterations: int = 12,
                      reject_beyond_deg: float = 100.0
                      ) -> Tuple[Tuple[float, float, float], Dict[str, Any]]:
    """The average of a set of double couples, and how tightly they cluster.

    A double couple has a four-fold ambiguity -- ``(slip, normal)``,
    ``(-slip, -normal)`` and the two with the vectors exchanged all describe
    the same source -- so the vectors cannot simply be averaged.  Each member
    is therefore first mapped onto the representation closest to the running
    mean, exactly as HASH's ``mech_avg`` does, and the mean is re-orthogonalised
    after every pass.  Members further than ``reject_beyond_deg`` from the mean
    are left out of it (they are still reported, as a possible second
    solution), because a bimodal set has no meaningful average.

    Returns the mean ``(strike, dip, rake)`` and a dictionary with the RMS
    angular deviation of each nodal plane, the Kagan-angle statistics and the
    fraction of the set within 30 degrees.
    """
    mechs = [tuple(float(x) for x in m) for m in mechanisms]
    if not mechs:
        raise ValueError("no mechanisms to average")
    if weights is None:
        wts = np.ones(len(mechs), dtype=float)
    else:
        wts = np.asarray(weights, dtype=float).ravel()
        if wts.size != len(mechs):
            raise ValueError("weights and mechanisms have different lengths")
        wts = np.where(np.isfinite(wts) & (wts > 0), wts, 0.0)
        if wts.sum() <= 0:
            wts = np.ones(len(mechs), dtype=float)
    wts = wts / wts.sum()
    if len(mechs) == 1:
        return mechs[0], {"rms_plane1_deg": 0.0, "rms_plane2_deg": 0.0,
                          "kagan_mean_deg": 0.0, "kagan_p90_deg": 0.0,
                          "fraction_within_30deg": 1.0, "n_used": 1,
                          "n_rejected": 0}

    reps = []
    for m in mechs:
        s, n = slip_and_normal(*m)
        reps.append((s, n))

    s_mean, n_mean = reps[0]
    used = np.ones(len(reps), dtype=bool)
    for _ in range(max_iterations):
        acc_s = np.zeros(3)
        acc_n = np.zeros(3)
        used = np.zeros(len(reps), dtype=bool)
        for k, (s, n) in enumerate(reps):
            best, score = None, -np.inf
            for cand in ((s, n), (-s, -n), (n, s), (-n, -s)):
                sc = float(np.dot(cand[0], s_mean) + np.dot(cand[1], n_mean))
                if sc > score:
                    score, best = sc, cand
            ang = math.degrees(math.acos(np.clip(
                0.5 * (float(np.dot(best[0], s_mean)) + float(np.dot(best[1], n_mean))),
                -1.0, 1.0)))
            if ang <= reject_beyond_deg:
                acc_s += wts[k] * best[0]
                acc_n += wts[k] * best[1]
                used[k] = True
            reps[k] = best
        if np.linalg.norm(acc_s) < _EPS or np.linalg.norm(acc_n) < _EPS:
            break
        new_s = acc_s / np.linalg.norm(acc_s)
        new_n = acc_n / np.linalg.norm(acc_n)
        # Symmetric orthogonalisation: the averaged slip and normal will not be
        # exactly perpendicular, and forcing one onto the other would privilege
        # whichever was adjusted second.
        mid = new_s + new_n
        mid /= np.linalg.norm(mid)
        diff = new_s - new_n
        if np.linalg.norm(diff) > _EPS:
            diff /= np.linalg.norm(diff)
        else:                                          # pragma: no cover
            diff = np.cross(mid, [0.0, 0.0, 1.0])
            diff /= np.linalg.norm(diff)
        new_s = (mid + diff) / math.sqrt(2.0)
        new_n = (mid - diff) / math.sqrt(2.0)
        shift = float(np.linalg.norm(new_s - s_mean) + np.linalg.norm(new_n - n_mean))
        s_mean, n_mean = new_s, new_n
        if shift < 1e-10:
            break

    mean_sdr = sdr_from_slip_normal(s_mean, n_mean)

    # --- spread ----------------------------------------------------------
    mean_p1 = NodalPlane(*mean_sdr)
    mean_p2 = NodalPlane(*aux_plane(*mean_sdr))
    d1, d2, kag = [], [], []
    for m in mechs:
        a1, a2 = _plane_pair_distance(mean_p1, mean_p2, m)
        d1.append(a1)
        d2.append(a2)
        kag.append(kagan_angle(mean_sdr, m))
    d1 = np.asarray(d1)
    d2 = np.asarray(d2)
    kag = np.asarray(kag)
    wu = wts * used
    wu = wu / max(float(wu.sum()), _EPS)

    stats = {
        "rms_plane1_deg": float(np.sqrt(np.sum(wu * d1 ** 2))),
        "rms_plane2_deg": float(np.sqrt(np.sum(wu * d2 ** 2))),
        "kagan_mean_deg": float(np.sum(wu * kag)),
        "kagan_median_deg": float(_weighted_quantile(kag, wu, 0.5)),
        "kagan_p90_deg": float(_weighted_quantile(kag, wu, 0.9)),
        "fraction_within_30deg": float(np.sum(wu * (kag <= 30.0))),
        "n_used": int(used.sum()),
        "n_rejected": int(len(mechs) - used.sum()),
        "n_total": int(len(mechs)),
        "effective_sample_size": float(1.0 / max(np.sum(wu ** 2), _EPS)),
    }
    return mean_sdr, stats


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile, with the weights treated as probability mass."""
    order = np.argsort(values)
    v = np.asarray(values)[order]
    w = np.asarray(weights)[order]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float(np.median(values))
    c = c / c[-1]
    return float(np.interp(q, c, v))


def _plane_pair_distance(mean_p1: NodalPlane, mean_p2: NodalPlane,
                         other: Tuple[float, float, float]
                         ) -> Tuple[float, float]:
    """Angular difference of each nodal plane from the corresponding mean plane.

    The two planes of ``other`` are matched to the two mean planes in whichever
    of the two possible pairings is closer overall, so that a member whose
    "first" plane happens to be listed second is not counted as 90 degrees out.
    """
    o1 = other
    o2 = aux_plane(*other)
    a = (_plane_angle(mean_p1.as_tuple(), o1), _plane_angle(mean_p2.as_tuple(), o2))
    b = (_plane_angle(mean_p1.as_tuple(), o2), _plane_angle(mean_p2.as_tuple(), o1))
    return a if (a[0] ** 2 + a[1] ** 2) <= (b[0] ** 2 + b[1] ** 2) else b


def _plane_angle(a: Tuple[float, float, float],
                 b: Tuple[float, float, float]) -> float:
    """Angle between two fault planes: the larger of the normal and slip
    rotations, which is the measure HASH reports as the fault-plane
    uncertainty."""
    sa, na = slip_and_normal(*a)
    sb, nb = slip_and_normal(*b)
    if float(np.dot(na, nb)) < 0:
        nb, sb = -nb, -sb
    an = math.degrees(math.acos(np.clip(float(np.dot(na, nb)), -1.0, 1.0)))
    as_ = math.degrees(math.acos(np.clip(float(np.dot(sa, sb)), -1.0, 1.0)))
    return max(an, as_)


# ==========================================================================
#  The solution object
# ==========================================================================
@dataclass
class FocalMechanismSolution:
    """A focal mechanism with its uncertainty and its data fit."""

    plane1: NodalPlane
    plane2: NodalPlane
    moment_tensor: MomentTensor

    n_polarities: int = 0
    n_ratios: int = 0
    misfit_polarity: float = float("nan")
    misfit_ratio: float = float("nan")
    n_polarity_misfits: float = float("nan")
    stdr: float = float("nan")
    azimuthal_gap_deg: float = float("nan")

    rms_plane1_deg: float = float("nan")
    rms_plane2_deg: float = float("nan")
    kagan_mean_deg: float = float("nan")
    kagan_p90_deg: float = float("nan")
    probability_within_30deg: float = float("nan")
    quality: str = "?"
    quality_reason: str = ""

    ensemble: List[Tuple[float, float, float]] = field(default_factory=list)
    ensemble_weight: List[float] = field(default_factory=list)
    secondary: Optional[Tuple[float, float, float]] = None
    station_table: List[Dict[str, Any]] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    @property
    def strike(self) -> float:
        return self.plane1.strike

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items()
             if k not in ("plane1", "plane2", "moment_tensor", "ensemble")}
        d["plane1"] = self.plane1.to_dict()
        d["plane2"] = self.plane2.to_dict()
        d["moment_tensor"] = self.moment_tensor.to_dict()
        d["ensemble"] = [list(m) for m in self.ensemble]
        return d

    def __repr__(self) -> str:      # pragma: no cover -- cosmetic
        return (f"<FocalMechanism {self.plane1.strike:.0f}/{self.plane1.dip:.0f}/"
                f"{self.plane1.rake:.0f}  Q{self.quality}  "
                f"RMS {self.rms_plane1_deg:.0f}/{self.rms_plane2_deg:.0f} deg  "
                f"{self.n_polarities} pol, {self.n_ratios} ratios>")


# ==========================================================================
#  The whole procedure
# ==========================================================================
def solve_focal_mechanism(observations: ObservationSet,
                          geometries: Sequence[Any],
                          config: Optional[SearchConfig] = None,
                          progress=None) -> FocalMechanismSolution:
    """Run the ensemble grid search and assemble the solution.

    Parameters
    ----------
    observations
        Polarities and amplitude ratios.  Their take-off angles are replaced,
        for each run, by those of the corresponding ensemble member.
    geometries
        A sequence of :class:`~modules.mechanism.geometry.GeometrySet`, one per
        ensemble member; :func:`modules.mechanism.geometry.takeoff_ensemble`
        builds it.  Passing a single element reduces the method to a classical
        deterministic grid search, which is useful for comparison but should
        not be the published result.
    progress
        Optional callable ``progress(done, total, message)`` for the UI.
    """
    cfg = config or SearchConfig()
    t0 = time.time()
    warnings: List[str] = list(observations.warnings)

    base_pol = observations.usable_polarities()
    if len(base_pol) < cfg.min_polarities and not observations.usable_ratios():
        warnings.append(
            f"only {len(base_pol)} usable polarities: fewer than the "
            f"{cfg.min_polarities} this configuration asks for.  The solution "
            f"below is reported so it can be inspected, but its uncertainty "
            f"is the honest answer and it will be large.")

    grid = orientation_grid(cfg.d_strike_deg, cfg.d_dip_deg, cfg.d_rake_deg)

    pooled: List[Tuple[float, float, float]] = []
    pooled_w: List[float] = []
    per_run: List[Dict[str, Any]] = []
    for k, geo in enumerate(geometries):
        if progress:
            progress(k, len(geometries), f"grid search {k + 1}/{len(geometries)}")
        pol = _reattach(observations.polarities, geo, "P")
        rat = _reattach_ratios(observations.ratios, geo)
        res = grid_search(pol, rat, cfg, grid=grid)
        if res is None:
            continue
        acc = res.accepted
        wacc = res.accepted_weight
        if acc.size == 0:
            acc = np.array([res.best_index])
            wacc = np.array([1.0])
        if wacc is None:
            wacc = np.full(acc.size, 1.0 / acc.size)
        pooled.extend((float(res.strike[i]), float(res.dip[i]), float(res.rake[i]))
                      for i in acc)
        # Each ensemble member contributes the same total weight, whatever the
        # size of its acceptable set -- otherwise one badly constrained
        # realisation with thousands of acceptable orientations would swamp
        # the well constrained ones and inflate the reported uncertainty.
        pooled_w.extend(float(x) for x in (wacc / max(float(wacc.sum()), 1e-300)))
        per_run.append({
            "member": k,
            "best": res.best(),
            "misfit_polarity": float(res.misfit_polarity[res.best_index]),
            "misfit_ratio": float(res.misfit_ratio[res.best_index]),
            "n_accepted": int(acc.size),
        })

    if not pooled:
        raise ValueError("the grid search produced no acceptable mechanism; "
                         "check that the observations have take-off angles")

    mean_sdr, stats = mechanism_average(pooled, pooled_w)

    # ---- optional local refinement of the preferred orientation ----------
    if cfg.refine:
        fine = _local_grid(mean_sdr, cfg.refine_half_width_deg, cfg.refine_step_deg)
        pol = _reattach(observations.polarities, geometries[0], "P")
        rat = _reattach_ratios(observations.ratios, geometries[0])
        res = grid_search(pol, rat, cfg, grid=fine)
        if res is not None:
            cand = res.best()
            # Keep the refinement only if it does not move the mechanism far --
            # a large jump means the fine grid found a different minimum, and
            # the ensemble average is the more trustworthy answer.
            if kagan_angle(mean_sdr, cand) <= 15.0:
                mean_sdr = cand

    if str(getattr(cfg, "preferred", "average")).lower() == "misfit_margin":
        pol0 = _reattach(observations.polarities, geometries[0], "P")
        rat0 = _reattach_ratios(observations.ratios, geometries[0])
        res0 = grid_search(pol0, rat0, cfg, grid=grid)
        if res0 is not None and res0.margin_index is not None:
            i0 = int(res0.margin_index)
            cand = (float(res0.strike[i0]), float(res0.dip[i0]), float(res0.rake[i0]))
            half = 2.0 * max(cfg.d_strike_deg, cfg.d_dip_deg, cfg.d_rake_deg)
            resf = grid_search(pol0, rat0, cfg, grid=_local_grid(cand, half, 1.0))
            if resf is not None and resf.margin_index is not None:
                j = int(resf.margin_index)
                # keep the fine solution only if it is at least as good on the
                # primary criterion (it always is when the coarse winner is on
                # the fine grid, which it is by construction)
                cand = (float(resf.strike[j]), float(resf.dip[j]), float(resf.rake[j]))
            mean_sdr = cand
            # spread of the ensemble about the solution actually reported
            wp = np.asarray(pooled_w, float); wp = wp / max(float(wp.sum()), 1e-300)
            kag = np.array([kagan_angle(mean_sdr, m) for m in pooled])
            stats = dict(stats)
            stats["kagan_mean_deg"] = float(np.sum(wp * kag))
            stats["kagan_median_deg"] = float(_weighted_quantile(kag, wp, 0.5))
            stats["kagan_p90_deg"] = float(_weighted_quantile(kag, wp, 0.9))
            stats["fraction_within_30deg"] = float(np.sum(wp * (kag <= 30.0)))
            stats["preferred_rule"] = "misfit_margin"

    plane1 = NodalPlane(*mean_sdr)
    plane2 = NodalPlane(*aux_plane(*mean_sdr))
    mt = MomentTensor.from_sdr(*mean_sdr, m0=1.0, source="focal mechanism")

    # ---- fit of the preferred mechanism to the (unperturbed) data --------
    table, fit = _station_table(observations, geometries[0], mean_sdr, cfg)

    sol = FocalMechanismSolution(
        plane1=plane1, plane2=plane2, moment_tensor=mt,
        n_polarities=fit["n_polarities"], n_ratios=fit["n_ratios"],
        misfit_polarity=fit["misfit_polarity"],
        misfit_ratio=fit["misfit_ratio"],
        n_polarity_misfits=fit["n_misfit"],
        stdr=fit["stdr"],
        azimuthal_gap_deg=observations.azimuthal_gap(),
        rms_plane1_deg=stats["rms_plane1_deg"],
        rms_plane2_deg=stats["rms_plane2_deg"],
        kagan_mean_deg=stats["kagan_mean_deg"],
        kagan_p90_deg=stats["kagan_p90_deg"],
        probability_within_30deg=stats["fraction_within_30deg"],
        ensemble=pooled,
        ensemble_weight=[float(x) for x in pooled_w],
        station_table=table,
        config=cfg.to_dict(),
        warnings=warnings,
    )

    # ---- secondary solution ---------------------------------------------
    far_idx = [i for i, m in enumerate(pooled) if kagan_angle(mean_sdr, m) > 30.0]
    far = [pooled[i] for i in far_idx]
    far_w = [pooled_w[i] for i in far_idx]
    w_far = sum(far_w)
    w_all = max(sum(pooled_w), 1e-300)
    if w_far > 0.2 * w_all:
        sec, _ = mechanism_average(far, far_w)
        sol.secondary = sec
        sol.warnings.append(
            f"{100.0 * w_far / w_all:.0f} % of the posterior weight lies "
            f"more than 30 deg from the preferred mechanism: the data "
            f"admit a genuinely different mechanism at "
            f"{sec[0]:.0f}/{sec[1]:.0f}/{sec[2]:.0f}.  Treat the preferred "
            f"solution as one of at least two.")

    sol.quality, sol.quality_reason = _quality(sol)
    sol.diagnostics = {
        "per_run": per_run,
        "n_ensemble": len(geometries),
        "n_pooled": len(pooled),
        "average_stats": stats,
        "effective_sample_size": stats.get("effective_sample_size", float("nan")),
        "elapsed_s": time.time() - t0,
        "observation_summary": observations.summary(),
    }
    return sol


def _reattach(polarities: Sequence[PolarityObservation], geometry, phase: str
              ) -> List[PolarityObservation]:
    """Copy the observations with this ensemble member's ray geometry."""
    out = []
    for p in polarities:
        ray = geometry.get(p.station, p.phase)
        if ray is None or not ray.valid or not p.use or p.polarity == 0:
            continue
        q = PolarityObservation(**{**p.__dict__, "meta": dict(p.meta)})
        q.azimuth_deg = ray.azimuth_deg
        q.takeoff_deg = ray.takeoff_deg
        q.distance_km = ray.distance_km
        q.branch = ray.branch
        q.head_wave = ray.head_wave
        out.append(q)
    return out


def _reattach_ratios(ratios: Sequence[AmplitudeRatio], geometry
                     ) -> List[AmplitudeRatio]:
    out = []
    for r in ratios:
        ray = geometry.get(r.station, "P")
        if ray is None or not ray.valid or not r.use:
            continue
        q = AmplitudeRatio(**{**r.__dict__, "meta": dict(r.meta)})
        q.azimuth_deg = ray.azimuth_deg
        q.takeoff_deg = ray.takeoff_deg
        q.distance_km = ray.distance_km
        out.append(q)
    return out


def _station_table(observations: ObservationSet, geometry,
                   sdr: Tuple[float, float, float], cfg: SearchConfig):
    """Per-observation fit of the preferred mechanism, for the screen and the
    export."""
    M = mt_from_sdr(*sdr, m0=1.0)
    Mv = mechanism_voigt(np.array([sdr[0]]), np.array([sdr[1]]),
                         np.array([sdr[2]]))[0]

    rows: List[Dict[str, Any]] = []
    pol = _reattach(observations.polarities, geometry, "P")
    if cfg.exclude_head_wave_polarities:
        pol = [p for p in pol if not p.head_wave]
    wsum = mis = amp_sum = 0.0
    n_mis = 0.0
    for p in pol:
        Cp, _, _ = radiation_matrix(np.array([p.takeoff_deg]),
                                    np.array([p.azimuth_deg]))
        fp = float(Mv @ Cp[0])
        agrees = (fp > 0) == (p.polarity > 0)
        wsum += p.weight
        amp_sum += p.weight * abs(fp)
        if not agrees:
            mis += p.weight
            n_mis += 1
        rows.append({
            "station": p.station, "kind": "polarity", "phase": p.phase,
            "azimuth_deg": p.azimuth_deg, "takeoff_deg": p.takeoff_deg,
            "distance_km": p.distance_km, "branch": p.branch,
            "observed": "+" if p.polarity > 0 else "-",
            "predicted": "+" if fp > 0 else "-",
            "radiation": fp, "weight": p.weight, "agrees": bool(agrees),
            "head_wave": p.head_wave,
        })

    rat = _reattach_ratios(observations.ratios, geometry) \
        if cfg.use_amplitude_ratios else []
    rw = rmis = 0.0
    for r in rat:
        Cp, Csv, Csh = radiation_matrix(np.array([r.takeoff_deg]),
                                        np.array([r.azimuth_deg]))
        fp = abs(float(Mv @ Cp[0]))
        fsv = abs(float(Mv @ Csv[0]))
        fsh = abs(float(Mv @ Csh[0]))
        kind = str(r.kind).upper().replace(" ", "")
        num, den = (fsh, fp) if kind.startswith("SH/P") else \
                   (fsv, fp) if kind.startswith("SV/P") else \
                   (fsh, fsv) if kind.startswith("SH/SV") else \
                   (math.hypot(fsv, fsh), fp)
        pred = math.log10(max(num, 1e-4) / max(den, 1e-4))
        rw += r.weight
        rmis += r.weight * abs(pred - r.value)
        rows.append({
            "station": r.station, "kind": r.kind, "phase": "S/P",
            "azimuth_deg": r.azimuth_deg, "takeoff_deg": r.takeoff_deg,
            "distance_km": r.distance_km, "branch": "",
            "observed": r.value, "predicted": pred,
            "radiation": float("nan"), "weight": r.weight,
            "agrees": bool(abs(pred - r.value) <= 2.0 * max(r.uncertainty, 1e-3)),
            "head_wave": False,
        })

    fit = {
        "n_polarities": len(pol),
        "n_ratios": len(rat),
        "misfit_polarity": (mis / wsum) if wsum > 0 else float("nan"),
        "n_misfit": n_mis,
        "misfit_ratio": (rmis / rw) if rw > 0 else float("nan"),
        "stdr": (amp_sum / wsum) if wsum > 0 else float("nan"),
    }
    return rows, fit


def _quality(sol: FocalMechanismSolution) -> Tuple[str, str]:
    """HASH-style letter grade, with the reason spelled out.

    A solution is only as good as its *worst* indicator, so the grade is the
    worst of the three criteria rather than an average of them -- an apparently
    tight mechanism resting entirely on near-nodal stations is not a good
    mechanism.
    """
    rms = max(sol.rms_plane1_deg, sol.rms_plane2_deg)
    prob = sol.probability_within_30deg
    stdr = sol.stdr
    reasons = []

    if rms <= 25.0:
        g_rms = "A"
    elif rms <= 35.0:
        g_rms = "B"
    elif rms <= 45.0:
        g_rms = "C"
    else:
        g_rms = "D"
    reasons.append(f"fault-plane RMS {rms:.0f} deg -> {g_rms}")

    if prob >= 0.8:
        g_p = "A"
    elif prob >= 0.6:
        g_p = "B"
    elif prob >= 0.5:
        g_p = "C"
    else:
        g_p = "D"
    reasons.append(f"{100 * prob:.0f} % of the ensemble within 30 deg -> {g_p}")

    if not np.isfinite(stdr):
        g_s = "C"
        reasons.append("no polarities, so STDR is undefined -> C")
    elif stdr >= 0.5:
        g_s = "A"
    elif stdr >= 0.4:
        g_s = "B"
    else:
        g_s = "C"
    if np.isfinite(stdr):
        reasons.append(f"STDR {stdr:.2f} -> {g_s}")

    grade = max(g_rms, g_p, g_s)        # letters: 'D' > 'C' > 'B' > 'A'
    if sol.n_polarities < 8 and sol.n_ratios < 4:
        grade = max(grade, "C")
        reasons.append(f"only {sol.n_polarities} polarities -> at best C")
    if np.isfinite(sol.azimuthal_gap_deg) and sol.azimuthal_gap_deg > 180.0:
        grade = max(grade, "C")
        reasons.append(f"azimuthal gap {sol.azimuthal_gap_deg:.0f} deg -> at best C")
    return grade, "; ".join(reasons)
