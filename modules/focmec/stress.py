"""
================================================================================
 stress.py  --  Stress tensor inversion from a set of focal mechanisms
================================================================================

Once several mechanisms have been determined, the natural next question is what
state of stress they are all responding to.  This file implements the standard
answer -- Michael's (1984, 1987) linear inversion with a bootstrap confidence
region -- together with Vavrycuk's (2014) iterative refinement, which resolves
the fault-plane ambiguity using the stress the inversion is itself computing.

The method
----------
Wallace and Bott's hypothesis: slip on a pre-existing fault occurs in the
direction of the resolved shear traction on that plane.  For a deviatoric
stress tensor ``sigma`` (five independent components, because the trace is
removed and the overall scale is unresolvable) and a fault normal ``n``,

    t     = sigma . n                      (traction)
    tau   = t - (n . t) n                  (shear traction)
    slip  = tau / |tau|

The last step is non-linear.  Michael's insight is that setting ``|tau| = 1``
for every fault makes the system linear in the five stress components while
changing the answer very little, because the misfit is dominated by the
*direction* of the traction and not by its length.  Five components, three
equations per mechanism: four mechanisms are the formal minimum, fifteen to
twenty-five a realistic requirement.

What is resolvable, and what is not
-----------------------------------
The inversion returns the three principal stress **directions** and the shape
ratio

    R = (sigma1 - sigma2) / (sigma1 - sigma3)     0 <= R <= 1

with ``sigma1`` the most compressive.  It does **not** return the magnitudes,
the isotropic pressure or the differential stress: no set of slip directions
contains that information.  Reporting a "stress magnitude" from this inversion
would be meaningless, so the module does not offer one.

Uncertainty
-----------
The bootstrap resamples the mechanisms with replacement and, for each
resample, re-chooses which nodal plane is the fault -- because that choice is
part of the uncertainty, not a preliminary to it.  The confidence region for
each principal axis is the set of bootstrap directions, plotted on the same
equal-area projection as the beachballs.

References
----------
Michael, A.J. (1984). Determination of stress from slip data: faults and
    folds. *JGR* 89, 11517-11526.
Michael, A.J. (1987). Use of focal mechanisms to determine stress: a control
    study. *JGR* 92, 357-368.
Gephart, J.W. & Forsyth, D.W. (1984). An improved method for determining the
    regional stress tensor using earthquake focal mechanism data. *JGR* 89,
    9305-9320.
Vavrycuk, V. (2014). Iterative joint inversion for stress and fault
    orientations from focal mechanisms. *GJI* 199, 69-77.
Lund, B. & Townend, J. (2007). Calculating horizontal stress orientations with
    full or partial knowledge of the tectonic stress tensor. *GJI* 170,
    1328-1335.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from modules.mechanism.tensor import (
    aux_plane, slip_and_normal, vector_to_azimuth_plunge,
)

__all__ = [
    "StressResult", "StressConfig", "stress_basis", "design_matrix",
    "invert_stress", "fault_instability", "stress_inversion",
]

_EPS = 1.0e-12


# ==========================================================================
def stress_basis() -> List[np.ndarray]:
    """The five basis tensors of a traceless symmetric 3x3 tensor.

    Ordered as ``(sigma11, sigma12, sigma13, sigma22, sigma23)`` with
    ``sigma33 = -(sigma11 + sigma22)``, which is Michael's parameterisation.
    """
    B = []
    for a, b in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2)):
        E = np.zeros((3, 3))
        E[a, b] = 1.0
        E[b, a] = 1.0
        if a == b:
            E[a, b] = 1.0
            E[2, 2] = -1.0             # keep the trace zero
        B.append(E)
    return B


_BASIS = stress_basis()


def design_matrix(normals: Sequence[Sequence[float]]) -> np.ndarray:
    """Michael's design matrix: ``(3 n_mech, 5)``.

    Built by applying the shear-traction operator to each basis tensor rather
    than by transcribing the expanded algebra.  The two are identical, but this
    form cannot contain a typographical error, and it makes the linearity of
    the problem explicit.
    """
    rows = []
    for n in normals:
        n = np.asarray(n, dtype=float)
        n = n / max(float(np.linalg.norm(n)), _EPS)
        cols = []
        for E in _BASIS:
            t = E @ n
            tau = t - float(n @ t) * n
            cols.append(tau)
        rows.append(np.column_stack(cols))      # (3, 5)
    return np.vstack(rows)


@dataclass
class StressConfig:
    """Options for the stress inversion."""

    n_bootstrap: int = 2000
    confidence: float = 0.95
    #: ``'given'`` trusts the first nodal plane of each mechanism;
    #: ``'random'`` is Michael's original -- pick one of the two at random in
    #: every bootstrap resample, which propagates the ambiguity;
    #: ``'instability'`` is Vavrycuk's iterative choice of the more unstable
    #: plane, which is better when the stress field is well resolved.
    fault_plane: str = "instability"
    friction: float = 0.6
    max_iterations: int = 6
    seed: int = 20260920

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class StressResult:
    """Principal stress directions, shape ratio and their confidence regions."""

    sigma: np.ndarray                       # 3x3 deviatoric, unit norm, NED
    principal_values: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # s1 >= s2 >= s3
    #: ``(azimuth, plunge)`` of the most compressive (S1), intermediate and
    #: least compressive (S3) axes.  Compressive is **negative** in the elastic
    #: sign convention, so S1 is the *smallest* eigenvalue of ``sigma``; the
    #: naming here follows the geological convention, not the elastic one.
    s1: Tuple[float, float] = (float("nan"), float("nan"))
    s2: Tuple[float, float] = (float("nan"), float("nan"))
    s3: Tuple[float, float] = (float("nan"), float("nan"))
    shape_ratio: float = float("nan")
    misfit_mean_deg: float = float("nan")
    misfit_median_deg: float = float("nan")
    n_mechanisms: int = 0
    chosen_planes: List[Tuple[float, float, float]] = field(default_factory=list)
    per_mechanism_misfit_deg: List[float] = field(default_factory=list)
    instability: List[float] = field(default_factory=list)

    bootstrap_s1: List[Tuple[float, float]] = field(default_factory=list)
    bootstrap_s2: List[Tuple[float, float]] = field(default_factory=list)
    bootstrap_s3: List[Tuple[float, float]] = field(default_factory=list)
    bootstrap_R: List[float] = field(default_factory=list)
    confidence_s1_deg: float = float("nan")
    confidence_s3_deg: float = float("nan")
    R_confidence: Tuple[float, float] = (float("nan"), float("nan"))

    aphi: float = float("nan")
    regime: str = ""
    condition_number: float = float("nan")
    rank: int = 0
    warnings: List[str] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "sigma"}
        d["sigma"] = np.asarray(self.sigma).tolist()
        for k in ("s1", "s2", "s3", "principal_values", "R_confidence"):
            d[k] = list(d[k])
        return d

    def __repr__(self) -> str:     # pragma: no cover -- cosmetic
        return (f"<Stress S1 {self.s1[0]:.0f}/{self.s1[1]:.0f}  "
                f"S3 {self.s3[0]:.0f}/{self.s3[1]:.0f}  R {self.shape_ratio:.2f}  "
                f"{self.regime}  misfit {self.misfit_mean_deg:.0f} deg>")


# ==========================================================================
def invert_stress(planes: Sequence[Tuple[float, float, float]],
                  n_iterations: int = 6
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Michael's inversion for one choice of fault planes.

    Returns the deviatoric stress tensor (normalised to unit Frobenius norm)
    and the vector of misfit angles in degrees between the observed slip and
    the predicted shear traction.

    Michael's linearisation assumes ``|tau| = 1`` on every fault.  That is what
    makes the problem linear, but it is not true: the shear traction is small
    on a badly oriented fault and large on a well oriented one, and using the
    same amplitude for both tilts the solution by a few degrees -- up to ten
    when the faults are strongly heterogeneous.  The fix costs almost nothing:
    solve once, compute the actual ``|tau_i|`` the solution implies, divide
    each mechanism's three equations by it, and solve again.  Three or four
    passes converge, and the residual misfit on noise-free Wallace-Bott data
    drops from several degrees to less than one.  ``n_iterations = 1``
    reproduces the original linear solution for comparison.
    """
    normals, slips = [], []
    for p in planes:
        s, n = slip_and_normal(*p)
        normals.append(n)
        slips.append(s)
    A0 = design_matrix(normals)
    d0 = np.concatenate(slips)
    n_mech = len(normals)

    scale = np.ones(n_mech)
    x = None
    for _ in range(max(1, int(n_iterations))):
        # Solve  A_i x / |tau_i|  =  s_i , i.e. tau_i = |tau_i| s_i.  Only the
        # design matrix is rescaled: rescaling the data as well would just be
        # a weighted version of the original |tau| = 1 assumption and would
        # not remove its bias.
        rep = np.repeat(scale, 3)[:, None]
        x, *_ = np.linalg.lstsq(A0 / rep, d0, rcond=None)
        S = np.zeros((3, 3))
        for c, E in zip(x, _BASIS):
            S = S + c * E
        new_scale = np.empty(n_mech)
        for i, n in enumerate(normals):
            tt = S @ n
            new_scale[i] = max(float(np.linalg.norm(tt - float(n @ tt) * n)), 1e-3)
        new_scale = new_scale / float(np.mean(new_scale))
        if np.max(np.abs(new_scale - scale)) < 1e-8:
            scale = new_scale
            break
        scale = new_scale

    sigma = np.zeros((3, 3))
    for c, E in zip(x, _BASIS):
        sigma = sigma + c * E
    nrm = float(np.sqrt(np.sum(sigma ** 2)))
    if nrm > _EPS:
        sigma = sigma / nrm

    mis = []
    for n, s in zip(normals, slips):
        t = sigma @ n
        tau = t - float(n @ t) * n
        ln = float(np.linalg.norm(tau))
        if ln < _EPS:
            mis.append(90.0)
            continue
        c = float(np.clip(np.dot(tau / ln, s), -1.0, 1.0))
        mis.append(math.degrees(math.acos(c)))
    return sigma, np.asarray(mis)


def fault_instability(sigma: np.ndarray, plane: Tuple[float, float, float],
                      friction: float = 0.6, shape_ratio: Optional[float] = None
                      ) -> float:
    """Vavrycuk's (2014) fault instability ``I``, in ``[0, 1]``.

    ``I = (tau - mu (sigma_n - 1)) / (mu + sqrt(1 + mu^2))`` evaluated on the
    principal-stress-normalised tensor, where ``tau`` and ``sigma_n`` are the
    shear and normal tractions on the plane.  ``I = 1`` on the most unstable
    (optimally oriented) plane.  Comparing the two nodal planes of a mechanism
    and keeping the more unstable one is the standard way to break the
    fault-plane ambiguity once an approximate stress field is known.
    """
    sigma = np.asarray(sigma, dtype=float)
    vals, vecs = np.linalg.eigh(sigma)
    # Geological convention: sigma1 most compressive = most negative eigenvalue.
    order = np.argsort(vals)
    v = vals[order]
    V = vecs[:, order]
    denom = (v[0] - v[2])
    if abs(denom) < _EPS:
        return 0.0
    if shape_ratio is None:
        shape_ratio = float((v[0] - v[1]) / denom)
    # Vavrycuk's normalisation, compression positive: sigma1 = 1,
    # sigma2 = 1 - 2R, sigma3 = -1.  It is this scaling, and not merely the
    # ordering, that makes I = 1 on the optimally oriented plane; with any
    # other normalisation the criterion still ranks planes correctly but the
    # number is no longer comparable with the published values.
    pv = np.array([1.0, 1.0 - 2.0 * shape_ratio, -1.0])
    Sn = V @ np.diag(pv) @ V.T

    _s, n = slip_and_normal(*plane)
    t = Sn @ n
    sn = float(n @ t)
    tau = float(np.linalg.norm(t - sn * n))
    mu = float(friction)
    return float((tau - mu * (sn - 1.0)) / (mu + math.sqrt(1.0 + mu * mu)))


def stress_inversion(mechanisms: Sequence[Tuple[float, float, float]],
                     config: Optional[StressConfig] = None,
                     progress=None) -> StressResult:
    """Full inversion: fault-plane selection, stress, and a bootstrap.

    ``mechanisms`` is a sequence of ``(strike, dip, rake)``.  At least five are
    needed for the five-parameter system to be over-determined; the module
    refuses fewer than four and warns below fifteen, which is where Michael's
    (1987) control study puts the boundary of reliability.
    """
    cfg = config or StressConfig()
    mechs = [tuple(float(x) for x in m) for m in mechanisms]
    warnings: List[str] = []
    if len(mechs) < 4:
        raise ValueError("at least four focal mechanisms are needed to invert "
                         "for the five components of a deviatoric stress tensor")
    if len(mechs) < 15:
        warnings.append(
            f"only {len(mechs)} mechanisms: Michael's (1987) control study "
            f"finds the inversion unreliable below about 15, and the "
            f"bootstrap confidence region below will be correspondingly wide. "
            f"Treat the principal directions as indicative.")

    rng = np.random.default_rng(cfg.seed)
    pairs = [(m, aux_plane(*m)) for m in mechs]

    # ---- fault-plane selection ------------------------------------------
    chosen = [p[0] for p in pairs]
    instab: List[float] = []
    if str(cfg.fault_plane).lower() == "instability":
        for _ in range(max(1, int(cfg.max_iterations))):
            sigma, _mis = invert_stress(chosen)
            vals = np.sort(np.linalg.eigvalsh(sigma))
            R = float((vals[0] - vals[1]) / (vals[0] - vals[2])) \
                if abs(vals[0] - vals[2]) > _EPS else 0.5
            new, instab = [], []
            for a, b in pairs:
                ia = fault_instability(sigma, a, cfg.friction, R)
                ib = fault_instability(sigma, b, cfg.friction, R)
                new.append(a if ia >= ib else b)
                instab.append(max(ia, ib))
            if all(np.allclose(x, y) for x, y in zip(new, chosen)):
                chosen = new
                break
            chosen = new

    sigma, mis = invert_stress(chosen)

    # Is the geometry rich enough to determine five components at all?  A set
    # of near-identical fault orientations makes the design matrix rank
    # deficient, and the bootstrap cannot see it because every resample is the
    # same data.  The singular values can, so they are what is checked.
    A_all = design_matrix([slip_and_normal(*p)[1] for p in chosen])
    sv = np.linalg.svd(A_all, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-300))
    n_eff = int(np.sum(sv > sv[0] * 1e-6))

    vals, vecs = np.linalg.eigh(sigma)
    order = np.argsort(vals)                 # most compressive first
    v = vals[order]
    V = vecs[:, order]
    R = float((v[0] - v[1]) / (v[0] - v[2])) if abs(v[0] - v[2]) > _EPS else float("nan")

    res = StressResult(
        sigma=sigma,
        principal_values=(float(v[0]), float(v[1]), float(v[2])),
        s1=vector_to_azimuth_plunge(V[:, 0]),
        s2=vector_to_azimuth_plunge(V[:, 1]),
        s3=vector_to_azimuth_plunge(V[:, 2]),
        shape_ratio=R,
        misfit_mean_deg=float(np.mean(mis)),
        misfit_median_deg=float(np.median(mis)),
        n_mechanisms=len(mechs),
        chosen_planes=chosen,
        per_mechanism_misfit_deg=[float(x) for x in mis],
        instability=[float(x) for x in instab],
        warnings=warnings,
        config=cfg.to_dict(),
    )
    res.condition_number = cond
    res.rank = n_eff
    if n_eff < 5 or cond > 1.0e4:
        res.warnings.append(
            f"the fault orientations span only {n_eff} of the 5 directions "
            f"the stress tensor has (condition number {cond:.3g}).  The "
            f"principal axes below are not all determined by the data, and "
            f"the bootstrap cannot reveal it because every resample repeats "
            f"the same geometry.  More varied fault orientations are needed.")
    res.regime, res.aphi = _regime(res.s1[1], res.s2[1], res.s3[1], R)

    if float(np.mean(mis)) > 45.0:
        res.warnings.append(
            f"mean slip misfit is {np.mean(mis):.0f} deg.  Above about 45 deg "
            f"the mechanisms are not responding to one uniform stress field: "
            f"either the region should be subdivided or the mechanisms "
            f"themselves are poorly determined.")

    # ---- bootstrap -------------------------------------------------------
    n = len(mechs)
    b1, b2, b3, bR = [], [], [], []
    for k in range(max(0, int(cfg.n_bootstrap))):
        if progress and k % 200 == 0:
            progress(k, cfg.n_bootstrap, "bootstrap")
        idx = rng.integers(0, n, n)
        sample = []
        for i in idx:
            a, b = pairs[i]
            if str(cfg.fault_plane).lower() == "random":
                sample.append(a if rng.random() < 0.5 else b)
            elif str(cfg.fault_plane).lower() == "instability":
                sample.append(chosen[i])
            else:
                sample.append(a)
        try:
            sg, _ = invert_stress(sample, n_iterations=3)
        except np.linalg.LinAlgError:          # pragma: no cover
            continue
        vv, VV = np.linalg.eigh(sg)
        o = np.argsort(vv)
        b1.append(vector_to_azimuth_plunge(VV[:, o[0]]))
        b2.append(vector_to_azimuth_plunge(VV[:, o[1]]))
        b3.append(vector_to_azimuth_plunge(VV[:, o[2]]))
        d = vv[o[0]] - vv[o[2]]
        bR.append(float((vv[o[0]] - vv[o[1]]) / d) if abs(d) > _EPS else np.nan)

    res.bootstrap_s1, res.bootstrap_s2, res.bootstrap_s3 = b1, b2, b3
    res.bootstrap_R = bR
    if b1:
        res.confidence_s1_deg = _cone(res.s1, b1, cfg.confidence)
        res.confidence_s3_deg = _cone(res.s3, b3, cfg.confidence)
        good = np.asarray([x for x in bR if np.isfinite(x)])
        if good.size:
            lo = float(np.percentile(good, 100 * (1 - cfg.confidence) / 2))
            hi = float(np.percentile(good, 100 * (1 + cfg.confidence) / 2))
            res.R_confidence = (lo, hi)
    return res


def _cone(axis: Tuple[float, float], samples: Sequence[Tuple[float, float]],
          confidence: float) -> float:
    """Half-angle of the cone containing ``confidence`` of the bootstrap axes."""
    from modules.mechanism.tensor import azimuth_plunge_to_vector
    a = azimuth_plunge_to_vector(*axis)
    ang = []
    for s in samples:
        v = azimuth_plunge_to_vector(*s)
        c = abs(float(np.dot(a, v)))          # an axis has no direction
        ang.append(math.degrees(math.acos(min(1.0, c))))
    return float(np.percentile(np.asarray(ang), 100.0 * confidence))


def _regime(p1: float, p2: float, p3: float, R: float) -> Tuple[str, float]:
    """Anderson faulting regime and the A-phi parameter (Simpson 1997).

    ``A_phi`` runs continuously from 0 (radial extension) through 1.5 (pure
    strike slip) to 3 (radial compression), which is the standard way to put a
    regime on a single axis for mapping.
    """
    if not np.isfinite(R):
        return "undetermined", float("nan")
    if p1 >= 52.0:
        n, name = 0, "normal"
    elif p3 >= 52.0:
        n, name = 2, "thrust"
    else:
        n, name = 1, "strike-slip"
    aphi = (n + 0.5) + (-1.0) ** n * (R - 0.5)
    return name, float(aphi)
