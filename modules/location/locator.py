"""
================================================================================
 locator.py  --  Probabilistic and linearised hypocentre determination
================================================================================

Two complementary solvers share one forward problem:

``octtree_locate``
    Non-linear, probabilistic location by oct-tree importance sampling of the
    posterior probability density function over (x, y, z), with the origin time
    eliminated analytically at every trial point.  This is the NonLinLoc
    algorithm of Lomax et al. (2000) and Lomax & Curtis (2001); it makes no
    linearity assumption, cannot be trapped in a local minimum of the RMS
    surface, and returns the *complete* PDF -- from which the confidence
    ellipsoid, the marginal depth distribution and a realistic depth uncertainty
    all follow.

``geiger_refine``
    Classical iterative linearised inversion (Geiger 1910) with
    Levenberg-Marquardt damping and analytic partial derivatives, used to
    polish the maximum-likelihood point and to provide the linearised
    covariance, condition number and resolution diagnostics that reviewers
    expect alongside the probabilistic result.

Likelihood functions
--------------------
``EDT`` (default) -- Equal Differential Time.  The likelihood is built from
*differences* of arrival times between every pair of observations, so the
origin time never enters and a single grossly mis-picked or mis-associated
arrival cannot drag the solution:

    L(x) = [ (1/N_pair) * sum_{a<b} 1/(sqrt(2 pi) s_ab)
             * exp( -( (t_a - t_b) - (T_a(x) - T_b(x)) )^2 / (2 s_ab^2) ) ]^N

    s_ab^2 = sigma_a^2 + sigma_b^2 + sigma_model^2

The outer power N (the number of observations) restores the sharpness that the
averaging removes and makes the width of the PDF behave like a conventional
N-observation likelihood (Font et al. 2004; Lomax 2005).

``L2`` (Gaussian) -- the conventional least-squares likelihood

    L(x) = exp( -0.5 * sum_i ( (t_i - theta(x) - T_i(x)) / sigma_i )^2 )

with the origin time theta(x) eliminated by its weighted mean.  Faster, and
appropriate when the picks are known to be clean.

References
----------
Geiger, L. (1910). Herdbestimmung bei Erdbeben aus den Ankunftszeiten.
    Nachr. Ges. Wiss. Goettingen 4, 331-349.
Lomax, A., Virieux, J., Volant, P., Berge-Thierry, C. (2000). Probabilistic
    earthquake location in 3D and layered models. In: Advances in Seismic Event
    Location, Kluwer, 101-134.
Lomax, A. & Curtis, A. (2001). Fast, probabilistic earthquake location in 3D
    models using oct-tree importance sampling. Geophys. Res. Abstr. 3, 955.
Font, Y., Kao, H., Lallemand, S., Liu, C.-S., Chiao, L.-Y. (2004). Hypocentre
    determination offshore of eastern Taiwan using the Maximum Intersection
    method. GJI 158, 655-675.
Tarantola, A. & Valette, B. (1982). Inverse problems = quest for information.
    J. Geophys. 50, 159-170.
Wilcock, W.S.D. & Toomey, D.R. (1991). Estimating hypocentral uncertainties.
"""

from __future__ import annotations

import heapq
import math
import time as _time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .datamodel import Event, Origin, Pick, Station, StationResidual
from .geodesy import FlatEarth, azimuthal_gap, geodetic_distance_az
from .traveltime import TravelTimeEngine, canonical_phase

try:
    from obspy import UTCDateTime
except Exception:  # pragma: no cover
    UTCDateTime = None  # type: ignore

__all__ = [
    "LocatorConfig",
    "LocationProblem",
    "octtree_locate",
    "geiger_refine",
    "locate_event",
    "chi2_quantile",
    "sp_distance_curve",
    "preliminary_epicentre",
]


# --------------------------------------------------------------------------
#  chi-square quantiles (scipy when available, tabulated fallback)
# --------------------------------------------------------------------------
_CHI2_TABLE = {
    (1, 0.68): 0.98921, (1, 0.90): 2.70554, (1, 0.95): 3.84146, (1, 0.99): 6.63490,
    (2, 0.68): 2.27887, (2, 0.90): 4.60517, (2, 0.95): 5.99146, (2, 0.99): 9.21034,
    (3, 0.68): 3.50592, (3, 0.90): 6.25139, (3, 0.95): 7.81473, (3, 0.99): 11.34487,
    (4, 0.68): 4.71947, (4, 0.90): 7.77944, (4, 0.95): 9.48773, (4, 0.99): 13.27670,
}


def _chi2_cdf(x: float, dof: int) -> float:
    """P(chi2_dof <= x); scipy when present, series expansion otherwise."""
    try:
        from scipy.stats import chi2 as _c
        return float(_c.cdf(x, dof))
    except Exception:
        pass
    # regularised lower incomplete gamma P(k/2, x/2) by its series
    k, y = dof / 2.0, x / 2.0
    if y <= 0:
        return 0.0
    term = 1.0 / k
    total = term
    for n in range(1, 400):
        term *= y / (k + n)
        total += term
        if term < 1e-14 * total:
            break
    return float(min(1.0, total * math.exp(-y + k * math.log(y) - math.lgamma(k))))


def _truncation_factor(dof: int, c: float) -> float:
    """E[x x' ; chi2 <= c] / Sigma  =  P(chi2_{p+2} <= c) / P(chi2_p <= c)."""
    num = _chi2_cdf(c, dof + 2)
    den = _chi2_cdf(c, dof)
    f = num / den if den > 0 else 1.0
    return float(np.clip(f, 0.2, 1.0))


def chi2_quantile(dof: int, level: float = 0.68) -> float:
    """Chi-square quantile used to scale covariance ellipsoids."""
    try:
        from scipy.stats import chi2

        return float(chi2.ppf(level, dof))
    except Exception:
        key = (int(dof), round(float(level), 2))
        if key in _CHI2_TABLE:
            return _CHI2_TABLE[key]
        return _CHI2_TABLE[(int(dof), 0.68)]


# ==========================================================================
#  Configuration
# ==========================================================================
@dataclass
class LocatorConfig:
    """Everything that controls a location run, in one serialisable object."""

    # --- likelihood ------------------------------------------------------
    likelihood: str = "EDT"          # 'EDT' | 'L2' | 'Huber'
    #: Velocity-model error added in quadrature to every pick uncertainty (s).
    #: This is what stops a 0.02 s pick error from claiming 200 m depth
    #: resolution that a 1-D model cannot deliver.
    sigma_model_s: float = 0.15
    #: Optional distance-proportional model error (s per 100 km).
    sigma_model_per_100km_s: float = 0.05

    # --- search volume ---------------------------------------------------
    #: Half-width of the horizontal search box (km) about the initial estimate.
    search_half_width_km: float = 120.0
    #: Shallow limit of the search volume (km below the datum).  Kept at or
    #: below the free surface: a negative floor lets the oct-tree place the
    #: source in the air, which is never the right answer and which the TauP
    #: back-end cannot model at all.  When the data genuinely prefer something
    #: shallower than this the solution is reported as pinned at the limit,
    #: which is information -- usually that the picks or the velocity model,
    #: not the depth, need attention.
    depth_min_km: float = 1.0
    depth_max_km: float = 50.0
    #: Fix the depth (km) instead of solving for it.
    fixed_depth_km: Optional[float] = None
    #: Centre and size the search box on the S-P preliminary epicentre rather
    #: than on the centroid of the network.  An event well outside the network
    #: is otherwise never sampled, which is the commonest cause of a location
    #: that lands hundreds of kilometres away with a residual of tens of
    #: seconds.  Set False to honour ``search_half_width_km`` exactly.
    auto_search_volume: bool = True

    # --- oct-tree --------------------------------------------------------
    init_cells: Tuple[int, int, int] = (12, 12, 8)
    max_evaluations: int = 30000
    batch_size: int = 128
    #: Stop early when the highest-probability cell is smaller than this (km).
    min_cell_size_km: float = 0.05

    # --- refinement ------------------------------------------------------
    refine_geiger: bool = True
    geiger_max_iter: int = 40
    geiger_damping: float = 1.0
    #: Robust re-weighting of residuals during the Geiger step.
    robust: str = "huber"            # 'none' | 'huber' | 'tukey'
    robust_k: float = 1.5

    # --- data selection --------------------------------------------------
    min_picks: int = 4
    #: Drop picks whose residual exceeds this many times the residual scatter.
    outlier_reject_sigma: float = 0.0    # 0 disables automatic rejection
    use_s_picks: bool = True
    #: Epicentral distance limit (km) from the trial epicentre; 0 uses all
    #: stations.  Limits Pg/Sg picked in place of Pn/Sn beyond the crossover.
    max_distance_km: float = 0.0

    # --- reporting -------------------------------------------------------
    confidence_level: float = 0.68
    compute_depth_profile: bool = True
    random_seed: int = 12345

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["init_cells"] = list(self.init_cells)
        return d


# ==========================================================================
#  Forward problem
# ==========================================================================
class LocationProblem:
    """Assembles picks + stations + travel-time engine into a vectorised
    forward problem and a log-likelihood."""

    def __init__(
        self,
        picks: Sequence[Pick],
        stations: Dict[str, Station],
        engine: TravelTimeEngine,
        config: Optional[LocatorConfig] = None,
        reference_time=None,
    ):
        self.cfg = config or LocatorConfig()
        self.engine = engine
        self.stations = stations

        used: List[Pick] = []
        for p in picks:
            if not p.is_usable():
                continue
            if (not self.cfg.use_s_picks) and p.phase_type == "S":
                continue
            sta = stations.get(p.station) or stations.get(f"{p.network}.{p.station}")
            if sta is None or not sta.has_coordinates() or not sta.use:
                continue
            if p.time is None:
                continue
            used.append(p)

        if len(used) < 2:
            raise ValueError(
                f"only {len(used)} usable picks with known station coordinates "
                "-- a location needs at least 4"
            )

        self.picks = used
        self.n = len(used)

        # reference epoch: the earliest pick, so all arithmetic is in seconds
        t0 = min(float(p.time.timestamp) for p in used)
        self.reference_time = (
            UTCDateTime(reference_time) if reference_time is not None else UTCDateTime(t0)
        )
        self.t_obs = np.array(
            [float(p.time.timestamp) - float(self.reference_time.timestamp) for p in used]
        )

        self.sta_objs = [stations.get(p.station) or stations.get(f"{p.network}.{p.station}")
                         for p in used]
        self.sta_lat = np.array([s.latitude for s in self.sta_objs])
        self.sta_lon = np.array([s.longitude for s in self.sta_objs])
        self.sta_elev = np.array([s.elevation_m - s.burial_m for s in self.sta_objs])
        self.phase_type = np.array([p.phase_type for p in used])
        self.phase_label = np.array([p.phase for p in used])
        self.sigma_pick = np.array([p.sigma() for p in used])

        # unique (station, phase-type, elevation) groups so the engine is called
        # once per group rather than once per pick
        self._groups: Dict[Tuple[str, str, float], List[int]] = {}
        for i, p in enumerate(used):
            key = (p.station, self.phase_type[i], round(float(self.sta_elev[i]), 3))
            self._groups.setdefault(key, []).append(i)

        # local Cartesian frame centred on the network
        self.origin_lat = float(np.mean(self.sta_lat))
        self.origin_lon = float(np.mean(self.sta_lon))
        self.frame = FlatEarth(self.origin_lat, self.origin_lon)
        self.sta_x, self.sta_y = self.frame.forward(self.sta_lat, self.sta_lon)

        # station-term corrections
        self.static_corr = np.array(
            [float((s.corrections_s or {}).get(self.phase_type[i], 0.0))
             for i, s in enumerate(self.sta_objs)]
        )

        # pair bookkeeping for EDT
        ia, ib = np.triu_indices(self.n, k=1)
        self.pair_a, self.pair_b = ia, ib

        # cached per-call arrays
        self._cache_key = None
        self._cache_T = None

    # ------------------------------------------------------------------ #
    def sigma_total(self, distance_km: Optional[np.ndarray] = None) -> np.ndarray:
        """Pick uncertainty combined with the velocity-model error."""
        s2 = self.sigma_pick ** 2 + self.cfg.sigma_model_s ** 2
        if distance_km is not None and self.cfg.sigma_model_per_100km_s:
            s2 = s2 + (self.cfg.sigma_model_per_100km_s * np.asarray(distance_km) / 100.0) ** 2
        return np.sqrt(s2)

    # ------------------------------------------------------------------ #
    def predict(self, lat, lon, depth_km, with_derivatives: bool = False):
        """Predicted travel times for ``m`` trial hypocentres.

        Returns ``T`` with shape ``(m, n_picks)``; when ``with_derivatives`` is
        set also returns the partial-derivative arrays and the geometry.
        """
        lat = np.atleast_1d(np.asarray(lat, dtype=float))
        lon = np.atleast_1d(np.asarray(lon, dtype=float))
        dep = np.atleast_1d(np.asarray(depth_km, dtype=float))
        lat, lon, dep = np.broadcast_arrays(lat, lon, dep)
        m = lat.size
        lat = lat.reshape(-1)
        lon = lon.reshape(-1)
        dep = dep.reshape(-1)

        T = np.full((m, self.n), np.nan)
        if with_derivatives:
            dX = np.zeros((m, self.n))
            dY = np.zeros((m, self.n))
            dZ = np.zeros((m, self.n))
            AZ = np.zeros((m, self.n))
            DIST = np.zeros((m, self.n))
            TOFF = np.zeros((m, self.n))
            BR = np.empty((m, self.n), dtype=object)

        for (sta_code, ph, elev), idx in self._groups.items():
            j0 = idx[0]
            label = self.phase_label[j0]
            arr = self.engine.compute(
                ph, lat, lon, dep,
                float(self.sta_lat[j0]), float(self.sta_lon[j0]), float(elev),
                phase_hint=str(label), station_code=sta_code,
            )
            t = np.asarray(arr.time, dtype=float).reshape(-1)
            for j in idx:
                T[:, j] = t + self.static_corr[j]
                if with_derivatives:
                    dX[:, j] = np.asarray(arr.dtdx, dtype=float).reshape(-1)
                    dY[:, j] = np.asarray(arr.dtdy, dtype=float).reshape(-1)
                    dZ[:, j] = np.asarray(arr.dtdz, dtype=float).reshape(-1)
                    AZ[:, j] = np.asarray(arr.azimuth_deg, dtype=float).reshape(-1)
                    DIST[:, j] = np.asarray(arr.distance_km, dtype=float).reshape(-1)
                    TOFF[:, j] = np.asarray(arr.takeoff_deg, dtype=float).reshape(-1)
                    if arr.phase_name is not None:
                        BR[:, j] = np.asarray(arr.phase_name, dtype=object).reshape(-1)
                    else:
                        BR[:, j] = ph

        if with_derivatives:
            return T, dict(dtdx=dX, dtdy=dY, dtdz=dZ, azimuth=AZ, distance=DIST,
                           takeoff=TOFF, branch=BR)
        return T

    # ------------------------------------------------------------------ #
    def log_likelihood(self, T: np.ndarray, distance: Optional[np.ndarray] = None):
        """Log-likelihood and origin time for each row of ``T``.

        Returns ``(loglik, origin_time, pick_weight)`` where ``pick_weight`` is
        the EDT-derived relative weight of each observation (uniform for the
        Gaussian likelihood), used both for the origin-time estimate and for
        outlier diagnostics.
        """
        T = np.atleast_2d(T)
        m, n = T.shape
        good = np.isfinite(T)
        #: Trial points at which the forward problem is undefined for too many
        #: phases are not "well fitting", they are unusable.  Counting them is
        #: what stops an all-NaN point from being scored as a perfect fit.
        n_good = np.sum(good, axis=1)
        need = max(3, min(n, int(getattr(self.cfg, "min_picks", 4) or 4)))
        sig = self.sigma_total(None)
        if distance is not None and self.cfg.sigma_model_per_100km_s:
            sig2 = (self.sigma_pick ** 2 + self.cfg.sigma_model_s ** 2)[None, :] + (
                self.cfg.sigma_model_per_100km_s * np.asarray(distance) / 100.0
            ) ** 2
            sig_m = np.sqrt(sig2)
        else:
            sig_m = np.broadcast_to(sig[None, :], (m, n))

        tobs = self.t_obs[None, :]

        if self.cfg.likelihood.upper() == "L2":
            w = np.where(good, 1.0 / sig_m ** 2, 0.0)
            wsum = np.sum(w, axis=1)
            theta = np.sum(w * (tobs - np.where(good, T, 0.0)), axis=1) / np.maximum(wsum, 1e-30)
            r = tobs - theta[:, None] - T
            r = np.where(good, r, 0.0)
            ll = -0.5 * np.sum(w * r ** 2, axis=1)
            # A point where some travel times are undefined explains fewer
            # observations, so its chi-square is smaller through nothing but
            # missing data.  Uncorrected, that makes the least computable point
            # in the volume the most likely one -- with every time undefined
            # the sum is empty and the log-likelihood is exactly 0, the
            # attainable maximum.  Rescaling to the full pick count removes the
            # reward (and is a no-op when every phase is defined, which is the
            # ordinary case); points with too few usable phases are rejected.
            ll = ll * (n / np.maximum(n_good, 1))
            ll = np.where(n_good >= need, ll, -np.inf)
            pw = np.where(good, 1.0 / sig_m ** 2, 0.0)
            pw = pw / np.maximum(np.sum(pw, axis=1, keepdims=True), 1e-30)
            return ll, theta, pw

        if self.cfg.likelihood.upper() == "HUBER":
            # Huber M-estimate: quadratic within k sigma, linear beyond.
            # Origin time by iteratively reweighted means.
            k = float(getattr(self.cfg, "robust_k", 1.5) or 1.5)
            Tg = np.where(good, T, 0.0)
            w0 = np.where(good, 1.0 / sig_m ** 2, 0.0)
            theta = np.sum(w0 * (tobs - Tg), axis=1) / np.maximum(np.sum(w0, axis=1), 1e-30)
            sm = np.where(good, sig_m, 1.0)
            for _ in range(8):
                z = (tobs - theta[:, None] - Tg) / sm
                hw = np.where(good, np.minimum(1.0, k / np.maximum(np.abs(z), 1e-12)), 0.0)
                w = hw * w0
                theta = np.sum(w * (tobs - Tg), axis=1) / np.maximum(np.sum(w, axis=1), 1e-30)
            z = np.where(good, (tobs - theta[:, None] - Tg) / sm, 0.0)
            az = np.abs(z)
            rho = np.where(az <= k, 0.5 * z ** 2, k * az - 0.5 * k * k)
            ll = -np.sum(rho, axis=1)
            ll = ll * (n / np.maximum(n_good, 1))
            ll = np.where(n_good >= need, ll, -np.inf)
            hw = np.where(good, np.minimum(1.0, k / np.maximum(az, 1e-12)), 0.0)
            pw = hw * w0
            pw = pw / np.maximum(np.sum(pw, axis=1, keepdims=True), 1e-30)
            return ll, theta, pw

        # ---------------- EDT ----------------
        # Every pick pair is used, as before, but the trial points are taken in
        # blocks: the arrays are (points x pairs), and with a few hundred
        # stations the pairs number ~10^5, so a single block of ~10^3 points
        # needed several GB and left the machine swapping.  The per-pick weight
        # is a sparse product with the pair-incidence matrix (np.add.at was
        # the slowest step).
        ia, ib = self.pair_a, self.pair_b
        npairs = ia.size
        inc = getattr(self, "_pair_incidence", None)
        if inc is None or inc.shape != (npairs, n):
            from scipy import sparse
            rows = np.concatenate([np.arange(npairs), np.arange(npairs)])
            cols = np.concatenate([ia, ib])
            inc = sparse.csr_matrix((np.ones(2 * npairs), (rows, cols)), shape=(npairs, n))
            self._pair_incidence = inc
        dt_obs = tobs[:, ia] - tobs[:, ib]
        n_used = np.maximum(np.sum(good, axis=1), 1)
        ll = np.empty(m)
        pw = np.zeros((m, n))
        block = max(1, int(4_000_000 // max(npairs, 1)))
        c0 = math.sqrt(2 * math.pi)
        for a in range(0, m, block):
            b = min(m, a + block)
            Tb, gb, sb = T[a:b], good[a:b], sig_m[a:b]
            dt_cal = Tb[:, ia] - Tb[:, ib]
            s_ab = np.sqrt(sb[:, ia] ** 2 + sb[:, ib] ** 2)
            ok = gb[:, ia] & gb[:, ib]
            z = (dt_obs - dt_cal) / s_ab
            prob = np.where(ok, np.exp(-0.5 * z ** 2) / (c0 * s_ab), 0.0)
            npair = np.maximum(np.sum(ok, axis=1), 1)
            mean_prob = np.sum(prob, axis=1) / npair
            ll[a:b] = n_used[a:b] * np.log(np.maximum(mean_prob, 1e-300))
            # per-pick weight: how much each observation contributes to the pair sum
            pw[a:b] = np.asarray(inc.T.dot(prob.T)).T
        ll = np.where(n_good >= need, ll, -np.inf)
        pw = np.where(good, pw, 0.0)
        pw = pw / np.maximum(np.sum(pw, axis=1, keepdims=True), 1e-30)

        theta = np.sum(pw * (tobs - np.where(good, T, 0.0)), axis=1)
        return ll, theta, pw

    # ------------------------------------------------------------------ #
    def evaluate(self, lat, lon, depth):
        """Convenience: predicted times, log-likelihood, origin time."""
        T = self.predict(lat, lon, depth)
        ll, theta, pw = self.log_likelihood(T)
        return T, ll, theta, pw


# ==========================================================================
#  Oct-tree importance sampling
# ==========================================================================
@dataclass
class _Cell:
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float
    loglik: float = -np.inf
    active: bool = True

    @property
    def volume(self) -> float:
        return self.dx * self.dy * self.dz


def octtree_locate(
    problem: LocationProblem,
    config: Optional[LocatorConfig] = None,
    centre: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, Any]:
    """Sample the posterior PDF over hypocentre space by oct-tree refinement.

    Returns a dictionary containing the sampled cells (centres, volumes,
    log-likelihoods), the maximum-likelihood point, the probabilistic
    (expectation) point and the posterior covariance.
    """
    cfg = config or problem.cfg
    rng = np.random.default_rng(cfg.random_seed)

    # ---------------- search volume ----------------
    if centre is None:
        cx, cy = float(np.mean(problem.sta_x)), float(np.mean(problem.sta_y))
    else:
        cx, cy, _cz = centre
    hw = float(cfg.search_half_width_km)
    x0, x1 = cx - hw, cx + hw
    y0, y1 = cy - hw, cy + hw
    if cfg.fixed_depth_km is not None:
        z0 = z1 = float(cfg.fixed_depth_km)
    else:
        z0, z1 = float(cfg.depth_min_km), float(cfg.depth_max_km)

    nx, ny, nz = cfg.init_cells
    if cfg.fixed_depth_km is not None:
        nz = 1

    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    dz = (z1 - z0) / nz if nz > 0 and z1 > z0 else 1.0

    cells: List[_Cell] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cells.append(
                    _Cell(x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy,
                          z0 + (k + 0.5) * dz if z1 > z0 else z0,
                          dx, dy, dz if z1 > z0 else 0.0)
                )

    def evaluate(cell_list: List[_Cell]) -> None:
        xs = np.array([c.x for c in cell_list])
        ys = np.array([c.y for c in cell_list])
        zs = np.array([c.z for c in cell_list])
        lat, lon = problem.frame.inverse(xs, ys)
        T = problem.predict(lat, lon, zs)
        ll, theta, _pw = problem.log_likelihood(T)
        for c, v in zip(cell_list, ll):
            c.loglik = float(v)

    t_start = _time.time()
    evaluate(cells)
    n_eval = len(cells)

    # priority queue on log(prob * volume)
    heap: List[Tuple[float, int, int]] = []
    counter = 0
    for idx, c in enumerate(cells):
        vol = max(c.volume, 1e-12) if c.dz > 0 else max(c.dx * c.dy, 1e-12)
        heapq.heappush(heap, (-(c.loglik + math.log(vol)), counter, idx))
        counter += 1

    while n_eval < cfg.max_evaluations and heap:
        batch: List[int] = []
        while heap and len(batch) < cfg.batch_size:
            _val, _cnt, idx = heapq.heappop(heap)
            if cells[idx].active:
                batch.append(idx)
        if not batch:
            break

        children: List[_Cell] = []
        for idx in batch:
            c = cells[idx]
            if max(c.dx, c.dy, c.dz) <= cfg.min_cell_size_km:
                continue
            c.active = False
            hdx, hdy = c.dx / 2.0, c.dy / 2.0
            hdz = c.dz / 2.0
            if c.dz <= 0:
                zs_list = [(c.z, 0.0)]
            else:
                zs_list = [(c.z - hdz / 2.0, hdz), (c.z + hdz / 2.0, hdz)]
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for zc, zh in zs_list:
                        children.append(
                            _Cell(c.x + sx * hdx / 2.0, c.y + sy * hdy / 2.0, zc,
                                  hdx, hdy, zh)
                        )
        if not children:
            break

        evaluate(children)
        n_eval += len(children)
        base = len(cells)
        cells.extend(children)
        for off, c in enumerate(children):
            vol = max(c.dx * c.dy * (c.dz if c.dz > 0 else 1.0), 1e-12)
            heapq.heappush(heap, (-(c.loglik + math.log(vol)), counter, base + off))
            counter += 1

    # ---------------- posterior statistics ----------------
    leaves = [c for c in cells if c.active and np.isfinite(c.loglik)]
    if not leaves:
        raise RuntimeError("oct-tree search produced no valid cells")

    ll = np.array([c.loglik for c in leaves])
    vol = np.array([max(c.dx * c.dy * (c.dz if c.dz > 0 else 1.0), 1e-12) for c in leaves])
    X = np.array([[c.x, c.y, c.z] for c in leaves])

    ll_max = float(np.max(ll))
    w = np.exp(np.clip(ll - ll_max, -700, 0)) * vol
    wsum = float(np.sum(w))
    w = w / wsum if wsum > 0 else np.full_like(w, 1.0 / w.size)

    def moments(weights, mask=None):
        ww = weights if mask is None else np.where(mask, weights, 0.0)
        s = float(np.sum(ww))
        if s <= 0:
            ww, s = weights, float(np.sum(weights))
        ww = ww / s
        mu = np.sum(ww[:, None] * X, axis=0)
        dv = X - mu[None, :]
        return mu, (ww[:, None, None] * (dv[:, :, None] * dv[:, None, :])).sum(axis=0)

    expectation_full, cov_full = moments(w)

    # ------------------------------------------------------------------ #
    # Box-independent confidence region.
    #
    # Integrating the posterior over the whole search box makes the covariance
    # depend on how wide the box was drawn: cells far from the peak are never
    # subdivided, so they keep an enormous volume, and the EDT likelihood --
    # deliberately heavy-tailed, so that one bad pick cannot dominate -- leaves
    # them enough probability to matter.  Doubling the box then doubles the
    # reported error, which is an artefact of the search, not a property of the
    # data.
    #
    # The moments are therefore accumulated only inside the 99 % confidence
    # contour, ln L >= ln L_max - chi2(dof, 0.99)/2, and corrected for the
    # truncation.  For a multivariate normal in p dimensions,
    #     E[x x' ; chi2 <= c] = Sigma * P(chi2_{p+2} <= c) / P(chi2_p <= c),
    # so dividing by that ratio recovers the untruncated covariance exactly in
    # the Gaussian limit while remaining insensitive to the tails.
    # ------------------------------------------------------------------ #
    dof = 2 if (z1 <= z0) else 3
    c99 = chi2_quantile(dof, 0.99)
    inside = ll >= (ll_max - 0.5 * c99)
    expectation, cov = moments(w, inside)
    cov = cov / _truncation_factor(dof, c99)

    i_ml = int(np.argmax(ll))
    ml = X[i_ml]

    return {
        "cells_xyz": X,
        "cell_weight": w,
        "cell_loglik": ll,
        "cell_volume": vol,
        "cell_size": np.array([[c.dx, c.dy, c.dz] for c in leaves]),
        "ml_xyz": ml,
        "ml_loglik": ll_max,
        "expectation_xyz": expectation,
        "covariance_xyz": cov,
        "expectation_full_xyz": expectation_full,
        "covariance_full_xyz": cov_full,
        "n_confidence_cells": int(np.sum(inside)),
        "n_evaluations": n_eval,
        "elapsed_s": _time.time() - t_start,
        "search_box": (x0, x1, y0, y1, z0, z1),
    }


# ==========================================================================
#  Linearised (Geiger) refinement
# ==========================================================================
def _robust_weights(r: np.ndarray, sigma: np.ndarray, kind: str, k: float) -> np.ndarray:
    """Huber / Tukey re-descending weights on the standardised residual."""
    if kind in (None, "", "none"):
        return np.ones_like(r)
    u = np.abs(r / np.maximum(sigma, 1e-9))
    if kind == "huber":
        return np.where(u <= k, 1.0, k / np.maximum(u, 1e-9))
    if kind == "tukey":
        c = max(k, 1e-6) * 2.9846
        w = (1.0 - (u / c) ** 2) ** 2
        return np.where(u <= c, w, 0.0)
    return np.ones_like(r)


def geiger_refine(
    problem: LocationProblem,
    x0_km: float,
    y0_km: float,
    z0_km: float,
    config: Optional[LocatorConfig] = None,
) -> Dict[str, Any]:
    """Damped least-squares refinement of the hypocentre and origin time.

    The system solved at each step is

        [ dT/dx  dT/dy  dT/dz  1 ] . [dx dy dz dtheta]^T = r

    weighted by 1/sigma_i and damped in the Levenberg-Marquardt sense.  Depth
    is held fixed when ``config.fixed_depth_km`` is set, in which case the
    third column is removed rather than merely penalised.
    """
    cfg = config or problem.cfg
    fix_depth = cfg.fixed_depth_km is not None
    x, y, z = float(x0_km), float(y0_km), float(z0_km if not fix_depth else cfg.fixed_depth_km)
    lam = float(cfg.geiger_damping)

    n = problem.n
    history: List[Dict[str, float]] = []
    theta = 0.0
    W = np.ones(n)
    prev_cost = np.inf
    G = np.zeros((n, 4))
    r = np.zeros(n)
    sig = problem.sigma_total()
    #: Minimum number of phases whose travel time must be computable before a
    #: trial hypocentre is treated as evaluated at all.  Without it, a point at
    #: which the engine returns NaN for everything produces an empty weighted
    #: sum, a cost of exactly zero, and is accepted as the best point yet.
    need = max(3, min(n, int(getattr(cfg, "min_picks", 4) or 4)))
    last_valid_xyz: Optional[Tuple[float, float, float]] = None

    for it in range(cfg.geiger_max_iter):
        lat, lon = problem.frame.inverse(np.array([x]), np.array([y]))
        T, der = problem.predict(lat, lon, np.array([z]), with_derivatives=True)
        T = T[0]
        good = np.isfinite(T)
        point_ok = int(np.sum(good)) >= need
        if point_ok:
            last_valid_xyz = (x, y, z)
        sig = problem.sigma_total(der["distance"][0])
        wobs = np.where(good, 1.0 / sig ** 2, 0.0)

        theta = float(np.sum(wobs * W * (problem.t_obs - np.where(good, T, 0.0)))
                      / max(np.sum(wobs * W), 1e-30))
        r = np.where(good, problem.t_obs - theta - T, 0.0)

        if cfg.robust != "none":
            W = _robust_weights(r, sig, cfg.robust, cfg.robust_k)
        w = wobs * W

        G[:, 0] = der["dtdx"][0]
        G[:, 1] = der["dtdy"][0]
        G[:, 2] = der["dtdz"][0]
        G[:, 3] = 1.0
        cols = [0, 1, 2, 3] if not fix_depth else [0, 1, 3]
        Gs = G[:, cols]

        sw = np.sqrt(np.maximum(w, 0.0))[:, None]
        A = Gs * sw
        b = r * np.sqrt(np.maximum(w, 0.0))

        AtA = A.T @ A
        Atb = A.T @ b
        cost = float(np.sum(w * r ** 2)) if point_ok else float("inf")
        if not np.isfinite(AtA).all() or not np.isfinite(Atb).all():
            cost = float("inf")
            AtA = np.nan_to_num(AtA, nan=0.0, posinf=0.0, neginf=0.0)
            Atb = np.nan_to_num(Atb, nan=0.0, posinf=0.0, neginf=0.0)

        # Levenberg-Marquardt damping scaled by the diagonal
        diag = np.diag(np.maximum(np.diag(AtA), 1e-12))
        try:
            step = np.linalg.solve(AtA + lam * diag, Atb)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(AtA + lam * diag, Atb, rcond=None)[0]

        # limit the step so the linearisation stays valid
        max_step = 25.0
        nrm = np.linalg.norm(step[:2 if fix_depth else 3])
        if nrm > max_step:
            step = step * (max_step / nrm)

        if fix_depth:
            dxs, dys, dth = step
            dzs = 0.0
        else:
            dxs, dys, dzs, dth = step

        x_new, y_new, z_new = x + dxs, y + dys, z + dzs
        z_new = float(np.clip(z_new, cfg.depth_min_km, cfg.depth_max_km))

        history.append({"iteration": it, "cost": cost, "rms": float(
            np.sqrt(np.sum(w * r ** 2) / max(np.sum(w), 1e-30))), "lambda": lam,
            "x": x, "y": y, "z": z})

        if cost < prev_cost:
            lam = max(lam * 0.4, 1e-6)
            x, y, z = x_new, y_new, z_new
            improvement = prev_cost - cost
            prev_cost = cost
        else:
            lam = min(lam * 4.0, 1e6)
            improvement = np.inf

        if abs(dxs) < 1e-4 and abs(dys) < 1e-4 and abs(dzs) < 1e-4 and abs(dth) < 1e-5:
            break

    # ---- final evaluation and covariance -------------------------------
    # Never return a point the forward problem could not be evaluated at: fall
    # back to the last hypocentre that was computable, which in the worst case
    # is the oct-tree maximum this refinement started from.
    lat, lon = problem.frame.inverse(np.array([x]), np.array([y]))
    T_chk = np.asarray(problem.predict(lat, lon, np.array([z])))[0]
    if int(np.sum(np.isfinite(T_chk))) < need and last_valid_xyz is not None:
        x, y, z = last_valid_xyz
        lat, lon = problem.frame.inverse(np.array([x]), np.array([y]))

    T, der = problem.predict(lat, lon, np.array([z]), with_derivatives=True)
    T = T[0]
    good = np.isfinite(T)
    sig = problem.sigma_total(der["distance"][0])
    wobs = np.where(good, 1.0 / sig ** 2, 0.0)
    theta = float(np.sum(wobs * (problem.t_obs - np.where(good, T, 0.0)))
                  / max(np.sum(wobs), 1e-30))
    r = np.where(good, problem.t_obs - theta - T, 0.0)

    G[:, 0] = der["dtdx"][0]
    G[:, 1] = der["dtdy"][0]
    G[:, 2] = der["dtdz"][0]
    G[:, 3] = 1.0
    cols = [0, 1, 2, 3] if not fix_depth else [0, 1, 3]
    A = G[:, cols] * np.sqrt(wobs)[:, None]
    AtA = A.T @ A

    n_used = int(np.sum(good))
    dof = max(n_used - len(cols), 1)
    chi2_red = float(np.sum(wobs * r ** 2) / dof)

    try:
        cov_full = np.linalg.inv(AtA)
        cond = float(np.linalg.cond(AtA))
    except np.linalg.LinAlgError:
        cov_full = np.full((len(cols), len(cols)), np.nan)
        cond = np.inf

    cov4 = np.full((4, 4), np.nan)
    for a, ca in enumerate(cols):
        for b, cb in enumerate(cols):
            cov4[ca, cb] = cov_full[a, b]

    rms = float(np.sqrt(np.mean(r[good] ** 2))) if n_used else float("nan")
    wrms = float(np.sqrt(np.sum(wobs * r ** 2) / max(np.sum(wobs), 1e-30)))

    return {
        "x": x, "y": y, "z": z, "theta": theta,
        "residuals": r, "good": good, "sigma": sig,
        "covariance": cov4,
        "chi2_reduced": chi2_red,
        "condition_number": cond,
        "rms": rms, "weighted_rms": wrms,
        "n_used": n_used,
        "iterations": len(history),
        "history": history,
        "derivatives": der,
        "travel_times": T,
    }


# ==========================================================================
#  Uncertainty description
# ==========================================================================
def covariance_to_ellipsoid(cov: np.ndarray, level: float = 0.68):
    """Confidence ellipsoid from a 3x3 covariance matrix.

    Returns (semi_axes_km, eigenvectors, erh_km, erz_km, ellipse_major,
    ellipse_minor, ellipse_azimuth_deg).  The 3-D ellipsoid is scaled by the
    chi-square quantile with 3 degrees of freedom and the horizontal ellipse
    with 2.  ERH and ERZ are one-sigma standard errors, the HYPOINVERSE
    convention, so they can be compared directly with published catalogues.
    """
    cov = np.asarray(cov, dtype=float)[:3, :3]
    if not np.all(np.isfinite(cov)):
        nan3 = (float("nan"),) * 3
        return nan3, np.full((3, 3), np.nan), float("nan"), float("nan"), \
            float("nan"), float("nan"), float("nan")

    cov_sym = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov_sym)
    evals = np.maximum(evals, 0.0)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    k3 = math.sqrt(chi2_quantile(3, level))
    semi = tuple(float(k3 * math.sqrt(v)) for v in evals)

    # horizontal ellipse
    ch = cov_sym[:2, :2]
    hv, hvec = np.linalg.eigh(0.5 * (ch + ch.T))
    hv = np.maximum(hv, 0.0)
    o = np.argsort(hv)[::-1]
    hv, hvec = hv[o], hvec[:, o]
    k2 = math.sqrt(chi2_quantile(2, level))
    major = float(k2 * math.sqrt(hv[0]))
    minor = float(k2 * math.sqrt(hv[1]))
    # eigenvector components are (east, north); azimuth measured from north
    az = float((math.degrees(math.atan2(hvec[0, 0], hvec[1, 0]))) % 180.0)

    # ERH and ERZ are ONE-SIGMA values, as HYPOINVERSE defines them (largest
    # principal horizontal standard error; vertical standard error) and as
    # QuakeML's horizontal_uncertainty expects.  The quality grades in
    # hypoinverse_quality() are calibrated on these.  The scaled ellipse is
    # returned in ``major``/``minor`` for plotting.
    erh = float(math.sqrt(hv[0]))
    erz = float(math.sqrt(max(cov_sym[2, 2], 0.0)))
    return semi, evecs, erh, erz, major, minor, az


def hypoinverse_quality(
    rms: float, erh: float, erz: float, gap: float, n_used: int, dmin: float, depth: float
) -> str:
    """HYPOINVERSE-style A-D quality code.

    ``QS`` grades the statistical fit, ``QD`` the data distribution, and the
    reported quality is the average of the two (rounded towards the poorer
    grade), exactly as in Klein (2002), HYPOINVERSE-2000, USGS OFR 02-171.
    """
    def grade_s():
        if rms < 0.15 and erh <= 1.0 and erz <= 2.0:
            return 0
        if rms < 0.30 and erh <= 2.5 and erz <= 5.0:
            return 1
        if rms < 0.50 and erh <= 5.0:
            return 2
        return 3

    def grade_d():
        near = max(depth, 5.0)
        if n_used >= 6 and gap <= 90 and dmin <= near:
            return 0
        if n_used >= 6 and gap <= 135 and dmin <= max(2 * depth, 10.0):
            return 1
        if n_used >= 6 and gap <= 180 and dmin <= 50.0:
            return 2
        return 3

    qs, qd = grade_s(), grade_d()
    q = int(math.ceil((qs + qd) / 2.0))
    return "ABCD"[min(q, 3)]


# ==========================================================================
#  Top-level driver
# ==========================================================================
# ==========================================================================
#  Pre-location diagnostics:  S-P distances and a preliminary epicentre
# ==========================================================================
def sp_distance_curve(
    engine: TravelTimeEngine,
    depth_km: float = 10.0,
    dist_max_km: float = 2500.0,
    n: int = 900,
    ref_lat: float = 0.0,
    ref_lon: float = 0.0,
    ref_station_code: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tabulate S-P time against epicentral distance for the active model.

    The S-minus-P interval is the one observable that constrains distance
    **without** knowing the origin time, which is why every analyst uses it as
    a sanity check before inverting.  Doing it through the same engine that the
    locator uses keeps the check consistent with the model in force, at local,
    regional and teleseismic distance alike.

    Returns ``(distance_km, sp_seconds)`` with ``sp`` monotone increasing;
    non-monotone stretches around branch cross-overs are removed so the curve
    can be inverted by interpolation.
    """
    d = np.linspace(1.0, float(dist_max_km), int(n))
    # lay the trial points out along a meridian from the reference point
    lat = ref_lat + d / 111.19492664455873
    lon = np.full_like(lat, ref_lon)
    z = np.full_like(lat, float(depth_km))
    try:
        tp = np.asarray(engine.compute("P", lat, lon, z, ref_lat, ref_lon, 0.0,
                                       station_code=ref_station_code).time, float)
        ts = np.asarray(engine.compute("S", lat, lon, z, ref_lat, ref_lon, 0.0,
                                       station_code=ref_station_code).time, float)
    except Exception:
        return np.array([]), np.array([])
    sp = ts - tp
    ok = np.isfinite(sp) & np.isfinite(d)
    d, sp = d[ok], sp[ok]
    if d.size < 3:
        return np.array([]), np.array([])
    keep = np.concatenate([[True], np.diff(sp) > 1e-6])
    return d[keep], sp[keep]


def preliminary_epicentre(
    picks: Sequence[Pick],
    stations: Dict[str, Station],
    engine: TravelTimeEngine,
    nominal_depth_km: float = 10.0,
    grid_half_width_km: float = 0.0,
) -> Dict[str, Any]:
    """Locate the epicentre from S-P intervals alone, before any inversion.

    Each station that carries both a P and an S reading yields an independent
    estimate of its epicentral distance ``r_i`` from the S-P interval.  The
    epicentre is then the point that best satisfies all the circles

        minimise  sum_i  w_i ( |x - x_i| - r_i )^2

    which is the classical circle-intersection construction, solved here by a
    two-stage grid search so that it cannot be trapped in a local minimum.

    This matters for three reasons:

    * it gives the oct-tree a *centre* and a *size*, so the search volume is
      set by the data rather than by the aperture of the network -- an event
      500 km outside a 100 km network is otherwise simply never sampled;
    * the misfit of each circle exposes a mis-picked or mis-associated phase
      immediately, before it can contaminate the inversion.  A pick that is
      inconsistent by hundreds of kilometres is the usual cause of a location
      that lands far from the catalogue with a residual of tens of seconds;
    * it needs no origin time, so it is unaffected by a clock error common to
      all channels of one station.

    Returns a dictionary with ``ok``, ``latitude``, ``longitude``,
    ``half_width_km``, ``stations`` (per-station diagnostics) and ``warnings``.
    """
    out: Dict[str, Any] = {"ok": False, "latitude": float("nan"),
                           "longitude": float("nan"), "half_width_km": float("nan"),
                           "stations": [], "warnings": [], "method": ""}

    # ---- group usable picks by station ----
    by_sta: Dict[str, Dict[str, Pick]] = {}
    for p in picks:
        if not p.is_usable() or p.time is None:
            continue
        sta = stations.get(p.station) or stations.get(f"{p.network}.{p.station}")
        if sta is None or not sta.has_coordinates() or not sta.use:
            continue
        slot = by_sta.setdefault(p.station, {})
        prev = slot.get(p.phase_type)
        # if a station carries several readings of the same wave type, the
        # earliest is the first arrival and the one the curve describes
        if prev is None or float(p.time.timestamp) < float(prev.time.timestamp):
            slot[p.phase_type] = p
    if not by_sta:
        out["warnings"].append("no usable picks with known station coordinates")
        return out

    # The curve is shot from a real point in the network, not from (0, 0).
    # A 1-D or spherical engine does not care where the profile is laid out,
    # but a 3-D grid engine covers only a finite region: with the default
    # reference point every ray fell outside the grid, sp_distance_curve
    # returned nothing, and the S-P pre-location -- the step that keeps an
    # event outside the network from being located hundreds of kilometres away
    # -- was silently unavailable whenever the eikonal engine was selected.
    # A 3-D grid engine can only answer inside its own grid, and a profile
    # thousands of kilometres long leaves it almost at once: the curve is then
    # truncated without anyone noticing and every larger S-P is clamped to the
    # last tabulated distance, so several stations end up sharing one radius
    # and the circle intersection lands nowhere near the event.  The grid is
    # built from a 1-D model, so tabulate the curve from that model directly --
    # exact enough for a distance estimate, and unbounded in range.
    curve_engine = engine
    if hasattr(engine, "covers") and getattr(engine, "model", None) is not None:
        try:
            from .traveltime import Layered1DEngine
            curve_engine = Layered1DEngine(engine.model)
        except Exception:
            curve_engine = engine

    # Shooting from a station the engine has already prepared costs nothing
    # extra when the engine is the grid itself; (0, 0) is never a safe default.
    _ref_code = next((c for c in sorted(by_sta) if c in stations
                      and stations[c].has_coordinates()), None)
    _ref_sta = stations.get(_ref_code) if _ref_code else None
    _ref_lat = float(_ref_sta.latitude) if _ref_sta is not None else 0.0
    _ref_lon = float(_ref_sta.longitude) if _ref_sta is not None else 0.0
    curve_d, curve_sp = sp_distance_curve(
        curve_engine, nominal_depth_km, ref_lat=_ref_lat, ref_lon=_ref_lon,
        ref_station_code=_ref_code if curve_engine is engine else None,
    )
    rows: List[Dict[str, Any]] = []
    for code, slot in sorted(by_sta.items()):
        sta = stations.get(code) or stations.get(f"{slot[list(slot)[0]].network}.{code}")
        row: Dict[str, Any] = {
            "station": code, "latitude": sta.latitude, "longitude": sta.longitude,
            "t_p": slot.get("P").time if "P" in slot else None,
            "t_s": slot.get("S").time if "S" in slot else None,
            "sp_s": float("nan"), "distance_km": float("nan"),
        }
        if "P" in slot and "S" in slot:
            sp = float(slot["S"].time.timestamp) - float(slot["P"].time.timestamp)
            row["sp_s"] = sp
            if sp <= 0:
                out["warnings"].append(
                    f"{code}: the S reading is at or before the P reading "
                    f"(S-P = {sp:.2f} s) -- one of the two is on the wrong phase"
                )
            elif curve_d.size and curve_sp[0] <= sp <= curve_sp[-1]:
                row["distance_km"] = float(np.interp(sp, curve_sp, curve_d))
            elif curve_d.size and sp > curve_sp[-1]:
                # Deliberately left unknown rather than clamped to the last
                # tabulated distance: clamping gives every out-of-range station
                # the same radius, and a set of identical radii intersects
                # somewhere the event has never been.  A station with no
                # distance simply takes no part in the circle intersection.
                out["warnings"].append(
                    f"{code}: S-P = {sp:.1f} s is beyond the tabulated range "
                    f"({curve_sp[-1]:.0f} s at {curve_d[-1]:.0f} km), so this "
                    "station gives no preliminary distance -- increase the "
                    "maximum distance or re-read the phases"
                )
        rows.append(row)
    out["stations"] = rows

    known = [r for r in rows if np.isfinite(r["distance_km"])]
    lat0 = float(np.mean([r["latitude"] for r in rows]))
    lon0 = float(np.mean([r["longitude"] for r in rows]))
    frame = FlatEarth(lat0, lon0)

    # ---------------- case 1: two or more S-P distances ----------------
    if len(known) >= 2:
        sx, sy = frame.forward(np.array([r["latitude"] for r in known]),
                               np.array([r["longitude"] for r in known]))
        r_obs = np.array([r["distance_km"] for r in known])
        span = float(np.max(r_obs))
        hw = grid_half_width_km or max(1.4 * span, 30.0)

        best = (None, np.inf)
        cx = cy = 0.0
        for stage in range(3):
            n = 121 if stage == 0 else 81
            gx = np.linspace(cx - hw, cx + hw, n)
            gy = np.linspace(cy - hw, cy + hw, n)
            GX, GY = np.meshgrid(gx, gy, indexing="ij")
            mis = np.zeros_like(GX)
            for k in range(r_obs.size):
                d = np.hypot(GX - sx[k], GY - sy[k])
                mis += (d - r_obs[k]) ** 2
            i, j = np.unravel_index(np.argmin(mis), mis.shape)
            cx, cy = float(GX[i, j]), float(GY[i, j])
            best = ((cx, cy), float(mis[i, j]))
            hw = hw / 8.0

        cx, cy = best[0]
        lat, lon = frame.inverse(np.array([cx]), np.array([cy]))
        out["latitude"], out["longitude"] = float(lat[0]), float(lon[0])
        out["method"] = f"S-P circle intersection ({len(known)} stations)"

        # per-station consistency
        resid = []
        for k, r in enumerate(known):
            d_fit = float(np.hypot(cx - sx[k], cy - sy[k]))
            r["distance_fit_km"] = d_fit
            r["misfit_km"] = d_fit - r["distance_km"]
            resid.append(r["misfit_km"])
        resid = np.asarray(resid)
        if resid.size >= 3:
            scale = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
            scale = max(scale, 5.0)
            for r, e in zip(known, resid):
                if abs(e - np.median(resid)) > 3.0 * scale:
                    out["warnings"].append(
                        f"{r['station']}: the S-P interval implies "
                        f"{r['distance_km']:.0f} km but the other stations place the "
                        f"epicentre {r['distance_fit_km']:.0f} km away -- check this "
                        "station's P and S readings before locating"
                    )
        rms_c = float(np.sqrt(np.mean(resid ** 2))) if resid.size else float("nan")
        out["rms_circle_km"] = rms_c
        # Size the box from the uncertainty of the construction, not from the
        # distance itself.  Two terms dominate: the reading error of S-P,
        # converted to kilometres through the slope of the S-P curve
        # (~0.11 s/km in the crust), and the velocity-model error, which scales
        # with distance at a few per cent.  Five standard deviations, and never
        # tighter than the scatter of the circles themselves.
        r_max = float(np.max(r_obs))
        sig_read = 0.4 / 0.11
        sig_r = math.hypot(0.05 * r_max, sig_read)
        hw = max(5.0 * sig_r, 3.0 * (rms_c if np.isfinite(rms_c) else 0.0), 25.0)
        out["half_width_km"] = float(np.clip(hw, 25.0, 6000.0))
        out["distance_sigma_km"] = float(sig_r)
        out["ok"] = True
        return out

    # ---------------- case 2: one S-P distance ----------------
    if len(known) == 1:
        r = known[0]
        out["latitude"], out["longitude"] = r["latitude"], r["longitude"]
        out["half_width_km"] = float(np.clip(2.0 * r["distance_km"], 25.0, 6000.0))
        out["method"] = f"single S-P distance at {r['station']}"
        out["warnings"].append(
            "only one station has both P and S; the epicentre is constrained to a "
            "circle, not a point -- the search volume is centred on that station"
        )
        out["ok"] = True
        return out

    # ---------------- case 3: P times only ----------------
    ptimes = [(c, s["P"]) for c, s in by_sta.items() if "P" in s]
    if len(ptimes) >= 2:
        ptimes.sort(key=lambda kv: float(kv[1].time.timestamp))
        first = stations.get(ptimes[0][0]) or stations.get(
            f"{ptimes[0][1].network}.{ptimes[0][0]}")
        spread = float(ptimes[-1][1].time.timestamp) - float(ptimes[0][1].time.timestamp)
        out["latitude"], out["longitude"] = first.latitude, first.longitude
        # no arrival can be separated by more than v_max * dt in distance
        out["half_width_km"] = float(np.clip(8.5 * spread, 25.0, 6000.0))
        out["method"] = "first-arriving station (no S readings)"
        out["warnings"].append(
            "no station has both a P and an S reading, so distance is unconstrained "
            "before inversion and depth will be poorly resolved -- add S picks"
        )
        out["ok"] = True
        return out

    out["warnings"].append("not enough picks for a preliminary epicentre")
    return out


def _limit_by_distance(picks, stations, engine, cfg, initial, limit_km):
    """Picks of stations within ``limit_km`` of the trial epicentre, and a note."""
    ref, how = None, ""
    if initial is not None:
        ref, how = (float(initial[0]), float(initial[1])), "starting location"
    else:
        try:
            pre = preliminary_epicentre(
                picks, stations, engine,
                nominal_depth_km=float(np.clip(10.0, cfg.depth_min_km, cfg.depth_max_km)))
        except Exception:                                        # pragma: no cover
            pre = {}
        if pre.get("ok"):
            ref, how = (float(pre["latitude"]), float(pre["longitude"])), "S-P estimate"
    if ref is None:
        return list(picks), (f"the station-distance limit of {limit_km:.0f} km was not "
                             "applied: no preliminary epicentre could be formed")
    keep: List[Pick] = []
    left_out = set()
    for p in picks:
        s = stations.get(p.station)
        if s is None or not s.has_coordinates():
            keep.append(p)
            continue
        d_km = geodetic_distance_az(ref[0], ref[1], float(s.latitude), float(s.longitude))[0]
        if d_km <= limit_km:
            keep.append(p)
        else:
            left_out.add(p.station)
    n_usable = sum(1 for p in keep if p.is_usable())
    if n_usable < cfg.min_picks:
        return list(picks), (f"the station-distance limit of {limit_km:.0f} km was not "
                             f"applied: only {n_usable} usable pick(s) lie within it")
    return keep, (f"only stations within {limit_km:.0f} km of the {how} "
                  f"({ref[0]:.3f}, {ref[1]:.3f}) were used; {len(left_out)} station(s) "
                  "beyond it were left out")


def locate_event(
    picks: Sequence[Pick],
    stations: Dict[str, Station],
    engine: TravelTimeEngine,
    config: Optional[LocatorConfig] = None,
    initial: Optional[Tuple[float, float, float]] = None,
    progress=None,
) -> Origin:
    """Run the full probabilistic location and return a populated :class:`Origin`."""
    cfg = config or LocatorConfig()
    dist_note = None
    limit_km = float(getattr(cfg, "max_distance_km", 0.0) or 0.0)
    if limit_km > 0:
        picks, dist_note = _limit_by_distance(picks, stations, engine, cfg, initial, limit_km)
    problem = LocationProblem(picks, stations, engine, cfg)

    if problem.n < cfg.min_picks:
        raise ValueError(f"{problem.n} usable picks -- at least {cfg.min_picks} are required")

    if progress:
        progress(0.05, "Preparing travel-time tables")
    if hasattr(engine, "prepare"):
        try:
            engine.prepare(sorted({-float(e) / 1000.0 for e in problem.sta_elev}))
        except Exception:
            pass
    if hasattr(engine, "prepare_stations"):
        # 3-D grids: solve every station field before sampling starts, so the
        # cost is reported rather than hidden inside the first likelihood call
        seen: Dict[str, Tuple[str, float, float, float]] = {}
        wanted = set()
        for i, p in enumerate(problem.picks):
            seen[p.station] = (p.station, float(problem.sta_lat[i]),
                               float(problem.sta_lon[i]), float(problem.sta_elev[i]))
            wanted.add(problem.phase_type[i])

        def _sub(frac, msg):
            if progress:
                progress(0.05 + 0.09 * float(frac), msg)

        engine.prepare_stations(list(seen.values()), sorted(wanted), progress=_sub)

    centre = None
    prelim: Dict[str, Any] = {}
    search_notes: List[str] = []
    if dist_note:
        search_notes.append(dist_note)
    if initial is not None:
        ix, iy = problem.frame.forward(initial[0], initial[1])
        centre = (float(ix), float(iy), float(initial[2]))
    elif cfg.auto_search_volume:
        if progress:
            progress(0.08, "S-P preliminary epicentre")
        try:
            prelim = preliminary_epicentre(
                picks, stations, engine,
                nominal_depth_km=float(np.clip(10.0, cfg.depth_min_km, cfg.depth_max_km)),
            )
        except Exception as exc:                                  # pragma: no cover
            prelim = {"ok": False, "warnings": [f"preliminary epicentre failed: {exc}"]}
        if prelim.get("ok"):
            ix, iy = problem.frame.forward(prelim["latitude"], prelim["longitude"])
            centre = (float(ix), float(iy), 0.0)
            hw = float(prelim.get("half_width_km", cfg.search_half_width_km))
            if np.isfinite(hw) and hw > cfg.search_half_width_km:
                search_notes.append(
                    f"search half-width widened from {cfg.search_half_width_km:.0f} km "
                    f"to {hw:.0f} km to cover the S-P distances"
                )
                cfg = LocatorConfig(**{**cfg.to_dict(),
                                       "init_cells": tuple(cfg.init_cells),
                                       "search_half_width_km": hw})
            search_notes.append(
                f"search centred on the {prelim.get('method', 'preliminary')} estimate "
                f"at {prelim['latitude']:.3f}, {prelim['longitude']:.3f}"
            )
        search_notes.extend(prelim.get("warnings", []))

    if progress:
        progress(0.15, "Oct-tree sampling of the posterior")
    oct_res = octtree_locate(problem, cfg, centre=centre)

    # ---------------- nested second pass ----------------
    # A wide first box is necessary to *find* an event outside the network, but
    # a posterior sampled over a volume thousands of times larger than the
    # confidence region is quantised too coarsely near the peak, and the
    # covariance then inherits the width of the box rather than of the data.
    # The remedy is the nested-grid strategy of NonLinLoc: once the peak is
    # known, resample a box a few confidence lengths across around it.
    for _pass in range(2):
        try:
            cov_try = np.asarray(oct_res["covariance_xyz"], dtype=float)
            sig_h = math.sqrt(max(float(cov_try[0, 0] + cov_try[1, 1]), 0.0))
        except Exception:
            break
        hw_now = float(cfg.search_half_width_km)
        if not np.isfinite(sig_h) or sig_h <= 0 or hw_now <= 6.0 * sig_h:
            break
        hw_new = float(np.clip(6.0 * sig_h, 5.0, hw_now))
        if hw_new >= 0.9 * hw_now:
            break
        cfg = LocatorConfig(**{**cfg.to_dict(),
                               "init_cells": tuple(cfg.init_cells),
                               "search_half_width_km": hw_new})
        x_pk, y_pk, _z_pk = oct_res["ml_xyz"]
        centre = (float(x_pk), float(y_pk), 0.0)
        if progress:
            progress(0.45, f"Refining the posterior over a {hw_new:.0f} km box")
        oct_res = octtree_locate(problem, cfg, centre=centre)
        search_notes.append(
            f"posterior resampled over a {hw_new:.0f} km half-width box "
            "centred on the maximum-likelihood point"
        )

    x_ml, y_ml, z_ml = oct_res["ml_xyz"]
    if progress:
        progress(0.70, "Linearised refinement")

    if cfg.refine_geiger:
        gr = geiger_refine(problem, x_ml, y_ml, z_ml, cfg)
        # only accept the refinement if it did not wander outside the sampled
        # volume and actually improved the likelihood
        lat_r, lon_r = problem.frame.inverse(np.array([gr["x"]]), np.array([gr["y"]]))
        T_r = problem.predict(lat_r, lon_r, np.array([gr["z"]]))
        ll_r, _th, _pw = problem.log_likelihood(T_r)
        if float(ll_r[0]) >= oct_res["ml_loglik"] - 1e-6:
            x_f, y_f, z_f = gr["x"], gr["y"], gr["z"]
        else:
            gr = geiger_refine(problem, x_ml, y_ml, z_ml,
                               LocatorConfig(**{**cfg.to_dict(),
                                                "init_cells": tuple(cfg.init_cells),
                                                "geiger_max_iter": 0}))
            x_f, y_f, z_f = x_ml, y_ml, z_ml
    else:
        gr = geiger_refine(problem, x_ml, y_ml, z_ml,
                           LocatorConfig(**{**cfg.to_dict(),
                                            "init_cells": tuple(cfg.init_cells),
                                            "geiger_max_iter": 0}))
        x_f, y_f, z_f = x_ml, y_ml, z_ml

    lat_f, lon_f = problem.frame.inverse(np.array([x_f]), np.array([y_f]))
    lat_f, lon_f = float(lat_f[0]), float(lon_f[0])

    # final forward evaluation at the accepted hypocentre
    T, der = problem.predict(np.array([lat_f]), np.array([lon_f]), np.array([z_f]),
                             with_derivatives=True)
    ll, theta, pw = problem.log_likelihood(T, distance=der["distance"])
    T = T[0]
    theta = float(theta[0])
    good = np.isfinite(T)
    sigma = problem.sigma_total(der["distance"][0])
    resid = np.where(good, problem.t_obs - theta - T, np.nan)

    # ---------------- uncertainty ----------------
    cov = np.array(oct_res["covariance_xyz"], dtype=float)
    semi, evecs, erh, erz, maj, mino, ellaz = covariance_to_ellipsoid(
        cov, cfg.confidence_level
    )
    # origin-time uncertainty: propagate the hypocentre covariance through the
    # travel-time derivatives and add the weighted mean pick error
    w = np.where(good, 1.0 / sigma ** 2, 0.0)
    var_t_pick = 1.0 / max(np.sum(w), 1e-30)
    J = np.stack([der["dtdx"][0], der["dtdy"][0], der["dtdz"][0]], axis=1)
    wn = w / max(np.sum(w), 1e-30)
    jbar = wn @ J
    var_t_geom = float(jbar @ cov @ jbar)
    sigma_t = float(math.sqrt(max(var_t_pick + var_t_geom, 0.0)))

    # ---------------- quality metrics ----------------
    az = der["azimuth"][0]
    dist = der["distance"][0]
    gap, gap2 = azimuthal_gap(az[good])
    n_used = int(np.sum(good))
    n_p = int(np.sum(good & (problem.phase_type == "P")))
    n_s = int(np.sum(good & (problem.phase_type == "S")))
    rms = float(np.sqrt(np.nanmean(resid[good] ** 2))) if n_used else float("nan")
    wrms = float(np.sqrt(np.sum(w * np.nan_to_num(resid) ** 2) / max(np.sum(w), 1e-30)))
    dmin = float(np.min(dist[good])) if n_used else float("nan")
    dmax = float(np.max(dist[good])) if n_used else float("nan")

    # An origin whose residuals are not computable is not a location, and must
    # not be returned wearing a plausible-looking error ellipse.  This is the
    # last line of defence: the likelihood and the Geiger step above should
    # already have kept the solver out of any such region.
    if n_used < max(3, min(problem.n, cfg.min_picks)) or not np.isfinite(rms):
        raise ValueError(
            f"the travel-time engine could not evaluate the final hypocentre "
            f"({lat_f:.4f}, {lon_f:.4f}, {z_f:.2f} km): only {n_used} of "
            f"{problem.n} phases returned a finite time. Check that the search "
            f"volume (depth {cfg.depth_min_km:g} to {cfg.depth_max_km:g} km) "
            f"lies within the range the engine can model."
        )

    quality = hypoinverse_quality(rms, erh, erz, gap, n_used, dmin, max(z_f, 0.0))

    # depth reliability: is the marginal depth PDF actually peaked?
    depth_profile = None
    depth_type = "fixed" if cfg.fixed_depth_km is not None else "free"
    if cfg.compute_depth_profile and cfg.fixed_depth_km is None:
        zs = oct_res["cells_xyz"][:, 2]
        wcell = oct_res["cell_weight"]
        edges = np.linspace(cfg.depth_min_km, cfg.depth_max_km, 61)
        hist, _ = np.histogram(zs, bins=edges, weights=wcell)
        centres = 0.5 * (edges[:-1] + edges[1:])
        depth_profile = {"depth_km": centres.tolist(), "probability": hist.tolist()}
        if hist.max() > 0:
            frac_in_peak = hist.max() / hist.sum()
            if erz > 0.5 * max(z_f, 1.0) or frac_in_peak < 0.05:
                depth_type = "poorly constrained"

    # ---------------- residual table ----------------
    residuals: List[StationResidual] = []
    ref = problem.reference_time
    for i, p in enumerate(problem.picks):
        residuals.append(
            StationResidual(
                station=p.station,
                phase=str(der["branch"][0][i]) if der["branch"][0][i] else p.phase,
                observed=p.time,
                predicted=(ref + theta + float(T[i])) if np.isfinite(T[i]) else p.time,
                residual_s=float(resid[i]) if np.isfinite(resid[i]) else float("nan"),
                weight=float(pw[0][i]),
                sigma_s=float(sigma[i]),
                distance_km=float(dist[i]),
                azimuth_deg=float(az[i]),
                takeoff_deg=float(der["takeoff"][0][i]),
                branch=str(der["branch"][0][i]),
                used=bool(good[i]),
            )
        )

    origin = Origin(
        latitude=lat_f,
        longitude=lon_f,
        depth_km=float(z_f),
        time=(ref + theta),
        covariance_xyz=cov,
        time_uncertainty_s=sigma_t,
        ellipsoid_semi_axes_km=semi,
        ellipsoid_vectors=evecs,
        erh_km=erh,
        erz_km=erz,
        ellipse_major_km=maj,
        ellipse_minor_km=mino,
        ellipse_azimuth_deg=ellaz,
        rms_s=rms,
        weighted_rms_s=wrms,
        n_picks_used=n_used,
        n_p=n_p,
        n_s=n_s,
        azimuthal_gap_deg=float(gap),
        secondary_gap_deg=float(gap2),
        min_distance_km=dmin,
        max_distance_km=dmax,
        quality_code=quality,
        depth_type=depth_type,
        condition_number=float(gr.get("condition_number", np.nan)),
        method=f"Oct-tree probabilistic ({cfg.likelihood})"
        + (" + Geiger refinement" if cfg.refine_geiger else ""),
        velocity_model=getattr(getattr(engine, "model", None), "name", ""),
        engine=engine.describe().get("engine", ""),
        residuals=residuals,
    )

    expx, expy, expz = oct_res["expectation_xyz"]
    elat, elon = problem.frame.inverse(np.array([expx]), np.array([expy]))
    origin.diagnostics = {
        "expectation": {
            "latitude": float(elat[0]),
            "longitude": float(elon[0]),
            "depth_km": float(expz),
        },
        "maximum_likelihood_loglik": float(oct_res["ml_loglik"]),
        "n_evaluations": int(oct_res["n_evaluations"]),
        "search_elapsed_s": float(oct_res["elapsed_s"]),
        "chi2_reduced": float(gr.get("chi2_reduced", np.nan)),
        "linearised_covariance": np.asarray(gr.get("covariance")).tolist(),
        "geiger_iterations": int(gr.get("iterations", 0)),
        "depth_profile": depth_profile,
        "config": cfg.to_dict(),
        "reference_time": str(ref),
        "frame_origin": [problem.origin_lat, problem.origin_lon],
        "posterior": {
            "xyz": oct_res["cells_xyz"],
            "weight": oct_res["cell_weight"],
            "loglik": oct_res["cell_loglik"],
        },
        "preliminary": {k: v for k, v in prelim.items() if k != "stations"},
        "sp_stations": prelim.get("stations", []),
    }

    # ---------------- did the search volume actually contain the event? ----
    notes = list(search_notes)
    if centre is not None:
        cx, cy, _cz = centre
    else:
        cx, cy = float(np.mean(problem.sta_x)), float(np.mean(problem.sta_y))
    hw = float(cfg.search_half_width_km)
    edge = max(abs(x_f - cx), abs(y_f - cy)) / max(hw, 1e-9)
    if edge > 0.92:
        notes.append(
            f"the hypocentre sits at {edge * 100:.0f} % of the search half-width "
            f"({hw:.0f} km) -- the true epicentre may lie outside the box; "
            "widen the search volume and locate again"
        )
    if cfg.fixed_depth_km is None:
        if z_f > cfg.depth_max_km - 0.02 * (cfg.depth_max_km - cfg.depth_min_km):
            notes.append(
                f"the depth is pinned at the bottom of the search range "
                f"({cfg.depth_max_km:.0f} km) -- raise the maximum depth"
            )
        elif z_f < cfg.depth_min_km + 0.02 * (cfg.depth_max_km - cfg.depth_min_km):
            notes.append(
                f"the depth is pinned at the top of the search range "
                f"({cfg.depth_min_km:.0f} km) -- the data prefer a shallower source "
                "than the model allows"
            )
    if np.isfinite(rms) and rms > 5.0 * float(np.median(sigma[good])) and n_used:
        worst = int(np.nanargmax(np.abs(resid)))
        notes.append(
            f"the residual of {rms:.1f} s is far larger than the pick uncertainty; "
            f"the largest single residual is {resid[worst]:+.1f} s at "
            f"{problem.picks[worst].station} ({problem.picks[worst].phase}) -- "
            "that reading is the first one to re-examine"
        )
    # Depth from the stations within 110 km alone at the solved epicentre;
    # a clear disagreement indicates late readings at distant stations.
    try:
        far = good & (dist > 110.0)
        near_idx = [i for i in range(problem.n) if good[i] and dist[i] <= 110.0]
        if (cfg.fixed_depth_km is None and limit_km <= 0 and int(np.sum(far)) >= 5
                and len(near_idx) >= 8):
            near_picks = [problem.picks[i] for i in near_idx]
            cfg_l2 = LocatorConfig(**{**cfg.to_dict(), "init_cells": tuple(cfg.init_cells),
                                      "likelihood": "L2"})
            near_prob = LocationProblem(near_picks, stations, engine, cfg_l2)
            zs = np.linspace(cfg.depth_min_km, cfg.depth_max_km, 121)
            Tn = near_prob.predict(np.full(zs.size, lat_f), np.full(zs.size, lon_f), zs)
            ll_n = near_prob.log_likelihood(Tn)[0]
            if np.any(np.isfinite(ll_n)):
                z_near = float(zs[int(np.nanargmax(ll_n))])
                tol = max(3.0, 2.0 * float(erz) if np.isfinite(erz) else 3.0)
                origin.diagnostics["depth_near_stations_km"] = z_near
                if abs(z_near - z_f) > tol:
                    notes.append(
                        f"the {len(near_idx)} readings within 110 km alone put the depth at "
                        f"{z_near:.1f} km at this epicentre, against {z_f:.1f} km from all "
                        f"{n_used} readings.  Beyond the crossover distance the first arrival "
                        "is the weak Pn/Sn, and a later Pg/Sg picked in its place pulls the "
                        "depth upward.  Set 'Use stations within' to about 100 km and locate "
                        "again, or re-pick the distant first arrivals"
                    )
    except Exception:                                            # pragma: no cover
        pass
    origin.diagnostics["notes"] = notes

    if progress:
        progress(1.0, "Done")
    return origin
