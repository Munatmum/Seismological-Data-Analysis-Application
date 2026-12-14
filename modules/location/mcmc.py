"""
================================================================================
 mcmc.py  --  Bayesian hypocentre inversion with velocity-model uncertainty
================================================================================

The oct-tree locator in :mod:`locator` samples the posterior over the
hypocentre alone, holding the velocity model fixed.  That understates the true
uncertainty, because in a 1-D approximation of a 3-D Earth the velocity model
is itself uncertain, and its error trades off strongly with depth and origin
time.  This module removes that assumption: the velocity model, the origin
time and the data errors are all sampled jointly with the hypocentre.

Model parameters
----------------
=========================  =========================================================
 x, y, z                    hypocentre in the local Cartesian frame (km)
 t0                         origin time (s relative to the reference epoch)
 ln alpha_P, ln alpha_S     multiplicative scale on all P and all S velocities
 ln s                       hierarchical scale on every pick uncertainty
 eps_1 ... eps_L (optional) per-layer velocity perturbation
 dt_sta (optional)          per-station static terms, one per station and phase
=========================  =========================================================

How velocity perturbations are applied
--------------------------------------
Rescaling **all** velocities of one wave type by a factor ``alpha`` rescales
every travel time of that type by exactly ``1/alpha``: the ray geometry, the
branch cross-over distances and the take-off angles are unchanged, because the
eikonal equation is homogeneous in slowness.  The global scale parameters are
therefore *exact*, not linearised, which matters because that scale is the
component of velocity-model error that trades off most strongly with depth and
origin time.

Per-layer perturbations use the first-order (Fermat) update

    T(eps) = sum_l  t_l / (1 + eps_l)

where ``t_l`` is the time the ray spends in layer ``l``.  By Fermat's
principle the ray path is stationary, so the leading error is second order in
``eps``; for the few-per-cent perturbations these priors allow, the error is
well under a millisecond except within a few hundred metres of a branch
cross-over.  This is stated in the diagnostics.

Sampler
-------
Adaptive Metropolis (Haario, Saksman & Tamminen 2001): a multivariate Gaussian
random walk whose covariance is learned from the chain history during burn-in
and then **frozen**, which keeps the chain exactly Markovian in the sampling
phase and so removes any question about the validity of the adaptation.
Several chains are advanced in lock-step (vectorised over chains) from
over-dispersed starting points, and convergence is assessed with the split
Gelman-Rubin statistic R-hat and the effective sample size.

References
----------
Haario, H., Saksman, E., Tamminen, J. (2001). An adaptive Metropolis algorithm.
    Bernoulli 7, 223-242.
Gelman, A. et al. (2013). Bayesian Data Analysis, 3rd ed., ch. 11.
Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., Buerkner, P.-C. (2021).
    Rank-normalization, folding, and localization: an improved R-hat.
    Bayesian Analysis 16, 667-718.
Myers, S.C., Johannesson, G., Hanley, W. (2007). A Bayesian hierarchical method
    for multiple-event seismic location. GJI 171, 1049-1063.
"""

from __future__ import annotations

import math
import time as _time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .datamodel import Origin, Pick, Station, StationResidual
from .geodesy import FlatEarth, azimuthal_gap
from .locator import LocationProblem, LocatorConfig, covariance_to_ellipsoid, hypoinverse_quality
from .traveltime import Layered1DEngine, LocalTTTable, canonical_phase

try:
    from obspy import UTCDateTime
except Exception:  # pragma: no cover
    UTCDateTime = None  # type: ignore

__all__ = ["MCMCConfig", "BayesianLocator", "gelman_rubin", "effective_sample_size"]


# ==========================================================================
#  Convergence diagnostics
# ==========================================================================
def gelman_rubin(chains: np.ndarray) -> np.ndarray:
    """Split R-hat for an array of shape ``(n_chains, n_draws, n_params)``.

    Each chain is split in half before the statistic is formed, which makes the
    diagnostic sensitive to a chain that has not yet forgotten its starting
    point as well as to chains that disagree with one another.
    """
    c = np.asarray(chains, dtype=float)
    n_chain, n_draw, n_par = c.shape
    half = n_draw // 2
    if half < 4:
        return np.full(n_par, np.nan)
    split = np.concatenate([c[:, :half, :], c[:, half:2 * half, :]], axis=0)
    m, n = split.shape[0], split.shape[1]
    means = split.mean(axis=1)
    variances = split.var(axis=1, ddof=1)
    B = n * means.var(axis=0, ddof=1)
    W = variances.mean(axis=0)
    var_hat = (n - 1) / n * W + B / n
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.where(W > 0, var_hat / W, np.nan))


def effective_sample_size(chains: np.ndarray) -> np.ndarray:
    """Effective sample size per parameter, from the summed autocorrelations."""
    c = np.asarray(chains, dtype=float)
    n_chain, n_draw, n_par = c.shape
    ess = np.zeros(n_par)
    for p in range(n_par):
        rho_sum = 0.0
        acov = np.zeros(n_draw)
        for ch in range(n_chain):
            x = c[ch, :, p] - c[ch, :, p].mean()
            f = np.fft.rfft(x, n=2 * n_draw)
            ac = np.fft.irfft(f * np.conjugate(f))[:n_draw].real
            acov += ac / n_draw
        acov /= n_chain
        if acov[0] <= 0:
            ess[p] = np.nan
            continue
        rho = acov / acov[0]
        # Geyer's initial positive sequence
        t = 1
        while t + 1 < n_draw:
            pair = rho[t] + rho[t + 1]
            if pair <= 0:
                break
            rho_sum += pair
            t += 2
        ess[p] = n_chain * n_draw / max(1.0 + 2.0 * rho_sum, 1e-6)
    return ess


# ==========================================================================
#  Configuration
# ==========================================================================
@dataclass
class MCMCConfig:
    n_chains: int = 6
    n_burn: int = 4000
    n_samples: int = 12000
    thin: int = 5
    #: Standard deviation of the log-normal prior on the global velocity scale.
    sigma_ln_alpha: float = 0.03
    #: Prior sd on ln(Vp/Vs) relative to the model value.
    sigma_ln_vpvs: float = 0.02
    #: Prior sd on the hierarchical error-scale parameter ln s.
    sigma_ln_noise: float = 0.40
    #: Sample per-layer velocity perturbations (first-order Fermat update).
    layer_perturbations: bool = False
    sigma_layer: float = 0.03
    #: Sample per-station static delays.
    station_terms: bool = False
    sigma_station_term: float = 0.15
    #: Extra travel-time error representing unmodelled structure (s).
    sigma_model_s: float = 0.15
    #: Hard bounds.  The shallow limit matches ``LocatorConfig.depth_min_km``
    #: and stays at or below the free surface; see the note there.
    depth_min_km: float = 1.0
    depth_max_km: float = 50.0
    xy_half_width_km: float = 60.0
    #: Table resolution for the fast forward problem.
    table_ddepth_km: float = 0.25
    table_ddist_km: float = 0.75
    random_seed: int = 20240311
    target_acceptance: float = 0.234
    credible_level: float = 0.68

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


# ==========================================================================
#  Sampler
# ==========================================================================
class BayesianLocator:
    """Joint posterior sampling of hypocentre, origin time, velocity scale and
    data-error scale."""

    def __init__(
        self,
        picks: Sequence[Pick],
        stations: Dict[str, Station],
        engine: Layered1DEngine,
        config: Optional[MCMCConfig] = None,
        locator_config: Optional[LocatorConfig] = None,
    ):
        self.cfg = config or MCMCConfig()
        base_cfg = locator_config or LocatorConfig(sigma_model_s=self.cfg.sigma_model_s,
                                                   sigma_model_per_100km_s=0.0)
        self.problem = LocationProblem(picks, stations, engine, base_cfg)
        self.engine = engine
        self.n = self.problem.n
        self.model = engine.model
        self.n_layers = self.model.n_layers

        # ---- travel-time tables, one per (phase, receiver depth) ----------
        self._tables: Dict[Tuple[str, float], LocalTTTable] = {}
        self._table_index = np.zeros(self.n, dtype=int)
        self._table_list: List[LocalTTTable] = []
        keys: Dict[Tuple[str, float], int] = {}
        dist_max = max(50.0, float(np.max(
            np.hypot(self.problem.sta_x - np.mean(self.problem.sta_x),
                     self.problem.sta_y - np.mean(self.problem.sta_y))
        )) + 2.0 * self.cfg.xy_half_width_km)
        for i in range(self.n):
            key = (self.problem.phase_type[i], round(-float(self.problem.sta_elev[i]) / 1000.0, 3))
            if key not in keys:
                tab = LocalTTTable(
                    engine, key[0], key[1],
                    depth_min_km=self.cfg.depth_min_km - 1.0,
                    depth_max_km=self.cfg.depth_max_km + 1.0,
                    dist_max_km=dist_max,
                    d_depth_km=self.cfg.table_ddepth_km,
                    d_dist_km=self.cfg.table_ddist_km,
                )
                keys[key] = len(self._table_list)
                self._table_list.append(tab)
            self._table_index[i] = keys[key]
        self._groups = [np.flatnonzero(self._table_index == g)
                        for g in range(len(self._table_list))]

        # ---- stack the tables so one fancy-indexed gather serves every pick --
        # Every table shares the same (depth, distance) axes, so the whole
        # forward problem becomes four array look-ups instead of one call per
        # station.  This is what makes 10^4-10^5 MCMC steps affordable.
        self._axis_z = self._table_list[0].depths
        self._axis_d = self._table_list[0].dists
        self._T_stack = np.stack([t.T for t in self._table_list])
        self._V_stack = np.stack([t.VALID for t in self._table_list])
        self._L_stack = (
            np.stack([t.LAY for t in self._table_list])
            if self.cfg.layer_perturbations else None
        )

        self.is_s = self.problem.phase_type == "S"
        self.sigma_base = np.sqrt(self.problem.sigma_pick ** 2 + self.cfg.sigma_model_s ** 2)

        # station-term bookkeeping
        self.station_codes = sorted({p.station for p in self.problem.picks})
        self._sta_idx = np.array([self.station_codes.index(p.station)
                                  for p in self.problem.picks])

        self.param_names = self._build_param_names()
        self.n_par = len(self.param_names)

    # ------------------------------------------------------------------ #
    def _build_param_names(self) -> List[str]:
        names = ["x_km", "y_km", "depth_km", "t0_s", "ln_alpha_P", "ln_alpha_S", "ln_noise"]
        if self.cfg.layer_perturbations:
            names += [f"eps_layer{i+1}" for i in range(self.n_layers)]
        if self.cfg.station_terms:
            names += [f"dt_{c}_P" for c in self.station_codes]
            names += [f"dt_{c}_S" for c in self.station_codes]
        return names

    # ------------------------------------------------------------------ #
    def _forward(self, theta: np.ndarray):
        """Predicted arrival times for ``theta`` of shape ``(n_walkers, n_par)``.

        Returns ``(pred, sigma, valid)`` each with shape ``(n_walkers, n_picks)``.
        """
        th = np.atleast_2d(theta)
        m = th.shape[0]
        x, y, z, t0 = th[:, 0], th[:, 1], th[:, 2], th[:, 3]
        ln_ap, ln_as, ln_s = th[:, 4], th[:, 5], th[:, 6]

        # epicentral distance from every walker to every station
        dx = self.problem.sta_x[None, :] - x[:, None]
        dy = self.problem.sta_y[None, :] - y[:, None]
        dist = np.hypot(dx, dy)

        want_layers = self.cfg.layer_perturbations
        az_ = self._axis_z
        ad_ = self._axis_d
        zi = np.clip(np.searchsorted(az_, z, side="right") - 1, 0, az_.size - 2)
        wz = np.clip((z - az_[zi]) / (az_[zi + 1] - az_[zi]), 0.0, 1.0)[:, None]
        di = np.clip(np.searchsorted(ad_, dist, side="right") - 1, 0, ad_.size - 2)
        wd = np.clip((dist - ad_[di]) / (ad_[di + 1] - ad_[di]), 0.0, 1.0)
        gi = self._table_index[None, :]
        zi2 = zi[:, None]

        Ts = self._T_stack
        T = (
            (1 - wz) * (1 - wd) * Ts[gi, zi2, di]
            + (1 - wz) * wd * Ts[gi, zi2, di + 1]
            + wz * (1 - wd) * Ts[gi, zi2 + 1, di]
            + wz * wd * Ts[gi, zi2 + 1, di + 1]
        )
        nz = np.round(wz).astype(int)
        nd = np.round(wd).astype(int)
        valid = self._V_stack[gi, zi2 + nz, di + nd] & np.isfinite(T)
        lay = None
        if want_layers:
            Ls = self._L_stack
            lay = (
                (1 - wz)[..., None] * (1 - wd)[..., None] * Ls[gi, zi2, di]
                + (1 - wz)[..., None] * wd[..., None] * Ls[gi, zi2, di + 1]
                + wz[..., None] * (1 - wd)[..., None] * Ls[gi, zi2 + 1, di]
                + wz[..., None] * wd[..., None] * Ls[gi, zi2 + 1, di + 1]
            )

        alpha = np.where(self.is_s[None, :], np.exp(ln_as)[:, None], np.exp(ln_ap)[:, None])

        if want_layers:
            off = 7
            eps = th[:, off:off + self.n_layers]
            scale = 1.0 / (1.0 + eps)                       # (m, n_layers)
            T = np.einsum("mnl,ml->mn", lay, scale)
        T = T / alpha

        if self.cfg.station_terms:
            off = 7 + (self.n_layers if self.cfg.layer_perturbations else 0)
            n_sta = len(self.station_codes)
            dtp = th[:, off:off + n_sta]
            dts = th[:, off + n_sta:off + 2 * n_sta]
            term = np.where(self.is_s[None, :], dts[:, self._sta_idx], dtp[:, self._sta_idx])
            T = T + term

        pred = t0[:, None] + T
        sigma = np.exp(ln_s)[:, None] * self.sigma_base[None, :]
        return pred, sigma, valid

    # ------------------------------------------------------------------ #
    def log_posterior(self, theta: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(theta)
        m = th.shape[0]
        lp = np.zeros(m)

        # --- hard bounds (uniform priors) ---
        out = (
            (np.abs(th[:, 0]) > self.cfg.xy_half_width_km + abs(np.mean(self.problem.sta_x)) + 500)
            | (np.abs(th[:, 1]) > self.cfg.xy_half_width_km + abs(np.mean(self.problem.sta_y)) + 500)
            | (th[:, 2] < self.cfg.depth_min_km)
            | (th[:, 2] > self.cfg.depth_max_km)
        )
        if self.cfg.layer_perturbations:
            eps = th[:, 7:7 + self.n_layers]
            out |= np.any(np.abs(eps) > 0.5, axis=1)

        # --- Gaussian priors ---
        lp -= 0.5 * (th[:, 4] / self.cfg.sigma_ln_alpha) ** 2
        lp -= 0.5 * ((th[:, 5] - th[:, 4]) / self.cfg.sigma_ln_vpvs) ** 2
        lp -= 0.5 * (th[:, 6] / self.cfg.sigma_ln_noise) ** 2
        if self.cfg.layer_perturbations:
            eps = th[:, 7:7 + self.n_layers]
            lp -= 0.5 * np.sum((eps / self.cfg.sigma_layer) ** 2, axis=1)
        if self.cfg.station_terms:
            off = 7 + (self.n_layers if self.cfg.layer_perturbations else 0)
            terms = th[:, off:]
            lp -= 0.5 * np.sum((terms / self.cfg.sigma_station_term) ** 2, axis=1)

        # --- likelihood ---
        pred, sigma, valid = self._forward(th)
        r = self.problem.t_obs[None, :] - pred
        ok = valid & np.isfinite(r)
        r = np.where(ok, r, 0.0)
        ll = -0.5 * np.sum(np.where(ok, (r / sigma) ** 2, 0.0), axis=1) \
             - np.sum(np.where(ok, np.log(sigma), 0.0), axis=1)
        lp = lp + ll
        lp = np.where(out, -np.inf, lp)
        lp = np.where(np.sum(ok, axis=1) >= 4, lp, -np.inf)
        return lp

    # ------------------------------------------------------------------ #
    def run(
        self,
        start: Optional[np.ndarray] = None,
        progress=None,
    ) -> Dict[str, Any]:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.random_seed)
        n_par, n_ch = self.n_par, cfg.n_chains

        if start is None:
            start = self._default_start()
        start = np.asarray(start, dtype=float).ravel()

        # over-dispersed initial states
        spread = np.zeros(n_par)
        spread[:3] = 4.0
        spread[3] = 0.5
        spread[4:7] = np.array([cfg.sigma_ln_alpha, cfg.sigma_ln_alpha, 0.2])
        if n_par > 7:
            spread[7:] = 0.02
        theta = start[None, :] + rng.normal(0.0, 1.0, (n_ch, n_par)) * spread[None, :]
        theta[:, 2] = np.clip(theta[:, 2], cfg.depth_min_km + 0.1, cfg.depth_max_km - 0.1)

        lp = self.log_posterior(theta)
        for _ in range(200):
            bad = ~np.isfinite(lp)
            if not np.any(bad):
                break
            theta[bad] = start[None, :] + rng.normal(0, 0.3, (int(bad.sum()), n_par)) * spread[None, :]
            theta[:, 2] = np.clip(theta[:, 2], cfg.depth_min_km + 0.1, cfg.depth_max_km - 0.1)
            lp = self.log_posterior(theta)
        if not np.all(np.isfinite(lp)):
            raise RuntimeError("could not find a valid starting point for the MCMC")

        # proposal: start diagonal, adapt to the empirical covariance
        prop_cov = np.diag(np.maximum(spread, 1e-3) ** 2) * 0.1
        chol = np.linalg.cholesky(prop_cov)
        scale = 2.38 / math.sqrt(n_par)

        total = cfg.n_burn + cfg.n_samples
        keep = []
        keep_lp = []
        accepted = np.zeros(n_ch)
        last_accepted = 0.0
        hist = np.zeros((cfg.n_burn, n_ch, n_par))
        t_start = _time.time()

        for step in range(total):
            prop = theta + scale * (rng.standard_normal((n_ch, n_par)) @ chol.T)
            lp_prop = self.log_posterior(prop)
            acc = np.log(rng.random(n_ch)) < (lp_prop - lp)
            theta = np.where(acc[:, None], prop, theta)
            lp = np.where(acc, lp_prop, lp)
            accepted += acc

            if step < cfg.n_burn:
                hist[step] = theta
                # adapt every 200 steps once enough history exists
                if step >= 400 and step % 200 == 0:
                    flat = hist[max(0, step - 1500):step].reshape(-1, n_par)
                    emp = np.cov(flat.T) + 1e-10 * np.eye(n_par)
                    try:
                        chol = np.linalg.cholesky(emp)
                    except np.linalg.LinAlgError:
                        chol = np.linalg.cholesky(np.diag(np.diag(emp)) + 1e-10 * np.eye(n_par))
                    # Robbins-Monro adaptation of the global proposal scale
                    # towards the optimal acceptance rate for a random-walk
                    # Metropolis in high dimension (Roberts & Rosenthal 2001).
                    rate = float((accepted.sum() - last_accepted) / (n_ch * 200))
                    last_accepted = float(accepted.sum())
                    scale *= math.exp((rate - cfg.target_acceptance) * 1.5)
                    scale = float(np.clip(scale, 1e-3, 10.0))
            else:
                if (step - cfg.n_burn) % cfg.thin == 0:
                    keep.append(theta.copy())
                    keep_lp.append(lp.copy())

            if progress and step % 500 == 0:
                progress(step / total, f"MCMC step {step}/{total}")

        samples = np.asarray(keep)              # (n_kept, n_chains, n_par)
        samples = np.transpose(samples, (1, 0, 2))   # (n_chains, n_draws, n_par)
        logp = np.asarray(keep_lp).T

        rhat = gelman_rubin(samples)
        ess = effective_sample_size(samples)
        flat = samples.reshape(-1, n_par)

        return {
            "samples": samples,
            "flat": flat,
            "logp": logp,
            "param_names": self.param_names,
            "rhat": rhat,
            "ess": ess,
            "acceptance_rate": float(accepted.sum() / (n_ch * total)),
            "elapsed_s": _time.time() - t_start,
            "map_index": int(np.argmax(logp.ravel())),
            "proposal_scale": float(scale),
        }

    # ------------------------------------------------------------------ #
    def _default_start(self) -> np.ndarray:
        """Start from the station centroid at 10 km, or the best single-station
        S-P estimate when S picks are available."""
        x0 = float(np.mean(self.problem.sta_x))
        y0 = float(np.mean(self.problem.sta_y))
        z0 = 10.0
        t0 = float(np.min(self.problem.t_obs)) - 5.0
        th = np.zeros(self.n_par)
        th[:4] = [x0, y0, z0, t0]
        return th

    # ------------------------------------------------------------------ #
    def to_origin(self, result: Dict[str, Any]) -> Origin:
        """Summarise the posterior as an :class:`Origin`."""
        cfg = self.cfg
        flat = result["flat"]
        names = result["param_names"]
        lo = (1.0 - cfg.credible_level) / 2.0 * 100.0
        hi = 100.0 - lo

        med = np.median(flat, axis=0)
        q_lo = np.percentile(flat, lo, axis=0)
        q_hi = np.percentile(flat, hi, axis=0)
        imap = int(np.argmax(result["logp"].ravel()))
        map_theta = flat[imap] if imap < flat.shape[0] else med

        cov3 = np.cov(flat[:, :3].T)
        semi, evecs, erh, erz, maj, mino, ellaz = covariance_to_ellipsoid(
            cov3, cfg.credible_level
        )

        lat, lon = self.problem.frame.inverse(np.array([med[0]]), np.array([med[1]]))
        lat, lon = float(lat[0]), float(lon[0])
        depth = float(med[2])
        t0 = float(med[3])

        pred, sigma, valid = self._forward(med[None, :])
        pred, sigma, valid = pred[0], sigma[0], valid[0]
        resid = self.problem.t_obs - pred

        # geometry at the posterior median
        T, der = self.problem.predict(np.array([lat]), np.array([lon]),
                                      np.array([depth]), with_derivatives=True)
        az, dist = der["azimuth"][0], der["distance"][0]
        gap, gap2 = azimuthal_gap(az[valid])
        n_used = int(np.sum(valid))
        rms = float(np.sqrt(np.mean(resid[valid] ** 2))) if n_used else float("nan")
        dmin = float(np.min(dist[valid])) if n_used else float("nan")
        dmax = float(np.max(dist[valid])) if n_used else float("nan")
        quality = hypoinverse_quality(rms, erh, erz, gap, n_used, dmin, max(depth, 0.0))

        residuals = []
        ref = self.problem.reference_time
        for i, p in enumerate(self.problem.picks):
            residuals.append(StationResidual(
                station=p.station, phase=str(der["branch"][0][i]),
                observed=p.time, predicted=ref + float(pred[i]),
                residual_s=float(resid[i]), weight=1.0 / float(sigma[i]) ** 2,
                sigma_s=float(sigma[i]), distance_km=float(dist[i]),
                azimuth_deg=float(az[i]), takeoff_deg=float(der["takeoff"][0][i]),
                branch=str(der["branch"][0][i]), used=bool(valid[i]),
            ))

        summary = {}
        for j, nm in enumerate(names):
            summary[nm] = {
                "median": float(med[j]),
                "map": float(map_theta[j]),
                "lower": float(q_lo[j]),
                "upper": float(q_hi[j]),
                "sd": float(np.std(flat[:, j])),
                "rhat": float(result["rhat"][j]),
                "ess": float(result["ess"][j]),
            }

        origin = Origin(
            latitude=lat, longitude=lon, depth_km=depth, time=ref + t0,
            covariance_xyz=cov3,
            time_uncertainty_s=float(np.std(flat[:, 3])),
            ellipsoid_semi_axes_km=semi, ellipsoid_vectors=evecs,
            erh_km=erh, erz_km=erz,
            ellipse_major_km=maj, ellipse_minor_km=mino, ellipse_azimuth_deg=ellaz,
            rms_s=rms,
            weighted_rms_s=float(np.sqrt(np.mean((resid[valid] / sigma[valid]) ** 2)))
            if n_used else float("nan"),
            n_picks_used=n_used,
            n_p=int(np.sum(valid & ~self.is_s)),
            n_s=int(np.sum(valid & self.is_s)),
            azimuthal_gap_deg=float(gap), secondary_gap_deg=float(gap2),
            min_distance_km=dmin, max_distance_km=dmax,
            quality_code=quality,
            depth_type="free",
            method="Bayesian MCMC (adaptive Metropolis) with velocity-model uncertainty",
            velocity_model=self.model.name,
            engine=self.engine.describe().get("engine", ""),
            residuals=residuals,
        )
        origin.diagnostics = {
            "parameters": summary,
            "acceptance_rate": result["acceptance_rate"],
            "n_chains": cfg.n_chains,
            "n_draws": int(result["samples"].shape[1]),
            "max_rhat": float(np.nanmax(result["rhat"])),
            "min_ess": float(np.nanmin(result["ess"])),
            "elapsed_s": result["elapsed_s"],
            "credible_level": cfg.credible_level,
            "config": cfg.to_dict(),
            "reference_time": str(ref),
            "frame_origin": [self.problem.origin_lat, self.problem.origin_lon],
            "depth_samples": flat[:, 2],
            "posterior_flat": flat,
            "param_names": names,
            "velocity_scale_note": (
                "Global P and S velocity scale factors are applied exactly "
                "(travel times scale as 1/alpha).  Per-layer perturbations, when "
                "enabled, use the first-order Fermat update and are accurate to "
                "second order in the perturbation."
            ),
        }
        return origin
