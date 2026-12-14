"""
Iterative Bayesian Hierarchical Source Parameter and Attenuation Decomposition Engine
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Union, Callable
from scipy.stats import t as student_t

from modules.source_params.spectral import convert_spectrum_domain

from .models import compute_source_spectrum
from .bayesian import (
    BayesianMCMCConfig,
    MCMCEventResult,
    run_event_mcmc
)

# Physical support of the station attenuation operator t* (seconds).
# Upper bound: kappa_0 above ~0.25 s is outside anything reported for crustal paths
# (Anderson & Hough 1984; Ktenidou et al. 2014). Used as PRIOR SUPPORT, not as a clip.
T_STAR_MAX_S: float = 0.25
# Reported when the stacked residual has no resolvable attenuation slope.
T_STAR_FLOOR_S: float = 0.0
# Below this, t* is not physically meaningful: reported crustal kappa_0 values are tens
# of milliseconds (Anderson & Hough 1984; Ktenidou et al. 2014), so anything under
# 0.1 ms is numerical dust from a near-perfect fit, not an attenuation measurement.
T_STAR_RESOLUTION_S: float = 1.0e-4
# Lowest quality factor admitted by the distance-dependent attenuation model.
Q_MIN_ADMISSIBLE: float = 10.0
# Support of a WHOLE-PATH t*_ij in the distance model. T_STAR_MAX_S bounds the site
# kappa_0; the path part R/(Q beta) reaches ~0.4 s at 400 km for Q ~ 300, so the
# event-level t* needs a wider support or distant events are truncated.
T_STAR_PATH_MAX_S: float = 2.0
# Floor on the t* prior standard deviation passed to the event sampler.
T_STAR_PRIOR_SD_FLOOR_S: float = 0.002


@dataclass(eq=False)
class IterationState:
    """Snapshot of results at a specific iteration k."""
    iteration_k: int
    t_star_j: float                     # Station attenuation operator (seconds)
    t_star_posterior_samples: Optional[np.ndarray] = None
    t_star_std: float = 0.0
    phase: str = "P"
    # Diagnostics of the weighted Student-t slope fit that produced t_star_j:
    # slope, slope_se, r_squared, rho_lag1, n_eff, dof, truncated_fraction, status_code.
    t_star_diagnostics: Dict[str, float] = field(default_factory=dict)
    
    # Event-level results at this iteration: event_id -> MCMCEventResult
    event_results: Dict[str, MCMCEventResult] = field(default_factory=dict)
    
    # Residuals: event_id -> array of log10 residuals
    event_residuals: Dict[str, np.ndarray] = field(default_factory=dict)
    
    # Station stacked residual curve (unattenuated: log10 V_obs - log10 S)
    f_common: np.ndarray = field(default_factory=lambda: np.array([]))
    stacked_residual: np.ndarray = field(default_factory=lambda: np.array([]))
    stacked_residual_std: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # Decoupled station site residual curve (post-fit: log10 V_obs - log10 V_syn)
    stacked_site_residual: np.ndarray = field(default_factory=lambda: np.array([]))
    stacked_site_residual_std: np.ndarray = field(default_factory=lambda: np.array([]))
    event_site_residuals: Dict[str, np.ndarray] = field(default_factory=dict)
    
    # Attenuation model actually used at this iteration ("station" or "distance").
    # In "distance" mode t*_ij = kappa_0 + R_ij / (Q beta) and t_star_j above is the
    # station-average t* used by the station-model figures; kappa0_s is the site intercept.
    attenuation_model: str = "station"
    kappa0_s: float = float("nan")
    kappa0_std: float = float("nan")
    kappa0_samples: Optional[np.ndarray] = None
    # joint draws of (kappa_0 [s], p = 1/(Q beta) [s/km]) and the per-event apparent t*
    # used in the regression - for the t*-versus-distance figure
    tstar_regression_samples: Optional[np.ndarray] = None
    attenuation_per_event: Optional[pd.DataFrame] = None
    # Output of q_invariance.estimate_q_fc_invariance (c-versus-Q curves, bootstrap)
    q_invariance: Optional[Dict[str, object]] = None
    q_median: float = float("nan")
    q_p16: float = float("nan")
    q_p84: float = float("nan")
    event_t_star: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    attenuation_diagnostics: Dict[str, float] = field(default_factory=dict)

    # Convergence metrics relative to (k-1)
    max_delta_fc: float = 1.0
    max_delta_M0: float = 1.0
    mean_delta_fc: float = 1.0
    converged: bool = False
    # Stopping-rule quantities (convergence_rule="station")
    rel_delta_t_star: float = float("nan")        # |t*_k - t*_(k-1)| / t*_(k-1)
    median_delta_fc_well: float = float("nan")    # median over well-identified events
    median_delta_M0_well: float = float("nan")
    n_well_identified: int = 0
    worst_event: str = ""                          # event with the largest |dfc| or |dM0|


def _pct(samples, q, nd):
    """Percentile of posterior samples, rounded; NaN when there are none."""
    a = np.asarray(samples if samples is not None else [], float)
    a = a[np.isfinite(a)]
    return round(float(np.percentile(a, q)), nd) if a.size else float("nan")


@dataclass(eq=False)
class InversionResult:
    """Complete summary of the iterative decomposition."""
    station_id: str
    phase: str
    model_type: str
    iterations: List[IterationState]
    final_iteration_k: int
    converged: bool
    
    # Converged station attenuation
    final_t_star: float
    final_t_star_std: float
    final_t_star_samples: np.ndarray
    
    # Decoupled station site response K(f)
    f_site: np.ndarray
    site_amplification_K: np.ndarray
    site_amplification_K_p16: np.ndarray
    site_amplification_K_p84: np.ndarray
    kappa_0_ms: float
    
    # Final event summary dataframe
    summary_df: pd.DataFrame
    
    # Initial Pass 0 snapshot for direct comparison
    pass_0_state: IterationState

    # ---- distance-dependent attenuation, t* propagation and distance diagnostics ----
    attenuation_model: str = "station"
    # True only when kappa_0 was separated from the path term (distance model).
    kappa0_is_site_only: bool = False
    kappa_0_ms_p16: float = float("nan")
    kappa_0_ms_p84: float = float("nan")
    # Station-average quality factor from the distance model (frequency-independent).
    Q_station: float = float("nan")
    Q_station_p16: float = float("nan")
    Q_station_p84: float = float("nan")
    propagated_t_star_uncertainty: bool = False
    distance_diagnostic: Dict[str, object] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    # Reference band in which K(f) is set to 1 on average
    site_reference_band: Optional[Tuple[float, float]] = None
    site_reference_offset_log10: float = 0.0
    # Fitted band and physics, so figures can draw the resolution limits
    fmin: float = 0.4
    fmax: float = 40.0
    physics_params: Dict[str, float] = field(default_factory=dict)
    # Resolution of the attenuation model: "resolved", "lower_bound"/"upper_bound",
    # "unresolved"; see resolution_notes for the reason.
    Q_resolution: str = ""
    kappa0_resolution: str = ""
    resolution_notes: List[str] = field(default_factory=list)
    # Between-event scatter of the apparent t* about the distance model (seconds)
    tau_t_star_s: float = float("nan")


class IterativeBayesianInversion:
    """
    Iterative Bayesian Spectral Decomposition Algorithm:
    Untangles source corner frequency (fc), low frequency plateau (Omega0),
    path/site attenuation (t*), and site response (K(f)).
    """
    def __init__(
        self,
        station_id: str,
        events: List[Dict[str, Union[str, np.ndarray, float]]],
        phase: str = "S",
        mcmc_config: Optional[BayesianMCMCConfig] = None,
        physics_params: Optional[Dict[str, float]] = None,
        max_iterations: int = 6,
        convergence_tolerance: float = 0.05,
        hf_fit_min_freq: float = 6.0,
        fmin: float = 0.4,
        fmax: float = 40.0,
        attenuation_model: str = "auto",
        propagate_t_star_uncertainty: bool = True,
        site_reference_band: Optional[Tuple[float, float]] = (0.5, 1.5),
        q_estimator: str = "fc_invariance",
        t_star_propagation: str = "imputation",
        q_bootstrap: int = 100,
        convergence_rule: str = "station",
    ):
        """
        attenuation_model
            "station"  - one t* for all events at the station. Valid only when
                         the events are at similar distances; t* is then path + site.
            "distance" - t*_ij = kappa_0 + R_ij / (Q beta): kappa_0 is the site
                         intercept and Q a station-average quality factor.
            "auto"     - "distance" when >= 5 events and R_max / R_min >= 2, else "station".
        propagate_t_star_uncertainty, t_star_propagation
            Carry the t* uncertainty of the station model into fc, M0 and stress drop
            "imputation" (default): refit each event at three t* values
            (Gauss-Hermite nodes) and pool the posteriors - the event's own spectrum does
            not re-estimate t*, which it cannot do without trading t* against fc.
            "joint": sample t* with (Omega0, fc) under the station prior (for comparison;
            it re-opens the fc-t* trade-off for distant, low-SNR events).
        q_estimator
            "fc_invariance" (default) - Q is the value for which the corrected corner
                frequencies show no trend with distance at fixed Mw (q_invariance.py).
            "residual_slope" - Q from the regression of per-event residual slopes on
                distance. Biased towards weak attenuation when fc is fitted freely
                (the source absorbs the attenuation); kept for comparison.
        site_reference_band
            (f_lo, f_hi) in Hz: K(f) is scaled to unity on average over this band (for a
            single station). None leaves K(f) unreferenced. Without a second (reference)
            station this is a declared convention, not an absolute site amplification.
        """
        self.station_id = station_id
        self.events = events
        self.phase = phase
        self.mcmc_config = mcmc_config if mcmc_config is not None else BayesianMCMCConfig()
        self.physics_params = physics_params if physics_params is not None else {
            'rho': 2700.0,
            # Phase velocity at the source used in M0 = 4*pi*rho*c^3*R*Omega0/(F*S)
            'beta': 3500.0 if phase == "S" else 6000.0,
            # Boore & Boatwright (1984) RMS radiation-pattern factors
            'F': 0.63 if phase == "S" else 0.52,
            'rp': 1.0,
            'part': 1.0,
            # Source-radius constant: 0.37 for S (Brune 1970/1971), 0.32 for P
            # (Madariaga 1976).
            'kc': 0.37 if phase == "S" else 0.32,
            # Free-surface amplification for a surface receiver (Aki & Richards 2002).
            'free_surface': 2.0,
            # The Brune source radius r = kc*beta/fc is defined with the SHEAR
            # velocity even when fc is measured on P waves.
            'beta_radius': 3500.0,
        }
        self.max_iterations = max_iterations
        self.convergence_tolerance = convergence_tolerance
        # "station" (default): converged when the station attenuation term has
        #   stopped changing (|dt*|/t* < tolerance, or |dt*| < 0.25 of its posterior SD) AND
        #   the MEDIAN relative change of fc and of M0 over the well-identified events is
        #   below the tolerance.  The event medians are Monte Carlo estimates, so a test on
        #   the single worst event can fail on sampling noise of a poorly constrained event
        #   while nothing systematic changes; the largest change is still recorded.
        # "max_all": every event's |dfc| and |dM0| < tolerance.
        self.convergence_rule = str(convergence_rule or "station").lower()
        self.hf_fit_min_freq = hf_fit_min_freq
        self.fmin = fmin
        self.fmax = fmax
        self.attenuation_model = str(attenuation_model or "auto").lower()
        self.propagate_t_star_uncertainty = bool(propagate_t_star_uncertainty)
        self.site_reference_band = tuple(site_reference_band) if site_reference_band else None
        self.q_estimator = str(q_estimator or "fc_invariance").lower()
        self.t_star_propagation = str(t_star_propagation or "imputation").lower()
        self.q_bootstrap = int(q_bootstrap)
        self._q_inv = None
        self.notes: List[str] = []
        
        # State tracking
        self.iteration_history: List[IterationState] = []
        # Diagnostics from the most recent fit_station_attenuation() call.
        self.last_tstar_diagnostics: Dict[str, float] = {}
        
    def _prepare_event_data(self, ev: Dict[str, Union[str, np.ndarray, float]]) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
        f = np.asarray(ev["freqs"], dtype=float)
        v = np.asarray(ev["spec"], dtype=float)
        dist_km = float(ev.get("dist_km", 10.0))

        # The forward model (compute_source_spectrum) is a VELOCITY spectrum,
        # V(f) = 2*pi*f*Omega0/(1+(f/fc)^n). Spectra arriving from the analysis tab
        # carry whatever motion domain the user selected there.
        #
        # The payload declares its domain and is converted here; fitting a
        # displacement spectrum with the velocity model would mismatch it by ~2*pi*f.
        domain = str(ev.get("domain", "Velocity"))
        if not domain.strip().lower().startswith("vel"):
            v = convert_spectrum_domain(f, v, from_domain=domain, to_domain="Velocity")
        
        noise_spec = ev.get("noise_spec", None)
        noise_f = ev.get("noise_freqs", None)
        
        # Interpolate noise to signal frequencies if needed
        noise_sigma = None
        if noise_spec is not None and noise_f is not None and len(noise_spec) > 3:
            noise_interp = np.interp(f, noise_f, noise_spec, left=noise_spec[0], right=noise_spec[-1])
            noise_sigma = noise_interp / np.maximum(v, 1e-30)
            
        mask = (f >= self.fmin) & (f <= self.fmax) & (v > 0) & np.isfinite(v) & np.isfinite(f)
        f_clean = f[mask]
        v_clean = v[mask]
        n_clean = noise_sigma[mask] if noise_sigma is not None else None
        
        return f_clean, v_clean, n_clean, dist_km

    def fit_station_attenuation(
        self,
        f_common: np.ndarray,
        stacked_residual: np.ndarray,
        stacked_std: Optional[np.ndarray] = None,
        n_draws: int = 4000,
        t_star_max: float = T_STAR_MAX_S,
    ) -> Tuple[float, float, np.ndarray]:
        """
        Posterior for the station attenuation operator t* from the high-frequency
        stacked log-residual.

        Model
        -----
        Whole-path attenuation multiplies the spectrum by exp(-pi f t*), so in base-10
        log the stacked residual is linear in frequency:

            R(f) = a + b f,     b = -pi t* / ln(10)                              (1)

        which is the kappa/t* slope form of Anderson & Hough (1984).

        Inference
        ---------
        Weighted least squares with weights w_i = 1/sigma_i^2 taken from the
        across-event scatter of the stack. Under a Gaussian likelihood with unknown
        noise scale and the standard reference prior p(a, b, s) proportional to 1/s,
        the marginal posterior of the slope is Student-t (Gelman et al., Bayesian Data
        Analysis, 3rd ed., Sec. 14.2):

            b | R ~ t_nu( b_hat, s^2 [X' W X]^-1_bb )                           (2)

        Stacked spectral residuals are smooth in frequency and therefore serially
        correlated, so the nominal n-2 degrees of freedom overstate the information
        content. The lag-1 autocorrelation rho of the weighted residuals is used to
        form an effective sample size

            n_eff = n (1 - rho) / (1 + rho)                                      (3)

        (Bartlett 1935; Bayley & Hammersley 1946), and both the degrees of freedom and
        the slope variance are corrected accordingly.

        Positivity and the physical upper bound are imposed as prior SUPPORT and
        enforced by rejection, not by clipping.

        Clipping would move probability mass onto the boundary and understate the
        spread there.

        Returns
        -------
        (t_star_median, t_star_std, posterior_samples)

        Detailed diagnostics for the most recent call are stored on
        ``self.last_tstar_diagnostics``.
        """
        finite = np.isfinite(stacked_residual)
        hf_mask = (f_common >= self.hf_fit_min_freq) & (f_common <= self.fmax) & finite
        if np.sum(hf_mask) < 4:
            hf_mask = (f_common >= f_common[len(f_common) // 3]) & finite

        f_hf = np.asarray(f_common[hf_mask], dtype=float)
        r_hf = np.asarray(stacked_residual[hf_mask], dtype=float)
        n = f_hf.size

        diag: Dict[str, float] = {"n_points": float(n)}

        if n < 3:
            # Not enough of the band survives to estimate a slope at all.
            diag.update({"status_code": 1.0, "r_squared": np.nan, "n_eff": float(n),
                         "truncated_fraction": np.nan, "rho_lag1": np.nan})
            self.last_tstar_diagnostics = diag
            t_samples = np.full(int(n_draws), T_STAR_FLOOR_S)
            return T_STAR_FLOOR_S, 0.0, t_samples

        # --- weights ------------------------------------------------------------
        if stacked_std is not None:
            s_hf = np.asarray(stacked_std, dtype=float)[hf_mask]
            ok = np.isfinite(s_hf) & (s_hf > 0)
            if np.count_nonzero(ok) >= max(3, n // 2):
                floor = float(np.median(s_hf[ok])) * 1e-3
                w = 1.0 / np.maximum(np.where(ok, s_hf, np.median(s_hf[ok])), floor) ** 2
            else:
                w = np.ones(n)
        else:
            w = np.ones(n)
        w = w / np.mean(w)  # scale-free; s^2 below absorbs the overall level

        # --- weighted least squares --------------------------------------------
        X = np.column_stack([np.ones(n), f_hf])
        XtW = X.T * w
        XtWX = XtW @ X
        try:
            C = np.linalg.inv(XtWX)
        except np.linalg.LinAlgError:
            C = np.linalg.pinv(XtWX)
        beta_hat = C @ (XtW @ r_hf)
        resid = r_hf - X @ beta_hat

        dof = max(n - 2, 1)
        s2 = float(np.sum(w * resid ** 2) / dof)

        # --- serial-correlation correction (Eq. 3) ------------------------------
        rw = resid * np.sqrt(w)
        rw = rw - rw.mean()
        denom = float(np.sum(rw ** 2))
        rho = float(np.sum(rw[:-1] * rw[1:]) / denom) if denom > 0 and n > 3 else 0.0
        rho = float(np.clip(rho, 0.0, 0.95))          # only positive correlation inflates
        n_eff = n * (1.0 - rho) / (1.0 + rho)
        n_eff = float(np.clip(n_eff, 4.0, float(n)))
        nu = max(n_eff - 2.0, 1.0)
        var_inflation = n / n_eff

        var_b = max(s2 * float(C[1, 1]) * var_inflation, 1e-300)
        se_b = float(np.sqrt(var_b))
        b_hat = float(beta_hat[1])

        ss_tot = float(np.sum(w * (r_hf - np.average(r_hf, weights=w)) ** 2))
        r_squared = float(1.0 - np.sum(w * resid ** 2) / ss_tot) if ss_tot > 0 else np.nan

        # --- posterior draws, truncated to the physical support -----------------
        # b = -pi t* / ln(10)  =>  t* = -b ln(10) / pi
        k = np.log(10.0) / np.pi

        # Degenerate case: a perfect (zero-residual) fit gives se_b = 0, so the slope
        # posterior is a point mass. Handle it explicitly rather than letting the
        # sampler return floating-point dust around zero.
        if not np.isfinite(se_b) or se_b <= 0.0:
            t_point = -b_hat * k
            resolvable = T_STAR_RESOLUTION_S < t_point <= t_star_max
            t_val = float(t_point) if resolvable else T_STAR_FLOOR_S
            diag.update({
                "status_code": 0.0 if resolvable else 2.0,
                "slope": b_hat, "slope_se": 0.0, "r_squared": r_squared,
                "rho_lag1": rho, "n_eff": n_eff, "dof": nu,
                "truncated_fraction": 0.0 if resolvable else 1.0,
                "t_star_point": float(t_point),
            })
            self.last_tstar_diagnostics = diag
            return t_val, 0.0, np.full(int(n_draws), t_val)

        rng = np.random.default_rng()
        draws: list = []
        n_attempts = 0
        max_attempts = 60
        while sum(len(d) for d in draws) < n_draws and n_attempts < max_attempts:
            b_draw = b_hat + se_b * student_t.rvs(df=nu, size=int(n_draws), random_state=rng)
            t_draw = -b_draw * k
            keep = t_draw[(t_draw > 0.0) & (t_draw <= t_star_max)]
            if keep.size:
                draws.append(keep)
            n_attempts += 1

        accepted = np.concatenate(draws)[:n_draws] if draws else np.array([])
        # Fraction of the unconstrained posterior lying inside the physical support.
        # P(0 < t* <= t_max) = P(-t_max/k <= b < 0) under the Student-t slope posterior.
        if se_b > 0:
            p_hi = float(student_t.cdf((0.0 - b_hat) / se_b, df=nu))
            p_lo = float(student_t.cdf((-t_star_max / k - b_hat) / se_b, df=nu))
            p_in_support = max(p_hi - p_lo, 0.0)
        else:
            p_in_support = 1.0
        truncated_fraction = float(np.clip(1.0 - p_in_support, 0.0, 1.0))

        median_draw = float(np.median(accepted)) if accepted.size else 0.0
        if accepted.size < 32 or median_draw < T_STAR_RESOLUTION_S:
            # Essentially all posterior mass is at t* <= 0: the stacked residual has no
            # resolvable attenuation slope. Report the floor and say so, rather than
            # manufacturing a confident non-zero value by clipping.
            status = 2.0
            t_star_median = T_STAR_FLOOR_S
            t_star_std = 0.0
            t_samples = np.full(int(n_draws), T_STAR_FLOOR_S)
        else:
            status = 0.0
            t_samples = accepted
            t_star_median = float(np.median(t_samples))
            t_star_std = float(np.std(t_samples, ddof=1))

        diag.update({
            "status_code": status,          # 0 ok, 1 too few points, 2 no resolvable slope
            "slope": b_hat,
            "slope_se": se_b,
            "r_squared": r_squared,
            "rho_lag1": rho,
            "n_eff": n_eff,
            "dof": nu,
            "truncated_fraction": truncated_fraction,
            "t_star_point": float(-b_hat * k),
        })
        self.last_tstar_diagnostics = diag

        return t_star_median, t_star_std, t_samples

    # ------------------------------------------------------------------
    # Distance-dependent attenuation for a single station
    # ------------------------------------------------------------------
    def _event_distances(self) -> Dict[str, float]:
        out = {}
        for idx, ev in enumerate(self.events):
            out[str(ev.get("name", f"event_{idx+1}"))] = float(ev.get("dist_km", 10.0))
        return out

    def resolve_attenuation_model(self) -> str:
        mode = self.attenuation_model
        if mode in ("station", "distance"):
            return mode
        d = np.array(list(self._event_distances().values()), dtype=float)
        d = d[np.isfinite(d) & (d > 0)]
        if d.size >= 5 and d.max() / d.min() >= 2.0:
            return "distance"
        return "station"

    @staticmethod
    def _hf_slope(f: np.ndarray, r: np.ndarray) -> Tuple[float, float]:
        """OLS slope of a log10 residual vs frequency with lag-1 autocorrelation inflation."""
        n = f.size
        X = np.column_stack([np.ones(n), f])
        beta, *_ = np.linalg.lstsq(X, r, rcond=None)
        res = r - X @ beta
        dof = max(n - 2, 1)
        s2 = float(res @ res / dof)
        cov = s2 * np.linalg.pinv(X.T @ X)
        rc = res - res.mean()
        den = float(rc @ rc)
        rho = float(np.clip((rc[:-1] @ rc[1:]) / den, 0.0, 0.95)) if den > 0 and n > 3 else 0.0
        infl = (1.0 + rho) / (1.0 - rho)
        return float(beta[1]), float(np.sqrt(max(cov[1, 1] * infl, 1e-300)))

    @staticmethod
    def _wls(t: np.ndarray, se: np.ndarray, R: np.ndarray, tau2: float):
        w = 1.0 / (se ** 2 + tau2)
        X = np.column_stack([np.ones(t.size), R])
        XtW = X.T * w
        C = np.linalg.pinv(XtW @ X)
        b = C @ (XtW @ t)
        return b, C, w, X

    def fit_distance_attenuation(self, state_prev: "IterationState", n_draws: int = 4000) -> Dict[str, object]:
        """
        t*_i = kappa_0 + p R_i,   p = 1 / (Q beta)

        Each event's apparent t*_i is the high-frequency slope of its own unattenuated
        residual (log10 V_obs - log10 S). A random-effects weighted regression on distance
        (between-event scatter tau^2 by the method of moments) gives the site intercept
        kappa_0 and the path gradient p. Posterior draws are multivariate Student-t,
        truncated to kappa_0 in [0, T_STAR_MAX_S] and Q >= Q_MIN_ADMISSIBLE by rejection.
        """
        k10 = np.log(10.0) / np.pi
        beta_km = float(self.physics_params.get("beta", 3500.0)) / 1000.0
        p_max = 1.0 / (Q_MIN_ADMISSIBLE * beta_km)
        dist = self._event_distances()
        ids, t_obs, t_se, R = [], [], [], []
        for idx, ev in enumerate(self.events):
            ev_id = str(ev.get("name", f"event_{idx+1}"))
            r = state_prev.event_residuals.get(ev_id)
            if r is None:
                continue
            f_c = self._prepare_event_data(ev)[0]
            if f_c.size != np.asarray(r).size:
                continue
            m = (f_c >= self.hf_fit_min_freq) & (f_c <= self.fmax) & np.isfinite(r)
            if m.sum() < 4:
                continue
            b, se_b = self._hf_slope(f_c[m], np.asarray(r)[m])
            ids.append(ev_id); t_obs.append(-b * k10); t_se.append(se_b * k10); R.append(dist[ev_id])
        t_obs, t_se, R = np.array(t_obs), np.array(t_se), np.array(R)
        diag: Dict[str, float] = {"n_events_used": float(t_obs.size)}
        if t_obs.size < 5 or R.max() / max(R.min(), 1e-3) < 1.5:
            diag["status_code"] = 1.0
            return {"ok": False, "diagnostics": diag}

        tau2 = 0.0
        for _ in range(30):
            b, C, w, X = self._wls(t_obs, t_se, R, tau2)
            r = t_obs - X @ b
            q = float(np.sum(w * r ** 2))
            new = max(0.0, (q - (t_obs.size - 2)) / float(np.sum(w)))
            if abs(new - tau2) < 1e-10:
                break
            tau2 = new
        b, C, w, X = self._wls(t_obs, t_se, R, tau2)
        nu = max(t_obs.size - 2, 1)
        rng = np.random.default_rng()
        L = np.linalg.cholesky(C + 1e-14 * np.eye(2))
        acc = []
        for _ in range(40):
            z = rng.standard_normal((n_draws, 2)) @ L.T
            g = rng.chisquare(nu, size=(n_draws, 1)) / nu
            draw = b + z / np.sqrt(g)
            keep = (draw[:, 0] >= 0) & (draw[:, 0] <= T_STAR_MAX_S) & (draw[:, 1] >= 0) & (draw[:, 1] <= p_max)
            if keep.any():
                acc.append(draw[keep])
            if sum(a.shape[0] for a in acc) >= n_draws:
                break
        if acc:
            draws = np.concatenate(acc)[:n_draws]
            status = 0.0 if draws.shape[0] >= 200 else 3.0
        else:
            draws = np.empty((0, 2))
            status = 3.0
        if draws.shape[0] < 200:
            # posterior mass almost entirely outside the physical support: report the
            # projection onto it with the unconstrained scale, and flag it.
            k0 = float(np.clip(b[0], 0.0, T_STAR_MAX_S)); pp = float(np.clip(b[1], 0.0, p_max))
            sd = np.sqrt(np.diag(C))
            draws = np.column_stack([
                np.clip(k0 + sd[0] * rng.standard_normal(n_draws), 0.0, T_STAR_MAX_S),
                np.clip(pp + sd[1] * rng.standard_normal(n_draws), 0.0, p_max)])
        kappa_s, p_s = draws[:, 0], draws[:, 1]

        dist_all = dist
        ev_t, loo = {}, {}
        for ev_id, Ri in dist_all.items():
            ti = kappa_s + p_s * Ri
            ev_t[ev_id] = (float(np.median(ti)), float(np.sqrt(np.var(ti) + tau2)))
            if ev_id in ids and t_obs.size >= 6:
                keep = np.array([e != ev_id for e in ids])
                b_l, C_l, _, _ = self._wls(t_obs[keep], t_se[keep], R[keep], tau2)
            else:
                b_l, C_l = b, C
            x = np.array([1.0, Ri])
            mu = float(np.clip(x @ b_l, 0.0, T_STAR_PATH_MAX_S))
            sd = float(np.sqrt(max(x @ C_l @ x, 0.0) + tau2))
            loo[ev_id] = (mu, max(sd, T_STAR_PRIOR_SD_FLOOR_S))
        with np.errstate(divide="ignore"):
            q_s = 1.0 / (np.maximum(p_s, 1e-12) * beta_km)
        R_med = float(np.median(list(dist_all.values())))
        t_station = kappa_s + p_s * R_med
        resid = t_obs - X @ b
        ss_tot = float(np.sum(w * (t_obs - np.average(t_obs, weights=w)) ** 2))
        diag.update({"status_code": status, "tau_s": float(np.sqrt(tau2)),
                     "kappa0_hat_s": float(b[0]), "p_hat_s_per_km": float(b[1]),
                     "r_squared": float(1 - np.sum(w * resid ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
                     "R_min_km": float(R.min()), "R_max_km": float(R.max())})
        per_event_df = pd.DataFrame({"event_id": ids, "R_km": R, "t_star_apparent_s": t_obs,
                                     "t_star_se_s": t_se})
        diag.update({"Q_residual_slope": float(np.median(q_s)), "kappa0_residual_slope_s": float(np.median(kappa_s)),
                     "q_estimator": "residual_slope"})

        if self.q_estimator == "fc_invariance":
            inv = self.q_from_fc_invariance()
            if inv.get("status") == "ok" and np.asarray(inv.get("Q_boot", [])).size >= 5:
                rng_i = np.random.default_rng(1)
                pick = rng_i.integers(0, len(inv["Q_boot"]), n_draws)
                q_s = np.asarray(inv["Q_boot"], float)[pick]
                kappa_s = np.asarray(inv["kappa0_boot"], float)[pick]
                # point estimate at the centre, bootstrap spread for the uncertainty
                q_s = q_s * (inv["Q"] / np.median(q_s))
                kappa_s = kappa_s - np.median(kappa_s) + inv["kappa0"]
                kappa_s = np.clip(kappa_s, 0.0, T_STAR_MAX_S)
                p_s = 1.0 / (q_s * beta_km)
                ev_t, loo = {}, {}
                for ev_id, Ri in dist_all.items():
                    ti = kappa_s + p_s * Ri
                    mu, sd = float(np.median(ti)), float(np.std(ti))
                    # event-specific path deviations are not resolved by a single station:
                    # allow 10 % of the predicted t* on top of the bootstrap spread (a wider prior lets
                    # fc and t* trade off freely inside one event and produces implausible corners)
                    sd = float(np.sqrt(sd ** 2 + (0.1 * mu) ** 2 + T_STAR_PRIOR_SD_FLOOR_S ** 2))
                    ev_t[ev_id] = (mu, sd)
                    loo[ev_id] = (float(np.clip(mu, 0.0, T_STAR_PATH_MAX_S)), sd)
                t_station = kappa_s + p_s * R_med
                diag.update({"q_estimator": "fc_invariance", "kappa0_hat_s": float(inv["kappa0"]),
                             "p_hat_s_per_km": float(1.0 / (inv["Q"] * beta_km)),
                             "Q_fc_invariance": float(inv["Q"]), "Q_fc_invariance_p16": inv["Q_p16"],
                             "Q_fc_invariance_p84": inv["Q_p84"], "n_events_q": float(inv["n_events"]),
                             "bootstrap_success": inv["boot_success"]})
            else:
                note = ("Q from corner-frequency distance invariance could not be determined "
                        f"({inv.get('status')}); fell back to the residual-slope estimate, which is biased "
                        "towards weak attenuation when fc is free.")
                if note not in self.notes:
                    self.notes.append(note)
        return {"ok": True, "kappa_samples": kappa_s, "p_samples": p_s, "q_samples": q_s,
                "event_t_star": ev_t, "loo_prior": loo, "t_station_samples": t_station,
                "per_event": per_event_df,
                "q_invariance": getattr(self, "_q_inv", None),
                "diagnostics": diag}

    def q_from_fc_invariance(self) -> Dict[str, object]:
        """Q (and kappa_0) from the requirement that fc does not depend on distance (cached)."""
        if getattr(self, "_q_inv", None) is not None:
            return self._q_inv
        from .q_invariance import estimate_q_fc_invariance
        F, S, N, R = [], [], [], []
        for ev in self.events:
            f, v, _, dist = self._prepare_event_data(ev)
            F.append(f); S.append(v); R.append(dist)
            ns, nf = ev.get("noise_spec"), ev.get("noise_freqs")
            if ns is not None and len(ns) > 3:
                nf = np.asarray(nf if nf is not None else ev["freqs"], float)
                N.append(np.interp(f, nf, np.asarray(ns, float)))
            else:
                N.append(None)
        beta_km = float(self.physics_params.get("beta", 3500.0)) / 1000.0
        self._q_inv = estimate_q_fc_invariance(
            F, S, R, self.physics_params, beta_km, self.fmin, self.fmax,
            noise_list=N if any(n is not None for n in N) else None, n_boot=self.q_bootstrap)
        return self._q_inv

    def _imputation_pass(self, state: "IterationState", ev_prior: Dict[str, Tuple[float, float]],
                         t_max: float) -> None:
        """
        Propagate t* uncertainty by multiple imputation ("cut" of the feedback).

        Why not sample t* jointly with (Omega0, fc) for each event? A single spectrum cannot
        separate fc from t* (both steepen the high-frequency fall-off). Letting each event
        update its own t* re-opens exactly that trade-off: on HAQS the far events moved
        their t* 30 % below the station model and their fc 40 % lower, re-creating the
        distance trend the station model had removed. Here t* is treated as known up to its
        station-model uncertainty (mean mu, sd sigma) and is NOT informed by the event's own
        spectrum: the source is refitted at the three Gauss-Hermite nodes mu and
        mu +/- sqrt(3) sigma, and the posterior samples are pooled with weights 2/3, 1/6,
        1/6. The pooled posterior is the source posterior marginalised over the t*
        uncertainty (to the accuracy of a 3-point quadrature).
        """
        nodes_w = ((0.0, 2.0 / 3.0), (np.sqrt(3.0), 1.0 / 6.0), (-np.sqrt(3.0), 1.0 / 6.0))
        rng = np.random.default_rng(0)
        new_results: Dict[str, MCMCEventResult] = {}
        new_t: Dict[str, Tuple[float, float]] = {}
        for idx, ev in enumerate(self.events):
            ev_id = str(ev.get("name", f"event_{idx+1}"))
            base = state.event_results.get(ev_id)
            if base is None:
                continue
            f_clean, v_clean, n_clean, dist_km = self._prepare_event_data(ev)
            mu, sd = ev_prior.get(ev_id, (float(state.t_star_j), T_STAR_PRIOR_SD_FLOOR_S))
            runs = []
            for z, w in nodes_w:
                t_node = float(np.clip(mu + z * sd, 0.0, t_max))
                r = run_event_mcmc(
                    event_id=ev_id, f=f_clean, v_obs=v_clean * np.exp(np.pi * f_clean * t_node),
                    dist_km=dist_km, config=self.mcmc_config, noise_sigma=n_clean,
                    physics_params=self.physics_params,
                    initial_guess=(base.omega0_median, base.fc_median, base.sigma_e_median),
                    raw_v_obs=v_clean)
                runs.append((r, w, t_node))
            n_tot = min(len(r.fc_samples) if hasattr(r, "fc_samples") else r.samples.shape[0] for r, _, _ in runs)
            picks = []
            for r, w, _ in runs:
                k = max(1, int(round(w * n_tot)))
                picks.append(rng.choice(r.samples.shape[0], size=k, replace=False if k <= r.samples.shape[0] else True))
            center = runs[0][0]
            cat = lambda attr: np.concatenate([np.asarray(getattr(r, attr))[p] for (r, _, _), p in zip(runs, picks)])
            samples = np.concatenate([r.samples[p] for (r, _, _), p in zip(runs, picks)])
            fc_s = np.exp(samples[:, 1])
            om_s = np.exp(samples[:, 0])
            M0_s, Mw_s = cat("M0_samples"), cat("Mw_samples")
            sd_s, rad_s = cat("stress_drop_samples"), cat("radius_samples")
            pc = lambda a, q: float(np.percentile(a, q))
            center.samples = samples
            center.ln_omega0_median = float(np.median(samples[:, 0])); center.ln_omega0_std = float(np.std(samples[:, 0]))
            center.omega0_median, center.omega0_p16, center.omega0_p84 = pc(om_s, 50), pc(om_s, 16), pc(om_s, 84)
            center.ln_fc_median = float(np.median(samples[:, 1])); center.ln_fc_std = float(np.std(samples[:, 1]))
            center.fc_median, center.fc_p16, center.fc_p84 = pc(fc_s, 50), pc(fc_s, 16), pc(fc_s, 84)
            center.M0_samples, center.M0_median, center.M0_p16, center.M0_p84 = M0_s, pc(M0_s, 50), pc(M0_s, 16), pc(M0_s, 84)
            center.Mw_samples, center.Mw_median, center.Mw_p16, center.Mw_p84 = Mw_s, pc(Mw_s, 50), pc(Mw_s, 16), pc(Mw_s, 84)
            center.stress_drop_samples = sd_s
            center.stress_drop_median, center.stress_drop_p16, center.stress_drop_p84 = pc(sd_s, 50), pc(sd_s, 16), pc(sd_s, 84)
            center.radius_samples, center.radius_median = rad_s, pc(rad_s, 50)
            center.t_star_samples = np.array([t for _, _, t in runs])
            center.t_star_median, center.t_star_std = float(mu), float(sd)
            center.t_star_prior = (float(mu), float(sd))
            new_results[ev_id] = center
            new_t[ev_id] = (float(mu), float(sd))
        state.event_results.update(new_results)
        state.event_t_star.update(new_t)

    # ------------------------------------------------------------------
    # How well the geometry resolves the attenuation model
    # ------------------------------------------------------------------
    # A station only separates the site term kappa_0 from the path term R/(Q beta) when its
    # events span a wide distance range AND reach close in. With all events beyond ~100 km
    # the curve of the fc-distance slope against Q is flat, so Q has a lower bound only and
    # kappa_0 has an upper bound only. These thresholds are reported with every result.
    Q_RATIO_MAX = 3.0            # Q 84% / Q 16% above this -> lower bound only
    KAPPA_R_MIN_KM = 60.0        # need at least one event closer than this for kappa_0
    KAPPA_WIDTH_MAX_MS = 20.0    # 16-84 % width above this -> upper bound only
    DIST_RATIO_MIN = 3.0

    def _resolution_status(self, state: "IterationState", dist_map: Dict[str, float]):
        notes: List[str] = []
        d = np.array([v for v in dist_map.values() if np.isfinite(v) and v > 0], dtype=float)
        r_min, r_max = (float(d.min()), float(d.max())) if d.size else (np.nan, np.nan)
        ratio = r_max / r_min if d.size and r_min > 0 else np.nan
        if state.attenuation_model != "distance" or not np.isfinite(state.q_median):
            return "not_applicable", "not_applicable", notes
        q16, q84 = state.q_p16, state.q_p84
        q_ratio = q84 / q16 if (np.isfinite(q16) and q16 > 0 and np.isfinite(q84)) else np.inf
        if not np.isfinite(state.q_median):
            res_q = "unresolved"
        elif q_ratio <= self.Q_RATIO_MAX and ratio >= self.DIST_RATIO_MIN:
            res_q = "resolved"
        elif q_ratio <= self.Q_RATIO_MAX:
            res_q = "resolved (narrow distance range)"
        else:
            res_q = "lower_bound"
            notes.append(f"Quality factor Q is not resolved at this station (16-84 % range "
                         f"{q16:.0f}-{q84:.0f}, distance ratio {ratio:.1f}): report it as Q >= {q16:.0f}, "
                         "not as a measurement.")
        k_s = state.kappa0_samples
        k16 = float(np.percentile(k_s, 16)) * 1000.0 if k_s is not None and len(k_s) else np.nan
        k84 = float(np.percentile(k_s, 84)) * 1000.0 if k_s is not None and len(k_s) else np.nan
        width = k84 - k16 if np.isfinite(k16) and np.isfinite(k84) else np.inf
        if r_min > self.KAPPA_R_MIN_KM or width > self.KAPPA_WIDTH_MAX_MS:
            res_k = "upper_bound"
            why = (f"nearest event is {r_min:.0f} km away" if r_min > self.KAPPA_R_MIN_KM
                   else f"16-84 % width is {width:.0f} ms")
            notes.append(f"Site decay kappa_0 is not resolved at this station ({why}): report it as "
                         f"kappa_0 <= {k84:.0f} ms.")
        else:
            res_k = "resolved"
        return res_q, res_k, notes

    def run_pass_0(self, progress_callback: Optional[Callable[[float, str], None]] = None) -> IterationState:
        """
        Pass 0: Initial Unattenuated Fit (t* = 0, n = 2).
        Computes apparent corner frequencies and initial biased residuals.
        """
        if progress_callback:
            progress_callback(0.05, f"Running Pass 0 (Biased baseline, {len(self.events)} events)...")
            
        event_results: Dict[str, MCMCEventResult] = {}
        event_residuals: Dict[str, np.ndarray] = {}
        
        # Create a common frequency grid for stacking using overlapping intersection
        # Prepared once per event.
        _prepared_f = [self._prepare_event_data(ev)[0] for ev in self.events]
        all_f = [fa for fa in _prepared_f if len(fa) > 0]
        if all_f:
            f_min_common = max(self.fmin, max(np.min(f) for f in all_f))
            f_max_common = min(self.fmax, min(np.max(f) for f in all_f))
            if f_min_common >= f_max_common:
                f_min_common = self.fmin
                f_max_common = self.fmax
        else:
            f_min_common, f_max_common = self.fmin, self.fmax
            
        f_common = np.logspace(np.log10(f_min_common), np.log10(f_max_common), num=80)
        
        res_matrix = []
        
        for idx, ev in enumerate(self.events):
            ev_id = str(ev.get("name", f"event_{idx+1}"))
            f_clean, v_clean, n_clean, dist_km = self._prepare_event_data(ev)
            
            # Run MCMC on raw uncorrected spectrum (t* = 0)
            res = run_event_mcmc(
                event_id=ev_id,
                f=f_clean,
                v_obs=v_clean,
                dist_km=dist_km,
                config=self.mcmc_config,
                noise_sigma=n_clean,
                physics_params=self.physics_params
            )
            event_results[ev_id] = res
            
            # Compute log10 residual: log10 V_obs(f) - log10 S_model(f)
            v_model = compute_source_spectrum(f_clean, res.omega0_median, res.fc_median, model_type=self.mcmc_config.model_type)
            res_ev = np.log10(np.maximum(v_clean, 1e-30)) - np.log10(np.maximum(v_model, 1e-30))
            event_residuals[ev_id] = res_ev
            
            # Interpolate residual onto common grid safely
            res_interp = np.interp(f_common, f_clean, res_ev, left=res_ev[0] if len(res_ev) > 0 else 0.0, right=res_ev[-1] if len(res_ev) > 0 else 0.0)
            res_matrix.append(res_interp)
            
            if progress_callback:
                frac = 0.05 + 0.20 * (idx + 1) / len(self.events)
                progress_callback(frac, f"Pass 0: Completed event {idx+1}/{len(self.events)}")
                
        # Stack residuals across all events
        res_matrix = np.array(res_matrix)
        stacked_res = np.nanmedian(res_matrix, axis=0)
        stacked_std = np.nanstd(res_matrix, axis=0)
        
        state_0 = IterationState(
            iteration_k=0,
            t_star_j=0.0,
            t_star_posterior_samples=np.zeros(500),
            t_star_std=0.0,
            event_results=event_results,
            event_residuals=event_residuals,
            event_site_residuals=event_residuals,
            f_common=f_common,
            stacked_residual=stacked_res,
            stacked_residual_std=stacked_std,
            stacked_site_residual=stacked_res,
            stacked_site_residual_std=stacked_std,
            max_delta_fc=1.0,
            max_delta_M0=1.0,
            converged=False,
            phase=self.phase
        )
        
        self.iteration_history.append(state_0)
        return state_0

    def run_full_inversion(
        self,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> InversionResult:
        """
        Execute the full Iterative Bayesian Decomposition Loop (Pass 0 -> Iteration 1..K_max).
        """
        # Step 1: Run Pass 0 if not already run
        if not self.iteration_history:
            state_prev = self.run_pass_0(progress_callback=progress_callback)
        else:
            state_prev = self.iteration_history[0]
            
        f_common = state_prev.f_common
        
        # Iteration Loop
        for k in range(1, self.max_iterations + 1):
            if progress_callback:
                p_base = 0.25 + 0.70 * (k - 1) / self.max_iterations
                progress_callback(p_base, f"Iteration {k}/{self.max_iterations}: Estimating station attenuation t*...")
                
            # Step A: station attenuation. "distance" mode fits
            # t*_ij = kappa_0 + R_ij/(Q beta); "station" mode keeps one t* per station.
            mode = self.resolve_attenuation_model()
            att = self.fit_distance_attenuation(state_prev) if mode == "distance" else {"ok": False}
            if mode == "distance" and not att["ok"]:
                mode = "station"
                note = ("Distance-dependent attenuation could not be fitted (too few events with a "
                        "usable high-frequency band or too narrow a distance range); fell back to one t* "
                        "per station.")
                if note not in self.notes:
                    self.notes.append(note)
            if mode == "distance":
                t_samples_k = att["t_station_samples"]
                t_star_k = float(np.median(t_samples_k))
                t_star_std_k = float(np.std(t_samples_k))
                ev_tstar = att["event_t_star"]
                ev_prior = att["loo_prior"]
                self.last_tstar_diagnostics = dict(att["diagnostics"])
            else:
                # stacked_residual_std is the across-event scatter at each frequency; it is
                # used as the WLS weight.
                t_star_k, t_star_std_k, t_samples_k = self.fit_station_attenuation(
                    f_common=f_common,
                    stacked_residual=state_prev.stacked_residual,
                    stacked_std=state_prev.stacked_residual_std
                )
                ev_tstar = {str(ev.get("name", f"event_{i+1}")): (t_star_k, t_star_std_k)
                            for i, ev in enumerate(self.events)}
                sd_prior = max(t_star_std_k, 0.1 * t_star_k, T_STAR_PRIOR_SD_FLOOR_S)
                ev_prior = {k: (t_star_k, sd_prior) for k in ev_tstar}
            event_t_used: Dict[str, Tuple[float, float]] = {}

            # Step B: Correct each event spectrum with t*_j and re-invert
            event_results_k: Dict[str, MCMCEventResult] = {}
            event_residuals_k: Dict[str, np.ndarray] = {}
            event_site_residuals_k: Dict[str, np.ndarray] = {}
            res_matrix_k = []
            res_site_matrix_k = []
            
            delta_fc_list = []
            delta_M0_list = []
            delta_ids: List[str] = []
            delta_well: List[bool] = []
            
            for idx, ev in enumerate(self.events):
                ev_id = str(ev.get("name", f"event_{idx+1}"))
                f_clean, v_clean, n_clean, dist_km = self._prepare_event_data(ev)
                
                # Warm-start initial guess from previous iteration
                prev_ev = state_prev.event_results.get(ev_id)
                init_guess = (prev_ev.omega0_median, prev_ev.fc_median, prev_ev.sigma_e_median) if prev_ev else None
                t_i = float(ev_tstar.get(ev_id, (t_star_k, t_star_std_k))[0])

                if self.propagate_t_star_uncertainty and self.t_star_propagation == "joint":
                    # Sample t* jointly with the source, prior from the station model
                    res_k = run_event_mcmc(
                        event_id=ev_id, f=f_clean, v_obs=v_clean, dist_km=dist_km,
                        config=self.mcmc_config, noise_sigma=n_clean,
                        physics_params=self.physics_params, initial_guess=init_guess,
                        raw_v_obs=v_clean, t_star_prior=ev_prior.get(ev_id, (t_i, T_STAR_PRIOR_SD_FLOOR_S)),
                        t_star_max=T_STAR_PATH_MAX_S if mode == "distance" else T_STAR_MAX_S,
                    )
                    t_used = float(res_k.t_star_median)
                    event_t_used[ev_id] = (t_used, float(res_k.t_star_std))
                else:
                    # Correct velocity spectrum for attenuation: V_corr = V_obs exp(pi f t*)
                    v_corr = v_clean * np.exp(np.pi * f_clean * t_i)
                    res_k = run_event_mcmc(
                        event_id=ev_id,
                        f=f_clean,
                        v_obs=v_corr,
                        dist_km=dist_km,
                        config=self.mcmc_config,
                        noise_sigma=n_clean,
                        physics_params=self.physics_params,
                        initial_guess=init_guess,
                        raw_v_obs=v_clean
                    )
                    t_used = t_i
                    event_t_used[ev_id] = tuple(ev_tstar.get(ev_id, (t_i, t_star_std_k)))
                event_results_k[ev_id] = res_k
                
                # 1. Unattenuated residual relative to raw observed spectrum and unattenuated source model S_k(f):
                # R_ij(f) = log10(V_obs) - log10(S_k)  --> contains linear attenuation slope -pi*f*t*/ln(10)
                v_mod_src = compute_source_spectrum(f_clean, res_k.omega0_median, res_k.fc_median, model_type=self.mcmc_config.model_type)
                res_ev_k = np.log10(np.maximum(v_clean, 1e-30)) - np.log10(np.maximum(v_mod_src, 1e-30))
                event_residuals_k[ev_id] = res_ev_k
                
                # 2. Post-fit site residual (after subtracting the attenuated model V_syn = S_k * exp(-pi*f*t*)):
                # r_site(f) = log10(V_obs) - [log10(S_k) - (pi*f*t*)/ln(10)]  --> centered around 0 (site response)
                log10_v_mod_atten = np.log10(np.maximum(v_mod_src, 1e-30)) - (np.pi * f_clean * t_used) / np.log(10.0)
                res_site_k = np.log10(np.maximum(v_clean, 1e-30)) - log10_v_mod_atten
                event_site_residuals_k[ev_id] = res_site_k
                
                # Common grid interpolation safely
                res_interp = np.interp(f_common, f_clean, res_ev_k, left=res_ev_k[0] if len(res_ev_k) > 0 else 0.0, right=res_ev_k[-1] if len(res_ev_k) > 0 else 0.0)
                res_matrix_k.append(res_interp)
                
                res_site_interp = np.interp(f_common, f_clean, res_site_k, left=res_site_k[0] if len(res_site_k) > 0 else 0.0, right=res_site_k[-1] if len(res_site_k) > 0 else 0.0)
                res_site_matrix_k.append(res_site_interp)
                
                # Convergence check metrics
                if prev_ev:
                    d_fc = abs(res_k.fc_median - prev_ev.fc_median) / max(prev_ev.fc_median, 1e-6)
                    d_M0 = abs(res_k.M0_median - prev_ev.M0_median) / max(prev_ev.M0_median, 1e-6)
                    delta_fc_list.append(d_fc)
                    delta_M0_list.append(d_M0)
                    delta_ids.append(ev_id)
                    delta_well.append(str(getattr(res_k, "identifiability_flag", "")) == "Well-identified")
                    
            res_matrix_k = np.array(res_matrix_k)
            stacked_res_k = np.nanmedian(res_matrix_k, axis=0)
            stacked_std_k = np.nanstd(res_matrix_k, axis=0)
            
            res_site_matrix_k = np.array(res_site_matrix_k)
            stacked_site_k = np.nanmedian(res_site_matrix_k, axis=0)
            stacked_site_std_k = np.nanstd(res_site_matrix_k, axis=0)
            
            max_dfc = float(np.max(delta_fc_list)) if delta_fc_list else 0.0
            mean_dfc = float(np.mean(delta_fc_list)) if delta_fc_list else 0.0
            max_dM0 = float(np.max(delta_M0_list)) if delta_M0_list else 0.0
            
            # --- stopping rule ---------------------------------------------------
            tol = self.convergence_tolerance
            t_prev = float(getattr(state_prev, "t_star_j", np.nan))
            if np.isfinite(t_prev) and t_prev > 0:
                rel_dt = abs(t_star_k - t_prev) / t_prev
                dt_ok = (rel_dt < tol) or (abs(t_star_k - t_prev) < 0.25 * max(float(t_star_std_k), 0.0))
            else:
                rel_dt, dt_ok = float("nan"), False          # first pass: pass 0 had no t*
            d_fc_arr, d_M0_arr = np.asarray(delta_fc_list, float), np.asarray(delta_M0_list, float)
            well = np.asarray(delta_well, bool)
            if well.sum() < 3:                                # too few well-identified: use all
                well = np.ones(d_fc_arr.size, bool)
            med_dfc_w = float(np.median(d_fc_arr[well])) if d_fc_arr.size else 0.0
            med_dM0_w = float(np.median(d_M0_arr[well])) if d_M0_arr.size else 0.0
            worst_ev = ""
            if d_fc_arr.size:
                worst_ev = delta_ids[int(np.argmax(np.maximum(d_fc_arr, d_M0_arr)))]
            if self.convergence_rule == "max_all":
                is_converged = (max_dfc < tol) and (max_dM0 < tol)
            else:
                is_converged = bool(dt_ok and med_dfc_w < tol and med_dM0_w < tol)
            
            state_k = IterationState(
                iteration_k=k,
                t_star_j=t_star_k,
                t_star_posterior_samples=t_samples_k,
                t_star_std=t_star_std_k,
                t_star_diagnostics=dict(self.last_tstar_diagnostics),
                event_results=event_results_k,
                event_residuals=event_residuals_k,
                event_site_residuals=event_site_residuals_k,
                f_common=f_common,
                stacked_residual=stacked_res_k,
                stacked_residual_std=stacked_std_k,
                stacked_site_residual=stacked_site_k,
                stacked_site_residual_std=stacked_site_std_k,
                max_delta_fc=max_dfc,
                max_delta_M0=max_dM0,
                mean_delta_fc=mean_dfc,
                converged=is_converged,
                rel_delta_t_star=rel_dt,
                median_delta_fc_well=med_dfc_w,
                median_delta_M0_well=med_dM0_w,
                n_well_identified=int(np.asarray(delta_well, bool).sum()),
                worst_event=worst_ev,
                phase=self.phase,
                attenuation_model=mode,
                event_t_star=event_t_used,
                attenuation_diagnostics=dict(att.get("diagnostics", {})) if mode == "distance" else {},
            )
            if mode == "distance":
                ks, qs = att["kappa_samples"], att["q_samples"]
                state_k.kappa0_s = float(np.median(ks))
                state_k.kappa0_std = float(np.std(ks))
                state_k.kappa0_samples = ks
                state_k.q_median = float(np.median(qs))
                state_k.q_p16 = float(np.percentile(qs, 16))
                state_k.q_p84 = float(np.percentile(qs, 84))
                state_k.tstar_regression_samples = np.column_stack([ks, att["p_samples"]])
                state_k.attenuation_per_event = att["per_event"]
                state_k.q_invariance = att.get("q_invariance")
            
            self.iteration_history.append(state_k)
            state_prev = state_k
            last_ev_prior = ev_prior
            last_mode = mode
            
            if is_converged:
                if progress_callback:
                    progress_callback(0.95, (f"Converged at Iteration {k}: Δt* = {rel_dt*100:.2f}%, median Δfc = "
                                             f"{med_dfc_w*100:.2f}% (well-identified events); largest single-event "
                                             f"change {max(max_dfc, max_dM0)*100:.1f}% ({worst_ev})"))
                break
                
        # Outer-loop convergence report: say why the loop stopped unconverged
        try:
            _last = self.iteration_history[-1]
            if len(self.iteration_history) > 1 and not _last.converged:
                _tol = 100.0 * self.convergence_tolerance
                _dt = 100.0 * float(getattr(_last, "rel_delta_t_star", float("nan")))
                _mf = 100.0 * float(getattr(_last, "median_delta_fc_well", float("nan")))
                _mm = 100.0 * float(getattr(_last, "median_delta_M0_well", float("nan")))
                _ts = [float(h.t_star_j) for h in self.iteration_history[1:]]
                _trend = (len(_ts) >= 3 and (all(b >= a for a, b in zip(_ts, _ts[1:]))
                                             or all(b <= a for a, b in zip(_ts, _ts[1:]))))
                if np.isfinite(_dt) and _dt >= _tol:
                    self.notes.append(
                        f"The iterative inversion stopped after {self.max_iterations} iterations "
                        f"without converging: the station attenuation t* still changed by {_dt:.1f} % "
                        f"in the last iteration (tolerance {_tol:.0f} %)"
                        + (", and it has moved in the same direction at every iteration, so it is "
                           "still approaching its final value" if _trend else "")
                        + f". The median change of fc over the well-identified events was {_mf:.1f} %. "
                        "Suggestion: raise 'Max Iterations' and run again; until then treat t*, fc and "
                        "stress drop at this station as provisional.")
                else:
                    self.notes.append(
                        f"The iterative inversion stopped after {self.max_iterations} iterations "
                        f"without converging: t* is stable (change {_dt:.1f} %), but the median change "
                        f"over the well-identified events was {_mf:.1f} % in fc and {_mm:.1f} % in M0 "
                        f"(tolerance {_tol:.0f} %). The largest single-event change was in "
                        f"{getattr(_last, 'worst_event', '')}. Suggestion: raise 'Max Iterations', or "
                        "switch on 'Automatic chain extension' if several fits are labelled "
                        "'Chain shorter than 50 tau'.")
        except Exception:
            pass

        # Default "imputation": propagate the t* uncertainty into the source
        # posteriors WITHOUT letting each event re-estimate its own t*.
        if (self.propagate_t_star_uncertainty and self.t_star_propagation == "imputation"
                and len(self.iteration_history) > 1):
            if progress_callback:
                progress_callback(0.96, "Propagating t* uncertainty into the source posteriors (3-node imputation)...")
            self._imputation_pass(self.iteration_history[-1], last_ev_prior,
                                  T_STAR_PATH_MAX_S if last_mode == "distance" else T_STAR_MAX_S)

        # Final Extraction: Decoupled Site Response K(f) & Summary Table
        final_state = self.iteration_history[-1]
        
        # Site Amplification K(f) = 10^( site residual stack )
        # A single station cannot separate a constant site factor from the source
        # plateau, so K(f) is referenced to unity on average over a low-frequency band
        # where near-surface amplification is small. The removed offset is reported;
        # M0 assumes K = 1 at the plateau frequencies.
        log_K = np.asarray(final_state.stacked_site_residual, dtype=float).copy()
        k_ref_offset = 0.0
        if self.site_reference_band is not None and len(f_common):
            lo_b, hi_b = self.site_reference_band
            band = (f_common >= lo_b) & (f_common <= hi_b) & np.isfinite(log_K)
            if band.sum() >= 3:
                k_ref_offset = float(np.median(log_K[band]))
                log_K = log_K - k_ref_offset
            else:
                self.notes.append(f"K(f) reference band {lo_b}-{hi_b} Hz lies outside the fitted band; "
                                  "K(f) left unreferenced.")
        site_K_median = 10.0 ** log_K
        site_K_p16 = 10.0 ** (log_K - final_state.stacked_site_residual_std)
        site_K_p84 = 10.0 ** (log_K + final_state.stacked_site_residual_std)
        
        # kappa_0 in milliseconds. Only in "distance" mode is it the site intercept; in
        # "station" mode it is the station-average whole-path t* (path + site).
        dist_map = self._event_distances()
        if final_state.attenuation_model == "distance" and np.isfinite(final_state.kappa0_s):
            kappa_0_ms = final_state.kappa0_s * 1000.0
            k_s = final_state.kappa0_samples if final_state.kappa0_samples is not None else np.array([final_state.kappa0_s])
            k16, k84 = float(np.percentile(k_s, 16)) * 1000.0, float(np.percentile(k_s, 84)) * 1000.0
        else:
            kappa_0_ms = final_state.t_star_j * 1000.0
            t_s = final_state.t_star_posterior_samples
            k16 = float(np.percentile(t_s, 16)) * 1000.0 if t_s is not None and len(t_s) else float("nan")
            k84 = float(np.percentile(t_s, 84)) * 1000.0 if t_s is not None and len(t_s) else float("nan")
            d_arr = np.array(list(dist_map.values()), dtype=float)
            if d_arr.size and d_arr.max() / max(d_arr.min(), 1e-3) >= 2.0:
                beta_km = float(self.physics_params.get("beta", 3500.0)) / 1000.0
                span = (d_arr.max() - d_arr.min()) / (300.0 * beta_km)
                self.notes.append(
                    f"Distances span {d_arr.min():.0f}-{d_arr.max():.0f} km but one t* was fitted for the "
                    "station, so 'kappa_0' here is the distance-averaged whole-path t* (site kappa_0 plus "
                    f"R/(Q beta)); for Q = 300 the path part alone differs by about {span:.2f} s between the "
                    "nearest and farthest event. Use attenuation_model='distance'.")
        
        # Compile Summary DataFrame
        rows = []
        pass_0 = self.iteration_history[0]
        
        for ev_id, ev_res in final_state.event_results.items():
            ev_p0 = pass_0.event_results.get(ev_id)
            fc_app = ev_p0.fc_median if ev_p0 else np.nan
            fc_bias_pct = ((fc_app - ev_res.fc_median) / ev_res.fc_median) * 100.0 if (ev_p0 and ev_res.fc_median > 0) else np.nan
            
            rows.append({
                "station": self.station_id,
                "phase": self.phase,
                "event_id": ev_id,
                "fc_app_pass0_Hz": round(fc_app, 3),
                "fc_median_Hz": round(ev_res.fc_median, 3),
                "fc_16%": round(ev_res.fc_p16, 3),
                "fc_84%": round(ev_res.fc_p84, 3),
                "fc_bias_recovered_%": round(abs(fc_bias_pct), 1),
                "Omega0_median": f"{ev_res.omega0_median:.3e}",
                "Mw_median": round(ev_res.Mw_median, 2),
                "Mw_16%": round(ev_res.Mw_p16, 2),
                "Mw_84%": round(ev_res.Mw_p84, 2),
                "M0_median_Nm": f"{ev_res.M0_median:.3e}",
                "stress_drop_median_MPa": round(ev_res.stress_drop_median, 3),
                "stress_drop_16%": round(ev_res.stress_drop_p16, 3),
                "stress_drop_84%": round(ev_res.stress_drop_p84, 3),
                "radius_median_m": round(ev_res.radius_median, 1),
                "t_star_station_s": round(final_state.t_star_j, 4),
                # every posterior range that is computed is also exported
                "Omega0_16%": f"{ev_res.omega0_p16:.3e}",
                "Omega0_84%": f"{ev_res.omega0_p84:.3e}",
                "M0_16%_Nm": f"{ev_res.M0_p16:.3e}",
                "M0_84%_Nm": f"{ev_res.M0_p84:.3e}",
                "radius_16%_m": _pct(ev_res.radius_samples, 16, 1),
                "radius_84%_m": _pct(ev_res.radius_samples, 84, 1),
                "t_star_station_std_s": round(float(getattr(final_state, "t_star_std", np.nan)), 4),
                "dist_km": round(float(dist_map.get(ev_id, np.nan)), 2),
                "t_star_event_s": round(float(final_state.event_t_star.get(ev_id, (np.nan, np.nan))[0]), 4),
                "t_star_event_std_s": round(float(final_state.event_t_star.get(ev_id, (np.nan, np.nan))[1]), 4),
                "R_hat_fc": round(ev_res.r_hat.get("ln_fc", 1.0), 3),
                "ESS_fc": round(ev_res.ess.get("ln_fc", 500.0), 1),
                "acceptance_fraction": round(ev_res.acceptance_fraction, 3),
                "status": ev_res.identifiability_flag,
                # steps per walker actually run (more than n_steps only when the
                # automatic chain extension was switched on and needed)
                "mcmc_steps_run": int(getattr(ev_res, "n_steps_run", 0) or self.mcmc_config.n_steps),
            })
            
        summary_df = pd.DataFrame(rows)
        # Sampling-convergence summary, with a pointer to the automatic chain extension
        try:
            _st = summary_df["status"].astype(str)
            _short = int(_st.str.startswith("Chain shorter than 50 tau").sum())
            _less = int(_st.str.startswith("Low effective sample size").sum())
            _nfail = _short + _less
            if _nfail:
                _why = ", ".join(x for x in (
                    f"{_short} with a chain shorter than 50 tau" if _short else "",
                    f"{_less} with a low effective sample size" if _less else "") if x)
                if getattr(self.mcmc_config, "auto_extend", False):
                    self.notes.append(
                        f"{_nfail} of {len(summary_df)} event fits had still not converged after "
                        f"automatic extension to {int(self.mcmc_config.max_steps)} steps ({_why}). "
                        "Their estimates are reported with that label; a low effective sample size "
                        "usually points to a spectrum the source model cannot fit (for example a site "
                        "resonance) rather than to too few steps.")
                else:
                    self.notes.append(
                        f"{_nfail} of {len(summary_df)} event fits did not converge in "
                        f"{int(self.mcmc_config.n_steps)} MCMC steps ({_why}). Recommendation: switch "
                        "on 'Automatic chain extension' under Model & Inversion Hyperparameters and run "
                        "again. The extension continues sampling only the fits that fail the test, in "
                        f"blocks of {int(getattr(self.mcmc_config, 'extend_steps', 2500))} steps up to "
                        f"{int(getattr(self.mcmc_config, 'max_steps', 20000))}; fits that have already "
                        "converged are not sampled further. Until then, the uncertainties of these fits "
                        "should be interpreted with caution; a chain shorter than 50 tau is usually "
                        "resolved by the extension.")
        except Exception:
            pass
        res_q, res_k, res_notes = self._resolution_status(final_state, dist_map)
        self.notes.extend(res_notes)
        try:
            from .distance_diagnostics import source_plausibility
            summary_df["plausibility_flag"] = source_plausibility(
                summary_df, self.fmin, self.fmax,
                t_star_max=T_STAR_PATH_MAX_S if final_state.attenuation_model == "distance" else T_STAR_MAX_S)
            n_flag = int((summary_df["plausibility_flag"] != "").sum())
            if n_flag:
                self.notes.append(f"{n_flag} of {len(summary_df)} events have a plausibility flag (see the "
                                  "'plausibility_flag' column); treat their stress drops with caution.")
        except Exception:
            pass
        try:
            from .distance_diagnostics import fc_distance_diagnostic_single
            dist_diag = fc_distance_diagnostic_single(summary_df)
        except Exception as exc:  # never sink the inversion on a diagnostic
            dist_diag = {"verdict": f"Distance diagnostic failed: {exc}"}
        self.notes.append("K(f) is a relative station residual spectrum (no reference station): it contains "
                          "site amplification plus any frequency-dependent misfit common to the events.")
        
        if progress_callback:
            progress_callback(1.0, "IB-SPE decomposition complete.")
            
        return InversionResult(
            station_id=self.station_id,
            phase=self.phase,
            model_type=self.mcmc_config.model_type,
            iterations=self.iteration_history,
            final_iteration_k=final_state.iteration_k,
            converged=final_state.converged,
            final_t_star=final_state.t_star_j,
            final_t_star_std=final_state.t_star_std,
            final_t_star_samples=final_state.t_star_posterior_samples if final_state.t_star_posterior_samples is not None else np.array([final_state.t_star_j]),
            f_site=f_common,
            site_amplification_K=site_K_median,
            site_amplification_K_p16=site_K_p16,
            site_amplification_K_p84=site_K_p84,
            kappa_0_ms=kappa_0_ms,
            summary_df=summary_df,
            pass_0_state=pass_0,
            attenuation_model=final_state.attenuation_model,
            kappa0_is_site_only=(final_state.attenuation_model == "distance"),
            kappa_0_ms_p16=k16,
            kappa_0_ms_p84=k84,
            Q_station=final_state.q_median,
            Q_station_p16=final_state.q_p16,
            Q_station_p84=final_state.q_p84,
            propagated_t_star_uncertainty=self.propagate_t_star_uncertainty,
            distance_diagnostic=dist_diag,
            site_reference_band=self.site_reference_band,
            site_reference_offset_log10=k_ref_offset,
            fmin=self.fmin,
            fmax=self.fmax,
            physics_params=dict(self.physics_params),
            Q_resolution=res_q,
            kappa0_resolution=res_k,
            resolution_notes=res_notes,
            tau_t_star_s=float(final_state.attenuation_diagnostics.get("tau_s", np.nan)),
            notes=list(dict.fromkeys(self.notes)),
        )
