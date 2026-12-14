"""
Bayesian MCMC Estimation Engine for Earthquake Source Spectra
"""

from __future__ import annotations
import numpy as np
import emcee
from scipy.optimize import curve_fit
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .diagnostics import (
    ESS_THRESHOLD,
    RHAT_THRESHOLD,
    effective_sample_size,
    integrated_autocorr_time,
    split_rhat,
)
from .models import compute_source_physics, compute_source_spectrum


# Standard deviation of the over-dispersed walker starting cloud, in natural-log units.
# Must be large relative to the posterior scale (~0.05-0.2 here) for R-hat to be
# meaningful, and small enough that walkers start in a physically sensible region.
INIT_DISPERSION_LOG: float = 0.50
INIT_DISPERSION_SIGMA: float = 0.25


@dataclass
class BayesianMCMCConfig:
    """MCMC sampling hyperparameters and prior boundaries."""
    n_walkers: int = 32
    n_steps: int = 1500
    burn_in: int = 500
    thin: int = 5
    target_accept: float = 0.85
    model_type: str = "brune"  # "brune", "boatwright", "omegacube"

    # How spectral samples are weighted in the likelihood.
    #   "log_bins" (default): ln amplitude averaged in log-spaced frequency bins
    #       (bins_per_decade per decade), equal variance per bin. Every frequency decade
    #       counts the same whatever the window length / FFT resolution.
    #   "inverse_f_linear": raw linearly spaced FFT samples with sd proportional to f
    #       (for comparison only).
    #   "linear_equal": raw linearly spaced samples, equal sd (for comparison only).
    frequency_weighting: str = "log_bins"
    bins_per_decade: int = 20
    
    # Prior bounds in normalized natural log space
    ln_omega0_min: float = -10.0
    ln_omega0_max: float = 10.0
    ln_fc_min: float = -3.0        # ~0.05 Hz
    ln_fc_max: float = 4.5         # ~90 Hz
    ln_sigma_min: float = -6.0
    ln_sigma_max: float = 2.0

    # Convergence test used for the status flag. It changes only the label, never
    # the samples or the estimates.
    #   "ess" (default): ESS >= 400 for every parameter and a chain at least 50
    #       integrated autocorrelation times long (Foreman-Mackey et al. 2013). This
    #       is the test appropriate to the affine-invariant ensemble sampler.
    #   "rhat": Gelman-Rubin R-hat <= 1.01 across walkers, then ESS. The walkers of
    #       an ensemble are not independent chains, so this test is offered for
    #       comparison only.
    #   "both": R-hat, ESS and 50 tau must all pass.
    convergence_criterion: str = "ess"

    # Run until converged. After n_steps, the chains of the walkers kept for the
    # estimate are checked (ESS >= 400 for every parameter and a post-burn chain at
    # least 50 integrated autocorrelation times long, Foreman-Mackey et al. 2013) and,
    # if either fails, the SAME chains are continued by extend_steps at a time until
    # they pass or reach max_steps. Burn-in stays fixed at the value set by n_steps,
    # so extending only adds post-burn draws. A fit still failing at max_steps keeps
    # its warning.  OFF by default, so ordinary analyses keep their fixed length
    # and run time; switch it on for validation or publication runs, or when the
    # results report fits whose chains were too short (the summary then says so).
    auto_extend: bool = False
    extend_steps: int = 2500
    max_steps: int = 20000


CONVERGENCE_CRITERIA = {
    "ess": "ESS ≥ 400 and chain ≥ 50 τ (recommended for the ensemble sampler)",
    "rhat": "Gelman–Rubin R̂ ≤ 1.01, then ESS (for comparison)",
    "both": "R̂, ESS and 50 τ must all pass (strictest)",
}


@dataclass(eq=False)
class MCMCEventResult:
    """Stores full posterior chains, diagnostics, and derived physical source metrics."""
    event_id: str
    model_type: str
    f: np.ndarray
    v_obs: np.ndarray
    v_fit_median: np.ndarray
    v_fit_p16: np.ndarray
    v_fit_p84: np.ndarray
    
    # MCMC sample chains (after burn-in and thinning): shape (n_samples, n_params)
    samples: np.ndarray             # [ln_Omega0_norm, ln_fc, ln_sigma_e]
    param_names: List[str]
    
    # Summary statistics
    ln_omega0_median: float
    ln_omega0_std: float
    omega0_median: float
    omega0_p16: float
    omega0_p84: float
    
    ln_fc_median: float
    ln_fc_std: float
    fc_median: float
    fc_p16: float
    fc_p84: float
    
    sigma_e_median: float
    
    # Default and optional fields
    raw_v_obs: Optional[np.ndarray] = None
    Vref: float = 1.0
    
    # Physical source properties (propagated across all posterior draws)
    M0_samples: np.ndarray = field(default_factory=lambda: np.array([]))
    M0_median: float = 0.0
    M0_p16: float = 0.0
    M0_p84: float = 0.0
    
    Mw_samples: np.ndarray = field(default_factory=lambda: np.array([]))
    Mw_median: float = 0.0
    Mw_p16: float = 0.0
    Mw_p84: float = 0.0
    
    stress_drop_samples: np.ndarray = field(default_factory=lambda: np.array([]))  # in MPa
    stress_drop_median: float = 0.0
    stress_drop_p16: float = 0.0
    stress_drop_p84: float = 0.0
    
    radius_samples: np.ndarray = field(default_factory=lambda: np.array([]))       # in meters
    radius_median: float = 0.0
    
    # MCMC Diagnostics
    r_hat: Dict[str, float] = field(default_factory=dict)      # rank-normalised split-R-hat
    ess: Dict[str, float] = field(default_factory=dict)        # multi-chain ESS
    tau_int: Dict[str, float] = field(default_factory=dict)    # integrated autocorr. time
    acceptance_fraction: float = 0.0
    correlation_fc_omega0: float = 0.0
    correlation_fc_sigma: float = 0.0
    identifiability_flag: str = "Well-identified"
    n_walkers_used: int = 0          # walkers kept for estimates and diagnostics
    n_walkers_total: int = 0
    n_steps_run: int = 0             # total steps per walker, extensions included
    n_extensions: int = 0
    
    # Pointwise log-likelihood for LOO-CV (n_samples, n_freqs)
    log_lik_pointwise: Optional[np.ndarray] = None

    # Attenuation sampled jointly with the source. Populated only when run_event_mcmc()
    # is called with t_star_prior; otherwise the spectrum is corrected with a fixed t*
    # before fitting and these stay empty.
    t_star_samples: Optional[np.ndarray] = None
    t_star_median: float = float("nan")
    t_star_std: float = float("nan")
    t_star_prior: Optional[Tuple[float, float]] = None


def _source_model_normalized(f: np.ndarray, log_Amp0: float, log_fc: float, model_type: str = "brune") -> np.ndarray:
    Amp0, fc = np.exp(log_Amp0), np.exp(log_fc)
    return compute_source_spectrum(f, Amp0, fc, model_type=model_type)


def log_bin_spectrum(f: np.ndarray, *arrays: Optional[np.ndarray], bins_per_decade: int = 20):
    """
    Average ln(amplitude) of linearly spaced spectral samples in log-spaced bins.

    Returns (f_bin, [binned arrays...]); f_bin is the geometric mean of the sample
    frequencies in each occupied bin, each binned array is exp(mean ln value). None inputs
    stay None. Only occupied bins are returned.

    Rationale: a spectral estimate has (approximately) the same scatter in log amplitude at
    every frequency, while an FFT has many more samples per decade at high than at low
    frequency (density proportional to f). Fitting the raw samples lets the high-frequency
    decade dominate, and makes the weighting depend on the window length. Averaging in log
    bins gives each decade equal weight, reduces the correlation between adjacent samples
    (taper / smoothing), and matches the binning used by the Q and leakage estimators.
    """
    f = np.asarray(f, dtype=float)
    lo, hi = np.log10(f.min()), np.log10(f.max())
    n_bins = max(int(np.ceil((hi - lo) * bins_per_decade)), 1)
    edges = np.linspace(lo, hi + 1e-12, n_bins + 1)
    b = np.clip(np.searchsorted(edges, np.log10(f), side="right") - 1, 0, n_bins - 1)
    cnt = np.bincount(b, minlength=n_bins)
    occ = cnt > 0
    f_bin = np.exp(np.bincount(b, weights=np.log(f), minlength=n_bins)[occ] / cnt[occ])
    out = []
    for a in arrays:
        if a is None:
            out.append(None)
            continue
        a = np.asarray(a, dtype=float)
        la = np.log(np.maximum(a, 1e-300))
        out.append(np.exp(np.bincount(b, weights=la, minlength=n_bins)[occ] / cnt[occ]))
    return f_bin, out


def log_prior_spectral(theta: np.ndarray, config: BayesianMCMCConfig) -> float:
    """
    Uniform log-prior evaluation for 3 parameters:
    theta = [ln_Omega0_norm, ln_fc, ln_sigma_e]
    """
    ln_omega0_norm, ln_fc, ln_sigma = theta
    if (config.ln_omega0_min <= ln_omega0_norm <= config.ln_omega0_max and
        config.ln_fc_min <= ln_fc <= config.ln_fc_max and
        config.ln_sigma_min <= ln_sigma <= config.ln_sigma_max):
        return 0.0
    return -np.inf


def log_likelihood_spectral(
    theta: np.ndarray,
    f: np.ndarray,
    amp_norm: np.ndarray,
    sigma_weight: np.ndarray,
    model_type: str = "brune",
    noise_var: Optional[np.ndarray] = None,
) -> float:
    """
    Gaussian log-likelihood in log spectral domain:
    ln(amp_norm) ~ Normal(ln(model_norm), sigma_total),
    sigma_total^2 = (sigma_e * sigma_weight)^2 + noise_var
    (noise_var: additive log-domain variance from the measured noise, may be None).
    """
    ln_omega0_norm, ln_fc, ln_sigma = theta
    omega0_norm = np.exp(ln_omega0_norm)
    fc = np.exp(ln_fc)
    sigma_e = np.exp(ln_sigma)
    
    if not (np.isfinite(omega0_norm) and np.isfinite(fc) and omega0_norm > 0 and fc > 0):
        return -np.inf
    
    v_model_norm = compute_source_spectrum(f, omega0_norm, fc, model_type=model_type)
    if np.any(v_model_norm <= 0) or not np.all(np.isfinite(v_model_norm)):
        return -np.inf
    
    log_v_model = np.log(v_model_norm)
    log_v_obs = np.log(amp_norm)
    residuals = log_v_obs - log_v_model
    
    var_total = (sigma_e * sigma_weight) ** 2
    if noise_var is not None:
        var_total = var_total + noise_var
    var_total = np.maximum(var_total, 1e-12)
    
    log_lik = -0.5 * np.sum(np.log(2.0 * np.pi * var_total) + (residuals ** 2) / var_total)
    if not np.isfinite(log_lik):
        return -np.inf
    return float(log_lik)


def log_posterior_spectral(
    theta: np.ndarray,
    f: np.ndarray,
    amp_norm: np.ndarray,
    sigma_weight: np.ndarray,
    config: BayesianMCMCConfig,
    noise_var: Optional[np.ndarray] = None,
) -> float:
    lp = log_prior_spectral(theta, config)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood_spectral(theta, f, amp_norm, sigma_weight, model_type=config.model_type,
                                        noise_var=noise_var)


def log_posterior_spectral_tstar(
    theta: np.ndarray,
    f: np.ndarray,
    amp_norm: np.ndarray,
    sigma_weight: np.ndarray,
    config: BayesianMCMCConfig,
    t_mu: float,
    t_sd: float,
    t_max: float,
    noise_var: Optional[np.ndarray] = None,
) -> float:
    """
    Log-posterior with the whole-path attenuation operator t* as a fourth parameter.

    theta = [ln_Omega0_norm, ln_fc, ln_sigma_e, t_star]; the data are the RAW (uncorrected)
    normalised spectrum and the model is S(f) exp(-pi f t*). The prior on t* is
    Normal(t_mu, t_sd) truncated to [0, t_max]; t_mu and t_sd come from the station-level
    attenuation model (leave-one-out, so the event's own spectrum is not used twice).
    """
    t_star = theta[3]
    if not (0.0 <= t_star <= t_max):
        return -np.inf
    lp = log_prior_spectral(theta[:3], config)
    if not np.isfinite(lp):
        return -np.inf
    lp += -0.5 * ((t_star - t_mu) / t_sd) ** 2
    ln_omega0_norm, ln_fc, ln_sigma = theta[:3]
    v_model = compute_source_spectrum(f, np.exp(ln_omega0_norm), np.exp(ln_fc), model_type=config.model_type)
    if np.any(v_model <= 0) or not np.all(np.isfinite(v_model)):
        return -np.inf
    resid = np.log(amp_norm) - (np.log(v_model) - np.pi * f * t_star)
    var_total = (np.exp(ln_sigma) * sigma_weight) ** 2
    if noise_var is not None:
        var_total = var_total + noise_var
    var_total = np.maximum(var_total, 1e-12)
    ll = -0.5 * np.sum(np.log(2.0 * np.pi * var_total) + resid ** 2 / var_total)
    return float(lp + ll) if np.isfinite(ll) else -np.inf


def compute_gelman_rubin_rhat(chains: np.ndarray) -> float:
    """
    Rank-normalised split-Rhat for a parameter across chains; chains shape
    (n_steps, n_walkers).

    Delegates to the rank-normalised split-Rhat of Vehtari et al. (2021); see
    modules/ibspe/diagnostics.py for the method and for the caveat that
    ensemble-sampler walkers are not independent chains.
    """
    value = split_rhat(chains)
    return 1.0 if not np.isfinite(value) else float(value)


def compute_effective_sample_size(samples: np.ndarray) -> float:
    """
    Effective sample size. Accepts either (n_steps, n_chains) chains or a flat 1-D
    array (treated as a single chain).

    Pass the 2-D chain array: samples flattened across walkers form an interleaved
    sequence whose autocorrelation does not describe the chains. Estimation follows
    Geyer's initial positive sequence as specified by Vehtari et al. (2021); see
    modules/ibspe/diagnostics.py.
    """
    return effective_sample_size(samples)


def _select_walkers(log_probs: np.ndarray, n_walkers: int) -> np.ndarray:
    """Walkers kept for the estimate: those not stuck far below the others' log-probability."""
    walker_med = np.median(log_probs, axis=0)
    med = np.median(walker_med)
    iqr = np.percentile(walker_med, 75) - np.percentile(walker_med, 25)
    good = np.where(walker_med >= med - max(4.0 * iqr, 15.0))[0]
    return good if len(good) >= max(4, n_walkers // 2) else np.arange(n_walkers)


def _sampling_adequate(sampler, burn: int, thin: int, n_walkers: int) -> bool:
    """ESS >= ESS_THRESHOLD and post-burn length >= 50 tau, on the walkers that would be kept."""
    chain = sampler.get_chain()
    if chain.shape[0] <= burn + 8:
        return False
    walkers = _select_walkers(sampler.get_log_prob(discard=burn, thin=thin), n_walkers)
    post = chain[burn:, walkers, :]
    n_post = post.shape[0]
    for i in range(post.shape[2]):
        ess = effective_sample_size(post[:, :, i])
        tau = integrated_autocorr_time(post[:, :, i])
        if ess < ESS_THRESHOLD or (np.isfinite(tau) and tau > 0 and n_post < 50.0 * tau):
            return False
    return True


def run_event_mcmc(
    event_id: str,
    f: np.ndarray,
    v_obs: np.ndarray,
    dist_km: float,
    config: Optional[BayesianMCMCConfig] = None,
    noise_sigma: Optional[np.ndarray] = None,
    physics_params: Optional[Dict[str, float]] = None,
    initial_guess: Optional[Tuple[float, float, float]] = None,
    raw_v_obs: Optional[np.ndarray] = None,
    t_star_prior: Optional[Tuple[float, float]] = None,
    t_star_max: float = 0.25,
) -> MCMCEventResult:
    """
    Execute Bayesian MCMC inversion for a single event spectrum with smart initialization,
    seismological 1/f weighting, pre-fit curve_fit optimization, and amplitude normalization.

    t_star_prior : (mean, sd) in seconds, optional.
        When given, `v_obs` must be the RAW spectrum and the whole-path attenuation operator
        t* is sampled jointly with (Omega0, fc) under a Normal(mean, sd) prior truncated to
        [0, t_star_max]. The corner-frequency posterior then includes the attenuation
        uncertainty instead of treating a plug-in t* as exact.
    """
    if config is None:
        config = BayesianMCMCConfig()
        
    if physics_params is None:
        physics_params = {'rho': 2700.0, 'beta': 3500.0, 'F': 0.63, 'rp': 1.0, 'part': 1.0,
                          'kc': 0.37, 'free_surface': 2.0}
        
    # 1. Mask valid data
    valid_mask = (f > 0) & (v_obs > 0) & np.isfinite(f) & np.isfinite(v_obs)
    f_clean = f[valid_mask]
    v_clean = v_obs[valid_mask]
    
    if len(f_clean) < 5:
        raise ValueError(f"Insufficient valid data points ({len(f_clean)}) for event {event_id}")

    # Optional noise ratio and raw spectrum, aligned to the valid samples
    ns_in = None
    if noise_sigma is not None:
        ns_in = np.asarray(noise_sigma, dtype=float)
        if ns_in.size == valid_mask.size:
            ns_in = ns_in[valid_mask]
        if ns_in.size != f_clean.size or not np.all(np.isfinite(ns_in)):
            ns_in = None
    raw_in = None
    if raw_v_obs is not None:
        raw_in = np.asarray(raw_v_obs, dtype=float)
        if raw_in.size == valid_mask.size:
            raw_in = raw_in[valid_mask]
        if raw_in.size != f_clean.size:
            raw_in = None

    weighting = str(getattr(config, "frequency_weighting", "log_bins")).lower()
    if weighting == "log_bins":
        f_clean, (v_clean, ns_in, raw_in) = log_bin_spectrum(
            f_clean, v_clean, None if ns_in is None else np.maximum(ns_in, 1e-12), raw_in,
            bins_per_decade=int(getattr(config, "bins_per_decade", 20)))
        if len(f_clean) < 5:
            raise ValueError(f"Insufficient frequency bins ({len(f_clean)}) for event {event_id}")
    if raw_in is not None:
        raw_v_obs = raw_in
    noise_sigma = ns_in

    use_t = t_star_prior is not None
    if use_t:
        t_mu = float(np.clip(t_star_prior[0], 0.0, t_star_max))
        t_sd = float(max(t_star_prior[1], 1e-3))
        # Work on the spectrum corrected with the prior mean for initialisation only;
        # the likelihood itself is evaluated on the raw spectrum.
        v_init = v_clean * np.exp(np.pi * f_clean * t_mu)
    else:
        v_init = v_clean

    # 2. Normalize spectrum
    max_amp = np.max(v_init)
    amp_norm = v_init / max_amp

    # 3. Seismological Smart Initialization
    if initial_guess is not None:
        init_w0, init_fc, init_sig = initial_guess
        amp0_guess = init_w0 / max(max_amp, 1e-30)
        log_amp0_guess = float(np.log(np.clip(amp0_guess, np.exp(-5.0), np.exp(10.0))))
        log_fc_guess = float(np.log(np.clip(init_fc, np.exp(-3.0), np.exp(4.0))))
        p0_guess = [log_amp0_guess, log_fc_guess]
    else:
        lf_mask = (f_clean >= 0.4) & (f_clean <= 1.5)
        if np.any(lf_mask):
            amp0_guess = np.nanmedian(amp_norm[lf_mask] / (2.0 * np.pi * f_clean[lf_mask]))
        else:
            amp0_guess = np.nanmedian(amp_norm[:max(3, len(f_clean)//4)] / (2.0 * np.pi * f_clean[:max(3, len(f_clean)//4)]))
        log_amp0_guess = float(np.log(np.clip(amp0_guess, np.exp(-5.0), np.exp(10.0))))
        fc_guess = f_clean[np.argmax(amp_norm)]
        log_fc_guess = float(np.log(np.clip(fc_guess, np.exp(-3.0), np.exp(4.0))))
        p0_guess = [log_amp0_guess, log_fc_guess]

    # Frequency weighting (see BayesianMCMCConfig.frequency_weighting and log_bin_spectrum).
    # An sd proportional to f is not used by default: it has no noise-model basis and
    # makes the fit depend on the window length.
    if weighting in ("log_bins", "linear_equal"):
        sigma_weight = np.ones_like(f_clean)
    else:
        sigma_weight = f_clean / np.median(f_clean)

    # Per-frequency noise weighting. The measured noise spectrum enters the likelihood
    # as an additional relative log-domain uncertainty: for additive noise of relative
    # amplitude eps, sd[ln(amplitude)] ~= ln(1 + eps). It is ADDED to the model variance,
    # var = sigma_e^2 + [ln(1 + noise/signal)]^2, the standard error-propagation result
    # for an independent noise contribution.
    noise_var = None
    if noise_sigma is not None:
        ns = np.asarray(noise_sigma, dtype=float)
        if ns.size == f_clean.size and np.all(np.isfinite(ns)):
            if weighting == "inverse_f_linear":
                w_noise = np.log1p(np.clip(ns, 0.0, 10.0))
                w_noise = np.maximum(w_noise, 1e-3)
                med = float(np.median(w_noise))
                if np.isfinite(med) and med > 0:
                    sigma_weight = sigma_weight * (w_noise / med)
            else:
                noise_var = np.log1p(np.clip(ns, 0.0, 10.0)) ** 2
    
    # 4. Pre-fit optimization via curve_fit
    try:
        def fit_model_fn(f_arr, la0, lfc):
            return _source_model_normalized(f_arr, la0, lfc, model_type=config.model_type)
            
        popt, _ = curve_fit(
            fit_model_fn,
            f_clean,
            amp_norm,
            p0=p0_guess,
            bounds=([-5.0, -3.0], [10.0, 4.0]),
            sigma=np.sqrt(sigma_weight ** 2 * 0.2 ** 2 + (noise_var if noise_var is not None else 0.0)),
            absolute_sigma=False
        )
        log_init = popt
    except Exception:
        log_init = np.array(p0_guess)

    # 5. Initialize MCMC walkers in tight ball around MAP / curve_fit optimum
    n_walkers = config.n_walkers
    ndim = 4 if use_t else 3  # [ln_Omega0_norm, ln_fc, ln_sigma_e(, t_star)]
    
    log_sigma_init = -1.5  # residual std ~ 0.2
    center_3p = np.array([log_init[0], log_init[1], log_sigma_init])

    # Over-dispersed initialisation.
    #
    # Walkers start over-dispersed relative to the posterior (Gelman & Rubin 1992;
    # Vehtari et al. 2021, Sec. 3). The posterior scale is ~0.05-0.2 in log units, so a
    # spread of 0.5 (a factor e^0.5 ~ 1.65 in Omega0 and fc) is over-dispersed while
    # still starting from a sensible region.
    init_scale = np.array([INIT_DISPERSION_LOG, INIT_DISPERSION_LOG, INIT_DISPERSION_SIGMA])
    p0 = center_3p + init_scale * np.random.randn(n_walkers, 3)
    if use_t:
        t0 = np.clip(t_mu + 0.5 * t_sd * np.random.randn(n_walkers, 1), 1e-5, t_star_max - 1e-5)
        p0 = np.hstack([p0, t0])

    # Clamp inside prior bounds
    p0[:, 0] = np.clip(p0[:, 0], config.ln_omega0_min + 1e-3, config.ln_omega0_max - 1e-3)
    p0[:, 1] = np.clip(p0[:, 1], config.ln_fc_min + 1e-3, config.ln_fc_max - 1e-3)
    p0[:, 2] = np.clip(p0[:, 2], config.ln_sigma_min + 1e-3, config.ln_sigma_max - 1e-3)
    
    # 6. Run emcee sampler
    if use_t:
        # Likelihood on the RAW spectrum, normalised by the same constant so Omega0 scales back.
        amp_raw_norm = v_clean / max_amp
        sampler = emcee.EnsembleSampler(
            nwalkers=n_walkers, ndim=ndim, log_prob_fn=log_posterior_spectral_tstar,
            args=(f_clean, amp_raw_norm, sigma_weight, config, t_mu, t_sd, t_star_max, noise_var)
        )
    else:
        sampler = emcee.EnsembleSampler(
            nwalkers=n_walkers,
            ndim=ndim,
            log_prob_fn=log_posterior_spectral,
            args=(f_clean, amp_norm, sigma_weight, config, noise_var)
        )
    
    sampler.run_mcmc(p0, config.n_steps, progress=False)
    burn = max(int(config.n_steps * 0.4), min(config.burn_in, config.n_steps // 2))
    thin = max(config.thin, 1)

    # 6b. Run until converged (see BayesianMCMCConfig.auto_extend)
    n_extensions = 0
    if getattr(config, "auto_extend", False):
        step = max(int(getattr(config, "extend_steps", 2500)), 1)
        cap = max(int(getattr(config, "max_steps", config.n_steps)), config.n_steps)
        while (not _sampling_adequate(sampler, burn, thin, n_walkers)
               and sampler.iteration + step <= cap):
            sampler.run_mcmc(None, step, progress=False)
            n_extensions += 1
    n_steps_run = int(sampler.iteration)

    # 7. Extract flattened chains after burn-in and thinning
    chain_full = sampler.get_chain()  # shape (n_steps, n_walkers, 3)
    
    # Filter non-converged walkers if any got stuck in an isolated local minimum / boundary
    log_probs = sampler.get_log_prob(discard=burn, thin=thin)  # shape (n_steps_post_burn, n_walkers)
    good_walkers = _select_walkers(log_probs, n_walkers)
    
    if len(good_walkers) >= max(4, n_walkers // 2):
        post_burn_chain = chain_full[burn::thin, good_walkers, :]
        flat_samples = post_burn_chain.reshape(-1, ndim)
        used_walkers = good_walkers
    else:
        flat_samples = sampler.get_chain(discard=burn, thin=thin, flat=True)
        used_walkers = np.arange(n_walkers)
    
    ln_omega0_norm_s = flat_samples[:, 0]
    ln_fc_s = flat_samples[:, 1]
    ln_sigma_s = flat_samples[:, 2]
    t_star_s = flat_samples[:, 3] if use_t else None
    
    # Scale back low-frequency plateau to absolute units: Omega0 = Omega0_norm * max_amp
    omega0_norm_s = np.exp(ln_omega0_norm_s)
    omega0_s = omega0_norm_s * max_amp
    ln_omega0_s = np.log(omega0_s)
    
    fc_s = np.exp(ln_fc_s)
    sigma_s = np.exp(ln_sigma_s)
    
    # Summary medians and percentiles
    omega0_med = float(np.median(omega0_s))
    omega0_p16 = float(np.percentile(omega0_s, 16))
    omega0_p84 = float(np.percentile(omega0_s, 84))
    
    fc_med = float(np.median(fc_s))
    fc_p16 = float(np.percentile(fc_s, 16))
    fc_p84 = float(np.percentile(fc_s, 84))
    
    sigma_med = float(np.median(sigma_s))
    
    # 8. Physical source properties propagation
    rho = physics_params.get('rho', 2700.0)
    beta = physics_params.get('beta', 3500.0)
    F = physics_params.get('F', 0.63)
    rp = physics_params.get('rp', 1.0)
    part = physics_params.get('part', 1.0)
    kc = physics_params.get('kc', 0.37)
    # Free-surface amplification S (Aki & Richards 2002, Ch. 5) and the shear velocity
    # used for the Brune source radius; both default to the standard values.
    free_surface = physics_params.get('free_surface', 2.0)
    beta_radius = physics_params.get('beta_radius', None)

    phys = compute_source_physics(
        omega0_s, fc_s, dist_km, rho=rho, beta=beta, F=F, rp=rp, part=part, kc=kc,
        free_surface=free_surface, beta_radius=beta_radius
    )
    
    M0_s = phys['M0']
    Mw_s = phys['Mw']
    stress_drop_s = phys['stress_drop_mpa']
    radius_s = phys['radius_m']
    
    # 9. Compute median model spectrum and credibility bands
    sub_indices = np.random.choice(len(omega0_s), size=min(200, len(omega0_s)), replace=False)
    sample_spectra = np.zeros((len(sub_indices), len(f_clean)))
    for i, s_idx in enumerate(sub_indices):
        sample_spectra[i, :] = compute_source_spectrum(
            f_clean, omega0_s[s_idx], fc_s[s_idx], model_type=config.model_type
        )
        
    v_fit_median = np.median(sample_spectra, axis=0)
    v_fit_p16 = np.percentile(sample_spectra, 16, axis=0)
    v_fit_p84 = np.percentile(sample_spectra, 84, axis=0)
    
    # 10. Convergence diagnostics.
    # Computed on the post-burn-in CHAINS, shape (n_steps, n_walkers), never on the
    # flattened cross-walker array -- see modules/ibspe/diagnostics.py.
    # Diagnostics use the same walkers as the estimates: walkers dropped above as stuck
    # would otherwise dominate the between-walker variance and floor the ESS.
    post_burn_chain = chain_full[burn:, used_walkers, :]
    _names = ("ln_Omega0", "ln_fc", "ln_sigma", "t_star")[:ndim]
    r_hat = {nm: compute_gelman_rubin_rhat(post_burn_chain[:, :, i])
             for i, nm in enumerate(_names)}
    ess = {nm: effective_sample_size(post_burn_chain[:, :, i])
           for i, nm in enumerate(_names)}
    tau_int = {nm: integrated_autocorr_time(post_burn_chain[:, :, i])
               for i, nm in enumerate(_names)}
    
    # Posterior correlations
    corr_matrix = np.corrcoef(flat_samples[:, :3].T)
    corr_fc_w0 = float(corr_matrix[0, 1]) if not np.isnan(corr_matrix[0, 1]) else 0.0
    corr_fc_sig = float(corr_matrix[1, 2]) if not np.isnan(corr_matrix[1, 2]) else 0.0
    
    # Identifiability flagging.
    #
    # Thresholds are the published ones (Vehtari et al. 2021): Rhat < 1.01 and
    # ESS > 400. The previous 1.15 / 80 pair was far more permissive than any current
    # recommendation and, combined with the non-dispersed initialisation, essentially
    # never fired. Bandwidth checks are reported first because a corner outside the
    # analysis band makes the mixing diagnostics moot.
    n_post = post_burn_chain.shape[0]
    worst_rhat = max((r for r in r_hat.values() if np.isfinite(r)), default=1.0)
    worst_ess = min(ess.values()) if ess else 0.0
    worst_tau = max((t for t in tau_int.values() if np.isfinite(t)), default=0.0)

    if fc_med <= np.exp(config.ln_fc_min) * 1.05:
        flag = "Corner below bandwidth"
    elif fc_med >= np.exp(config.ln_fc_max) * 0.95:
        flag = "Corner above Nyquist"
    elif fc_med <= float(np.min(f_clean)) * 1.10:
        flag = "Corner at/below lowest fitted frequency"
    elif fc_med >= float(np.max(f_clean)) * 0.90:
        flag = "Corner at/above highest fitted frequency"
    elif (str(getattr(config, "convergence_criterion", "ess")).lower() in ("rhat", "both")
          and worst_rhat > RHAT_THRESHOLD):
        flag = f"Not converged (R-hat = {worst_rhat:.3f} > {RHAT_THRESHOLD})"
    elif worst_ess < ESS_THRESHOLD:
        flag = f"Low effective sample size (ESS = {worst_ess:.0f} < {ESS_THRESHOLD:.0f})"
    elif worst_tau > 0 and n_post < 50.0 * worst_tau:
        flag = f"Chain shorter than 50 tau (tau = {worst_tau:.0f})"
    elif abs(corr_fc_w0) > 0.95:
        flag = f"fc-Omega0 degenerate (corr = {corr_fc_w0:+.2f})"
    else:
        flag = "Well-identified"
        
    # Pointwise log-likelihood for LOO-CV
    loo_sub_size = min(100, len(flat_samples))
    loo_indices = np.random.choice(len(flat_samples), size=loo_sub_size, replace=False)
    log_lik_pointwise = np.zeros((loo_sub_size, len(f_clean)))
    
    for i, idx in enumerate(loo_indices):
        w_i = omega0_s[idx]
        fc_i = fc_s[idx]
        sig_i = sigma_s[idx]
        mod_i = compute_source_spectrum(f_clean, w_i, fc_i, model_type=config.model_type)
        if use_t:
            mod_i = mod_i * np.exp(-np.pi * f_clean * t_star_s[idx])
        # Must mirror log_likelihood_spectral() exactly: natural-log residuals and the
        # same sigma weighting, so that LOO/ELPD uses the likelihood that was sampled.
        ln_mod_i = np.log(np.maximum(mod_i, 1e-30))
        res_i = np.log(np.maximum(v_clean, 1e-30)) - ln_mod_i
        var_i = (sig_i * sigma_weight) ** 2
        if noise_var is not None:
            var_i = var_i + noise_var
        var_i = np.maximum(var_i, 1e-12)
        log_lik_pointwise[i, :] = -0.5 * (np.log(2.0 * np.pi * var_i) + (res_i ** 2) / var_i)
        
    try:
        acc_frac = float(np.mean(sampler.acceptance_fraction))
    except Exception:
        acc_frac = 0.0
        
    samples_phys = flat_samples[:, :3].copy()
    samples_phys[:, 0] = ln_omega0_s
    if use_t:
        t_med = float(np.median(t_star_s))
        # For display, store the spectrum corrected with the posterior-median t* (the
        # source fit is compared against it); the raw spectrum stays in raw_v_obs.
        v_display = v_clean * np.exp(np.pi * f_clean * t_med)
    else:
        v_display = v_clean
    
    return MCMCEventResult(
        event_id=event_id,
        model_type=config.model_type,
        n_walkers_used=int(len(used_walkers)),
        n_walkers_total=int(n_walkers),
        n_steps_run=n_steps_run,
        n_extensions=n_extensions,
        f=f_clean,
        v_obs=v_display,
        v_fit_median=v_fit_median,
        v_fit_p16=v_fit_p16,
        v_fit_p84=v_fit_p84,
        samples=samples_phys,
        param_names=["ln_Omega0", "ln_fc", "ln_sigma_e"],
        ln_omega0_median=float(np.median(ln_omega0_s)),
        ln_omega0_std=float(np.std(ln_omega0_s)),
        omega0_median=omega0_med,
        omega0_p16=omega0_p16,
        omega0_p84=omega0_p84,
        ln_fc_median=float(np.median(ln_fc_s)),
        ln_fc_std=float(np.std(ln_fc_s)),
        fc_median=fc_med,
        fc_p16=fc_p16,
        fc_p84=fc_p84,
        sigma_e_median=sigma_med,
        raw_v_obs=raw_v_obs if raw_v_obs is not None else v_clean,
        Vref=max_amp,
        M0_samples=M0_s,
        M0_median=float(np.median(M0_s)),
        M0_p16=float(np.percentile(M0_s, 16)),
        M0_p84=float(np.percentile(M0_s, 84)),
        Mw_samples=Mw_s,
        Mw_median=float(np.median(Mw_s)),
        Mw_p16=float(np.percentile(Mw_s, 16)),
        Mw_p84=float(np.percentile(Mw_s, 84)),
        stress_drop_samples=stress_drop_s,
        stress_drop_median=float(np.median(stress_drop_s)),
        stress_drop_p16=float(np.percentile(stress_drop_s, 16)),
        stress_drop_p84=float(np.percentile(stress_drop_s, 84)),
        radius_samples=radius_s,
        radius_median=float(np.median(radius_s)),
        r_hat=r_hat,
        ess=ess,
        tau_int=tau_int,
        acceptance_fraction=acc_frac,
        correlation_fc_omega0=corr_fc_w0,
        correlation_fc_sigma=corr_fc_sig,
        identifiability_flag=flag,
        log_lik_pointwise=log_lik_pointwise,
        t_star_samples=t_star_s,
        t_star_median=float(np.median(t_star_s)) if use_t else float("nan"),
        t_star_std=float(np.std(t_star_s)) if use_t else float("nan"),
        t_star_prior=(t_mu, t_sd) if use_t else None,
    )


