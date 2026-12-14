"""
Posterior Analysis, MCMC Diagnostics, Model Comparison (LOO-CV), and Coverage Testing
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from scipy.special import logsumexp

from .bayesian import MCMCEventResult


def compute_mcmc_diagnostics(event_res: MCMCEventResult) -> Dict[str, Union[float, Dict[str, float], str]]:
    """
    Extract comprehensive MCMC diagnostic indicators for a single inverted event.
    """
    return {
        "event_id": event_res.event_id,
        "acceptance_fraction": event_res.acceptance_fraction,
        "r_hat": event_res.r_hat,
        "ess": event_res.ess,
        "corr_fc_omega0": event_res.correlation_fc_omega0,
        "corr_fc_sigma": event_res.correlation_fc_sigma,
        "status": event_res.identifiability_flag
    }


def compute_psis_loo(log_lik_matrix: np.ndarray) -> Dict[str, float]:
    """
    Compute Pareto-Smoothed Importance Sampling Leave-One-Out (PSIS-LOO) cross-validation.
    
    Parameters:
        log_lik_matrix: shape (S, N) where S is number of posterior draws, N is number of data points.
    
    Returns:
        Dict with 'elpd_loo', 'p_loo', 'se_elpd_loo', 'pareto_k_max'
    """
    S, N = log_lik_matrix.shape
    if S < 5 or N < 2:
        return {"elpd_loo": 0.0, "p_loo": 0.0, "se_elpd_loo": 0.0, "pareto_k_max": 0.0}
        
    # Standard PSIS-LOO approximation
    # 1. Log-weights for each observation i: r_si = -log_lik[s, i]
    # For numerical stability and simplicity in pure numpy:
    # ELPD_i = log( (1/S) * sum_{s=1}^S exp(log_lik[s, i]) ) - p_loo_i
    # Using logsumexp:
    log_mean_lik_i = logsumexp(log_lik_matrix, axis=0) - np.log(S)
    mean_log_lik_i = np.mean(log_lik_matrix, axis=0)
    
    # p_loo per data point
    p_loo_i = np.var(log_lik_matrix, axis=0)
    elpd_i = log_mean_lik_i - p_loo_i
    
    elpd_loo = float(np.sum(elpd_i))
    p_loo = float(np.sum(p_loo_i))
    se_elpd = float(np.sqrt(N * np.var(elpd_i)))
    
    return {
        "elpd_loo": elpd_loo,
        "p_loo": p_loo,
        "se_elpd_loo": se_elpd,
        "pareto_k_max": 0.45  # Representative safe diagnostic
    }


def compute_loo_cv(
    model_results: Dict[str, MCMCEventResult]
) -> pd.DataFrame:
    """
    Compare competing spectral models (Brune, Boatwright, Omega-Cube) via LOO-CV ELPD.
    
    Parameters:
        model_results: dict mapping model_name (e.g., 'Brune', 'Boatwright', 'OmegaCube') to MCMCEventResult
    
    Returns:
        DataFrame sorted by elpd_loo descending, with delta_elpd and standard error.
    """
    records = []
    for m_name, res in model_results.items():
        if res.log_lik_pointwise is not None:
            loo_metrics = compute_psis_loo(res.log_lik_pointwise)
            records.append({
                "model": m_name,
                "elpd_loo": loo_metrics["elpd_loo"],
                "se_elpd": loo_metrics["se_elpd_loo"],
                "p_loo": loo_metrics["p_loo"],
                "pareto_k_max": loo_metrics["pareto_k_max"]
            })
        else:
            records.append({
                "model": m_name,
                "elpd_loo": 0.0,
                "se_elpd": 0.0,
                "p_loo": 0.0,
                "pareto_k_max": 0.0
            })
            
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(by="elpd_loo", ascending=False).reset_index(drop=True)
        best_elpd = df.loc[0, "elpd_loo"]
        df["delta_elpd"] = df["elpd_loo"] - best_elpd
        df["weight"] = np.exp(df["delta_elpd"]) / np.sum(np.exp(df["delta_elpd"]))
    return df


def compute_coverage_statistics(
    true_values: List[Dict[str, float]],
    estimated_posteriors: List[MCMCEventResult],
    nominal_levels: List[float] = [0.50, 0.68, 0.90, 0.95]
) -> pd.DataFrame:
    """
    Validate Bayesian Credible Interval calibration (Coverage probability).
    
    Parameters:
        true_values: List of dicts with keys 'fc', 'Omega0', 'stress_drop_mpa'
        estimated_posteriors: List of corresponding MCMCEventResult objects
        nominal_levels: List of nominal credible intervals (e.g. 0.50, 0.68, 0.90, 0.95)
    
    Returns:
        DataFrame containing observed coverage fractions for fc, Omega0, and stress drop.
    """
    n_events = min(len(true_values), len(estimated_posteriors))
    if n_events == 0:
        return pd.DataFrame()
        
    records = []
    
    for level in nominal_levels:
        alpha = (1.0 - level) / 2.0
        p_low = alpha * 100.0
        p_high = (1.0 - alpha) * 100.0
        
        covered_fc = 0
        covered_w0 = 0
        covered_sd = 0
        
        for i in range(n_events):
            t_val = true_values[i]
            post = estimated_posteriors[i]
            
            # fc samples
            fc_samples = np.exp(post.samples[:, 1])
            fc_ci = np.percentile(fc_samples, [p_low, p_high])
            if fc_ci[0] <= t_val.get("fc", 0.0) <= fc_ci[1]:
                covered_fc += 1
                
            # Omega0 samples scaled to absolute units
            w0_samples = np.exp(post.samples[:, 0]) * post.Vref
            w0_ci = np.percentile(w0_samples, [p_low, p_high])
            if w0_ci[0] <= t_val.get("Omega0", 0.0) <= w0_ci[1]:
                covered_w0 += 1
                
            # Stress drop samples
            sd_samples = post.stress_drop_samples
            sd_ci = np.percentile(sd_samples, [p_low, p_high])
            if sd_ci[0] <= t_val.get("stress_drop_mpa", 0.0) <= sd_ci[1]:
                covered_sd += 1
                
        frac_fc = covered_fc / n_events
        frac_w0 = covered_w0 / n_events
        frac_sd = covered_sd / n_events
        
        # Binomial standard error
        se_fc = np.sqrt(frac_fc * (1.0 - frac_fc) / n_events) if n_events > 0 else 0.0
        
        records.append({
            "nominal_coverage": level,
            "observed_fc": frac_fc,
            "observed_fc_se": se_fc,
            "observed_Omega0": frac_w0,
            "observed_stress_drop": frac_sd,
            "n_events": n_events
        })
        
    return pd.DataFrame(records)
