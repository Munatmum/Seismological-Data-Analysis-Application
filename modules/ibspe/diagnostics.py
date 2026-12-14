"""
Posterior convergence diagnostics.

Implements the current standard diagnostics rather than the classical 1992 forms:

  * rank-normalised split-Rhat  -- Vehtari, Gelman, Simpson, Carpenter & Buerkner (2021),
    "Rank-normalization, folding, and localization: an improved Rhat for assessing
    convergence of MCMC", Bayesian Analysis 16(2), 667-718.
  * multi-chain effective sample size using Geyer's initial positive sequence --
    Geyer (1992), Statistical Science 7(4), 473-483; as specified in the Stan
    Reference Manual and in Vehtari et al. (2021), Sec. 3.

Why split, rank-normalised statistics
-------------------------------------
The classical Gelman-Rubin Rhat on unsplit chains, and an ESS computed on the
flattened cross-walker array, are both optimistic:

  * Unsplit Rhat cannot detect a chain that is drifting monotonically, because the
    within-chain variance grows along with the between-chain variance. Splitting each
    chain in half and treating the halves as separate chains is what makes Rhat
    sensitive to non-stationarity.
  * The classical Rhat assumes approximate normality and is not invariant to
    reparameterisation; rank normalisation removes both assumptions, which matters
    here because the sampled parameters are logs of strictly positive quantities and
    the fc-Omega0 posterior is skewed.
  * Computing an autocorrelation on samples concatenated ACROSS walkers measures the
    autocorrelation of an interleaved sequence, not of the chains, and inflates ESS.

Caveat that applies to all ensemble samplers
--------------------------------------------
emcee's walkers are NOT independent chains: they interact through the stretch move
(Goodman & Weare 2010). Rhat across walkers is therefore a diagnostic of ensemble
mixing rather than a strict multi-chain convergence statistic, and it is optimistic if
the whole ensemble is stuck in one mode. It is still the standard practical check and
is what ArviZ reports for emcee. It must be read together with the integrated
autocorrelation time and with over-dispersed initialisation, both of which this module
and modules/ibspe/bayesian.py provide.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.special import ndtri

__all__ = [
    "split_chains",
    "rank_normalize",
    "split_rhat",
    "effective_sample_size",
    "integrated_autocorr_time",
    "summarize_chain_diagnostics",
    "RHAT_THRESHOLD",
    "ESS_THRESHOLD",
]

# Vehtari et al. (2021) recommend Rhat < 1.01 and ESS > 400 (100 per chain for four
# chains) before treating posterior summaries as reliable.
RHAT_THRESHOLD: float = 1.01
ESS_THRESHOLD: float = 400.0


def _as_2d(chains: np.ndarray) -> np.ndarray:
    """Coerce to (n_draws, n_chains) float array."""
    a = np.asarray(chains, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"chains must be 1-D or 2-D (n_draws, n_chains); got shape {a.shape}")
    return a


def split_chains(chains: np.ndarray) -> np.ndarray:
    """
    Split each chain into its first and second half, doubling the chain count.

    Splitting is what makes Rhat sensitive to within-chain non-stationarity
    (Vehtari et al. 2021, Sec. 3.1). An odd number of draws drops the middle one.
    """
    a = _as_2d(chains)
    n_draws, n_chains = a.shape
    half = n_draws // 2
    if half < 2:
        return a
    first = a[:half, :]
    second = a[n_draws - half:, :]
    return np.concatenate([first, second], axis=1)


def rank_normalize(x: np.ndarray) -> np.ndarray:
    """
    Rank-normalise pooled draws with the Blom (1958) offset:

        z = Phi^-1( (r - 3/8) / (S - 1/4) )

    where r is the average rank over all chains and S the total number of draws.
    This makes the statistic invariant to monotone reparameterisation and removes the
    normality assumption of the classical Rhat (Vehtari et al. 2021, Eq. 3).
    """
    a = _as_2d(x)
    flat = a.reshape(-1)
    S = flat.size
    order = np.argsort(flat, kind="mergesort")
    ranks = np.empty(S, dtype=float)
    ranks[order] = np.arange(1, S + 1, dtype=float)

    # Average ranks within ties so that duplicated draws do not bias the transform.
    srt = flat[order]
    i = 0
    while i < S:
        j = i + 1
        while j < S and srt[j] == srt[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = np.mean(ranks[order[i:j]])
        i = j

    z = ndtri((ranks - 3.0 / 8.0) / (S - 1.0 / 4.0))
    return z.reshape(a.shape)


def _classic_rhat(chains: np.ndarray) -> float:
    """Classical potential scale reduction factor on already-split chains."""
    a = _as_2d(chains)
    n, m = a.shape
    if m < 2 or n < 4:
        return float("nan")

    chain_means = a.mean(axis=0)
    chain_vars = a.var(axis=0, ddof=1)

    W = float(chain_vars.mean())
    B = float(n * chain_means.var(ddof=1))

    if not np.isfinite(W) or W <= 0.0:
        # A degenerate (constant) parameter is trivially "converged".
        return 1.0

    var_plus = ((n - 1.0) / n) * W + B / n
    return float(np.sqrt(var_plus / W))


def split_rhat(chains: np.ndarray) -> float:
    """
    Rank-normalised split-Rhat.

    Args:
        chains: array of shape (n_draws, n_chains).

    Returns:
        Rhat; 1.0 for a degenerate parameter, NaN if there are too few draws/chains.
        Values above RHAT_THRESHOLD indicate the chains have not mixed.
    """
    a = _as_2d(chains)
    if a.shape[0] < 4:
        return float("nan")
    if np.allclose(a, a.flat[0]):
        return 1.0
    return _classic_rhat(rank_normalize(split_chains(a)))


def _autocov_fft(x: np.ndarray) -> np.ndarray:
    """Biased autocovariance of a 1-D series via FFT (O(n log n))."""
    n = x.size
    x = x - x.mean()
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    fx = np.fft.rfft(x, n=nfft)
    acov = np.fft.irfft(fx * np.conj(fx), n=nfft)[:n]
    return acov / n


def effective_sample_size(chains: np.ndarray) -> float:
    """
    Multi-chain effective sample size using Geyer's initial positive sequence.

    Follows Vehtari et al. (2021), Sec. 4: the autocorrelation is estimated per chain,
    combined with the between-chain variance, summed in consecutive PAIRS, and
    truncated at the first negative pair (Geyer 1992). Summing in pairs is what makes
    the estimator stable; the earlier implementation summed single lags of a series
    built by flattening across walkers, which both breaks the chain structure and
    stops at a noisier threshold.

    Args:
        chains: array of shape (n_draws, n_chains).

    Returns:
        ESS, capped at the total number of draws.
    """
    a = _as_2d(chains)
    n, m = a.shape
    if n < 8:
        return float(n * m)
    if np.allclose(a, a.flat[0]):
        return float(n * m)

    acov = np.empty((n, m))
    for j in range(m):
        acov[:, j] = _autocov_fft(a[:, j])

    chain_mean_var = float(np.var(a.mean(axis=0), ddof=1)) if m > 1 else 0.0
    # Within-chain variance, unbiased
    W = float(np.mean(acov[0, :] * n / (n - 1.0)))
    var_plus = W * (n - 1.0) / n + chain_mean_var
    if not np.isfinite(var_plus) or var_plus <= 0:
        return float(n * m)

    # rho_t combined across chains
    rho = np.ones(n)
    mean_acov = acov.mean(axis=1)
    rho[1:] = 1.0 - (W - mean_acov[1:]) / var_plus

    # Geyer initial positive sequence on consecutive pairs
    tau_sum = 0.0
    t = 1
    while t + 1 < n - 1:
        pair = rho[t] + rho[t + 1]
        if pair < 0.0:
            break
        tau_sum += pair
        t += 2
    tau = max(1.0 + 2.0 * tau_sum, 1.0 / np.log10(max(n * m, 11)))

    ess = (n * m) / tau
    return float(np.clip(ess, 1.0, float(n * m)))


def integrated_autocorr_time(chains: np.ndarray) -> float:
    """
    Integrated autocorrelation time tau implied by the ESS: tau = n_draws_total / ESS.

    For an ensemble sampler this is the diagnostic recommended by Goodman & Weare
    (2010) and Foreman-Mackey et al. (2013): a run should be many multiples of tau.
    """
    a = _as_2d(chains)
    ess = effective_sample_size(a)
    return float(a.size / ess) if ess > 0 else float("inf")


def summarize_chain_diagnostics(
    chains: np.ndarray,
    n_steps: Optional[int] = None,
) -> Dict[str, float]:
    """
    Rhat, ESS, tau and the run-length ratio n/tau for one parameter.

    A run is considered long enough when n_draws_per_chain > 50 * tau
    (Foreman-Mackey et al. 2013, emcee documentation).
    """
    a = _as_2d(chains)
    ess = effective_sample_size(a)
    tau = float(a.size / ess) if ess > 0 else float("inf")
    n_per_chain = float(n_steps if n_steps is not None else a.shape[0])
    return {
        "rhat": split_rhat(a),
        "ess": ess,
        "tau": tau,
        "n_over_tau": n_per_chain / tau if np.isfinite(tau) and tau > 0 else 0.0,
    }
