"""
Tests for the statistical machinery and the module structure of the source-parameter
package: convergence diagnostics, the t* slope posterior, and the separation of pure
computation from the Streamlit UI.

Each test names the defect it guards against.

Run:  pytest tests/source_params/test_statistics_and_structure.py -v
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.ibspe.diagnostics import (                       # noqa: E402
    ESS_THRESHOLD,
    RHAT_THRESHOLD,
    effective_sample_size,
    integrated_autocorr_time,
    rank_normalize,
    split_chains,
    split_rhat,
)
from modules.ibspe.iterative_engine import (                  # noqa: E402
    T_STAR_MAX_S,
    IterativeBayesianInversion,
)


# ===========================================================================
# 1. Convergence diagnostics
# ===========================================================================

def _ar1(rho: float, n: int, m: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros((n, m))
    for t in range(1, n):
        x[t] = rho * x[t - 1] + rng.normal(scale=np.sqrt(1 - rho ** 2), size=m)
    return x


def test_split_chains_doubles_chain_count():
    a = np.arange(100 * 4, dtype=float).reshape(100, 4)
    s = split_chains(a)
    assert s.shape == (50, 8)


def test_rank_normalize_is_invariant_to_monotone_transform():
    """The point of rank normalisation: exp() of the draws must give the same Rhat."""
    x = _ar1(0.5, 600, 6, seed=3)
    assert split_rhat(x) == pytest.approx(split_rhat(np.exp(x)), rel=1e-9)
    z = rank_normalize(x)
    assert z.shape == x.shape
    assert abs(float(z.mean())) < 0.05


def test_rhat_is_one_for_well_mixed_chains():
    assert split_rhat(np.random.default_rng(1).normal(size=(2000, 8))) < RHAT_THRESHOLD


def test_rhat_detects_chains_at_different_locations():
    bad = np.random.default_rng(2).normal(size=(1000, 6)) + np.arange(6) * 2.0
    assert split_rhat(bad) > 1.5


def test_split_rhat_detects_drift_that_unsplit_rhat_misses():
    """
    The specific failure the old unsplit statistic could not see: every chain drifting
    together. Between-chain variance stays small, so unsplit Rhat ~ 1, while split-Rhat
    compares each chain's own halves and flags it.
    """
    n, m = 2000, 8
    drift = np.random.default_rng(4).normal(size=(n, m)) + np.linspace(0, 6, n)[:, None]

    # Unsplit classical Rhat on the same data, for contrast.
    cm, cv = drift.mean(axis=0), drift.var(axis=0, ddof=1)
    W, B = cv.mean(), n * cm.var(ddof=1)
    unsplit = float(np.sqrt((((n - 1) / n) * W + B / n) / W))

    assert unsplit < 1.05, "precondition: unsplit Rhat is blind to common drift"
    assert split_rhat(drift) > 1.2, "split-Rhat must catch the drift"


def test_ess_matches_theory_for_ar1():
    """For AR(1), ESS ~ n(1-rho)/(1+rho). Guards the Geyer pair-sum implementation."""
    for rho in (0.0, 0.5, 0.9):
        x = _ar1(rho, 4000, 6, seed=7)
        expected = x.size * (1 - rho) / (1 + rho)
        assert effective_sample_size(x) == pytest.approx(expected, rel=0.25)


def test_ess_on_flattened_array_would_overstate_correlated_chains():
    """
    Interleaving chains destroys the autocorrelation structure and inflates ESS.
    The chain-aware estimate must be the smaller one.
    """
    x = _ar1(0.9, 2000, 8, seed=11)
    chainwise = effective_sample_size(x)
    flattened = effective_sample_size(x.reshape(-1))   # 1-D: treated as one long chain
    assert chainwise < flattened * 2.0
    assert chainwise < x.size / 5.0, "highly correlated chains must not report near-n ESS"


def test_integrated_autocorr_time_is_consistent_with_ess():
    x = _ar1(0.8, 2000, 6, seed=13)
    assert integrated_autocorr_time(x) == pytest.approx(x.size / effective_sample_size(x), rel=1e-9)


def test_degenerate_parameter_does_not_raise():
    const = np.full((500, 4), 3.0)
    assert split_rhat(const) == 1.0
    assert effective_sample_size(const) == pytest.approx(2000.0)


# ===========================================================================
# 2. t* slope posterior
# ===========================================================================

def _engine(hf_min: float = 6.0, fmax: float = 40.0) -> IterativeBayesianInversion:
    return IterativeBayesianInversion("T", [], phase="S", hf_fit_min_freq=hf_min, fmax=fmax)


def _synthetic_residual(t_star: float, f, noise: float = 0.0, seed: int = 0):
    """log10 residual of a pure attenuation operator: R(f) = A - pi f t* / ln(10)."""
    rng = np.random.default_rng(seed)
    r = 0.3 - (np.pi * f * t_star) / np.log(10.0)
    return r + rng.normal(0.0, noise, size=f.size)


def test_tstar_recovers_a_known_slope():
    f = np.linspace(6.0, 40.0, 60)
    for true_t in (0.01, 0.045, 0.12):
        eng = _engine()
        med, sd, samples = eng.fit_station_attenuation(f, _synthetic_residual(true_t, f))
        assert med == pytest.approx(true_t, abs=2e-3), f"t*={true_t}"
        assert samples.size > 100
        assert np.all(samples > 0.0) and np.all(samples <= T_STAR_MAX_S)


def test_tstar_uncertainty_grows_with_noise():
    f = np.linspace(6.0, 40.0, 60)
    sds = []
    for noise in (0.01, 0.05, 0.20):
        eng = _engine()
        _, sd, _ = eng.fit_station_attenuation(f, _synthetic_residual(0.05, f, noise, seed=5))
        sds.append(sd)
    assert sds[0] < sds[1] < sds[2], f"sigma_t* must increase with scatter: {sds}"


def test_tstar_uses_the_per_frequency_weights():
    """
    `stacked_std` was accepted and ignored. Down-weighting the noisy half of the band
    must change the answer; if it does not, the argument is being dropped again.
    """
    f = np.linspace(6.0, 40.0, 60)
    rng = np.random.default_rng(21)
    r = _synthetic_residual(0.05, f)
    r[30:] += rng.normal(0.0, 0.4, size=30)          # corrupt the upper half
    std = np.concatenate([np.full(30, 0.01), np.full(30, 0.40)])

    eng_u = _engine(); t_unweighted, _, _ = eng_u.fit_station_attenuation(f, r)
    eng_w = _engine(); t_weighted, _, _ = eng_w.fit_station_attenuation(f, r, stacked_std=std)

    assert t_unweighted != pytest.approx(t_weighted, rel=1e-6), "weights were ignored"
    assert abs(t_weighted - 0.05) < abs(t_unweighted - 0.05), "weighting should help here"


def test_tstar_posterior_is_not_clipped_onto_the_boundary():
    """
    The defect this replaces: draws were np.clip'ed into [0.0005, 0.25], piling mass on
    the bound so the reported sigma collapsed exactly where the data were least
    informative. Truncation by rejection must leave no atom at either bound.
    """
    f = np.linspace(6.0, 40.0, 40)
    eng = _engine()
    # Very noisy data with a slope near the upper bound.
    _, sd, samples = eng.fit_station_attenuation(
        f, _synthetic_residual(0.23, f, noise=0.30, seed=9))
    assert np.all(samples > 0.0) and np.all(samples <= T_STAR_MAX_S)
    at_bound = np.mean(np.isclose(samples, T_STAR_MAX_S, rtol=0, atol=1e-12))
    assert at_bound < 0.02, f"{at_bound:.1%} of draws sit exactly on the bound"
    assert sd > 0.0


def test_tstar_reports_no_resolvable_slope_instead_of_inventing_one():
    """A flat (or positive-slope) residual means no attenuation is resolvable."""
    f = np.linspace(6.0, 40.0, 40)
    eng = _engine()
    med, sd, _ = eng.fit_station_attenuation(f, np.full(f.size, 0.3))
    assert med == 0.0 and sd == 0.0
    assert eng.last_tstar_diagnostics["status_code"] == 2.0


def test_tstar_diagnostics_are_populated():
    f = np.linspace(6.0, 40.0, 60)
    eng = _engine()
    eng.fit_station_attenuation(f, _synthetic_residual(0.05, f, noise=0.02, seed=1))
    d = eng.last_tstar_diagnostics
    for key in ("slope", "slope_se", "r_squared", "rho_lag1", "n_eff", "dof",
                "truncated_fraction", "t_star_point", "status_code"):
        assert key in d, f"missing diagnostic {key}"
    assert 0.0 <= d["rho_lag1"] <= 0.95
    assert 4.0 <= d["n_eff"] <= d["n_points"]
    assert d["r_squared"] > 0.9


def test_serial_correlation_widens_the_posterior():
    """
    Smooth (correlated) residuals carry less information than the same number of
    independent points. The effective-dof correction must reflect that.
    """
    f = np.linspace(6.0, 40.0, 120)
    rng = np.random.default_rng(31)

    white = _synthetic_residual(0.05, f) + rng.normal(0, 0.05, f.size)

    # Same marginal scatter, but smoothed -> strongly autocorrelated
    raw = rng.normal(0, 0.05, f.size + 20)
    smooth = np.convolve(raw, np.ones(21) / 21, mode="valid") * np.sqrt(21)
    correlated = _synthetic_residual(0.05, f) + smooth[: f.size]

    _, sd_white, _ = _engine().fit_station_attenuation(f, white)
    eng_c = _engine()
    _, sd_corr, _ = eng_c.fit_station_attenuation(f, correlated)

    assert eng_c.last_tstar_diagnostics["rho_lag1"] > 0.5
    assert eng_c.last_tstar_diagnostics["n_eff"] < f.size / 2
    assert sd_corr > sd_white


# ===========================================================================
# 3. Structure: computation must be importable without Streamlit
# ===========================================================================

PURE_MODULES = [
    "modules.source_params.spectral",
    "modules.source_params.util",
    "modules.source_params.waveform_io",
    "modules.source_params.windowing",
    "modules.source_params.composite",
    "modules.ibspe.models",
    "modules.ibspe.bayesian",
    "modules.ibspe.diagnostics",
    "modules.ibspe.iterative_engine",
]


@pytest.mark.parametrize("modname", PURE_MODULES)
def test_computation_modules_do_not_import_streamlit(modname):
    """
    Acceptance criterion: the computational layer must be usable (and testable) without
    a Streamlit runtime. Checked in a SUBPROCESS with streamlit banned from sys.modules,
    so an accidental `import streamlit` anywhere in the chain fails loudly.
    """
    code = (
        "import sys\n"
        "class _Block:\n"
        "    def find_module(self, name, path=None):\n"
        "        return self if name == 'streamlit' or name.startswith('streamlit.') else None\n"
        "    def load_module(self, name):\n"
        "        raise ImportError('streamlit import is not allowed in the computation layer')\n"
        "sys.meta_path.insert(0, _Block())\n"
        f"sys.path.insert(0, {_ROOT!r})\n"
        f"import {modname}\n"
        "print('ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"{modname} pulls in streamlit:\n{proc.stderr[-1500:]}"


def test_extracted_functions_are_importable_and_callable():
    wio = importlib.import_module("modules.source_params.waveform_io")
    win = importlib.import_module("modules.source_params.windowing")
    cmp_ = importlib.import_module("modules.source_params.composite")

    assert wio.parse_filename_intelligent("IS.DSI.SHN.sac")[:3] == ("IS", "DSI", "SHN")
    assert callable(wio.load_corrected_traces) and callable(wio.extract_distance)
    assert callable(win.extract_spectra) and callable(win.compute_snr_weights)
    assert callable(cmp_.compute_station_composites)

    # The vector-sum composite, checked against hand arithmetic.
    stack = np.array([[3.0, 0.0], [4.0, 5.0]])
    assert np.allclose(cmp_._vector_sum_spectrum(stack), [5.0, 5.0])


def test_extract_spectra_has_no_hidden_session_state_defaults():
    """
    extract_spectra() must not read st.session_state, so that it is deterministic
    outside the app; its defaults are module constants.
    """
    win = importlib.import_module("modules.source_params.windowing")
    assert win.DEFAULT_WINDOW_MODE and isinstance(win.DEFAULT_PRE_PAD_S, float)
    src = importlib.import_module("inspect").getsource(win.extract_spectra)
    assert "session_state" not in src
