"""IB-SPE convergence test is a user choice that changes only the status label."""
import os
import sys

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, APP)

from modules.ibspe.bayesian import (BayesianMCMCConfig, CONVERGENCE_CRITERIA,  # noqa: E402
                                    run_event_mcmc)
from modules.ibspe.diagnostics import RHAT_THRESHOLD  # noqa: E402

PHYS = dict(rho=2700.0, beta=3500.0, F=0.63, rp=1.0, part=1.0, kc=0.37, free_surface=2.0)


def _spectrum():
    f = np.logspace(np.log10(0.4), np.log10(40), 300)
    om, fc = 1e-6, 4.0
    v = 2 * np.pi * f * om / (1 + (f / fc) ** 2)
    rng = np.random.default_rng(3)
    return f, v * np.exp(rng.normal(0, 0.1, f.size))


def _run(crit):
    f, v = _spectrum()
    np.random.seed(11)
    cfg = BayesianMCMCConfig(n_walkers=16, n_steps=600, burn_in=200, convergence_criterion=crit)
    return run_event_mcmc("T", f, v, 30.0, config=cfg, physics_params=PHYS)


def test_default_is_ess_and_choices_listed():
    assert BayesianMCMCConfig().convergence_criterion == "ess"
    assert set(CONVERGENCE_CRITERIA) == {"ess", "rhat", "both"}


def test_criterion_changes_label_not_estimates():
    r_ess, r_rhat = _run("ess"), _run("rhat")
    assert np.isclose(r_ess.fc_median, r_rhat.fc_median)
    assert np.isclose(r_ess.stress_drop_median, r_rhat.stress_drop_median)
    assert "R-hat" not in r_ess.identifiability_flag
    worst = max(v for v in r_rhat.r_hat.values() if np.isfinite(v))
    if worst > RHAT_THRESHOLD:
        assert "R-hat" in r_rhat.identifiability_flag
