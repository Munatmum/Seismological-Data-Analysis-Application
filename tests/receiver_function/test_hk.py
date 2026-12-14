"""
Unit tests for H-kappa stacking.

The headline test is the acceptance criterion from the module specification: build
receiver functions from a known crust (H = 35 km, kappa = 1.75) and require the grid
search to recover both, with the truth inside the bootstrap confidence interval.

Run:  pytest tests/receiver_function/test_hk.py -v
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.receiver_function.core.hk import (                               # noqa: E402
    HKParameters,
    RFTrace,
    batch_hk,
    bootstrap_hk,
    curvature_uncertainty,
    hk_stack,
    predicted_times,
    stack_grid,
)
from modules.receiver_function.core.synthetics import (                       # noqa: E402
    LayeredModel,
    synthetic_rf,
    synthetic_station_set,
)

TRUE_H = 35.0
TRUE_KAPPA = 1.75
TRUE_VP = 6.3


def _traces(h=TRUE_H, kappa=TRUE_KAPPA, vp=TRUE_VP, n=20, noise=0.0,
            gain=3.0, seed=11, rayp_range=(0.045, 0.078)):
    """Synthetic receiver functions for a known crust, spanning teleseismic distances."""
    model = LayeredModel.single_crust(h, vp, kappa)
    rng = np.random.default_rng(seed)
    rayps = np.linspace(*rayp_range, n)
    out = []
    for i, p in enumerate(rayps):
        rf, time, _truth = synthetic_rf(
            model, rayp=float(p), dt=0.05, npts=1024, tshift=10.0, gauss_a=2.5,
            conversion_gain=gain, noise=noise, seed=int(rng.integers(0, 2 ** 31)),
        )
        out.append(RFTrace(data=rf, time=time, rayp=float(p), label=f"E{i:02d}"))
    return out


def _params(**kw) -> HKParameters:
    base = dict(h_min=25.0, h_max=50.0, h_step=0.25,
                k_min=1.60, k_max=1.95, k_step=0.005,
                vp=TRUE_VP, n_bootstrap=200, random_seed=7)
    base.update(kw)
    return HKParameters(**base)


# ===========================================================================
# Forward times
# ===========================================================================

def test_predicted_times_match_hand_calculation():
    """Zhu & Kanamori (2000) Eq. 1-3, computed independently."""
    h, kappa, vp, p = 35.0, 1.75, 6.3, 0.06
    vs = vp / kappa
    eta_p = np.sqrt(1.0 / vp ** 2 - p ** 2)
    eta_s = np.sqrt(1.0 / vs ** 2 - p ** 2)

    t_ps, t_ppps, t_psps = predicted_times(h, kappa, vp, np.array([p]))
    assert t_ps[0] == pytest.approx(h * (eta_s - eta_p), rel=1e-12)
    assert t_ppps[0] == pytest.approx(h * (eta_s + eta_p), rel=1e-12)
    assert t_psps[0] == pytest.approx(2.0 * h * eta_s, rel=1e-12)


def test_phase_ordering_is_physical():
    """Ps arrives first, then PpPs, then PsPs+PpSs."""
    t_ps, t_ppps, t_psps = predicted_times(35.0, 1.75, 6.3, np.array([0.06]))
    assert t_ps[0] < t_ppps[0] < t_psps[0]


def test_times_scale_linearly_with_thickness():
    t1, _, _ = predicted_times(30.0, 1.75, 6.3, np.array([0.06]))
    t2, _, _ = predicted_times(60.0, 1.75, 6.3, np.array([0.06]))
    assert t2[0] == pytest.approx(2.0 * t1[0], rel=1e-12)


def test_ps_delay_increases_with_kappa():
    """A slower crust (larger Vp/Vs) delays the conversion -- the H/kappa trade-off."""
    delays = [predicted_times(35.0, k, 6.3, np.array([0.06]))[0][0]
              for k in (1.65, 1.75, 1.85)]
    assert delays[0] < delays[1] < delays[2]


def test_evanescent_s_leg_returns_nan_not_zero():
    """
    p > 1/Vs has no propagating S leg. Returning 0.0 would place a phantom arrival at
    zero delay and build a false ridge in the stack.
    """
    t_ps, _, _ = predicted_times(35.0, 1.75, 6.3, np.array([0.5]))
    assert np.isnan(t_ps[0])


def test_predicted_times_broadcast_over_a_grid():
    h = np.linspace(20, 60, 7)[:, None]
    k = np.linspace(1.6, 2.0, 5)[None, :]
    t_ps, t_ppps, t_psps = predicted_times(h, k, 6.3, np.array(0.06))
    assert t_ps.shape == (7, 5) and t_ppps.shape == (7, 5) and t_psps.shape == (7, 5)


# ===========================================================================
# The acceptance criterion
# ===========================================================================

def test_recovers_known_crust_noise_free():
    """H = 35 km, kappa = 1.75 must come back from noise-free synthetics."""
    res = hk_stack(_traces(), _params())
    assert res.h == pytest.approx(TRUE_H, abs=0.5), f"H = {res.h:.2f} km"
    assert res.kappa == pytest.approx(TRUE_KAPPA, abs=0.02), f"kappa = {res.kappa:.3f}"
    assert res.n_traces == 20
    assert res.vs == pytest.approx(TRUE_VP / TRUE_KAPPA, abs=0.05)


def test_truth_lies_inside_the_bootstrap_interval():
    """The stated acceptance criterion: truth within the bootstrap CI."""
    res = hk_stack(_traces(noise=0.01), _params(n_bootstrap=200))
    assert res.h_bootstrap.size == 200
    assert res.h_ci[0] <= TRUE_H <= res.h_ci[1], f"H CI {res.h_ci} excludes {TRUE_H}"
    assert res.k_ci[0] <= TRUE_KAPPA <= res.k_ci[1], f"kappa CI {res.k_ci} excludes {TRUE_KAPPA}"


@pytest.mark.parametrize("h_true,k_true", [(28.0, 1.68), (35.0, 1.75), (45.0, 1.85)])
def test_recovers_a_range_of_crusts(h_true, k_true):
    res = hk_stack(_traces(h=h_true, kappa=k_true), _params(k_max=1.98))
    assert res.h == pytest.approx(h_true, abs=0.75), f"H {res.h:.2f} vs {h_true}"
    assert res.kappa == pytest.approx(k_true, abs=0.03), f"kappa {res.kappa:.3f} vs {k_true}"


def test_recovery_survives_realistic_noise():
    res = hk_stack(_traces(noise=0.03, n=25, seed=3), _params(n_bootstrap=200))
    assert res.h == pytest.approx(TRUE_H, abs=2.0)
    assert res.kappa == pytest.approx(TRUE_KAPPA, abs=0.06)


def test_confidence_interval_widens_with_noise():
    quiet = hk_stack(_traces(noise=0.005, seed=2), _params(n_bootstrap=200))
    noisy = hk_stack(_traces(noise=0.06, seed=2), _params(n_bootstrap=200))
    width_quiet = quiet.h_ci[1] - quiet.h_ci[0]
    width_noisy = noisy.h_ci[1] - noisy.h_ci[0]
    assert width_noisy >= width_quiet, f"{width_noisy:.2f} vs {width_quiet:.2f} km"


# ===========================================================================
# Stack behaviour
# ===========================================================================

def test_stack_is_normalised_by_trace_count():
    """Doubling the dataset with copies must not change the stack amplitude."""
    traces = _traces(n=10)
    one = stack_grid(traces, _params())
    two = stack_grid(list(traces) + list(traces), _params())
    assert np.allclose(one, two, atol=1e-12)


def test_stack_peaks_at_the_true_model():
    traces = _traces()
    p = _params()
    stack = stack_grid(traces, p)
    i, j = np.unravel_index(int(np.argmax(stack)), stack.shape)
    assert p.h_axis()[i] == pytest.approx(TRUE_H, abs=0.5)
    assert p.k_axis()[j] == pytest.approx(TRUE_KAPPA, abs=0.02)


def test_weights_are_normalised():
    """Scaling all three weights must not change the result."""
    traces = _traces()
    a = stack_grid(traces, _params(w1=0.7, w2=0.2, w3=0.1))
    b = stack_grid(traces, _params(w1=7.0, w2=2.0, w3=1.0))
    assert np.allclose(a, b, rtol=1e-12)


def test_amplitudes_outside_the_trace_contribute_nothing():
    """
    A prediction falling off the end of the record must contribute 0, not the edge
    sample -- otherwise a ridge appears at the edge of the H grid.
    """
    tr = RFTrace(data=np.ones(100), time=np.linspace(0, 5, 100), rayp=0.06)
    assert tr.amplitude_at(np.array([-10.0]))[0] == 0.0
    assert tr.amplitude_at(np.array([500.0]))[0] == 0.0
    assert tr.amplitude_at(np.array([2.5]))[0] == pytest.approx(1.0)


def test_zero_weight_traces_are_ignored():
    good = _traces(n=8)
    dead = RFTrace(data=np.ones(1024) * 99.0, time=good[0].time, rayp=0.06, weight=0.0)
    a = stack_grid(good, _params())
    b = stack_grid(list(good) + [dead], _params())
    assert np.allclose(a, b, atol=1e-12)


# ===========================================================================
# Uncertainty machinery
# ===========================================================================

def test_bootstrap_returns_the_requested_number_of_resamples():
    h, k = bootstrap_hk(_traces(n=12), _params(n_bootstrap=150))
    assert h.size == 150 and k.size == 150
    assert np.all(np.isfinite(h)) and np.all(np.isfinite(k))


def test_bootstrap_is_reproducible_given_a_seed():
    a_h, a_k = bootstrap_hk(_traces(n=10), _params(n_bootstrap=50, random_seed=99))
    b_h, b_k = bootstrap_hk(_traces(n=10), _params(n_bootstrap=50, random_seed=99))
    assert np.array_equal(a_h, b_h) and np.array_equal(a_k, b_k)


def test_too_few_traces_gives_no_interval_rather_than_a_narrow_one():
    """Two traces cannot support a bootstrap; the module must say so, not guess."""
    res = hk_stack(_traces(n=2), _params())
    assert np.isnan(res.h_ci[0]) and np.isnan(res.h_ci[1])
    assert any("three" in w for w in res.warnings)


def test_curvature_uncertainty_is_nan_on_a_grid_edge():
    stack = np.zeros((10, 10))
    stack[0, 0] = 1.0                      # maximum pinned to the corner
    h_sig, k_sig = curvature_uncertainty(stack, np.arange(10.0), np.arange(10.0))
    assert np.isnan(h_sig) and np.isnan(k_sig)


def test_curvature_uncertainty_is_finite_for_an_interior_peak():
    res = hk_stack(_traces(), _params())
    assert np.isfinite(res.h_sigma_curvature)
    assert np.isfinite(res.k_sigma_curvature)


# ===========================================================================
# Warnings: the module must say when it is being asked something unreasonable
# ===========================================================================

def test_warns_when_the_solution_hits_the_grid_edge():
    res = hk_stack(_traces(h=45.0), _params(h_min=25.0, h_max=36.0))
    assert any("edge of the search range" in w for w in res.warnings)


def test_truncated_grid_returns_a_plausible_but_wrong_interior_solution():
    """
    Documents the trap this module warns about. A true 45 km crust searched only to
    40 km does NOT pin the peak to the edge: the H-kappa trade-off moves it inward to
    H ~ 38.5 km with a compensating kappa ~ 1.88, which looks like a clean result.
    Only the border-energy check catches it.
    """
    res = hk_stack(_traces(h=45.0), _params(h_min=25.0, h_max=40.0, n_bootstrap=20))

    assert 36.0 < res.h < 40.0, "precondition: the peak migrates inward, not to the edge"
    assert not any("sits at the edge" in w for w in res.warnings), (
        "precondition: the naive edge test does not fire here")
    assert any("leaving the grid" in w for w in res.warnings), (
        "the border-energy check must catch a truncated solution ridge")


def test_no_border_warning_for_a_well_contained_solution():
    res = hk_stack(_traces(), _params(h_min=25.0, h_max=50.0, n_bootstrap=20))
    assert not any("leaving the grid" in w for w in res.warnings), res.warnings


def test_warns_when_ray_parameters_barely_vary():
    """H and kappa separate only if the ray parameters span a range."""
    res = hk_stack(_traces(n=12, rayp_range=(0.0600, 0.0602)), _params())
    assert any("Ray parameters span" in w for w in res.warnings)


def test_warns_on_a_small_dataset():
    res = hk_stack(_traces(n=5), _params())
    assert any("receiver functions" in w for w in res.warnings)


def test_vp_grid_search_flags_the_tradeoff():
    res = hk_stack(_traces(), _params(vp_grid=[6.0, 6.3, 6.6]))
    assert res.vp in (6.0, 6.3, 6.6)
    assert any("trade off" in w for w in res.warnings)


# ===========================================================================
# Validation and batch mode
# ===========================================================================

def test_empty_input_raises():
    with pytest.raises(ValueError, match="at least one receiver function"):
        hk_stack([], _params())


def test_invalid_grid_raises():
    for bad in (dict(h_min=50.0, h_max=20.0), dict(k_min=2.0, k_max=1.6),
                dict(k_min=0.9, k_max=1.2), dict(vp=-1.0)):
        with pytest.raises(ValueError):
            _params(**bad).validate()


def test_negative_weights_raise():
    with pytest.raises(ValueError, match="positive"):
        _params(w1=-1.0, w2=-1.0, w3=-1.0).normalised_weights()


def test_batch_mode_reports_failures_instead_of_dropping_stations():
    data = {"AAA": _traces(n=12), "BBB": []}
    rows, results = batch_hk(data, _params(n_bootstrap=20))
    assert len(rows) == 2, "a failing station must still appear in the table"
    assert "AAA" in results and "BBB" not in results
    bad = next(r for r in rows if r["station"] == "BBB")
    assert "error" in bad and np.isnan(bad["H_km"])


def test_result_row_is_export_ready():
    res = hk_stack(_traces(), _params(n_bootstrap=50))
    row = res.as_row("TEST")
    for key in ("station", "H_km", "H_lo", "H_hi", "kappa", "kappa_lo", "kappa_hi",
                "Vp_km_s", "Vs_km_s", "n_rfs"):
        assert key in row
    assert row["station"] == "TEST"
    assert row["n_rfs"] == 20


def test_moho_times_are_consistent_with_the_solution():
    res = hk_stack(_traces(), _params())
    times = res.moho_times
    assert times["Ps"] < times["PpPs"] < times["PsPs+PpSs"]
    assert 3.0 < times["Ps"] < 6.0


def test_station_set_helper_produces_usable_traces():
    records, truth = synthetic_station_set(n_events=8, noise=0.01)
    traces = [RFTrace(data=r["data"], time=r["time"], rayp=r["rayp"]) for r in records]
    res = hk_stack(traces, _params(n_bootstrap=50))
    assert res.h == pytest.approx(truth["H_km"], abs=2.5)
    assert res.n_traces == 8
