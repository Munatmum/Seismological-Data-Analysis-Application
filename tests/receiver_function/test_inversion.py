"""
Tests for the joint inversion, above all for the Rayleigh dispersion forward.

The dispersion solver is the part of this module most capable of being confidently
wrong, so it is checked against a closed-form answer (the homogeneous half space, where
the propagator formulation reduces algebraically to the classical Rayleigh equation) and
against the physical asymptotes of a layered model.

Run:  pytest tests/receiver_function/test_inversion.py -v
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.receiver_function.core.inversion import (                           # noqa: E402
    InversionSetup,
    VsProfile,
    brocher_density,
    halfspace_basis,
    joint_misfit,
    predict_receiver_function,
    rayleigh_dispersion,
    rayleigh_homogeneous,
    rayleigh_phase_velocity,
    rayleigh_secular,
    run_inversion,
    system_matrix,
)


def _thin_over_halfspace(vs=3.6, kappa=1.75, vs_h=4.47) -> VsProfile:
    """A negligibly thin layer: the model is effectively a homogeneous half space."""
    return VsProfile(thickness=[0.001], vs=[vs], kappa=[kappa],
                     vs_halfspace=vs_h, kappa_halfspace=kappa)


def _crust_over_mantle(h=35.0, vs=3.6) -> VsProfile:
    return VsProfile(thickness=[h], vs=[vs], kappa=[1.75],
                     vs_halfspace=4.47, kappa_halfspace=1.80)


# ===========================================================================
# The system matrix
# ===========================================================================

@pytest.mark.parametrize("period,c", [(10.0, 3.0), (20.0, 3.2), (50.0, 4.0)])
def test_system_matrix_eigenvalues_are_the_vertical_slownesses(period, c):
    """
    The cheapest possible check that the matrix is right: its eigenvalues must be
    exactly +/- sqrt(k^2 - omega^2/v^2) for the P and S velocities. A single sign or
    factor error anywhere in the matrix breaks this.
    """
    vp, vs, rho = 6.3, 3.6, 2.8
    omega = 2.0 * np.pi / period
    k = omega / c
    eigenvalues = np.linalg.eigvals(system_matrix(vp, vs, rho, k, omega))

    nu_p = np.sqrt(complex(k ** 2 - omega ** 2 / vp ** 2))
    nu_s = np.sqrt(complex(k ** 2 - omega ** 2 / vs ** 2))
    expected = np.array([nu_p, -nu_p, nu_s, -nu_s])

    assert np.allclose(np.sort(np.abs(eigenvalues)), np.sort(np.abs(expected)), atol=1e-10)


def test_halfspace_basis_is_none_when_no_trapped_mode_exists():
    """Above the half-space shear velocity there is nothing to decay; say so."""
    omega = 2.0 * np.pi / 20.0
    k = omega / 5.0                     # c = 5.0 > vs = 4.47
    assert halfspace_basis(8.04, 4.47, 3.3, k, omega) is None


def test_halfspace_basis_columns_decay_and_are_independent():
    omega = 2.0 * np.pi / 20.0
    k = omega / 3.5
    basis = halfspace_basis(8.04, 4.47, 3.3, k, omega)
    assert basis is not None and basis.shape == (4, 2)
    assert np.linalg.matrix_rank(basis) == 2


# ===========================================================================
# The dispersion forward, against closed-form answers
# ===========================================================================

def test_homogeneous_half_space_reproduces_the_classical_rayleigh_root():
    """
    With no layering the propagator formulation reduces algebraically to

        (2 - c^2/b^2)^2 = 4 sqrt(1 - c^2/a^2) sqrt(1 - c^2/b^2)

    so the solver and the closed form must agree to numerical precision. This is the
    single most important assertion in the module.
    """
    vs, kappa = 3.6, 1.75
    exact = rayleigh_homogeneous(vs * kappa, vs)
    for period in (5.0, 20.0, 100.0):
        got = rayleigh_phase_velocity(_thin_over_halfspace(vs=vs, kappa=kappa, vs_h=vs),
                                      period)
        assert got == pytest.approx(exact, rel=1e-4), f"T = {period} s"


def test_rayleigh_velocity_ratio_matches_the_textbook_value():
    """For a Poisson solid (Vp/Vs = sqrt(3)) the ratio c_R/Vs is 0.9194."""
    vs = 3.5
    exact = rayleigh_homogeneous(vs * np.sqrt(3.0), vs)
    assert exact / vs == pytest.approx(0.9194, abs=2e-4)


def test_homogeneous_dispersion_is_flat():
    """A homogeneous half space has no dispersion; any trend is a solver artefact."""
    profile = _thin_over_halfspace(vs=3.6, vs_h=3.6)
    c = rayleigh_dispersion(profile, [5.0, 10.0, 20.0, 50.0, 100.0])
    assert np.all(np.isfinite(c))
    assert np.ptp(c) < 1e-3, f"spread {np.ptp(c):.2e} km/s across periods"


def test_layered_dispersion_runs_between_the_two_rayleigh_velocities():
    """
    Physical asymptotes: short periods sample only the crust and approach its Rayleigh
    velocity; long periods sample the mantle and approach the half space's.
    """
    profile = _crust_over_mantle(h=35.0, vs=3.6)
    c_crust = rayleigh_homogeneous(3.6 * 1.75, 3.6)
    c_mantle = rayleigh_homogeneous(4.47 * 1.80, 4.47)

    short = rayleigh_phase_velocity(profile, 5.0)
    long = rayleigh_phase_velocity(profile, 150.0)

    assert short == pytest.approx(c_crust, rel=0.02), f"{short:.3f} vs {c_crust:.3f}"
    assert c_crust < long < c_mantle * 1.01
    assert long > 0.95 * c_mantle * 0.98


def test_layered_dispersion_is_monotonic_for_a_velocity_increase():
    """A monotonically faster structure with depth gives monotonically faster c(T)."""
    profile = _crust_over_mantle()
    periods = np.array([5.0, 10.0, 20.0, 30.0, 50.0, 80.0, 120.0])
    c = rayleigh_dispersion(profile, periods)
    assert np.all(np.isfinite(c))
    assert np.all(np.diff(c) > -1e-6), f"not monotonic: {np.round(c, 4)}"


def test_a_thicker_crust_slows_the_long_period_end():
    """More slow material to sample means a lower phase velocity at a given period."""
    thin = rayleigh_phase_velocity(_crust_over_mantle(h=25.0), 30.0)
    thick = rayleigh_phase_velocity(_crust_over_mantle(h=50.0), 30.0)
    assert thick < thin


def test_a_faster_crust_raises_the_whole_curve():
    slow = rayleigh_dispersion(_crust_over_mantle(vs=3.3), [10.0, 20.0, 40.0])
    fast = rayleigh_dispersion(_crust_over_mantle(vs=3.9), [10.0, 20.0, 40.0])
    assert np.all(fast > slow)


def test_secular_function_is_nan_above_the_halfspace_velocity():
    profile = _crust_over_mantle()
    assert np.isnan(rayleigh_secular(profile, 20.0, 5.0))


def test_secular_function_changes_sign_across_the_root():
    profile = _crust_over_mantle()
    c = rayleigh_phase_velocity(profile, 20.0)
    lo = rayleigh_secular(profile, 20.0, c - 0.02)
    hi = rayleigh_secular(profile, 20.0, c + 0.02)
    assert np.sign(lo) != np.sign(hi)


def test_multilayer_dispersion_is_finite_and_ordered():
    profile = VsProfile(thickness=[2.0, 8.0, 25.0], vs=[2.4, 3.4, 3.8],
                        kappa=[1.9, 1.75, 1.75], vs_halfspace=4.47)
    c = rayleigh_dispersion(profile, [4.0, 8.0, 16.0, 32.0, 64.0])
    assert np.all(np.isfinite(c))
    assert np.all(np.diff(c) > -1e-6)


# ===========================================================================
# Profile bookkeeping
# ===========================================================================

def test_density_relation_is_in_range_for_crustal_velocities():
    """Brocher (2005) Eq. 1 must give plausible crustal and mantle densities."""
    assert brocher_density(6.0) == pytest.approx(2.7, abs=0.15)
    assert brocher_density(8.0) == pytest.approx(3.3, abs=0.2)


def test_profile_derives_vp_and_density():
    profile = VsProfile(thickness=[10.0, 20.0], vs=[3.2, 3.7], kappa=1.75)
    assert np.allclose(profile.vp, [5.6, 6.475])
    assert np.all(profile.rho > 2.0) and np.all(profile.rho < 3.2)
    assert np.allclose(profile.depths, [10.0, 30.0])


def test_profile_rejects_inconsistent_or_unphysical_input():
    with pytest.raises(ValueError, match="same number of layers"):
        VsProfile(thickness=[10.0, 20.0], vs=[3.5])
    with pytest.raises(ValueError, match="thicknesses must be positive"):
        VsProfile(thickness=[0.0], vs=[3.5])
    with pytest.raises(ValueError, match="Vp/Vs must exceed 1"):
        VsProfile(thickness=[10.0], vs=[3.5], kappa=[0.9])


def test_step_profile_is_a_staircase_ending_in_the_half_space():
    profile = VsProfile(thickness=[10.0, 20.0], vs=[3.2, 3.7], vs_halfspace=4.4)
    depth, vs = profile.step_profile()
    assert depth[0] == 0.0 and depth[-1] > 30.0
    assert vs[0] == pytest.approx(3.2)
    assert vs[-1] == pytest.approx(4.4)


def test_receiver_function_forward_places_the_conversion_correctly():
    from modules.receiver_function.core.hk import predicted_times

    profile = _crust_over_mantle(h=35.0, vs=3.6)
    rf = predict_receiver_function(profile, rayp=0.06, dt=0.05, npts=1024,
                                   tshift=10.0, gauss_a=2.5)
    time = np.arange(1024) * 0.05 - 10.0
    expected = predicted_times(35.0, 1.75, 6.3, np.array([0.06]))[0][0]

    window = (time > 1.0) & (time < 12.0)
    peak_time = float(time[window][int(np.argmax(rf[window]))])
    assert peak_time == pytest.approx(expected, abs=0.15)


# ===========================================================================
# Misfit and sampling
# ===========================================================================

def _observations(profile: VsProfile, periods=(10.0, 20.0, 30.0, 40.0)):
    dispersion = rayleigh_dispersion(profile, periods)
    rf = predict_receiver_function(profile, 0.06, 0.05, 512, 5.0, 2.5)
    time = np.arange(512) * 0.05 - 5.0
    return rf, time, np.array(periods), dispersion


def test_misfit_is_zero_for_the_true_model():
    truth = _crust_over_mantle(h=35.0, vs=3.6)
    rf, time, periods, dispersion = _observations(truth)
    setup = InversionSetup(rf_observed=rf, rf_time=time, periods=periods,
                           phase_velocity=dispersion, n_layers=1,
                           thickness_init=np.array([35.0]), vs_init=np.array([3.6]))
    rf_chi2, disp_chi2, _rf, _disp = joint_misfit(truth, setup)
    assert rf_chi2 < 1e-6 and disp_chi2 < 1e-6


def test_misfit_increases_away_from_the_truth():
    truth = _crust_over_mantle(h=35.0, vs=3.6)
    rf, time, periods, dispersion = _observations(truth)
    setup = InversionSetup(rf_observed=rf, rf_time=time, periods=periods,
                           phase_velocity=dispersion, n_layers=1)

    near = joint_misfit(_crust_over_mantle(h=36.0, vs=3.62), setup)
    far = joint_misfit(_crust_over_mantle(h=48.0, vs=3.2), setup)
    assert sum(far[:2]) > sum(near[:2])


def test_failed_dispersion_forward_is_infinitely_bad_not_silently_good():
    """
    A model for which no mode exists must be rejected. Returning a default or a zero
    misfit would let the sampler wander into non-physical models.
    """
    truth = _crust_over_mantle()
    _rf, _t, periods, dispersion = _observations(truth)
    setup = InversionSetup(periods=periods, phase_velocity=dispersion, n_layers=1)
    # A half space slower than the observed phase velocities admits no trapped mode.
    broken = VsProfile(thickness=[35.0], vs=[3.6], vs_halfspace=1.6)
    _rf_chi2, disp_chi2, _p, _d = joint_misfit(broken, setup)
    assert np.isinf(disp_chi2)


def test_setup_requires_at_least_one_dataset():
    with pytest.raises(ValueError, match="at least one data set"):
        InversionSetup().validate()


def test_setup_rejects_mismatched_arrays():
    with pytest.raises(ValueError, match="same length"):
        InversionSetup(rf_observed=np.zeros(10), rf_time=np.zeros(9)).validate()
    with pytest.raises(ValueError, match="same length"):
        InversionSetup(periods=np.zeros(5), phase_velocity=np.zeros(4)).validate()


def test_setup_packing_round_trips():
    setup = InversionSetup(periods=np.array([10.0]), phase_velocity=np.array([3.5]),
                           n_layers=3, vs_init=np.array([3.1, 3.5, 3.8]),
                           thickness_init=np.array([5.0, 10.0, 20.0]))
    vector = setup.initial_vector()
    assert vector.size == setup.n_parameters == 6
    profile = setup.unpack(vector)
    assert np.allclose(profile.vs, [3.1, 3.5, 3.8])
    assert np.allclose(profile.thickness, [5.0, 10.0, 20.0])


def test_prior_rejects_out_of_bounds_models():
    setup = InversionSetup(periods=np.array([10.0]), phase_velocity=np.array([3.5]),
                           n_layers=1, vs_bounds=(3.0, 4.0),
                           thickness_bounds=(10.0, 40.0))
    assert setup.log_prior(np.array([3.5, 20.0])) == 0.0
    assert np.isinf(setup.log_prior(np.array([2.0, 20.0])))
    assert np.isinf(setup.log_prior(np.array([3.5, 90.0])))


@pytest.mark.slow
def test_inversion_recovers_a_one_layer_crust():
    """
    End-to-end: synthesise both data sets from a known crust and require the posterior
    median to recover its thickness and velocity.
    """
    truth = _crust_over_mantle(h=35.0, vs=3.6)
    rf, time, periods, dispersion = _observations(
        truth, periods=(8.0, 12.0, 18.0, 25.0, 35.0, 50.0))

    setup = InversionSetup(
        rf_observed=rf, rf_time=time, periods=periods, phase_velocity=dispersion,
        n_layers=1, vs_init=np.array([3.3]), thickness_init=np.array([30.0]),
        vs_bounds=(3.0, 4.2), thickness_bounds=(20.0, 50.0),
        rf_sigma=0.02, dispersion_sigma=0.02,
        n_steps=3600, n_walkers=12, burn_fraction=0.4, dispersion_scan=80,
        random_seed=3,
    )
    result = run_inversion(setup)

    assert result.samples.shape[0] > 50
    assert float(result.median_profile.vs[0]) == pytest.approx(3.6, abs=0.2)
    assert float(result.median_profile.thickness[0]) == pytest.approx(35.0, abs=4.0)
    assert result.vs_median.size == result.depth_grid.size
    assert np.all(result.vs_p16 <= result.vs_median + 1e-9)
    assert np.all(result.vs_p84 >= result.vs_median - 1e-9)
    assert "n_samples" in result.summary()


def test_single_dataset_inversions_warn_about_what_they_cannot_resolve():
    truth = _crust_over_mantle()
    rf, time, periods, dispersion = _observations(truth, periods=(10.0, 20.0, 30.0))

    rf_only = run_inversion(InversionSetup(
        rf_observed=rf, rf_time=time, n_layers=1, vs_init=np.array([3.6]),
        thickness_init=np.array([35.0]), n_steps=120, n_walkers=8,
        dispersion_scan=60, random_seed=1))
    assert any("Receiver function only" in w for w in rf_only.warnings)

    disp_only = run_inversion(InversionSetup(
        periods=periods, phase_velocity=dispersion, n_layers=1,
        vs_init=np.array([3.6]), thickness_init=np.array([35.0]),
        n_steps=120, n_walkers=8, dispersion_scan=60, random_seed=1))
    assert any("Dispersion only" in w for w in disp_only.warnings)


def test_inversion_refuses_a_starting_model_outside_the_prior():
    truth = _crust_over_mantle()
    _rf, _t, periods, dispersion = _observations(truth, periods=(20.0,))
    with pytest.raises(ValueError, match="zero posterior probability"):
        run_inversion(InversionSetup(
            periods=periods, phase_velocity=dispersion, n_layers=1,
            vs_init=np.array([9.0]), thickness_init=np.array([35.0]),
            vs_bounds=(3.0, 4.0), n_steps=50))
