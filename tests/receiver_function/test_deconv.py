"""
Unit tests for the three deconvolution estimators.

Every test is against a synthetic whose exact answer is known analytically, so a
failure localises to the estimator rather than to the data.

Run:  pytest tests/receiver_function/test_deconv.py -v
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.receiver_function.core.deconv import (                        # noqa: E402
    METHODS,
    apply_gaussian,
    deconvolve,
    gaussian_filter_spectrum,
    iterative_deconvolve,
    multitaper_deconvolve,
    variance_reduction,
    waterlevel_deconvolve,
)
from modules.receiver_function.core.synthetics import (                    # noqa: E402
    LayeredModel,
    gaussian_pulse,
    ricker,
    synthetic_rf,
    synthetic_zr,
)

DT = 0.05
NPTS = 1024
TSHIFT = 10.0
GAUSS_A = 2.5


def _peak_time(rf: np.ndarray, time: np.ndarray) -> float:
    return float(time[int(np.argmax(rf))])


def _peaks_above(rf: np.ndarray, time: np.ndarray, frac: float = 0.25,
                 t_min: float = 0.5, t_max: float = 30.0) -> np.ndarray:
    """Times of local maxima exceeding ``frac`` of the global peak, within a window."""
    thresh = frac * float(np.max(np.abs(rf)))
    sel = (time >= t_min) & (time <= t_max)
    idx = np.where(sel)[0]
    out = [time[i] for i in idx[1:-1]
           if rf[i] > thresh and rf[i] >= rf[i - 1] and rf[i] >= rf[i + 1]]
    return np.array(out)


# ===========================================================================
# Gaussian filter
# ===========================================================================

def test_gaussian_is_unity_at_zero_frequency():
    assert gaussian_filter_spectrum(np.array([0.0]), 2.5)[0] == pytest.approx(1.0)


def test_gaussian_half_power_point_matches_definition():
    """G(w) = exp(-w^2/4a^2) equals exp(-1) at w = 2a."""
    a = 2.0
    assert gaussian_filter_spectrum(np.array([2 * a]), a)[0] == pytest.approx(np.exp(-1.0))


def test_larger_gauss_a_keeps_more_bandwidth():
    w = 2.0 * np.pi * np.linspace(0, 10, 200)
    narrow = gaussian_filter_spectrum(w, 1.0)
    wide = gaussian_filter_spectrum(w, 4.0)
    assert np.all(wide >= narrow - 1e-12)
    assert wide.sum() > narrow.sum() * 2


def test_gaussian_filter_rejects_nonpositive_a():
    with pytest.raises(ValueError):
        gaussian_filter_spectrum(np.array([1.0]), 0.0)


def test_apply_gaussian_preserves_length_and_is_zero_phase():
    x = np.zeros(256)
    x[128] = 1.0
    y = apply_gaussian(x, DT, 2.0)
    assert y.size == x.size
    assert int(np.argmax(y)) == 128, "a zero-phase filter must not move the pulse"


# ===========================================================================
# Self-deconvolution: the normalisation contract
# ===========================================================================

@pytest.mark.parametrize("method", METHODS)
def test_self_deconvolution_is_a_unit_pulse_at_zero(method):
    """
    Deconvolving the parent component by itself must give a unit-amplitude Gaussian at
    t = 0 for every method. This is the contract that makes amplitudes comparable
    between methods, and it catches both normalisation and phase-shift errors.
    """
    z = ricker(DT, NPTS, f0=1.5)
    res = deconvolve(z, z, DT, method=method, gauss_a=GAUSS_A, tshift=TSHIFT)

    assert res.rf.size == NPTS
    assert _peak_time(res.rf, res.time) == pytest.approx(0.0, abs=2 * DT)
    assert res.peak_amplitude == pytest.approx(1.0, rel=0.05), f"{method} normalisation"


@pytest.mark.parametrize("method", METHODS)
def test_time_axis_starts_at_minus_tshift(method):
    z = ricker(DT, NPTS, f0=1.5)
    res = deconvolve(z, z, DT, method=method, gauss_a=GAUSS_A, tshift=7.5)
    assert res.time[0] == pytest.approx(-7.5)
    assert res.t0 == pytest.approx(-7.5)
    assert res.dt == pytest.approx(DT)


def test_non_integer_time_shift_is_exact():
    """The shift is a phase ramp, so a fractional-sample shift must still be centred."""
    z = ricker(DT, NPTS, f0=1.5)
    res = waterlevel_deconvolve(z, z, DT, gauss_a=GAUSS_A, tshift=10.0 + 0.5 * DT)
    centre = float(np.sum(res.time * res.rf ** 2) / np.sum(res.rf ** 2))
    assert centre == pytest.approx(0.0, abs=0.25 * DT)


# ===========================================================================
# Recovery of a known impulse response
# ===========================================================================

def _expected_rf(model, rayp=0.06, gauss_a=GAUSS_A):
    """
    The closed-form answer.

    synthetic_zr builds the true response as DELTA spikes, so a correct deconvolution
    at Gaussian width ``a`` must return exactly the sum of unit-height Gaussians of
    width ``a`` at the phase delays -- which is what synthetic_rf produces.
    """
    rf, time, truth = synthetic_rf(model, rayp=rayp, dt=DT, npts=NPTS,
                                   tshift=TSHIFT, gauss_a=gauss_a)
    return rf, time, truth


@pytest.mark.parametrize("method,min_corr", [("waterlevel", 0.999),
                                             ("iterative", 0.999),
                                             ("multitaper", 0.995)])
def test_recovers_the_known_impulse_response_waveform(method, min_corr):
    """
    The strongest available check: compare the recovered receiver function with the
    closed-form expectation sample by sample, not just at the peaks. Any error in the
    normalisation, the Gaussian, the phase shift or the spectral division shows up here.
    """
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _spikes, _truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS, tshift=TSHIFT)
    expected, _time, _t = _expected_rf(model)

    res = deconvolve(r, z, DT, method=method, gauss_a=GAUSS_A, tshift=TSHIFT)
    corr = float(np.corrcoef(res.rf, expected)[0, 1])
    max_err = float(np.max(np.abs(res.rf - expected)))

    assert corr >= min_corr, f"{method}: correlation {corr:.5f} with the exact answer"
    assert max_err < 0.05, f"{method}: worst-sample error {max_err:.4f}"


@pytest.mark.parametrize("method", METHODS)
def test_recovers_known_conversion_times(method):
    """The direct conversion must appear at its exact ray-theoretical delay."""
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _spikes, truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS,
                                        tshift=TSHIFT, conversion_gain=3.0)
    res = deconvolve(r, z, DT, method=method, gauss_a=GAUSS_A, tshift=TSHIFT)
    peaks = _peaks_above(res.rf, res.time, frac=0.05)

    assert peaks.size >= 1, f"{method} found no peaks"
    assert np.min(np.abs(peaks - truth["t_Ps"])) < 0.3, (
        f"{method}: no peak within 0.3 s of t_Ps = {truth['t_Ps']:.2f} s; got {peaks}")


@pytest.mark.parametrize("method", ["waterlevel", "iterative"])
def test_multiple_arrives_at_the_right_time(method):
    """
    Crustal multiples are only amplitude-accurate in the two non-smoothing estimators;
    see multitaper_deconvolve's docstring for why multitaper is excluded here.
    """
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _spikes, truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS,
                                        tshift=TSHIFT, conversion_gain=3.0)
    res = deconvolve(r, z, DT, method=method, gauss_a=GAUSS_A, tshift=TSHIFT)
    peaks = _peaks_above(res.rf, res.time, frac=0.05)
    assert np.min(np.abs(peaks - truth["t_PpPs"])) < 0.5, (
        f"{method}: no peak near t_PpPs = {truth['t_PpPs']:.2f} s; got {peaks}")


def test_multitaper_amplitude_fidelity_degrades_with_time_bandwidth():
    """
    Locks in the documented resolution limit: multitaper smoothing over W = NW/(N dt)
    attenuates phases with delay > 1/W, so raising NW must monotonically reduce the
    recovered amplitude of a long-delay phase. If this ever stops holding, the
    smoothing behaviour has changed and the docstring's guidance is stale.
    """
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _spikes, truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS,
                                        tshift=TSHIFT, conversion_gain=3.0)
    expected, _time, _t = _expected_rf(model, gauss_a=GAUSS_A)
    i_ps = int(round((truth["t_Ps"] + TSHIFT) / DT))

    amps = []
    for nw in (1.5, 2.5, 4.0):
        res = multitaper_deconvolve(r, z, DT, gauss_a=GAUSS_A, tshift=TSHIFT,
                                    time_bandwidth=nw)
        amps.append(res.rf[i_ps] / expected[i_ps])
    assert amps[0] > amps[1] > amps[2], f"amplitude ratios {amps}"
    assert amps[0] > 0.8, f"NW=1.5 should be near-faithful; got {amps[0]:.2f}"


def test_multitaper_reports_its_delay_resolution():
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _spikes, truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS, tshift=TSHIFT)

    ok = multitaper_deconvolve(r, z, DT, gauss_a=GAUSS_A, tshift=TSHIFT,
                               time_bandwidth=1.5, max_delay=truth["t_PpPs"])
    bad = multitaper_deconvolve(r, z, DT, gauss_a=GAUSS_A, tshift=TSHIFT,
                                time_bandwidth=8.0, max_delay=truth["t_PpPs"])
    assert ok.parameters["delay_ok"] == 1.0
    assert bad.parameters["delay_ok"] == 0.0
    assert bad.parameters["delay_resolution_s"] < ok.parameters["delay_resolution_s"]
    assert ok.parameters["smoothing_bandwidth_hz"] < bad.parameters["smoothing_bandwidth_hz"]


@pytest.mark.parametrize("method", METHODS)
def test_direct_p_dominates_the_receiver_function(method):
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _t, _truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS, tshift=TSHIFT)
    res = deconvolve(r, z, DT, method=method, gauss_a=GAUSS_A, tshift=TSHIFT)
    assert _peak_time(res.rf, res.time) == pytest.approx(0.0, abs=0.15)


@pytest.mark.parametrize("method", METHODS)
def test_scaling_the_numerator_scales_the_receiver_function(method):
    """Deconvolution is linear in the numerator; a gain change must pass straight through."""
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _t, _truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS, tshift=TSHIFT)

    a = deconvolve(r, z, DT, method=method, gauss_a=GAUSS_A, tshift=TSHIFT).rf
    b = deconvolve(3.0 * r, z, DT, method=method, gauss_a=GAUSS_A, tshift=TSHIFT).rf
    assert np.allclose(b, 3.0 * a, atol=0.02 * np.max(np.abs(b)))


@pytest.mark.parametrize("method", METHODS)
def test_variance_reduction_is_high_for_noise_free_data(method):
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _t, _truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS, tshift=TSHIFT)
    res = deconvolve(r, z, DT, method=method, gauss_a=GAUSS_A, tshift=TSHIFT)
    assert res.variance_reduction > 70.0, f"{method}: VR = {res.variance_reduction:.1f}%"
    assert 0.0 <= res.rms_ratio < 0.6


# ===========================================================================
# Resolution behaviour
# ===========================================================================

@pytest.mark.parametrize("method", METHODS)
def test_larger_gauss_a_narrows_the_pulse(method):
    z = ricker(DT, NPTS, f0=3.0)
    widths = []
    for a in (1.0, 2.5, 5.0):
        res = deconvolve(z, z, DT, method=method, gauss_a=a, tshift=TSHIFT)
        half = 0.5 * res.peak_amplitude
        above = np.where(res.rf >= half)[0]
        widths.append(float(above[-1] - above[0]) * DT)
    assert widths[0] > widths[1] > widths[2], f"{method}: widths {widths}"


def test_gaussian_pulse_width_matches_the_filter():
    """The synthetic pulse and the deconvolution Gaussian must be the same shape."""
    a = 2.5
    t = np.linspace(-5, 5, 2001)
    pulse = gaussian_pulse(t, 0.0, a)
    # exp(-a^2 t^2) falls to 1/2 at t = sqrt(ln2)/a
    half_width = float(np.sqrt(np.log(2.0)) / a)
    assert gaussian_pulse(np.array([half_width]), 0.0, a)[0] == pytest.approx(0.5, rel=1e-12)
    # ...and the sampled pulse agrees to within one sample step
    assert pulse[np.argmin(np.abs(t - half_width))] == pytest.approx(0.5, abs=0.01)


# ===========================================================================
# Noise behaviour
# ===========================================================================

@pytest.mark.parametrize("method", METHODS)
def test_still_finds_the_conversion_under_moderate_noise(method):
    """With a strong conversion, 2% noise must not move the Ps peak."""
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _s, truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS, tshift=TSHIFT,
                                   conversion_gain=4.0, noise=0.02, seed=5)
    res = deconvolve(r, z, DT, method=method, gauss_a=1.5, tshift=TSHIFT)
    peaks = _peaks_above(res.rf, res.time, frac=0.08)
    assert peaks.size >= 1, f"{method}: no peaks found"
    assert np.min(np.abs(peaks - truth["t_Ps"])) < 0.5


def test_multitaper_is_the_most_noise_tolerant_estimator():
    """
    Averaging over Slepian tapers is what buys stability at low SNR; if this ordering
    ever inverts, the taper averaging has been broken.
    """
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    expected, _time, _t = _expected_rf(model)
    z, r, _s, _truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS,
                                    tshift=TSHIFT, noise=0.03, seed=17)
    corr = {m: float(np.corrcoef(
        deconvolve(r, z, DT, method=m, gauss_a=GAUSS_A, tshift=TSHIFT).rf, expected)[0, 1])
        for m in METHODS}
    assert corr["multitaper"] > corr["waterlevel"], corr
    assert corr["multitaper"] > corr["iterative"], corr


def test_iterative_stops_early_on_a_simple_input():
    """Pulse stripping must converge in far fewer than the iteration cap."""
    z = ricker(DT, NPTS, f0=1.5)
    res = iterative_deconvolve(z, z, DT, gauss_a=GAUSS_A, max_iterations=200,
                               min_improvement=0.01, tshift=TSHIFT)
    assert 0 < res.n_iterations < 50
    assert res.variance_reduction > 95.0


def test_iterative_respects_the_iteration_cap():
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _t, _truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS,
                                    tshift=TSHIFT, noise=0.05, seed=3)
    res = iterative_deconvolve(r, z, DT, gauss_a=GAUSS_A, max_iterations=7,
                               min_improvement=0.0, tshift=TSHIFT)
    assert res.n_iterations <= 7


def test_multitaper_reports_a_per_sample_uncertainty():
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _t, _truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS,
                                    tshift=TSHIFT, noise=0.03, seed=11)
    res = multitaper_deconvolve(r, z, DT, gauss_a=GAUSS_A, tshift=TSHIFT)
    assert res.sigma is not None and res.sigma.size == NPTS
    assert np.all(res.sigma >= 0)


def test_water_level_trades_stability_against_resolution():
    """A larger water level must not increase the sharpness of the result."""
    model = LayeredModel.single_crust(35.0, 6.3, 1.75)
    z, r, _t, _truth = synthetic_zr(model, rayp=0.06, dt=DT, npts=NPTS,
                                    tshift=TSHIFT, noise=0.05, seed=7)
    low = waterlevel_deconvolve(r, z, DT, gauss_a=GAUSS_A, water_level=0.001, tshift=TSHIFT)
    high = waterlevel_deconvolve(r, z, DT, gauss_a=GAUSS_A, water_level=0.2, tshift=TSHIFT)
    assert np.std(high.rf) <= np.std(low.rf) * 1.05


# ===========================================================================
# Input validation -- failures must be loud
# ===========================================================================

def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="equal length"):
        waterlevel_deconvolve(np.zeros(100), np.zeros(101), DT)


def test_zero_denominator_raises():
    with pytest.raises(ValueError, match="identically zero"):
        waterlevel_deconvolve(np.ones(128), np.zeros(128), DT)


def test_non_finite_input_raises():
    bad = np.ones(128)
    bad[10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        waterlevel_deconvolve(bad, np.ones(128), DT)


def test_too_short_input_raises():
    with pytest.raises(ValueError, match="too short"):
        waterlevel_deconvolve(np.ones(8), np.ones(8), DT)


def test_bad_water_level_raises():
    z = ricker(DT, 256, 1.5)
    for bad in (0.0, 1.0, -0.1, 2.0):
        with pytest.raises(ValueError, match="water_level"):
            waterlevel_deconvolve(z, z, DT, water_level=bad)


def test_bad_dt_raises():
    with pytest.raises(ValueError, match="dt must be positive"):
        waterlevel_deconvolve(np.ones(128), np.ones(128), 0.0)


def test_unknown_method_raises():
    z = ricker(DT, 256, 1.5)
    with pytest.raises(ValueError, match="unknown deconvolution method"):
        deconvolve(z, z, DT, method="spectral-magic")


def test_variance_reduction_bounds():
    obs = np.array([1.0, -1.0, 2.0])
    assert variance_reduction(obs, obs) == pytest.approx(100.0)
    assert variance_reduction(obs, np.zeros_like(obs)) == pytest.approx(0.0)
    assert variance_reduction(obs, -obs) < 0.0
    assert np.isnan(variance_reduction(np.zeros(3), np.zeros(3)))


def test_dispatcher_ignores_irrelevant_keywords():
    """One parameter dict must work for all three methods (side-by-side comparison)."""
    z = ricker(DT, 512, 1.5)
    shared = dict(water_level=0.02, max_iterations=50, min_improvement=0.01,
                  time_bandwidth=3.0, damping=1.0)
    for method in METHODS:
        res = deconvolve(z, z, DT, method=method, gauss_a=GAUSS_A, tshift=5.0, **shared)
        assert res.method == method
        assert np.isfinite(res.rf).all()
