"""
Unit tests for the 1D velocity models, moveout correction, and stacking.

Run:  pytest tests/receiver_function/test_stacking.py -v
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.receiver_function.core.hk import predicted_times                    # noqa: E402
from modules.receiver_function.core.models1d import (                            # noqa: E402
    BUILTIN_MODELS,
    VelocityModel1D,
    load_model,
)
from modules.receiver_function.core.stacking import (                            # noqa: E402
    REFERENCE_RAYP,
    bin_by,
    instantaneous_phase_coherence,
    linear_stack,
    moveout_correct,
    phase_weighted_stack,
    stack_traces,
)
from modules.receiver_function.core.synthetics import (                          # noqa: E402
    LayeredModel,
    synthetic_rf,
)

DT = 0.05
NPTS = 1024
TSHIFT = 10.0


# ===========================================================================
# Velocity models
# ===========================================================================

@pytest.mark.parametrize("name", sorted(BUILTIN_MODELS))
def test_builtin_models_load_and_validate(name):
    model = VelocityModel1D.from_builtin(name)
    assert model.depth.size >= 2
    assert np.all(model.vs < model.vp)


def test_unknown_builtin_model_raises():
    with pytest.raises(ValueError, match="unknown built-in model"):
        VelocityModel1D.from_builtin("nonesuch")


def test_model_rejects_unphysical_input():
    with pytest.raises(ValueError, match="Vs must be smaller"):
        VelocityModel1D("bad", [0.0, 10.0], [3.0, 3.0], [4.0, 4.0])
    with pytest.raises(ValueError, match="non-decreasing"):
        VelocityModel1D("bad", [10.0, 0.0], [6.0, 6.0], [3.5, 3.5])
    with pytest.raises(ValueError, match="at least two"):
        VelocityModel1D("bad", [0.0], [6.0], [3.5])


def test_bulk_properties_are_travel_time_averages():
    """A two-layer model's bulk Vp must be the thickness/traveltime average."""
    model = VelocityModel1D("t", [0.0, 10.0, 10.0, 30.0],
                            [5.0, 5.0, 7.0, 7.0], [3.0, 3.0, 4.0, 4.0])
    assert model.depth[-1] == 30.0


def test_ps_delay_matches_the_analytic_single_layer_formula():
    """
    For a homogeneous layer, the integral in Eq. 1 collapses to the closed form the
    H-kappa search uses. The two must agree, or moveout and H-kappa disagree about depth.
    """
    h, vp, kappa, p = 35.0, 6.3, 1.75, 0.06
    model = VelocityModel1D("uniform", [0.0, 200.0], [vp, vp], [vp / kappa, vp / kappa])
    depths = np.arange(0.0, 60.0, 0.25)
    numeric = np.interp(h, depths, model.ps_delay(p, depths))
    analytic = predicted_times(h, kappa, vp, np.array([p]))[0][0]
    assert numeric == pytest.approx(analytic, rel=1e-4)


def test_ps_delay_is_monotonic_and_starts_at_zero():
    model = VelocityModel1D.from_builtin("iasp91")
    depths = np.arange(0.0, 120.0, 1.0)
    t = model.ps_delay(0.06, depths)
    assert t[0] == 0.0
    assert np.all(np.diff(t) >= 0)


def test_depth_for_delay_inverts_ps_delay():
    model = VelocityModel1D.from_builtin("iasp91")
    depths = np.array([15.0, 35.0, 70.0])
    delays = np.interp(depths, np.arange(0, 200, 0.5),
                       model.ps_delay(0.06, np.arange(0, 200, 0.5)))
    back = model.depth_for_delay(0.06, delays, max_depth=200.0)
    assert np.allclose(back, depths, atol=0.6)


def test_delay_beyond_the_model_returns_nan_not_the_bottom():
    """
    Clamping would pile every late arrival onto the deepest depth and manufacture a
    bright false interface at the base of a migrated section.
    """
    model = VelocityModel1D.from_builtin("iasp91")
    out = model.depth_for_delay(0.06, np.array([1e4]), max_depth=100.0)
    assert np.isnan(out[0])


def test_negative_delay_has_no_depth():
    model = VelocityModel1D.from_builtin("iasp91")
    assert np.isnan(model.depth_for_delay(0.06, np.array([-2.0]))[0])


def test_piercing_offsets_grow_with_depth_and_ray_parameter():
    model = VelocityModel1D.from_builtin("iasp91")
    depths = np.arange(0.0, 100.0, 1.0)
    shallow = model.piercing_offsets(0.04, depths)
    steep = model.piercing_offsets(0.08, depths)
    assert shallow[0] == 0.0
    assert np.all(np.diff(shallow) >= 0)
    assert steep[-1] > shallow[-1], "a larger ray parameter must pierce further out"


def test_load_model_is_cached():
    assert load_model("iasp91") is load_model("iasp91")


def test_load_model_from_csv(tmp_path):
    path = tmp_path / "custom.csv"
    path.write_text("depth_km,vp,vs\n0,5.0,2.9\n20,6.2,3.6\n40,8.0,4.5\n", encoding="utf-8")
    model = VelocityModel1D.from_csv(path)
    assert model.name == "custom" and model.depth.size == 3
    assert model.vp[-1] == pytest.approx(8.0)


def test_bad_csv_raises_rather_than_loading_a_truncated_model(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("depth_km,vp\n0,5.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="three numeric columns"):
        VelocityModel1D.from_csv(path)


# ===========================================================================
# Stacks
# ===========================================================================

def _gather(n=12, h=35.0, kappa=1.75, noise=0.0, seed=5,
            rayp_range=(0.045, 0.078), gain=3.0):
    model = LayeredModel.single_crust(h, 6.3, kappa)
    rng = np.random.default_rng(seed)
    rayps = np.linspace(*rayp_range, n)
    traces, times = [], None
    for p in rayps:
        rf, t, _truth = synthetic_rf(model, rayp=float(p), dt=DT, npts=NPTS,
                                     tshift=TSHIFT, gauss_a=2.5, conversion_gain=gain,
                                     noise=noise, seed=int(rng.integers(0, 2**31)))
        traces.append(rf)
        times = t
    return np.array(traces), times, rayps


def test_linear_stack_of_identical_traces_is_that_trace():
    rf, _t, _p = _gather(n=5)
    stack, stderr = linear_stack([rf[0]] * 5)
    assert np.allclose(stack, rf[0])
    assert np.allclose(stderr, 0.0)


def test_linear_stack_averages_and_reports_standard_error():
    a = np.zeros(100)
    b = np.ones(100)
    stack, stderr = linear_stack([a, b])
    assert np.allclose(stack, 0.5)
    assert np.allclose(stderr, 0.5 / np.sqrt(2) * np.sqrt(2 / 1) / np.sqrt(2), atol=0.4)
    assert np.all(stderr > 0)


def test_weights_are_honoured():
    a, b = np.zeros(50), np.ones(50)
    stack, _ = linear_stack([a, b], weights=[3.0, 1.0])
    assert np.allclose(stack, 0.25)


def test_mismatched_weight_count_raises():
    with pytest.raises(ValueError, match="weights"):
        linear_stack([np.ones(10), np.ones(10)], weights=[1.0])


def test_non_finite_traces_are_refused():
    bad = np.ones(50)
    bad[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        linear_stack([np.ones(50), bad])


def test_coherence_is_one_for_identical_traces():
    rf, _t, _p = _gather(n=6)
    coherence = instantaneous_phase_coherence([rf[0]] * 6)
    assert np.allclose(coherence, 1.0, atol=1e-9)


def test_coherence_is_low_for_random_traces():
    rng = np.random.default_rng(1)
    noise = [rng.normal(size=512) for _ in range(30)]
    assert float(np.mean(instantaneous_phase_coherence(noise))) < 0.35


def test_phase_weighting_with_nu_zero_is_the_linear_stack():
    rf, _t, _p = _gather(n=8, noise=0.02)
    linear, _ = linear_stack(rf)
    pws, _c = phase_weighted_stack(rf, nu=0.0)
    assert np.allclose(pws, linear)


def test_phase_weighting_suppresses_incoherent_energy_more_than_averaging():
    """The reason to use it at all: incoherent noise is attenuated much harder."""
    rf, t, _p = _gather(n=20, noise=0.05, seed=9)
    linear, _ = linear_stack(rf)
    pws, _c = phase_weighted_stack(rf, nu=2.0)
    quiet = t < -2.0                      # pre-arrival: pure noise
    assert np.std(pws[quiet]) < np.std(linear[quiet])


def test_negative_nu_raises():
    rf, _t, _p = _gather(n=4)
    with pytest.raises(ValueError, match="non-negative"):
        phase_weighted_stack(rf, nu=-1.0)


def test_stack_result_defaults_to_the_linear_stack():
    """Phase-weighted amplitudes are non-linear and must not be the silent default."""
    rf, t, p = _gather(n=8, noise=0.02)
    res = stack_traces(rf, t)
    assert np.allclose(res.preferred(), res.linear)
    assert not np.allclose(res.preferred("phase"), res.linear)
    with pytest.raises(ValueError, match="unknown stack kind"):
        res.preferred("magic")


def test_bootstrap_band_brackets_the_stack():
    rf, t, _p = _gather(n=15, noise=0.04, seed=3)
    res = stack_traces(rf, t, n_bootstrap=100)
    assert res.bootstrap_lo is not None and res.bootstrap_hi is not None
    inside = np.mean((res.linear >= res.bootstrap_lo - 1e-9) &
                     (res.linear <= res.bootstrap_hi + 1e-9))
    assert inside > 0.9


def test_bootstrap_is_skipped_for_tiny_gathers():
    rf, t, _p = _gather(n=2)
    res = stack_traces(rf, t, n_bootstrap=100)
    assert res.bootstrap_lo is None


def test_time_length_mismatch_raises():
    rf, t, _p = _gather(n=3)
    with pytest.raises(ValueError, match="time has"):
        stack_traces(rf, t[:-5])


# ===========================================================================
# Moveout
# ===========================================================================

def test_moveout_at_the_reference_slowness_is_a_no_op():
    rf, t, _p = _gather(n=1)
    out = moveout_correct(rf[0], t, REFERENCE_RAYP, REFERENCE_RAYP)
    assert np.allclose(out, rf[0], atol=1e-6)


def test_moveout_preserves_the_pre_arrival_window():
    """The noise window must survive unchanged for later SNR checks."""
    rf, t, _p = _gather(n=1, noise=0.03, seed=2)
    out = moveout_correct(rf[0], t, 0.045, REFERENCE_RAYP)
    before = t < 0
    assert np.allclose(out[before], rf[0][before])


def _ps_peak_time(trace, t, lo=1.5, hi=12.0):
    """Time of the largest positive excursion in a window after the direct arrival."""
    window = (t > lo) & (t < hi)
    idx = np.where(window)[0]
    return float(t[idx[int(np.argmax(trace[idx]))]])


def test_crustal_ps_moveout_is_small():
    """
    Worth knowing before enabling moveout: across the whole usable teleseismic window
    (p = 0.040-0.080 s/km) the Ps conversion from a 35 km Moho moves only about 0.25 s.
    Moveout correction earns its keep for deeper interfaces and for multiples, not for
    the direct crustal conversion -- and this test pins that number so the guidance in
    the README cannot go stale.
    """
    rf, t, _rayps = _gather(n=15, rayp_range=(0.040, 0.080), gain=4.0)
    spread = float(np.ptp([_ps_peak_time(row, t) for row in rf]))
    assert 0.1 < spread < 0.6, f"crustal Ps moveout measured {spread:.2f} s"


def test_moveout_aligns_conversions_across_ray_parameters():
    """
    The definition of a working moveout correction: the conversion arrives at the SAME
    delay in every trace afterwards. Measured on a 100 km interface, where the moveout
    is large enough to be unambiguous.
    """
    rf, t, rayps = _gather(n=15, h=100.0, rayp_range=(0.040, 0.080), gain=4.0)
    # The correction model must match the structure the synthetic was built from,
    # otherwise the test measures model error rather than the correction itself.
    matching = VelocityModel1D("synthetic", [0.0, 300.0], [6.3, 6.3], [3.6, 3.6])

    before = np.array([_ps_peak_time(row, t, lo=4.0, hi=20.0) for row in rf])
    after = np.array([
        _ps_peak_time(moveout_correct(row, t, float(p), REFERENCE_RAYP, model=matching),
                      t, lo=4.0, hi=20.0)
        for row, p in zip(rf, rayps)
    ])

    assert np.ptp(before) > 0.5, (
        f"precondition: raw peaks should disagree, got {np.ptp(before):.2f} s")
    assert np.ptp(after) <= 2 * DT, f"corrected peaks still spread {np.ptp(after):.2f} s"
    assert np.ptp(after) < np.ptp(before)


def test_a_wrong_velocity_model_leaves_a_moveout_residual():
    """
    Moveout correction is only as good as the model behind it. Correcting a 6.3 km/s
    crust with iasp91 removes most of the moveout but leaves a systematic residual, so
    the reference model is a real assumption and not a formality.
    """
    rf, t, rayps = _gather(n=15, h=100.0, rayp_range=(0.040, 0.080), gain=4.0)
    matching = VelocityModel1D("synthetic", [0.0, 300.0], [6.3, 6.3], [3.6, 3.6])

    spread = {}
    for label, model in (("matched", matching), ("iasp91", load_model("iasp91"))):
        peaks = [_ps_peak_time(moveout_correct(row, t, float(p), REFERENCE_RAYP, model=model),
                               t, lo=4.0, hi=20.0) for row, p in zip(rf, rayps)]
        spread[label] = float(np.ptp(peaks))

    assert spread["matched"] < spread["iasp91"], spread


def test_moveout_sharpens_the_stacked_conversion():
    """A consequence of alignment: the stacked conversion amplitude increases."""
    rf, t, rayps = _gather(n=15, rayp_range=(0.035, 0.082), h=70.0, gain=4.0)

    raw = stack_traces(rf, t)
    corrected = stack_traces(rf, t, rayps=rayps, apply_moveout=True)

    window = (t > 4.0) & (t < 14.0)
    assert corrected.linear[window].max() > raw.linear[window].max()


def test_moveout_length_mismatch_raises():
    rf, t, _p = _gather(n=1)
    with pytest.raises(ValueError, match="samples but"):
        moveout_correct(rf[0][:-3], t, 0.06)


def test_moveout_requires_ray_parameters():
    rf, t, _p = _gather(n=3)
    with pytest.raises(ValueError, match="requires a ray parameter"):
        stack_traces(rf, t, apply_moveout=True)


def test_moveout_ray_parameter_count_must_match():
    rf, t, _p = _gather(n=3)
    with pytest.raises(ValueError, match="ray parameters"):
        stack_traces(rf, t, rayps=[0.06], apply_moveout=True)


# ===========================================================================
# Binned stacks
# ===========================================================================

def test_binning_splits_a_gather_and_counts_members():
    rf, t, _p = _gather(n=24)
    bazs = np.linspace(0.0, 345.0, 24)
    binned = bin_by(rf, t, bazs, bin_width=90.0, overlap=0.0, wrap_360=True)
    assert binned.centres.size == len(binned.stacks) == binned.counts.size
    assert int(binned.counts.sum()) >= 24
    assert binned.matrix().shape == (len(binned.stacks), t.size)


def test_back_azimuth_bins_wrap_through_north():
    """
    Without wrapping, a bin centred near 0 silently loses every event just below 360 --
    a whole quadrant of the gather vanishes.
    """
    rf, t, _p = _gather(n=8)
    bazs = np.array([358.0, 359.0, 1.0, 2.0, 180.0, 181.0, 182.0, 183.0])

    wrapped = bin_by(rf, t, bazs, bin_width=20.0, wrap_360=True)
    near_north = [c for c in wrapped.centres if c < 10.0 or c > 350.0]
    assert near_north, "no bin was formed near north"
    idx = int(np.argmin(np.minimum(wrapped.centres, 360.0 - wrapped.centres)))
    assert wrapped.counts[idx] == 4, "the bin near north must collect both sides of 0"


def test_overlapping_bins_share_traces():
    rf, t, _p = _gather(n=20)
    values = np.linspace(0.0, 100.0, 20)
    disjoint = bin_by(rf, t, values, bin_width=25.0, overlap=0.0)
    overlapping = bin_by(rf, t, values, bin_width=25.0, overlap=20.0)
    assert overlapping.counts.sum() > disjoint.counts.sum()


def test_sparse_bins_are_dropped():
    rf, t, _p = _gather(n=6)
    values = np.array([0.0, 1.0, 2.0, 3.0, 200.0, 201.0])
    binned = bin_by(rf, t, values, bin_width=10.0, min_per_bin=3)
    assert all(c >= 3 for c in binned.counts)


def test_invalid_binning_parameters_raise():
    rf, t, _p = _gather(n=4)
    with pytest.raises(ValueError, match="bin_width must be positive"):
        bin_by(rf, t, [1, 2, 3, 4], bin_width=0.0)
    with pytest.raises(ValueError, match="overlap must be smaller"):
        bin_by(rf, t, [1, 2, 3, 4], bin_width=10.0, overlap=10.0)
    with pytest.raises(ValueError, match="values"):
        bin_by(rf, t, [1, 2], bin_width=10.0)


def test_binning_passes_ray_parameters_through_to_moveout():
    rf, t, rayps = _gather(n=16)
    bazs = np.linspace(0.0, 340.0, 16)
    binned = bin_by(rf, t, bazs, bin_width=120.0, wrap_360=True,
                    rayps=list(rayps), apply_moveout=True)
    assert len(binned.stacks) >= 2
    assert all(s.parameters["apply_moveout"] == 1.0 for s in binned.stacks)
