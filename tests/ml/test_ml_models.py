"""Tests for the ML layer: source-parameter CNN and phase picker."""
import math

import numpy as np
import pytest

from modules.ml.source_params.features import featurize, FREQ_GRID, N_GRID
from modules.ml.source_params.model import SourceParamsMLModel, network_average
from modules.ml.source_params.synth import make_dataset

MODEL = SourceParamsMLModel()
needs_weights = pytest.mark.skipif(not MODEL.is_available(), reason=MODEL.error)


def _brune_velocity(f, omega0, fc, tstar):
    return 2 * np.pi * f * omega0 / (1 + (f / fc) ** 2) * np.exp(-np.pi * f * tstar)


def test_featurize_is_scale_free_and_domain_consistent():
    f = np.linspace(0.2, 40, 800)
    v = _brune_velocity(f, 1e-6, 3.0, 0.03)
    x1, ref1, n1 = featurize(f, v, "Velocity")
    x2, ref2, n2 = featurize(f, 1000 * v, "Velocity")
    x3, ref3, _ = featurize(f, v / (2 * np.pi * f), "Displacement")
    assert x1.shape == (2, N_GRID) and n1 == n2 > 50
    np.testing.assert_allclose(x1, x2, atol=1e-5)          # amplitude scale drops out
    assert abs((ref2 - ref1) - 3.0) < 1e-6
    np.testing.assert_allclose(x1, x3, atol=1e-5)          # velocity == displacement input
    assert x1[1][FREQ_GRID < 0.2].sum() == 0               # outside band is masked


def test_noise_spectrum_masks_low_snr_points():
    f = np.linspace(0.2, 40, 800)
    v = _brune_velocity(f, 1e-6, 3.0, 0.05)
    noise = np.full_like(f, np.percentile(v, 30))
    _, _, n_all = featurize(f, v, "Velocity")
    _, _, n_snr = featurize(f, v, "Velocity", noise_spectrum=noise)
    assert n_snr < n_all


def test_synthetic_labels_are_finite_and_in_prior():
    X, Y = make_dataset(200, seed=11)
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(Y))
    assert Y[:, 1].min() >= math.log10(0.2) - 1e-6 and Y[:, 1].max() <= math.log10(40) + 1e-6
    assert Y[:, 2].min() >= 0 and Y[:, 2].max() <= 0.15


@needs_weights
def test_cnn_recovers_a_clean_brune_spectrum():
    f = np.linspace(0.2, 45, 1500)
    for fc, ts in [(1.0, 0.02), (4.0, 0.04), (12.0, 0.01)]:
        r = MODEL.predict_spectral(f, _brune_velocity(f, 2e-6, fc, ts), "Velocity")
        assert r["ok"]
        assert abs(r["log10_fc"] - math.log10(fc)) < 0.2, (fc, r["fc_hz"])
        assert abs(r["tstar_s"] - ts) < 0.03
        assert abs(r["log10_omega0"] - math.log10(2e-6)) < 0.25


@needs_weights
def test_heldout_synthetics_are_calibrated():
    X, Y = make_dataset(1500, seed=99)
    from modules.ml.source_params.cnn_numpy import predict_ensemble
    mu, sd = predict_ensemble(MODEL.members, X, MODEL.y_mean, MODEL.y_std)
    z = np.abs(mu - Y) / sd
    cover = (z <= 1).mean(axis=0)
    assert np.all(cover > 0.55) and np.all(cover < 0.85), cover   # nominal 0.68


@needs_weights
def test_physics_and_network_average():
    f = np.linspace(0.2, 45, 1500)
    r = MODEL.predict(f, _brune_velocity(f, 2e-6, 4.0, 0.03), distance_km=30.0, phase="S")
    assert r["ok"] and r["Mw_p16"] <= r["Mw"] <= r["Mw_p84"]
    # Omega0 = 2e-6 m s at 30 km, rho 2700, beta 3500, F 0.63, S 2:
    m0 = 4 * math.pi * 2700 * 3500 ** 3 * 30e3 * 2e-6 / (0.63 * 2)
    assert abs(r["Mw"] - (2 / 3) * (math.log10(m0) - 9.1)) < 0.2
    ev = network_average([r, dict(r)])
    assert ev["ok"] and abs(ev["Mw"] - r["Mw"]) < 1e-6


def test_narrow_band_is_refused_not_guessed():
    if not MODEL.is_available():
        pytest.skip(MODEL.error)
    f = np.linspace(5, 6, 50)
    r = MODEL.predict_spectral(f, _brune_velocity(f, 1e-6, 3, 0.02), "Velocity")
    assert not r["ok"] and "usable" in r["reason"]


def test_phase_picker_never_invents_picks(monkeypatch):
    import modules.ml.phase_picker.model as pm
    monkeypatch.setattr(pm, "SEISBENCH_AVAILABLE", False)
    picker = pm.PhasePicker("phasenet")
    assert not picker.is_available() and "SeisBench" in picker.error
    assert picker.pick_phases(object()) == []
    assert pm.pick_phases_ensemble(object()) == []
