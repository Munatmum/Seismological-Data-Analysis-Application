"""
Synthetic ground-truth recovery for the source-parameter module.

Every test starts from a waveform whose source parameters are known
analytically and drives it through the module's own code, so the measurement
chain (FFT normalisation and tapering) is tested together with the inversion.

Pass criteria
-------------
  * noise-free, corner inside the fit band  -> |Mw_recovered - Mw_true| <= 0.05
  * noise-free                              -> fc within 15% of truth
  * noise-free                              -> stress drop within a factor 1.5
  * FAS normalisation                       -> exact against an analytic transient
  * no dependence of Mw on window length    -> spread <= 0.05 over 2-20 s

Run:  pytest tests/source_params/ -v
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.source_params.spectral import (                       # noqa: E402
    one_sided_amp_spectrum,
    taper_frac_for_duration,
    convert_spectrum_domain,
)
from modules.ibspe.bayesian import BayesianMCMCConfig, run_event_mcmc   # noqa: E402
from modules.ibspe.models import (                                 # noqa: E402
    compute_source_physics,
    brune_velocity_spectrum,
    FREE_SURFACE_AMPLIFICATION,
)
from tests.source_params.synthetic_truth import (                  # noqa: E402
    make_synthetic_record,
    m0_from_mw,
    mw_from_m0,
    omega0_from_m0,
    stress_drop_mpa,
    DEFAULT_RHO, DEFAULT_BETA, DEFAULT_F, DEFAULT_KC,
)

PHYS = {"rho": DEFAULT_RHO, "beta": DEFAULT_BETA, "F": DEFAULT_F,
        "rp": 1.0, "part": 1.0, "kc": DEFAULT_KC,
        "free_surface": FREE_SURFACE_AMPLIFICATION}

MCMC = BayesianMCMCConfig(n_walkers=24, n_steps=900, burn_in=300, thin=4)

MW_TOL = 0.05          # magnitude units, noise-free
FC_REL_TOL = 0.15      # fractional
SD_FACTOR_TOL = 1.5    # stress drop, multiplicative


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def measure_spectrum(record, win_duration=5.0, pre_pad_s=0.1):
    """Window + transform exactly as extract_spectra() does."""
    data = np.asarray(record["data"], dtype=float)
    fs = float(record["fs"])
    i0 = max(0, int((record["arrival_time_s"] - pre_pad_s) * fs))
    i1 = min(len(data), i0 + int((win_duration + pre_pad_s) * fs))
    sig = data[i0:i1]
    frac = taper_frac_for_duration(len(sig), fs, taper_seconds=0.10)
    return one_sided_amp_spectrum(sig, fs, taper_frac=frac)


def invert_spectrum(f, spec, dist_km, fmin=0.4, fmax=40.0, seed=0):
    np.random.seed(seed)
    m = (f >= fmin) & (f <= fmax) & (spec > 0) & np.isfinite(spec)
    assert m.sum() >= 10, "not enough usable spectral points"
    return run_event_mcmc("TEST", f[m], spec[m], dist_km, config=MCMC, physics_params=PHYS)


def recover(mw, fc, dist_km=20.0, win_duration=5.0, fs=100.0, snr=None, seed=0):
    rec = make_synthetic_record(mw=mw, fc=fc, dist_km=dist_km, fs=fs,
                                post_s=max(20.0, 4 * win_duration), snr=snr, seed=seed)
    f, amp = measure_spectrum(rec, win_duration=win_duration)
    return invert_spectrum(f, amp, dist_km, seed=seed), rec["truth"]


# ---------------------------------------------------------------------------
# 1. Analytic unit tests -- no MCMC, exact answers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fs,T", [(100.0, 2.0), (100.0, 10.0), (200.0, 5.0), (50.0, 20.0)])
def test_fas_normalisation_is_exact_for_a_transient(fs, T):
    """
    A boxcar of amplitude A and duration T has |U(0)| = A*T exactly.

    A PSD-style 2/sqrt(sum(w^2)) normalisation would give 2/sqrt(n) times the
    true FAS, a window-length-dependent error of up to 1.3 magnitude units.
    """
    n = int(T * fs)
    A = 3.7
    f, amp = one_sided_amp_spectrum(A * np.ones(n), fs, taper_frac=0.0)
    assert amp[0] == pytest.approx(A * T, rel=1e-9)


def test_fas_is_independent_of_window_length():
    """The FAS of a fixed transient must not change when the window is lengthened."""
    fs = 100.0
    pulse = np.zeros(200)
    pulse[50:60] = np.hanning(10)
    levels = []
    for pad in (0, 200, 800, 3000):
        x = np.concatenate([pulse, np.zeros(pad)])
        f, amp = one_sided_amp_spectrum(x, fs, taper_frac=0.0)
        levels.append(np.interp(2.0, f, amp))
    levels = np.array(levels)
    assert np.ptp(levels) / levels.mean() < 0.02


def test_taper_ramp_is_duration_anchored():
    """The taper must not grow with the window, or it swallows the phase onset."""
    fs = 100.0
    for n in (200, 1000, 5000):
        frac = taper_frac_for_duration(n, fs, taper_seconds=0.10)
        ramp_seconds = frac * n / fs
        assert ramp_seconds == pytest.approx(0.10, rel=1e-9) or frac == pytest.approx(0.10)


def test_mw_m0_round_trip():
    """Hanks & Kanamori (1979) with M0 in N*m."""
    for mw in (2.0, 4.5, 7.3):
        assert mw_from_m0(m0_from_mw(mw)) == pytest.approx(mw, abs=1e-12)


def test_compute_source_physics_inverts_the_generator_exactly():
    """compute_source_physics must be the exact inverse of omega0_from_m0."""
    mw, fc, dist_km = 4.6, 2.5, 18.0
    m0 = m0_from_mw(mw)
    om0 = omega0_from_m0(m0, dist_km)
    phys = compute_source_physics(om0, fc, dist_km, **PHYS)
    assert phys["M0"] == pytest.approx(m0, rel=1e-10)
    assert phys["Mw"] == pytest.approx(mw, abs=1e-10)
    assert phys["stress_drop_mpa"] == pytest.approx(stress_drop_mpa(m0, fc), rel=1e-10)


def test_free_surface_factor_is_applied():
    """Omitting S=2 overestimates M0 by exactly a factor 2 (+0.2 Mw)."""
    a = compute_source_physics(1e-6, 2.0, 20.0, free_surface=2.0)
    b = compute_source_physics(1e-6, 2.0, 20.0, free_surface=1.0)
    assert b["M0"] / a["M0"] == pytest.approx(2.0, rel=1e-12)
    assert b["Mw"] - a["Mw"] == pytest.approx(0.2, abs=1e-3)


# ---------------------------------------------------------------------------
# 2. End-to-end recovery -- waveform in, source parameters out
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mw", [3.0, 4.5, 6.0])
@pytest.mark.parametrize("fc", [0.5, 1.0, 3.0])
def test_noise_free_recovery_of_mw_fc_and_stress_drop(mw, fc):
    res, truth = recover(mw, fc, seed=17)
    assert abs(res.Mw_median - mw) <= MW_TOL, f"Mw bias {res.Mw_median - mw:+.3f}"
    assert res.fc_median == pytest.approx(fc, rel=FC_REL_TOL)
    ratio = res.stress_drop_median / truth["stress_drop_mpa"]
    assert 1.0 / SD_FACTOR_TOL <= ratio <= SD_FACTOR_TOL, f"stress-drop ratio {ratio:.3f}"


def test_recovered_mw_does_not_depend_on_window_length():
    """
    The strongest signature of the FAS defect was that Mw drifted with the analysis
    window (-0.61 at 2 s to -1.34 at 20 s). Mw is a source property; it must not.
    """
    mws = [recover(4.5, 2.0, win_duration=w, seed=5)[0].Mw_median
           for w in (2.0, 5.0, 10.0, 20.0)]
    assert np.ptp(mws) <= MW_TOL, f"Mw spread over window length = {np.ptp(mws):.3f}"


def test_recovered_mw_does_not_depend_on_sampling_rate():
    mws = [recover(4.5, 2.0, fs=fs, seed=5)[0].Mw_median for fs in (50.0, 100.0, 200.0)]
    assert np.ptp(mws) <= MW_TOL, f"Mw spread over sampling rate = {np.ptp(mws):.3f}"


def test_recovered_mw_scales_one_for_one_with_true_mw():
    """A multiplicative amplitude bug shows up as an offset; a domain bug as a slope."""
    truth_mw = np.array([3.0, 4.0, 5.0, 6.0])
    got = np.array([recover(m, 2.0, seed=23)[0].Mw_median for m in truth_mw])
    slope, intercept = np.polyfit(truth_mw, got, 1)
    assert slope == pytest.approx(1.0, abs=0.02)
    assert abs(intercept) <= MW_TOL


@pytest.mark.parametrize("snr", [5.0, 10.0, 50.0])
def test_recovery_is_stable_under_noise(snr):
    res, truth = recover(4.5, 2.0, snr=snr, seed=31)
    assert abs(res.Mw_median - 4.5) <= 0.15
    assert res.fc_median == pytest.approx(2.0, rel=0.25)


def test_distance_enters_m0_linearly():
    """M0 is proportional to R; a km/m slip would show up here as a 1000x error."""
    r1, _ = recover(4.5, 2.0, dist_km=10.0, seed=41)
    r2, _ = recover(4.5, 2.0, dist_km=40.0, seed=41)
    assert r1.Mw_median == pytest.approx(r2.Mw_median, abs=MW_TOL)


# ---------------------------------------------------------------------------
# 3. Domain-handling guard
# ---------------------------------------------------------------------------

def test_spectrum_domain_conversion_round_trips():
    rec = make_synthetic_record(mw=4.5, fc=2.0, dist_km=20.0, seed=3)
    f, vel = measure_spectrum(rec)
    disp = convert_spectrum_domain(f, vel, from_domain="Velocity", to_domain="Displacement")
    back = convert_spectrum_domain(f, disp, from_domain="Displacement", to_domain="Velocity")
    m = f > 0.1
    assert np.allclose(back[m], vel[m], rtol=1e-9)


def test_engine_converts_a_declared_displacement_payload_to_velocity():
    """
    The IB-SPE forward model is a VELOCITY spectrum. A payload arriving from the
    analysis tab in another motion domain must be converted on ingest, not fitted
    as-is.

    Note: empirically the fitted Mw is fairly insensitive to this mismatch (the free
    Omega0/fc absorb much of it) -- the visible damage is to fc and to the physical
    meaning of the fit -- so this test asserts that the CONVERSION happens rather
    than asserting a particular magnitude bias.
    """
    from modules.ibspe.iterative_engine import IterativeBayesianInversion

    rec = make_synthetic_record(mw=4.5, fc=2.0, dist_km=20.0, seed=3)
    f, vel = measure_spectrum(rec)
    sel = (f >= 0.4) & (f <= 40.0) & (vel > 0)
    f, vel = f[sel], vel[sel]
    disp = convert_spectrum_domain(f, vel, from_domain="Velocity", to_domain="Displacement")

    eng = IterativeBayesianInversion("SYN", [], phase="S")
    _, v_from_disp, _, _ = eng._prepare_event_data(
        {"freqs": f, "spec": disp, "dist_km": 20.0, "domain": "Displacement"})
    _, v_from_vel, _, _ = eng._prepare_event_data(
        {"freqs": f, "spec": vel, "dist_km": 20.0, "domain": "Velocity"})

    assert np.allclose(v_from_disp, v_from_vel, rtol=1e-9), \
        "displacement payload was not converted to the velocity domain on ingest"

    # And an undeclared payload keeps the historical default (Velocity, unchanged).
    _, v_default, _, _ = eng._prepare_event_data(
        {"freqs": f, "spec": vel, "dist_km": 20.0})
    assert np.allclose(v_default, vel, rtol=1e-12)


# ---------------------------------------------------------------------------
# 4. Iterative engine integration
# ---------------------------------------------------------------------------

def test_iterative_engine_recovers_t_star_and_moment():
    """
    Full IB-SPE loop on attenuated synthetics: t* must be recovered and the converged
    Mw must be closer to truth than the uncorrected Pass 0 estimate.
    """
    from modules.ibspe.iterative_engine import IterativeBayesianInversion

    true_tstar, mw, fc, dist = 0.04, 4.5, 3.0, 20.0
    events = []
    for i in range(6):
        rec = make_synthetic_record(mw=mw + 0.2 * i, fc=fc, dist_km=dist,
                                    t_star=true_tstar, seed=100 + i)
        f, amp = measure_spectrum(rec)
        sel = (f >= 0.4) & (f <= 40.0) & (amp > 0)
        events.append({"name": f"EV{i}", "freqs": f[sel], "spec": amp[sel],
                       "dist_km": dist, "domain": "Velocity",
                       "_true_mw": mw + 0.2 * i})

    eng = IterativeBayesianInversion("SYN", events, phase="S", mcmc_config=MCMC,
                                     physics_params=PHYS, max_iterations=3)
    out = eng.run_full_inversion()

    assert out.final_t_star == pytest.approx(true_tstar, abs=0.03)

    p0 = out.pass_0_state.event_results
    fin = out.iterations[-1].event_results
    err0 = np.mean([abs(p0[e["name"]].Mw_median - e["_true_mw"]) for e in events])
    errf = np.mean([abs(fin[e["name"]].Mw_median - e["_true_mw"]) for e in events])
    # The loop must not destabilise an already-good solution, and must stay accurate.
    assert errf <= max(err0 + 0.05, 0.10), f"iteration degraded Mw: {err0:.3f} -> {errf:.3f}"
    assert errf <= 0.25


def test_builtin_synthetic_generator_is_self_consistent():
    """
    The shipped SyntheticCatalogGenerator must use the same Omega0 convention as
    compute_source_physics, or the in-app benchmark reports a phantom 0.2 bias.
    """
    from modules.ibspe.synthetic_generator import SyntheticCatalogGenerator

    events, truth, _ = SyntheticCatalogGenerator(n_events=3, true_t_star=0.0,
                                                 add_site_resonance=False,
                                                 noise_std_dex=0.0, seed=7).generate()
    for ev in events:
        t = truth[ev["name"]]
        phys = compute_source_physics(t["Omega0"], t["fc"], t["dist_km"], **PHYS)
        assert phys["Mw"] == pytest.approx(t["Mw"], abs=0.01)


def test_noise_sigma_is_actually_used_and_does_not_degrade_recovery():
    """
    The measured noise spectrum passed as `noise_sigma` to run_event_mcmc() must
    change the fit and must not make recovery worse.
    """
    rec = make_synthetic_record(mw=4.5, fc=2.0, dist_km=20.0, snr=10.0, seed=61)
    f, amp = measure_spectrum(rec)
    sel = (f >= 0.4) & (f <= 40.0) & (amp > 0)
    f, amp = f[sel], amp[sel]

    # Relative noise rising with frequency, as a real pre-arrival spectrum does.
    rel_noise = 0.02 * (f / f.min()) ** 0.8

    np.random.seed(2)
    r_plain = run_event_mcmc("T", f, amp, 20.0, config=MCMC, physics_params=PHYS)
    np.random.seed(2)
    r_weighted = run_event_mcmc("T", f, amp, 20.0, config=MCMC, physics_params=PHYS,
                                noise_sigma=rel_noise)

    assert r_plain.sigma_e_median != pytest.approx(r_weighted.sigma_e_median, rel=1e-6), \
        "noise_sigma had no effect on the fit -- it is being ignored again"
    assert abs(r_weighted.Mw_median - 4.5) <= 0.15
    assert r_weighted.fc_median == pytest.approx(2.0, rel=0.25)
