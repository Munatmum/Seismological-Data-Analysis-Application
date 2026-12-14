"""
Comprehensive Unit & Integration Test Suite for IB-SPE Modules
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add application root to sys.path
APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from modules.ibspe import (
    brune_velocity_spectrum,
    boatwright_velocity_spectrum,
    omegacube_velocity_spectrum,
    compute_source_physics,
    compute_source_spectrum,
    BayesianMCMCConfig,
    MCMCEventResult,
    run_event_mcmc,
    IterativeBayesianInversion,
    IterationState,
    InversionResult,
    compute_mcmc_diagnostics,
    compute_loo_cv,
    compute_coverage_statistics,
    apply_spectral_plot_style,
    plot_fig1_initial_biased_fit,
    plot_fig2_residual_attenuation,
    plot_fig2a_ratio_overlay,
    plot_fig2b_q_diagnostic,
    plot_fig2c_stacked_residual_slope,
    plot_fig2d_tstar_posterior,
    plot_fig3_convergence_trajectory,
    plot_fig4_corner_posterior,
    plot_fig5_stress_drop_scaling,
    plot_fig6_model_comparison,
    plot_fig7_coverage_validation,
    plot_fig8_site_response_and_kappa,
    SyntheticCatalogGenerator,
    generate_synthetic_benchmark,
    export_results_to_csv,
    export_reproducible_script,
    create_all_fits_zip,
    create_all_fits_pdf,
    create_all_corner_plots_zip,
    create_all_corner_plots_pdf
)


def test_forward_models():
    print("--- 1. Testing Forward Spectral Models & Physics ---")
    f = np.logspace(-1, 2, 50)
    w0 = 1e-4
    fc = 5.0
    
    v_brune = brune_velocity_spectrum(f, w0, fc)
    v_boat = boatwright_velocity_spectrum(f, w0, fc)
    v_cube = omegacube_velocity_spectrum(f, w0, fc)
    
    assert len(v_brune) == len(f), "Brune spectrum length mismatch"
    assert np.all(v_brune > 0), "Brune spectrum contains non-positive values"
    assert np.all(v_boat > 0), "Boatwright spectrum contains non-positive values"
    assert np.all(v_cube > 0), "Omega-Cube spectrum contains non-positive values"
    
    phys = compute_source_physics(w0, fc, dist_km=15.0)
    assert phys["M0"] > 0, "Seismic moment must be positive"
    assert phys["stress_drop_mpa"] > 0, "Stress drop must be positive"
    assert 0.5 < phys["Mw"] < 6.0, f"Unexpected Mw: {phys['Mw']}"
    print(f"✅ Forward models passed! Mw: {phys['Mw']:.2f}, Stress Drop: {phys['stress_drop_mpa']:.3f} MPa")


def test_synthetic_and_mcmc():
    print("--- 2. Testing Synthetic Generation & Single MCMC Inversion ---")
    gen = SyntheticCatalogGenerator(n_events=5, true_t_star=0.040, seed=123)
    events, true_cat, sta_truth = gen.generate()
    
    assert len(events) == 5, "Synthetic event count mismatch"
    assert len(true_cat) == 5, "True catalog count mismatch"
    
    ev0 = events[0]
    cfg = BayesianMCMCConfig(n_walkers=16, n_steps=600, burn_in=200, thin=2)
    res0 = run_event_mcmc(ev0["name"], ev0["freqs"], ev0["spec"], ev0["dist_km"], config=cfg)
    
    assert res0.fc_median > 0, "fc median must be positive"
    assert res0.omega0_median > 0, "Omega0 median must be positive"
    assert len(res0.samples) > 50, "Sample count too low"
    print(f"✅ MCMC Event passed! Inverted fc: {res0.fc_median:.2f} Hz (Apparent), R_hat: {res0.r_hat.get('ln_fc'):.3f}")


def test_iterative_engine_and_figures():
    print("--- 3. Testing Full Iterative Inversion & Publication Figures ---")
    gen = SyntheticCatalogGenerator(n_events=6, true_t_star=0.045, seed=99)
    events, true_cat, sta_truth = gen.generate()
    
    cfg = BayesianMCMCConfig(n_walkers=16, n_steps=600, burn_in=200, thin=2)
    engine = IterativeBayesianInversion(
        station_id="TEST_STA",
        events=events,
        phase="P",
        mcmc_config=cfg,
        max_iterations=3,
        convergence_tolerance=0.05
    )
    
    # Run Pass 0
    p0 = engine.run_pass_0()
    assert len(p0.event_results) == 6, "Pass 0 event results count mismatch"
    
    # Run Full Inversion
    inv_res = engine.run_full_inversion()
    assert inv_res.final_t_star > 0, "Final t* must be positive"
    assert len(inv_res.summary_df) == 6, "Summary df row count mismatch"
    print(f"✅ Iterative engine converged in {inv_res.final_iteration_k} iterations with t* = {inv_res.final_t_star:.4f} s")
    
    print("--- 4. Testing Publication Plot Generators & Dynamic Titles ---")
    ev_id0 = events[0]["name"]
    p0_ev = p0.event_results[ev_id0]
    final_ev = inv_res.iterations[-1].event_results[ev_id0]
    t_ev = true_cat[ev_id0]
    
    # Figure 1: Pass 0 Biased Fit
    fig1_p0 = plot_fig1_initial_biased_fit(ev_id0, p0_ev.f, p0_ev.v_obs, p0_ev, is_final=False)
    assert fig1_p0 is not None
    plt.close(fig1_p0)
    
    # Figure 1: Final Converged Fit
    fig1_final = plot_fig1_initial_biased_fit(ev_id0, p0_ev.f, p0_ev.v_obs, p0_ev, final_result=final_ev, is_final=True, iteration_k=inv_res.final_iteration_k)
    assert fig1_final is not None
    plt.close(fig1_final)
    
    # Figure A: Ratio Overlay
    fig2a = plot_fig2a_ratio_overlay(events, inv_res.iterations[-1], "TEST_STA", phase="P")
    assert fig2a is not None
    plt.close(fig2a)
    
    # Figure B: Q Diagnostic
    fig2b = plot_fig2b_q_diagnostic(inv_res.iterations[-1], "TEST_STA", phase="P")
    assert fig2b is not None
    plt.close(fig2b)
    
    # Figure C: Stacked Slope
    fig2c = plot_fig2c_stacked_residual_slope(inv_res.iterations[-1], "TEST_STA", true_t_star=0.045, phase="S")
    assert fig2c is not None
    assert "(S)" in fig2c.axes[0].get_title()
    plt.close(fig2c)
    
    # Figure D: t* Posterior
    fig2d = plot_fig2d_tstar_posterior(inv_res.iterations[-1], "TEST_STA", true_t_star=0.045, phase="S")
    assert fig2d is not None
    assert "(S)" in fig2d.axes[0].get_title()
    plt.close(fig2d)
    
    # Figure 3: Trajectory
    fig3 = plot_fig3_convergence_trajectory(inv_res, true_catalog=true_cat)
    assert fig3 is not None
    plt.close(fig3)
    
    # Figure 4: Corner
    fig4 = plot_fig4_corner_posterior(final_ev, true_params=t_ev)
    assert fig4 is not None
    plt.close(fig4)
    
    # Figure 5: Scaling
    fig5 = plot_fig5_stress_drop_scaling(inv_res, "TEST_STA")
    assert fig5 is not None
    plt.close(fig5)
    
    # Figure 8: Site Response
    fig8 = plot_fig8_site_response_and_kappa(inv_res)
    assert fig8 is not None
    plt.close(fig8)
    
    # Test LOO and Coverage
    comp_models = {
        "Brune": final_ev,
        "Boatwright": final_ev
    }
    loo_df = compute_loo_cv(comp_models)
    fig6 = plot_fig6_model_comparison(loo_df)
    assert fig6 is not None
    plt.close(fig6)
    
    cov_df = compute_coverage_statistics([t_ev], [final_ev])
    fig7 = plot_fig7_coverage_validation(cov_df)
    assert fig7 is not None
    plt.close(fig7)
    
    print("--- 5. Testing Batch Exporters (ZIP & Multi-Page PDF) ---")
    fits_zip = create_all_fits_zip(events, p0, inv_res, true_cat, is_final=True)
    assert len(fits_zip) > 100, "Fits ZIP export failed"
    
    fits_pdf = create_all_fits_pdf(events, p0, inv_res, true_cat, is_final=True)
    assert len(fits_pdf) > 100, "Fits PDF export failed"
    
    corners_zip = create_all_corner_plots_zip(inv_res.iterations[-1].event_results, true_cat)
    assert len(corners_zip) > 100, "Corner ZIP export failed"
    
    corners_pdf = create_all_corner_plots_pdf(inv_res.iterations[-1].event_results, true_cat)
    assert len(corners_pdf) > 100, "Corner PDF export failed"
    
    print("✅ All Batch Exporters (ZIP of PNGs and Multi-Page PDFs) passed successfully!")


if __name__ == "__main__":
    test_forward_models()
    test_synthetic_and_mcmc()
    test_iterative_engine_and_figures()
    print("\n🎉 ALL TESTS, DYNAMIC TITLES, AND MULTI-DOWNLOAD BATCH EXPORTERS VERIFIED! 🎉")
