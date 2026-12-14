"""
Streamlit UI Orchestrator for Iterative Bayesian Source Parameter Estimation (IB-SPE)
"""

from __future__ import annotations
import os
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Union

from .models import (
    compute_source_spectrum,
    compute_source_physics,
    brune_velocity_spectrum
)
from .bayesian import (
    BayesianMCMCConfig,
    MCMCEventResult,
    run_event_mcmc
)
from .iterative_engine import (
    IterativeBayesianInversion,
    IterationState,
    InversionResult
)
from .posterior_analysis import (
    compute_mcmc_diagnostics,
    compute_loo_cv,
    compute_coverage_statistics
)
from .plot_generator import (
    apply_spectral_plot_style,
    plot_fig1_initial_biased_fit,
    plot_fit_panels,
    fit_panel_inputs,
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
    plot_fc_residual_vs_distance,
    plot_tstar_vs_distance
)
from .band_attenuation import (
    estimate_q_frequency_dependence,
    plot_q_frequency_dependence,
)
from .summary_tables import station_summary_row, events_with_station_terms
from .moment_distance import (
    catalog_magnitudes_from_traces,
    magnitudes_from_catalog,
    moment_distance_check,
    plot_moment_distance,
)
from .station_compare import (
    classify_tables,
    compare_stations,
    plot_kappa_by_station,
    plot_q_by_station,
    plot_station_consistency,
    plot_station_offsets,
    kappa_distance,
    plot_kappa_distance,
)
from .synthetic_generator import (
    SyntheticCatalogGenerator,
    generate_synthetic_benchmark
)
from .exporter import (
    export_results_to_csv,
    export_figure_to_bytes,
    export_reproducible_script,
    create_all_fits_zip,
    create_all_fits_pdf,
    create_all_corner_plots_zip,
    create_all_corner_plots_pdf
)


def download_fig_button(fig: plt.Figure, filename: str, label: str = "📥 Download Figure (PNG)", key: Optional[str] = None):
    """Utility button to download a Matplotlib figure in PNG (300 DPI) and PDF vector formats."""
    col1, col2 = st.columns([1, 1])
    with col1:
        png_bytes = export_figure_to_bytes(fig, format="png", dpi=300)
        st.download_button(
            label=f"{label} (PNG 300 DPI)",
            data=png_bytes,
            file_name=filename.replace(".pdf", ".png"),
            mime="image/png",
            key=f"{key}_png" if key else None
        )
    with col2:
        pdf_bytes = export_figure_to_bytes(fig, format="pdf", dpi=300)
        st.download_button(
            label=f"{label} (Vector PDF)",
            data=pdf_bytes,
            file_name=filename.replace(".png", ".pdf"),
            mime="application/pdf",
            key=f"{key}_pdf" if key else None
        )


def render_ibspe_tab():
    """
    Main entry point to render the Iterative Bayesian (IB-SPE) interface.
    """
    st.header("🔬 Iterative Bayesian Source Parameter Estimation (IB-SPE)")
    
    st.markdown("""
    <div style="background-color: #f0f7fb; border-left: 5px solid #1f77b4; padding: 12px 18px; border-radius: 4px; margin-bottom: 15px;">
        <h4 style="margin: 0 0 6px 0; color: #1f77b4;">Hierarchical Bayesian Spectral Decomposition System</h4>
        <p style="margin: 0; font-size: 0.95rem; color: #333;">
            Resolves the trade-off between corner frequency (<b>f<sub>c</sub></b>), seismic moment (<b>M<sub>0</sub></b>), 
            path/site attenuation (<b>t<sup>*</sup></b>), and site amplification (<b>K(f)</b>) using an iterative Bayesian hierarchical loop.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    with st.expander("📚 Multi-station comparison — import the station CSVs you have saved", expanded=False):
        _render_multistation_importer()

    # Initialize session state storage for IB-SPE
    if "ibspe_result" not in st.session_state:
        st.session_state.ibspe_result = None
    if "ibspe_pass0" not in st.session_state:
        st.session_state.ibspe_pass0 = None
    if "ibspe_synthetic_truth" not in st.session_state:
        st.session_state.ibspe_synthetic_truth = None
    if "ibspe_synthetic_events" not in st.session_state:
        st.session_state.ibspe_synthetic_events = None

    # Sidebar / Top Configuration Accordions
    cfg_col1, cfg_col2 = st.columns([1, 1])
    
    events_payload = []
    station_id = "STA01"
    phase_type = "P"
    true_catalog = None
    station_truth = None
    
    with cfg_col1:
        st.subheader("1. Data Ingestion Mode")
        data_mode = st.radio(
            "Select Data Input:",
            ["📂 Preprocessed Traces (from Analysis Tab)", "🧪 Synthetic Benchmark Demo (Ground Truth Validation)"],
            index=0,
            key="ibspe_data_mode"
        )
        
        if "Synthetic" in data_mode:
            st.info("💡 Running in Benchmark Mode with synthetic Brune sources, path attenuation, and site resonance.")
            s_col1, s_col2, s_col3 = st.columns(3)
            with s_col1:
                syn_n_events = st.number_input("Number of Events", min_value=3, max_value=50, value=12, step=1, key="ibspe_syn_n")
            with s_col2:
                syn_true_tstar = st.number_input("True Station t* (s)", min_value=0.01, max_value=0.15, value=0.045, step=0.005, format="%.3f", key="ibspe_syn_tstar")
            with s_col3:
                syn_seed = st.number_input("Random Seed", value=42, step=1, key="ibspe_syn_seed")
                
            if st.button("🎲 Generate / Refresh Synthetic Dataset", key="ibspe_gen_syn_btn"):
                with st.spinner("Generating synthetic catalog..."):
                    gen = SyntheticCatalogGenerator(n_events=syn_n_events, true_t_star=syn_true_tstar, seed=syn_seed)
                    syn_events, syn_truth, syn_sta_truth = gen.generate()
                    st.session_state.ibspe_synthetic_events = syn_events
                    st.session_state.ibspe_synthetic_truth = (syn_truth, syn_sta_truth)
                    st.success(f"Generated {len(syn_events)} synthetic events with true t* = {syn_true_tstar:.3f} s")
                    
            if st.session_state.ibspe_synthetic_events is not None:
                events_payload = st.session_state.ibspe_synthetic_events
                true_catalog, station_truth = st.session_state.ibspe_synthetic_truth
                station_id = "SYN01"
                phase_type = "S"
            else:
                gen = SyntheticCatalogGenerator(n_events=syn_n_events, true_t_star=syn_true_tstar, seed=syn_seed)
                events_payload, true_catalog, station_truth = gen.generate()
                st.session_state.ibspe_synthetic_events = events_payload
                st.session_state.ibspe_synthetic_truth = (true_catalog, station_truth)
                station_id = "SYN01"
                phase_type = "S"
        else:
            has_p_indiv = bool(st.session_state.get('all_p_specs'))
            has_p_comp = bool(st.session_state.get('p_composites'))
            has_s_indiv = bool(st.session_state.get('all_s_specs'))
            has_s_comp = bool(st.session_state.get('s_composites'))
            
            available_sources = []
            if has_p_indiv:
                available_sources.append("P-wave (Individual Components)")
            if has_p_comp:
                available_sources.append("Composite P-wave (Station RMS)")
            if has_s_indiv:
                available_sources.append("S-wave (Individual Components)")
            if has_s_comp:
                available_sources.append("Composite S-wave (Station RMS)")
                
            if not available_sources:
                st.warning("⚠️ No preprocessed spectra or composites found. Please extract spectra or compute composites in the 'Analysis' tab first, or switch to 'Synthetic Benchmark Demo'.")
            else:
                sel_source = st.selectbox(
                    "Select Spectral Dataset to Process:",
                    available_sources,
                    key="ibspe_source_dataset_sel"
                )
                
                if "Composite P" in sel_source:
                    phase_type = "P"
                    comp_list = st.session_state.p_composites
                    stations = sorted(list(set([c.get("station", "UNKNOWN") for c in comp_list])))
                    station_id = st.selectbox("Select Station", stations, key="ibspe_sta_comp_p")
                    for c in comp_list:
                        if c.get("station") == station_id:
                            _ev = {
                                "name": c.get("event_id") or c.get("fname") or f"{station_id}_composite",
                                "freqs": c["frequency_axis"],
                                "spec": c["composite_spectrum"],
                                "dist_km": c.get("dist", 10.0),
                                "domain": st.session_state.get("motion_type", "Velocity"),
                                "station": station_id
                            }
                            # Noise of the composite (same components, same vector sum) enters
                            # the likelihood as variance [ln(1 + N/S)]^2 (bayesian.py).
                            if c.get("composite_noise") is not None:
                                _ev["noise_freqs"] = c["frequency_axis"]
                                _ev["noise_spec"] = c["composite_noise"]
                            events_payload.append(_ev)
                    st.success(f"Loaded {len(events_payload)} Composite P-wave spectra for station {station_id}.")
                    
                elif "Composite S" in sel_source:
                    phase_type = "S"
                    comp_list = st.session_state.s_composites
                    stations = sorted(list(set([c.get("station", "UNKNOWN") for c in comp_list])))
                    station_id = st.selectbox("Select Station", stations, key="ibspe_sta_comp_s")
                    for c in comp_list:
                        if c.get("station") == station_id:
                            _ev = {
                                "name": c.get("event_id") or c.get("fname") or f"{station_id}_composite",
                                "freqs": c["frequency_axis"],
                                "spec": c["composite_spectrum"],
                                "dist_km": c.get("dist", 10.0),
                                "domain": st.session_state.get("motion_type", "Velocity"),
                                "station": station_id
                            }
                            # Noise of the composite (same components, same vector sum) enters
                            # the likelihood as variance [ln(1 + N/S)]^2 (bayesian.py).
                            if c.get("composite_noise") is not None:
                                _ev["noise_freqs"] = c["frequency_axis"]
                                _ev["noise_spec"] = c["composite_noise"]
                            events_payload.append(_ev)
                    st.success(f"Loaded {len(events_payload)} Composite S-wave spectra for station {station_id}.")
                    
                elif "P-wave" in sel_source:
                    phase_type = "P"
                    stations = sorted(list(set([tr[0].stats.station for tr in st.session_state.traces])))
                    station_id = st.selectbox("Select Station", stations, key="ibspe_sta_indiv_p")
                    specs = st.session_state.all_p_specs
                    freqs = st.session_state.all_p_freqs
                    # Noise spectra are stored on the unmasked frequency axis of each trace.
                    _noises = st.session_state.get("all_p_noise_specs") or []
                    _freqs_un = st.session_state.get("all_p_freqs_unmasked") or []
                    station_indices = [i for i, tr in enumerate(st.session_state.traces) if tr[0].stats.station == station_id]
                    for idx in station_indices:
                        if idx < len(specs):
                            _ev = {
                                "name": st.session_state.traces[idx][1],
                                "freqs": freqs[idx],
                                "spec": specs[idx],
                                "dist_km": st.session_state.traces[idx][2],
                                "domain": st.session_state.get("motion_type", "Velocity"),
                                "station": station_id
                            }
                            if idx < len(_noises) and idx < len(_freqs_un) and _noises[idx] is not None \
                                    and len(_noises[idx]) == len(_freqs_un[idx]):
                                _ev["noise_freqs"] = _freqs_un[idx]
                                _ev["noise_spec"] = _noises[idx]
                            events_payload.append(_ev)
                    st.success(f"Loaded {len(events_payload)} Individual P-wave spectra for station {station_id}.")
                    
                else:  # Individual S-wave
                    phase_type = "S"
                    stations = sorted(list(set([tr[0].stats.station for tr in st.session_state.traces])))
                    station_id = st.selectbox("Select Station", stations, key="ibspe_sta_indiv_s")
                    specs = st.session_state.all_s_specs
                    freqs = st.session_state.all_s_freqs
                    # Noise spectra are stored on the unmasked frequency axis of each trace.
                    _noises = st.session_state.get("all_s_noise_specs") or []
                    _freqs_un = st.session_state.get("all_s_freqs_unmasked") or []
                    station_indices = [i for i, tr in enumerate(st.session_state.traces) if tr[0].stats.station == station_id]
                    for idx in station_indices:
                        if idx < len(specs):
                            _ev = {
                                "name": st.session_state.traces[idx][1],
                                "freqs": freqs[idx],
                                "spec": specs[idx],
                                "dist_km": st.session_state.traces[idx][2],
                                "domain": st.session_state.get("motion_type", "Velocity"),
                                "station": station_id
                            }
                            if idx < len(_noises) and idx < len(_freqs_un) and _noises[idx] is not None \
                                    and len(_noises[idx]) == len(_freqs_un[idx]):
                                _ev["noise_freqs"] = _freqs_un[idx]
                                _ev["noise_spec"] = _noises[idx]
                            events_payload.append(_ev)
                    st.success(f"Loaded {len(events_payload)} Individual S-wave spectra for station {station_id}.")

    with cfg_col2:
        st.subheader("2. Model & Inversion Hyperparameters")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            selected_model = st.selectbox(
                "Source Model:",
                ["brune", "boatwright", "omegacube"],
                format_func=lambda x: "Brune (ω⁻² Model)" if x == "brune" else ("Boatwright (Sharper corner)" if x == "boatwright" else "Omega-Cube (ω⁻³ Model)"),
                key="ibspe_model_sel"
            )
            max_iters = st.slider("Max Iterations", min_value=2, max_value=10, value=5, key="ibspe_max_iter")
            conv_tol = st.number_input("Convergence Tolerance (ε)", min_value=0.005, max_value=0.15, value=0.05, step=0.01, format="%.3f", key="ibspe_tol")
        with m_col2:
            mcmc_walkers = st.number_input("MCMC Walkers", min_value=16, max_value=64, value=32, step=8, key="ibspe_walkers")
            mcmc_steps = st.number_input("MCMC Steps", min_value=500, max_value=5000, value=1500, step=500, key="ibspe_steps")
            mcmc_burn = st.number_input("Burn-in Steps", min_value=100, max_value=2000, value=500, step=100, key="ibspe_burn")
            try:
                from .bayesian import CONVERGENCE_CRITERIA as _CC
            except ImportError:                                   # pragma: no cover
                from modules.ibspe.bayesian import CONVERGENCE_CRITERIA as _CC
            conv_crit = st.selectbox(
                "Convergence test (status flag)", list(_CC), format_func=lambda k: _CC[k],
                key="ibspe_conv_crit",
                help="Decides only which fits are labelled converged; the samples and the "
                     "estimates are identical under every choice. The walkers of the "
                     "affine-invariant ensemble are not independent chains, so R̂ computed "
                     "across them is not a valid test (Foreman-Mackey et al. 2013); ESS with "
                     "the 50 τ rule is. R̂ is offered for comparison.")
            mcmc_auto_extend = st.checkbox(
                "Automatic chain extension", value=False, key="ibspe_auto_extend",
                help="Off by default, so analyses keep their usual run time. When on, every fit "
                     "that fails the convergence test after the MCMC steps above (ESS < 400 or a "
                     "chain shorter than 50 τ) keeps sampling the same chains in blocks of 2,500 "
                     "steps until it passes or reaches the maximum below. Fits that already pass "
                     "are not touched. Switch it on for validation runs and final results, or when "
                     "the results report fits that did not converge.")
            mcmc_max_steps = st.number_input(
                "Maximum steps with extension", min_value=5000, max_value=50000, value=20000,
                step=2500, key="ibspe_max_steps", disabled=not mcmc_auto_extend)
            
        with st.expander("🛠️ Advanced Physical & Frequency Constraints", expanded=False):
            f_c1, f_c2 = st.columns(2)
            with f_c1:
                ib_fmin = st.number_input("Fit Frequency Min (Hz)", value=0.4, step=0.1, key="ibspe_fmin")
                ib_fmax = st.number_input("Fit Frequency Max (Hz)", value=40.0, step=5.0, key="ibspe_fmax")
                ib_hf_min = st.number_input("t* Attenuation Slope Start (Hz)", value=6.0, step=1.0, key="ibspe_hf_min")
                ib_att_model = st.selectbox(
                    "Attenuation model",
                    ["auto", "distance", "station"],
                    format_func=lambda x: {
                        "auto": "Auto (distance model when R_max/R_min ≥ 2)",
                        "distance": "Distance: t* = κ0 + R/(Qβ)",
                        "station": "Single t* per station (legacy)"}[x],
                    key="ibspe_att_model",
                    help="With one t* per station, 'κ0' corresponds to the distance-averaged whole-path t*. "
                         "The distance model separates the site κ0 from the path quality factor Q.")
                ib_propagate = st.checkbox(
                    "Propagate t* uncertainty into fc / stress drop", value=True, key="ibspe_propagate",
                    help="Refits every event at three t* values spanning the station model's uncertainty "
                         "and pools the posteriors, so fc and stress drop carry the attenuation uncertainty. "
                         "The event's own spectrum does not re-estimate t* (it cannot separate t* from fc).")
                ib_kref = st.checkbox(
                    "Reference K(f) to unity in 0.5–1.5 Hz", value=True, key="ibspe_kref",
                    help="A single station cannot separate a constant site factor from the source level; "
                         "this states the reference explicitly (K = 1 on average at low frequency).")
            with f_c2:
                ib_rho = st.number_input("Density ρ (kg/m³)", value=2700.0, step=100.0, key="ibspe_rho")
                ib_beta = st.number_input("Velocity (m/s)", value=3500.0 if phase_type == "S" else 6000.0, step=100.0, key="ibspe_beta")
                ib_F = st.number_input("Radiation Pattern F", value=0.63 if phase_type == "S" else 0.52, step=0.01, key="ibspe_F")
                ib_kc = st.number_input("Constant kc (Brune S=0.37, Madariaga S=0.21, Madariaga P=0.32)",
                                        value=0.37 if phase_type == "S" else 0.32, step=0.01, key="ibspe_kc")
                ib_free_surface = st.number_input(
                    "Free-surface amplification S", value=2.0, step=0.5, key="ibspe_freesurf",
                    help="2.0 for a receiver at the free surface (Aki & Richards 2002, Ch. 5); "
                         "1.0 for a borehole/whole-space sensor."
                )
                ib_part = st.number_input(
                    "Component partition factor", value=1.0, step=0.1, key="ibspe_part",
                    help="1.0 when the spectrum is the total vector ground motion (station composite). "
                         "Use <1 when inverting a single component against the whole-vector F."
                )
                ib_beta_radius = st.number_input(
                    "Shear velocity for source radius (m/s)", value=3500.0, step=100.0, key="ibspe_beta_r",
                    help="The Brune radius r = kc*beta/fc uses the SHEAR velocity even for P-wave fc."
                )

    st.divider()
    
    # Action Trigger Buttons
    st.subheader("3. Execution Pipeline")
    p_col1, p_col2, p_col3 = st.columns([1, 1, 1])
    
    physics_dict = {
        'rho': ib_rho,
        'beta': ib_beta,
        'F': ib_F,
        'rp': 1.0,
        'part': ib_part,
        'kc': ib_kc,
        'free_surface': ib_free_surface,
        'beta_radius': ib_beta_radius,
    }
    
    mcmc_config = BayesianMCMCConfig(
        n_walkers=int(mcmc_walkers),
        n_steps=int(mcmc_steps),
        burn_in=int(mcmc_burn),
        thin=5,
        model_type=selected_model,
        convergence_criterion=str(conv_crit),
        auto_extend=bool(mcmc_auto_extend),
        extend_steps=2500,
        max_steps=int(mcmc_max_steps),
    )
    
    with p_col1:
        run_p0_btn = st.button("▶️ 1. Run Pass 0 (Biased Baseline)", use_container_width=True, key="ibspe_btn_p0")
    with p_col2:
        run_full_btn = st.button("🔄 2. Run Full Iterative Inversion", type="primary", use_container_width=True, key="ibspe_btn_full")
    with p_col3:
        clear_btn = st.button("🗑️ Clear Results", use_container_width=True, key="ibspe_btn_clear")
        
    if clear_btn:
        st.session_state.ibspe_result = None
        st.session_state.ibspe_pass0 = None
        for k in list(st.session_state.keys()):
            if k.startswith(("ibspe_all_fits_pdf", "ibspe_all_corners_pdf", "ibspe_bulk_last", "ibspe_bulk_zip")):
                del st.session_state[k]
        st.rerun()

    progress_bar = st.empty()
    status_text = st.empty()
    
    def update_progress(frac: float, msg: str):
        progress_bar.progress(frac)
        status_text.markdown(f"**Status:** {msg}")

    # Pipeline Trigger Execution
    if run_p0_btn:
        if not events_payload:
            st.error("No valid event spectra found to invert.")
        else:
            with st.spinner("Executing Pass 0 (Biased Baseline)..."):
                engine = IterativeBayesianInversion(
                    station_id=station_id,
                    events=events_payload,
                    phase=phase_type,
                    mcmc_config=mcmc_config,
                    physics_params=physics_dict,
                    max_iterations=int(max_iters),
                    convergence_tolerance=float(conv_tol),
                    hf_fit_min_freq=float(ib_hf_min),
                    fmin=float(ib_fmin),
                    fmax=float(ib_fmax),
                    attenuation_model=ib_att_model,
                    propagate_t_star_uncertainty=bool(ib_propagate),
                    site_reference_band=(0.5, 1.5) if ib_kref else None,
                )
                pass0_state = engine.run_pass_0(progress_callback=update_progress)
                st.session_state.ibspe_pass0 = pass0_state
                st.session_state.ibspe_events_used = events_payload
                st.session_state.ibspe_station_id = station_id
                st.session_state.ibspe_phase_type = phase_type
                for k in list(st.session_state.keys()):
                    if k.startswith(("ibspe_all_fits_pdf", "ibspe_all_corners_pdf", "ibspe_bulk_last", "ibspe_bulk_zip")):
                        del st.session_state[k]
                st.success(f"Pass 0 complete. Inverted {len(pass0_state.event_results)} events without attenuation correction.")
                
    if run_full_btn:
        if not events_payload:
            st.error("No valid event spectra found to invert.")
        else:
            with st.spinner("Running Full Iterative Bayesian Hierarchical Decomposition..."):
                engine = IterativeBayesianInversion(
                    station_id=station_id,
                    events=events_payload,
                    phase=phase_type,
                    mcmc_config=mcmc_config,
                    physics_params=physics_dict,
                    max_iterations=int(max_iters),
                    convergence_tolerance=float(conv_tol),
                    hf_fit_min_freq=float(ib_hf_min),
                    fmin=float(ib_fmin),
                    fmax=float(ib_fmax),
                    attenuation_model=ib_att_model,
                    propagate_t_star_uncertainty=bool(ib_propagate),
                    site_reference_band=(0.5, 1.5) if ib_kref else None,
                )
                inversion_result = engine.run_full_inversion(progress_callback=update_progress)
                st.session_state.ibspe_result = inversion_result
                st.session_state.ibspe_pass0 = inversion_result.pass_0_state
                st.session_state.ibspe_events_used = events_payload
                st.session_state.ibspe_station_id = station_id
                st.session_state.ibspe_phase_type = phase_type
                for k in list(st.session_state.keys()):
                    if k.startswith(("ibspe_all_fits_pdf", "ibspe_all_corners_pdf", "ibspe_bulk_last", "ibspe_bulk_zip")):
                        del st.session_state[k]
                st.success(f"IB-SPE inversion complete. Converged in {inversion_result.final_iteration_k} iterations (t* = {inversion_result.final_t_star:.4f} s).")

    # =========================================================================
    # Visualizations and Diagnostics Tabs
    # =========================================================================
    res: Optional[InversionResult] = st.session_state.ibspe_result
    p0: Optional[IterationState] = st.session_state.ibspe_pass0
    active_events = st.session_state.get("ibspe_events_used", events_payload)
    active_station = st.session_state.get("ibspe_station_id", station_id)
    active_phase = st.session_state.get("ibspe_phase_type", phase_type)
    
    if res is not None or p0 is not None:
        st.divider()
        st.subheader("📊 Inversion Diagnostics & Figure Export")
        
        tab_p0, tab_res, tab_traj, tab_final, tab_site, tab_model, tab_cov, tab_exp = st.tabs([
            "📉 Spectral Fits",
            "📡 Attenuation & Residuals",
            "🔄 Convergence Trajectory",
            "🎯 Final Posteriors & Scaling",
            "🌐 Site Response & κ₀",
            "⚖️ Model Comparison (LOO)",
            "🧪 Synthetic Coverage",
            "💾 Export Suite"
        ], key="ibspe_diag_tabs")
        
        # --- TAB 1: Spectral Fits (Pass 0 vs. Converged) ---
        with tab_p0:
            st.markdown("""
            **Figure 1: Spectral Fit Comparison**  
            Displays individual observed spectra against Bayesian Brune fits in rectangular equal-decade format.
            """)
            
            # View selector if full inversion is done
            if res is not None and p0 is not None:
                view_fit_mode = st.radio(
                    "Select Fit Mode to Display:",
                    ["Final Converged Fit (Corrected)", "Initial Biased Fit (Pass 0)"],
                    horizontal=True,
                    key="ibspe_fit_view_mode"
                )
                is_final_view = (view_fit_mode == "Final Converged Fit (Corrected)")
            elif res is not None:
                is_final_view = True
            else:
                is_final_view = False
                
            active_state = (res.iterations[-1] if is_final_view and res is not None else p0)
            
            if active_state and active_state.event_results:
                ev_ids = list(active_state.event_results.keys())
                sel_ev = st.selectbox("Select Event to Inspect:", ev_ids, key="ibspe_p0_ev_sel")
                
                p0_ev = p0.event_results.get(sel_ev) if p0 else None
                final_ev = res.iterations[-1].event_results.get(sel_ev) if res else None
                true_p = true_catalog.get(sel_ev) if true_catalog else None
                more_ev = st.multiselect(
                    "Show with other events (up to three more, as panels of one figure):",
                    [e for e in ev_ids if e != sel_ev], max_selections=3,
                    key="ibspe_fit_more_events")
                _win = (st.session_state.get("win_s") if str(active_phase).upper().startswith("S")
                        else st.session_state.get("win_p"))
                _ev_by_name = {str(e.get("name")): e for e in active_events}

                def _panel_kwargs(eid):
                    """Everything the fit panel of one event needs."""
                    _p0 = p0.event_results.get(eid) if p0 else None
                    _fin = res.iterations[-1].event_results.get(eid) if res else None
                    _raw = _p0 if _p0 else _fin
                    if _raw is not None and getattr(_raw, "raw_v_obs", None) is not None:
                        _f, _v = _raw.f, _raw.raw_v_obs
                    elif _p0 is not None:
                        _f, _v = _p0.f, _p0.v_obs
                    else:
                        _evd = _ev_by_name.get(eid)
                        _f = np.asarray(_evd["freqs"], dtype=float) if _evd else active_state.f_common
                        _v = np.asarray(_evd["spec"], dtype=float) if _evd else np.array([1e-8] * len(_f))
                    _ts = None
                    if res and is_final_view:
                        _ts = (_fin.t_star_median if (_fin is not None and np.isfinite(getattr(_fin, "t_star_median", np.nan)))
                               else res.iterations[-1].event_t_star.get(eid, (res.final_t_star, 0.0))[0])
                    kw = dict(event_id=eid, f=_f, v_obs=_v, pass0_result=_p0,
                              final_result=_fin if is_final_view else None,
                              true_params=true_catalog.get(eid) if true_catalog else None,
                              is_final=is_final_view,
                              iteration_k=res.final_iteration_k if res else None, t_star=_ts)
                    kw.update(fit_panel_inputs(_ev_by_name.get(eid), active_phase, _win))
                    if not kw.get("station"):
                        kw["station"] = active_station
                    return kw

                fig1 = plot_fit_panels([_panel_kwargs(e) for e in [sel_ev] + list(more_ev)])
                # shown at its own size (3.6 x 3.5 in per panel), not stretched to the page width
                st.pyplot(fig1, use_container_width=False)

                # Single download buttons
                fit_fname_prefix = "converged_fit" if is_final_view else "biased_fit"
                _fname = (f"{active_station}_{sel_ev}_{fit_fname_prefix}.png" if not more_ev
                          else f"{active_station}_{len(more_ev) + 1}_events_{fit_fname_prefix}.png")
                download_fig_button(fig1, _fname, "Download This Figure", key=f"dl_fig1_{sel_ev}")
                plt.close(fig1)
                
                st.divider()
                # Batch Download for All Event Fits
                st.markdown("##### 📄 Batch Download All Event Fits")
                st.caption("Download all event spectral fits in a single multi-page vector PDF.")
                pdf_cache_key = f"ibspe_all_fits_pdf_{active_station}_{active_phase}_{'final' if is_final_view else 'pass0'}"
                cached_pdf = st.session_state.get(pdf_cache_key)
                if cached_pdf is not None:
                    col_dl, col_regen = st.columns([3, 1])
                    with col_dl:
                        st.download_button(
                            label="📄 Download All Event Fits (Multi-Page PDF)",
                            data=cached_pdf,
                            file_name=f"{active_station}_{active_phase}_all_{fit_fname_prefix}s.pdf",
                            mime="application/pdf",
                            key="dl_all_fits_pdf",
                            use_container_width=True
                        )
                    with col_regen:
                        if st.button("🔄 Re-generate", key="regen_all_fits_pdf_btn", use_container_width=True):
                            st.session_state[pdf_cache_key] = None
                            st.rerun()
                else:
                    if st.button("📄 Generate All Event Fits (Multi-Page PDF)", key="gen_all_fits_pdf_btn", use_container_width=True):
                        with st.spinner("Compiling multi-page PDF for all event fits..."):
                            st.session_state[pdf_cache_key] = create_all_fits_pdf(
                                events_payload=active_events,
                                pass0_state=p0,
                                final_result=res if is_final_view else None,
                                true_catalog=true_catalog,
                                is_final=is_final_view
                            )
                            st.rerun()
                
                st.divider()
                # Metric badges
                m1, m2, m3 = st.columns(3)
                curr_res = final_ev if (is_final_view and final_ev) else p0_ev
                with m1:
                    st.metric("Corner Frequency (fc)", f"{curr_res.fc_median:.2f} Hz" if curr_res else "N/A")
                with m2:
                    if is_final_view and final_ev and p0_ev:
                        st.metric("Bias Recovered", f"{((final_ev.fc_median - p0_ev.fc_median)/p0_ev.fc_median)*100:+.1f}%", help="Corner frequency shift after attenuation correction")
                    elif true_p:
                        st.metric("True Corner Frequency", f"{true_p['fc']:.2f} Hz")
                    else:
                        st.metric("Apparent Status", "Uncorrected (t*=0)")
                with m3:
                    st.metric("Seismic Moment (M₀)", f"{curr_res.M0_median:.2e} N·m" if curr_res else "N/A")

        # --- TAB 2: Station Attenuation & Residuals (Figures A, B, C, D) ---
        with tab_res:
            st.markdown("""
            **Attenuation & Residuals Analysis (Figures A, B, C, D)**  
            Comprehensive multi-figure suite for tracking spectral ratios, attenuation diagnostics, and $t^*$ posterior sampling.
            """)
            active_st = res.iterations[-1] if res else p0
            true_t_val = station_truth.get("true_t_star") if station_truth else None
            
            # Row 1: Figure A (Ratio Overlay) and Figure B (Q Diagnostic)
            r1_col1, r1_col2 = st.columns(2)
            with r1_col1:
                st.markdown("**Figure A: Ratio Overlay (Obs/Syn vs Frequency)**")
                fig2a = plot_fig2a_ratio_overlay(
                    events_payload=active_events,
                    iteration_state=active_st,
                    station_id=active_station,
                    phase=active_phase
                )
                st.pyplot(fig2a, use_container_width=True)
                download_fig_button(fig2a, f"{active_station}_{active_phase}_figA_ratio_overlay.png", "Download Figure A", key="dl_fig2a")
                plt.close(fig2a)
                
            with r1_col2:
                st.markdown("**Figure B: Global Residuals Overlay (Q Diagnostic)**")
                fig2b = plot_fig2b_q_diagnostic(
                    iteration_state=active_st,
                    station_id=active_station,
                    phase=active_phase
                )
                st.pyplot(fig2b, use_container_width=True)
                download_fig_button(fig2b, f"{active_station}_{active_phase}_figB_q_diagnostic.png", "Download Figure B", key="dl_fig2b")
                plt.close(fig2b)
                
            st.divider()
            
            # Row 2: Figure C (Stacked Residuals & Slope) and Figure D (t* Posterior)
            r2_col1, r2_col2 = st.columns(2)
            with r2_col1:
                st.markdown("**Figure C: Stacked Residuals & Attenuation Slope**")
                fig2c = plot_fig2c_stacked_residual_slope(
                    iteration_state=active_st,
                    station_id=active_station,
                    true_t_star=true_t_val,
                    phase=active_phase
                )
                st.pyplot(fig2c, use_container_width=True)
                download_fig_button(fig2c, f"{active_station}_{active_phase}_figC_stacked_slope.png", "Download Figure C", key="dl_fig2c")
                plt.close(fig2c)
                
            with r2_col2:
                st.markdown("**Figure D: Station t* Posterior Distribution**")
                fig2d = plot_fig2d_tstar_posterior(
                    iteration_state=active_st,
                    station_id=active_station,
                    true_t_star=true_t_val,
                    phase=active_phase
                )
                st.pyplot(fig2d, use_container_width=True)
                download_fig_button(fig2d, f"{active_station}_{active_phase}_figD_tstar_posterior.png", "Download Figure D", key="dl_fig2d")
                plt.close(fig2d)
            
            if res is not None and getattr(res.iterations[-1], "attenuation_model", "station") == "distance":
                st.divider()
                st.markdown("**Figure E: Attenuation vs Distance, t\\* = κ₀ + R/(Qβ)**")
                figE = plot_tstar_vs_distance(res)
                st.pyplot(figE, use_container_width=True)
                download_fig_button(figE, f"{active_station}_figE_tstar_distance.png", "Download Figure E", key="dl_figE")
                plt.close(figE)
                _pe = getattr(res.iterations[-1], "attenuation_per_event", None)
                if _pe is not None:
                    with st.expander("Per-event apparent t* (residual slopes)"):
                        st.dataframe(_pe, use_container_width=True)

                st.divider()
                st.markdown("**Figure F: Frequency-dependent Q from this station, Q(f) = Q₀·f^η**")
                st.caption("For each frequency exponent η, the Q₀ that removes the corner-frequency trend with "
                           "distance is found; η is the value with the smallest spectral misfit. Event bootstrap "
                           "gives the uncertainty.")
                if st.button("Estimate Q(f) for this station", key="ibspe_qf_btn"):
                    with st.spinner("Searching (Q₀, η) and bootstrapping events..."):
                        _F, _S, _N, _R = [], [], [], []
                        for _ev in active_events:
                            _f = np.asarray(_ev["freqs"], float); _v = np.asarray(_ev["spec"], float)
                            _m = (_f >= ib_fmin) & (_f <= ib_fmax) & (_v > 0)
                            _F.append(_f[_m]); _S.append(_v[_m]); _R.append(float(_ev.get("dist_km", np.nan)))
                            _ns = _ev.get("noise_spec")
                            _N.append(np.interp(_f[_m], np.asarray(_ev.get("noise_freqs", _ev["freqs"]), float),
                                                np.asarray(_ns, float)) if _ns is not None else None)
                        _k0 = res.kappa_0_ms / 1000.0 if getattr(res, "kappa0_is_site_only", False) else 0.0
                        st.session_state.ibspe_qf = estimate_q_frequency_dependence(
                            _F, _S, _R, physics_dict, float(physics_dict["beta"]) / 1000.0, float(ib_fmin),
                            float(ib_fmax), kappa0_s=_k0,
                            noise_list=_N if any(n is not None for n in _N) else None,
                            station=active_station)
                _qf = st.session_state.get("ibspe_qf")
                if _qf and _qf.get("station") == active_station:
                    if _qf.get("status") != "ok":
                        st.warning(f"Q(f) could not be determined: {_qf.get('status')}")
                    else:
                        st.markdown(f"Q(f) = **{_qf['Q0']:.0f} · f^{_qf['eta']:.2f}** "
                                    f"(η 16–84%: {_qf['eta_16%']:.2f}–{_qf['eta_84%']:.2f}; "
                                    f"Q₀ 16–84%: {_qf['Q0_16%']:.0f}–{_qf['Q0_84%']:.0f})"
                                    + ("" if _qf.get("eta_resolved") else " — η weakly resolved"))
                        figF = plot_q_frequency_dependence(_qf, q_constant=res.Q_station)
                        st.pyplot(figF, use_container_width=True)
                        download_fig_button(figF, f"{active_station}_figF_Qf.png", "Download Figure F", key="dl_figF")
                        plt.close(figF)
                        st.dataframe(_qf["table"], use_container_width=True)

            st.divider()
            rc1, rc2, rc3 = st.columns(3)
            _dist_mode = getattr(active_st, "attenuation_model", "station") == "distance"
            with rc1:
                st.metric("Station-average whole-path t* (path + site)" if not _dist_mode
                          else "Station-average t* at median distance",
                          f"{active_st.t_star_j:.4f} s", f"± {active_st.t_star_std:.4f} s")
            with rc2:
                if _dist_mode and np.isfinite(getattr(active_st, "kappa0_s", np.nan)):
                    st.metric("Site high-frequency decay κ₀ (intercept)", f"{active_st.kappa0_s * 1000.0:.1f} ms",
                              f"± {active_st.kappa0_std * 1000.0:.1f} ms")
                    st.caption(f"Station-average quality factor Q = {active_st.q_median:.0f} "
                               f"(16–84%: {active_st.q_p16:.0f}–{active_st.q_p84:.0f})")
                else:
                    st.metric("t* in ms (NOT site κ₀ unless distances are similar)", f"{active_st.t_star_j * 1000.0:.1f} ms")
            with rc3:
                if true_t_val is not None:
                    st.metric("True t* (Ground Truth)", f"{true_t_val:.4f} s", delta=f"{((active_st.t_star_j - true_t_val)/true_t_val)*100:+.1f}% error")

        # --- TAB 3: Convergence Trajectory ---
        with tab_traj:
            if res is None:
                st.info("Run the Full Iterative Inversion to view the convergence trajectory.")
            else:
                st.markdown(r"""
                **Figure 3: Iterative Convergence Trajectory**  
                (A) 2D parameter updates in ($\log_{10} f_c, \log_{10} \Delta\sigma$) space from Iteration 0 (red) to Final Converged (green star).  
                (B) Station attenuation $t^*$ and maximum relative parameter update ($\Delta f_c$) across iterations.
                """)
                fig3 = plot_fig3_convergence_trajectory(inversion_result=res, true_catalog=true_catalog)
                st.pyplot(fig3, use_container_width=True)
                download_fig_button(fig3, f"{active_station}_{active_phase}_fig3_trajectory.png", "Download Figure 3", key="dl_fig3")
                plt.close(fig3)
                
                # Iteration metrics table
                iter_data = []
                for st_k in res.iterations:
                    iter_data.append({
                        "Iteration k": st_k.iteration_k,
                        "Station t* (s)": round(st_k.t_star_j, 4),
                        "Max Δfc (%)": round(st_k.max_delta_fc * 100.0, 2),
                        "Mean Δfc (%)": round(st_k.mean_delta_fc * 100.0, 2),
                        "Max ΔM0 (%)": round(st_k.max_delta_M0 * 100.0, 2),
                        "Δt* (%)": round(float(getattr(st_k, "rel_delta_t_star", float("nan"))) * 100.0, 2),
                        "Median Δfc, well-identified (%)": round(float(getattr(st_k, "median_delta_fc_well", float("nan"))) * 100.0, 2),
                        "Median ΔM0, well-identified (%)": round(float(getattr(st_k, "median_delta_M0_well", float("nan"))) * 100.0, 2),
                        "Largest change": getattr(st_k, "worst_event", ""),
                        "Status": "Converged ✅" if st_k.converged else "Iterating..."
                    })
                st.dataframe(pd.DataFrame(iter_data), use_container_width=True)

        # --- TAB 4: Final Posteriors & Stress-Drop Scaling ---
        with tab_final:
            if res is None:
                st.info("Run the Full Iterative Inversion to inspect final posteriors and scaling.")
            else:
                st.markdown("### 1. Converged Parameter Summary Table")
                for _n in getattr(res, "notes", []) or []:
                    st.warning(_n)
                _dd = getattr(res, "distance_diagnostic", {}) or {}
                if _dd.get("verdict"):
                    st.info("Corner frequency vs distance (Fix 4): " + str(_dd["verdict"]))
                st.dataframe(res.summary_df, use_container_width=True)

                st.markdown("### Station results: Q, κ₀ and stress drop")
                _row = station_summary_row(res, st.session_state.get("ibspe_qf"))
                st.dataframe(_row, use_container_width=True)
                if "ibspe_station_collection" not in st.session_state:
                    st.session_state.ibspe_station_collection = {}
                _c1, _c2 = st.columns(2)
                if _c1.button("➕ Add this station to the results table", key="ibspe_add_station"):
                    st.session_state.ibspe_station_collection[f"{res.station_id}_{res.phase}"] = {
                        "row": _row, "events": events_with_station_terms(res)}
                if _c2.button("🗑️ Clear the results table", key="ibspe_clear_collection"):
                    st.session_state.ibspe_station_collection = {}
                _coll = st.session_state.ibspe_station_collection
                if _coll:
                    _all_rows = pd.concat([v["row"] for v in _coll.values()], ignore_index=True)
                    _all_ev = pd.concat([v["events"] for v in _coll.values()], ignore_index=True)
                    st.markdown(f"**Results table — {len(_coll)} station(s)**")
                    st.dataframe(_all_rows, use_container_width=True)
                    _d1, _d2 = st.columns(2)
                    _d1.download_button("Download station table (CSV)", _all_rows.to_csv(index=False),
                                        "ibspe_stations_Q_kappa_stressdrop.csv", "text/csv", key="dl_coll_st")
                    _d2.download_button("Download all events (CSV)", _all_ev.to_csv(index=False),
                                        "ibspe_all_station_events.csv", "text/csv", key="dl_coll_ev")

                if isinstance(_dd, dict) and _dd.get("per_event") is not None:
                    st.markdown("### Corner-frequency residual vs distance (attenuation leakage test)")
                    figR = plot_fc_residual_vs_distance(res)
                    st.pyplot(figR, use_container_width=True)
                    download_fig_button(figR, f"{active_station}_{active_phase}_fc_residual_distance.png", "Download Figure", key="dl_fcres")
                    plt.close(figR)
                    with st.expander("Residual table"):
                        st.dataframe(_dd["per_event"], use_container_width=True)
                
                st.markdown("### Moment versus distance (geometrical-spreading check)")
                st.caption("The seismic moment of one earthquake must not depend on how far away the "
                           "station is. Catalogue magnitudes are read from the SAC headers written by the "
                           "Earthquake Location export; without them only the weaker Mw-versus-distance "
                           "test is possible.")
                _cat_file = st.file_uploader(
                    "Optional: project catalog.csv (gives one consistent magnitude for every event)",
                    type=["csv"], key="ibspe_catalog_csv")
                _mag_map, _mag_lab = catalog_magnitudes_from_traces(st.session_state.get("traces"))
                if _cat_file is not None:
                    try:
                        _cat_df = pd.read_csv(_cat_file)
                        _cols = [c for c in ("ML", "Mw", "Md", "mb", "mag") if c in _cat_df.columns]
                        if _cols:
                            _col = st.selectbox("Magnitude column", _cols, key="ibspe_catalog_col")
                            _m2, _l2 = magnitudes_from_catalog(_cat_df, _col)
                            if _m2:
                                _mag_map, _mag_lab = _m2, _l2
                        else:
                            st.warning("No ML / Mw / Md / mb column found in that file.")
                    except Exception as _exc:
                        st.error(f"Could not read the catalogue: {_exc}")
                elif _mag_map:
                    st.caption(f"Using the SAC MAG header — {_mag_lab}. Upload the project "
                               "catalog.csv above to use one magnitude type (ML) for every event.")
                _md = moment_distance_check(res.summary_df, _mag_map or None, _mag_lab)
                try:
                    res.moment_distance = _md
                except Exception:
                    pass
                if _md.get("status") == "ok":
                    (st.warning if _md["verdict"].startswith("MOMENT") else st.info)(_md["verdict"])
                    figM = plot_moment_distance(_md, station_id=active_station)
                    st.pyplot(figM, use_container_width=True)
                    download_fig_button(figM, f"{active_station}_moment_vs_distance.png",
                                        "Download Figure", key="dl_momdist")
                    plt.close(figM)
                    if _md.get("mode") == "catalogue":
                        st.caption(f"Mw − {_mag_lab}: median {_md['median_offset']:+.2f}, scatter "
                                   f"{_md['scatter']:.2f}; Mw = {_md['mw_vs_cat_intercept']:.2f} + "
                                   f"{_md['mw_vs_cat_slope']:.2f}·{_mag_lab} (r = {_md['mw_vs_cat_r']:.2f}).")
                else:
                    st.caption(_md.get("verdict", "Moment-versus-distance check unavailable."))

                csv_str = export_results_to_csv(res)
                st.download_button("💾 Download Summary Table (CSV)", csv_str, f"{active_station}_{active_phase}_ibspe_summary.csv", "text/csv", key="dl_ibspe_csv")
                
                st.divider()
                st.markdown("### 2. Figure 5: Multi-Event Stress-Drop Scaling")
                fig5 = plot_fig5_stress_drop_scaling(inversion_result=res, station_id=active_station, phase=active_phase)
                st.pyplot(fig5)
                download_fig_button(fig5, f"{active_station}_{active_phase}_fig5_stress_drop_scaling.png", "Download Figure 5", key="dl_fig5")
                plt.close(fig5)
                
                st.divider()
                st.markdown("### 3. Figure 4: Event Triangular Corner Plot")
                sel_ev_corner = st.selectbox("Select Event for Posterior Corner Plot:", list(res.iterations[-1].event_results.keys()), key="ibspe_corner_ev")
                ev_res_c = res.iterations[-1].event_results[sel_ev_corner]
                t_params_c = true_catalog.get(sel_ev_corner) if true_catalog else None
                
                fig4 = plot_fig4_corner_posterior(event_res=ev_res_c, true_params=t_params_c)
                st.pyplot(fig4)
                
                # Single event download
                download_fig_button(fig4, f"{active_station}_{active_phase}_{sel_ev_corner}_fig4_corner.png", "Download This Corner Plot", key=f"dl_fig4_{sel_ev_corner}")
                plt.close(fig4)
                
                st.divider()
                # Batch Download for All Corner Plots
                st.markdown("##### 📦 Batch Download All Event Corner Plots")
                st.caption("Download all event triangular corner plots in a combined multi-page PDF.")
                if st.session_state.get('ibspe_all_corners_pdf') is not None:
                    st.download_button(
                        label="📄 Download All Corner Plots (Multi-Page PDF)",
                        data=st.session_state.ibspe_all_corners_pdf,
                        file_name=f"{active_station}_{active_phase}_all_corner_plots.pdf",
                        mime="application/pdf",
                        key="dl_all_corners_pdf",
                        use_container_width=True
                    )
                else:
                    if st.button("📄 Generate All Corner Plots (Multi-Page PDF)", key="gen_all_corners_pdf_btn", use_container_width=True):
                        with st.spinner("Compiling multi-page PDF for all corner plots..."):
                            st.session_state.ibspe_all_corners_pdf = create_all_corner_plots_pdf(
                                event_results_dict=res.iterations[-1].event_results,
                                true_catalog=true_catalog
                            )
                            st.rerun()

        # --- TAB 5: Site Response & kappa_0 ---
        with tab_site:
            if res is None:
                st.info("Run the Full Iterative Inversion to view decoupled site response.")
            else:
                st.markdown(r"""
                **Figure 8: Decoupled Site Amplification Function $K(f)$ and Near-Surface Attenuation ($\kappa_0$)**  
                (A) Isolated site transfer function $K_j(f)$ with $16^{\rm th}-84^{\rm th}$ percentile uncertainty band and detected resonance peak.  
                (B) Comparison between Pass 0 apparent $f_c^{(0)}$ and Final recovered $f_c$ across all events.
                """)
                st.caption("Single-station K(f) is a RELATIVE station residual spectrum: with one station the "
                           "source–site trade-off cannot be removed without a reference station.")
                fig8 = plot_fig8_site_response_and_kappa(inversion_result=res, phase=active_phase)
                st.pyplot(fig8, use_container_width=True)
                download_fig_button(fig8, f"{active_station}_{active_phase}_fig8_site_response.png", "Download Figure 8", key="dl_fig8")
                plt.close(fig8)

        # --- TAB 6: Model Comparison (LOO-CV) ---
        with tab_model:
            st.markdown(r"""
            **Figure 6: Bayesian Model Comparison (PSIS-LOO Cross-Validation)**  
            Compares competing spectral models (Brune $n=2$, Boatwright, Omega-Cube $n=3$) via Expected Log Predictive Density (ELPD).
            """)
            
            if st.button("⚖️ Run Model Comparison on Selected Event", key="ibspe_run_loo_btn"):
                if not active_events:
                    st.error("No events loaded.")
                else:
                    with st.spinner("Sampling competing spectral models (Brune, Boatwright, Omega-Cube)..."):
                        ev0 = active_events[0]
                        f_ev = ev0["freqs"]
                        v_ev = ev0["spec"]
                        dist_ev = ev0.get("dist_km", 10.0)
                        
                        comp_results = {}
                        for m_type in ["brune", "boatwright", "omegacube"]:
                            cfg_m = BayesianMCMCConfig(n_walkers=24, n_steps=1200, burn_in=400, model_type=m_type)
                            res_m = run_event_mcmc(ev0["name"], f_ev, v_ev, dist_ev, config=cfg_m, physics_params=physics_dict)
                            comp_results[m_type.capitalize()] = res_m
                            
                        loo_df = compute_loo_cv(comp_results)
                        st.session_state.ibspe_loo_df = loo_df
                        st.session_state.ibspe_comp_results = comp_results
                        st.success("Model comparison complete.")
                        
            if "ibspe_loo_df" in st.session_state and st.session_state.ibspe_loo_df is not None:
                loo_df = st.session_state.ibspe_loo_df
                st.dataframe(loo_df, use_container_width=True)
                fig6 = plot_fig6_model_comparison(loo_df, title=f"Model Comparison — {active_station} ({active_phase})")
                st.pyplot(fig6, use_container_width=True)
                download_fig_button(fig6, f"{active_station}_{active_phase}_fig6_model_comparison.png", "Download Figure 6", key="dl_fig6")
                plt.close(fig6)

        # --- TAB 7: Synthetic Coverage Validation ---
        with tab_cov:
            if true_catalog is None or res is None:
                st.info("Synthetic coverage validation is available when running in 'Synthetic Benchmark Demo' mode after full inversion.")
            else:
                st.markdown(r"""
                **Figure 7: Bayesian Posterior Coverage & Calibration Validation**  
                Verifies empirical coverage against nominal credible intervals ($50\%, 68\%, 90\%, 95\%$) using known ground truth parameters.
                """)
                true_list = [true_catalog[k] for k in res.iterations[-1].event_results.keys() if k in true_catalog]
                post_list = [res.iterations[-1].event_results[k] for k in res.iterations[-1].event_results.keys() if k in true_catalog]
                
                cov_df = compute_coverage_statistics(true_list, post_list)
                st.dataframe(cov_df, use_container_width=True)
                
                fig7 = plot_fig7_coverage_validation(cov_df)
                st.pyplot(fig7, use_container_width=True)
                download_fig_button(fig7, "fig7_coverage_validation.png", "Download Figure 7", key="dl_fig7")
                plt.close(fig7)

        # --- TAB 8: Export Suite ---
        with tab_exp:
            st.markdown("### 💾 Export & Reproducibility Suite")
            st.markdown(r"""
            Export complete results, figures in vector format (PDF/SVG), 
            and generate a standalone Python script to reproduce this exact inversion without Streamlit.
            """)
            if res is not None:
                script_code = export_reproducible_script(inversion_result=res)
                st.download_button(
                    label="📜 Download Standalone Reproducible Script (.py)",
                    data=script_code,
                    file_name=f"run_ibspe_{active_station}_{active_phase}.py",
                    mime="text/x-python",
                    key="dl_ibspe_script"
                )
                with st.expander("👁️ View Standalone Script Code", expanded=False):
                    st.code(script_code, language="python")
                    
                st.download_button(
                    label="📊 Download Inversion Summary Table (.csv)",
                    data=export_results_to_csv(res),
                    file_name=f"{active_station}_{active_phase}_ibspe_summary.csv",
                    mime="text/csv",
                    key="dl_ibspe_csv_tab"
                )

                _render_bulk_save(res, p0, active_events, active_station, active_phase, true_catalog)
            else:
                st.info("Run the inversion to generate exportable artifacts.")
    else:
        st.info("👈 Select your parameters and click **'▶️ 1. Run Pass 0 (Biased Baseline)'** or **'🔄 2. Run Full Iterative Inversion'** to begin.")


def _render_bulk_save(res, p0, active_events, active_station, active_phase, true_catalog):
    """'Save all results' block of the Export Suite.  Draws nothing heavy until clicked."""
    from .bulk_export import planned_files, save_all_results, zip_folder

    st.divider()
    st.markdown("#### 📦 Save all results of this station")
    st.caption("Writes every table and figure of this inversion, the same set as the manual "
               "export, directly into the station's folder: CSV tables, PNG (300 dpi) and "
               "PDF figures, the two multi-page PDFs, the reproducible script and a manifest. "
               "Nothing is computed until you press the button.")
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if "ibspe_bulk_base_dir" not in st.session_state:
        st.session_state["ibspe_bulk_base_dir"] = os.path.join(_root, "Waveform", "Projects", "source_params")
    base = st.text_input("Project folder (a sub-folder is made for each station)",
                         key="ibspe_bulk_base_dir",
                         help="For Ridgecrest, for example, use Waveform/Projects/source_params_Ridgecrest "
                              "so the two regions stay apart. The folder is remembered for the "
                              "rest of the session.")
    target = os.path.join(base, str(active_station))
    existing = sorted(f for f in os.listdir(target)) if os.path.isdir(target) else []
    c1, c2 = st.columns([2, 1])
    c1.markdown(f"Destination: `{target}`")
    keep = c2.checkbox("Keep files already there", value=False, key="ibspe_bulk_keep",
                       help="Off: files of the same name are replaced (use after re-running the "
                            "inversion). On: only missing files are written.")
    if existing:
        st.caption(f"The folder already holds {len(existing)} file(s).")
    # Items drawn on the Results tab (waveform stack, individual spectra). The
    # Source Parameters page registers a builder for them; nothing is drawn here.
    builder = st.session_state.get("ibspe_bulk_extras_builder")
    e1, e2 = st.columns(2)
    inc_stack = e1.checkbox(f"Include the {active_phase}-waveform stack (all pages, PDF)", value=True,
                            key="ibspe_bulk_inc_stack", disabled=builder is None,
                            help="Raw vs processed traces with the extraction window, every trace. "
                                 "The slowest item: about 1–2 s per page of 20 traces.")
    inc_spec = e2.checkbox(f"Include the individual {active_phase}-spectra (PDF) and overlay", value=True,
                           key="ibspe_bulk_inc_spec", disabled=builder is None)
    extras = builder(active_phase, active_station, inc_stack, inc_spec) if builder is not None else []
    if builder is None:
        st.caption("Waveform stack and individual spectra are available when this tab is opened "
                   "from the Source Parameters page.")
    plan = planned_files(active_station, active_phase, extras)
    with st.expander(f"Files that will be written ({len(plan)})"):
        st.write(", ".join(plan))
    if st.button(f"💾 Save all results for {active_station} ({active_phase})", type="primary",
                 key="ibspe_bulk_go", use_container_width=True):
        bar = st.progress(0.0, text="starting ...")
        fits_key = f"ibspe_all_fits_pdf_{active_station}_{active_phase}_final"
        out = save_all_results(
            res, p0, active_events, active_station, active_phase, target,
            qf=st.session_state.get("ibspe_qf"), true_catalog=true_catalog,
            cached_fits_pdf=st.session_state.get(fits_key),
            cached_corners_pdf=st.session_state.get("ibspe_all_corners_pdf"),
            overwrite=not keep, extras=extras,
            progress=lambda f, m: bar.progress(f, text=f"writing {m}"))
        # keep the PDFs for the per-tab download buttons, so they need not be drawn again
        if out.get("fits_pdf") is not None:
            st.session_state[fits_key] = out["fits_pdf"]
        if out.get("corners_pdf") is not None:
            st.session_state["ibspe_all_corners_pdf"] = out["corners_pdf"]
        st.session_state["ibspe_bulk_last"] = {k: out[k] for k in ("folder", "written", "skipped", "seconds")}
        st.session_state["ibspe_bulk_last"]["station"] = active_station
    last = st.session_state.get("ibspe_bulk_last")
    if last and last.get("station") == active_station:
        st.success(f"{len(last['written'])} file(s) written to `{last['folder']}` in {last['seconds']} s.")
        if last["skipped"]:
            with st.expander(f"{len(last['skipped'])} item(s) not written, and why"):
                st.dataframe(pd.DataFrame(last["skipped"], columns=["file", "reason"]),
                             use_container_width=True, hide_index=True)
        if st.button("Prepare a ZIP of this station's folder", key="ibspe_bulk_zipbtn"):
            st.session_state["ibspe_bulk_zip"] = (active_station, zip_folder(last["folder"]))
        z = st.session_state.get("ibspe_bulk_zip")
        if z and z[0] == active_station:
            st.download_button(f"⬇️ Download {active_station}.zip", z[1], f"{active_station}_source_params.zip",
                               "application/zip", key="ibspe_bulk_zipdl")


def _render_kappa_distance(stations_df, events_df):
    """t* of every station against its median distance (Anderson & Hough, 1984)."""
    st.markdown("#### κ against distance across stations (Anderson & Hough, 1984)")
    st.caption(
        "Each station's apparent t* at its median recording distance. The line "
        "t* = κ0 + R/(Qβ) gives the network-average κ0 (intercept) and a regional, "
        "frequency-independent Q (slope). A station's departure from the line, added to the "
        "intercept, is its own site κ0 = t* − R/(Qβ): this gives every station a site κ0, "
        "including stations whose own distance range was too narrow to resolve Q (station "
        "model), which keep only a whole-path t* in their own table. Stations that resolved "
        "their own Q (distance model) are drawn as squares, and their own κ0 is shown "
        "beside the derived one as a check.")
    c1, c2 = st.columns(2)
    beta = c1.number_input("β for the path term (km/s)", 2.5, 4.5, 3.5, 0.05, key="ms_kd_beta",
                           help="The same shear velocity used in the station runs.")
    use_lbl = c2.radio("Stations used for the line", ["all", "station model only",
                                                      "distance model only"],
                       horizontal=True, key="ms_kd_use")
    use = {"all": "all", "station model only": "station",
           "distance model only": "distance"}[use_lbl]
    kd = kappa_distance(stations_df, events_df if not events_df.empty else None,
                        beta_kms=float(beta), use=use)
    if kd.get("status") != "ok":
        st.info(f"Too few stations ({kd.get('n', 0)}) or distances for a line.")
        return
    m = st.columns(4)
    m[0].metric("Regional κ0", f"{kd['kappa0_ms']:.1f} ms",
                f"16–84 %: {kd['kappa0_16_ms']:.1f}–{kd['kappa0_84_ms']:.1f}",
                delta_color="off")
    m[1].metric("Regional Q", (f"≥ {kd['Q_16']:.0f}" if kd["Q_lower_bound"] else f"{kd['Q']:.0f}"),
                None if kd["Q_lower_bound"] else f"16–84 %: {kd['Q_16']:.0f}–{kd['Q_84']:.0f}",
                delta_color="off")
    m[2].metric("Correlation r", f"{kd['r']:.2f}", f"p = {kd['p_value']:.2g}", delta_color="off")
    m[3].metric("Scatter about the line", f"{kd['residual_sd_ms']:.1f} ms")
    if kd["p_value"] > 0.05:
        st.warning("The slope is not significant (p > 0.05): the distance range of the stations "
                   "used does not constrain Q. Quote Q as a bound and κ0 as the mean t*.")
    figKD = plot_kappa_distance(kd)
    st.pyplot(figKD, use_container_width=True)
    download_fig_button(figKD, "kappa_distance.png", "Download κ–distance figure", key="ms_dl_kd")
    plt.close(figKD)
    tab = kd["table"]
    with st.expander("Site κ0 per station (table)"):
        st.dataframe(tab, use_container_width=True)
    st.download_button("Download site κ0 table (CSV)", tab.to_csv(index=False),
                       "kappa_distance_site_kappa0.csv", "text/csv", key="ms_dl_kdcsv")


def _render_multistation_importer():
    """Assemble the station and event CSVs of a whole campaign and compare the stations."""
    st.markdown(
        "**How to use this comparison**\n\n"
        "1. Run IB-SPE for one station with all the earthquakes that station recorded.\n"
        "2. Save the results with **💾 Export Suite → 📦 Save all results of this station**. "
        "This writes `<STATION>_station.csv` and `<STATION>_events.csv` into the station's folder.\n"
        "3. Repeat steps 1 and 2 for each station.\n"
        "4. Upload the `_station.csv` and `_events.csv` files of all stations here.\n\n"
        "The between-station results need at least two stations that recorded the same "
        "earthquakes; κ against distance needs at least four stations at three or more "
        "different distances.")
    st.caption("A column named `path_family` or `region` added to a station file groups the "
               "stations in the figures.")
    files = st.file_uploader("Station / event CSV files", type=["csv"], accept_multiple_files=True,
                             key="ibspe_ms_files")
    if not files:
        return
    frames = []
    for f in files:
        try:
            frames.append((f.name, pd.read_csv(f)))
        except Exception as exc:
            st.error(f"{f.name}: {exc}")
    stations_df, events_df, unknown = classify_tables(frames)
    if unknown:
        st.warning("Not recognised as station or event tables: " + ", ".join(unknown))
    c1, c2 = st.columns(2)
    c1.metric("Stations", 0 if stations_df.empty else len(stations_df))
    c2.metric("Event records", 0 if events_df.empty else len(events_df))

    if not stations_df.empty:
        st.markdown("#### Station table")
        st.dataframe(stations_df, use_container_width=True)
        st.download_button("Download combined station table (CSV)", stations_df.to_csv(index=False),
                           "ibspe_all_stations.csv", "text/csv", key="ms_dl_st")
        if "Q_median" in stations_df:
            figQ = plot_q_by_station(stations_df)
            st.pyplot(figQ, use_container_width=True)
            download_fig_button(figQ, "Q_per_station.png", "Download Q figure", key="ms_dl_q")
            plt.close(figQ)
        if "kappa0_median_ms" in stations_df:
            figK = plot_kappa_by_station(stations_df)
            st.pyplot(figK, use_container_width=True)
            download_fig_button(figK, "kappa0_per_station.png", "Download κ₀ figure", key="ms_dl_k")
            plt.close(figK)

    if not stations_df.empty and "kappa0_median_ms" in stations_df:
        _render_kappa_distance(stations_df, events_df)

    if events_df.empty:
        st.info("Add the per-event CSVs to compare the same earthquake across stations.")
        return
    # One value per earthquake with an uncertainty that includes the scatter
    # between stations (random effects; modules/source_params/event_combination.py)
    from modules.source_params.event_combination import station_records_from_ibspe_events
    from modules.source_params.event_combination_ui import render_event_table
    render_event_table(station_records_from_ibspe_events(events_df), key="ibspe_evcomb",
                       source_label="ibspe")
    res = compare_stations(events_df)
    if res.get("status") != "ok":
        st.warning("No earthquake is present at two or more stations yet, so the comparison is empty.")
        return
    st.markdown("#### Between-station consistency")
    m1, m2, m3 = st.columns(3)
    m1.metric("Shared events", res["n_events"])
    m2.metric("fc scatter between stations", f"{res['fc_scatter_ln_median']:.2f} ln-units")
    m3.metric("Mw scatter between stations", f"{res['Mw_scatter_median']:.2f}")
    if res.get("verdict"):
        (st.warning if res["verdict"].startswith("MOMENT") else st.info)(res["verdict"])
    figC = plot_station_consistency(res)
    st.pyplot(figC, use_container_width=True)
    download_fig_button(figC, "between_station_consistency.png", "Download consistency figure",
                        key="ms_dl_cons")
    plt.close(figC)
    figO = plot_station_offsets(res)
    st.pyplot(figO, use_container_width=True)
    download_fig_button(figO, "station_offsets.png", "Download offsets figure", key="ms_dl_off")
    plt.close(figO)
    with st.expander("Per-event table across stations"):
        st.dataframe(res["events"], use_container_width=True)
    d1, d2 = st.columns(2)
    d1.download_button("Download per-event comparison (CSV)", res["events"].to_csv(index=False),
                       "ibspe_between_station_events.csv", "text/csv", key="ms_dl_ev")
    d2.download_button("Download station offsets (CSV)", res["offsets"].to_csv(index=False),
                       "ibspe_station_offsets.csv", "text/csv", key="ms_dl_offcsv")
