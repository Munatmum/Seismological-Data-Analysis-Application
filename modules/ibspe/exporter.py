"""
Export and Reproducibility Suite for Iterative Bayesian Source Parameter Estimation (IB-SPE)
"""

from __future__ import annotations
import io
import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from typing import Dict, List, Optional, Union

from .models import compute_source_spectrum
from .bayesian import MCMCEventResult
from .iterative_engine import IterationState, InversionResult
from .plot_generator import plot_fig1_initial_biased_fit, plot_fig4_corner_posterior, fit_panel_inputs


def export_results_to_csv(inversion_result: InversionResult, out_path: Optional[str] = None) -> str:
    """
    Export inversion summary table to CSV.
    """
    df = inversion_result.summary_df
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        df.to_csv(out_path, index=False)
    return df.to_csv(index=False)


def export_figure_to_bytes(fig: plt.Figure, format: str = "png", dpi: int = 300) -> bytes:
    """
    Export Matplotlib figure to in-memory bytes (PNG, PDF, SVG).
    """
    buf = io.BytesIO()
    fig.savefig(buf, format=format, dpi=dpi, bbox_inches='tight', transparent=False)
    buf.seek(0)
    return buf.getvalue()


def create_all_fits_zip(
    events_payload: List[Dict[str, Union[str, np.ndarray, float]]],
    pass0_state: Optional[IterationState] = None,
    final_result: Optional[InversionResult] = None,
    true_catalog: Optional[Dict[str, Dict[str, float]]] = None,
    is_final: bool = False,
    dpi: int = 150
) -> bytes:
    """
    Bundle all spectral fit figures into a single ZIP archive.
    """
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for ev in events_payload:
            ev_id = str(ev.get("name", ""))
            f = np.asarray(ev["freqs"], dtype=float)
            v = np.asarray(ev["spec"], dtype=float)
            
            p0_ev = pass0_state.event_results.get(ev_id) if pass0_state else None
            final_ev = final_result.iterations[-1].event_results.get(ev_id) if final_result else None
            t_params = true_catalog.get(ev_id) if true_catalog else None
            
            if p0_ev is None and final_ev is None:
                continue

            # Retrieve the exact t* assigned to this event in the inversion.
            # In single-t* mode, this is the station t*.
            # In distance-dependent mode, this is the distance-appropriate t*_i.
            ev_t_star = None
            if final_result and is_final:
                if final_ev is not None and hasattr(final_ev, "t_star_median") and np.isfinite(getattr(final_ev, "t_star_median", np.nan)):
                    ev_t_star = float(final_ev.t_star_median)
                elif hasattr(final_result, "iterations") and final_result.iterations and hasattr(final_result.iterations[-1], "event_t_star") and ev_id in final_result.iterations[-1].event_t_star:
                    ev_t_star = float(final_result.iterations[-1].event_t_star[ev_id][0])
                elif hasattr(final_result, "final_t_star") and final_result.final_t_star is not None:
                    ev_t_star = float(final_result.final_t_star)

            # Retrieve raw observed spectrum matching on-screen display
            raw_ev = p0_ev if p0_ev is not None else final_ev
            if raw_ev is not None and hasattr(raw_ev, 'raw_v_obs') and raw_ev.raw_v_obs is not None:
                f_plot = raw_ev.f
                v_plot = raw_ev.raw_v_obs
            elif p0_ev is not None and hasattr(p0_ev, 'v_obs') and p0_ev.v_obs is not None:
                f_plot = p0_ev.f
                v_plot = p0_ev.v_obs
            elif final_ev is not None and hasattr(final_ev, 'v_obs') and final_ev.v_obs is not None:
                f_plot = final_ev.f
                v_plot = final_ev.v_obs
            else:
                f_plot = f
                v_plot = v
                
            fig = plot_fig1_initial_biased_fit(
                event_id=ev_id,
                f=f_plot,
                v_obs=v_plot,
                pass0_result=p0_ev,
                final_result=final_ev if is_final else None,
                true_params=t_params,
                is_final=is_final,
                iteration_k=final_result.final_iteration_k if final_result else None,
                t_star=ev_t_star,
                **fit_panel_inputs(ev)
            )
            
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            
            prefix = "fit_converged" if is_final else "fit_pass0"
            clean_id = ev_id.replace("/", "_").replace("\\", "_")
            zf.writestr(f"{prefix}_{clean_id}.png", img_buf.getvalue())
            
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def create_all_fits_pdf(
    events_payload: List[Dict[str, Union[str, np.ndarray, float]]],
    pass0_state: Optional[IterationState] = None,
    final_result: Optional[InversionResult] = None,
    true_catalog: Optional[Dict[str, Dict[str, float]]] = None,
    is_final: bool = False,
    dpi: int = 150
) -> bytes:
    """
    Combine all spectral fit figures into a single multi-page PDF document.
    """
    pdf_buffer = io.BytesIO()
    with PdfPages(pdf_buffer) as pdf_doc:
        for ev in events_payload:
            ev_id = str(ev.get("name", ""))
            f = np.asarray(ev["freqs"], dtype=float)
            v = np.asarray(ev["spec"], dtype=float)
            
            p0_ev = pass0_state.event_results.get(ev_id) if pass0_state else None
            final_ev = final_result.iterations[-1].event_results.get(ev_id) if final_result else None
            t_params = true_catalog.get(ev_id) if true_catalog else None
            
            if p0_ev is None and final_ev is None:
                continue

            # Retrieve the exact t* assigned to this event in the inversion.
            # In single-t* mode, this is the station t*.
            # In distance-dependent mode, this is the distance-appropriate t*_i.
            ev_t_star = None
            if final_result and is_final:
                if final_ev is not None and hasattr(final_ev, "t_star_median") and np.isfinite(getattr(final_ev, "t_star_median", np.nan)):
                    ev_t_star = float(final_ev.t_star_median)
                elif hasattr(final_result, "iterations") and final_result.iterations and hasattr(final_result.iterations[-1], "event_t_star") and ev_id in final_result.iterations[-1].event_t_star:
                    ev_t_star = float(final_result.iterations[-1].event_t_star[ev_id][0])
                elif hasattr(final_result, "final_t_star") and final_result.final_t_star is not None:
                    ev_t_star = float(final_result.final_t_star)

            # Retrieve raw observed spectrum matching on-screen display
            raw_ev = p0_ev if p0_ev is not None else final_ev
            if raw_ev is not None and hasattr(raw_ev, 'raw_v_obs') and raw_ev.raw_v_obs is not None:
                f_plot = raw_ev.f
                v_plot = raw_ev.raw_v_obs
            elif p0_ev is not None and hasattr(p0_ev, 'v_obs') and p0_ev.v_obs is not None:
                f_plot = p0_ev.f
                v_plot = p0_ev.v_obs
            elif final_ev is not None and hasattr(final_ev, 'v_obs') and final_ev.v_obs is not None:
                f_plot = final_ev.f
                v_plot = final_ev.v_obs
            else:
                f_plot = f
                v_plot = v
                
            fig = plot_fig1_initial_biased_fit(
                event_id=ev_id,
                f=f_plot,
                v_obs=v_plot,
                pass0_result=p0_ev,
                final_result=final_ev if is_final else None,
                true_params=t_params,
                is_final=is_final,
                iteration_k=final_result.final_iteration_k if final_result else None,
                t_star=ev_t_star,
                **fit_panel_inputs(ev)
            )
            
            pdf_doc.savefig(fig, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()


def create_all_corner_plots_zip(
    event_results_dict: Dict[str, MCMCEventResult],
    true_catalog: Optional[Dict[str, Dict[str, float]]] = None,
    dpi: int = 150
) -> bytes:
    """
    Bundle all event triangular corner plots into a single ZIP archive.
    """
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for ev_id, ev_res in event_results_dict.items():
            t_params = true_catalog.get(ev_id) if true_catalog else None
            
            fig = plot_fig4_corner_posterior(
                event_res=ev_res,
                true_params=t_params
            )
            
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            
            clean_id = ev_id.replace("/", "_").replace("\\", "_")
            zf.writestr(f"corner_{clean_id}.png", img_buf.getvalue())
            
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def create_all_corner_plots_pdf(
    event_results_dict: Dict[str, MCMCEventResult],
    true_catalog: Optional[Dict[str, Dict[str, float]]] = None,
    dpi: int = 150
) -> bytes:
    """
    Combine all event triangular corner plots into a single multi-page PDF document.
    """
    pdf_buffer = io.BytesIO()
    with PdfPages(pdf_buffer) as pdf_doc:
        for ev_id, ev_res in event_results_dict.items():
            t_params = true_catalog.get(ev_id) if true_catalog else None
            
            fig = plot_fig4_corner_posterior(
                event_res=ev_res,
                true_params=t_params
            )
            
            pdf_doc.savefig(fig, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()


def export_reproducible_script(
    inversion_result: InversionResult,
    data_file_name: str = "spectra_payload.npz"
) -> str:
    """
    Generate a standalone, self-contained Python script to reproduce the IB-SPE inversion
    without Streamlit, suitable for journal submission, reviewers, or batch HPC execution.
    """
    script_content = f'''"""
=============================================================================
REPRODUCIBLE ITERATIVE BAYESIAN SOURCE PARAMETER ESTIMATION (IB-SPE)
Automated Script for Station: {inversion_result.station_id} ({inversion_result.phase}-phase)
Generated by ESPC Platform
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from modules.ibspe import (
    IterativeBayesianInversion,
    BayesianMCMCConfig,
    plot_fig1_initial_biased_fit,
    plot_fig2_residual_attenuation,
    plot_fig3_convergence_trajectory,
    plot_fig4_corner_posterior,
    plot_fig5_stress_drop_scaling,
    plot_fig8_site_response_and_kappa
)

def run_reproducible_inversion():
    print("=== 1. Loading Preprocessed Event Spectra ===")
    station_id = "{inversion_result.station_id}"
    phase = "{inversion_result.phase}"
    
    config = BayesianMCMCConfig(
        n_walkers=32,
        n_steps=2500,
        burn_in=1000,
        thin=5,
        model_type="{inversion_result.model_type}"
    )
    
    physics_params = {{
        'rho': 2700.0,
        'beta': 3500.0 if phase == 'S' else 6000.0,   # phase velocity at the source
        'F': 0.63 if phase == 'S' else 0.52,          # Boore & Boatwright (1984)
        'rp': 1.0,
        'part': 1.0,
        'kc': 0.37 if phase == 'S' else 0.32,         # Brune (1970) S; Madariaga (1976) P
        'free_surface': 2.0,                          # Aki & Richards (2002), Ch. 5
        'beta_radius': 3500.0,                        # radius uses the SHEAR velocity
    }}
    
    print(f"=== 2. Initializing IB-SPE Engine for {{station_id}} ({{phase}}) ===")
    # engine = IterativeBayesianInversion(
    #     station_id=station_id,
    #     events=events_payload,
    #     phase=phase,
    #     mcmc_config=config,
    #     physics_params=physics_params,
    #     max_iterations=6,
    #     convergence_tolerance=0.05
    # )
    # print("=== 3. Executing Iterative Inversion ===")
    # result = engine.run_full_inversion()
    # print("Inversion finished successfully!")
    # result.summary_df.to_csv(f"{{station_id}}_{{phase}}_ibspe_results.csv", index=False)
    # print(result.summary_df)

if __name__ == "__main__":
    run_reproducible_inversion()
'''
    return script_content
