"""
Iterative Bayesian Source Parameter Estimation (IB-SPE) Package
"""

from .models import (
    brune_velocity_spectrum,
    boatwright_velocity_spectrum,
    omegacube_velocity_spectrum,
    compute_source_physics,
    compute_source_spectrum
)
from .bayesian import (
    BayesianMCMCConfig,
    MCMCEventResult,
    run_event_mcmc,
    log_likelihood_spectral,
    log_prior_spectral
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
from .distance_diagnostics import fc_distance_diagnostic_single, source_plausibility
from .q_invariance import estimate_q_fc_invariance
from .band_attenuation import estimate_q_frequency_dependence, plot_q_frequency_dependence
from .summary_tables import station_summary_row, events_with_station_terms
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

__all__ = [
    "brune_velocity_spectrum",
    "boatwright_velocity_spectrum",
    "omegacube_velocity_spectrum",
    "compute_source_physics",
    "compute_source_spectrum",
    "BayesianMCMCConfig",
    "MCMCEventResult",
    "run_event_mcmc",
    "log_likelihood_spectral",
    "log_prior_spectral",
    "IterativeBayesianInversion",
    "IterationState",
    "InversionResult",
    "compute_mcmc_diagnostics",
    "compute_loo_cv",
    "compute_coverage_statistics",
    "apply_spectral_plot_style",
    "plot_fig1_initial_biased_fit",
    "plot_fig2_residual_attenuation",
    "plot_fig2a_ratio_overlay",
    "plot_fig2b_q_diagnostic",
    "plot_fig2c_stacked_residual_slope",
    "plot_fig2d_tstar_posterior",
    "plot_fig3_convergence_trajectory",
    "plot_fig4_corner_posterior",
    "plot_fig5_stress_drop_scaling",
    "plot_fig6_model_comparison",
    "plot_fig7_coverage_validation",
    "plot_fig8_site_response_and_kappa",
    "plot_fc_residual_vs_distance",
    "plot_tstar_vs_distance",
    "fc_distance_diagnostic_single",
    "source_plausibility",
    "estimate_q_fc_invariance",
    "estimate_q_frequency_dependence",
    "plot_q_frequency_dependence",
    "station_summary_row",
    "events_with_station_terms",
    "SyntheticCatalogGenerator",
    "generate_synthetic_benchmark",
    "export_results_to_csv",
    "export_figure_to_bytes",
    "export_reproducible_script",
    "create_all_fits_zip",
    "create_all_fits_pdf",
    "create_all_corner_plots_zip",
    "create_all_corner_plots_pdf"
]
