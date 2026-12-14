"""
Source Parameters Module
"""
from . import spectral
from .spectral import (
    MOTION_CONFIG,
    get_motion_config,
    brune_displacement_spectrum,
    brune_velocity_spectrum,
    brune_acceleration_spectrum,
    brune_spectrum,
    hann_taper,
    one_sided_amp_spectrum,
    convert_spectrum_domain,
    snr_and_mask,
    apply_spectral_plot_style
)

__all__ = [
    "spectral",
    "MOTION_CONFIG",
    "get_motion_config",
    "brune_displacement_spectrum",
    "brune_velocity_spectrum",
    "brune_acceleration_spectrum",
    "brune_spectrum",
    "hann_taper",
    "one_sided_amp_spectrum",
    "convert_spectrum_domain",
    "snr_and_mask",
    "apply_spectral_plot_style"
]

