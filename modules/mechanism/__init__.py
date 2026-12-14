"""
================================================================================
 modules.mechanism  --  Shared source-mechanism core
================================================================================

The physics and geometry that the Focal Mechanism and Moment Tensor modules
have in common.  Nothing in this package imports Streamlit, so every function
here can be driven from a notebook, a script over a whole catalogue, or a test.

``tensor``      moment-tensor algebra: strike/dip/rake to tensor and back in
                both the NED and the GCMT frames, nodal planes, principal axes,
                the isotropic / double-couple / CLVD decomposition, the lune and
                Hudson source-type coordinates, and the Kagan angle
``radiation``   far-field P, SV and SH radiation of a general moment tensor,
                and the exact free-surface response for a receiver at the top
                of a half-space
``geometry``    ray geometry from the application's travel-time engines --
                take-off angles, incidence angles, geometrical spreading -- and
                the velocity/hypocentre ensembles that quantify how uncertain
                those take-off angles are
``beachball``   equal-area and stereographic focal-sphere projections, nodal
                plane traces, and the Plotly and Matplotlib figures

Typical scripted use::

    from modules.mechanism import MomentTensor, compute_ray_geometry
    mt = MomentTensor.from_sdr(210, 55, -80, m0=1.2e15)
    print(mt.decomposition.dc_percent, mt.planes[1])
"""

from .tensor import (
    Decomposition, MomentTensor, NodalPlane, PrincipalAxis,
    aux_plane, decompose, hudson_tk, kagan_angle, kagan_angle_mt,
    lune_coordinates, lune_to_eigenvalues, m0_from_mw, matrix_from_voigt,
    mt_from_sdr, mt_from_sdr_explicit, mw_from_m0, ned_to_use, nodal_planes,
    normalise_strike_dip_rake, principal_axes, sdr_from_slip_normal,
    slip_and_normal, tape_tape_to_mt, use_to_ned, vector_to_azimuth_plunge,
    azimuth_plunge_to_vector, voigt_from_matrix,
)
from .radiation import (
    FreeSurface, free_surface_psv, free_surface_sh, incidence_from_takeoff,
    radiation_amplitudes, radiation_dc_explicit, radiation_mt, ray_triad,
)
from .geometry import (
    GeometrySet, RayGeometry, compute_ray_geometry, perturbed_models,
    sample_hypocentres, takeoff_ensemble,
)
from . import beachball

__version__ = "1.0.0"

__all__ = [
    "MomentTensor", "NodalPlane", "PrincipalAxis", "Decomposition",
    "mt_from_sdr", "mt_from_sdr_explicit", "slip_and_normal",
    "sdr_from_slip_normal", "nodal_planes", "aux_plane", "principal_axes",
    "normalise_strike_dip_rake", "ned_to_use", "use_to_ned",
    "voigt_from_matrix", "matrix_from_voigt", "decompose",
    "lune_coordinates", "lune_to_eigenvalues", "tape_tape_to_mt", "hudson_tk",
    "kagan_angle", "kagan_angle_mt", "mw_from_m0", "m0_from_mw",
    "vector_to_azimuth_plunge", "azimuth_plunge_to_vector",
    "ray_triad", "radiation_mt", "radiation_dc_explicit",
    "radiation_amplitudes", "free_surface_psv", "free_surface_sh",
    "FreeSurface", "incidence_from_takeoff",
    "RayGeometry", "GeometrySet", "compute_ray_geometry", "takeoff_ensemble",
    "perturbed_models", "sample_hypocentres",
    "beachball", "__version__",
]
