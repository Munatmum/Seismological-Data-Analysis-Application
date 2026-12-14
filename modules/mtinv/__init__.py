"""
================================================================================
 modules.mtinv  --  Moment tensor inversion
================================================================================

Full-waveform moment tensors for local and regional earthquakes, computed in
the same velocity model the event was located in and validated, step by step,
against solutions that are known exactly.

``wholespace``  the exact closed-form Green's functions of a homogeneous whole
                space, near field and all, in two independent derivations --
                the reference every other part of the module is checked against
``propagator``  plane-wave scattering in a layered half-space: interface and
                free-surface matrices built from the boundary conditions, and
                Kennett's reflection-matrix recursions
``greens``      discrete-wavenumber Green's functions for a layered half-space,
                with an exact azimuthal reduction; reproduces ``wholespace``
                when given one layer and no free surface
``inversion``   the linear least-squares inversion (full, deviatoric or
                double couple), station alignment, depth search, jackknife and
                bootstrap
``plots``       waveform fit, depth curve, source-type lune, beachball
``export``      QuakeML, CSV and a methods paragraph
``ui``          the Streamlit page

Nothing outside ``ui`` imports Streamlit, so a whole catalogue can be
processed from a script::

    from modules.mtinv import (
        GreensConfig, InversionConfig, LayerStack, greens_spectrum,
        invert_moment_tensor,
    )

    stack = LayerStack.from_model(velocity_model)
    g = greens_spectrum(stack, 12.0, distances_km, azimuths_deg, GreensConfig())
    solution = invert_moment_tensor(g, traces, InversionConfig())
    print(solution.moment_tensor, solution.variance_reduction)
"""

from .wholespace import (
    aki_richards_double_couple, brune_moment_rate, cumulative_moment,
    green_derivatives, ricker, triangle_moment_rate, wholespace_spectrum,
    wholespace_time,
)
from .propagator import (
    LayerStack, SourceLevelResponse, free_surface_psv_operators,
    free_surface_sh_operators, interface_psv, interface_sh, plane_wave,
    reflection_below, response_above, solve_stack, traction_of,
    vertical_slowness,
)
from .greens import (
    GreensConfig, GreensResult, UNIT_SCALE, basis_tensors, greens_spectrum,
    greens_time, voigt_index,
)
from .inversion import (
    DepthScan, InversionConfig, MTSolution, TraceData, bandpass,
    bootstrap_stations, build_design, depth_scan, invert_moment_tensor,
    jackknife_stations,
)
from . import export, plots

__version__ = "1.0.0"

__all__ = [
    "wholespace_spectrum", "wholespace_time", "green_derivatives",
    "aki_richards_double_couple", "cumulative_moment",
    "triangle_moment_rate", "brune_moment_rate", "ricker",
    "LayerStack", "vertical_slowness", "plane_wave", "traction_of",
    "interface_psv", "interface_sh", "free_surface_psv_operators",
    "free_surface_sh_operators", "reflection_below", "response_above",
    "solve_stack", "SourceLevelResponse",
    "GreensConfig", "GreensResult", "greens_spectrum", "greens_time",
    "basis_tensors", "voigt_index", "UNIT_SCALE",
    "TraceData", "InversionConfig", "MTSolution", "DepthScan",
    "bandpass", "build_design", "invert_moment_tensor", "depth_scan",
    "jackknife_stations", "bootstrap_stations",
    "plots", "export", "__version__",
]
