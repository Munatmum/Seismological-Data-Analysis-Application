"""
================================================================================
 modules.focmec  --  Focal mechanism determination
================================================================================

First-motion and amplitude-ratio focal mechanisms with their uncertainty,
built on :mod:`modules.mechanism` and on the hypocentres, picks and velocity
models the Earthquake Location module produces.

``observations``  polarity and amplitude-ratio data types, and the readers that
                  build them from picks and from SAC headers
``amplitude``     measuring P, SV and SH from three-component records and
                  correcting them into radiation-coefficient ratios
``search``        the ensemble grid search: uniform-in-orientation sampling, a
                  probabilistic polarity likelihood, posterior-weighted
                  averaging, HASH-style quality
``stress``        Michael's stress inversion from a set of mechanisms, with a
                  bootstrap and Vavrycuk's fault-plane selection
``plots``         focal spheres, ensembles, amplitude-ratio fit, stress axes
``export``        QuakeML, FOCMEC, HASH, CSV and a methods paragraph
``ui``            the Streamlit page

Nothing outside ``ui`` imports Streamlit, so the whole method can be scripted
over a catalogue::

    from modules.focmec import solve_focal_mechanism, SearchConfig
    from modules.mechanism import takeoff_ensemble

    ens = takeoff_ensemble(origin, stations, model, n_models=20)
    solution = solve_focal_mechanism(observations, ens, SearchConfig())
    print(solution.plane1, solution.quality)
"""

from .observations import (
    AmplitudeRatio, ObservationSet, PolarityObservation, attach_geometry,
    parse_polarity, polarities_from_picks, polarities_from_sac, quality_weight,
)
from .amplitude import (
    AmplitudeConfig, AmplitudeMeasurement, measure_amplitude_ratios,
    measure_component_amplitudes, rotate_to_zrt,
)
from .search import (
    FocalMechanismSolution, GridResult, SearchConfig, grid_search,
    mechanism_average, orientation_grid, solve_focal_mechanism,
)
from .stress import (
    StressConfig, StressResult, fault_instability, invert_stress,
    stress_inversion,
)
from . import export, plots

__version__ = "1.0.0"

__all__ = [
    "PolarityObservation", "AmplitudeRatio", "ObservationSet",
    "polarities_from_picks", "polarities_from_sac", "attach_geometry",
    "parse_polarity", "quality_weight",
    "AmplitudeConfig", "AmplitudeMeasurement", "measure_amplitude_ratios",
    "measure_component_amplitudes", "rotate_to_zrt",
    "SearchConfig", "FocalMechanismSolution", "GridResult",
    "orientation_grid", "grid_search", "mechanism_average",
    "solve_focal_mechanism",
    "StressConfig", "StressResult", "stress_inversion", "invert_stress",
    "fault_instability",
    "plots", "export", "__version__",
]
