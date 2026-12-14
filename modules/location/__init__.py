"""
================================================================================
 modules.location  --  Earthquake location for research-grade seismology
================================================================================

A complete, self-contained location system:

``velocity``    layered velocity models, densities, TauP model construction
``geodesy``     vectorised local and geodetic distance/azimuth
``traveltime``  exact 1-D ray theory, TauP and 3-D eikonal travel times with
                analytic partial derivatives and per-layer time partitions
``datamodel``   Station, Pick, Origin, Magnitude, Event -- typed and serialisable
``locator``     oct-tree probabilistic location (EDT / Gaussian) plus damped
                Levenberg-Marquardt refinement, confidence ellipsoids, quality
``mcmc``        Bayesian hypocentre inversion with velocity-model uncertainty
``magnitude``   spectral Mw, ML, mb, Md with station corrections
``project``     directory-backed projects, waveform and metadata ingestion
``export``      QuakeML, NonLinLoc, HYPO71, CSV and a generated methods paragraph
``plots``       interactive and publication figures
``picker``      waveform display and interactive phase picking
``ui``          the Streamlit page

Typical scripted use::

    from modules.location import (
        model_from_dict, Layered1DEngine, LocatorConfig, locate_event,
        MagnitudeConfig, compute_magnitudes,
    )

    model  = model_from_dict(velocity_dict)
    engine = Layered1DEngine(model)
    origin = locate_event(picks, stations, engine, LocatorConfig())
    mags   = compute_magnitudes(stream, inventory, origin, picks, stations,
                                engine, MagnitudeConfig())
"""

from .velocity import (
    LayeredVelocityModel, brocher_density, model_from_dict, model_to_dict,
)
from .geodesy import FlatEarth, azimuthal_gap, geodetic_distance_az
from .traveltime import (
    Arrivals, EikonalGridEngine, Layered1DEngine, LocalTTTable, TauPEngine,
    TravelTimeEngine, build_engine, canonical_phase,
)
from .datamodel import (
    Event, Magnitude, Origin, Pick, Station, StationResidual,
    WEIGHT_TO_SIGMA, sigma_from_weight,
)
from .locator import (
    LocationProblem, LocatorConfig, chi2_quantile, covariance_to_ellipsoid,
    geiger_refine, hypoinverse_quality, locate_event, octtree_locate,
)
from .mcmc import BayesianLocator, MCMCConfig, effective_sample_size, gelman_rubin
from .magnitude import (
    MagnitudeConfig, brune_spectrum, compute_magnitudes, fit_source_spectrum,
    geometrical_spreading,
)
from .project import (
    LocationProject, load_metadata, load_waveforms, safe_merge_stream,
    stations_from_inventory, stations_from_stream, stations_from_table,
)
from . import compare, export, picker, plots
from .compare import (
    SWEEP_COMBINATIONS, engine_sweep, pick_best, sweep_rows, sweep_spread,
)

__version__ = "2.0.0"

__all__ = [
    "LayeredVelocityModel", "model_from_dict", "model_to_dict", "brocher_density",
    "FlatEarth", "geodetic_distance_az", "azimuthal_gap",
    "TravelTimeEngine", "Layered1DEngine", "TauPEngine", "EikonalGridEngine",
    "LocalTTTable", "Arrivals", "build_engine", "canonical_phase",
    "Station", "Pick", "Origin", "Magnitude", "Event", "StationResidual",
    "WEIGHT_TO_SIGMA", "sigma_from_weight",
    "LocatorConfig", "LocationProblem", "locate_event", "octtree_locate",
    "geiger_refine", "covariance_to_ellipsoid", "hypoinverse_quality",
    "chi2_quantile",
    "MCMCConfig", "BayesianLocator", "gelman_rubin", "effective_sample_size",
    "MagnitudeConfig", "compute_magnitudes", "fit_source_spectrum",
    "brune_spectrum", "geometrical_spreading",
    "LocationProject", "load_waveforms", "load_metadata", "safe_merge_stream",
    "stations_from_inventory", "stations_from_stream", "stations_from_table",
    "export", "plots", "picker", "compare",
    "engine_sweep", "sweep_rows", "sweep_spread", "pick_best", "SWEEP_COMBINATIONS",
    "__version__",
]
