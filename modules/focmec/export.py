"""
================================================================================
 export.py  --  Getting a focal mechanism out of the application
================================================================================

QuakeML for exchange and for the event database, the two text formats the
first-motion community actually reads (FOCMEC and HASH), CSV tables for a
spreadsheet or a plotting script, and a methods paragraph that states what was
done with which numbers -- because the single most common defect in a
published focal mechanism is a methods section that does not say which
velocity model produced the take-off angles.

The QuakeML writer produces a ``FocalMechanism`` element carrying the two
nodal planes, the principal axes, the station-polarity list, the misfit,
the station distribution ratio and the azimuthal gap, and -- when the solution
has been scaled to a moment -- a ``MomentTensor`` element in the GCMT
(Up, South, East) frame that QuakeML requires.
"""

from __future__ import annotations

import csv
import io
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from modules.mechanism.tensor import MomentTensor, ned_to_use

__all__ = [
    "solution_to_dict", "station_table_csv", "ensemble_csv",
    "to_focmec_input", "to_hash_input", "to_quakeml", "methods_paragraph",
    "stress_to_csv",
]


# ==========================================================================
def solution_to_dict(solution, event_id: str = "",
                     origin: Any = None) -> Dict[str, Any]:
    """The whole solution as plain JSON-safe data, for the project file."""
    d = solution.to_dict()
    d["event_id"] = event_id
    if origin is not None:
        d["origin"] = {
            "latitude": float(getattr(origin, "latitude", float("nan"))),
            "longitude": float(getattr(origin, "longitude", float("nan"))),
            "depth_km": float(getattr(origin, "depth_km", float("nan"))),
            "time": str(getattr(origin, "time", "")),
        }
    return d


def station_table_csv(solution) -> str:
    """Per-observation fit, in the order the page shows it."""
    buf = io.StringIO()
    cols = ["station", "kind", "phase", "azimuth_deg", "takeoff_deg",
            "distance_km", "branch", "observed", "predicted", "radiation",
            "weight", "agrees", "head_wave"]
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore",
                       lineterminator="\n")
    w.writeheader()
    for row in solution.station_table:
        out = dict(row)
        for k in ("azimuth_deg", "takeoff_deg", "distance_km", "radiation",
                  "weight"):
            v = out.get(k)
            if isinstance(v, float):
                out[k] = "" if not np.isfinite(v) else f"{v:.4f}"
        if isinstance(out.get("observed"), float):
            out["observed"] = f"{out['observed']:.4f}"
        if isinstance(out.get("predicted"), float):
            out["predicted"] = f"{out['predicted']:.4f}"
        w.writerow(out)
    return buf.getvalue()


def ensemble_csv(solution) -> str:
    """The acceptable solutions and their posterior weights.

    Worth exporting: it is the uncertainty itself, and a reader who wants to
    propagate it into a stress inversion or a slip-tendency calculation needs
    the samples, not a summary statistic.
    """
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["strike", "dip", "rake", "weight"])
    wt = list(getattr(solution, "ensemble_weight", []) or [])
    for i, m in enumerate(solution.ensemble):
        ww = wt[i] if i < len(wt) else 1.0 / max(len(solution.ensemble), 1)
        w.writerow([f"{m[0]:.2f}", f"{m[1]:.2f}", f"{m[2]:.2f}", f"{ww:.6e}"])
    return buf.getvalue()


def stress_to_csv(result) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["quantity", "azimuth_deg", "plunge_deg", "value"])
    for name, ax in (("S1", result.s1), ("S2", result.s2), ("S3", result.s3)):
        w.writerow([name, f"{ax[0]:.1f}", f"{ax[1]:.1f}", ""])
    w.writerow(["shape_ratio_R", "", "", f"{result.shape_ratio:.4f}"])
    w.writerow(["R_95_low", "", "", f"{result.R_confidence[0]:.4f}"])
    w.writerow(["R_95_high", "", "", f"{result.R_confidence[1]:.4f}"])
    w.writerow(["S1_95_cone_deg", "", "", f"{result.confidence_s1_deg:.2f}"])
    w.writerow(["S3_95_cone_deg", "", "", f"{result.confidence_s3_deg:.2f}"])
    w.writerow(["mean_misfit_deg", "", "", f"{result.misfit_mean_deg:.2f}"])
    w.writerow(["regime", "", "", result.regime])
    w.writerow(["A_phi", "", "", f"{result.aphi:.3f}"])
    w.writerow(["n_mechanisms", "", "", str(result.n_mechanisms)])
    return buf.getvalue()


# ==========================================================================
def to_focmec_input(observations, event_id: str = "") -> str:
    """Input file in Snoke's FOCMEC format.

    One line per observation::

        STA  azimuth  takeoff  code  [log10 ratio]

    with ``code`` ``C``/``D`` for a compressional/dilatational P first motion
    and ``V``/``H``/``L`` for an SV/SH/S-to-P logarithmic amplitude ratio.
    Writing this out means a solution obtained here can be checked against the
    reference implementation, which is worth doing at least once per study.
    """
    lines = [f"Focal mechanism observations for {event_id or 'event'}"]
    for p in observations.usable_polarities():
        code = "C" if p.polarity > 0 else "D"
        lines.append(f"{p.station:<8s}{p.azimuth_deg:8.2f}{p.takeoff_deg:8.2f}  {code}")
    for r in observations.usable_ratios():
        kind = str(r.kind).upper().replace(" ", "")
        code = {"SH/P": "H", "SV/P": "V", "S/P": "L", "SH/SV": "R"}.get(kind, "L")
        lines.append(f"{r.station:<8s}{r.azimuth_deg:8.2f}{r.takeoff_deg:8.2f}  "
                     f"{code}{r.value:9.3f}")
    return "\n".join(lines) + "\n"


def to_hash_input(observations, event_id: str = "", origin=None) -> str:
    """Polarity list in the HASH ``.phase`` style, plus a header line.

    Not byte-identical to HASH's fixed-format Fortran reader -- that format is
    tied to one agency's catalogue layout -- but it carries the same fields in
    the same order, which is what a reader needs in order to re-run the
    solution elsewhere.
    """
    out = []
    if origin is not None:
        out.append(f"# {event_id}  {getattr(origin, 'time', '')}  "
                   f"{origin.latitude:.4f} {origin.longitude:.4f} "
                   f"{origin.depth_km:.2f}")
    out.append("# station network polarity azimuth takeoff distance_km weight")
    for p in observations.usable_polarities():
        out.append(f"{p.station:<6s} {p.network or '--':<3s} "
                   f"{'U' if p.polarity > 0 else 'D'} "
                   f"{p.azimuth_deg:7.2f} {p.takeoff_deg:7.2f} "
                   f"{p.distance_km:8.2f} {p.weight:5.2f}")
    return "\n".join(out) + "\n"


# ==========================================================================
def to_quakeml(solution, event_id: str = "", origin=None, magnitude=None,
               observations=None, agency: str = "",
               moment_nm: Optional[float] = None) -> bytes:
    """A QuakeML document containing the focal mechanism.

    ObsPy is used to build and serialise the event so that the result is
    schema-valid and round-trips; the function raises if ObsPy is missing
    rather than emitting hand-written XML that only looks like QuakeML.
    """
    from obspy import UTCDateTime
    from obspy.core.event import (
        Axis, Catalog, Comment, CreationInfo, Event, FocalMechanism,
        MomentTensor as QMomentTensor, NodalPlane, NodalPlanes, Origin as QOrigin,
        PrincipalAxes, ResourceIdentifier, Tensor,
    )

    ev = Event(resource_id=ResourceIdentifier(id=f"smi:local/event/{event_id or 'unknown'}"))
    ev.creation_info = CreationInfo(agency_id=agency or None,
                                    author="modules.focmec",
                                    creation_time=UTCDateTime())

    if origin is not None:
        qo = QOrigin(latitude=float(origin.latitude),
                     longitude=float(origin.longitude),
                     depth=float(origin.depth_km) * 1000.0)
        if getattr(origin, "time", None) is not None:
            qo.time = UTCDateTime(str(origin.time))
        ev.origins.append(qo)
        ev.preferred_origin_id = qo.resource_id

    fm = FocalMechanism()
    p1, p2 = solution.plane1, solution.plane2
    fm.nodal_planes = NodalPlanes(
        nodal_plane_1=NodalPlane(strike=float(p1.strike), dip=float(p1.dip),
                                 rake=float(p1.rake)),
        nodal_plane_2=NodalPlane(strike=float(p2.strike), dip=float(p2.dip),
                                 rake=float(p2.rake)),
        preferred_plane=1)

    ax = solution.moment_tensor.axes
    fm.principal_axes = PrincipalAxes(
        t_axis=Axis(azimuth=float(ax["T"].azimuth), plunge=float(ax["T"].plunge),
                    length=float(ax["T"].value)),
        p_axis=Axis(azimuth=float(ax["P"].azimuth), plunge=float(ax["P"].plunge),
                    length=float(ax["P"].value)),
        n_axis=Axis(azimuth=float(ax["N"].azimuth), plunge=float(ax["N"].plunge),
                    length=float(ax["N"].value)))

    fm.station_polarity_count = int(solution.n_polarities)
    if np.isfinite(solution.misfit_polarity):
        fm.misfit = float(solution.misfit_polarity)
    if np.isfinite(solution.stdr):
        fm.station_distribution_ratio = float(solution.stdr)
    fm.evaluation_mode = "manual"
    fm.method_id = ResourceIdentifier(
        id="smi:local/method/focmec-ensemble-gridsearch")
    fm.creation_info = CreationInfo(agency_id=agency or None,
                                    author="modules.focmec")

    if moment_nm and np.isfinite(moment_nm) and moment_nm > 0:
        M = ned_to_use(solution.moment_tensor.scaled_to_m0(float(moment_nm)).m)
        mt = QMomentTensor(
            scalar_moment=float(moment_nm),
            tensor=Tensor(m_rr=float(M[0, 0]), m_tt=float(M[1, 1]),
                          m_pp=float(M[2, 2]), m_rt=float(M[0, 1]),
                          m_rp=float(M[0, 2]), m_tp=float(M[1, 2])),
            double_couple=1.0, clvd=0.0, iso=0.0,
            variance_reduction=None)
        fm.moment_tensor = mt

    lines = [
        f"Focal mechanism from first-motion polarities"
        f"{' and S/P amplitude ratios' if solution.n_ratios else ''}, "
        f"ensemble grid search (Hardebeck & Shearer 2002, 2003).",
        f"Quality {solution.quality}: {solution.quality_reason}.",
        f"Fault-plane RMS uncertainty {solution.rms_plane1_deg:.0f} / "
        f"{solution.rms_plane2_deg:.0f} deg; "
        f"{100 * solution.probability_within_30deg:.0f} % of the posterior "
        f"within 30 deg.",
    ]
    for w in solution.warnings:
        lines.append("Warning: " + w)
    fm.comments = [Comment(text=t) for t in lines]

    ev.focal_mechanisms.append(fm)
    ev.preferred_focal_mechanism_id = fm.resource_id

    cat = Catalog(events=[ev])
    buf = io.BytesIO()
    cat.write(buf, format="QUAKEML")
    return buf.getvalue()


# ==========================================================================
def methods_paragraph(solution, observations=None, geometry=None,
                      velocity_model_name: str = "", engine_name: str = "",
                      amplitude_config=None) -> str:
    """A paragraph that can be pasted into a methods section, with numbers.

    Deliberately explicit about the things reviewers ask for and software
    usually omits: which velocity model produced the take-off angles, how many
    perturbed models were used, what the polarity error model was, and what
    the amplitude ratios were corrected for.
    """
    cfg = solution.config or {}
    n_ens = int(solution.diagnostics.get("n_ensemble", cfg.get("n_ensemble", 1)))
    parts: List[str] = []

    parts.append(
        f"The focal mechanism was determined by a grid search over "
        f"{cfg.get('d_strike_deg', 5):g}-degree increments in strike and rake "
        f"and an equal-solid-angle sampling of dip"
        + (f", refined on a {cfg.get('refine_step_deg', 1):g}-degree local grid"
           if cfg.get("refine") else "") + ". ")

    parts.append(
        f"Take-off angles and azimuths were computed with "
        f"{engine_name or 'the layered ray-theory engine'}"
        + (f" in the {velocity_model_name} velocity model" if velocity_model_name else "")
        + f". To carry the take-off-angle uncertainty into the solution, the "
        f"search was repeated over an ensemble of {n_ens} realisations in which "
        f"the layer velocities were perturbed by "
        f"{100 * float(cfg.get('vp_sigma', 0.05)):.0f} per cent "
        f"(1 sigma), the Vp/Vs ratio by "
        f"{100 * float(cfg.get('vpvs_sigma', 0.02)):.0f} per cent, the "
        f"interface depths by {float(cfg.get('interface_sigma_km', 1.5)):.1f} km, "
        f"and the hypocentre was drawn from the location posterior covariance "
        f"(Hardebeck and Shearer, 2002). ")

    if str(cfg.get("polarity_model", "probabilistic")).startswith("prob"):
        parts.append(
            f"Each polarity was weighted by the probabilistic model of Walsh, "
            f"Arnold and Townend (2009), in which the likelihood of an "
            f"observed first motion follows the error function of the "
            f"predicted P radiation coefficient with a scale of "
            f"{float(cfg.get('polarity_sigma', 0.15)):.2f} (in units of the "
            f"radiation coefficient of a unit double couple), so that "
            f"observations close to a nodal plane are correctly treated as "
            f"uninformative rather than as binding constraints. ")
    else:
        parts.append(
            f"Solutions were accepted within a misfit tolerance of "
            f"{float(cfg.get('polarity_tolerance', 0.05)):.2f} of the minimum, "
            f"following the HASH convention. ")

    if solution.n_ratios:
        band = getattr(amplitude_config, "bandpass_hz", None)
        parts.append(
            f"{solution.n_ratios} S/P amplitude ratios were included. "
            f"Amplitudes were measured as the peak of the band-pass filtered "
            + (f"({band[0]:g}-{band[1]:g} Hz) " if band else "")
            + f"record -- P on the vertical, SV on the radial and SH on the "
            f"transverse component after rotation -- and corrected for the "
            f"free-surface response computed at the station's own velocities, "
            f"for the exact one-dimensional ray-tube geometrical spreading, "
            f"and for the source-side velocity and density, so that the "
            f"observed quantity is the ratio of radiation coefficients "
            f"(Hardebeck and Shearer, 2003). Refracted arrivals were excluded "
            f"from the amplitude ratios. ")

    parts.append(
        f"The preferred mechanism is the posterior-weighted average of the "
        f"acceptable solutions over the whole ensemble, strike "
        f"{solution.plane1.strike:.0f} degrees, dip {solution.plane1.dip:.0f} "
        f"degrees, rake {solution.plane1.rake:.0f} degrees (auxiliary plane "
        f"{solution.plane2.strike:.0f}/{solution.plane2.dip:.0f}/"
        f"{solution.plane2.rake:.0f}). ")

    parts.append(
        f"It fits {solution.n_polarities - int(solution.n_polarity_misfits)} of "
        f"{solution.n_polarities} polarities"
        + (f" and {solution.n_ratios} amplitude ratios to "
           f"{solution.misfit_ratio:.2f} log units" if solution.n_ratios else "")
        + f". The RMS angular uncertainty of the two nodal planes is "
        f"{solution.rms_plane1_deg:.0f} and {solution.rms_plane2_deg:.0f} "
        f"degrees, the station distribution ratio is {solution.stdr:.2f}, the "
        f"azimuthal gap is {solution.azimuthal_gap_deg:.0f} degrees, and "
        f"{100 * solution.probability_within_30deg:.0f} per cent of the "
        f"posterior lies within 30 degrees (Kagan angle) of the preferred "
        f"mechanism, giving quality {solution.quality}.")

    if solution.secondary:
        s = solution.secondary
        parts.append(
            f" A second, distinct family of acceptable solutions exists near "
            f"{s[0]:.0f}/{s[1]:.0f}/{s[2]:.0f}; the data do not discriminate "
            f"between the two and both should be considered.")

    return "".join(parts)
