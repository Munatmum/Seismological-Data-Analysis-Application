"""
================================================================================
 export.py  --  Getting a moment tensor out of the application
================================================================================

QuakeML with a proper ``MomentTensor`` element in the GCMT (Up, South, East)
frame, the tables an analyst actually re-uses, and a methods paragraph that
states the things a reviewer will ask for and software normally omits: the
velocity model the Green's functions were computed in, the band, the window,
the depth search, and what the non-double-couple component survived.
"""

from __future__ import annotations

import csv
import io
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from modules.mechanism.tensor import ned_to_use

__all__ = [
    "solution_to_dict", "station_table_csv", "depth_curve_csv",
    "synthetics_csv", "to_quakeml", "methods_paragraph",
]


# ==========================================================================
def solution_to_dict(solution, event_id: str = "", origin=None,
                     bootstrap: Optional[Dict[str, Any]] = None,
                     jackknife: Optional[Dict[str, Any]] = None,
                     scan=None) -> Dict[str, Any]:
    d = solution.to_dict()
    d["event_id"] = event_id
    if origin is not None:
        d["origin"] = {
            "latitude": float(getattr(origin, "latitude", float("nan"))),
            "longitude": float(getattr(origin, "longitude", float("nan"))),
            "depth_km": float(getattr(origin, "depth_km", float("nan"))),
            "time": str(getattr(origin, "time", "")),
        }
    if scan is not None:
        z, vr = scan.curve()
        d["depth_curve"] = {"depth_km": [float(x) for x in z],
                            "variance_reduction": [float(x) for x in vr]}
    if bootstrap is not None:
        d["bootstrap"] = {k: v for k, v in bootstrap.items()
                          if k not in ("base",)}
    if jackknife is not None:
        d["jackknife"] = {k: v for k, v in jackknife.items() if k != "base"}
    return d


def station_table_csv(solution) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["station", "variance_reduction_percent", "time_shift_s",
                "correlation_N", "correlation_E", "correlation_Z"])
    for sta in sorted(solution.station_vr):
        row = [sta, f"{solution.station_vr[sta]:.2f}",
               f"{solution.time_shifts_s.get(sta, float('nan')):.3f}"]
        for c in ("N", "E", "Z"):
            v = solution.correlation.get(f"{sta}.{c}", float("nan"))
            row.append("" if not np.isfinite(v) else f"{v:.4f}")
        w.writerow(row)
    return buf.getvalue()


def depth_curve_csv(scan) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["depth_km", "variance_reduction_percent", "Mw", "strike",
                "dip", "rake", "dc_percent", "clvd_percent", "iso_percent"])
    for s in scan.solutions:
        p = s.moment_tensor.planes[0]
        dec = s.moment_tensor.decomposition
        w.writerow([f"{s.depth_km:.2f}", f"{s.variance_reduction:.2f}",
                    f"{s.mw:.3f}", f"{p.strike:.1f}", f"{p.dip:.1f}",
                    f"{p.rake:.1f}", f"{dec.dc_percent:.1f}",
                    f"{dec.clvd_percent:.1f}", f"{dec.iso_percent:.1f}"])
    return buf.getvalue()


def synthetics_csv(solution) -> str:
    """Observed and synthetic traces in long format, one row per sample.

    Columns: station, component, time after the origin (s), observed,
    synthetic.  Long format because the stations no longer share one window:
    each has its own start and length, so a wide table with one column pair
    per channel would be ragged.
    """
    keys = sorted(solution.observed)
    if not keys:
        return ""
    windows = (getattr(solution, "diagnostics", None) or {}).get("windows", {})
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["station", "component", "time_s", "observed", "synthetic"])
    for k in keys:
        sta, comp = (k.rsplit(".", 1) + [""])[:2]
        obs = solution.observed[k]
        syn = solution.synthetics.get(k, [])
        n = min(len(obs), len(syn))
        win = windows.get(sta)
        if win and n:
            t0, step = float(win[0]), (float(win[1]) - float(win[0])) / max(len(obs), 1)
        else:
            t0, step = 0.0, 1.0
        for i in range(n):
            w.writerow([sta, comp, f"{t0 + i * step:.3f}",
                        f"{obs[i]:.6e}", f"{syn[i]:.6e}"])
    return buf.getvalue()


# ==========================================================================
def to_quakeml(solution, event_id: str = "", origin=None, agency: str = "",
               bootstrap: Optional[Dict[str, Any]] = None) -> bytes:
    """A QuakeML document with the moment tensor and its decomposition."""
    from obspy import UTCDateTime
    from obspy.core.event import (
        Axis, Catalog, Comment, CreationInfo, DataUsed, Event, FocalMechanism,
        Magnitude, MomentTensor as QMomentTensor, NodalPlane, NodalPlanes,
        Origin as QOrigin, PrincipalAxes, ResourceIdentifier, SourceTimeFunction,
        Tensor,
    )

    ev = Event(resource_id=ResourceIdentifier(
        id=f"smi:local/event/{event_id or 'unknown'}"))
    ev.creation_info = CreationInfo(agency_id=agency or None,
                                    author="modules.mtinv",
                                    creation_time=UTCDateTime())
    if origin is not None:
        qo = QOrigin(latitude=float(origin.latitude),
                     longitude=float(origin.longitude),
                     depth=float(solution.depth_km) * 1000.0,
                     depth_type="from moment tensor inversion")
        if getattr(origin, "time", None) is not None:
            qo.time = UTCDateTime(str(origin.time))
        ev.origins.append(qo)
        ev.preferred_origin_id = qo.resource_id

    mt = solution.moment_tensor
    dec = mt.decomposition
    p1, p2 = mt.planes
    U = ned_to_use(mt.m)

    fm = FocalMechanism()
    fm.nodal_planes = NodalPlanes(
        nodal_plane_1=NodalPlane(strike=float(p1.strike), dip=float(p1.dip),
                                 rake=float(p1.rake)),
        nodal_plane_2=NodalPlane(strike=float(p2.strike), dip=float(p2.dip),
                                 rake=float(p2.rake)), preferred_plane=1)
    ax = mt.axes
    fm.principal_axes = PrincipalAxes(
        t_axis=Axis(azimuth=float(ax["T"].azimuth), plunge=float(ax["T"].plunge),
                    length=float(ax["T"].value)),
        p_axis=Axis(azimuth=float(ax["P"].azimuth), plunge=float(ax["P"].plunge),
                    length=float(ax["P"].value)),
        n_axis=Axis(azimuth=float(ax["N"].azimuth), plunge=float(ax["N"].plunge),
                    length=float(ax["N"].value)))
    fm.method_id = ResourceIdentifier(
        id=f"smi:local/method/mtinv-{solution.constraint}-waveform")
    fm.evaluation_mode = "manual"
    fm.creation_info = CreationInfo(agency_id=agency or None, author="modules.mtinv")

    qmt = QMomentTensor(
        scalar_moment=float(mt.m0),
        tensor=Tensor(m_rr=float(U[0, 0]), m_tt=float(U[1, 1]),
                      m_pp=float(U[2, 2]), m_rt=float(U[0, 1]),
                      m_rp=float(U[0, 2]), m_tp=float(U[1, 2])),
        variance_reduction=float(solution.variance_reduction),
        double_couple=float(max(dec.dc_percent, 0.0) / 100.0),
        clvd=float(abs(dec.clvd_percent) / 100.0),
        iso=float(abs(dec.iso_percent) / 100.0),
        inversion_type=("general" if solution.constraint == "full"
                        else "zero trace" if solution.constraint == "deviatoric"
                        else "double couple"))
    qmt.data_used = [DataUsed(wave_type="combined",
                              station_count=int(solution.n_stations),
                              component_count=int(len(solution.observed)),
                              shortest_period=float(
                                  1.0 / max(solution.config.get(
                                      "bandpass_hz", [0.02, 0.1])[1], 1e-6)))]
    fm.moment_tensor = qmt
    ev.focal_mechanisms.append(fm)
    ev.preferred_focal_mechanism_id = fm.resource_id

    if getattr(solution, "magnitude_valid", True):
        mag = Magnitude(mag=float(mt.mw), magnitude_type="Mw",
                        station_count=int(solution.n_stations),
                        evaluation_mode="manual")
        ev.magnitudes.append(mag)
        ev.preferred_magnitude_id = mag.resource_id

    lines = [
        f"Waveform moment tensor, {solution.constraint} inversion, "
        f"variance reduction {solution.variance_reduction:.1f} % over "
        f"{solution.n_stations} stations.",
        f"Depth {solution.depth_km:.1f} km. DC {dec.dc_percent:.0f} %, "
        f"CLVD {dec.clvd_percent:+.0f} %, ISO {dec.iso_percent:+.0f} %; "
        f"lune (gamma, delta) = ({dec.lune_gamma:+.1f}, {dec.lune_delta:+.1f}) deg.",
    ]
    if bootstrap:
        lines.append(
            f"Bootstrap over stations (n = {bootstrap.get('n', 0)}): CLVD "
            f"{bootstrap['clvd_percent']['mean']:+.0f} +- "
            f"{bootstrap['clvd_percent']['std']:.0f} %, ISO "
            f"{bootstrap['iso_percent']['mean']:+.0f} +- "
            f"{bootstrap['iso_percent']['std']:.0f} %, mechanism scatter "
            f"{bootstrap['kagan']['std']:.0f} deg (Kagan). "
            + ("A non-double-couple component IS required by the data."
               if bootstrap.get("clvd_significant") or bootstrap.get("iso_significant")
               else "No non-double-couple component is required by the data."))
    for w in solution.warnings:
        lines.append("Warning: " + w)
    fm.comments = [Comment(text=t) for t in lines]

    cat = Catalog(events=[ev])
    buf = io.BytesIO()
    cat.write(buf, format="QUAKEML")
    return buf.getvalue()


# ==========================================================================
def methods_paragraph(solution, velocity_model_name: str = "",
                      greens_config: Optional[Dict[str, Any]] = None,
                      scan=None, bootstrap: Optional[Dict[str, Any]] = None,
                      jackknife: Optional[Dict[str, Any]] = None) -> str:
    """A methods paragraph with the numbers a reviewer will want."""
    cfg = solution.config or {}
    g = greens_config or {}
    band = cfg.get("bandpass_hz", [0.02, 0.10])
    dec = solution.moment_tensor.decomposition
    p1, p2 = solution.moment_tensor.planes
    parts: List[str] = []

    parts.append(
        f"The moment tensor was obtained by least-squares inversion of "
        f"three-component displacement waveforms against Green's functions "
        f"computed for a layered half-space by discrete wavenumber "
        f"integration (Bouchon, 1981) with Kennett's reflection-matrix "
        f"recursion, in the "
        + (f"{velocity_model_name} " if velocity_model_name else "")
        + f"velocity model used to locate the event. ")

    if g:
        parts.append(
            f"The wavenumber sum used a spatial periodicity of "
            f"{float(g.get('length_km', 0)):.0f} km with "
            f"{int(g.get('n_k', 0))} wavenumbers, a complex frequency with an "
            f"imaginary part of {float(g.get('damping', 2.0)):.1f}/T to move "
            f"the Rayleigh pole off the integration path, and synthetics "
            f"sampled at {1.0 / float(g.get('dt', 0.2)):.1f} Hz. ")

    parts.append(
        f"Data and synthetics were band-pass filtered identically between "
        f"{band[0]:g} and {band[1]:g} Hz with a zero-phase Butterworth filter "
        + (f"and compared, at each station, from {float(cfg.get('window_pre_s', 10)):.0f} s "
           f"before distance/{float(cfg.get('window_vmax_kms', 8)):g} km/s to "
           f"{float(cfg.get('window_post_s', 60)):.0f} s after distance/"
           f"{float(cfg.get('window_vmin_kms', 2.6)):g} km/s, so that the window "
           f"holds the body and surface waves at every distance. "
           if cfg.get("window_mode") == "station" else
           f"and compared over a {float(cfg.get('window_s', 120)):.0f} s window "
           f"beginning {float(cfg.get('window_start_s', 0)):.0f} s after the "
           f"origin time. ")
        + f"One time shift per station, bounded by "
        f"{float(cfg.get('max_shift_s', 8)):.0f} s, was determined by cross-"
        f"correlation and iterated with the inversion; the shifts are "
        f"reported because they measure the velocity model, not the source. ")

    label = {"full": "a full (six-component) ", "deviatoric": "a deviatoric ",
             "dc": "a pure double-couple "}.get(solution.constraint, "")
    parts.append(
        f"The inversion was run for {label}source. ")

    if scan is not None:
        z, vr = scan.curve()
        parts.append(
            f"The source depth was determined by repeating the inversion at "
            f"{len(z)} depths between {min(z):.0f} and {max(z):.0f} km; the "
            f"variance reduction peaks at {solution.depth_km:.0f} km "
            + (f"and varies by {np.max(vr) - np.min(vr):.0f} percentage points "
               f"over the range, so the depth is resolved. "
               if float(np.max(vr) - np.min(vr)) > 5.0 else
               f"but varies by only {np.max(vr) - np.min(vr):.0f} percentage "
               f"points over the range, so the depth is NOT resolved and "
               f"should be quoted as a range. "))

    parts.append(
        (f"The preferred solution has Mw {solution.mw:.2f} "
         f"(M0 = {solution.moment_tensor.m0:.2e} N m), nodal planes "
         if getattr(solution, "magnitude_valid", True) else
         "The data were not corrected for the instrument response, so no moment "
         "or magnitude is given; the preferred solution has nodal planes ") +
        f"{p1.strike:.0f}/{p1.dip:.0f}/{p1.rake:.0f} and "
        f"{p2.strike:.0f}/{p2.dip:.0f}/{p2.rake:.0f}, and fits "
        f"{solution.n_stations} stations with a variance reduction of "
        f"{solution.variance_reduction:.0f} per cent. ")

    parts.append(
        f"Its decomposition (Jost and Herrmann, 1989; Vavrycuk, 2015) is "
        f"{dec.dc_percent:.0f} per cent double couple, "
        f"{dec.clvd_percent:+.0f} per cent CLVD and "
        f"{dec.iso_percent:+.0f} per cent isotropic, which places it at "
        f"(gamma, delta) = ({dec.lune_gamma:+.1f}, {dec.lune_delta:+.1f}) "
        f"degrees on the source-type lune of Tape and Tape (2012). ")

    if bootstrap:
        parts.append(
            f"A bootstrap over stations ({bootstrap['n']} resamples) gives a "
            f"mechanism scatter of {bootstrap['kagan']['std']:.0f} degrees "
            f"(Kagan angle), Mw {bootstrap['mw']['mean']:.2f} +- "
            f"{bootstrap['mw']['std']:.2f}, and a CLVD of "
            f"{bootstrap['clvd_percent']['mean']:+.0f} +- "
            f"{bootstrap['clvd_percent']['std']:.0f} per cent with a 5-95 "
            f"percentile range of {bootstrap['clvd_percent']['p5']:+.0f} to "
            f"{bootstrap['clvd_percent']['p95']:+.0f} per cent, so the "
            + ("non-double-couple component is required by the data. "
               if bootstrap.get("clvd_significant") or bootstrap.get("iso_significant")
               else "non-double-couple component is not required by the data "
                    "and should not be interpreted. "))

    if jackknife and jackknife.get("worst"):
        w = jackknife["worst"]
        parts.append(
            f"In a leave-one-station-out test the most influential station is "
            f"{w['dropped']}, whose removal rotates the mechanism by "
            f"{w['kagan_deg']:.0f} degrees. ")

    for warn in solution.warnings:
        parts.append(" " + warn)

    return "".join(parts)
