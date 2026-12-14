"""
Batch operations: the layer the UI calls, and the only place the core modules are wired
together.

Keeping this out of the UI is what makes the workflow scriptable. Every function here
takes a project and a parameter object and returns a report; none of them import
Streamlit, touch ``session_state``, or print. A notebook, a cron job and the workspace
panels all drive the same code.

Receiver functions are stored as pickle files at the documented path
``rf/<net.sta>/<event_id>_<method>_a<gauss>.pkl``. They contain only NumPy arrays and
plain dictionaries -- no custom classes -- so a file stays readable after a refactor.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import ccp as ccp_module
from . import hk as hk_module
from .deconv import METHODS, deconvolve
from .preprocess import PreprocessParameters, prepare_record
from .provenance import (
    MODULE_VERSION,
    ProvenanceStamp,
    hash_inputs,
    register_reproducer,
)
from .qc import QCThresholds, assess_rf, assess_trace, assess_trace_population
from .rf_db import Decision, RFProject, RFRecord

__all__ = [
    "DeconvolutionParameters",
    "BatchReport",
    "write_rf_file",
    "read_rf_file",
    "process_trace",
    "run_batch",
    "load_rf_arrays",
    "update_stack_correlations",
    "compute_hk",
    "compute_ccp",
    "export_rfs",
]


@dataclass
class DeconvolutionParameters:
    """Deconvolution settings, recorded verbatim in each receiver function's provenance."""

    method: str = "iterative"
    gauss_a: float = 2.5
    tshift: float = 10.0
    component: Optional[str] = None            # None -> the rotation's daughter component
    water_level: float = 0.01
    max_iterations: int = 200
    min_improvement: float = 0.001
    time_bandwidth: float = 2.0
    n_tapers: Optional[int] = None
    damping: float = 0.01

    def as_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in (
            "method", "gauss_a", "tshift", "component", "water_level", "max_iterations",
            "min_improvement", "time_bandwidth", "n_tapers", "damping")}

    def validate(self) -> "DeconvolutionParameters":
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}; expected one of {METHODS}")
        if self.gauss_a <= 0:
            raise ValueError("gauss_a must be positive")
        if self.tshift < 0:
            raise ValueError("tshift must not be negative")
        return self

    def kwargs(self) -> Dict[str, Any]:
        return {"water_level": self.water_level, "max_iterations": self.max_iterations,
                "min_improvement": self.min_improvement,
                "time_bandwidth": self.time_bandwidth, "n_tapers": self.n_tapers,
                "damping": self.damping}


@dataclass
class BatchReport:
    """Per-trace outcome of a batch run."""

    processed: List[Dict[str, Any]] = field(default_factory=list)
    failed: List[Dict[str, Any]] = field(default_factory=list)
    qc_rejected: List[Dict[str, Any]] = field(default_factory=list)
    provenance_id: Optional[int] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def n_processed(self) -> int:
        return len(self.processed)

    def summary(self) -> str:
        return (f"{self.n_processed} receiver function(s) computed, "
                f"{len(self.qc_rejected)} auto-rejected by QC, {len(self.failed)} failed")

    def failure_reasons(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for item in self.failed:
            key = str(item.get("reason", "unknown"))[:90]
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------------------
# Receiver-function files
# ---------------------------------------------------------------------------


def write_rf_file(path: Path, rf: np.ndarray, time: np.ndarray,
                  metadata: Dict[str, Any]) -> Path:
    """Write one receiver function. Only arrays and plain dicts go in the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rf": np.asarray(rf, dtype=float),
        "time": np.asarray(time, dtype=float),
        "metadata": dict(metadata),
        "format_version": 1,
    }
    with open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=4)
    return path


def read_rf_file(path: str | Path) -> Dict[str, Any]:
    """
    Read one receiver function.

    Raises:
        FileNotFoundError / ValueError with the path in the message, so a project whose
        files have moved fails informatively instead of producing an empty gather.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"receiver-function file missing: {p}")
    with open(p, "rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict) or "rf" not in payload:
        raise ValueError(f"{p} is not a receiver-function file written by this module")
    return payload


# ---------------------------------------------------------------------------
# One trace
# ---------------------------------------------------------------------------


def process_trace(
    project: RFProject,
    trace_row: Dict[str, Any],
    preprocess_params: PreprocessParameters,
    deconv_params: DeconvolutionParameters,
    thresholds: QCThresholds,
    inventory: Any = None,
    provenance_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Preprocess, quality-check and deconvolve one catalogued trace.

    Args:
        project: the project the trace belongs to.
        trace_row: a row from :meth:`RFProject.list_traces`.
        preprocess_params: conditioning settings.
        deconv_params: deconvolution settings.
        thresholds: QC limits.
        inventory: station metadata, required when removing the response.
        provenance_id: attach this provenance row to the receiver function.

    Returns:
        A dict with ``rf_id``, the QC verdict and the fit statistics.

    Raises:
        ValueError / RuntimeError: for a trace that cannot be processed. The caller
            records the reason; nothing is written for a failed trace.
    """
    from obspy import UTCDateTime, read

    preprocess_params = preprocess_params.validate()
    deconv_params = deconv_params.validate()

    path = trace_row["path"]
    stream = read(path)

    origin_time = trace_row.get("origin_time")
    if not origin_time:
        raise ValueError("the trace has no origin time; preprocessing cannot place the "
                         "theoretical P arrival")
    distance_deg = trace_row.get("distance_deg")
    baz = trace_row.get("baz")
    if baz is None:
        raise ValueError("the trace has no back-azimuth; rotation is impossible")
    if distance_deg is None:
        rayp = trace_row.get("rayp")
        if rayp is None:
            raise ValueError("the trace has neither epicentral distance nor ray "
                             "parameter; the P arrival cannot be predicted")
        # Invert the teleseismic slowness-distance relation well enough to trim; the
        # ray parameter itself is taken from the catalogue, not from this estimate.
        distance_deg = float(np.interp(float(rayp), [0.0350, 0.0440, 0.0618, 0.0790],
                                       [95.0, 85.0, 67.0, 32.0]))

    record = prepare_record(
        stream=stream,
        origin_time=UTCDateTime(origin_time),
        distance_deg=float(distance_deg),
        depth_km=float(trace_row.get("depth_km") or 0.0),
        baz=float(baz),
        params=preprocess_params,
        inventory=inventory,
    )

    trace_flags = assess_trace(int(trace_row["id"]), record.components, record.dt,
                               record.arrival_index, parent_component=record.parent,
                               thresholds=thresholds)
    project.add_qc_flags(trace_flags)
    trace_ok = all(flag.passed for flag in trace_flags)

    parent = record.components[record.parent]
    daughter_code = deconv_params.component or record.daughter
    if daughter_code not in record.components:
        raise ValueError(f"component {daughter_code!r} is not present after rotation "
                         f"(available: {sorted(record.components)})")
    daughter = record.components[daughter_code]

    result = deconvolve(daughter, parent, record.dt, method=deconv_params.method,
                        gauss_a=deconv_params.gauss_a, tshift=deconv_params.tshift,
                        **deconv_params.kwargs())

    net_sta = f"{trace_row['network']}.{trace_row['station']}"
    rf_path = project.paths.rf_file(net_sta, str(trace_row["event_code"]),
                                    deconv_params.method, deconv_params.gauss_a)
    write_rf_file(rf_path, result.rf, result.time, {
        "net_sta": net_sta, "event_id": trace_row["event_code"],
        "baz": float(baz), "rayp": float(trace_row.get("rayp") or np.nan),
        "distance_deg": float(distance_deg),
        "method": deconv_params.method, "gauss_a": deconv_params.gauss_a,
        "component": daughter_code, "rotation": record.rotation,
        "incidence_deg": record.incidence_deg,
        "variance_reduction": result.variance_reduction,
        "rms_ratio": result.rms_ratio, "n_iterations": result.n_iterations,
        "deconv_parameters": result.parameters,
        "preprocess_parameters": preprocess_params.as_dict(),
        "notes": record.notes,
    })

    rf_id = project.add_rf(RFRecord(
        trace_id=int(trace_row["id"]), method=deconv_params.method,
        gauss_a=float(deconv_params.gauss_a), component=daughter_code,
        path=str(rf_path), dt=float(record.dt), npts=int(result.rf.size),
        t0=float(result.t0),
        water_level=deconv_params.water_level if deconv_params.method == "waterlevel" else None,
        max_iter=deconv_params.max_iterations if deconv_params.method == "iterative" else None,
        filter_low=(preprocess_params.bandpass[0] if preprocess_params.bandpass else None),
        filter_high=(preprocess_params.bandpass[1] if preprocess_params.bandpass else None),
        baz=float(baz), rayp=trace_row.get("rayp"), magnitude=trace_row.get("magnitude"),
        rms_ratio=float(result.rms_ratio),
        variance_reduction=float(result.variance_reduction),
        accepted=1, provenance_id=provenance_id,
    ))

    rf_flags = assess_rf(rf_id, result.rf, result.time,
                         variance_reduction=result.variance_reduction,
                         rms_ratio=result.rms_ratio, thresholds=thresholds)
    project.add_qc_flags(rf_flags)
    rf_ok = all(flag.passed for flag in rf_flags)

    project.set_trace_status(int(trace_row["id"]), "preprocessed")

    if not (trace_ok and rf_ok):
        reasons = "; ".join(f.detail or f.code
                            for f in [*trace_flags, *rf_flags] if not f.passed)
        project.record_decision(Decision(rf_id=rf_id, accepted=False,
                                         reason=reasons, actor="auto:qc"))
    else:
        # Re-processing (new parameters, corrected preprocessing) must not leave an RF
        # rejected by an OLD automatic verdict.  Only automatic rejections are lifted;
        # an analyst's own decision always stands.
        history = project.decision_history(rf_id)
        if history and not history[-1]["accepted"] and \
                str(history[-1]["actor"]).startswith("auto"):
            project.record_decision(Decision(rf_id=rf_id, accepted=True,
                                             reason="passes QC after re-processing",
                                             actor="auto:qc"))

    return {
        "rf_id": rf_id, "trace_id": int(trace_row["id"]), "net_sta": net_sta,
        "event_id": trace_row["event_code"], "path": str(rf_path),
        "variance_reduction": float(result.variance_reduction),
        "rms_ratio": float(result.rms_ratio),
        "n_iterations": int(result.n_iterations),
        "qc_passed": bool(trace_ok and rf_ok),
        "failed_checks": [f.code for f in [*trace_flags, *rf_flags] if not f.passed],
        "notes": record.notes,
    }


def run_batch(
    project: RFProject,
    preprocess_params: PreprocessParameters,
    deconv_params: DeconvolutionParameters,
    thresholds: Optional[QCThresholds] = None,
    network: Optional[str] = None,
    station: Optional[str] = None,
    inventory: Any = None,
    progress: Optional[Callable[[float, str], None]] = None,
) -> BatchReport:
    """
    Process every raw trace in the project (or one station's worth).

    A trace that fails is recorded with its reason and the batch continues: one bad
    record must not abandon an overnight run. Amplitude outliers are assessed across the
    station population once every trace has been measured, because an outlier is only
    definable relative to its peers.
    """
    thresholds = thresholds or QCThresholds()
    report = BatchReport()

    rows = project.list_traces(network=network, station=station)
    if not rows:
        report.warnings.append("No traces matched: import or download data first.")
        return report
    # Records the analyst excluded (event table / SNR screen) are not processed.
    excluded = [r for r in rows if r.get("status") == "excluded"]
    rows = [r for r in rows if r.get("status") != "excluded"]
    if excluded:
        report.warnings.append(f"{len(excluded)} record(s) excluded by the analyst were "
                               "skipped.")
    if not rows:
        return report

    stamp = ProvenanceStamp(
        module="modules.receiver_function.core.batch", function="run_batch",
        params={"preprocess": preprocess_params.as_dict(),
                "deconvolution": deconv_params.as_dict(),
                "qc": thresholds.as_dict()},
        input_hash=hash_inputs([r["path"] for r in rows]),
        version=MODULE_VERSION,
    )
    report.provenance_id = stamp.record(project)

    amplitudes: Dict[str, List[Tuple[int, float]]] = {}
    total = len(rows)
    with project.batch():
        for index, row in enumerate(rows, start=1):
            if index % 25 == 0:
                project.checkpoint()
            if progress:
                progress(index / total, f"{row['network']}.{row['station']} "
                                        f"{row['event_code']} ({index}/{total})")
            try:
                outcome = process_trace(project, row, preprocess_params, deconv_params,
                                        thresholds, inventory=inventory,
                                        provenance_id=report.provenance_id)
                report.processed.append(outcome)
                if not outcome["qc_passed"]:
                    report.qc_rejected.append(outcome)

                payload = read_rf_file(outcome["path"])
                key = outcome["net_sta"]
                amplitudes.setdefault(key, []).append(
                    (int(row["id"]), float(np.max(np.abs(payload["rf"])))))
            except Exception as exc:                                  # noqa: BLE001
                report.failed.append({
                    "trace_id": int(row["id"]),
                    "net_sta": f"{row['network']}.{row['station']}",
                    "event_id": row["event_code"],
                    "reason": f"{type(exc).__name__}: {exc}",
                })

    for measurements in amplitudes.values():
        if len(measurements) >= 5:
            ids = [m[0] for m in measurements]
            values = [m[1] for m in measurements]
            project.add_qc_flags(assess_trace_population(ids, values, thresholds))

    if report.n_processed == 0 and report.failed:
        report.warnings.append(
            "Nothing was processed. The grouped failure reasons name the cause; the "
            "commonest are a missing back-azimuth or origin time in the manifest, and "
            "response removal requested without an inventory.")
    return report


# ---------------------------------------------------------------------------
# Loading for analysis
# ---------------------------------------------------------------------------


def load_rf_arrays(
    project: RFProject,
    network: Optional[str] = None,
    station: Optional[str] = None,
    method: Optional[str] = None,
    gauss_a: Optional[float] = None,
    accepted_only: bool = True,
    common_time: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Load receiver functions into a matrix with a shared time axis.

    Args:
        accepted_only: use only receiver functions currently accepted.
        common_time: interpolate every trace onto the time axis of the first one. Without
            this, traces recorded at different sampling rates cannot be stacked.

    Returns:
        ``(matrix, time, rows)`` where ``matrix`` is (n_traces, n_samples) and ``rows``
        are the database rows in the same order. Files that are missing or unreadable are
        skipped and noted in each row's ``_load_error``.
    """
    rows = project.list_rfs(network=network, station=station, method=method,
                            gauss_a=gauss_a, accepted_only=accepted_only)
    loaded: List[np.ndarray] = []
    times: List[np.ndarray] = []
    kept: List[Dict[str, Any]] = []

    for row in rows:
        try:
            payload = read_rf_file(row["path"])
        except (FileNotFoundError, ValueError) as exc:
            row = dict(row)
            row["_load_error"] = str(exc)
            kept.append(row)
            continue
        loaded.append(np.asarray(payload["rf"], dtype=float))
        times.append(np.asarray(payload["time"], dtype=float))
        kept.append(dict(row))

    usable = [(d, t, r) for d, t, r in zip(loaded, times, [k for k in kept
                                                           if "_load_error" not in k])]
    if not usable:
        return np.zeros((0, 0)), np.zeros(0), kept

    reference_time = usable[0][1]
    if common_time:
        matrix = np.vstack([
            data if (t.size == reference_time.size and np.allclose(t, reference_time))
            else np.interp(reference_time, t, data, left=0.0, right=0.0)
            for data, t, _row in usable
        ])
    else:
        matrix = np.vstack([data for data, _t, _row in usable])

    return matrix, reference_time, [r for _d, _t, r in usable]


def update_stack_correlations(
    project: RFProject,
    network: Optional[str] = None,
    station: Optional[str] = None,
    method: Optional[str] = None,
    gauss_a: Optional[float] = None,
    time_window: Tuple[float, float] = (-1.0, 25.0),
) -> Dict[str, float]:
    """
    Compute each receiver function's correlation with the station stack and store it.

    The stack is formed from the ACCEPTED traces, but the correlation is computed for
    every trace including the rejected ones, so a rejection can be revisited later
    without re-running the deconvolution.

    Returns:
        ``{rf_id: correlation}``.
    """
    accepted, time, _rows = load_rf_arrays(project, network, station, method, gauss_a,
                                           accepted_only=True)
    if accepted.shape[0] == 0:
        return {}
    stack = accepted.mean(axis=0)

    everything, time_all, rows_all = load_rf_arrays(project, network, station, method,
                                                   gauss_a, accepted_only=False)
    if everything.shape[0] == 0:
        return {}
    window = (time_all >= time_window[0]) & (time_all <= time_window[1])
    reference = np.interp(time_all, time, stack)[window]

    out: Dict[str, float] = {}
    for data, row in zip(everything, rows_all):
        segment = data[window]
        denominator = float(np.linalg.norm(segment) * np.linalg.norm(reference))
        correlation = (float(np.dot(segment, reference) / denominator)
                       if denominator > 0 else 0.0)
        project.set_rf_metric(int(row["id"]), xcorr_with_stack=correlation)
        out[str(row["id"])] = correlation
    return out


# ---------------------------------------------------------------------------
# Derived results, with reproducers
# ---------------------------------------------------------------------------


def compute_hk(
    project: RFProject,
    station: str,
    params: Optional[hk_module.HKParameters] = None,
    method: Optional[str] = None,
    gauss_a: Optional[float] = None,
    network: Optional[str] = None,
    store: bool = True,
) -> Tuple[hk_module.HKResult, Optional[int]]:
    """
    H-kappa stack for one station's accepted receiver functions, stored with provenance.

    Returns:
        ``(result, result_id)``; ``result_id`` is None when ``store`` is False.

    Raises:
        ValueError: if the station has no accepted receiver functions with a ray
            parameter -- H-kappa cannot be computed without slowness.
    """
    params = params or hk_module.HKParameters()
    matrix, time, rows = load_rf_arrays(project, network=network, station=station,
                                        method=method, gauss_a=gauss_a,
                                        accepted_only=True)
    if matrix.shape[0] == 0:
        raise ValueError(f"station {station} has no accepted receiver functions")

    traces: List[hk_module.RFTrace] = []
    missing_rayp = 0
    for data, row in zip(matrix, rows):
        rayp = row.get("rayp")
        if rayp is None or not np.isfinite(float(rayp)) or float(rayp) <= 0:
            missing_rayp += 1
            continue
        traces.append(hk_module.RFTrace(data=data, time=time, rayp=float(rayp),
                                        label=str(row.get("event_code", ""))))
    if not traces:
        raise ValueError(
            f"station {station}: none of the {matrix.shape[0]} accepted receiver "
            "functions carries a ray parameter, which H-kappa stacking requires")

    result = hk_module.hk_stack(traces, params)
    if missing_rayp:
        result.warnings.append(
            f"{missing_rayp} accepted receiver function(s) were excluded for having no "
            "ray parameter.")

    result_id = None
    if store:
        stamp = ProvenanceStamp(
            module="modules.receiver_function.core.hk", function="hk_stack",
            params={**result.parameters, "station": station, "network": network,
                    "method": method, "gauss_a": gauss_a},
            input_hash=hash_inputs(matrix, [r["id"] for r in rows]),
            version=MODULE_VERSION,
        )
        provenance_id = stamp.record(project)
        station_rows = [s for s in project.list_stations() if s["station"] == station]
        result_id = project.store_result(
            kind="hk",
            payload={"H_km": result.h, "kappa": result.kappa, "vp": result.vp,
                     "H_lo": result.h_ci[0], "H_hi": result.h_ci[1],
                     "kappa_lo": result.k_ci[0], "kappa_hi": result.k_ci[1],
                     "stack_max": result.stack_max, "n_rfs": result.n_traces,
                     "warnings": result.warnings},
            params={**result.parameters, "station": station, "network": network,
                    "method": method, "gauss_a": gauss_a},
            station_id=int(station_rows[0]["id"]) if station_rows else None,
            label=station, provenance_id=provenance_id,
        )
    return result, result_id


@register_reproducer("hk")
def _reproduce_hk(project: RFProject, result: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute a stored H-kappa result from its recorded parameters."""
    stored = result.get("params", {})
    params = hk_module.HKParameters(
        h_min=float(stored.get("h_min", 20.0)), h_max=float(stored.get("h_max", 60.0)),
        h_step=float(stored.get("h_step", 0.25)),
        k_min=float(stored.get("k_min", 1.6)), k_max=float(stored.get("k_max", 2.0)),
        k_step=float(stored.get("k_step", 0.005)),
        vp=float(stored.get("vp", 6.3)),
        w1=float(stored.get("w1", 0.7)), w2=float(stored.get("w2", 0.2)),
        w3=float(stored.get("w3", 0.1)),
        n_bootstrap=int(stored.get("n_bootstrap", 300)),
        confidence=float(stored.get("confidence", 95.0)),
        random_seed=(int(stored["random_seed"])
                     if stored.get("random_seed") is not None else None),
    )
    fresh, _id = compute_hk(
        project, station=str(stored.get("station", "")), params=params,
        method=stored.get("method"), gauss_a=stored.get("gauss_a"),
        network=stored.get("network"), store=False,
    )
    return {"H_km": fresh.h, "kappa": fresh.kappa, "vp": fresh.vp,
            "H_lo": fresh.h_ci[0], "H_hi": fresh.h_ci[1],
            "kappa_lo": fresh.k_ci[0], "kappa_hi": fresh.k_ci[1],
            "stack_max": fresh.stack_max, "n_rfs": fresh.n_traces,
            "warnings": fresh.warnings}


def compute_ccp(
    project: RFProject,
    params: Optional[ccp_module.CCPParameters] = None,
    method: Optional[str] = None,
    gauss_a: Optional[float] = None,
    export_path: Optional[str] = None,
    store: bool = True,
) -> Tuple[ccp_module.CCPVolume, Optional[int], Optional[str]]:
    """
    Migrate every accepted receiver function into a CCP volume.

    Returns:
        ``(volume, result_id, export_path_written)``.

    Raises:
        ValueError: if nothing has both a station position and a ray parameter.
    """
    params = params or ccp_module.CCPParameters()
    matrix, time, rows = load_rf_arrays(project, method=method, gauss_a=gauss_a,
                                        accepted_only=True)
    if matrix.shape[0] == 0:
        raise ValueError("no accepted receiver functions to migrate")

    positions = {f"{s['network']}.{s['station']}": (s.get("latitude"), s.get("longitude"))
                 for s in project.list_stations()}

    records: List[Dict[str, Any]] = []
    for data, row in zip(matrix, rows):
        key = f"{row['network']}.{row['station']}"
        lat, lon = positions.get(key, (None, None))
        records.append({"rf": data, "time": time, "rayp": row.get("rayp"),
                        "baz": row.get("baz"), "station_lat": lat, "station_lon": lon,
                        "label": f"{key}:{row.get('event_code')}"})

    volume = ccp_module.build_ccp_volume(records, params)

    written = None
    if export_path:
        written = ccp_module.export_netcdf(volume, export_path)

    result_id = None
    if store:
        stamp = ProvenanceStamp(module="modules.receiver_function.core.ccp", function="build_ccp_volume",
                                params={**params.as_dict(), "method": method,
                                        "gauss_a": gauss_a},
                                input_hash=hash_inputs(matrix, [r["id"] for r in rows]),
                                version=MODULE_VERSION)
        provenance_id = stamp.record(project)
        result_id = project.store_result(
            kind="ccp",
            payload={"n_traces": volume.n_traces,
                     "illuminated_fraction": volume.illuminated_fraction,
                     "n_lat": int(volume.latitude.size),
                     "n_lon": int(volume.longitude.size),
                     "n_depth": int(volume.depth.size),
                     "warnings": volume.warnings},
            params={**params.as_dict(), "method": method, "gauss_a": gauss_a},
            artifact_path=written, provenance_id=provenance_id,
        )
    return volume, result_id, written


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_rfs(
    project: RFProject,
    out_dir: Optional[str] = None,
    fmt: str = "SAC",
    network: Optional[str] = None,
    station: Optional[str] = None,
    method: Optional[str] = None,
    gauss_a: Optional[float] = None,
    accepted_only: bool = True,
) -> Dict[str, Any]:
    """
    Write accepted receiver functions as SAC or miniSEED with populated headers.

    SAC headers carry the metadata a downstream user needs: ``B`` is the pre-arrival
    start time so the direct P sits at t = 0, ``BAZ``, ``GCARC`` and ``USER0`` (the ray
    parameter in s/km) travel with the trace.

    Returns:
        A report with the files written and any that could not be.
    """
    from obspy import Stream, Trace, UTCDateTime

    fmt = fmt.upper()
    if fmt not in ("SAC", "MSEED"):
        raise ValueError(f"format must be SAC or MSEED, got {fmt!r}")

    destination = Path(out_dir) if out_dir else (project.paths.exports / fmt.lower())
    destination.mkdir(parents=True, exist_ok=True)

    rows = project.list_rfs(network=network, station=station, method=method,
                            gauss_a=gauss_a, accepted_only=accepted_only)
    written: List[str] = []
    failed: List[Dict[str, str]] = []

    for row in rows:
        try:
            payload = read_rf_file(row["path"])
            data = np.asarray(payload["rf"], dtype=np.float32)
            time = np.asarray(payload["time"], dtype=float)

            trace = Trace(data=data)
            trace.stats.network = str(row["network"])
            trace.stats.station = str(row["station"])
            trace.stats.channel = f"RF{row.get('component', 'R')}"
            trace.stats.delta = float(row["dt"])
            trace.stats.starttime = UTCDateTime(
                row.get("origin_time") or "1970-01-01T00:00:00")

            name = (f"{row['network']}.{row['station']}.{row['event_code']}"
                    f".{row['method']}_a{row['gauss_a']:g}")
            if fmt == "SAC":
                from obspy.core.util import AttribDict

                trace.stats.sac = AttribDict({
                    "b": float(time[0]),
                    "o": 0.0,
                    "baz": float(row.get("baz") or -12345.0),
                    "user0": float(row.get("rayp") or -12345.0),
                    "user1": float(row.get("gauss_a") or -12345.0),
                    "user2": float(row.get("variance_reduction") or -12345.0),
                    "gcarc": float(row.get("distance_deg") or -12345.0),
                    "kevnm": str(row["event_code"])[:16],
                })
                out_path = destination / f"{name}.sac"
            else:
                out_path = destination / f"{name}.mseed"

            Stream([trace]).write(str(out_path), format=fmt)
            written.append(str(out_path))
        except Exception as exc:                                  # noqa: BLE001
            failed.append({"rf_id": str(row.get("id")),
                           "reason": f"{type(exc).__name__}: {exc}"})

    return {"format": fmt, "directory": str(destination), "n_written": len(written),
            "files": written, "failed": failed}
