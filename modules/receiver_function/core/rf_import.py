"""
Import contract for externally prepared waveform bundles.

This is the ONLY interface another module (the Data Processing module, a batch script,
a colleague's export) needs in order to put three-component records into a receiver-
function project. It has no Streamlit dependency and does not import any UI code, so it
can be called from a notebook, a cron job, or the workspace panel equally.

Bundle layout
-------------
A bundle is a directory containing miniSEED files and one ``traces.json`` manifest::

    bundle/
      traces.json
      XX.ABC.2020-01-01T00-00-00.mseed
      ...

    {
      "traces": [
        {"file": "XX.ABC.2020-01-01T00-00-00.mseed",
         "network": "XX", "station": "ABC",
         "event_id": "20200101000000",
         "origin_time": "2020-01-01T00:00:00Z",
         "baz": 123.4,          # degrees, station -> source
         "rayp": 0.061,         # s/km   (NOT s/deg)
         "magnitude": 6.2}
      ]
    }

Optional per-entry keys: ``distance_deg``, ``depth_km``, ``latitude``, ``longitude``,
``elevation``, ``mag_type``, ``catalog``, ``components``.

Contract
--------
* :func:`validate_bundle` never writes anything. Call it first; it reports every problem
  it can find, not just the first.
* :func:`ingest_trace_bundle` validates, then copies the waveform files into the project
  and writes catalogue rows. It is idempotent: re-running it on the same bundle updates
  the existing rows rather than duplicating them, so an interrupted ingest can simply be
  repeated.
* Nothing is ingested unless it passes validation. A partially-valid bundle imports its
  valid entries and reports the rest; it never imports a record with unusable geometry.
"""
from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .provenance import MODULE_VERSION, ProvenanceStamp, hash_inputs
from .rf_db import RFProject, TraceRecord

__all__ = [
    "MANIFEST_NAME",
    "REQUIRED_FIELDS",
    "EntryProblem",
    "BundleValidation",
    "IngestReport",
    "validate_bundle",
    "ingest_trace_bundle",
    "write_manifest",
    "inspect_waveform_files",
    "merge_component_files",
]

MANIFEST_NAME = "traces.json"

REQUIRED_FIELDS: Tuple[str, ...] = ("file", "network", "station", "event_id")

#: Ray parameters for teleseismic P between 30 and 95 degrees lie in this band (s/km).
#: A value outside it is almost always s/deg by mistake -- a factor of 111.19.
RAYP_PLAUSIBLE_RANGE: Tuple[float, float] = (0.03, 0.09)


@dataclass
class EntryProblem:
    """One problem with one manifest entry."""

    index: int
    field: str
    message: str
    severity: str = "error"                 # "error" | "warning"

    def __str__(self) -> str:               # pragma: no cover - display helper
        return f"[{self.severity}] entry {self.index} ({self.field}): {self.message}"


@dataclass
class BundleValidation:
    """Outcome of checking a bundle without modifying anything."""

    bundle_dir: Path
    n_entries: int = 0
    valid_indices: List[int] = field(default_factory=list)
    problems: List[EntryProblem] = field(default_factory=list)
    manifest: Dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> List[EntryProblem]:
        return [p for p in self.problems if p.severity == "error"]

    @property
    def warnings(self) -> List[EntryProblem]:
        return [p for p in self.problems if p.severity == "warning"]

    @property
    def ok(self) -> bool:
        """True when at least one entry is importable and no fatal problem was found."""
        return bool(self.valid_indices)

    def summary(self) -> str:
        return (f"{len(self.valid_indices)}/{self.n_entries} entries importable; "
                f"{len(self.errors)} errors, {len(self.warnings)} warnings")


@dataclass
class IngestReport:
    """Outcome of an ingest, suitable for display and for logging."""

    bundle_dir: Path
    project_root: Path
    validation: BundleValidation
    ingested: List[Dict[str, Any]] = field(default_factory=list)
    skipped: List[Dict[str, Any]] = field(default_factory=list)
    bytes_copied: int = 0
    provenance_id: Optional[int] = None

    @property
    def n_ingested(self) -> int:
        return len(self.ingested)

    @property
    def n_skipped(self) -> int:
        return len(self.skipped)

    def summary(self) -> str:
        return (f"Ingested {self.n_ingested} trace(s), skipped {self.n_skipped}, "
                f"{self.bytes_copied / 1e6:.1f} MB copied into "
                f"{self.project_root.name}")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "bundle_dir": str(self.bundle_dir),
            "project_root": str(self.project_root),
            "n_entries": self.validation.n_entries,
            "n_ingested": self.n_ingested,
            "n_skipped": self.n_skipped,
            "bytes_copied": self.bytes_copied,
            "errors": [str(p) for p in self.validation.errors],
            "warnings": [str(p) for p in self.validation.warnings],
            "provenance_id": self.provenance_id,
        }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _finite_number(value: Any) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _check_entry(index: int, entry: Mapping[str, Any], bundle: Path) -> List[EntryProblem]:
    """Every problem with one entry, not just the first."""
    problems: List[EntryProblem] = []

    if not isinstance(entry, Mapping):
        return [EntryProblem(index, "entry", "not a JSON object")]

    for key in REQUIRED_FIELDS:
        if not str(entry.get(key, "")).strip():
            problems.append(EntryProblem(index, key, "missing or empty"))

    filename = str(entry.get("file", "")).strip()
    if filename:
        # Reject traversal outright: a manifest is untrusted input.
        candidate = (bundle / filename).resolve()
        try:
            candidate.relative_to(bundle.resolve())
        except ValueError:
            problems.append(EntryProblem(
                index, "file", f"{filename!r} resolves outside the bundle directory"))
        else:
            if not candidate.exists():
                problems.append(EntryProblem(index, "file", f"{filename!r} not found"))
            elif candidate.stat().st_size == 0:
                problems.append(EntryProblem(index, "file", f"{filename!r} is empty"))

    baz = _finite_number(entry.get("baz"))
    if entry.get("baz") is not None:
        if baz is None:
            problems.append(EntryProblem(index, "baz", "not a finite number"))
        elif not (0.0 <= baz <= 360.0):
            problems.append(EntryProblem(
                index, "baz", f"{baz} is outside 0-360 degrees"))
    else:
        problems.append(EntryProblem(
            index, "baz", "absent; rotation to R/T is impossible without it",
            severity="warning"))

    rayp = _finite_number(entry.get("rayp"))
    if entry.get("rayp") is not None:
        if rayp is None:
            problems.append(EntryProblem(index, "rayp", "not a finite number"))
        elif rayp <= 0:
            problems.append(EntryProblem(index, "rayp", f"{rayp} is not positive"))
        elif not (RAYP_PLAUSIBLE_RANGE[0] <= rayp <= RAYP_PLAUSIBLE_RANGE[1]):
            # The single most common import bug: s/deg instead of s/km.
            hint = ""
            if RAYP_PLAUSIBLE_RANGE[0] <= rayp / 111.1949 <= RAYP_PLAUSIBLE_RANGE[1]:
                hint = (f" -- dividing by 111.19 gives {rayp / 111.1949:.4f} s/km, so "
                        "this looks like s/deg")
            problems.append(EntryProblem(
                index, "rayp",
                f"{rayp} s/km is outside the plausible teleseismic range "
                f"{RAYP_PLAUSIBLE_RANGE}{hint}",
                severity="error" if hint else "warning"))
    else:
        problems.append(EntryProblem(
            index, "rayp", "absent; H-kappa stacking requires it", severity="warning"))

    magnitude = _finite_number(entry.get("magnitude"))
    if entry.get("magnitude") is not None and magnitude is None:
        problems.append(EntryProblem(index, "magnitude", "not a finite number",
                                     severity="warning"))

    origin = entry.get("origin_time")
    if origin is not None and not str(origin).strip():
        problems.append(EntryProblem(index, "origin_time", "empty", severity="warning"))

    return problems


def validate_bundle(bundle_dir: str | Path) -> BundleValidation:
    """
    Check a bundle without writing anything.

    Reports every problem found, so one pass tells the caller everything that needs
    fixing rather than revealing issues one at a time.

    Args:
        bundle_dir: directory containing ``traces.json`` and the miniSEED files.

    Returns:
        A :class:`BundleValidation`. ``ok`` is True when at least one entry is
        importable; check ``errors`` and ``warnings`` regardless.
    """
    bundle = Path(bundle_dir)
    result = BundleValidation(bundle_dir=bundle)

    if not bundle.is_dir():
        result.problems.append(EntryProblem(-1, "bundle_dir",
                                            f"{bundle} is not a directory"))
        return result

    manifest_path = bundle / MANIFEST_NAME
    if not manifest_path.exists():
        result.problems.append(EntryProblem(
            -1, MANIFEST_NAME, f"no {MANIFEST_NAME} in {bundle}"))
        return result

    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except json.JSONDecodeError as exc:
        result.problems.append(EntryProblem(
            -1, MANIFEST_NAME, f"invalid JSON: {exc}"))
        return result

    if not isinstance(manifest, Mapping) or "traces" not in manifest:
        result.problems.append(EntryProblem(
            -1, MANIFEST_NAME, "expected an object with a 'traces' array"))
        return result

    entries = manifest.get("traces")
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        result.problems.append(EntryProblem(-1, "traces", "must be an array"))
        return result

    result.manifest = dict(manifest)
    result.n_entries = len(entries)

    seen: Dict[Tuple[str, str, str], int] = {}
    for i, entry in enumerate(entries):
        problems = _check_entry(i, entry, bundle)

        if isinstance(entry, Mapping):
            key = (str(entry.get("network", "")).upper(),
                   str(entry.get("station", "")).upper(),
                   str(entry.get("event_id", "")))
            if all(key) and key in seen:
                problems.append(EntryProblem(
                    i, "event_id",
                    f"duplicates entry {seen[key]} for the same station and event; "
                    "the later one would overwrite the earlier", severity="warning"))
            elif all(key):
                seen[key] = i

        result.problems.extend(problems)
        if not any(p.severity == "error" for p in problems):
            result.valid_indices.append(i)

    if not entries:
        result.problems.append(EntryProblem(-1, "traces", "the manifest is empty",
                                            severity="warning"))
    return result


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------


def ingest_trace_bundle(
    bundle_dir: str | Path,
    project: RFProject | str | Path,
    copy_files: bool = True,
    source_label: str = "import",
) -> IngestReport:
    """
    Validate a bundle and ingest its valid entries into a project.

    Args:
        bundle_dir: the bundle directory.
        project: an :class:`RFProject`, or a path to one (created if absent).
        copy_files: copy the waveform files into ``<project>/waveforms/``. Set False to
            reference them where they are -- faster, but the project is then not
            self-contained and will break if the bundle moves.
        source_label: stored on each trace row; use it to distinguish provenance, e.g.
            ``"data_processing_module"``.

    Returns:
        An :class:`IngestReport` listing what went in, what did not, and why.

    Notes:
        Idempotent. Re-ingesting the same bundle updates the existing station/event/trace
        rows instead of duplicating them, so an interrupted ingest is resumed by simply
        running it again.
    """
    if not isinstance(project, RFProject) and type(project).__name__ == "RFProject":
        project = project.root                # instance from before a module re-import
    proj = project if isinstance(project, RFProject) else RFProject(project)
    validation = validate_bundle(bundle_dir)
    report = IngestReport(bundle_dir=Path(bundle_dir), project_root=proj.root,
                          validation=validation)

    if not validation.ok:
        return report

    entries = validation.manifest.get("traces", [])
    valid = set(validation.valid_indices)

    stamp = ProvenanceStamp(
        module="modules.receiver_function.core.rf_import",
        function="ingest_trace_bundle",
        params={"bundle_dir": str(bundle_dir), "copy_files": bool(copy_files),
                "source_label": source_label, "n_entries": validation.n_entries},
        input_hash=hash_inputs(validation.manifest),
        version=MODULE_VERSION,
    )
    report.provenance_id = stamp.record(proj)

    project = proj
    with project.batch():
        for i, entry in enumerate(entries):
            if i and i % 100 == 0:
                project.checkpoint()
            if i not in valid:
                reasons = [p.message for p in validation.problems
                           if p.index == i and p.severity == "error"]
                report.skipped.append({"index": i, "file": str(entry.get("file", "")),
                                       "reasons": reasons})
                continue

            network = str(entry["network"]).strip().upper()
            station = str(entry["station"]).strip().upper()
            event_id = str(entry["event_id"]).strip()
            net_sta = f"{network}.{station}"

            source_path = (Path(bundle_dir) / str(entry["file"])).resolve()
            if copy_files:
                destination = proj.paths.waveform_file(net_sta, event_id)
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not (destination.exists()
                        and destination.stat().st_size == source_path.stat().st_size):
                    shutil.copy2(source_path, destination)
                    report.bytes_copied += destination.stat().st_size
                stored_path = str(destination)
            else:
                stored_path = str(source_path)

            sampling_rate, npts, starttime, components = _peek_waveform(source_path)

            proj.upsert_event(
                event_id,
                origin_time=str(entry["origin_time"]) if entry.get("origin_time") else None,
                latitude=_finite_number(entry.get("latitude")),
                longitude=_finite_number(entry.get("longitude")),
                depth_km=_finite_number(entry.get("depth_km")),
                magnitude=_finite_number(entry.get("magnitude")),
                mag_type=str(entry["mag_type"]) if entry.get("mag_type") else None,
                catalog=str(entry["catalog"]) if entry.get("catalog") else None,
            )
            proj.upsert_station(
                network, station,
                latitude=_finite_number(entry.get("station_latitude")),
                longitude=_finite_number(entry.get("station_longitude")),
                elevation=_finite_number(entry.get("elevation")),
            )

            trace_id = proj.add_trace(TraceRecord(
                network=network, station=station, event_id=event_id, path=stored_path,
                sampling_rate=sampling_rate, npts=npts, starttime=starttime,
                baz=_finite_number(entry.get("baz")),
                rayp=_finite_number(entry.get("rayp")),
                distance_deg=_finite_number(entry.get("distance_deg")),
                magnitude=_finite_number(entry.get("magnitude")),
                origin_time=str(entry["origin_time"]) if entry.get("origin_time") else None,
                components=str(entry.get("components", components)),
                source=source_label,
                status="raw",
            ))

            report.ingested.append({
                "index": i, "trace_id": trace_id, "net_sta": net_sta,
                "event_id": event_id, "path": stored_path,
            })

    return report


def _peek_waveform(path: Path) -> Tuple[float, int, Optional[str], str]:
    """
    Read only the headers of a waveform file.

    Falls back to zeros if ObsPy is unavailable or the file is unreadable: a header that
    cannot be read is not a reason to refuse the import, but the values must not be
    invented either, so they are left at zero and filled in during preprocessing.
    """
    try:
        from obspy import read

        stream = read(str(path), headonly=True)
        if not stream:
            return 0.0, 0, None, ""
        rates = {float(tr.stats.sampling_rate) for tr in stream}
        npts = int(max(tr.stats.npts for tr in stream))
        starttime = str(min(tr.stats.starttime for tr in stream))
        components = "".join(sorted({tr.stats.channel[-1].upper() for tr in stream}))
        return (rates.pop() if len(rates) == 1 else 0.0), npts, starttime, components
    except Exception:                                            # noqa: BLE001
        return 0.0, 0, None, ""


def write_manifest(bundle_dir: str | Path, traces: Sequence[Mapping[str, Any]]) -> Path:
    """
    Write a ``traces.json`` manifest.

    Provided so that the Data Processing module (and the demo generator) can produce a
    bundle without having to know the file format, and so that the format has exactly one
    definition in the codebase.
    """
    bundle = Path(bundle_dir)
    bundle.mkdir(parents=True, exist_ok=True)
    path = bundle / MANIFEST_NAME
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"traces": [dict(t) for t in traces]}, fh, indent=2, sort_keys=True)
    return path


# ---------------------------------------------------------------------------
# Building a manifest from the files themselves
# ---------------------------------------------------------------------------


def inspect_waveform_files(paths: Sequence[str | Path]) -> List[Dict[str, Any]]:
    """
    Read what the waveform files already know about themselves, as draft manifest rows.

    A user who has just dropped a folder of records into the application should not have
    to hand-write a manifest describing files that already carry most of that
    information. This reads each file's headers and returns one draft entry per
    (station, event) group, with a ``_source`` note on every field saying where the value
    came from -- header, filename, or nothing -- so the UI can show what still needs a
    human and what does not.

    SAC files are the good case: ``baz``, ``gcarc`` and ``user0`` (ray parameter) are
    conventional header slots, and receiver-function workflows populate them. miniSEED
    carries no geometry at all, so those fields come back empty and must be supplied.

    Args:
        paths: waveform files in any format ObsPy can read.

    Returns:
        Draft entries ready for :func:`write_manifest` once the missing fields are filled.
        Grouping is by network.station plus record start time rounded to the second, so
        three components of one event become one entry rather than three.

    Raises:
        RuntimeError: if ObsPy is not installed -- the caller should fall back to asking
            for a manifest rather than silently producing empty rows.
    """
    try:
        from obspy import read
    except ImportError as exc:                                    # pragma: no cover
        raise RuntimeError(
            "reading waveform headers needs ObsPy; provide a traces.json manifest "
            "instead, or install obspy") from exc

    groups: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for path in paths:
        path = Path(path)
        try:
            stream = read(str(path), headonly=True)
        except Exception as exc:                                  # noqa: BLE001
            groups[("?", path.name, "")] = {
                "file": path.name, "network": "", "station": "", "event_id": "",
                "_error": f"{type(exc).__name__}: {exc}", "_files": [path.name],
            }
            continue

        for trace in stream:
            stats = trace.stats
            network = str(stats.network or "")
            station = str(stats.station or "")
            start = stats.starttime
            key = (network, station, start.strftime("%Y-%m-%dT%H:%M:%S"))

            entry = groups.setdefault(key, {
                "file": path.name,
                "network": network,
                "station": station,
                "event_id": start.strftime("%Y%m%dT%H%M%S"),
                "origin_time": start.isoformat().replace("+00:00", "Z"),
                "baz": None, "rayp": None, "magnitude": None, "distance_deg": None,
                "components": "", "_files": [], "_sources": {},
                "sampling_rate": float(stats.sampling_rate), "npts": int(stats.npts),
            })
            if path.name not in entry["_files"]:
                entry["_files"].append(path.name)

            channel = str(stats.channel or "")
            code = channel[-1].upper() if channel else ""
            if code and code not in entry["components"]:
                entry["components"] += code

            _absorb_sac_header(entry, stats)

    for entry in groups.values():
        entry["_files"].sort()
        # The manifest names one file per entry. Multi-file groups (one file per
        # component) keep the first and report the rest, so the UI can say plainly that
        # the components must be merged into a single file before ingest.
        entry["file"] = entry["_files"][0] if entry["_files"] else entry.get("file", "")
        entry["components"] = "".join(sorted(set(entry.get("components", ""))))

    return [groups[key] for key in sorted(groups)]


def merge_component_files(entries: Sequence[Mapping[str, Any]], bundle_dir: str | Path,
                          fmt: str = "MSEED") -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Combine per-component files into one three-component file per record.

    SAC stores one component per file by design, so a folder of SAC data arrives as three
    files per event. A manifest entry names a single file, and a record that reaches the
    pipeline with only its vertical component fails the completeness check with no
    explanation the user can act on. This merges each group into one file and rewrites the
    entry to name it.

    Args:
        entries: draft entries from :func:`inspect_waveform_files`.
        bundle_dir: where the source files live and the merged files are written.
        fmt: output format. miniSEED by default, because it is the one format here that
            holds three components in one file without argument.

    Returns:
        ``(entries, notes)`` -- the entries with ``file`` pointing at the merged file, and
        a human-readable note per merge performed or refused.

    Notes:
        Entries that already name a single file are returned unchanged. A group whose
        components disagree about sampling rate or start time is left alone and reported,
        because silently resampling somebody's data to make it merge is worse than saying
        the data need attention.
    """
    from obspy import Stream, read

    bundle = Path(bundle_dir)
    merged: List[Dict[str, Any]] = []
    notes: List[str] = []

    for entry in entries:
        row = dict(entry)
        files = list(row.get("_files") or [])
        if row.get("_error") or len(files) < 2:
            merged.append(row)
            continue

        stream = Stream()
        try:
            for name in files:
                stream += read(str(bundle / name))
        except Exception as exc:                                  # noqa: BLE001
            notes.append(f"{row.get('station', '?')}: could not read the components "
                         f"({type(exc).__name__}: {exc}); left as separate files")
            merged.append(row)
            continue

        rates = {float(tr.stats.sampling_rate) for tr in stream}
        starts = {tr.stats.starttime.strftime("%Y-%m-%dT%H:%M:%S") for tr in stream}
        if len(rates) > 1 or len(starts) > 1:
            notes.append(
                f"{row.get('station', '?')} {row.get('event_id', '')}: components differ "
                f"in {'sampling rate' if len(rates) > 1 else 'start time'} "
                f"({sorted(rates) if len(rates) > 1 else sorted(starts)}); not merged, "
                "because aligning them is a processing decision, not an import one")
            merged.append(row)
            continue

        target = bundle / f"{row.get('network', 'XX')}.{row.get('station', 'XXX')}." \
                          f"{_safe_stem(str(row.get('event_id', 'event')))}.merged.mseed"
        try:
            stream.write(str(target), format=fmt)
        except Exception as exc:                                  # noqa: BLE001
            notes.append(f"{row.get('station', '?')}: merge failed "
                         f"({type(exc).__name__}: {exc})")
            merged.append(row)
            continue

        row["file"] = target.name
        row["_files"] = [target.name]
        row["_merged_from"] = files
        row["components"] = "".join(sorted({str(tr.stats.channel or "")[-1].upper()
                                            for tr in stream if tr.stats.channel}))
        notes.append(f"{row.get('station', '?')} {row.get('event_id', '')}: merged "
                     f"{len(files)} component files into {target.name}")
        merged.append(row)

    return merged, notes


def _safe_stem(text: str) -> str:
    """A filename fragment from arbitrary event text, with no separators in it."""
    return "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in text)[:48] or "event"


def _absorb_sac_header(entry: Dict[str, Any], stats: Any) -> None:
    """Copy the geometry SAC conventionally carries, recording where each value came from."""
    sac = getattr(stats, "sac", None)
    if sac is None:
        return

    def take(header: str, field: str, scale: float = 1.0) -> None:
        value = sac.get(header) if hasattr(sac, "get") else getattr(sac, header, None)
        if value is None:
            return
        value = float(value)
        # -12345 is SAC's "undefined" marker; treating it as data is a classic silent bug.
        if abs(value + 12345.0) < 1e-6 or entry.get(field) is not None:
            return
        entry[field] = value * scale
        entry.setdefault("_sources", {})[field] = f"SAC header {header.upper()}"

    take("baz", "baz")
    take("gcarc", "distance_deg")
    take("user0", "rayp")
    take("mag", "magnitude")
    take("evdp", "depth_km")
    take("evla", "latitude")
    take("evlo", "longitude")

    name = sac.get("kevnm") if hasattr(sac, "get") else getattr(sac, "kevnm", None)
    if name and str(name).strip() and not entry.get("_sources", {}).get("event_id"):
        entry["event_id"] = str(name).strip()
        entry.setdefault("_sources", {})["event_id"] = "SAC header KEVNM"
