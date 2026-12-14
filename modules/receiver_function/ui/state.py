"""
View state, cached readers and small shared widgets for the Receiver Function page.

Two rules govern everything in ``modules/receiver_function/ui``:

1. **Streamlit ``session_state`` is view state only.** It holds which project is open,
   which station is selected, and the draft contents of forms.
   It never holds a receiver function, a stack, a grid or a report. Anything that took
   computation to produce is written to the project on disk by :mod:`modules.receiver_function.core`
   and read back. Closing the browser therefore loses nothing.

2. **Reads are cached; the cache key includes a token that changes when the database
   changes.** :func:`catalog_token` returns the catalogue's size and modification time,
   and every cached reader takes it as an argument. A write bumps the token, so the next
   rerun re-reads instead of serving a stale table -- without anyone having to remember
   to clear a cache.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import streamlit as st

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:                                        # pragma: no cover
    sys.path.insert(0, _ROOT)

from modules.receiver_function.core import batch as batch_module                 # noqa: E402
from modules.receiver_function.core.rf_db import RFProject                       # noqa: E402

__all__ = [
    "WIDE",
    "catalog_token",
    "open_project",
    "current_project",
    "project_root",
    "set_project_root",
    "close_project",
    "config",
    "set_config_value",
    "save_config",
    "read_stations",
    "read_traces",
    "read_rfs",
    "read_counts",
    "read_results",
    "load_gather",
    "load_single_rf",
    "inventory_token",
    "load_inventory",
    "project_inventory",
    "notify",
    "consume_notices",
    "parameter_caption",
    "warn_list",
]

def _full_width_kwargs() -> Dict[str, Any]:
    """
    How to ask this Streamlit for a full-width element.

    ``use_container_width`` is deprecated and scheduled for removal in favour of
    ``width="stretch"``, but the replacement only exists in newer releases. Resolving it
    once, from the installed signature, keeps the module working on both without every
    call site carrying a version check -- and without emitting a deprecation warning for
    each of the sixty-odd widgets the workspace draws.
    """
    import inspect

    try:
        if "width" in inspect.signature(st.button).parameters:
            return {"width": "stretch"}
    except (TypeError, ValueError):                              # pragma: no cover
        pass
    return {"use_container_width": True}


#: Spread into any widget that should fill its column: ``st.button(..., **S.WIDE)``.
WIDE: Dict[str, Any] = _full_width_kwargs()


# ---------------------------------------------------------------------------
# Project handle
# ---------------------------------------------------------------------------


def catalog_token(root: str | Path) -> Tuple[Any, ...]:
    """
    Cheap fingerprint of the catalogue: ``(root, size, mtime_ns, wal_size, wal_mtime_ns)``.

    Passed into every cached reader so that a write invalidates the read. Using the
    files' own metadata rather than a manual counter means an edit made by a batch job,
    a second browser tab or a script outside the app is picked up just the same. The
    write-ahead log is included because committed rows can remain there, with the main
    file unchanged, until the log is checkpointed.
    """
    path = Path(root) / "catalog.sqlite"
    try:
        stat = path.stat()
    except OSError:
        return (str(Path(root).resolve()), -1, -1, -1, -1)
    try:
        wal = Path(str(path) + "-wal").stat()
        wal_size, wal_mtime = int(wal.st_size), int(wal.st_mtime_ns)
    except OSError:
        wal_size, wal_mtime = -1, -1
    return (str(Path(root).resolve()), int(stat.st_size), int(stat.st_mtime_ns),
            wal_size, wal_mtime)


def open_project(root: str | Path) -> RFProject:
    """Open (creating if absent) the project at ``root`` and make it the active one."""
    project = RFProject(root)
    st.session_state["rf_project_root"] = str(project.root)
    return project


def project_root() -> Optional[str]:
    return st.session_state.get("rf_project_root")


def set_project_root(root: str) -> None:
    st.session_state["rf_project_root"] = str(root)


def close_project() -> None:
    """Forget the open project and every selection made inside it."""
    for key in ("rf_project_root", "rf_config"):
        st.session_state.pop(key, None)


def current_project() -> Optional[RFProject]:
    """
    The open project, or ``None``.

    Constructed fresh each rerun: :class:`RFProject` holds no long-lived connection, so
    this is cheap and avoids the stale-handle problems of caching a database object.
    """
    root = project_root()
    if not root:
        return None
    try:
        return RFProject(root)
    except Exception as exc:                                     # noqa: BLE001
        st.error(f"Could not open the project at {root}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _defaults_path() -> Path:
    return Path(_ROOT) / "modules" / "receiver_function" / "config_defaults.yaml"


@st.cache_data(show_spinner=False)
def _read_defaults(path_token: Tuple[str, int]) -> Dict[str, Any]:
    import yaml

    with open(path_token[0], "r", encoding="utf-8") as handle:
        return dict(yaml.safe_load(handle) or {})


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive dict merge: the project's stored values win over the shipped defaults."""
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def config(project: Optional[RFProject] = None) -> Dict[str, Any]:
    """
    The effective configuration: shipped defaults overlaid with the project's snapshot,
    then with any unsaved edits made in this session.

    Held in ``session_state`` only as an editing buffer -- :func:`save_config` is what
    makes a change durable, and the panels call it whenever a run is launched, so a
    stored result never references parameters that exist only in a browser tab.
    """
    if "rf_config" not in st.session_state:
        defaults_file = _defaults_path()
        try:
            stat = defaults_file.stat()
            defaults = _read_defaults((str(defaults_file), int(stat.st_mtime_ns)))
        except OSError:
            defaults = {}
        stored: Dict[str, Any] = {}
        if project is not None:
            try:
                stored = dict(project.read_config() or {})
            except Exception:                                    # noqa: BLE001
                stored = {}
        st.session_state["rf_config"] = _merge(defaults, stored)
    return st.session_state["rf_config"]


def set_config_value(section: str, key: str, value: Any) -> None:
    cfg = config()
    cfg.setdefault(section, {})[key] = value


def save_config(project: RFProject) -> None:
    """Write the current configuration into ``<project>/project.yaml``."""
    project.write_config(config(project))


# ---------------------------------------------------------------------------
# Cached readers
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False, max_entries=8)
def read_counts(token: Tuple[Any, ...]) -> Dict[str, int]:
    return RFProject(token[0]).counts()


@st.cache_data(show_spinner=False, max_entries=8)
def read_stations(token: Tuple[Any, ...]) -> List[Dict[str, Any]]:
    return [dict(row) for row in RFProject(token[0]).list_stations()]


@st.cache_data(show_spinner=False, max_entries=8)
def read_traces(token: Tuple[Any, ...], network: Optional[str] = None,
                station: Optional[str] = None,
                status: Optional[str] = None) -> List[Dict[str, Any]]:
    return [dict(row) for row in
            RFProject(token[0]).list_traces(network=network, station=station, status=status)]


@st.cache_data(show_spinner=False, max_entries=8)
def read_rfs(token: Tuple[Any, ...], network: Optional[str] = None,
             station: Optional[str] = None, method: Optional[str] = None,
             gauss_a: Optional[float] = None,
             accepted_only: bool = False) -> List[Dict[str, Any]]:
    return [dict(row) for row in RFProject(token[0]).list_rfs(
        network=network, station=station, method=method, gauss_a=gauss_a,
        accepted_only=accepted_only)]


@st.cache_data(show_spinner=False, max_entries=8)
def read_results(token: Tuple[Any, ...],
                 kind: Optional[str] = None) -> List[Dict[str, Any]]:
    return [dict(row) for row in RFProject(token[0]).list_results(kind=kind)]


@st.cache_data(show_spinner=False)
def load_gather(token: Tuple[Any, ...], network: Optional[str], station: Optional[str],
                method: Optional[str], gauss_a: Optional[float],
                accepted_only: bool) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Receiver functions for one station as ``(traces, time, metadata)``.

    The heavy part is reading many small files off disk and putting them on a common
    time axis; the cache means panning around the review panel does not repeat it.
    """
    traces, time, meta = batch_module.load_rf_arrays(
        RFProject(token[0]), network=network, station=station, method=method,
        gauss_a=gauss_a, accepted_only=accepted_only, common_time=True)
    return traces, time, meta


@st.cache_data(show_spinner=False)
def load_single_rf(token: Tuple[Any, ...], rf_path: str) -> Dict[str, Any]:
    return batch_module.read_rf_file(rf_path)


# ---------------------------------------------------------------------------
# Station metadata
# ---------------------------------------------------------------------------


def inventory_token(root: str | Path) -> Tuple[Tuple[str, int], ...]:
    """
    Fingerprint of the StationXML cached inside the project.

    An ObsPy ``Inventory`` cannot be a cache key, so the cached files' paths and
    modification times stand in for it: retrieving metadata changes the token and the
    readers re-load.
    """
    cache_dir = Path(root) / "cache"
    try:
        files = sorted(cache_dir.glob("stations_*.xml"))
    except OSError:
        return ()
    out = []
    for path in files:
        try:
            out.append((str(path), int(path.stat().st_mtime_ns)))
        except OSError:
            continue
    return tuple(out)


@st.cache_data(show_spinner=False)
def load_inventory(token: Tuple[Tuple[str, int], ...]) -> Optional[Any]:
    """
    Every StationXML file cached in the project, merged into one inventory.

    Returns ``None`` when the project holds no metadata, which is the normal state for
    synthetic data and for records that arrived through a bundle. Callers must treat that
    as "response removal is not possible" rather than as an error, and say so.
    """
    if not token:
        return None
    try:
        from obspy import read_inventory
    except Exception:                                            # noqa: BLE001
        return None

    merged = None
    for path, _mtime in token:
        try:
            inventory = read_inventory(path)
        except Exception:                                        # noqa: BLE001
            continue
        merged = inventory if merged is None else merged + inventory
    return merged


def project_inventory(project: Any) -> Optional[Any]:
    """Convenience wrapper: the project's cached station metadata, or ``None``."""
    return load_inventory(inventory_token(project.root))


# ---------------------------------------------------------------------------
# Notices
# ---------------------------------------------------------------------------


def notify(kind: str, message: str) -> None:
    """
    Queue a message to show after the next rerun.

    Streamlit discards anything drawn before ``st.rerun``, so an action that finishes by
    rerunning (most of them, because they change the catalogue) would otherwise flash its
    result and lose it.
    """
    st.session_state.setdefault("rf_notices", []).append((kind, message))


def consume_notices() -> None:
    for kind, message in st.session_state.pop("rf_notices", []):
        {"success": st.success, "warning": st.warning,
         "error": st.error}.get(kind, st.info)(message)


# ---------------------------------------------------------------------------
# Small shared widgets
# ---------------------------------------------------------------------------


def parameter_caption(params: Dict[str, Any], keys: Sequence[str] = ()) -> None:
    """One-line echo of the parameters a panel is about to use."""
    items = keys or list(params)
    shown = ", ".join(f"{k}={params[k]}" for k in items if k in params)
    if shown:
        st.caption(shown)


def warn_list(warnings: Sequence[str], limit: int = 6) -> None:
    """Render a list of warnings without letting a long one take over the panel."""
    if not warnings:
        return
    for text in list(warnings)[:limit]:
        st.warning(text)
    remaining = len(warnings) - limit
    if remaining > 0:
        with st.expander(f"{remaining} more warning(s)"):
            for text in list(warnings)[limit:]:
                st.write(f"- {text}")
