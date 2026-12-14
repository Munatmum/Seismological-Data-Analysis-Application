"""
Project chooser for the Receiver Function page.

All receiver-function projects live in one dedicated folder, ``<app>/RF_projects``.
The chooser lists the projects there and creates new ones there -- nothing to browse.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Callable, List, Optional

import streamlit as st

from modules.receiver_function.ui import state as S

P = "rf_s_"
_ROOT = Path(__file__).resolve().parents[3]
_RECENT = _ROOT / ".streamlit" / "rf_recent_projects.json"


def is_project(path: Path) -> bool:
    try:
        return (path / "catalog.sqlite").is_file()
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Recent projects (persisted next to the app, so they survive restarts)
# ---------------------------------------------------------------------------


def recent_projects() -> List[Path]:
    try:
        items = json.loads(_RECENT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for p in items:
        path = Path(p)
        if is_project(path) and path not in out:
            out.append(path)
    return out[:8]


def remember(path: Path) -> None:
    items = [str(path)] + [str(p) for p in recent_projects() if p != path]
    try:
        _RECENT.parent.mkdir(parents=True, exist_ok=True)
        _RECENT.write_text(json.dumps(items[:8], indent=1), encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Places
# ---------------------------------------------------------------------------


def _subfolders(path: Path) -> List[Path]:
    try:
        return sorted((Path(e.path) for e in os.scandir(path)
                       if e.is_dir() and not e.name.startswith((".", "__", "$"))),
                      key=lambda p: p.name.lower())
    except OSError:
        return []


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("._")


# ---------------------------------------------------------------------------
# The chooser
# ---------------------------------------------------------------------------


def projects_root() -> Path:
    """The dedicated folder for receiver-function projects (<app>/RF_projects)."""
    root = Path(st.session_state.get(P + "projects_root") or (_ROOT / "RF_projects"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def render_picker(on_open: Callable[[Path], None], current_project: Optional[Path]) -> None:
    """Open a project from the RF projects folder, or create a new one there."""
    root = projects_root()
    head = st.columns([4, 1])
    head[0].subheader("Open or create a project")
    if current_project is not None and head[1].button("Cancel", **S.WIDE):
        st.session_state[P + "picking"] = False
        st.rerun()
    st.caption(f"Projects are kept in `{root}`.")

    projects = [p for p in _subfolders(root) if is_project(p)]
    if projects:
        st.markdown("**Open a project**")
        cols = st.columns(3)
        for i, p in enumerate(projects):
            if cols[i % 3].button(f"📡 {p.name}", key=f"{P}proj_{p.name}", **S.WIDE):
                on_open(p)
    else:
        st.info("No projects yet — create the first one below.")

    st.markdown("**New project**")
    c = st.columns([3, 1.2])
    name = c[0].text_input("Project name", key=P + "pick_name", label_visibility="collapsed",
                           placeholder="Project name, for example RF_RAYN")
    clean = _safe_name(name or "")
    target = root / clean if clean else None
    taken = bool(target and target.exists())
    if c[1].button("Create & open", type="primary", disabled=not clean or taken, **S.WIDE):
        target.mkdir(parents=True)
        from modules.receiver_function.core.rf_db import RFProject

        RFProject(target)
        on_open(target)
    if taken:
        st.caption(f"`{clean}` already exists — open it above or choose another name.")
