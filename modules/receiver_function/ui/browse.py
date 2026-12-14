"""
Interactive file and folder selection.

Streamlit has no native directory picker: a server-side app cannot open the operating
system's file dialog, because the code runs on the server and the dialog belongs to the
browser. What it *can* do is let someone navigate the server's filesystem by clicking,
which is what :func:`directory_picker` provides -- breadcrumbs, a list of subfolders, and
a typed path only as a fallback for people who already know where they are going.

:func:`save_uploads` handles the other direction: files chosen in the browser's own
dialog, written to a directory the module controls so the rest of the pipeline sees an
ordinary folder of files.

Both are view helpers. Neither reads or writes anything in the catalogue.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import streamlit as st

from modules.receiver_function.ui import state as S

__all__ = [
    "directory_picker",
    "save_uploads",
    "home_candidates",
    "human_size",
]

#: Extensions offered in the waveform uploader. ObsPy reads more, but these are what a
#: receiver-function workflow actually receives.
WAVEFORM_SUFFIXES: Tuple[str, ...] = ("mseed", "msd", "seed", "sac", "SAC", "gse2", "segy")


def human_size(n_bytes: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if abs(n_bytes) < 1024.0 or unit == "GB":
            return f"{n_bytes:.0f} {unit}" if unit == "B" else f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024.0
    return f"{n_bytes:.1f} GB"                                   # pragma: no cover


def home_candidates() -> List[Path]:
    """
    Sensible places to start browsing, in the order most people want them.

    The user's home and its usual document folders, plus the working directory, filtered
    to the ones that exist on this machine.
    """
    home = Path.home()
    candidates = [Path.cwd(), home, home / "Desktop", home / "Documents", home / "Downloads"]
    seen: List[Path] = []
    for candidate in candidates:
        try:
            if candidate.is_dir() and candidate not in seen:
                seen.append(candidate)
        except OSError:                                          # pragma: no cover
            continue
    return seen


def _listable(path: Path) -> bool:
    try:
        next(iter(os.scandir(path)), None)
        return True
    except (OSError, PermissionError):
        return False


def _subdirectories(path: Path, limit: int = 400) -> List[Path]:
    """Visible subdirectories, alphabetical. Hidden ones are skipped as noise."""
    try:
        entries = sorted(
            (Path(e.path) for e in os.scandir(path)
             if e.is_dir() and not e.name.startswith(".")),
            key=lambda p: p.name.lower(),
        )
    except (OSError, PermissionError):
        return []
    return entries[:limit]


def directory_picker(
    key: str,
    label: str = "Folder",
    start: Optional[str | Path] = None,
    help_text: str = "",
    show_files: Sequence[str] = (),
) -> Optional[Path]:
    """
    Browse to a directory by clicking, with a typed path as the fallback.

    Args:
        key: unique widget prefix; the chosen directory is remembered under it.
        label: caption above the control.
        start: where to open the first time this picker is used.
        help_text: one line under the label.
        show_files: if given, files with these suffixes in the current folder are listed,
            so the user can see they are in the right place before committing to it.

    Returns:
        The directory currently selected, or ``None`` if nothing is selected yet.

    Note:
        This browses the filesystem of the machine **running** the application. When the
        app is served remotely that is the server, not the viewer's laptop -- in which
        case the upload route is the one that works, and the panels say so.
    """
    state_key = f"{key}__cwd"
    if state_key not in st.session_state:
        default = Path(start) if start else (home_candidates()[0] if home_candidates()
                                             else Path.cwd())
        st.session_state[state_key] = str(Path(default).expanduser())

    current = Path(st.session_state[state_key]).expanduser()
    if not current.is_dir():
        current = Path.cwd()
        st.session_state[state_key] = str(current)

    st.caption(label)
    if help_text:
        st.caption(help_text)

    # Quick jumps, so nobody has to climb from the filesystem root.
    shortcuts = home_candidates()
    if shortcuts:
        columns = st.columns(len(shortcuts) + 1)
        for index, shortcut in enumerate(shortcuts):
            if columns[index].button(shortcut.name or str(shortcut),
                                     key=f"{key}__short_{index}", **S.WIDE):
                st.session_state[state_key] = str(shortcut)
                st.rerun()
        if columns[-1].button("⬆ up", key=f"{key}__up", **S.WIDE,
                              disabled=current.parent == current):
            st.session_state[state_key] = str(current.parent)
            st.rerun()

    st.code(str(current), language=None)

    children = _subdirectories(current)
    if children:
        chosen = st.selectbox(
            "Subfolders", ["—"] + [c.name for c in children],
            key=f"{key}__child", label_visibility="collapsed",
            format_func=lambda name: "— open a subfolder —" if name == "—" else f"📁 {name}",
        )
        if chosen != "—":
            target = current / chosen
            if st.button(f"Open {chosen}", key=f"{key}__open", **S.WIDE):
                st.session_state[state_key] = str(target)
                st.rerun()
    else:
        st.caption("No subfolders here." if _listable(current)
                   else "This folder cannot be read with the permissions the application has.")

    if show_files:
        matches = _matching_files(current, show_files)
        if matches:
            total = sum(p.stat().st_size for p in matches)
            st.caption(f"{len(matches)} matching file(s) here, {human_size(total)} "
                       f"— e.g. {', '.join(p.name for p in matches[:3])}"
                       + (" …" if len(matches) > 3 else ""))
        else:
            st.caption("No matching files in this folder.")

    with st.expander("Or type a path"):
        typed = st.text_input("Path", value=str(current), key=f"{key}__typed",
                              label_visibility="collapsed")
        if st.button("Go", key=f"{key}__go", **S.WIDE):
            candidate = Path(typed).expanduser()
            if candidate.is_dir():
                st.session_state[state_key] = str(candidate)
                st.rerun()
            else:
                st.error(f"{typed} is not a folder on this machine.")

    return current


def _matching_files(directory: Path, suffixes: Sequence[str]) -> List[Path]:
    wanted = {s.lower().lstrip(".") for s in suffixes}
    try:
        return sorted(
            (Path(e.path) for e in os.scandir(directory)
             if e.is_file() and Path(e.name).suffix.lower().lstrip(".") in wanted),
            key=lambda p: p.name.lower(),
        )
    except (OSError, PermissionError):
        return []


def save_uploads(uploaded: Sequence[Any], destination: str | Path,
                 clear_first: bool = False) -> List[Path]:
    """
    Write browser-uploaded files into a directory on the server.

    Args:
        uploaded: the list Streamlit's file_uploader returns.
        destination: where to put them.
        clear_first: remove the directory's existing contents first. Used when an upload
            replaces a previous attempt, so a file the user has since deselected does not
            linger and get ingested anyway.

    Returns:
        The paths written, in the order given.

    Raises:
        OSError: if the directory cannot be created or written.
    """
    target = Path(destination)
    if clear_first and target.is_dir():
        for existing in target.iterdir():
            if existing.is_file():
                existing.unlink()
    target.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    for item in uploaded or ():
        name = Path(getattr(item, "name", "upload")).name     # never a path, only a name
        path = target / name
        with open(path, "wb") as handle:
            handle.write(item.getbuffer())
        written.append(path)
    return written
