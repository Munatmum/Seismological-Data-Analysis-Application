"""
================================================================================
 ui.py  --  Streamlit interface for the earthquake-location module
================================================================================

The page is organised as the workflow actually runs, one tab per stage:

    Project -> Data -> Pick -> Locate -> Magnitude -> Export -> Catalogue

Nothing in this file computes science.  It reads and writes the objects defined
in :mod:`datamodel`, calls the engines in :mod:`traveltime`, :mod:`locator`,
:mod:`mcmc` and :mod:`magnitude`, and draws the figures from :mod:`plots` and
:mod:`picker`.  Keeping the interface free of physics means the same analysis
can be scripted, batch-run over a catalogue, or called from a notebook without
Streamlit being involved at all.
"""

from __future__ import annotations

import io
import json
import os
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from . import autopick, compare, plots, picker, export as export_mod, theme
from .datamodel import (
    Event, Magnitude, Origin, Pick, Station, WEIGHT_TO_SIGMA, sigma_from_weight,
)
from .geodesy import geodetic_distance_az
from .locator import LocatorConfig, locate_event, preliminary_epicentre
from .magnitude import MagnitudeConfig, compute_magnitudes
from .mcmc import BayesianLocator, MCMCConfig
from .picker import PickerState, PLOTLY_CONFIG
from .project import (
    LocationProject, load_metadata, load_waveforms, stations_from_inventory,
    stations_from_stream, stations_from_table,
)
from .traveltime import EikonalGridEngine, Layered1DEngine, TauPEngine
from .velocity import (
    DEFAULT_MODEL_KEY, LayeredVelocityModel, REFERENCE_MODELS, default_model,
    model_from_dict, model_to_dict, reference_model,
)

__all__ = ["render", "get_state", "load_example"]

STATE_KEY = "eqloc_v2"

#: Default velocity model.  A global reference model (IASP91) is the only
#: defensible default for software used outside one region; it was built for
#: earthquake location specifically.  Change it per project in the Data tab.
def DEFAULT_MODEL() -> LayeredVelocityModel:
    return default_model()


# ==========================================================================
#  Streamlit compatibility shims
# ==========================================================================
# --- container-width compatibility -------------------------------------
# Streamlit renamed ``use_container_width`` to ``width`` ("stretch"/"content").
# Detect once and build the right keyword so the page works on both old and
# new releases without emitting deprecation warnings.
# Streamlit is migrating ``use_container_width`` to ``width``, but not on every
# element at the same release.  ``st.dataframe`` gained ``width`` before
# ``st.plotly_chart`` did, and passing ``width`` to a function that does not
# accept it silently falls through to Plotly's ``**kwargs`` -- which is where
# the "keyword arguments have been deprecated, use config instead" warning
# comes from, and it takes the sizing with it.  So detect per function.
_WIDTH_SUPPORT: Dict[str, bool] = {}


def _wkw(fn, stretch: bool = True) -> Dict[str, Any]:
    name = getattr(fn, "__name__", repr(fn))
    ok = _WIDTH_SUPPORT.get(name)
    if ok is None:
        try:
            import inspect
            ok = "width" in inspect.signature(fn).parameters
        except Exception:
            ok = False
        _WIDTH_SUPPORT[name] = ok
    if ok:
        return {"width": "stretch" if stretch else "content"}
    return {"use_container_width": bool(stretch)}


# One set of width keywords per widget, because Streamlit did not migrate them
# all in the same release: on 1.50, for instance, `st.dataframe` already takes
# `width=` while `st.plotly_chart` does not, so a single shared dictionary sends
# `width="stretch"` into `plotly_chart`'s **kwargs and Plotly answers with the
# "keyword arguments have been deprecated, use `config`" warning.  Detecting per
# function removes the warning on every version, old or new.
_W = _wkw(st.dataframe, True)
_WC = _wkw(st.dataframe, False)
_WP = _wkw(st.plotly_chart, True)
_WB = _wkw(st.button, True)
_WD = _wkw(st.download_button, True)
_WE = _wkw(st.data_editor, True)
_WPY = _wkw(st.pyplot, True)


def _rerun():
    if hasattr(st, "rerun"):
        st.rerun()
    else:  # pragma: no cover
        st.experimental_rerun()


def _toggle(label, value=False, **kw):
    if hasattr(st, "toggle"):
        return st.toggle(label, value=value, **kw)
    return st.checkbox(label, value=value, **kw)


def _plotly(fig, key=None, on_select=None, config=None):
    """``st.plotly_chart`` with click capture where the runtime supports it."""
    cfg = config or {"displaylogo": False}
    wkw = _wkw(st.plotly_chart)
    if on_select:
        try:
            return st.plotly_chart(fig, config=cfg, key=key, on_select=on_select,
                                   selection_mode="points", **wkw)
        except TypeError:
            st.info("This Streamlit version cannot capture chart clicks; "
                    "upgrade to 1.35 or newer for click-to-pick, or use "
                    "**Place a pick numerically** below.")
    st.plotly_chart(fig, config=cfg, key=key, **wkw)
    return None


# ==========================================================================
#  Session state
# ==========================================================================
class LocationSession:
    """Everything the page needs between reruns."""

    def __init__(self):
        self.project: Optional[LocationProject] = None
        self.picker_state = PickerState()
        self.locator_config = LocatorConfig()
        self.mcmc_config = MCMCConfig()
        self.magnitude_config = MagnitudeConfig()
        self.engine_kind = "1d"
        self._engine = None
        self._engine_key = None
        self.display_stream = None
        self.display_log: List[str] = []
        self.display_dirty = True
        self.messages: List[str] = []
        self.last_click_signature = ""
        self.mcmc_result = None
        self.theoretical: Dict[Tuple[str, str], Any] = {}
        self.plot_nonce = 0
        #: Signatures of uploads already ingested, so re-runs do not re-read
        #: the same files and the user never has to hunt for a load button.
        self.ingested_waveforms: Tuple = ()
        self.ingested_metadata: Tuple = ()
        self.last_selection_payload: Any = None
        self.magnitude_autoset_for: Optional[str] = None
        self._prelim: Optional[Dict[str, Any]] = None
        self._prelim_key: Any = None
        #: Token of the last stream received from Data Processing.
        self.dp_received_token: Any = None

    # ------------------------------------------------------- preliminary fix
    def preliminary(self) -> Dict[str, Any]:
        """S-P circle-intersection epicentre, cached against the picks.

        Used to centre the search volume, to size the 3-D grid, and to warn the
        analyst about a phase reading that is inconsistent with the rest of the
        network -- all before any inversion is attempted.
        """
        proj = self.project
        if proj is None or proj.velocity_model is None:
            return {}
        key = (proj.velocity_model.fingerprint(),
               tuple(sorted((p.station, p.phase,
                             round(float(p.time.timestamp), 3) if p.time else 0.0,
                             bool(p.use)) for p in proj.picks)),
               tuple(sorted((s.code, round(s.latitude, 5), round(s.longitude, 5))
                            for s in proj.stations.values())))
        if self._prelim is not None and self._prelim_key == key:
            return self._prelim
        try:
            base = Layered1DEngine(proj.velocity_model, depth_min_km=-5.0,
                                   depth_max_km=80.0)
            self._prelim = preliminary_epicentre(proj.picks, proj.stations, base)
        except Exception as exc:
            self._prelim = {"ok": False, "warnings": [f"preliminary epicentre: {exc}"],
                            "stations": []}
        self._prelim_key = key
        return self._prelim

    # -------------------------------------------------------------- engine
    def engine(self):
        proj = self.project
        if proj is None or proj.velocity_model is None:
            return None
        cfg = self.locator_config
        key = (proj.velocity_model.fingerprint(), self.engine_kind,
               round(cfg.depth_max_km, 3), round(cfg.search_half_width_km, 1))
        if self.engine_kind == "eikonal":
            pre = self.preliminary()
            key = key + (round(float(pre.get("latitude", 0.0) or 0.0), 3),
                         round(float(pre.get("longitude", 0.0) or 0.0), 3))
        if not isinstance(proj.velocity_model, LayeredVelocityModel):
            # model object from before a module re-import (see velocity.model_from_dict)
            proj.velocity_model = model_from_dict(proj.velocity_model)
            self._engine = None
        if self._engine is None or self._engine_key != key:
            model = proj.velocity_model
            if self.engine_kind == "taup":
                self._engine = TauPEngine(
                    model, depth_max_km=max(cfg.depth_max_km + 20.0, 100.0))
            elif self.engine_kind == "eikonal":
                self._engine = self._build_eikonal(proj, model)
            else:
                self._engine = Layered1DEngine(
                    model, depth_min_km=min(-5.0, cfg.depth_min_km - 1),
                    depth_max_km=max(cfg.depth_max_km + 10.0, 60.0))
            self._engine_key = key
        return self._engine

    def _build_eikonal(self, proj, model):
        """Grid centred so that it contains both the event and every station.

        Reciprocity puts the eikonal source *at the station*, so a grid that
        covers only the search box is useless: every station must be inside it
        as well, or its field cannot be solved at all.
        """
        coords = [(s.latitude, s.longitude) for s in proj.stations.values()
                  if s.has_coordinates()]
        pre = self.preliminary()
        if pre.get("ok") and np.isfinite(pre.get("latitude", np.nan)):
            lat0, lon0 = float(pre["latitude"]), float(pre["longitude"])
        elif coords:
            lat0 = float(np.mean([c[0] for c in coords]))
            lon0 = float(np.mean([c[1] for c in coords]))
        else:
            lat0 = lon0 = 0.0

        reach = [self.locator_config.search_half_width_km]
        if pre.get("ok"):
            reach.append(float(pre.get("half_width_km", 0.0) or 0.0))
        for la, lo in coords:
            d, _a, _b = geodetic_distance_az(lat0, lon0, la, lo)
            reach.append(float(d))
        hw = float(np.clip(1.15 * max(reach), 25.0, 3000.0))
        return EikonalGridEngine.from_layered(
            model, lat0, lon0, half_width_km=hw,
            depth_min_km=min(-4.0, self.locator_config.depth_min_km - 1.0),
            depth_max_km=self.locator_config.depth_max_km)

    def invalidate_engine(self):
        self._engine = None
        self._engine_key = None
        self._prelim = None
        self._prelim_key = None


def get_state() -> LocationSession:
    """Fetch the session object, backfilling anything a newer build added.

    Streamlit keeps this object across script reloads, so after an upgrade the
    stored instance can predate attributes the new code expects.  Backfilling
    from a fresh instance means an in-flight session survives an update instead
    of dying with an AttributeError.
    """
    ss = st.session_state.get(STATE_KEY)
    if ss is None:
        ss = LocationSession()
        st.session_state[STATE_KEY] = ss
        return ss
    template = LocationSession()
    for name, value in vars(template).items():
        if not hasattr(ss, name):
            setattr(ss, name, value)
    return ss


# ==========================================================================
#  Entry point
# ==========================================================================
def render() -> None:
    theme.inject_theme_css()
    st.markdown(f'<div class="{theme.SCOPED_CONTAINER_CLASS}">', unsafe_allow_html=True)
    ss = get_state()
    _receive_from_data_processing(ss)
    _header(ss)

    tabs = st.tabs([
        "📁 Project", "📥 Data", "🎯 Pick", "📍 Locate",
        "📏 Magnitude", "📤 Export", "🗂 Catalogue",
    ], key="loc_main_tabs")
    with tabs[0]:
        _tab_project(ss)
    with tabs[1]:
        _tab_data(ss)
    with tabs[2]:
        _tab_pick(ss)
    with tabs[3]:
        _tab_locate(ss)
    with tabs[4]:
        _tab_magnitude(ss)
    with tabs[5]:
        _tab_export(ss)
    with tabs[6]:
        _tab_catalog(ss)
    st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
def _header(ss: LocationSession) -> None:
    proj = ss.project
    n_tr = len(proj.stream) if (proj and proj.stream is not None) else 0
    n_sta = len(proj.stations) if proj else 0
    n_pick = len(proj.picks) if proj else 0
    n_p = sum(1 for p in (proj.picks if proj else []) if p.phase_type == "P")
    n_s = n_pick - n_p
    origin = proj.origins[0] if (proj and proj.origins) else None
    mw = None
    if proj:
        for m in proj.magnitudes:
            if m.magnitude_type == "Mw":
                mw = m

    proj_name = proj.name if proj else "None open"
    event_id = proj.current_event_id if (proj and proj.current_event_id) else (proj.suggest_event_id() if proj else "—")
    rms_val = f"{origin.rms_s:.3f} s" if origin else "—"
    mw_val = f"{mw.value:.2f}" if mw else "—"
    mw_unc = f"±{mw.uncertainty:.2f}" if (mw and np.isfinite(mw.uncertainty)) else "Spectral Mw"

    pick_class = "alert" if n_pick == 0 else "highlight"
    pick_sub = f"{n_p} P &middot; {n_s} S" if n_pick > 0 else "0 P &middot; 0 S (unpicked)"

    st.markdown(
        f"""
        <div class="eq-header-card">
            <div class="eq-header-title-row">
                <div class="eq-header-title">
                    <span>📍</span>
                    <span>Earthquake Location</span>
                </div>
                <div style="display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap;">
                    <span class="eq-pill-badge">📁 {proj_name}</span>
                    <span class="eq-pill-badge active">⚡ Event: {event_id}</span>
                </div>
            </div>
            <div class="eq-metrics-grid">
                <div class="eq-metric-cell">
                    <span class="eq-metric-label">Waveform Traces</span>
                    <span class="eq-metric-value">{n_tr}</span>
                    <span class="eq-metric-sub">Active channels</span>
                </div>
                <div class="eq-metric-cell">
                    <span class="eq-metric-label">Network Stations</span>
                    <span class="eq-metric-value">{n_sta}</span>
                    <span class="eq-metric-sub">Coordinate sites</span>
                </div>
                <div class="eq-metric-cell {pick_class}">
                    <span class="eq-metric-label">Phase Arrivals</span>
                    <span class="eq-metric-value">{n_pick}</span>
                    <span class="eq-metric-sub">{pick_sub}</span>
                </div>
                <div class="eq-metric-cell">
                    <span class="eq-metric-label">RMS Travel-Time</span>
                    <span class="eq-metric-value">{rms_val}</span>
                    <span class="eq-metric-sub">{"Residual misfit" if origin else "Unlocated"}</span>
                </div>
                <div class="eq-metric-cell">
                    <span class="eq-metric-label">Moment Mag (Mw)</span>
                    <span class="eq-metric-value">{mw_val}</span>
                    <span class="eq-metric-sub">{mw_unc}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================================================
#  Project tab
# ==========================================================================
# --------------------------------------------------------------------------
#  Finding a project without typing its path
# --------------------------------------------------------------------------
#: Where the list of recently opened projects lives.  In the user's home
#: rather than in the application directory, so it survives reinstalling or
#: moving the app, and so two checkouts of the app share one history.
RECENT_PROJECTS_FILE = os.path.join(os.path.expanduser("~"),
                                    ".eqlocation_recent_projects.json")
#: How deep a scan descends.  A waveform archive can be very large and a walk
#: of the whole home directory would hang the page; projects in practice sit
#: within a few levels of wherever the analyst points the scan.
SCAN_MAX_DEPTH = 4
SCAN_MAX_HITS = 200


def _load_recent_projects() -> List[str]:
    """Recently opened project directories, newest first, still on disk."""
    try:
        with open(RECENT_PROJECTS_FILE, "r", encoding="utf-8") as fh:
            items = json.load(fh)
    except Exception:
        return []
    out, seen = [], set()
    for p in items if isinstance(items, list) else []:
        p = str(p)
        if p in seen:
            continue
        seen.add(p)
        if os.path.isfile(os.path.join(p, "project.json")):
            out.append(p)
    return out[:15]


def _remember_project(path: str) -> None:
    """Put a project at the top of the recent list."""
    if not path:
        return
    path = os.path.abspath(path)
    items = [p for p in _load_recent_projects() if p != path]
    items.insert(0, path)
    try:
        with open(RECENT_PROJECTS_FILE, "w", encoding="utf-8") as fh:
            json.dump(items[:15], fh, indent=1)
    except Exception:
        pass                      # a history that cannot be saved is not an error


def _project_summary_line(path: str) -> str:
    """``name - N event(s) - modified`` for one project directory."""
    try:
        with open(os.path.join(path, "project.json"), "r", encoding="utf-8") as fh:
            man = json.load(fh)
    except Exception:
        return os.path.basename(path)
    name = str(man.get("name") or os.path.basename(path))
    n = man.get("n_events")
    if n is None:
        ed = os.path.join(path, "events")
        n = len([d for d in os.listdir(ed)
                 if os.path.isfile(os.path.join(ed, d, "event.json"))]) \
            if os.path.isdir(ed) else 0
    when = str(man.get("modified", ""))[:10]
    return f"{name}  —  {n} event(s)" + (f"  —  {when}" if when else "")


def find_projects(root: str, max_depth: int = SCAN_MAX_DEPTH,
                  limit: int = SCAN_MAX_HITS) -> List[str]:
    """Every project directory under ``root``, found by its ``project.json``.

    A project is identified by the manifest it contains, not by the ``.eqproj``
    suffix, because :meth:`LocationProject.open` accepts either and an analyst
    who renamed a folder should still find it here.

    The walk is depth-limited and skips hidden directories and the internals of
    projects it has already found; pointed at a home directory or a waveform
    archive it must not spend minutes descending into every event folder.
    """
    root = os.path.abspath(os.path.expanduser(str(root or "").strip() or "."))
    if not os.path.isdir(root):
        return []
    hits: List[str] = []
    base_depth = root.rstrip(os.sep).count(os.sep)

    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        if dirpath.rstrip(os.sep).count(os.sep) - base_depth >= max_depth:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames
                       if not d.startswith(".") and d not in
                       ("__pycache__", "node_modules", "site-packages")]
        if "project.json" in filenames:
            hits.append(dirpath)
            dirnames[:] = []            # do not descend into a project
        if len(hits) >= limit:
            break
    return sorted(hits)


def _adopt_project(ss: "LocationSession", proj: "LocationProject",
                   verb: str = "Opened") -> None:
    ss.project = proj
    ss.invalidate_engine()
    _remember_project(proj.path)
    st.success(f"{verb} **{proj.name}** — {len(proj.list_events())} event(s) "
               f"in `{proj.path}`")
    _rerun()


def is_project_dir(path: str) -> bool:
    try:
        return os.path.isfile(os.path.join(path, "project.json"))
    except OSError:
        return False


def _list_subdirectories(path: str, limit: int = 400):
    """Sub-folders of ``path``, projects first, with a flag for each.

    Returns ``(entries, error)`` where each entry is ``(name, full, is_proj)``.
    Hidden folders are skipped; an unreadable folder returns the reason rather
    than raising, because a browser that dies on one protected directory is
    worse than one that says it cannot look inside it.
    """
    try:
        names = os.listdir(path)
    except PermissionError:
        return [], "no permission to read that folder"
    except OSError as exc:
        return [], str(exc)

    out = []
    for name in sorted(names, key=str.lower):
        if name.startswith("."):
            continue
        full = os.path.join(path, name)
        try:
            if not os.path.isdir(full):
                continue
        except OSError:
            continue
        out.append((name, full, is_project_dir(full)))
        if len(out) >= limit:
            break
    out.sort(key=lambda e: (not e[2], e[0].lower()))
    return out, ""


def _browse_start_directory(ss: "LocationSession", recent) -> str:
    if ss.project is not None and ss.project.path:
        return os.path.dirname(os.path.abspath(ss.project.path))
    if recent:
        return os.path.dirname(recent[0])
    return os.path.expanduser("~")


def _project_browser(ss: "LocationSession", recent) -> None:
    """Walk the filesystem and open a project by clicking on it.

    A browser cannot hand Streamlit the path of a folder chosen in the
    operating system's file dialog -- an upload widget returns a file's
    *contents*, never where it came from, and a project is a directory rather
    than a file in any case.  So the navigation happens on the server: this
    lists the folders under wherever you are, marks the ones that are projects,
    and opens the one you pick.
    """
    key = "eq_browse_cwd"
    if key not in st.session_state:
        st.session_state[key] = _browse_start_directory(ss, recent)

    cwd = os.path.abspath(os.path.expanduser(st.session_state[key]))
    if not os.path.isdir(cwd):
        cwd = os.path.expanduser("~")
        st.session_state[key] = cwd

    # ---- quick jumps ------------------------------------------------------
    jumps = [("\U0001F3E0 Home", os.path.expanduser("~"))]
    app_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    jumps.append(("\U0001F4E6 Application folder", app_root))
    if recent:
        jumps.append(("\U0001F553 Last project's folder", os.path.dirname(recent[0])))
    cols = st.columns(len(jumps) + 1)
    if cols[0].button("⬆ Up", key="eq_browse_up", **_WB,
                      disabled=os.path.dirname(cwd) == cwd):
        st.session_state[key] = os.path.dirname(cwd)
        _rerun()
    for i, (label, target) in enumerate(jumps):
        if cols[i + 1].button(label, key=f"eq_browse_jump_{i}", **_WB):
            st.session_state[key] = target
            _rerun()

    # ---- where we are -----------------------------------------------------
    typed = st.text_input("Folder", value=cwd, key="eq_browse_path_input",
                          help="Type or paste a path to open it directly. "
                               "When the path is a project folder, the "
                               "Open button appears below.")
    if typed and os.path.abspath(os.path.expanduser(typed)) != cwd:
        candidate = os.path.abspath(os.path.expanduser(typed))
        if os.path.isdir(candidate):
            st.session_state[key] = candidate
            _rerun()
        else:
            st.error(f"No such folder: {typed}")

    # ---- this folder is itself a project ----------------------------------
    if is_project_dir(cwd):
        st.success(f"This folder **is** a project — {_project_summary_line(cwd)}")
        if st.button("\U0001F4C2 Open this project", type="primary",
                     key="eq_browse_open_cwd", **_WB):
            try:
                _adopt_project(ss, LocationProject.open(cwd))
            except Exception as exc:
                st.error(f"Could not open {cwd}: {exc}")

    # ---- what is inside ---------------------------------------------------
    entries, err = _list_subdirectories(cwd)
    if err:
        st.error(f"Cannot list this folder: {err}")
        return

    projects = [e for e in entries if e[2]]
    plain = [e for e in entries if not e[2]]

    if projects:
        st.markdown(f"**{len(projects)} project(s) here**")
        labels = [f"{name}   —   {_project_summary_line(full)}"
                  for name, full, _ in projects]
        choice = st.radio("Projects in this folder", labels, index=0,
                          key=f"eq_browse_proj_{cwd}",
                          label_visibility="collapsed")
        if st.button("\U0001F4C2 Open selected project", type="primary",
                     key="eq_browse_open_sel", **_WB):
            picked = projects[labels.index(choice)][1]
            try:
                _adopt_project(ss, LocationProject.open(picked))
            except Exception as exc:
                st.error(f"Could not open {picked}: {exc}")

    if plain:
        st.markdown(f"**Folders** ({len(plain)})")
        per_row = 4
        for start in range(0, min(len(plain), 60), per_row):
            row = plain[start:start + per_row]
            cc = st.columns(per_row)
            for i, (name, full, _isp) in enumerate(row):
                if cc[i].button(f"\U0001F4C1 {name}", key=f"eq_browse_cd_{full}",
                                **_WB):
                    st.session_state[key] = full
                    _rerun()
        if len(plain) > 60:
            st.caption(f"…and {len(plain) - 60} more; type a path above to "
                       "open it directly.")
    elif not projects:
        st.caption("No sub-folders here.")


def _open_project_panel(ss: "LocationSession") -> None:
    """Three ways to open a project: recent, found by scanning, or typed.

    Streamlit runs in a browser and cannot raise the operating system's file
    dialog, so "browse" has to mean something the server can do: remember where
    projects were opened from, and look for them on disk. Between the two, a
    path rarely has to be typed at all -- and after the first open, never.
    """
    st.markdown("<div class='eq-panel-header'>\U0001F4C2 Open Existing Project</div>",
                unsafe_allow_html=True)

    recent = _load_recent_projects()
    t_recent, t_pick, t_browse = st.tabs(
        [f"Recent ({len(recent)})", "Browse folders", "Search a folder tree"])

    # ---------------------------------------------------------------- recent
    with t_recent:
        if not recent:
            st.caption("No projects opened yet. Use **Find on disk** to look for "
                       "one, or **Type a path**; anything opened here is "
                       "remembered.")
        else:
            labels = [f"{_project_summary_line(p)}\n{p}" for p in recent]
            choice = st.radio("Recently opened", labels, index=0,
                              key="eq_recent_choice", label_visibility="collapsed")
            picked = recent[labels.index(choice)]
            c1, c2 = st.columns([2, 1])
            if c1.button("\U0001F4C2 Open this project", type="primary",
                         key="eq_open_recent", **_WB):
                try:
                    _adopt_project(ss, LocationProject.open(picked))
                except Exception as exc:
                    st.error(f"Could not open {picked}: {exc}")
            if c2.button("Forget", key="eq_forget_recent", **_WB):
                try:
                    keep = [p for p in recent if p != picked]
                    with open(RECENT_PROJECTS_FILE, "w", encoding="utf-8") as fh:
                        json.dump(keep, fh, indent=1)
                except Exception:
                    pass
                _rerun()

    # ------------------------------------------------------------- navigate
    with t_pick:
        st.caption(
            "Click through your folders and open the project you want. "
            "Folders holding a project are listed first and marked with what "
            "is in them."
        )
        _project_browser(ss, recent)

    # ---------------------------------------------------------------- search
    with t_browse:
        st.caption(
            "Point this at a folder and it looks for project directories inside "
            f"it, up to {SCAN_MAX_DEPTH} levels deep. A project is recognised by "
            "the `project.json` it contains, so a renamed folder is still found."
        )
        default_root = ""
        if ss.project is not None and ss.project.path:
            default_root = os.path.dirname(ss.project.path)
        elif recent:
            default_root = os.path.dirname(recent[0])
        else:
            default_root = os.path.expanduser("~")

        root = st.text_input("Folder to search", value=default_root,
                             key="eq_scan_root")
        b1, b2 = st.columns([1, 2])
        if b1.button("\U0001F50D Scan", key="eq_scan_go", **_WB):
            with st.spinner(f"Looking for projects under {root}…"):
                try:
                    st.session_state["eq_scan_hits"] = find_projects(root)
                    st.session_state["eq_scan_root_used"] = root
                except Exception as exc:
                    st.error(f"Could not scan that folder: {exc}")
                    st.session_state["eq_scan_hits"] = []
        b2.caption(f"Currently: `{os.path.abspath(os.path.expanduser(root or '.'))}`")

        hits = st.session_state.get("eq_scan_hits")
        if hits is not None:
            if not hits:
                st.warning(
                    f"No projects under `{st.session_state.get('eq_scan_root_used', root)}`. "
                    "Select a higher-level folder, or create a project on the left."
                )
            else:
                st.success(f"{len(hits)} project(s) found.")
                labels = [f"{_project_summary_line(p)}\n{p}" for p in hits]
                choice = st.radio("Projects found", labels, index=0,
                                  key="eq_scan_choice",
                                  label_visibility="collapsed")
                if st.button("\U0001F4C2 Open this project", type="primary",
                             key="eq_open_found", **_WB):
                    picked = hits[labels.index(choice)]
                    try:
                        _adopt_project(ss, LocationProject.open(picked))
                    except Exception as exc:
                        st.error(f"Could not open {picked}: {exc}")




def load_example(ss: "LocationSession") -> str:
    """Open the bundled Ridgecrest example as a temporary project.

    Loads the picked SAC files, the StationXML with responses and the analyst
    picks with their P polarities, and selects the southern-California model,
    so that every later tab, and the Moment Tensor and Focal Mechanism pages,
    can be used at once.  Returns a one-line summary.
    """
    from utils import examples

    proj = LocationProject(name="Example: " + examples.RIDGECREST_TITLE,
                           velocity_model=reference_model("socal"))
    stream, _log = load_waveforms([str(examples.RIDGECREST_SAC_DIR)])
    proj.stream = stream
    proj.merge_stations(stations_from_stream(stream))
    inv, _mlog = load_metadata([str(examples.RIDGECREST_XML)])
    if inv is not None:
        proj.inventory = inv
        proj.merge_stations(stations_from_inventory(inv), True)
    n_picks = _import_header_picks(proj, replace=True)
    proj.current_event_id = "38472279"
    ss.project = proj
    ss.invalidate_engine()
    ss.ingested_waveforms = ()
    ss.display_dirty = True
    if len(stream):
        ss.picker_state.reference_time = min(tr.stats.starttime for tr in stream)
    return (f"Loaded {len(stream)} traces from "
            f"{len({tr.stats.station for tr in stream})} stations, {n_picks} analyst "
            f"picks and the station responses; velocity model: southern California.")


def _apply_dp_transfer(ss: "LocationSession", payload: Dict[str, Any]) -> str:
    """Make the stream sent by Data Processing the current event.

    The picks arrive in the SAC headers (written by Data Processing before
    sending) and are read with the same routine as any picked SAC file; the
    StationXML loaded there, when there is one, supplies coordinates and
    responses.  Returns a one-line summary.
    """
    stream = payload["stream"].copy()
    if ss.project is None:
        ss.project = LocationProject(name="Temporary session",
                                     velocity_model=DEFAULT_MODEL())
    proj = ss.project
    proj.picks, proj.origins, proj.magnitudes = [], [], []
    proj.current_event_id = ""
    proj.stream = stream
    proj.merge_stations(stations_from_stream(stream))
    inv = payload.get("inventory")
    if inv is not None:
        try:
            proj.inventory = inv
            proj.merge_stations(stations_from_inventory(inv), True)
        except Exception:                                      # noqa: BLE001
            inv = None
    n_picks = _import_header_picks(proj, replace=True)
    ss.invalidate_engine()
    ss.ingested_waveforms = ()
    ss.display_dirty = True
    ss.mcmc_result = None
    if len(stream):
        ss.picker_state.reference_time = min(tr.stats.starttime for tr in stream)
    return (f"Received from Data Processing: {len(stream)} traces from "
            f"{len({tr.stats.station for tr in stream})} stations and {n_picks} picks"
            + ("." if inv is not None else
               "; no StationXML was loaded in Data Processing, so load the station "
               "metadata in the Data tab before locating."))


def _receive_from_data_processing(ss: "LocationSession") -> None:
    """Load a stream sent from Data Processing, without any further click.

    When the current event already holds waveforms, nothing is replaced
    silently: the page asks whether to load the new stream or keep the event.
    """
    msg = st.session_state.pop("loc_dp_msg", None)
    if msg:
        st.success("📥 " + msg)
    payload = st.session_state.get("dp_to_location")
    if not payload or payload.get("token") == ss.dp_received_token:
        return
    proj = ss.project
    busy = proj is not None and proj.stream is not None and len(proj.stream) > 0
    if not busy:
        st.success("📥 " + _apply_dp_transfer(ss, payload))
        ss.dp_received_token = payload["token"]
        return
    with st.container(border=True):
        st.info(f"Data Processing sent {len(payload['stream'])} waveforms and "
                f"{payload.get('n_picks', 0)} picks. The current event"
                + (f" ({proj.current_event_id})" if proj.current_event_id else "")
                + " already holds waveforms; save it first if you want to keep it.")
        c1, c2 = st.columns(2)
        if c1.button("Load the Data Processing waveforms", type="primary", key="loc_dp_accept"):
            st.session_state["loc_dp_msg"] = _apply_dp_transfer(ss, payload)
            ss.dp_received_token = payload["token"]
            _rerun()
        if c2.button("Keep the current event", key="loc_dp_ignore"):
            ss.dp_received_token = payload["token"]
            _rerun()


def _example_panel(ss: "LocationSession") -> None:
    from utils import examples

    if not examples.available("ridgecrest"):
        return
    ref = examples.reference("ridgecrest").get("catalog", {})
    body = (
        "32 broadband stations of the Southern California Seismic Network, with "
        "the analysts' P and S picks and P first motions already in the SAC "
        "headers, and the instrument responses.  It opens as a temporary "
        "project: go to **Locate** and press *Locate*, then **Magnitude**.  The "
        "same event is then ready on the Moment Tensor and Focal Mechanism pages.\n\n"
        f"Catalogue answer to compare with: {ref.get('latitude', 0):.4f} N, "
        f"{abs(ref.get('longitude', 0)):.4f} W, depth {ref.get('depth_km', 0):.1f} km, "
        f"M{ref.get('mag_type', 'w')[-1:]} {ref.get('magnitude', 0):.2f} "
        "(SCSN).  With the default settings this application locates it 0.7 km "
        "from that epicentre, at 10.9 km depth."
    )
    if examples.example_box("eq_example_load", examples.RIDGECREST_TITLE, body,
                            "📥 Open the example event"):
        try:
            msg = load_example(ss)
            st.session_state["eq_example_msg"] = msg
            _rerun()
        except Exception as exc:
            st.error(f"The example could not be loaded: {exc}")
    msg = st.session_state.pop("eq_example_msg", None)
    if msg:
        st.success(msg)


def _tab_project(ss: LocationSession) -> None:
    st.caption(
        "A project is a directory on disk holding the velocity model, the station "
        "table, every located event with the waveforms it was located from, and "
        "a catalogue. Standard JSON, CSV, StationXML and MiniSEED ensure longevity."
    )

    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            st.markdown("<div class='eq-panel-header'>📁 Create New Project</div>", unsafe_allow_html=True)
            with st.form("create_project"):
                parent = st.text_input("Parent directory",
                                       value=os.path.expanduser("~"))
                name = st.text_input("Project name", value="My network")
                author = st.text_input("Analyst name", value="")
                desc = st.text_area("Description", value="", height=70)
                if st.form_submit_button("Create project", type="primary", use_container_width=True):
                    try:
                        proj = LocationProject.create(parent, name, author, desc,
                                                      velocity_model=DEFAULT_MODEL())
                        _adopt_project(ss, proj, verb="Created")
                    except Exception as exc:
                        st.error(f"Could not create project: {exc}")

    with right:
        with st.container(border=True):
            _open_project_panel(ss)

    _example_panel(ss)

    proj = ss.project
    if proj is None:
        st.markdown(
            """
            <div class="eq-callout">
                <strong>Temporary Session:</strong> You can work directly without a permanent project on disk.
                Waveforms and picks can be loaded in the <strong>Data</strong> tab, but results are not retained after the page is reloaded.
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Work without a project (Temporary Session)", type="primary"):
            ss.project = LocationProject(name="Temporary session",
                                         velocity_model=DEFAULT_MODEL())
            _rerun()
        return

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>📊 Active Project Overview</div>", unsafe_allow_html=True)
        s = proj.summary()
        cols = st.columns(5)
        cols[0].metric("Stations", s["stations"])
        cols[1].metric("Events saved", s["events"])
        cols[2].metric("Velocity model", s["velocity_model"] or "—")
        cols[3].metric("Format", s["format_version"])
        cols[4].metric("Modified", (s["modified"] or "")[:10] or "—")
        if s["stations_without_coordinates"]:
            st.warning(f"{s['stations_without_coordinates']} station(s) have no "
                       f"coordinates and cannot be used for location. Load metadata "
                       f"in the **Data** tab or edit the station table there.")
        st.caption(f"Path: `{proj.path or 'Temporary session (in-memory only)'}`")

        c1, c2, c3 = st.columns([1.2, 2, 1.2])
        if c1.button("💾 Save event", **_WB, disabled=not proj.path):
            try:
                eid = proj.save_event()
                st.success(f"Saved event {proj.current_event_id} to {eid}")
            except Exception as exc:
                st.error(f"Save failed: {exc}")
        # The box is bound to a key and re-seeded whenever the project's event
        # changes underneath it.  Passing `value=` to an unkeyed widget looks
        # equivalent and is not: Streamlit keeps the widget's own last value,
        # so after loading a saved event the box still held the previous id and
        # the line below wrote that stale id straight back over the one just
        # loaded.
        _eid_key, _eid_shadow = "eq_event_id_input", "eq_event_id_shadow"
        if st.session_state.get(_eid_shadow) != proj.current_event_id:
            st.session_state[_eid_key] = (proj.current_event_id
                                          or proj.suggest_event_id())
            st.session_state[_eid_shadow] = proj.current_event_id
        new_id = c2.text_input("Event ID", key=_eid_key,
                               label_visibility="collapsed")
        if new_id and new_id != proj.current_event_id:
            proj.current_event_id = new_id
            st.session_state[_eid_shadow] = new_id
        if c3.button("🆕 Start new event", **_WB):
            proj.picks = []
            proj.origins = []
            proj.magnitudes = []
            proj.stream = None
            proj.current_event_id = ""
            ss.display_dirty = True
            _rerun()

    with st.expander("Project history log"):
        st.code("\n".join(proj.history[-40:]) or "(empty)")


# ==========================================================================
#  Data tab
# ==========================================================================
def _tab_data(ss: LocationSession) -> None:
    proj = _require_project(ss)
    if proj is None:
        return

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>🌊 Ingest Waveform Channels</div>", unsafe_allow_html=True)
        st.caption("MiniSEED, SAC, GSE2, full SEED and ZIP archives are accepted; "
                   "formats are auto-detected. Streams are merged safely and sorted by station/channel.")
        c1, c2 = st.columns([2, 1])
        with c1:
            up = st.file_uploader("Upload waveform files",
                                  accept_multiple_files=True, key="wf_upload")
        with c2:
            folder = st.text_input("…or read a directory / file path on this machine",
                                   value="", key="wf_folder")
        def _sig(files, path):
            items = [(getattr(f, "name", "?"), getattr(f, "size", 0)) for f in (files or [])]
            if path:
                items.append((path, -1))
            return tuple(sorted(items))

        wave_sig = _sig(up, folder.strip())
        b1, b2, b3 = st.columns(3)
        reload_wave = b1.button("Reload waveforms", **_WB)
        append_wave = b2.button("Append to current stream", **_WB)
        if b3.button("Clear waveforms", **_WB):
            proj.stream = None
            ss.ingested_waveforms = ()
            ss.display_dirty = True
            _rerun()

        # Files are read the moment they are attached -- no hunting for a button.
        if wave_sig and (wave_sig != ss.ingested_waveforms or reload_wave):
            sources = list(up or [])
            if folder.strip():
                sources.append(folder.strip())
            with st.spinner("Reading waveforms…"):
                stream, log = load_waveforms(sources)
            ss.ingested_waveforms = wave_sig
            if len(stream):
                proj.stream = stream
                ss.display_dirty = True
                added = proj.merge_stations(stations_from_stream(stream))
                ss.picker_state.reference_time = min(tr.stats.starttime for tr in stream)
                st.success(f"Loaded {len(stream)} traces from "
                           f"{len({tr.stats.station for tr in stream})} station(s)"
                           + (f"; {added} station record(s) taken from the "
                              f"waveform headers." if added else "."))
            else:
                st.error("No traces could be read from those files.")
            for line in log:
                st.caption(line)

        if append_wave and (up or folder.strip()):
            sources = list(up or [])
            if folder.strip():
                sources.append(folder.strip())
            stream, log = load_waveforms(sources)
            if len(stream) and proj.stream is not None:
                proj.stream += stream
                proj.stream.sort(keys=["network", "station", "location", "channel"])
                proj.merge_stations(stations_from_stream(stream))
                ss.display_dirty = True
                st.success(f"Appended {len(stream)} traces.")

        if proj.stream is not None and len(proj.stream):
            with st.expander(f"Stream inventory ({len(proj.stream)} traces)", expanded=False):
                rows = []
                for tr in proj.stream:
                    rows.append({
                        "id": tr.id, "start (UTC)": str(tr.stats.starttime),
                        "end (UTC)": str(tr.stats.endtime),
                        "npts": tr.stats.npts, "sampling (Hz)": round(tr.stats.sampling_rate, 4),
                        "duration (s)": round(tr.stats.npts * tr.stats.delta, 2),
                    })
                st.dataframe(pd.DataFrame(rows), **_W, height=260)

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>📡 Station Metadata & Coordinates</div>", unsafe_allow_html=True)
        st.caption("StationXML or dataless SEED gives coordinates and instrument "
                   "responses (required for Mw/ML). A plain CSV of coordinates is enough for location alone.")
        m1, m2 = st.columns([2, 1])
        with m1:
            meta_up = st.file_uploader("StationXML / dataless SEED / RESP / SAC-PZ",
                                       accept_multiple_files=True, key="meta_upload")
            table_up = st.file_uploader("…or a station table (CSV / text)",
                                        accept_multiple_files=False, key="table_upload")
        with m2:
            meta_path = st.text_input("…or a path on this machine", value="", key="meta_path")
            overwrite = _toggle("Overwrite existing station entries", value=False)

        meta_sig = _sig(meta_up, meta_path.strip()) + _sig(
            [table_up] if table_up is not None else [], "")
        reload_meta = st.button("Reload metadata", **_WB)

        if meta_sig and (meta_sig != ss.ingested_metadata or reload_meta):
            ss.ingested_metadata = meta_sig
            loaded, msgs = 0, []
            if meta_up or meta_path.strip():
                srcs = list(meta_up or [])
                if meta_path.strip():
                    srcs.append(meta_path.strip())
                with st.spinner("Reading station metadata…"):
                    inv, log = load_metadata(srcs)
                msgs.extend(log)
                if inv is not None:
                    proj.inventory = inv if proj.inventory is None else proj.inventory + inv
                    loaded += proj.merge_stations(stations_from_inventory(inv), overwrite)
            if table_up is not None:
                loaded += proj.merge_stations(stations_from_table(table_up), overwrite)
            if loaded:
                st.success(f"{loaded} station record(s) added or completed from metadata. "
                           f"StationXML coordinates override anything read from "
                           f"waveform headers.")
                if proj.path:
                    proj.save()
            else:
                st.warning("The files were read but no station information came out of "
                           "them. Check the captions below.")
            for line in msgs:
                st.caption(line)

        # Persistent status, so it is never ambiguous whether an inventory is loaded.
        if proj.inventory is not None:
            n_net = len(proj.inventory)
            n_sta = sum(len(net) for net in proj.inventory)
            n_resp = sum(1 for s_ in proj.stations.values()
                         if (s_.meta or {}).get("has_response"))
            st.success(f"Inventory loaded: {n_sta} station(s) in {n_net} network(s); "
                       f"{n_resp} with instrument responses "
                       f"{'— Mw and ML available.' if n_resp else '— responses missing, Mw and ML unavailable.'}")
        else:
            st.info("No instrument metadata loaded yet. Location works from "
                    "coordinates alone, but Mw and ML need responses.")

        if proj.stations:
            with_data = proj.stations_with_data()
            n_all, n_data = len(proj.stations), len(with_data)
            hdr = st.columns([3, 2])
            hdr[0].markdown("##### Station table")
            show_all = hdr[1].checkbox(
                f"Show whole inventory ({n_all})", value=False,
                help="By default only stations that have waveforms loaded or picks "
                     "made on them are listed. The rest of the inventory is kept "
                     "and will appear as soon as data arrives for them.")
            shown = proj.stations if show_all else with_data
            st.caption(
                f"Showing {len(shown)} of {n_all} station(s)"
                + ("" if show_all else f" — those with data or picks.")
                + "  Edit coordinates, elevations, and corrections directly. "
                  "Unticking **use** removes a station from calculations without deleting picks.")
            rows = []
            for code in sorted(shown):
                s = shown[code]
                rows.append({
                    "code": s.code, "net": s.network,
                    "lat": s.latitude, "lon": s.longitude,
                    "elev_m": s.elevation_m, "burial_m": s.burial_m,
                    "dtP_s": s.corrections_s.get("P", 0.0),
                    "dtS_s": s.corrections_s.get("S", 0.0),
                    "ML_corr": s.magnitude_corrections.get("ML", 0.0),
                    "use": bool(s.use),
                    "source": s.source,
                    "channels": ",".join(s.channels),
                })
            df = pd.DataFrame(rows)
            edited = st.data_editor(df, **_WE, height=300,
                                    key="station_editor",
                                    disabled=["code", "source", "channels"])
            if st.button("Apply station edits"):
                for _i, r in edited.iterrows():
                    s = proj.stations.get(str(r["code"]))
                    if s is None:
                        continue
                    moved = (abs(s.latitude - float(r["lat"])) > 1e-9
                             or abs(s.longitude - float(r["lon"])) > 1e-9)
                    s.network = str(r["net"])
                    s.latitude = float(r["lat"])
                    s.longitude = float(r["lon"])
                    s.elevation_m = float(r["elev_m"])
                    s.burial_m = float(r["burial_m"])
                    s.corrections_s["P"] = float(r["dtP_s"])
                    s.corrections_s["S"] = float(r["dtS_s"])
                    s.magnitude_corrections["ML"] = float(r["ML_corr"])
                    s.use = bool(r["use"])
                    if moved:
                        s.source = "manual"
                if proj.path:
                    proj.save()
                ss.invalidate_engine()
                st.success("Station table updated.")

            bad = [c for c in proj.stations_without_coordinates() if c in with_data]
            if bad:
                st.warning(
                    "No coordinates for stations that carry data: "
                    + ", ".join(sorted(bad)[:20]) + (" …" if len(bad) > 20 else "")
                    + ". These cannot be used until coordinates are supplied.")

    with st.container(border=True):
        _velocity_model_editor(ss, proj)


def _velocity_model_editor(ss: LocationSession, proj: LocationProject) -> None:
    st.markdown("#### Velocity model")
    st.caption("Layer tops, P and S velocity. Density is filled from Brocher (2005) "
               "when not supplied and is used by the moment calculation, so it "
               "should be specified whenever it is known.")
    _m = proj.velocity_model
    if _m is not None:
        _cite = (_m.meta or {}).get("citation")
        _moho = _m.moho_depth_km()
        st.info(
            f"**Active model:** {_m.name} — {_m.n_layers} layers, "
            + (f"Moho at {_moho:.1f} km" if _moho else "no Moho identified")
            + (f"\n\n{_cite}" if _cite else "")
        )
    model = proj.velocity_model or DEFAULT_MODEL()

    tabs = st.tabs(["Edit", "Presets", "Upload", "Paste", "Profile"], key="loc_vmodel_tabs")
    with tabs[0]:
        df = pd.DataFrame(model.as_layer_records())[
            ["top_km", "vp_kms", "vs_kms", "rho_gcm3"]]
        edited = st.data_editor(df, num_rows="dynamic", **_WE,
                                key="vm_editor")
        name = st.text_input("Model name", value=model.name)
        if st.button("Apply model", type="primary"):
            try:
                layers = [
                    {"depth_km": float(r["top_km"]), "vp_kms": float(r["vp_kms"]),
                     "vs_kms": float(r["vs_kms"]), "rho_gcm3": float(r["rho_gcm3"])}
                    for _i, r in edited.iterrows()
                    if np.isfinite(r["top_km"]) and np.isfinite(r["vp_kms"])
                ]
                proj.velocity_model = model_from_dict({"name": name, "layers": layers})
                ss.invalidate_engine()
                if proj.path:
                    proj.save()
                st.success(f"Model '{name}' applied "
                           f"({proj.velocity_model.n_layers} layers).")
            except Exception as exc:
                st.error(f"Invalid model: {exc}")

    with tabs[1]:
        presets = _preset_models()
        choice = st.selectbox("Preset", list(presets))
        entry = presets[choice]
        st.dataframe(pd.DataFrame(entry["layers"]), **_W)
        st.markdown(f"**Applicability.** {entry['applicability']}")
        st.caption(f"Source: {entry['citation']}")
        if entry["kind"] == "generic":
            st.warning(
                "This is a plausible starting stack, not a published model. "
                "Replace it with a locally calibrated model — a minimum 1-D "
                "model derived from your own network (Kissling et al. 1994) "
                "will outperform any global model for locally recorded events."
            )
        if st.button("Load preset", type="primary"):
            proj.velocity_model = reference_model(entry["key"])
            ss.invalidate_engine()
            if proj.path:
                proj.save()
            st.success(f"Loaded {entry['name']}.")
            _rerun()

    with tabs[2]:
        f = st.file_uploader("Model file: `depth_km vp vs [rho]` per line",
                             type=["txt", "dat", "csv", "vel", "nd", "tvel"],
                             key="vm_file")
        if f is not None and st.button("Load model file"):
            try:
                proj.velocity_model = _parse_model_text(
                    bytes(f.getbuffer()).decode("utf-8", "replace"), f.name)
                ss.invalidate_engine()
                st.success(f"Loaded {f.name}.")
            except Exception as exc:
                st.error(str(exc))

    with tabs[3]:
        txt = st.text_area("Paste `depth_km vp vs [rho]` rows", height=160)
        if st.button("Parse pasted model") and txt.strip():
            try:
                proj.velocity_model = _parse_model_text(txt, "pasted model")
                ss.invalidate_engine()
                st.success("Model parsed.")
            except Exception as exc:
                st.error(str(exc))

    with tabs[4]:
        m = proj.velocity_model
        if m is not None:
            z = np.linspace(0, m.max_useful_depth_km(), 400)
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=m.velocity_at(z, "P"), y=z, mode="lines",
                                     name="Vp", line=dict(color=plots.PALETTE["p_phase"],
                                                          width=2, shape="hv")))
            fig.add_trace(go.Scatter(x=m.velocity_at(z, "S"), y=z, mode="lines",
                                     name="Vs", line=dict(color=plots.PALETTE["s_phase"],
                                                          width=2, shape="hv")))
            fig.update_yaxes(autorange="reversed", title="depth (km)")
            fig.update_xaxes(title="velocity (km/s)")
            fig.update_layout(height=430, template="plotly_white",
                              margin=dict(l=60, r=20, t=30, b=50))
            st.plotly_chart(fig, **_WP)
            moho = m.moho_depth_km()
            st.caption(f"Vp/Vs by layer: "
                       + ", ".join(f"{v:.2f}" for v in m.vpvs())
                       + (f" · Moho identified at {moho:.1f} km" if moho else
                          " · no Moho identified (no interface below 15 km with Vp ≥ 7.6)"))


def _preset_models() -> Dict[str, Dict[str, Any]]:
    """Presets, keyed by display label, from the cited reference registry."""
    order = ["iasp91", "ak135", "prem_continental",
             "arabian_shield_rodgers1999", "arabian_platform_rodgers1999",
             "gulf_of_aqaba_alamri", "socal",
             "continental_generic", "oceanic_generic", "rift_generic",
             "arabian_shield"]
    out: Dict[str, Dict[str, Any]] = {}
    badge = {"global": "global reference",
             "regional": "regional, published",
             "generic": "generic, not published"}
    for key in order:
        e = REFERENCE_MODELS.get(key)
        if not e:
            continue
        out[f"{e['name']}  ·  {badge.get(e['kind'], e['kind'])}"] = dict(e, key=key)
    return out


def _parse_model_text(text: str, name: str) -> LayeredVelocityModel:
    layers = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s[0] in "#;%/" or not any(ch.isdigit() for ch in s):
            continue
        parts = [p for p in s.replace(",", " ").split() if p]
        try:
            vals = [float(p) for p in parts[:4]]
        except ValueError:
            continue
        if len(vals) < 2:
            continue
        rec = {"depth_km": vals[0], "vp_kms": vals[1]}
        if len(vals) >= 3:
            rec["vs_kms"] = vals[2]
        if len(vals) >= 4:
            rec["rho_gcm3"] = vals[3]
        layers.append(rec)
    if len(layers) < 2:
        raise ValueError("could not read at least two layers from the text")
    return model_from_dict({"name": name, "layers": layers})


# ==========================================================================
#  Pick tab
# ==========================================================================
def _tab_pick(ss: LocationSession) -> None:
    proj = _require_project(ss)
    if proj is None:
        return
    if proj.stream is None or len(proj.stream) == 0:
        saved = proj.list_events() if proj.path else []
        if saved:
            st.info(
                "No waveforms in the working session yet. Load them in the "
                "**Data** tab, or bring in one of this project's saved events "
                "\u2014 its picks and waveforms come with it."
            )
            c1, c2 = st.columns([3, 1])
            default = proj.current_event_id if proj.current_event_id in saved else saved[0]
            pick_eid = c1.selectbox("Saved event", saved,
                                    index=saved.index(default),
                                    key="eq_pick_load_event")
            if c2.button("\U0001F4C2 Load", type="primary",
                         key="eq_pick_load_btn", **_WB):
                try:
                    proj.load_event(pick_eid, load_waveforms=True)
                except Exception as exc:
                    st.error(f"Could not load {pick_eid}: {exc}")
                else:
                    if proj.stream is None or not len(proj.stream):
                        st.error(
                            f"{pick_eid} was saved without waveforms, so there "
                            "is nothing to pick on. Its picks are loaded; load "
                            "the waveforms in the **Data** tab to see them."
                        )
                    else:
                        ss.display_dirty = True
                        ss.invalidate_engine()
                        _rerun()
        else:
            st.info("Load waveforms in the **Data** tab first.")
        return

    state = ss.picker_state
    if state.reference_time is None:
        state.reference_time = min(tr.stats.starttime for tr in proj.stream)

    ctrl, work = st.columns([1, 3.6])

    with ctrl:
        with st.container(border=True):
            st.markdown("<div class='eq-panel-header'>🎯 Arrival & Phase</div>", unsafe_allow_html=True)

            # Phase Picking Mode (Figure 3)
            st.markdown("<div style='font-size:0.82rem; font-weight:600; color:var(--eq-text-primary); margin-bottom:4px;'>Phase Picking Mode</div>", unsafe_allow_html=True)
            col_p, col_s = st.columns(2)
            is_p = (state.active_phase == "P")
            is_s = (state.active_phase == "S")
            if col_p.button("P", type="primary" if is_p else "secondary", use_container_width=True, key="pick_phase_p"):
                state.active_phase = "P"
                st.session_state["pick_other_phase"] = "-- Choose --"
                _rerun()
            if col_s.button("S", type="primary" if is_s else "secondary", use_container_width=True, key="pick_phase_s"):
                state.active_phase = "S"
                st.session_state["pick_other_phase"] = "-- Choose --"
                _rerun()

            other_phases = ["-- Choose --", "Pg", "Pn", "Sg", "Sn", "PmP", "SmS"]
            cur_other_idx = other_phases.index(state.active_phase) if state.active_phase in other_phases[1:] else 0
            chosen_other = st.selectbox("Or Other Phase", other_phases, index=cur_other_idx, key="pick_other_phase")
            if chosen_other != "-- Choose --" and chosen_other != state.active_phase:
                state.active_phase = chosen_other
                _rerun()

            # Polarity (Figure 4)
            pol_opts = ["+ (Up / Comp)", "− (Down / Dilat)", "? (Undetermined)"]
            pol_map_to_idx = {"+": 0, "-": 1, "?": 2}
            pol_map_from_idx = {0: "+", 1: "-", 2: "?"}
            cur_pol_idx = pol_map_to_idx.get(state.active_polarity, 2)
            chosen_pol = st.selectbox("Polarity", pol_opts, index=cur_pol_idx, key="sb_polarity")
            state.active_polarity = pol_map_from_idx[pol_opts.index(chosen_pol)]

            # Onset (Box like Polarity)
            onset_opts = ["e (Emergent)", "i (Impulsive)", "q (Questionable)"]
            onset_map_to_idx = {"e": 0, "i": 1, "q": 2}
            onset_map_from_idx = {0: "e", 1: "i", 2: "q"}
            cur_onset_idx = onset_map_to_idx.get(state.active_onset, 0)
            chosen_onset = st.selectbox("Onset", onset_opts, index=cur_onset_idx, key="sb_onset")
            state.active_onset = onset_map_from_idx[onset_opts.index(chosen_onset)]

            # Weight (Figure 4)
            weight_labels = {
                0: "0 (±0.02s - 100%)",
                1: "1 (±0.05s - 75%)",
                2: "2 (±0.10s - 50%)",
                3: "3 (±0.20s - 25%)",
                4: "4 (excluded - 0%)",
            }
            state.active_weight = st.selectbox(
                "Weight", [0, 1, 2, 3, 4],
                index=[0, 1, 2, 3, 4].index(state.active_weight),
                format_func=lambda w: weight_labels.get(w, str(w)),
                key="sb_weight")

            state.refine_onset_aic = _toggle(
                "Refine onset (AIC)", value=state.refine_onset_aic,
                help="Re-reads onset with Akaike Information Criterion inside the click resolution window (~10 ms, Maeda 1985).")
            state.snap_to_extremum = _toggle(
                "Snap to extremum", value=state.snap_to_extremum,
                help="Useful when reading first-motion polarity; leave off for onset timing.")

        with st.container(border=True):
            st.markdown("<div class='eq-panel-header'>🖥️ Display Settings</div>", unsafe_allow_html=True)
            state.traces_per_page = st.slider("Traces per page", 1, 12,
                                              state.traces_per_page)
            state.components = st.selectbox("Components", ["all", "Z", "horizontal"],
                                            index=["all", "Z", "horizontal"]
                                            .index(state.components))
            sort_opts = ["station", "channel", "distance", "azimuth"]
            state.sort_by = st.selectbox("Order traces by", sort_opts,
                                         index=sort_opts.index(state.sort_by))
            state.normalise = st.selectbox("Amplitude scaling",
                                           ["per-trace", "global"],
                                           index=["per-trace", "global"]
                                           .index(state.normalise))
            state.gain = st.slider("Gain", 0.2, 8.0, float(state.gain), 0.1)
            state.show_sibling_picks = _toggle(
                "Echo picks on other components",
                value=state.show_sibling_picks,
                help="Draws arrivals solid on picked component and dotted on sibling channels.")
            state.show_uncertainty = _toggle("Shade pick uncertainty",
                                             value=state.show_uncertainty)
            state.show_theoretical = _toggle("Show predicted arrivals",
                                             value=state.show_theoretical,
                                             help="Travel times from current solution and velocity model.")

        with st.expander("🎛️ Filter & Output (display only)", expanded=False):
            state.filter_type = st.selectbox(
                "Type", ["bandpass", "highpass", "lowpass", "none"],
                index=["bandpass", "highpass", "lowpass", "none"].index(state.filter_type))
            if state.filter_type in ("bandpass", "highpass"):
                state.freqmin = st.number_input("f min (Hz)", 0.01, 100.0,
                                                float(state.freqmin), 0.1)
            if state.filter_type in ("bandpass", "lowpass"):
                state.freqmax = st.number_input("f max (Hz)", 0.02, 200.0,
                                                float(state.freqmax), 0.5)
            state.zerophase = _toggle("Zero-phase (no onset shift)", value=state.zerophase)
            state.output = st.selectbox("Show as", ["raw", "velocity", "displacement"],
                                        index=["raw", "velocity", "displacement"]
                                        .index(state.output))
            if proj.inventory is not None:
                state.remove_response = _toggle("Remove instrument response",
                                                value=state.remove_response)
            if st.button("Apply display settings", **_WB, type="primary"):
                ss.display_dirty = True

        with st.expander("📥 Picks already in the SAC headers", expanded=False):
            st.caption(
                "Reads a/ka (P, with a first motion such as 'PU'/'PD' or user7 = +1/-1), "
                "t0/kt0 (S), their uncertainties (user5/user6) and onsets "
                "(kuser1/kuser2) from the loaded waveforms, for example files written by the "
                "Export tab, by Data Processing's PPK picker or by tools/locate_year.py. "
                "One P (taken from the "
                "vertical, where the first motion is defined) and one S per station.")
            hdr_replace = _toggle("Replace existing picks", value=False, key="eq_hdr_replace")
            if st.button("Import header picks", **_WB, key="eq_hdr_import",
                         disabled=proj.stream is None):
                n = _import_header_picks(proj, replace=hdr_replace)
                if n:
                    st.success(f"Imported {n} pick(s) from the SAC headers.")
                    _rerun()
                else:
                    st.warning("No P or S picks were found in the SAC headers.")

        with st.expander("🤖 Automatic phase picking", expanded=False):
            choices = []
            if _seisbench_available():
                choices += ["PhaseNet", "EQTransformer", "GPD", "EQTP (picks + P polarity)"]
            choices += [AUTO_TWO_PASS, AUTO_ONE_PASS, AUTO_LEGACY_P]
            _default = ("EQTP (picks + P polarity)" if "EQTP (picks + P polarity)" in choices
                        else AUTO_TWO_PASS)
            auto_engine = st.selectbox(
                "Picker", choices, index=choices.index(_default), key="eq_auto_engine",
                format_func=lambda o: _PICKER_LABELS.get(o, o),
                help="EQTP (picks and P polarity) is selected by default; without "
                     "SeisBench the two-pass STA/LTA with AIC picker is. The two "
                     "STA/LTA with AIC pickers are those used by this application's "
                     "batch driver, so choose one of them for an event that must be "
                     "picked exactly as in a batch. Every trace of the event is picked.")
            st.caption(_AUTO_DETECTOR_NOTES.get(auto_engine, ""))

            if auto_engine in _DL_ENGINES:
                thr = st.slider("Detection threshold", 0.05, 0.95, 0.3, 0.05,
                                key="eq_auto_thr")
                default_w = "ncedc" if auto_engine.startswith("EQTP") else "original"
                st.text_input(
                    "Pretrained weights", value=default_w, key="eq_auto_weights",
                    help="SeisBench weight set, for example original, stead, instance, ethz, "
                         "geofon, scedc (EQTP: ncedc). Which suits this network best is an "
                         "empirical question; compare them against reviewed picks.")
                st.number_input(
                    "Batch size (memory)", min_value=1, max_value=256, value=16, step=1,
                    key="eq_auto_batch",
                    help="Windows processed at once. Reduce it if the application terminates "
                         "during picking because memory is exhausted: EQTP needs about 5 GB at 256 but "
                         "about 1.4 GB at 16. It does not change the picks.")
            else:
                thr = 0.3
            if not _seisbench_available():
                st.caption(
                    "PhaseNet, EQTransformer, GPD and EQTP appear in this list when "
                    "`seisbench` is installed. It is part of `requirements.txt`: "
                    "run `pip install -r requirements.txt` in the environment "
                    "that runs the application. The pickers download their "
                    "trained weights on first use, so that machine needs "
                    "network access."
                )
            replace = _toggle("Replace existing automatic picks", value=True,
                              key="eq_auto_replace")
            if st.button("Run automatic phase picking", **_WB, key="eq_auto_run"):
                _run_auto_picker(ss, proj, auto_engine, thr, replace)

        with st.expander("📖 Picking Guide & Shortcuts", expanded=False):
            st.markdown(
                """
                - **Clicking:** Click a trace to place a pick. Clicking again on the same station and phase replaces it.
                - **AIC Onset:** When enabled, arrival timing is re-read using Akaike Information Criterion inside the click window (~10 ms, Maeda 1985).
                - **Navigation:** Mouse wheel zooms about cursor; double-click resets view.
                - **Sibling Channels:** Arrivals are echoed as dotted lines on other components of the same station.
                - **Wadati Check:** A Wadati diagram at the bottom plots S−P vs P travel time to spot mis-picks immediately.
                """
            )

    with work:
        if ss.display_dirty or ss.display_stream is None:
            with st.spinner("Applying display processing…"):
                ss.display_stream, ss.display_log = picker.prepare_display_stream(
                    proj.stream, state, proj.inventory)
            ss.display_dirty = False

        eng = ss.engine()
        origin = proj.origins[0] if proj.origins else None
        theoretical = {}
        if state.show_theoretical and origin is not None and eng is not None:
            theoretical = _theoretical_cached(ss, eng, origin, proj.stations)

        ordered_all = picker.order_traces(
            ss.display_stream, state, proj.stations, origin)
        n_pages = max(1, int(np.ceil(len(ordered_all) / state.traces_per_page)))
        state.page = int(np.clip(state.page, 1, n_pages))
        start_idx = (state.page - 1) * state.traces_per_page
        visible = ordered_all[start_idx : start_idx + state.traces_per_page]

        tmin = min(float(tr.stats.starttime - state.reference_time) for tr in proj.stream)
        tmax = max(float(tr.stats.endtime - state.reference_time) for tr in proj.stream)

        filter_chip_text = " · ".join(ss.display_log) if ss.display_log else "raw"

        # Bounded Waveform Panel
        with st.container(border=True):
            # Panel Header Bar
            h_left, h_right = st.columns([2.5, 1.5])
            with h_left:
                st.markdown(
                    f"<div style='display:flex; align-items:center; gap:0.6rem; padding:0.15rem 0;'>"
                    f"<strong style='font-size:0.92rem; color:var(--eq-text-primary);'>📈 Waveforms</strong>"
                    f"<span class='eq-pill-badge active'>Page {state.page} / {n_pages}</span>"
                    f"<span class='eq-chip' title='Display filter'>🏷️ {filter_chip_text}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with h_right:
                _manual_pick_popover(ss, proj, state, visible)

            # Callbacks for action buttons to avoid Streamlit widget mutation errors
            def _cb_full_view():
                state.t_start = None
                state.t_end = None
                state.uirevision = f"view-{time.time()}"
                st.session_state["cut_wf_active"] = False

            def _cb_refine_last():
                last = max((p for p in proj.picks if p.time is not None),
                           key=lambda p: p.time, default=None)
                if last is not None:
                    c = float(last.time - state.reference_time)
                    state.t_start = max(float(tmin), c - 3.0)
                    state.t_end = min(float(tmax), c + 3.0)
                    state.uirevision = f"view-{time.time()}"
                    st.session_state["cut_wf_active"] = True
                    st.session_state["cut_start_input"] = float(state.t_start)
                    st.session_state["cut_end_input"] = float(state.t_end)
                else:
                    st.session_state["_refine_no_pick"] = True

            # Toolbar row: Cut waveform, Separator, Full view, Mouse drag, Refine last (all on the same line, matching Figure 4)
            col_cut, col_sep, col_full, col_drag, col_refine, col_space = st.columns(
                [2.0, 0.05, 0.9, 1.5, 1.1, 1.5],
                vertical_alignment="bottom",
            )
            with col_cut:
                cut_enabled = st.checkbox(
                    "Cut Waveform",
                    value=bool(st.session_state.get("cut_wf_active", False) or (state.t_start is not None or state.t_end is not None)),
                    key="cut_wf_active",
                )
                cs1, cs2 = st.columns(2)
                default_start = float(state.t_start) if state.t_start is not None else float(tmin)
                default_end = float(state.t_end) if state.t_end is not None else min(float(tmax), float(tmin) + 30.0)
                start_s = cs1.number_input(
                    "Start (s)",
                    min_value=float(tmin),
                    max_value=float(tmax),
                    value=default_start,
                    step=1.0,
                    format="%.2f",
                    disabled=not cut_enabled,
                    key="cut_start_input",
                )
                end_s = cs2.number_input(
                    "End (s)",
                    min_value=float(tmin),
                    max_value=float(tmax),
                    value=default_end,
                    step=1.0,
                    format="%.2f",
                    disabled=not cut_enabled,
                    key="cut_end_input",
                )

            with col_sep:
                st.markdown("<div style='border-left: 1px solid var(--eq-border); height: 38px; margin: 0 auto 2px auto;'></div>", unsafe_allow_html=True)

            with col_full:
                st.button(
                    "Full view",
                    on_click=_cb_full_view,
                    use_container_width=True,
                    key="btn_full_view",
                )

            with col_drag:
                state.dragmode = st.radio(
                    "Mouse drag",
                    ["pan", "zoom"],
                    index=0 if state.dragmode == "pan" else 1,
                    horizontal=True,
                    help="Mouse wheel zooms about cursor; double-click resets.",
                    key="wf_mouse_drag",
                )

            with col_refine:
                st.button(
                    "🎯 Refine last",
                    on_click=_cb_refine_last,
                    use_container_width=True,
                    key="btn_refine_last",
                    help="Zoom window to ±3 s around the most recent pick.",
                )

            if st.session_state.pop("_refine_no_pick", False):
                st.info("No pick to refine around yet.")

            # Apply cut bounds BEFORE generating the Plotly waveform figure
            if cut_enabled:
                if state.t_start != float(start_s) or state.t_end != float(end_s):
                    state.t_start = float(start_s)
                    state.t_end = float(end_s)
                    state.uirevision = f"view-{time.time()}"
            else:
                if state.t_start is not None or state.t_end is not None:
                    state.t_start = None
                    state.t_end = None
                    state.uirevision = f"view-{time.time()}"

            win_lo = state.t_start if state.t_start is not None else tmin
            win_hi = state.t_end if state.t_end is not None else tmax
            click_res = max(1e-6, (float(win_hi) - float(win_lo)) / float(picker.HIT_GRID_NX))
            span_s = float(win_hi) - float(win_lo)

            # Generate waveform Plotly figure with up-to-date t_start / t_end
            fig, visible = picker.waveform_figure(
                ss.display_stream, proj.picks, state, proj.stations, origin, eng,
                theoretical=theoretical)

            # Waveform Plotly Chart
            key = f"picker_{state.page}_{state.traces_per_page}_{ss.plot_nonce}"
            event = _plotly(fig, key=key, on_select="rerun", config=PLOTLY_CONFIG)

            # Panel Footer Bar: Pagination & Click Resolution
            f_prev, f_info, f_next, f_res = st.columns([0.8, 1.2, 0.8, 2.2])
            if f_prev.button("◀ Prev page", disabled=(state.page <= 1), use_container_width=True):
                state.page = max(1, state.page - 1)
                _rerun()
            with f_info:
                st.markdown(
                    f"<div style='text-align:center; padding:0.4rem 0; font-size:0.8rem; color:var(--eq-text-secondary); font-family:var(--eq-font-mono);'>"
                    f"Page {state.page} of {n_pages} ({len(visible)} traces)"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            if f_next.button("Next page ▶", disabled=(state.page >= n_pages), use_container_width=True):
                state.page += 1
                _rerun()
            with f_res:
                res_desc = f"⏱️ Click resolution: ~{click_res * 1000:.0f} ms ({span_s:.0f} s span)"
                if state.refine_onset_aic:
                    res_desc += " · AIC ~10 ms"
                st.markdown(
                    f"<div style='text-align:right; padding:0.4rem 0; font-size:0.75rem; color:var(--eq-text-muted); font-family:var(--eq-font-mono);' title='Time resolution on click'>{res_desc}</div>",
                    unsafe_allow_html=True,
                )

        if event:
            ss.last_selection_payload = event
            new = picker.click_to_pick(event, visible, state, state.reference_time,
                                       ss.display_stream)
            if new is not None:
                sig = f"{new.station}|{new.phase}|{new.time}"
                if sig != ss.last_click_signature:
                    ss.last_click_signature = sig
                    _store_pick(proj, new)
                    ss.plot_nonce += 1
                    st.toast(f"{new.phase} on {new.station} at "
                             f"{new.time.strftime('%H:%M:%S.%f')[:-3]}")
                    _rerun()

    _pick_table(ss, proj)


def _manual_pick_popover(ss: LocationSession, proj: LocationProject, state: Any, visible_traces: Any) -> None:
    """Popover for typed-in picks and click event diagnostics."""
    with st.popover("🔢 Manual Pick & Diagnostics", use_container_width=True):
        st.markdown("**Place Pick Numerically**")
        c1, c2 = st.columns(2)
        codes = sorted({tr.stats.station for tr in (visible_traces or [])}) \
            or sorted(proj.stations)
        if not codes:
            st.caption("No traces available on this page.")
        else:
            sta = c1.selectbox("Station", codes, key="mp_sta")
            ph = c2.selectbox("Phase", ["P", "S", "Pg", "Pn", "Sg", "Sn"], key="mp_phase")
            t_rel = st.number_input(
                "Time (s after reference)",
                value=0.0, step=0.01, format="%.3f", key="mp_time")
            chan = ""
            for tr in (visible_traces or []):
                if tr.stats.station == sta:
                    chan = tr.stats.channel
                    break
            abs_t = state.reference_time + float(t_rel) if state.reference_time else None
            if abs_t is not None:
                st.caption(f"= {abs_t.strftime('%H:%M:%S.%f')[:-3]} UTC")
            if st.button("Place pick", use_container_width=True, key="mp_go") and abs_t is not None:
                _store_pick(proj, Pick(
                    station=sta, phase=ph, time=abs_t, channel=chan,
                    network=(proj.stations.get(sta).network if proj.stations.get(sta) else ""),
                    uncertainty_s=sigma_from_weight(state.active_weight),
                    weight_code=int(state.active_weight),
                    polarity=state.active_polarity, onset=state.active_onset,
                    author="manual", method="manual-typed", evaluation_mode="manual",
                ))
                st.success(f"{ph} on {sta} at {abs_t}")
                _rerun()

        st.divider()
        st.markdown("**Click Event Diagnostics**")
        st.caption("Payload returned by Streamlit for last click (empty if the click did not reach Python):")
        st.code(repr(ss.last_selection_payload)[:2000] or "(no click captured yet)")


def _import_header_picks(proj: LocationProject, replace: bool = False) -> int:
    """Turn the arrivals stored in the SAC headers into project picks."""
    from modules.data_processing.sac_ppk import extract_sac_picks
    raw = extract_sac_picks(proj.stream)
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in raw:
        ph = str(r.get("phase", "")).strip()
        kind = "S" if ph.upper().startswith("S") else ("P" if ph.upper().startswith("P") else "")
        if not kind:
            continue
        key = (r.get("station", ""), kind)
        on_z = str(r.get("channel", ""))[-1:].upper() in ("Z", "3")
        cur = best.get(key)
        # P: prefer the vertical (that is where the first motion is defined)
        if cur is None or (kind == "P" and on_z and not cur["_z"]):
            best[key] = dict(r, _z=on_z, _kind=kind)
    if replace:
        proj.picks = []
    n = 0
    for (_sta, kind), r in best.items():
        sig = r.get("uncertainty_s")
        sig = float(sig) if sig is not None and np.isfinite(float(sig)) else (0.10 if kind == "P" else 0.20)
        pol = r.get("polarity", "?") if (kind == "P" and r["_z"]) else "?"
        _store_pick(proj, Pick(
            station=r["station"], network=r.get("network", ""), location=r.get("location", ""),
            channel=r.get("channel", ""), phase=r.get("phase") or kind, time=r["time"],
            uncertainty_s=sig, polarity=pol if pol in ("+", "-") else "?",
            onset=r.get("onset") or "e", weight_code=1 if kind == "P" else 2,
            author="sac-header", method=r.get("method") or "sac-header",
            evaluation_mode="manual", trace_id=r.get("trace_id", "")))
        n += 1
    return n


def _store_pick(proj: LocationProject, new: Pick) -> None:
    """Replace an existing pick of the same station and phase, else append."""
    for i, p in enumerate(proj.picks):
        if p.station == new.station and p.phase.upper() == new.phase.upper():
            proj.picks[i] = new
            return
    proj.picks.append(new)


def _pick_table(ss: LocationSession, proj: LocationProject) -> None:
    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>📋 Phase Arrivals (Picks)</div>", unsafe_allow_html=True)
        if not proj.picks:
            st.caption("No picks made yet. Click waveforms above or use the manual pick popover.")
            return
        rows = []
        for p in sorted(proj.picks, key=lambda q: (q.station, q.phase)):
            rows.append({
                "station": p.station, "phase": p.phase, "channel": p.channel,
                "time (UTC)": str(p.time), "σ (s)": p.uncertainty_s,
                "weight": p.weight_code, "polarity": p.polarity, "onset": p.onset,
                "method": p.method, "use": bool(p.use),
            })
        df = pd.DataFrame(rows)
        edited = st.data_editor(df, **_WE, height=260,
                                key="pick_editor",
                                disabled=["station", "phase", "channel", "time (UTC)",
                                          "method"])
        c1, c2, c3, c4 = st.columns(4)
        if c1.button("Apply pick edits", **_WB):
            by_key = {(p.station, p.phase): p for p in proj.picks}
            for _i, r in edited.iterrows():
                p = by_key.get((str(r["station"]), str(r["phase"])))
                if p is None:
                    continue
                p.weight_code = int(r["weight"])
                p.uncertainty_s = float(r["σ (s)"])
                p.polarity = str(r["polarity"])
                p.onset = str(r["onset"])
                p.use = bool(r["use"])
            st.success("Picks updated.")
        if c2.button("Delete unused picks", **_WB):
            proj.picks = [p for p in proj.picks if p.use]
            _rerun()
        if c3.button("Clear all picks", **_WB):
            proj.picks = []
            _rerun()
        c4.download_button("Download picks (CSV)",
                           export_mod.picks_to_csv(proj.picks),
                           file_name=f"picks_{proj.current_event_id or 'event'}.csv",
                           mime="text/csv", **_WD)

        fig = plots.wadati_diagram(proj.picks)
        if fig is not None:
            st.plotly_chart(fig, **_WP)
            st.caption("The Wadati diagram is the quickest check on a pick set: a "
                       "point off the line is a mis-picked or mis-associated arrival, "
                       "and the fitted slope is an independent estimate of Vp/Vs.")


#: Labels for the automatic detectors, and what each one is actually for.
AUTO_TWO_PASS = "STA/LTA + AIC, two-pass \u2014 P, S and first motions"
AUTO_ONE_PASS = "STA/LTA + AIC, single pass \u2014 P, S and first motions"
AUTO_LEGACY_P = "STA/LTA, built in \u2014 P only"

_AUTO_DETECTOR_NOTES = {
    AUTO_TWO_PASS:
        "Picks without prior constraints, discards arrivals that no single source "
        "could have produced, computes a preliminary location, then re-picks S, "
        "and P at any station without a P pick, inside the windows that this "
        "location predicts. Needs a "
        "velocity model and station coordinates. This is what the batch driver "
        "runs.",
    AUTO_ONE_PASS:
        "A single unconstrained pass: P on the vertical, S in the combined horizontal "
        "energy, first motions on a causally filtered vertical. No location is "
        "attempted, so it works before any station coordinates are loaded.",
    AUTO_LEGACY_P:
        "The original dependency-free detector. Vertical components only and "
        "**P only**; it produces no S arrivals.",
    "PhaseNet": "Deep-learning picker via SeisBench; downloads trained weights "
                "on first use.",
    "EQTransformer": "Deep-learning picker via SeisBench; downloads trained "
                     "weights on first use.",
    "GPD": "Generalized Phase Detection (Ross et al. 2018) via SeisBench: classifies "
           "short windows as P, S or noise; downloads trained weights on first use. "
           "Its default threshold is 0.7; lower values yield more picks of lower "
           "certainty.",
    "EQTP (picks + P polarity)":
        "EQTransformer extended with a P first-motion head (Peng, Li & Zeng 2025, "
        "Applied Sciences 15, 3424), via SeisBench. Gives P and S picks and an "
        "up/down polarity with its probability, which the Focal Mechanism module "
        "uses as the reading's weight. Polarities below the threshold stay '?'.",
}

_DL_ENGINES = ("PhaseNet", "EQTransformer", "GPD", "EQTP (picks + P polarity)")

# Names shown in the picker list; the same names are used on the Data Processing page.
_PICKER_LABELS = {
    "PhaseNet": "PhaseNet (deep learning)",
    "EQTransformer": "EQTransformer (deep learning)",
    "GPD": "GPD (deep learning)",
    "EQTP (picks + P polarity)": "EQTP, picks and P polarity (deep learning)",
    AUTO_TWO_PASS: "STA/LTA with AIC, two passes: P, S and first motions (classical)",
    AUTO_ONE_PASS: "STA/LTA with AIC, single pass: P, S and first motions (classical)",
    AUTO_LEGACY_P: "STA/LTA, built in: P only (classical)",
}


def _seisbench_available() -> bool:
    try:
        import seisbench  # noqa: F401
        return True
    except Exception:
        return False


def _run_auto_picker(ss, proj, engine_name, threshold, replace) -> None:
    """Run the chosen detector and fold its arrivals into the session."""
    log: List[str] = []
    stream = getattr(proj, "stream", None)
    if stream is None or not len(stream):
        st.error("No waveforms loaded.")
        return

    with st.spinner(f"Running {engine_name}\u2026"):
        try:
            if engine_name == AUTO_TWO_PASS:
                located = {c: s_ for c, s_ in proj.stations.items()
                           if s_.has_coordinates()}
                if proj.velocity_model is None or len(located) < 3:
                    st.warning(
                        "The two-pass picker needs a velocity model and at "
                        "least three stations with coordinates; falling back "
                        "to the single pass."
                    )
                    new = autopick.pick_stream(stream)
                    new, _rep = autopick.screen_with_wadati(new)
                else:
                    new = autopick.two_pass_pick(
                        stream, proj.stations, proj.velocity_model,
                        ss.locator_config, log)
            elif engine_name == AUTO_ONE_PASS:
                new = autopick.pick_stream(stream)
                new, assoc = autopick.associate_p_picks(new, proj.stations)
                if assoc.get("rejected"):
                    log.append("association dropped "
                               + ", ".join(assoc["rejected"]))
                new, rep = autopick.screen_with_wadati(new)
                if rep.get("rejected"):
                    log.append("Wadati screen flagged "
                               + ", ".join(rep["rejected"]))
            elif engine_name == AUTO_LEGACY_P:
                new = picker.sta_lta_picks(proj.stream, on=3.0 + 6 * threshold)
            else:
                new = _seisbench_picks(proj.stream, engine_name, threshold,
                                       st.session_state.get("eq_auto_weights") or None,
                                       int(st.session_state.get("eq_auto_batch") or 16),
                                       stations=getattr(proj, "stations", None))
                # the same consistency screens the STA/LTA pickers get: P picks
                # no single source could have produced, and S picks off the
                # Wadati line, are switched off (kept and labelled, not deleted)
                if proj.stations:
                    new, assoc = autopick.associate_p_picks(new, proj.stations)
                    if assoc.get("rejected"):
                        log.append("association switched off P at "
                                   + ", ".join(assoc["rejected"]))
                new, rep = autopick.screen_with_wadati(new)
                if rep.get("rejected"):
                    log.append("Wadati screen switched off S at "
                               + ", ".join(rep["rejected"]))
        except Exception as exc:                                  # noqa: BLE001
            st.error(f"Automatic picking failed: {exc}")
            with st.expander("Traceback"):
                st.code(traceback.format_exc())
            return

    if not new:
        st.warning("No arrivals detected. Lower the threshold, or check that "
                   "the traces cover the event.")
        return

    if replace:
        proj.picks = [p for p in proj.picks if p.evaluation_mode != "automatic"]
    for p in new:
        _store_pick(proj, p)

    n_p = sum(1 for p in new if p.phase_type == "P")
    n_s = sum(1 for p in new if p.phase_type == "S")
    n_pol = sum(1 for p in new
                if str(getattr(p, "polarity", "?")) in ("+", "-"))
    n_off = sum(1 for p in new if not p.use)
    st.success(
        f"{len(new)} automatic pick(s): **{n_p} P**, **{n_s} S**, "
        f"{n_pol} first motion(s)."
        + (f" {n_off} were flagged unusable and are switched off in the table "
           "below rather than discarded." if n_off else "")
    )
    if n_s == 0 and engine_name == AUTO_LEGACY_P:
        st.info("This detector reads P on the vertical only. For S arrivals "
                f"choose **{AUTO_ONE_PASS}** or **{AUTO_TWO_PASS}**.")

    fit = autopick.wadati_fit([p for p in proj.picks if p.is_usable()])
    if fit.get("ok"):
        st.caption(
            f"Wadati check across {fit['n']} station(s): Vp/Vs "
            f"{fit['vp_vs']:.3f}, scatter {fit['scatter_s']:.3f} s."
            + ("  A value outside about 1.6\u20131.9 means the S readings as a "
               "set are suspect, not only individual readings."
               if not (1.55 <= fit["vp_vs"] <= 1.95) else "")
        )
    if log:
        with st.expander("What the picker did", expanded=False):
            st.code("\n".join(line.strip() for line in log))
    _rerun()


def _seisbench_picks(stream, model_name: str, threshold: float,
                     weights: Optional[str] = None, batch_size: int = 16,
                     stations: Optional[Dict[str, Any]] = None) -> List[Pick]:
    """Deep-learning picks via SeisBench, when it is installed.

    EQTP also returns a P polarity (U/D) with a probability; it is stored as the
    pick's polarity ('+'/'-') and in ``meta['polarity_prob']``, which the focal
    mechanism module uses to weight the reading.  Below the threshold the
    polarity stays '?' -- never a default sign.
    """
    import seisbench.models as sbm

    try:
        from modules.ml.phase_picker.model import limit_torch_threads
    except Exception:                                         # noqa: BLE001
        from modules.ml.phase_picker.model import limit_torch_threads
    limit_torch_threads()
    cls = {"PhaseNet": sbm.PhaseNet, "EQTransformer": sbm.EQTransformer,
           "GPD": sbm.GPD}.get(model_name)
    if cls is None and model_name.startswith("EQTP"):
        cls = sbm.EQTP
    w = weights or ("ncedc" if model_name.startswith("EQTP") else "original")
    model = cls.from_pretrained(w)
    # small batches: the default (256) can exhaust memory and get the app killed
    out = model.classify(stream, P_threshold=threshold, S_threshold=threshold,
                         batch_size=int(batch_size))
    tag = model_name.split()[0].lower()
    try:
        from modules.ml.phase_picker.model import select_event_picks, event_window_s
    except Exception:                                         # noqa: BLE001
        from modules.ml.phase_picker.model import (select_event_picks,
                                                                event_window_s)
    raw = list(getattr(out, "picks", out))
    # One P and one S per station, all from the SAME event: the record holds
    # other earthquakes and noise bursts too, and storing every pick would let
    # a later one overwrite the real arrival. The window is the longest time
    # the P front can take to cross these stations.
    coords = []
    for tr in stream:
        sac = getattr(tr.stats, "sac", None)
        if sac is not None and sac.get("stla") is not None and sac.get("stlo") is not None \
                and abs(float(sac.get("stla"))) <= 90:
            coords.append((float(sac.get("stla")), float(sac.get("stlo"))))
    if stations:
        coords += [(s_.latitude, s_.longitude) for s_ in stations.values()
                   if s_.has_coordinates()]
    raw = select_event_picks(
        raw, station=lambda q: tuple(str(q.trace_id).split(".")[:2]),
        phase=lambda q: q.phase, time=lambda q: q.peak_time,
        confidence=lambda q: float(getattr(q, "peak_value", 0.0)),
        window_s=event_window_s(coords))
    picks = []
    for p in raw:
        is_p = str(p.phase).upper().startswith("P")
        width = (float(p.end_time - p.start_time)
                 if getattr(p, "start_time", None) is not None
                 and getattr(p, "end_time", None) is not None else float("nan"))
        unc = (float(np.clip(0.5 * width, 0.02, 1.0)) if np.isfinite(width)
               else (0.10 if is_p else 0.20))
        pol, meta = "?", {"weights": w}
        if is_p and getattr(p, "polarity", None) in ("U", "D"):
            pol = "+" if p.polarity == "U" else "-"
            meta["polarity_prob"] = float(getattr(p, "polarity_value", float("nan")))
        picks.append(Pick(
            station=p.trace_id.split(".")[1] if "." in p.trace_id else p.trace_id,
            network=p.trace_id.split(".")[0] if "." in p.trace_id else "",
            phase=str(p.phase), time=p.peak_time,
            uncertainty_s=unc,
            weight_code=1 if is_p else 2,
            confidence=float(getattr(p, "peak_value", 1.0)),
            polarity=pol,
            author=tag, method=f"{tag}:{w}",
            evaluation_mode="automatic", trace_id=p.trace_id,
            meta=meta,
        ))
    return picks


# ==========================================================================
#  Locate tab
# ==========================================================================
def _suggest_search(proj, prelim: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Size the search volume and pick a travel-time engine from the data.

    Nothing here knows or cares which part of the world the network is in.
    Two questions decide it, and both are answered by measurements:

    * **how far away is the event?**  The S-P intervals give the source-station
      distances directly, without an origin time.  That distance -- not the
      aperture of the network -- is what determines whether a flat-Earth
      approximation is still defensible and how deep the search must reach.
      A 40 km network can record an event 3000 km away, and sizing the search
      on the aperture alone would never find it.
    * **how far apart are the stations?**  Used as the fallback when no S
      readings exist, and to keep the box large enough to contain the network
      itself.

    Out to a few hundred kilometres a flat layered Earth is accurate and the
    exact 1-D engine is both faster and more precise; beyond that Earth
    curvature is a first-order effect and the spherical (TauP) engine is
    required, whatever the latitude.
    """
    g = proj.network_geometry()
    r = g.get("radius_km", float("nan"))
    if not np.isfinite(r) or g.get("n", 0) < 2:
        return {"ok": False, "geometry": g}

    # the controlling scale is the greatest source-station distance we can
    # measure, falling back on the network radius when there is no S reading
    dists = [row.get("distance_km") for row in (prelim or {}).get("stations", [])]
    dists = [float(d) for d in dists if d is not None and np.isfinite(d)]
    reach = max(dists) if dists else float(r)
    basis = ("the largest S-P distance" if dists else "the network aperture")

    if reach > 1500.0:
        engine, depth_max, note = "taup", 700.0, (
            f"The event is {reach:.0f} km away ({reach / 111.195:.1f}°) by "
            f"{basis}: this is a teleseismic recording. A flat-Earth engine is "
            "not valid at this range — TauP is required, and the depth search "
            "is opened to 700 km.")
    elif reach > 400.0:
        engine, depth_max, note = "taup", 250.0, (
            f"The event is {reach:.0f} km away ({reach / 111.195:.1f}°) by "
            f"{basis}. Earth curvature is a first-order effect beyond a few "
            "hundred kilometres, so the spherical (TauP) engine is the "
            "defensible choice.")
    else:
        engine, depth_max, note = "1d", 60.0, (
            f"The event is within {max(reach, 1.0):.0f} km by {basis}, where a "
            "flat layered Earth is an accurate approximation — the exact 1-D "
            "engine is both faster and more precise than TauP here.")

    if prelim and prelim.get("ok") and np.isfinite(prelim.get("half_width_km", np.nan)):
        hw = float(prelim["half_width_km"])
    else:
        hw = float(np.clip(1.6 * r, 25.0, 4000.0))

    return {
        "ok": True,
        "geometry": g,
        "engine": engine,
        "half_width_km": float(np.clip(hw, 25.0, 6000.0)),
        "depth_max_km": depth_max,
        "reach_km": float(reach),
        "note": note,
    }


def _sp_diagnostics_panel(ss, proj) -> Dict[str, Any]:
    """Show what the S-P intervals say before anything is inverted."""
    pre = ss.preliminary()
    rows = pre.get("stations", [])
    if not rows:
        return pre

    with st.expander("Pre-location check: S−P distances and the trial epicentre",
                     expanded=bool(pre.get("warnings"))):
        st.caption(
            "S−P is the one reading that fixes distance without knowing the "
            "origin time. If these circles do not intersect at a point, the "
            "inversion cannot succeed however it is configured; the picks "
            "require revision."
        )
        table = pd.DataFrame([{
            "station": r["station"],
            "S−P (s)": r["sp_s"],
            "distance from S−P (km)": r.get("distance_km", float("nan")),
            "distance to trial epicentre (km)": r.get("distance_fit_km", float("nan")),
            "misfit (km)": r.get("misfit_km", float("nan")),
        } for r in rows])
        st.dataframe(table, hide_index=True,
                     **_wkw(st.dataframe))
        if pre.get("ok"):
            st.markdown(
                f"**Trial epicentre** {pre['latitude']:.4f}, {pre['longitude']:.4f} "
                f"— {pre.get('method', '')}"
                + (f", circles agreeing to {pre['rms_circle_km']:.1f} km"
                   if np.isfinite(pre.get("rms_circle_km", np.nan)) else "")
            )
        for w in pre.get("warnings", []):
            st.warning(w)
    return pre


def _tab_locate(ss: LocationSession) -> None:
    proj = _require_project(ss)
    if proj is None:
        return
    cfg = ss.locator_config

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>⚙️ Location Parameters & Search Volume</div>", unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            _likes = ['EDT', 'Huber']
            _cur = {k.upper(): i for i, k in enumerate(_likes)}.get(cfg.likelihood.upper(), 0)
            cfg.likelihood = st.selectbox(
                "Likelihood", _likes, index=_cur,
                help='EDT builds the misfit from differences of arrival times between pairs of stations and is the most robust to bad picks. Huber is least squares for small residuals and grows only linearly beyond 1.5 σ, so late picks pull the depth far less.')
            ss.engine_kind = st.selectbox(
                "Travel times", ["1d", "taup", "eikonal"],
                index=["1d", "taup", "eikonal"].index(ss.engine_kind),
                format_func=lambda k: {"1d": "1-D layered (exact ray theory)",
                                       "taup": "TauP spherical Earth",
                                       "eikonal": "3-D eikonal grid"}[k])
            cfg.use_s_picks = _toggle("Use S picks", value=cfg.use_s_picks)
            cfg.max_distance_km = float(st.number_input(
                "Use stations within (km, 0 = all)", 0.0, 20000.0,
                float(getattr(cfg, "max_distance_km", 0.0) or 0.0), 10.0,
                help="Only stations within this distance of the S−P trial epicentre "
                     "are used. Beyond about 100–150 km the first arrival is the weak "
                     "head wave (Pn/Sn); automatic pickers often take the later Pg/Sg "
                     "instead, which makes the depth come out too shallow. About 100 km "
                     "suits a dense local network; keep 0 for sparse or regional networks."))
        with b:
            cfg.sigma_model_s = st.number_input(
                "Velocity-model error σ (s)", 0.0, 2.0, float(cfg.sigma_model_s), 0.01,
                help="Combined in quadrature with the pick uncertainties.")
            cfg.sigma_model_per_100km_s = st.number_input(
                "…plus per 100 km (s)", 0.0, 1.0,
                float(cfg.sigma_model_per_100km_s), 0.01)
            cfg.search_half_width_km = st.number_input(
                "Search half-width (km)", 5.0, 6000.0,
                float(cfg.search_half_width_km), 5.0)
            cfg.auto_search_volume = _toggle(
                "Centre the search on the S−P estimate", value=cfg.auto_search_volume,
                help="Places the search box on the epicentre implied by the S−P intervals.")
        with c:
            cfg.depth_min_km = st.number_input("Minimum depth (km)", -10.0, 100.0,
                                               float(cfg.depth_min_km), 0.5)
            cfg.depth_max_km = st.number_input("Maximum depth (km)", 1.0, 700.0,
                                               float(cfg.depth_max_km), 1.0)
            fix = _toggle("Fix the depth", value=cfg.fixed_depth_km is not None)
            if fix:
                cfg.fixed_depth_km = st.number_input(
                    "Fixed depth (km)", cfg.depth_min_km, cfg.depth_max_km,
                    float(cfg.fixed_depth_km if cfg.fixed_depth_km is not None else 10.0),
                    0.5)
            else:
                cfg.fixed_depth_km = None

        with st.expander("Advanced search and refinement", expanded=False):
            d1, d2, d3 = st.columns(3)
            cfg.max_evaluations = int(d1.number_input(
                "Oct-tree evaluations", 2000, 500000, int(cfg.max_evaluations), 1000,
                help="More evaluations resolve the posterior more finely."))
            cfg.batch_size = int(d1.number_input("Cells subdivided per pass", 8, 512,
                                                 int(cfg.batch_size), 8))
            cfg.refine_geiger = d2.checkbox("Levenberg-Marquardt refinement",
                                            value=cfg.refine_geiger)
            cfg.robust = d2.selectbox("Robust re-weighting", ["huber", "tukey", "none"],
                                      index=["huber", "tukey", "none"].index(cfg.robust))
            cfg.confidence_level = d3.select_slider(
                "Confidence level", options=[0.68, 0.90, 0.95, 0.99],
                value=float(cfg.confidence_level))
            cfg.min_picks = int(d3.number_input("Minimum picks", 4, 50,
                                                int(cfg.min_picks)))

    pre = _sp_diagnostics_panel(ss, proj)
    _ml_location_panel(ss, proj, cfg)

    if ss.engine_kind == "eikonal":
        try:
            spacing = float(ss.engine().x[1] - ss.engine().x[0])
        except Exception:
            spacing = float("nan")
        if np.isfinite(spacing) and spacing > 3.0:
            st.warning(
                f"The 3-D grid has to span the whole source–receiver geometry, "
                f"which forces a cell size of **{spacing:.1f} km** here. Depth "
                "cannot be resolved better than the cell, so for an event this "
                "far outside the network the exact 1-D or TauP engine is the "
                "scientifically defensible choice."
            )

    sug = _suggest_search(proj, pre)
    if sug["ok"]:
        g = sug["geometry"]
        mismatch = (
            (ss.engine_kind == "1d" and sug["engine"] == "taup")
            or cfg.search_half_width_km < 0.8 * sug["half_width_km"]
            or cfg.depth_max_km < 0.5 * sug["depth_max_km"]
        )
        callout_cls = "eq-callout warning" if mismatch else "eq-callout"
        st.markdown(
            f"""
            <div class="{callout_cls}">
                <strong>Recording Geometry:</strong> {g['n']} station(s) with data, spanning {g['aperture_km']:.0f} km ({g['aperture_km'] / 111.195:.1f}°).<br>
                <em>{sug['note']}</em><br>
                <strong>Suggested:</strong> <code>{ {'1d': 'exact 1-D layered', 'taup': 'TauP spherical'}[sug['engine']] }</code> engine,
                search half-width <strong>{sug['half_width_km']:.0f} km</strong>, depth <strong>0–{sug['depth_max_km']:.0f} km</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Apply the suggested search volume and engine", **_WB):
            ss.engine_kind = sug["engine"]
            cfg.search_half_width_km = float(sug["half_width_km"])
            cfg.depth_max_km = float(sug["depth_max_km"])
            ss.invalidate_engine()
            _rerun()

    btn_row = st.columns([1.5, 1.7, 1.5, 2])
    do_locate = btn_row[0].button("🎯 Locate Event", type="primary", use_container_width=True)
    do_sweep = btn_row[1].button("🧭 Compare 4 engines", use_container_width=True,
                                 help="Locates these same picks with EDT and Huber on both "
                                      "the exact 1-D and the TauP back-end, and reports "
                                      "how far apart the 4 answers are. The spread "
                                      "between them is a more realistic error estimate than "
                                      "any single run's formal covariance.")
    do_mcmc = btn_row[2].button("🔬 Bayesian MCMC", type="secondary", use_container_width=True,
                                help="Samples the hypocentre jointly with velocity scale and data-error scale.")

    if do_locate:
        _run_location(ss, proj, cfg)
    if do_sweep:
        _run_engine_sweep(ss, proj, cfg)
    if do_mcmc:
        _run_mcmc(ss, proj)

    _sweep_panel(ss, proj, cfg)

    if not proj.origins:
        st.info("No solution yet. Pick at least four arrivals and press **Locate Event**.")
        return

    _show_origin(ss, proj, proj.origins[0])


def _run_engine_sweep(ss: LocationSession, proj, cfg) -> None:
    if proj.velocity_model is None:
        st.error("No velocity model — set one in the **Data** tab.")
        return
    usable = [p for p in proj.picks if p.is_usable()]
    if len(usable) < cfg.min_picks:
        st.error(f"{len(usable)} usable pick(s); at least {cfg.min_picks} are needed.")
        return

    bar = st.progress(0.0, text="Starting…")
    try:
        records = compare.engine_sweep(
            proj.picks, proj.stations, proj.velocity_model, cfg,
            progress=lambda f, m: bar.progress(float(np.clip(f, 0, 1)), text=m))
    finally:
        bar.empty()
    st.session_state["eq_sweep_records"] = records
    st.session_state["eq_sweep_picks_key"] = _picks_signature(proj.picks)


def _picks_signature(picks) -> Tuple:
    return tuple(sorted(
        (p.station, p.phase, round(float(p.time.timestamp), 3) if p.time else 0.0,
         bool(p.use), round(float(p.uncertainty_s), 4))
        for p in picks))


def _sweep_panel(ss: LocationSession, proj, cfg) -> None:
    """Show the sweep, and let the analyst adopt one of its solutions."""
    records = st.session_state.get("eq_sweep_records")
    if not records:
        return

    stale = st.session_state.get("eq_sweep_picks_key") != _picks_signature(proj.picks)
    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>\U0001F9ED Engine and Likelihood "
                    "Comparison</div>", unsafe_allow_html=True)
        if stale:
            st.warning("The picks have changed since this comparison was run. "
                       "Run it again before drawing conclusions from it.")

        df = pd.DataFrame(compare.sweep_rows(records))
        st.dataframe(df, **_W, hide_index=True)

        ok = [r for r in records if r.get("origin") is not None]
        failed = [r for r in records if r.get("origin") is None]
        for r in failed:
            st.warning(f"**{r['label']}** produced no solution: {r['error']}")

        if not ok:
            return

        spread = compare.sweep_spread(records)
        if spread:
            best = min(ok, key=lambda r: float(r["origin"].rms_s))
            erh = float(best["origin"].erh_km)
            st.caption(
                f"Across the {int(spread['n'])} successful runs the epicentres span "
                f"**{spread['horizontal_km']:.1f} km**, the depths "
                f"**{spread['depth_km']:.1f} km** and the origin times "
                f"**{spread['time_s']:.2f} s**. Lowest rms: **{best['label']}** at "
                f"{float(best['origin'].rms_s):.3f} s."
            )
            erz_b = float(best["origin"].erz_km)
            if np.isfinite(erh) and spread["horizontal_km"] > erh:
                st.warning(
                    f"Epicentre: the runs disagree by {spread['horizontal_km']:.1f} km "
                    f"while the best run reports ERH {erh:.1f} km. The formal error "
                    "underestimates the uncertainty; report the spread."
                )
            else:
                st.success(
                    f"Epicentre: the runs agree to within {spread['horizontal_km']:.1f} km, "
                    "inside the reported horizontal error. The choice of likelihood and "
                    "travel-time back-end does not limit the epicentre."
                )
            if np.isfinite(erz_b) and spread["depth_km"] > max(3.0 * erz_b, 3.0):
                st.warning(
                    f"Depth: the runs disagree by {spread['depth_km']:.1f} km while the "
                    f"lowest-rms run reports ERZ {erz_b:.1f} km, so the depth is not "
                    "resolved by these picks alone. See the note under 'Adopt a "
                    "solution'."
                )
            else:
                st.success(
                    f"Depth: the runs agree to within {spread['depth_km']:.1f} km."
                )

        labels = [f"{r['label']} — rms {float(r['origin'].rms_s):.3f} s, "
                  f"{r['origin'].depth_km:.1f} km" for r in ok]
        default = int(np.argmin([float(r["origin"].rms_s) for r in ok]))
        # Pre-select EDT when EDT and the least-squares runs (L2, Huber) disagree
        # in depth by more than max(3 km, 3 sigma); least squares reports the
        # lower rms by construction.
        _edt = [i for i, r in enumerate(ok) if r["likelihood"].upper() == "EDT"]
        _l2 = [i for i, r in enumerate(ok) if r["likelihood"].upper() in ("L2", "HUBER")]
        if _edt and _l2:
            ie = min(_edt, key=lambda i: float(ok[i]["origin"].rms_s))
            il = min(_l2, key=lambda i: float(ok[i]["origin"].rms_s))
            oe, ol = ok[ie]["origin"], ok[il]["origin"]
            dz = abs(float(oe.depth_km) - float(ol.depth_km))
            se = float(oe.erz_km) if np.isfinite(float(oe.erz_km)) else 0.0
            sl = float(ol.erz_km) if np.isfinite(float(ol.erz_km)) else 0.0
            sig = float(np.hypot(se, sl))
            if dz > max(3.0 * sig, 3.0):
                default = ie
                lsn = ok[il]["label"]
                st.info(
                    f"EDT and {lsn} differ in depth by {dz:.1f} km, "
                    f"{dz / max(sig, 1e-3):.0f}× their combined error, so "
                    f"**{ok[ie]['label']}** ({float(oe.depth_km):.1f} km) is pre-selected "
                    "rather than the lowest rms. A least-squares run fits the squared "
                    "residuals that rms measures, so its rms is lower by construction. "
                    "Late picks on emergent onsets are absorbed by a shallower depth and "
                    "a later origin time, which lowers the rms but moves the depth; EDT "
                    "is far less affected. Review the largest residuals before adopting "
                    "a least-squares depth."
                )
        choice = st.selectbox("Adopt a solution", labels, index=default,
                              key="eq_sweep_choice",
                              help="The lowest rms is pre-selected unless EDT and the "
                                   "least-squares runs disagree on depth far beyond their "
                                   "errors, in which case EDT is. rms alone is not the "
                                   "criterion: least squares always reports the lower rms.")
        c1, c2 = st.columns([1, 2])
        if c1.button("✅ Adopt as the preferred solution", type="primary",
                     key="eq_sweep_adopt", **_WB):
            j = labels.index(choice)
            chosen = ok[j]["origin"]
            others = [r["origin"] for k, r in enumerate(ok) if k != j]
            proj.origins = [chosen] + others + [
                o for o in proj.origins if "MCMC" in (o.method or "")]
            st.success(
                f"Adopted {ok[j]['label']}. The other {len(others)} run(s) are kept "
                "as alternatives and are saved with the event, so the comparison "
                "stays on file."
            )
            _rerun()
        c2.download_button("Comparison (CSV)", df.to_csv(index=False),
                           file_name=f"{proj.current_event_id or 'event'}_engines.csv",
                           mime="text/csv", key="eq_sweep_dl", **_WD)


def _ml_location_panel(ss, proj, cfg) -> None:
    """ML starting location: a regressor trained on synthetic travel times for THIS network."""
    with st.expander("🧠 ML starting location (trained on this network's synthetic travel times)",
                     expanded=False):
        st.caption(
            "A gradient-boosted model is trained, in about 10-30 s, on tens of thousands of "
            "synthetic events placed around these stations, with travel times from the "
            "selected velocity model and engine, pick noise and missing picks. It maps the "
            "pattern of relative P times and S−P times to a hypocentre. Use it as the "
            "starting point and search centre for the physics-based location, and as an "
            "independent check — the locator's posterior stays the location of record.")
        from modules.ml.location.model import NetworkLocationML, SKLEARN_AVAILABLE
        if not SKLEARN_AVAILABLE:
            st.info("Install scikit-learn to enable the ML starting location.")
            return
        eng = ss.engine()
        if eng is None:
            st.info("Set a velocity model first.")
            return
        c1, c2 = st.columns([1, 2])
        n_train = int(c1.select_slider("Synthetic events", [10000, 20000, 40000, 80000],
                                       value=20000, key="eq_ml_ntrain"))
        if c2.button("Train for this network and predict", key="eq_ml_run", **_WB):
            bar = st.progress(0.0, text="Training…")
            try:
                m = NetworkLocationML(proj.stations, eng, depth_max_km=float(cfg.depth_max_km),
                                      n_train=n_train)
                key = (m.fingerprint(), n_train, float(cfg.depth_max_km))
                cache = st.session_state.setdefault("eq_ml_models", {})
                if key in cache:
                    m = cache[key]
                else:
                    m.fit(progress=lambda f, t: bar.progress(float(f), text=t))
                    cache[key] = m
                res = m.predict([p for p in proj.picks if p.is_usable()])
                res["event"] = proj.current_event_id
                res["metrics"] = m.metrics
                st.session_state["eq_ml_start"] = res
            except Exception as exc:                          # noqa: BLE001
                st.error(f"ML location failed: {exc}")
            finally:
                bar.empty()
        res = st.session_state.get("eq_ml_start")
        if not res or res.get("event") != proj.current_event_id:
            return
        if not res.get("ok"):
            st.warning(res.get("reason", "no prediction"))
            return
        m = st.columns(3)
        m[0].metric("Latitude", f"{res['latitude']:.4f}")
        m[1].metric("Longitude", f"{res['longitude']:.4f}")
        m[2].metric("Depth", f"{res['depth_km']:.1f} km",
                    help=f"68 % interval {res['depth_range_km'][0]:.1f}–{res['depth_range_km'][1]:.1f} km")
        mt = res.get("metrics", {})
        st.caption(
            f"68 % intervals: east {res['x_range_km'][0]:+.1f} to {res['x_range_km'][1]:+.1f} km, "
            f"north {res['y_range_km'][0]:+.1f} to {res['y_range_km'][1]:+.1f} km from the "
            f"network centre. On held-out synthetic events the median epicentre error is "
            f"{mt.get('epicentre_error_median_km', float('nan')):.1f} km and the median depth "
            f"error {mt.get('depth_error_median_abs_km', float('nan')):.1f} km "
            f"({res['n_p']} P, {res['n_s']} S picks used).")
        if res.get("near_box_edge"):
            st.warning("The prediction sits at the edge of the training box — the event is "
                       "probably outside it; do not use it as a starting point.")
        st.checkbox("Use as the starting point / search centre for Locate",
                    key="eq_ml_use_start", value=not res.get("near_box_edge"))
        o = proj.origins[0] if proj.origins else None
        if o is not None and np.isfinite(getattr(o, "latitude", np.nan)):
            from .geodesy import geodetic_distance_az
            d, _a, _b = geodetic_distance_az(o.latitude, o.longitude,
                                             res["latitude"], res["longitude"])
            st.caption(f"Distance from the current physics solution: {d:.1f} km "
                       f"horizontally, {res['depth_km'] - o.depth_km:+.1f} km in depth.")


def _run_location(ss, proj, cfg) -> None:
    eng = ss.engine()
    if eng is None:
        st.error("No velocity model — set one in the **Data** tab.")
        return
    bar = st.progress(0.0, text="Locating…")

    def progress(frac, msg):
        bar.progress(float(np.clip(frac, 0, 1)), text=msg)

    try:
        t0 = time.time()
        ml_start = st.session_state.get("eq_ml_start")
        initial = None
        if (ml_start and st.session_state.get("eq_ml_use_start")
                and ml_start.get("event") == proj.current_event_id):
            initial = (ml_start["latitude"], ml_start["longitude"], ml_start["depth_km"])
        origin = locate_event(proj.picks, proj.stations, eng, cfg, initial=initial,
                              progress=progress)
        bar.empty()
        proj.origins = [origin] + [o for o in proj.origins
                                   if "MCMC" in (o.method or "")]
        st.success(f"Located in {time.time() - t0:.1f} s — "
                   f"{origin.latitude:.4f}, {origin.longitude:.4f}, "
                   f"{origin.depth_km:.2f} km, RMS {origin.rms_s:.3f} s, "
                   f"quality {origin.quality_code}")
    except Exception as exc:
        bar.empty()
        st.error(f"Location failed: {exc}")
        with st.expander("Traceback"):
            st.code(traceback.format_exc())


def _run_mcmc(ss, proj) -> None:
    eng = ss.engine()
    if eng is not None and not isinstance(eng, Layered1DEngine) \
            and type(eng).__name__ == "Layered1DEngine":
        ss._engine = None                      # engine built before a module re-import
        eng = ss.engine()
    if eng is None or not isinstance(eng, Layered1DEngine):
        st.error("The Bayesian sampler needs the 1-D layered engine.")
        return
    mc = ss.mcmc_config
    mc.depth_min_km = ss.locator_config.depth_min_km
    mc.depth_max_km = ss.locator_config.depth_max_km
    mc.sigma_model_s = ss.locator_config.sigma_model_s
    bar = st.progress(0.0, text="Sampling…")

    def progress(frac, msg):
        bar.progress(float(np.clip(frac, 0, 1)), text=msg)

    try:
        mc_picks = proj.picks
        lim = float(getattr(ss.locator_config, "max_distance_km", 0.0) or 0.0)
        if lim > 0:
            from .locator import _limit_by_distance
            mc_picks, lim_note = _limit_by_distance(
                proj.picks, proj.stations, eng, ss.locator_config, None, lim)
            st.caption(lim_note)
        bl = BayesianLocator(mc_picks, proj.stations, eng, mc)
        res = bl.run(progress=progress)
        origin = bl.to_origin(res)
        bar.empty()
        ss.mcmc_result = res
        proj.origins = [o for o in proj.origins if "MCMC" not in (o.method or "")]
        proj.origins.append(origin)
        rhat = float(np.nanmax(res["rhat"]))
        st.success(f"MCMC finished in {res['elapsed_s']:.1f} s — acceptance "
                   f"{res['acceptance_rate']:.2f}, max R̂ {rhat:.3f}, "
                   f"min ESS {np.nanmin(res['ess']):.0f}")
        if rhat > 1.05:
            st.warning("R̂ above 1.05: the chains have not converged. Increase "
                       "the burn-in or the number of samples.")
    except Exception as exc:
        bar.empty()
        st.error(f"MCMC failed: {exc}")
        with st.expander("Traceback"):
            st.code(traceback.format_exc())


def _show_origin(ss, proj, origin: Origin) -> None:
    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>📍 Hypocentre Solution</div>", unsafe_allow_html=True)

        m = st.columns(6)
        m[0].metric("Latitude", f"{origin.latitude:.4f}°")
        m[1].metric("Longitude", f"{origin.longitude:.4f}°")
        m[2].metric("Depth", f"{origin.depth_km:.2f} km",
                    f"± {origin.erz_km:.2f} km (68 %)", delta_color="off")
        m[3].metric("Origin time", origin.time.strftime("%H:%M:%S.%f")[:-3]
                    if origin.time else "—",
                    f"± {origin.time_uncertainty_s:.3f} s"
                    if np.isfinite(origin.time_uncertainty_s) else None,
                    delta_color="off")
        m[4].metric("ERH", f"{origin.erh_km:.2f} km")
        m[5].metric("Quality", origin.quality_code,
                    f"gap {origin.azimuthal_gap_deg:.0f}°", delta_color="off")

        st.caption(
            f"{origin.method} · {origin.n_picks_used} phases "
            f"({origin.n_p} P, {origin.n_s} S) · RMS {origin.rms_s:.3f} s · "
            f"weighted RMS {origin.weighted_rms_s:.3f} s · "
            f"nearest station {origin.min_distance_km:.1f} km · "
            f"secondary gap {origin.secondary_gap_deg:.0f}° · depth {origin.depth_type}"
        )
        if origin.depth_type == "poorly constrained":
            st.warning("The marginal depth distribution is broad or flat: this depth "
                       "is not resolved by the available geometry. Consider fixing "
                       "the depth, or report it as unconstrained.")

        for note in (origin.diagnostics or {}).get("notes", []):
            low = note.lower()
            if any(k in low for k in ("outside", "pinned", "re-examine", "check this",
                                      "wrong phase", "beyond the tabulated")):
                st.warning(note[0].upper() + note[1:])
            else:
                st.caption(note[0].upper() + note[1:])

    if len(proj.origins) > 1:
        with st.expander("Compare solutions"):
            rows = []
            for o in proj.origins:
                rows.append({
                    "method": o.method, "lat": round(o.latitude, 4),
                    "lon": round(o.longitude, 4), "depth_km": round(o.depth_km, 2),
                    "ERH_km": round(o.erh_km, 2), "ERZ_km": round(o.erz_km, 2),
                    "RMS_s": round(o.rms_s, 3), "quality": o.quality_code,
                })
            st.dataframe(pd.DataFrame(rows), **_W)

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>📊 Solution Diagnostics & Visualizations</div>", unsafe_allow_html=True)
        view = st.tabs(["Map", "Posterior PDF", "Residuals", "Travel times",
                        "Record section", "Diagnostics"], key="loc_view_tabs")
        with view[0]:
            c1, c2, c3 = st.columns([1, 1, 2])
            rays = c1.checkbox("Show source–receiver paths", value=False)
            rings = c2.checkbox("Distance rings", value=True)
            relief = c3.checkbox("Shaded topography (GMT earth_relief)", value=False,
                                 key="loc_map_relief",
                                 help="Downloads SRTM15+/ETOPO relief from the GMT "
                                      "data server on first use, then caches it.")
            map_all = st.checkbox("Include stations with no data", value=False,
                                  key="map_all_stations")
            map_st = proj.stations if map_all else proj.stations_with_data()
            from utils import gmt_maps
            if gmt_maps.choose("loc_map"):
                try:
                    png = plots.station_event_map_gmt(
                        map_st, origin, proj.picks, show_rays=rays,
                        show_rings=rings, relief=relief)
                    gmt_maps.show(png, download_name=f"{proj.current_event_id or 'event'}_map.png",
                                  key="loc_map_dl",
                                  where=(origin.longitude, origin.latitude) if origin else None)
                except Exception as exc:                         # noqa: BLE001
                    st.error(f"GMT map failed: {exc}")
            else:
                _bm = st.selectbox("Base map", list(plots.BASEMAPS),
                                   index=list(plots.BASEMAPS).index(plots.DEFAULT_BASEMAP),
                                   key="loc_map_basemap",
                                   help="Topographic: contour lines and hill shading. "
                                        "Geology: the Macrostrat compilation of geological "
                                        "maps, with rock units coloured by age, over shaded "
                                        "relief. The tiles are loaded from the internet.")
                st.plotly_chart(
                    plots.station_event_map(map_st, origin, proj.picks,
                                            show_rays=rays, show_rings=rings,
                                            basemap=_bm),
                    **_WP)
        with view[1]:
            fig = plots.posterior_panels(origin, proj.stations)
            if fig is None:
                st.caption("Posterior samples are available only for the oct-tree "
                           "solution.")
            else:
                st.plotly_chart(fig, **_WP)
                st.caption("Each dot is an oct-tree cell, coloured by its posterior "
                           "probability. A compact single-lobed cloud means the "
                           "hypocentre is genuinely determined; an elongated or "
                           "multi-lobed cloud indicates an uncertainty that a linearised "
                           "solver would not reveal.")
            d = plots.depth_marginal(origin)
            if d is not None:
                st.plotly_chart(d, **_WP)
        with view[2]:
            st.plotly_chart(plots.residual_panels(origin), **_WP)
            rows = [r.to_dict() for r in origin.residuals]
            if rows:
                df = pd.DataFrame(rows)[["station", "phase", "branch", "residual_s",
                                         "sigma_s", "distance_km", "azimuth_deg",
                                         "takeoff_deg", "used"]]
                st.dataframe(df.round(4), **_W, height=280)
        with view[3]:
            red = st.number_input("Reduction velocity (km/s, 0 for none)", 0.0, 12.0,
                                  6.0, 0.5)
            st.plotly_chart(
                _ttc_cached(ss, origin,
                                        reduction_velocity_kms=red or None),
                **_WP)
        with view[4]:
            if proj.stream is not None:
                comp = st.selectbox("Component", ["Z", "N", "E"], key="rs_comp")
                red2 = st.number_input("Reduction velocity (km/s)", 0.0, 12.0, 6.0, 0.5,
                                       key="rs_red")
                sc = st.slider("Trace amplitude", 0.2, 5.0, 1.0, 0.1, key="rs_scale")
                st.plotly_chart(
                    picker.record_section_figure(
                        ss.display_stream if ss.display_stream is not None else proj.stream,
                        origin, proj.stations, proj.picks, ss.engine(),
                        reduction_velocity_kms=red2 or None, scale=sc, component=comp),
                    **_WP)
        with view[5]:
            diag = dict(origin.diagnostics or {})
            diag.pop("posterior", None)
            diag.pop("posterior_flat", None)
            diag.pop("depth_samples", None)
            st.json(diag, expanded=False)
            if ss.mcmc_result is not None and "MCMC" in (origin.method or ""):
                st.markdown("##### Posterior corner plot")
                st.plotly_chart(plots.mcmc_corner(ss.mcmc_result),
                                **_WP)


# ==========================================================================
#  Magnitude tab
# ==========================================================================
#: Distance range over which each magnitude scale is *defined*.  These are
#: properties of the scales themselves, not of any region: ML is calibrated to
#: about 1000 km, mb is a teleseismic body-wave scale defined by IASPEI over
#: 20-100 degrees, Md is a coda measurement that stops being meaningful once
#: the coda merges into the noise, and a spectral moment can be measured at any
#: distance where the instrument response is known and the phase is a body wave.
SCALE_VALIDITY = {
    "Mw": (0.0, 1.0e5, "any distance with a known instrument response"),
    "ML": (0.0, 1000.0, "0-1000 km (IASPEI standard ML calibration)"),
    "Md": (0.0, 600.0, "local coda; needs coefficients calibrated for your network"),
    "mb": (20.0 * 111.195, 100.0 * 111.195, "20-100 degrees (IASPEI teleseismic mb)"),
}


def _scale_applicability(origin) -> Dict[str, Any]:
    """Which scales the *observed* distances support, purely from the data."""
    d = [r.distance_km for r in (origin.residuals or [])
         if np.isfinite(r.distance_km)]
    if not d:
        return {"ok": False}
    dmin, dmax = float(min(d)), float(max(d))
    out = {"ok": True, "dmin": dmin, "dmax": dmax, "scales": {}}
    for name, (lo, hi, why) in SCALE_VALIDITY.items():
        n_in = sum(1 for x in d if lo <= x <= hi)
        out["scales"][name] = {"n_in_range": n_in, "why": why,
                               "applicable": n_in >= 1}
    return out


def _tab_magnitude(ss: LocationSession) -> None:
    proj = _require_project(ss)
    if proj is None:
        return
    if not proj.origins:
        st.info("Locate the event first — every magnitude needs the hypocentre.")
        return
    cfg = ss.magnitude_config
    origin = proj.origins[0]

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>📏 Magnitude Computation Settings</div>", unsafe_allow_html=True)
        app = _scale_applicability(origin)
        if app["ok"]:
            sig = f"{origin.time}|{origin.latitude:.4f}|{origin.longitude:.4f}"
            if getattr(ss, "magnitude_autoset_for", None) != sig:
                ss.magnitude_autoset_for = sig
                cfg.compute_mw = True
                cfg.compute_ml = app["scales"]["ML"]["applicable"]
                cfg.compute_md = app["scales"]["Md"]["applicable"]
                cfg.compute_mb = app["scales"]["mb"]["applicable"]
            st.caption(
                f"Observed distances {app['dmin']:.0f}–{app['dmax']:.0f} km "
                f"({app['dmin'] / 111.195:.2f}°–{app['dmax'] / 111.195:.2f}°). "
                f"Scales are pre-selected from that range alone."
            )

        def _label(name, text):
            if not app["ok"]:
                return text
            info = app["scales"][name]
            mark = "✓" if info["applicable"] else "✗"
            return f"{text}  {mark}"

        c = st.columns(4)
        cfg.compute_mw = c[0].checkbox(_label("Mw", "Mw (spectral)"), value=cfg.compute_mw,
                                       help=SCALE_VALIDITY["Mw"][2])
        cfg.compute_ml = c[1].checkbox(_label("ML", "ML"), value=cfg.compute_ml,
                                       help=SCALE_VALIDITY["ML"][2])
        cfg.compute_md = c[2].checkbox(_label("Md", "Md (duration)"), value=cfg.compute_md,
                                       help=SCALE_VALIDITY["Md"][2])
        cfg.compute_mb = c[3].checkbox(_label("mb", "mb (body wave)"), value=cfg.compute_mb,
                                       help=SCALE_VALIDITY["mb"][2])

        if app["ok"]:
            rows = []
            for name in ("Mw", "ML", "Md", "mb"):
                info = app["scales"][name]
                rows.append({
                    "scale": name,
                    "defined over": info["why"],
                    "stations in range": info["n_in_range"],
                    "applicable here": "yes" if info["applicable"] else "no",
                })
            with st.expander("Why these scales, for this event", expanded=False):
                st.dataframe(pd.DataFrame(rows), **_W)
                st.caption(
                    "Applicability is decided by the measured source–receiver "
                    "distances for this event, not by region."
                )

        # Units of the waveforms: the response is removed only from counts.
        try:
            from ..mechanism.components import guess_units as _guess_units
        except ImportError:                                     # pragma: no cover
            from modules.mechanism.components import guess_units as _guess_units
        _det_units, _det_why = _guess_units(proj.stream)
        _unit_opts = ["auto", "counts", "displacement", "velocity", "acceleration"]
        _unit_labels = {
            "auto": "Automatic (" + (f"detected: {_det_units}" if _det_units
                                      else "not determined") + ")",
            "counts": "Raw counts (the response is removed here)",
            "displacement": "Displacement, m (response already removed)",
            "velocity": "Velocity, m/s (response already removed)",
            "acceleration": "Acceleration, m/s² (response already removed)",
        }
        cfg.input_units = st.selectbox(
            "Waveform units", _unit_opts,
            index=_unit_opts.index(getattr(cfg, "input_units", "auto")
                                   if getattr(cfg, "input_units", "auto") in _unit_opts
                                   else "auto"),
            format_func=lambda o: _unit_labels[o], key="eq_mag_input_units",
            help="The instrument response is removed only from raw counts. "
                 "Waveforms whose response was removed earlier, for example on "
                 "the Data Processing page, are used as they are; removing the "
                 "response a second time divides the amplitudes by the instrument "
                 "gain and lowers Mw by about six units. 'Automatic' reads the "
                 "units from the processing history or the SAC IDEP header.")
        st.caption(f"Detected units: **{_det_units or 'not determined'}** ({_det_why}).")

        if proj.inventory is None and _det_units in (None, "counts"):
            st.warning("No instrument responses loaded. Mw and ML require them; "
                       "load StationXML or dataless SEED in the **Data** tab.")

        with st.expander("Spectral Mw settings", expanded=cfg.compute_mw):
            a, b, c2 = st.columns(3)
            cfg.mw_phase = a.selectbox("Phase", ["S", "P", "both"],
                                       index=["S", "P", "both"].index(cfg.mw_phase))
            cfg.spectral_model = a.selectbox("Source model", ["brune", "boatwright"],
                                             index=["brune", "boatwright"]
                                             .index(cfg.spectral_model))
            cfg.spreading = a.selectbox(
                "Geometrical spreading", ["ray", "hypocentral"],
                index=["ray", "hypocentral"].index(cfg.spreading),
                help="'ray' uses exact 1-D ray-tube spreading.")
            cfg.signal_window_s = b.number_input("Signal window (s)", 0.5, 60.0,
                                                 float(cfg.signal_window_s), 0.5)
            cfg.noise_window_s = b.number_input("Noise window (s)", 0.5, 60.0,
                                                float(cfg.noise_window_s), 0.5)
            cfg.min_snr = b.number_input("Minimum SNR", 1.0, 20.0, float(cfg.min_snr), 0.5)
            cfg.fmin_hz = c2.number_input("f min (Hz)", 0.05, 20.0, float(cfg.fmin_hz), 0.05)
            cfg.fmax_hz = c2.number_input("f max (Hz)", 1.0, 100.0, float(cfg.fmax_hz), 1.0)
            cfg.fit_tstar = c2.checkbox("Fit attenuation t*", value=cfg.fit_tstar)
            st.caption(f"Radiation coefficients {cfg.radiation_p} (P) and "
                       f"{cfg.radiation_s} (S), free-surface factor "
                       f"{cfg.free_surface}.")

        with st.expander("ML and Md settings", expanded=False):
            a, b = st.columns(2)
            cfg.ml_relation = a.selectbox("ML attenuation relation",
                                          ["iaspei", "hutton_boore", "richter"],
                                          index=["iaspei", "hutton_boore", "richter"]
                                          .index(cfg.ml_relation))
            cfg.ml_components = a.selectbox("ML components",
                                            ["horizontal", "vertical", "all"],
                                            index=["horizontal", "vertical", "all"]
                                            .index(cfg.ml_components))
            coeff = b.text_input("Md coefficients a, b, c",
                                 value=", ".join(str(v) for v in cfg.md_coefficients))
            try:
                vals = [float(x) for x in coeff.replace(",", " ").split()]
                if len(vals) == 3:
                    cfg.md_coefficients = tuple(vals)
            except ValueError:
                pass
            b.caption(
                "Md = a + b·log₁₀(τ) + c·Δ_km. τ is coda duration from origin time.")

        if st.button("⚡ Compute Magnitudes", type="primary", use_container_width=True):
            eng = ss.engine()
            with st.spinner("Measuring amplitudes and fitting spectra…"):
                try:
                    mags = compute_magnitudes(proj.stream, proj.inventory, origin,
                                              proj.picks, proj.stations, eng, cfg)
                    proj.magnitudes = mags
                    if mags:
                        st.success(" · ".join(
                            f"{m.magnitude_type} {m.value:.2f} ± {m.uncertainty:.2f} "
                            f"({m.station_count} sta)" for m in mags))
                    else:
                        st.warning("No magnitude could be computed. Check that waveforms cover picks.")
                except Exception as exc:
                    st.error(f"Magnitude computation failed: {exc}")
                    with st.expander("Traceback"):
                        st.code(traceback.format_exc())

    if not proj.magnitudes:
        return

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>✨ Estimated Magnitudes</div>", unsafe_allow_html=True)
        cols = st.columns(len(proj.magnitudes))
        for col, m in zip(cols, proj.magnitudes):
            col.metric(m.magnitude_type, f"{m.value:.2f}",
                       f"± {m.uncertainty:.2f} ({m.station_count} sta)"
                       if np.isfinite(m.uncertainty) else None, delta_color="off")

        for m in proj.magnitudes:
            with st.expander(f"{m.magnitude_type} detail", expanded=(m.magnitude_type == "Mw")):
                st.caption(f"{m.method} — {m.scale_reference}")
                _iu = (m.diagnostics or {}).get("input_units")
                if _iu:
                    st.caption("Input waveforms: " + _iu
                               + (" (instrument response removed here)" if _iu == "counts"
                                  else " (instrument response already removed; not removed again)")
                               + f"; evidence: {(m.diagnostics or {}).get('input_units_evidence', '')}.")
                if m.moment_nm:
                    st.caption(f"M₀ = {m.moment_nm:.3e} N m"
                               + (f", median corner frequency "
                                  f"{m.diagnostics.get('median_fc_hz', float('nan')):.2f} Hz, "
                                  f"median stress drop "
                                  f"{m.diagnostics.get('median_stress_drop_mpa', float('nan')):.2f} MPa"
                                  if m.diagnostics.get("median_fc_hz") else ""))
                rows = [{k: v for k, v in s.items() if k != "spectrum"}
                        for s in (m.station_magnitudes or [])]
                if rows:
                    st.dataframe(pd.DataFrame(rows).round(4), **_W,
                                 height=240)
                fig = plots.spectra_figure(m)
                if fig is not None:
                    st.plotly_chart(fig, key=f"eq_mag_spectra_{proj.magnitudes.index(m)}", **_WP)
                warn = (m.diagnostics or {}).get("warnings") or []
                if warn:
                    with st.expander("Stations skipped and why"):
                        st.code("\n".join(warn))
                cal = (m.diagnostics or {}).get("calibration_warning")
                if cal:
                    st.warning(cal)


# ==========================================================================
#  Export tab
# ==========================================================================
def _tab_export(ss: LocationSession) -> None:
    proj = _require_project(ss)
    if proj is None:
        return
    if not proj.origins and not proj.picks:
        st.info("Nothing to export yet.")
        return

    origin = proj.origins[0] if proj.origins else None
    event = Event(event_id=proj.current_event_id or proj.suggest_event_id(),
                  origin=origin,
                  alternative_origins=proj.origins[1:] if len(proj.origins) > 1 else [],
                  magnitudes=proj.magnitudes, picks=proj.picks)

    # The same action as "Save event" on the Project tab, placed here so the
    # event is saved to the project (and its catalogue) before moving on.
    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>📁 Save this event to the project</div>",
                    unsafe_allow_html=True)
        if not proj.path:
            st.caption("Temporary session: create or open a project in the Project tab "
                       "to save events and build a catalogue.")
        else:
            try:
                _saved = os.path.isdir(os.path.join(proj.events_dir(), event.event_id))
            except Exception:                                  # noqa: BLE001
                _saved = False
            s1, s2 = st.columns([1, 2])
            if s1.button("💾 Save event", key="exp_save_event", type="primary", **_WB):
                try:
                    eid = proj.save_event()
                    st.success(f"Saved event {proj.current_event_id} to {eid}")
                except Exception as exc:
                    st.error(f"Save failed: {exc}")
            else:
                s2.caption(f"Event {event.event_id}: "
                           + ("a saved copy exists in the project; saving again updates it "
                              "with the current picks, location and magnitudes."
                              if _saved else "not yet saved in the project. Saving adds it to "
                              "the catalogue; the downloads below do not."))

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>💾 Seismic Data & Phase Files</div>", unsafe_allow_html=True)
        c = st.columns(3)
        c[0].download_button("QuakeML (.xml)",
                             _lazy(lambda: _safe(lambda: export_mod.to_quakeml(
                                 event, author=proj.author))),
                             file_name=f"{event.event_id}.quakeml.xml",
                             mime="application/xml", **_WD)
        c[0].download_button("NonLinLoc phases (.obs)",
                             _lazy(lambda: export_mod.to_nlloc_obs(proj.picks)),
                             file_name=f"{event.event_id}.obs",
                             mime="text/plain", **_WD)
        c[0].download_button("HYPO71 phases",
                             _lazy(lambda: export_mod.to_hypo71(proj.picks, event.event_id)),
                             file_name=f"{event.event_id}.hypo71",
                             mime="text/plain", **_WD)
        c[1].download_button("Picks (CSV)", _lazy(lambda: export_mod.picks_to_csv(proj.picks)),
                             file_name=f"{event.event_id}_picks.csv",
                             mime="text/csv", **_WD)
        if origin is not None:
            c[1].download_button("Residuals (CSV)", _lazy(lambda: export_mod.residuals_to_csv(origin)),
                                 file_name=f"{event.event_id}_residuals.csv",
                                 mime="text/csv", **_WD)
            c[1].download_button("Solution (JSON)",
                                 _lazy(lambda: json.dumps(origin.to_dict(), indent=2)),
                                 file_name=f"{event.event_id}_origin.json",
                                 mime="application/json", **_WD)
        for m in proj.magnitudes:
            csv = export_mod.station_magnitudes_to_csv(m)
            if csv:
                c[2].download_button(f"{m.magnitude_type} station table (CSV)", csv,
                                     file_name=f"{event.event_id}_{m.magnitude_type}.csv",
                                     mime="text/csv", **_WD)

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>🗺️ Map Figure (PDF, PNG, EPS or SVG)</div>", unsafe_allow_html=True)
        if origin is not None:
            f1, f2 = st.columns([1, 3])
            fmt = f1.selectbox("Format", ["pdf", "png", "eps", "svg"])
            dpi = f1.number_input("Resolution of PNG output (dpi)", 100, 900, 300, 50,
                                  help="PDF, EPS and SVG are vector formats; the resolution "
                                       "applies to PNG and to any shaded topography.")
            pub_relief = f1.checkbox("Shaded topography", value=True,
                                     key="loc_pub_relief")
            with f1:
                from utils import gmt_maps
                _pub_gmt = gmt_maps.choose("loc_pub_map", alternative="Matplotlib",
                                           label="Figure drawn with")
            if f2.button("Render map figure", **_WB):
                from utils import gmt_maps
                title = (f"{event.event_id}   {origin.latitude:.3f}°, "
                         f"{origin.longitude:.3f}°, {origin.depth_km:.1f} km")
                try:
                    if _pub_gmt:
                        data = plots.publication_map_gmt(
                            proj.stations, origin, proj.picks, title=title,
                            relief=pub_relief, fmt=fmt, dpi=int(dpi))
                        preview = data if fmt == "png" else plots.publication_map_gmt(
                            proj.stations, origin, proj.picks, title=title,
                            relief=pub_relief, fmt="png", dpi=150)
                        st.download_button(f"Download map.{fmt}", data,
                                           file_name=f"{event.event_id}_map.{fmt}",
                                           mime="application/octet-stream")
                        gmt_maps.show(preview, where=(origin.longitude, origin.latitude))
                        st.caption("Drawn with GMT (PyGMT); country and state outlines "
                                   "from DCW-GMT.")
                    else:
                        buf = io.BytesIO()
                        fig = plots.publication_map(proj.stations, origin,
                                                    proj.picks, title=title)
                        fig.savefig(buf, format=fmt, dpi=int(dpi), bbox_inches="tight")
                        st.download_button(f"Download map.{fmt}", buf.getvalue(),
                                           file_name=f"{event.event_id}_map.{fmt}",
                                           mime="application/octet-stream")
                        st.pyplot(fig)
                except Exception as exc:
                    st.error(f"The figure could not be drawn: {exc}")
        else:
            st.caption("Locate an event to draw the map figure.")

    _sac_header_export_panel(ss, proj, origin, event)

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>📄 Methods Summary (Paper Ready)</div>", unsafe_allow_html=True)
        st.caption("Generated directly from the active calculation settings.")
        if origin is not None:
            text = export_mod.methods_paragraph(
                origin, proj.magnitudes,
                proj.velocity_model.name if proj.velocity_model else "",
                len({p.station for p in proj.picks}))
            st.text_area("Methods", value=text, height=220, label_visibility="collapsed")
            st.download_button("Download methods (txt)", text,
                               file_name=f"{event.event_id}_methods.txt",
                               mime="text/plain")
        else:
            st.caption("Locate an event to generate the methods paragraph.")


# Download contents are made when the button is pressed (Streamlit's deferred
# data) rather than on every rerun; older Streamlit gets them made at once.
_DL_LAZY = "callable" in (getattr(st.download_button, "__doc__", "") or "")


def _lazy(fn):
    return fn if _DL_LAZY else fn()


def _theoretical_cached(ss, eng, origin, stations):
    """Predicted P and S times for the overlay, remembered for this origin,
    station set and velocity model (recomputing them cost ~1 s per click)."""
    key = (getattr(ss, "_engine_key", None), round(float(origin.latitude), 6),
           round(float(origin.longitude), 6), round(float(origin.depth_km), 4), str(origin.time),
           tuple(sorted((c, s.latitude, s.longitude, s.elevation_m)
                        for c, s in stations.items())))
    cache = st.session_state.setdefault("_eq_theoretical_cache", {})
    if key not in cache:
        if len(cache) > 64:
            cache.clear()
        cache[key] = picker.theoretical_arrivals(eng, origin, stations)
    return cache[key]


def _ttc_cached(ss, origin, *args, **kw):
    """Travel-time curve of a solution, remembered for this solution, velocity
    model and reduction velocity (it is recomputed only when one of them changes)."""
    res = getattr(origin, "residuals", None) or []
    key = (getattr(ss, "_engine_key", None), str(origin.time), round(float(origin.latitude), 6),
           round(float(origin.longitude), 6), round(float(origin.depth_km), 4), len(res),
           repr(args), repr(sorted(kw.items())))
    cache = st.session_state.setdefault("_eq_ttc_cache", {})
    if key not in cache:
        if len(cache) > 16:
            cache.clear()
        cache[key] = plots.travel_time_curve(origin, ss.engine(), *args, **kw)
    return cache[key]


def _safe(fn) -> str:
    try:
        return fn()
    except Exception as exc:
        return f"<!-- export failed: {exc} -->"


# --------------------------------------------------------------------------
#  Export: the hypocentre written into the SAC headers of the waveforms
# --------------------------------------------------------------------------
def _sac_header_export_panel(ss: "LocationSession", proj, origin, event) -> None:
    """Stamp the hypocentre *and* the phase picks into the waveform headers.

    This is what turns a located event into waveforms that the later modules
    can work with on their own: ``dist``, ``gcarc``, ``az`` and ``baz`` are
    recomputed from the event and station coordinates, and those four are what
    the source-parameter, moment-tensor and receiver-function paths read.

    The arrivals that produced the hypocentre are written in the same pass, to
    ``a``/``ka`` and ``t0``/``kt0`` with the first motion on the tail of the P
    label and in ``user7``.  Picking once and writing once is not merely
    convenient: a second picking pass over the same waveforms would produce a
    second, slightly different set of arrivals, and the file would then
    disagree with the hypocentre it carries.
    """
    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>🎯 Waveforms with the Hypocentre and Picks in the SAC Header</div>",
                    unsafe_allow_html=True)
        st.caption(
            "Writes evla, evlo, evdp (km), mag and the origin time o into every trace, "
            "recomputes dist, gcarc, az and baz from the event and station coordinates, "
            "and writes the picks this event was located from into a/ka and t0/kt0 \u2014 "
            "so no second picking pass is needed before source parameters, focal "
            "mechanism or moment tensor."
        )

        stream = getattr(proj, "stream", None)
        if origin is None:
            st.caption("Locate an event first — there is no hypocentre to write.")
            return
        if stream is None or not len(stream):
            st.caption("No waveforms are loaded in this project.")
            return

        mag_types = [str(m.magnitude_type) for m in proj.magnitudes
                     if m is not None and np.isfinite(getattr(m, "value", float("nan")))]
        c1, c2 = st.columns([2, 3])
        if mag_types:
            order = [t for t in ("Mw", "ML", "Md", "mb") if t in mag_types]
            order += [t for t in mag_types if t not in order]
            chosen = c1.selectbox("Magnitude to write into `mag`", order,
                                  key="eq_sac_mag_choice")
        else:
            chosen = None
            c1.caption("No magnitude computed — `mag` will be left as it is.")
        c2.caption(
            f"{len(stream)} trace(s) · origin {origin.latitude:.4f}°, {origin.longitude:.4f}°, "
            f"{origin.depth_km:.2f} km · {origin.time}"
        )

        # ---- phase picks --------------------------------------------------
        n_pol = sum(1 for p in proj.picks
                    if export_mod.polarity_letter(getattr(p, "polarity", "?")))
        n_pp = sum(1 for p in proj.picks if p.phase_type == "P")
        n_ss = sum(1 for p in proj.picks if p.phase_type == "S")

        st.markdown("**Phase picks**")
        if not proj.picks:
            st.caption("No picks on this event \u2014 only the hypocentre will be written.")
            write_picks = False
            pick_opts: Dict[str, Any] = {}
        else:
            st.caption(
                f"{n_pp} P and {n_ss} S pick(s), {n_pol} with a first motion. "
                "P goes to `a`/`ka`, S to `t0`/`kt0`; the pick uncertainties to "
                "`user5`/`user6`, the first motion to the tail of `ka` and to "
                "`user7`, the picker to `kuser0` and the onsets to `kuser1`/`kuser2`."
            )
            p1, p2 = st.columns(2)
            write_picks = p1.checkbox(
                "Write the picks into the headers", value=True,
                key="eq_sac_write_picks",
                help="Uncheck to write the hypocentre only, leaving any existing "
                     "a / t0 exactly as they are.")
            all_comp = p1.checkbox(
                "Write each arrival to all components of its station", value=True,
                key="eq_sac_all_components",
                help="An arrival is a property of the station, not of one channel. "
                     "The later modules read the header of whichever component they "
                     "are working on, so all three need it.")
            overwrite_picks = p2.checkbox(
                "Overwrite existing a / t0", value=True,
                key="eq_sac_overwrite_picks",
                help="Off keeps any arrival already in the file and reports the "
                     "arrivals retained. This is appropriate when the waveforms contain "
                     "earlier readings by an analyst that should be preserved.")
            vert_only = p2.checkbox(
                "First motion on vertical components only", value=True,
                key="eq_sac_pol_vertical",
                help="On a horizontal the sign of the first swing is a projection "
                     "that depends on the back azimuth; it is not a P polarity and "
                     "writing it there would mislead the focal-mechanism module.")
            pick_opts = {
                "all_components": bool(all_comp),
                "overwrite": bool(overwrite_picks),
                "polarity_on_vertical_only": bool(vert_only),
            }
            if n_pol == 0:
                st.info(
                    "None of the picks carries a first motion. The focal-mechanism "
                    "module needs polarities \u2014 set them in the **Pick** tab, or on "
                    "the pick table, before writing the headers."
                )

        label = ("Write the hypocentre and picks into the SAC headers"
                 if write_picks and proj.picks
                 else "Write the hypocentre into the SAC headers")
        if st.button(label, type="primary", **_WB):
            try:
                priority = ([chosen] if chosen else []) + ["Mw", "ML", "Md", "mb"]
                _stream, report = export_mod.stamp_event_into_sac_headers(
                    stream, origin, picks=proj.picks,
                    magnitudes=proj.magnitudes, stations=proj.stations,
                    event_id=event.event_id, magnitude_priority=priority,
                    write_picks=bool(write_picks), **pick_opts,
                )
                files = [(export_mod.sac_filename(tr, event.event_id),
                          export_mod.trace_to_sac_bytes(tr)) for tr in _stream]
                st.session_state["eq_sac_stamped_files"] = files
                st.session_state["eq_sac_stamped_report"] = report
                st.session_state["eq_sac_stamped_event"] = event.event_id
                # downstream modules read the same stream object
                st.session_state["eq_transferred_stream"] = _stream
                pr = report.get("picks") or {}
                st.toast(
                    f"Hypocentre written into {report['n_traces']} SAC header(s)"
                    + (f"; {pr.get('n_p_written', 0)} P and "
                       f"{pr.get('n_s_written', 0)} S arrivals"
                       if pr else "") + "."
                )
            except Exception as exc:
                st.error(f"Could not write the SAC headers: {exc}")
                return

        files = st.session_state.get("eq_sac_stamped_files")
        report = st.session_state.get("eq_sac_stamped_report")
        if not files:
            return

        if report.get("missing_station_coordinates"):
            st.warning(
                "No station coordinates for "
                + ", ".join(report["missing_station_coordinates"][:8])
                + (" …" if len(report["missing_station_coordinates"]) > 8 else "")
                + " — dist, az, baz and gcarc could not be computed for those traces."
            )
        mag_txt = (f"{report['magnitude_type']} {report['magnitude']:.2f}"
                   if report.get("magnitude") is not None else "none")
        pr = report.get("picks") or {}
        st.success(
            f"{report['n_traces']} trace(s) stamped \u00b7 geometry computed for "
            f"{report['n_with_geometry']} \u00b7 magnitude written: {mag_txt}"
            + (f" \u00b7 {pr['n_p_written']} P and {pr['n_s_written']} S arrivals, "
               f"{pr['n_polarities']} first motion(s)" if pr else "")
        )
        if pr and pr.get("skipped_existing"):
            st.info(
                f"{len(pr['skipped_existing'])} arrival(s) already in the file were "
                "kept: " + ", ".join(pr["skipped_existing"][:8])
                + (" \u2026" if len(pr["skipped_existing"]) > 8 else "")
            )

        def _h(sac, key, fmt="{:.3f}"):
            """A header for the preview table, or an em dash when SAC's null."""
            v = sac.get(key)
            if isinstance(v, str):
                return v.strip() or "\u2014"
            try:
                f = float(v)
            except (TypeError, ValueError):
                return "\u2014"
            if not np.isfinite(f) or abs(f + 12345.0) < 1e-3:
                return "\u2014"
            return fmt.format(f)

        try:
            rows = []
            for tr in proj.stream:
                sac = getattr(tr.stats, "sac", {}) or {}
                rows.append({
                    "trace": tr.id,
                    "dist (km)": _h(sac, "dist", "{:.2f}"),
                    "az (\u00b0)": _h(sac, "az", "{:.1f}"),
                    "baz (\u00b0)": _h(sac, "baz", "{:.1f}"),
                    "o (s)": _h(sac, "o", "{:.3f}"),
                    "a = P (s)": _h(sac, "a"),
                    "ka": _h(sac, "ka"),
                    "t0 = S (s)": _h(sac, "t0"),
                    "kt0": _h(sac, "kt0"),
                    "\u03c3P (s)": _h(sac, "user5", "{:.2f}"),
                    "\u03c3S (s)": _h(sac, "user6", "{:.2f}"),
                    "polarity": {"1": "up", "-1": "down"}.get(
                        _h(sac, "user7", "{:.0f}"), "\u2014"),
                })
            st.dataframe(pd.DataFrame(rows), **_wkw(st.dataframe, True), hide_index=True)
            st.caption(
                "\u2014 means the header is unset. Every time is seconds after the "
                "trace start, which is also the SAC reference time (`b` = 0, "
                "`iztype` = IB), so `o`, `a` and `t0` read correctly in SAC itself."
            )
        except Exception:
            pass

        st.divider()
        dest = _folder_destination_selector(
            "Select Output Destination Directory",
            default_path="./extracted_seismic_data",
            key_prefix="eq_sac_out",
            presets=(("Default Folder", "./extracted_seismic_data"),
                     ("./extracted_data", "./extracted_data"),
                     ("./data/sac_output", "./data/sac_output")),
        )
        o1, o2 = st.columns(2)
        sub = o1.checkbox("Put them in a sub-folder named after the event",
                          value=True, key="eq_sac_subfolder")
        per_sta = o2.checkbox("One sub-folder per station", value=False,
                              key="eq_sac_by_station")

        b1, b2 = st.columns([2, 1])
        if b1.button(f"🚀 Save all {len(files)} SAC files to the folder",
                     type="primary", key="eq_sac_write_btn", **_WB):
            with st.spinner("Writing SAC files…"):
                try:
                    res = export_mod.write_stream_as_sac(
                        proj.stream, dest, event_id=event.event_id,
                        subfolder=bool(sub), by_station=bool(per_sta))
                except Exception as exc:
                    st.error(f"Could not write to that folder: {exc}")
                else:
                    if res["failed"]:
                        st.warning(
                            f"{len(res['failed'])} trace(s) could not be written: "
                            + "; ".join(f"{f['trace']} ({f['error']})"
                                        for f in res["failed"][:5])
                        )
                    st.success(
                        f"✅ Wrote **{res['n_written']}** of {res['n_total']} SAC files "
                        f"({res['bytes'] / 1e6:.1f} MB) into `{res['directory']}`"
                    )
                    with st.expander("Files written", expanded=False):
                        st.code("\n".join(os.path.basename(p) for p in res["written"]))

        b2.download_button(
            "📦 Download ZIP",
            export_mod.stream_to_sac_zip(proj.stream, event.event_id),
            file_name=f"{event.event_id}_sac_with_hypocentre.zip",
            mime="application/zip", key="eq_sac_zip_dl", **_WD)

        with st.expander("…or download one file at a time", expanded=False):
            cols = st.columns(3)
            for i, (name, blob) in enumerate(files):
                cols[i % 3].download_button(
                    name, blob, file_name=name,
                    mime="application/octet-stream",
                    key=f"eq_sac_dl_{i}", **_WD)


def _folder_destination_selector(label: str, default_path: str, key_prefix: str,
                                 presets: Sequence[Tuple[str, str]] = ()) -> str:
    """Preset buttons, a free-text path, and a resolved-target status line.

    The same destination widget the SEED extractor uses, so writing a folder of
    waveforms looks and behaves the same wherever it happens in the app.
    """
    st.markdown(f"**📁 {label}**")

    state_key = f"{key_prefix}_value"
    if state_key not in st.session_state:
        st.session_state[state_key] = default_path
    if presets:
        cols = st.columns(len(presets))
        for i, (caption, path) in enumerate(presets):
            if cols[i].button(caption, key=f"{key_prefix}_preset_{i}", **_WB):
                st.session_state[state_key] = path
                st.session_state.pop(f"{key_prefix}_path_input", None)

    dest = st.text_input("Destination Path (relative or absolute)",
                         value=st.session_state[state_key],
                         key=f"{key_prefix}_path_input")
    st.session_state[state_key] = dest

    abs_path = os.path.abspath(os.path.expanduser(dest.strip() or "."))
    exists = os.path.isdir(abs_path)
    writable = os.access(abs_path if exists else os.path.dirname(abs_path) or ".", os.W_OK)
    if exists and writable:
        status = "✅ Directory exists"
    elif exists:
        status = "⛔ Directory exists but is not writable"
    elif writable:
        status = "✨ Directory will be created on save"
    else:
        status = "⛔ Parent directory is missing or not writable"
    st.markdown(
        "<div style='background-color:#f1f5f9;border:1px solid #cbd5e1;"
        "border-radius:6px;padding:10px 14px;margin:6px 0 12px 0;'>"
        f"📍 <strong>Target Directory:</strong> <code>{abs_path}</code><br/>"
        f"Status: {status}</div>",
        unsafe_allow_html=True,
    )
    return dest


def _catalogue_map(ok: "pd.DataFrame") -> None:
    """The catalogue as a map, sized by magnitude where there is one.

    Plotly refuses a marker size of NaN outright -- it raises rather than
    skipping the point -- so an event located but never assigned a magnitude
    takes down the whole page.  That is not hypothetical: an event whose
    spectral fit failed has a latitude and no Mw, and one such row in a
    catalogue of hundreds was enough to break the tab.

    The size therefore comes from the first magnitude an event actually has,
    and any event with none is drawn at a fixed small size rather than
    dropped, because where an event is remains worth seeing even when how big
    it was is unknown.

    Drawn with GMT (``utils/gmt_maps.catalogue_map``); Plotly only when GMT
    is not installed.
    """
    ok = ok.copy()
    scales = [c for c in ("Mw", "ML", "Md", "mb") if c in ok]
    size_col = None
    if scales:
        mag = ok[scales[0]].astype(float)
        for c in scales[1:]:
            mag = mag.fillna(ok[c].astype(float))
        if mag.notna().any():
            floor = float(np.nanmin(mag.values))
            # Sizes must be finite and non-negative; shift so the smallest
            # magnitude is still a visible dot, and give the unmeasured ones
            # the same minimum rather than discarding them.
            ok["marker_size"] = (mag - floor + 1.0).fillna(0.6)
            ok["magnitude"] = mag.round(2)
            size_col = "marker_size"

    hover = {"marker_size": False}
    if "magnitude" in ok:
        hover["magnitude"] = True
    for c in ("depth_km", "rms_s", "gap_deg", "quality"):
        if c in ok:
            hover[c] = True

    from utils import gmt_maps
    if gmt_maps.choose("cat_map"):
        relief = st.checkbox("Shaded topography", value=False, key="cat_map_relief")
        png = gmt_maps.catalogue_map(
            ok["longitude"].astype(float).values, ok["latitude"].astype(float).values,
            ok["depth_km"].astype(float).values if "depth_km" in ok else None,
            ok["magnitude"].astype(float).values if "magnitude" in ok else None,
            relief=relief)
        gmt_maps.show(png, download_name="catalogue_map.png", key="cat_map_dl")
    else:
        _catalogue_map_plotly(ok, size_col, hover)
    if size_col is None:
        st.caption("No magnitudes in this catalogue, so every event is drawn "
                   "the same size; colour is depth.")
    else:
        n_nomag = int(ok["magnitude"].isna().sum())
        st.caption(
            f"Marker size is {scales[0]} where available, colour is depth."
            + (f" {n_nomag} event(s) have no magnitude and are drawn at the "
               "smallest size." if n_nomag else "")
        )


def _catalogue_map_plotly(ok, size_col, hover) -> None:
    """Fallback catalogue map when GMT is not installed."""
    import plotly.express as px
    kw = dict(lat="latitude", lon="longitude", color="depth_km",
              size=size_col, hover_name="event_id", hover_data=hover,
              color_continuous_scale="Turbo", zoom=6, height=520,
              size_max=18)
    _bm = st.selectbox("Base map", list(plots.BASEMAPS),
                       index=list(plots.BASEMAPS).index(plots.DEFAULT_BASEMAP),
                       key="cat_map_basemap")
    _style, _layers = plots.basemap_style(_bm)
    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(ok, map_style=_style, **kw)
        fig.update_layout(map_layers=_layers)
    else:
        fig = px.scatter_mapbox(ok, mapbox_style=_style, **kw)
        fig.update_layout(mapbox_layers=_layers)
    st.plotly_chart(fig, **_WP)


def _catalog_click(df: "pd.DataFrame") -> None:
    """The catalogue table, with a click selecting the event to inspect.

    Row selection arrived in Streamlit 1.35.  On anything older the table is
    drawn exactly as before and the event is chosen from the selector in the
    inspector, so the page keeps working rather than failing on a keyword the
    runtime does not know.
    """
    try:
        sel = st.dataframe(
            df, **_W, height=300, hide_index=True,
            on_select="rerun", selection_mode="single-row", key="eq_catalog_table")
    except TypeError:
        st.dataframe(df, **_W, height=300, hide_index=True)
        return
    rows = []
    try:
        rows = list(sel["selection"]["rows"])          # type: ignore[index]
    except Exception:
        rows = []
    if not rows:
        return
    try:
        eid = str(df.iloc[int(rows[0])]["event_id"])
    except Exception:
        return
    if eid and st.session_state.get("eq_inspect_event") != eid:
        st.session_state["eq_inspect_event"] = eid
        st.session_state.pop("eq_inspect_select", None)
        _rerun()


# --------------------------------------------------------------------------
#  Catalogue: inspect one saved event
# --------------------------------------------------------------------------
def _origin_label(o: Origin, i: int = 0) -> str:
    """A one-line name for an origin, good enough to choose between them."""
    eng = str(getattr(o, "engine", "") or "?")
    meth = str(getattr(o, "method", "") or "")
    like = "EDT" if "edt" in meth.lower() else ("L2" if "l2" in meth.lower() else ("Huber" if "huber" in meth.lower() else meth[:8]))
    rms = float(getattr(o, "rms_s", float("nan")))
    rms_txt = f"{rms:.3f} s" if np.isfinite(rms) else "rms n/a"
    return (f"{i}. {like or '?'} / {eng} · {o.depth_km:.1f} km · {rms_txt}")


def _event_summary_row(ev: Event) -> Dict[str, Any]:
    o = ev.origin
    mag = ev.preferred_magnitude("Mw") or ev.preferred_magnitude("ML")
    return {
        "event": ev.event_id,
        "origin time": str(getattr(o, "time", "")) if o else "—",
        "lat": f"{o.latitude:.4f}" if o else "—",
        "lon": f"{o.longitude:.4f}" if o else "—",
        "depth (km)": f"{o.depth_km:.2f}" if o else "—",
        "rms (s)": f"{o.rms_s:.3f}" if o and np.isfinite(o.rms_s) else "—",
        "picks": len(ev.picks),
        "M": f"{mag.magnitude_type} {mag.value:.2f}" if mag else "—",
    }


def _event_inspector(ss: LocationSession, proj: LocationProject) -> None:
    """Open a saved event and look at what it was located from.

    A catalogue row says where an event ended up; it says nothing about how it
    got there.  Deciding whether to trust a solution means seeing the arrivals
    behind it -- which station, which phase, how uncertain, and what residual
    each one ended up with -- and being able to change them without starting
    the event again from the waveforms.  That is what this panel is for.
    """
    events = proj.list_events()
    if not events:
        return

    with st.container(border=True):
        st.markdown("<div class='eq-panel-header'>\U0001F50E Inspect a Saved Event</div>",
                    unsafe_allow_html=True)

        key = "eq_inspect_event"
        if st.session_state.get(key) not in events:
            st.session_state[key] = events[0]
        c1, c2, c3 = st.columns([3, 1, 1])
        eid = c1.selectbox("Event", events, index=events.index(st.session_state[key]),
                           key="eq_inspect_select")
        st.session_state[key] = eid
        i = events.index(eid)
        if c2.button("← Previous", **_WB, disabled=i == 0):
            st.session_state[key] = events[i - 1]
            _rerun()
        if c3.button("Next →", **_WB, disabled=i >= len(events) - 1):
            st.session_state[key] = events[i + 1]
            _rerun()

        try:
            ev = proj.read_event(eid)
        except Exception as exc:
            st.error(f"Could not read {eid}: {exc}")
            return

        origin = ev.origin
        if origin is None:
            st.warning("This event was saved without a hypocentre — only its picks are shown.")
        else:
            m = st.columns(6)
            m[0].metric("Latitude", f"{origin.latitude:.4f}°")
            m[1].metric("Longitude", f"{origin.longitude:.4f}°")
            m[2].metric("Depth", f"{origin.depth_km:.2f} km",
                        help="Reported as 'fixed' below when it was not solved for.")
            m[3].metric("rms", f"{origin.rms_s:.3f} s"
                        if np.isfinite(origin.rms_s) else "—")
            m[4].metric("ERH / ERZ",
                        f"{origin.erh_km:.1f} / {origin.erz_km:.1f} km"
                        if np.isfinite(origin.erh_km) else "—")
            m[5].metric("Quality", str(origin.quality_code))
            st.caption(
                f"Origin time **{origin.time}** · {origin.n_picks_used} phase(s) used "
                f"({origin.n_p} P, {origin.n_s} S) · gap {origin.azimuthal_gap_deg:.0f}° "
                f"(secondary {origin.secondary_gap_deg:.0f}°) · nearest station "
                f"{origin.min_distance_km:.0f} km · depth {origin.depth_type} · "
                f"{origin.method or '?'} on {origin.engine or '?'} · model "
                f"{origin.velocity_model or '?'}"
            )
            if np.isfinite(origin.azimuthal_gap_deg) and origin.azimuthal_gap_deg > 180:
                st.warning(
                    f"Azimuthal gap {origin.azimuthal_gap_deg:.0f}°. With the network on "
                    "one side of the event, depth and epicentre trade off along that "
                    "azimuth and the formal errors understate the real uncertainty."
                )

        t_hypo, t_picks, t_resid, t_alt, t_act = st.tabs(
            ["Hypocentre", f"Picks ({len(ev.picks)})", "Residuals",
             f"Engines tried ({1 + len(ev.alternative_origins) if ev.origin else 0})",
             "Actions"])

        # ---------------------------------------------------------- hypocentre
        with t_hypo:
            if origin is None:
                st.caption("Nothing to show.")
            else:
                st.json(origin.to_dict(), expanded=False)
                if ev.magnitudes:
                    st.markdown("**Magnitudes**")
                    st.dataframe(pd.DataFrame([{
                        "type": m.magnitude_type, "value": round(float(m.value), 2),
                        "±": (round(float(m.uncertainty), 2)
                                   if np.isfinite(m.uncertainty) else None),
                        "stations": m.station_count, "method": m.method,
                    } for m in ev.magnitudes]), **_W, hide_index=True)
                vm = (ev.meta or {}).get("velocity_model") or {}
                if vm:
                    st.caption(f"Located with velocity model **{vm.get('name', '?')}** "
                               f"({len(vm.get('layers', []) or [])} layers).")

        # --------------------------------------------------------------- picks
        with t_picks:
            if not ev.picks:
                st.caption("This event carries no picks.")
            else:
                # Join on the wave *type*, not the phase string.  A pick is
                # recorded as 'P' or 'S'; the locator resolves which branch it
                # actually travelled and records the residual against 'Pg',
                # 'Pn', 'Pb3'... Matching the strings therefore matches almost
                # nothing, and the residual column -- the one number that says
                # whether a pick is any good -- comes out empty.
                resid = {}
                if origin is not None:
                    for r in origin.residuals:
                        key = (str(r.station),
                               "S" if str(r.phase).upper().startswith("S") else "P")
                        if key not in resid or (r.used and not resid[key].used):
                            resid[key] = r

                rows = []
                for p in sorted(ev.picks, key=lambda q: (q.station, q.phase_type, q.phase)):
                    r = resid.get((p.station, p.phase_type))
                    rows.append({
                        "station": p.station,
                        "phase": p.phase,
                        "branch": (str(r.branch or r.phase) if r is not None else "—"),
                        "channel": p.channel,
                        "time (UTC)": str(p.time),
                        "σ (s)": float(p.uncertainty_s),
                        "weight": int(p.weight_code),
                        "polarity": str(p.polarity),
                        "onset": str(p.onset),
                        "residual (s)": (round(float(r.residual_s), 3)
                                         if r is not None else None),
                        "dist (km)": (round(float(r.distance_km), 1)
                                      if r is not None else None),
                        "az (°)": (round(float(r.azimuth_deg), 0)
                                        if r is not None else None),
                        "method": p.method,
                        "use": bool(p.use),
                    })
                df_p = pd.DataFrame(rows)
                st.caption(
                    "σ, weight, polarity, onset and **use** are editable. **branch** "
                    "is the ray the locator decided this arrival travelled — a P read "
                    "as Pn where the distance implies Pg indicates a misinterpretation. "
                    "The residual is the one the saved solution produced; it "
                    "does not update until the event is relocated."
                )
                edited = st.data_editor(
                    df_p, **_WE, height=min(420, 60 + 35 * len(df_p)),
                    key=f"eq_inspect_picks_{eid}",
                    disabled=["station", "phase", "branch", "channel", "time (UTC)",
                              "residual (s)", "dist (km)", "az (°)", "method"])

                # to_numeric first: when no pick matched a residual the column
                # is all None with object dtype, and .abs() on that raises
                # rather than returning NaN.
                res_num = (pd.to_numeric(df_p["residual (s)"], errors="coerce")
                           if "residual (s)" in df_p else pd.Series(dtype=float))
                big = res_num.abs().max() if len(res_num) else None
                if big is not None and pd.notna(big) and big > 1.0:
                    worst = df_p.loc[res_num.abs().idxmax()]
                    st.warning(
                        f"Largest residual is {worst['residual (s)']:+.2f} s on "
                        f"{worst['station']} {worst['phase']}. A residual of more than "
                        "about a second at these distances is a misread or "
                        "mis-associated arrival rather than a velocity-model error."
                    )

                a1, a2, a3 = st.columns(3)
                if a1.button("\U0001F4BE Save these pick edits", type="primary",
                             key=f"eq_inspect_save_{eid}", **_WB):
                    by_key = {(p.station, p.phase): p for p in ev.picks}
                    n = 0
                    for _i, r in edited.iterrows():
                        p = by_key.get((str(r["station"]), str(r["phase"])))
                        if p is None:
                            continue
                        p.uncertainty_s = float(r["σ (s)"])
                        p.weight_code = int(r["weight"])
                        p.polarity = str(r["polarity"])
                        p.onset = str(r["onset"])
                        p.use = bool(r["use"])
                        n += 1
                    try:
                        proj.update_event(eid, picks=ev.picks,
                                          note="pick attributes edited")
                    except Exception as exc:
                        st.error(f"Could not save: {exc}")
                    else:
                        st.success(f"{n} pick(s) written back to {eid}. "
                                   "Relocate to refresh the residuals.")

                if a2.button("\U0001F3AF Relocate from these picks",
                             key=f"eq_inspect_reloc_{eid}", **_WB):
                    _relocate_saved_event(ss, proj, eid, ev)

                a3.download_button("Picks (CSV)", export_mod.picks_to_csv(ev.picks),
                                   file_name=f"{eid}_picks.csv", mime="text/csv",
                                   key=f"eq_inspect_dl_{eid}", **_WD)

                fig = plots.wadati_diagram(ev.picks)
                if fig is not None:
                    st.plotly_chart(fig, key=f"eq_inspect_wadati_{eid}", **_WP)
                    st.caption(
                        "A point off the Wadati line is a misread or mis-associated "
                        "arrival; the slope is an independent estimate of Vp/Vs.")

        # ----------------------------------------------------------- residuals
        with t_resid:
            if origin is None or not origin.residuals:
                st.caption("The saved solution carries no residual table.")
            else:
                rr = pd.DataFrame([{
                    "station": r.station, "phase": r.phase,
                    "observed": str(r.observed), "predicted": str(r.predicted),
                    "residual (s)": round(float(r.residual_s), 4),
                    "σ (s)": round(float(r.sigma_s), 3),
                    "weight": round(float(r.weight), 3),
                    "dist (km)": round(float(r.distance_km), 2),
                    "az (°)": round(float(r.azimuth_deg), 1),
                    "takeoff (°)": round(float(r.takeoff_deg), 1),
                    "branch": r.branch, "used": bool(r.used),
                } for r in origin.residuals])
                st.dataframe(rr, **_W, hide_index=True)
                used = rr[rr["used"]]
                if len(used):
                    st.caption(
                        f"{len(used)} phase(s) used · mean residual "
                        f"{used['residual (s)'].mean():+.3f} s · "
                        f"max |residual| {used['residual (s)'].abs().max():.3f} s. "
                        "A mean far from zero is an origin-time bias; scatter without "
                        "bias is pick noise or an unmodelled velocity structure."
                    )
                st.download_button("Residuals (CSV)", rr.to_csv(index=False),
                                   file_name=f"{eid}_residuals.csv", mime="text/csv",
                                   key=f"eq_inspect_res_dl_{eid}", **_WD)

        # ------------------------------------------------------- alternatives
        with t_alt:
            all_origins = ([origin] if origin else []) + list(ev.alternative_origins)
            if len(all_origins) <= 1:
                st.caption(
                    "Only one solution was saved with this event. Run the engine "
                    "sweep in the **Locate** tab to record EDT and Huber on both the "
                    "1-D and TauP back-ends, so the spread between them is on file."
                )
            else:
                st.caption(
                    "Every solution saved with this event. The first is the preferred "
                    "one; the spread between them is a far better error estimate than "
                    "any single run's formal covariance."
                )
                rows = []
                for j, o in enumerate(all_origins):
                    rows.append({
                        "#": j, "preferred": j == 0,
                        "likelihood": ("EDT" if "edt" in str(o.method).lower()
                                       else "L2" if "l2" in str(o.method).lower()
                                       else "Huber" if "huber" in str(o.method).lower()
                                       else str(o.method)),
                        "engine": str(o.engine or "?"),
                        "lat": round(o.latitude, 4), "lon": round(o.longitude, 4),
                        "depth (km)": round(o.depth_km, 2),
                        "origin time": str(o.time),
                        "rms (s)": (round(float(o.rms_s), 4)
                                    if np.isfinite(o.rms_s) else None),
                        "ERH (km)": (round(float(o.erh_km), 2)
                                     if np.isfinite(o.erh_km) else None),
                        "ERZ (km)": (round(float(o.erz_km), 2)
                                     if np.isfinite(o.erz_km) else None),
                        "gap (°)": (round(float(o.azimuthal_gap_deg), 0)
                                         if np.isfinite(o.azimuthal_gap_deg) else None),
                        "Q": o.quality_code,
                    })
                st.dataframe(pd.DataFrame(rows), **_W, hide_index=True)

                lat = np.array([o.latitude for o in all_origins])
                lon = np.array([o.longitude for o in all_origins])
                dep = np.array([o.depth_km for o in all_origins])
                from .geodesy import geodetic_distance_az as _gd
                spread_km = max(
                    (_gd(lat.mean(), lon.mean(), la, lo)[0] for la, lo in zip(lat, lon)),
                    default=0.0)
                st.caption(
                    f"Horizontal spread across the engines **{spread_km:.1f} km**, "
                    f"depth spread **{dep.max() - dep.min():.1f} km**. When this "
                    "exceeds the reported ERH/ERZ, the formal errors are optimistic "
                    "and the spread is what should be quoted."
                )

                pick_alt = st.selectbox(
                    "Promote a solution to preferred",
                    [f"{j} — {_origin_label(o, j)}" for j, o in enumerate(all_origins)],
                    key=f"eq_inspect_alt_{eid}")
                if st.button("Make this the preferred solution",
                             key=f"eq_inspect_promote_{eid}", **_WB):
                    j = int(str(pick_alt).split(" ")[0])
                    new_pref = all_origins[j]
                    others = [o for k, o in enumerate(all_origins) if k != j]
                    try:
                        proj.update_event(eid, origin=new_pref,
                                          alternative_origins=others,
                                          note=f"preferred solution set to "
                                               f"{new_pref.method}/{new_pref.engine}")
                    except Exception as exc:
                        st.error(f"Could not update: {exc}")
                    else:
                        st.success(f"{new_pref.method}/{new_pref.engine} is now the "
                                   f"preferred solution for {eid}.")
                        _rerun()

        # ------------------------------------------------------------ actions
        with t_act:
            st.caption(
                "Loading brings the event's picks, solutions and waveforms into the "
                "working session, so the **Pick** and **Locate** tabs act on it. "
                "Anything currently in the session is replaced."
            )
            b1, b2 = st.columns(2)
            if b1.button("\U0001F4C2 Load this event into the working session",
                         type="primary", key=f"eq_inspect_load_{eid}", **_WB):
                try:
                    proj.load_event(eid, load_waveforms=True)
                except Exception as exc:
                    st.error(f"Could not load {eid}: {exc}")
                else:
                    ss.display_dirty = True
                    ss.invalidate_engine()
                    st.success(f"Loaded {eid} — "
                               f"{len(proj.picks)} pick(s), "
                               f"{len(proj.stream) if proj.stream else 0} trace(s).")
                    _rerun()

            edir = proj.event_directory(eid)
            st.caption(f"On disk: `{edir}`")
            try:
                files = sorted(os.listdir(edir))
                st.code("\n".join(
                    f"{f}  ({os.path.getsize(os.path.join(edir, f)) / 1024:.0f} kB)"
                    for f in files))
            except Exception:
                pass

            with b2.expander("Delete this event", expanded=False):
                st.warning(f"This removes `{edir}` and everything in it.")
                if st.checkbox("I am sure", key=f"eq_inspect_sure_{eid}"):
                    if st.button("Delete permanently", type="secondary",
                                 key=f"eq_inspect_del_{eid}", **_WB):
                        proj.delete_event(eid)
                        st.session_state.pop(key, None)
                        _rerun()


def _relocate_saved_event(ss: LocationSession, proj: LocationProject,
                          eid: str, ev: Event) -> None:
    """Re-run the location for a saved event from its (possibly edited) picks.

    The new solution is written back as the preferred one and the solution it
    replaces is kept as an alternative, so a relocation never destroys the
    result it was meant to improve.
    """
    engine = ss.engine()
    if engine is None:
        st.error("No velocity model on this project — set one in the Data tab.")
        return
    usable = [p for p in ev.picks if p.is_usable()]
    if len(usable) < ss.locator_config.min_picks:
        st.error(f"{len(usable)} usable pick(s); at least "
                 f"{ss.locator_config.min_picks} are needed.")
        return
    with st.spinner(f"Relocating {eid}…"):
        try:
            new = locate_event(ev.picks, proj.stations, engine, ss.locator_config)
        except Exception as exc:
            st.error(f"Relocation failed: {exc}")
            return
    prev = ([ev.origin] if ev.origin else []) + list(ev.alternative_origins)
    try:
        proj.update_event(eid, picks=ev.picks, origin=new,
                          alternative_origins=prev,
                          note=f"relocated with {new.method}/{new.engine}")
    except Exception as exc:
        st.error(f"Relocated, but could not save: {exc}")
        return
    old_rms = ev.origin.rms_s if ev.origin else float("nan")
    delta = (f" (was {old_rms:.3f} s)" if np.isfinite(old_rms) else "")
    st.success(
        f"{eid} relocated: {new.latitude:.4f}°, {new.longitude:.4f}°, "
        f"{new.depth_km:.2f} km, rms {new.rms_s:.3f} s{delta}. The previous "
        "solution is kept as an alternative."
    )
    _rerun()


# ==========================================================================
#  Catalogue tab
# ==========================================================================
def _tab_catalog(ss: LocationSession) -> None:
    proj = _require_project(ss)
    if proj is None:
        return
    if not proj.path:
        st.info("Catalogue is available once the project is saved to disk.")
        return

    rows = proj.read_catalog()
    if not rows:
        st.info("No events saved yet. Locate an event and press **Save event** in the Project tab.")
        return
    df = pd.DataFrame(rows)

    with st.container(border=True):
        st.markdown(f"<div class='eq-panel-header'>📚 Catalogue ({len(df)} events)</div>", unsafe_allow_html=True)
        st.caption("Click a row to open that event below.")
        _catalog_click(df)
        st.download_button("Download catalogue (CSV)", df.to_csv(index=False),
                           file_name=f"{proj.name}_catalog.csv", mime="text/csv")

        num = df.copy()
        for col in ("latitude", "longitude", "depth_km", "Mw", "ML", "Md", "mb"):
            if col in num:
                num[col] = pd.to_numeric(num[col], errors="coerce")
        ok = num.dropna(subset=["latitude", "longitude"]).copy()
        if len(ok):
            try:
                _catalogue_map(ok)
            except Exception as exc:                            # noqa: BLE001
                # A map that cannot be drawn must not take the catalogue and
                # the event inspector down with it.
                st.warning(f"The map could not be drawn ({exc}). The catalogue "
                           "and the event inspector below are unaffected.")

    _event_inspector(ss, proj)


# ==========================================================================
def _require_project(ss: LocationSession) -> Optional[LocationProject]:
    if ss.project is None:
        st.info("Open or create a project in the **Project** tab first.")
        return None
    if ss.project.velocity_model is None:
        ss.project.velocity_model = DEFAULT_MODEL()
    return ss.project
