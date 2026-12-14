"""
Example data sets shipped with the application.

Two open data sets let a new user run every module without downloading
anything, and compare the result with a published or reproducible answer:

* ``ridgecrest_2019_38472279``: the Mw 4.5 Ridgecrest aftershock of
  2019-07-07 05:38 UTC recorded by 32 broadband stations of the Southern
  California Seismic Network.  Raw miniSEED, SAC files carrying the SCEDC
  analyst picks and P polarities, and StationXML with the responses.  Used by
  Data Processing, Earthquake Location, Source Parameters, Moment Tensor and
  Focal Mechanism.
* ``receiver_function_XI_RAYN``: 275 teleseismic P records at station RAYN of
  the 1995-1997 broadband deployment on the Arabian Shield (network XI), as an
  import bundle with StationXML.  Used by Receiver Function.

The functions here have no Streamlit dependency except :func:`example_box`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

APP_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = APP_ROOT / "sample_data"

RIDGECREST_DIR = SAMPLE_DIR / "ridgecrest_2019_38472279"
RIDGECREST_SAC_DIR = RIDGECREST_DIR / "sac_picked"
RIDGECREST_RAW_DIR = RIDGECREST_DIR / "raw_mseed"
RIDGECREST_XML = RIDGECREST_DIR / "stations.xml"

RF_DIR = SAMPLE_DIR / "receiver_function_XI_RAYN"
RF_BUNDLE_DIR = RF_DIR / "bundle"
RF_XML = RF_DIR / "stations_XI_RAYN.xml"

RIDGECREST_TITLE = "Ridgecrest aftershock, 2019-07-07 05:38 UTC, Mw 4.5"
RF_TITLE = "Station XI.RAYN (Ar Rayn, Saudi Arabia), 275 teleseismic events, 1995-1997"

CITATIONS = (
    "California Institute of Technology and United States Geological Survey "
    "Pasadena (1926). Southern California Seismic Network. doi:10.7914/SN/CI.",
    "SCEDC (2013): Southern California Earthquake Data Center. Caltech. "
    "doi:10.7909/C3WD3xH1.",
    "IRIS/PASSCAL (1995). Broadband Seismic Characterization of the Arabian "
    "Shield, network XI (1995-1997). doi:10.7914/SN/XI_1995.",
)


def available(name: str) -> bool:
    """True when the named example ('ridgecrest' or 'rf') is installed."""
    if name == "ridgecrest":
        return RIDGECREST_SAC_DIR.is_dir() and RIDGECREST_XML.is_file()
    if name == "rf":
        return (RF_BUNDLE_DIR / "traces.json").is_file()
    raise KeyError(name)


def reference(name: str) -> Dict[str, Any]:
    """The reference values stored with an example (catalogue, published, expected)."""
    folder = {"ridgecrest": RIDGECREST_DIR, "rf": RF_DIR}[name]
    try:
        return json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def ridgecrest_sac_files() -> List[Path]:
    return sorted(RIDGECREST_SAC_DIR.glob("*.sac"))


def ridgecrest_raw_files() -> List[Path]:
    return sorted(RIDGECREST_RAW_DIR.glob("*.ms"))


def ridgecrest_inventory():
    from obspy import read_inventory
    return read_inventory(str(RIDGECREST_XML))


def ridgecrest_stream(headonly: bool = False):
    """The picked SAC files as one ObsPy stream (raw counts)."""
    from obspy import Stream, read
    st = Stream()
    for path in ridgecrest_sac_files():
        st += read(str(path), format="SAC", headonly=headonly)
    st.sort(keys=["network", "station", "location", "channel"])
    return st


def create_rf_example_project(project_root: str | Path) -> Dict[str, Any]:
    """
    Create a receiver-function project holding the XI.RAYN example.

    The bundle is ingested through the normal import contract and the station's
    StationXML is placed in the project cache, so response removal works exactly
    as it does for downloaded data.  Re-running on an existing example project
    updates it rather than duplicating anything.
    """
    from modules.receiver_function.core.rf_db import RFProject
    from modules.receiver_function.core.rf_import import ingest_trace_bundle

    root = Path(project_root)
    project = RFProject(root)
    report = ingest_trace_bundle(RF_BUNDLE_DIR, project, source_label="example")
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RF_XML, cache / "stations_XI_RAYN.xml")
    ref = reference("rf")
    project.write_config({
        "project": {"description": f"Example data: {RF_TITLE}"},
        "preprocess": {"remove_response": True, "rotation": "ZRT",
                       "target_sampling_rate": 20.0, "window_start": -10.0,
                       "window_end": 120.0, "bandpass": [0.05, 2.0]},
        "deconvolution": {"method": "iterative", "gauss_a": 2.5},
        "qc": {"min_snr": 4.0},
        "hk": {"h_min": 20.0, "h_max": 60.0, "k_min": 1.6, "k_max": 2.0, "vp": 6.3},
        "example": {"name": "receiver_function_XI_RAYN",
                    "expected": ref.get("application_result", {})},
    })
    return {"project_root": str(root), "n_ingested": report.n_ingested,
            "n_skipped": report.n_skipped, "summary": report.summary()}


#: The earthquake example (Ridgecrest) is offered in one place only: the
#: "Load Waveforms & StationXML" tab of Data Processing, from where it follows
#: the same route as the user's own data.  The analysis pages show a pointer
#: there instead of their own example box.  Set True to restore the boxes.
MODULE_EXAMPLES = False
#: Example boxes that are always shown (the Data Processing loading tab).
ALWAYS_SHOWN = ("dp_load_example",)
POINTER_TEXT = ("🧪 To work with the built-in example data (Ridgecrest Mw 4.5 "
                "aftershock, 32 stations), load it in **Data Processing → 📂 Load "
                "Waveforms & StationXML** and send it on from there.")


def pointer_note(container: Any = None) -> None:
    """One line pointing to the example data in Data Processing."""
    import streamlit as st
    (container if container is not None else st).caption(POINTER_TEXT)


def example_box(key: str, title: str, body: str, button: str,
                expanded: bool = False, container: Any = None) -> bool:
    """
    A bordered, collapsible box describing an example, with one action button.

    Returns True on the run in which the button was pressed.  On the analysis
    pages (``MODULE_EXAMPLES`` False) only a pointer to Data Processing is shown.
    """
    import streamlit as st

    if not MODULE_EXAMPLES and key not in ALWAYS_SHOWN:
        pointer_note(container)
        return False
    target = container if container is not None else st
    with target.expander(f"🧪 Example data: {title}", expanded=expanded):
        st.markdown(body)
        st.caption("Data: " + " ".join(CITATIONS))
        return st.button(button, key=key, type="primary")


def citation_text() -> str:
    return "\n".join(f"- {c}" for c in CITATIONS)


__all__ = [
    "SAMPLE_DIR", "RIDGECREST_DIR", "RIDGECREST_SAC_DIR", "RIDGECREST_RAW_DIR",
    "RIDGECREST_XML", "RF_DIR", "RF_BUNDLE_DIR", "RF_XML", "RIDGECREST_TITLE",
    "RF_TITLE", "CITATIONS", "available", "reference", "ridgecrest_sac_files",
    "ridgecrest_raw_files", "ridgecrest_inventory", "ridgecrest_stream",
    "create_rf_example_project", "example_box", "citation_text",
]
