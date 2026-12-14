"""Tab 5: nothing recomputes until 'Draw section'; both line modes do what they say."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from modules.receiver_function.core.batch import DeconvolutionParameters, run_batch
from modules.receiver_function.core.demo_project import create_demo_project
from modules.receiver_function.core.preprocess import PreprocessParameters
from modules.receiver_function.core.qc import QCThresholds
from modules.receiver_function.core.rf_db import RFProject

PAGE = str(Path(__file__).resolve().parents[2] / "pages" / "4_📡_Receiver_Function.py")
TAB = "5 · CCP Cross-section"


def _app(tmp_path):
    root = tmp_path / "P"
    create_demo_project(root)
    run_batch(RFProject(root), PreprocessParameters(remove_response=False),
              DeconvolutionParameters(), QCThresholds())
    at = AppTest.from_file(PAGE, default_timeout=300)
    at.session_state["rf_project_root"] = str(root)
    at.session_state["rf_s_tab"] = TAB
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _draw(at):
    at.session_state["rf_s_tab"] = TAB
    [b for b in at.button if "Draw section" in str(b.label)][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at.session_state["rf_s_ccp_applied"]


def test_typed_end_points_are_used_only_after_draw(tmp_path):
    at = _app(tmp_path)
    first = at.session_state["rf_s_ccp_applied"]["geom"]
    at.radio(key="rf_s_ccp_mode").set_value("Use the end points typed below")
    for k, v in (("a_lat", 17.0), ("a_lon", 42.0), ("b_lat", 18.5), ("b_lon", 43.8)):
        at.number_input(key=f"rf_s_ccp_{k}").set_value(v)
    applied = _draw(at)
    assert applied["geom"] == (17.0, 42.0, 18.5, 43.8) != first
    assert any("between the typed end points" in i.value for i in at.info)


def test_fit_mode_refits_through_the_selection_on_draw(tmp_path):
    at = _app(tmp_path)
    at.radio(key="rf_s_ccp_mode").set_value("Fit through the selected stations")
    at.number_input(key="rf_s_ccp_ext").set_value(50.0)
    applied = _draw(at)
    a_lat, a_lon, b_lat, b_lon = applied["geom"]
    # line through DEMO1 (17.60, 42.75) and DEMO2 (17.95, 43.10), extended 50 km
    assert a_lat < 17.60 < 17.95 < b_lat and a_lon < 42.75 < 43.10 < b_lon
    assert [round(at.session_state[f"rf_s_ccp_{k}"], 3) for k in
            ("a_lat", "a_lon", "b_lat", "b_lon")] == list(applied["geom"])
