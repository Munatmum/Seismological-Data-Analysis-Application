"""
The example data sets: installed, readable, and loadable by every module.

A new user's first contact with the application is often the example, so a
missing file or a loader that silently loads nothing must fail here.

Run:  pytest tests/test_examples.py -v
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils import examples  # noqa: E402

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
TIMEOUT = 300.0


def test_both_examples_are_installed_with_their_references():
    assert examples.available("ridgecrest")
    assert examples.available("rf")
    assert len(examples.ridgecrest_sac_files()) == 96
    assert len(examples.ridgecrest_raw_files()) == 96
    ref = examples.reference("ridgecrest")
    assert ref["moment_tensor_SCSN"]["mw"] == pytest.approx(4.53)
    assert examples.reference("rf")["application_result"]["H_km"] == pytest.approx(38.7)
    manifest = json.loads((examples.RF_BUNDLE_DIR / "traces.json").read_text())
    assert len(manifest["traces"]) == 275


def test_every_picked_file_carries_its_picks_and_hypocentre():
    st = examples.ridgecrest_stream(headonly=True)
    for tr in st:
        sac = tr.stats.sac
        for key in ("evla", "evlo", "evdp", "stla", "stlo", "o"):
            assert key in sac, f"{tr.id}: SAC header {key} missing"
    assert sum(1 for tr in st if tr.stats.channel.endswith("Z") and "a" in tr.stats.sac) >= 29


def test_the_inventory_has_a_response_for_every_channel():
    inv = examples.ridgecrest_inventory()
    st = examples.ridgecrest_stream(headonly=True)
    for tr in st:
        resp = inv.get_response(tr.id, tr.stats.starttime + 60)
        assert resp.instrument_sensitivity is not None, tr.id


def test_the_location_example_loads_everything_the_mechanism_pages_need():
    from modules.location.ui import LocationSession, load_example
    from modules.mechanism import exchange

    ss = LocationSession()
    load_example(ss)
    proj = ss.project
    assert len(proj.stream) == 96 and len(proj.stations) == 32
    assert sum(1 for p in proj.picks if p.polarity in ("+", "-")) == 29
    assert proj.velocity_model.meta.get("reference_key") == "socal"
    ctx = exchange.read_event_context({exchange.KEY_LOCATION_SESSION: ss})
    assert not ctx.missing, ctx.missing
    assert ctx.origin.depth_km == pytest.approx(10.53, abs=0.01)


def test_the_receiver_function_example_project_is_complete(tmp_path):
    from modules.receiver_function.core.rf_db import RFProject

    info = examples.create_rf_example_project(tmp_path / "rf_example")
    assert info["n_ingested"] == 275 and info["n_skipped"] == 0
    assert (tmp_path / "rf_example" / "cache" / "stations_XI_RAYN.xml").is_file()
    project = RFProject(tmp_path / "rf_example")
    assert project.counts()["traces"] == 275
    again = examples.create_rf_example_project(tmp_path / "rf_example")
    assert RFProject(tmp_path / "rf_example").counts()["traces"] == 275, \
        "re-creating the example must not duplicate records"
    assert again["n_ingested"] == 275


def _page(path: str):
    app = AppTest.from_file(str(_ROOT / "main.py"), default_timeout=TIMEOUT).run()
    app.switch_page(path).run()
    assert not app.exception
    return app


# The earthquake example is offered only in the Data Processing loading tab;
# the analysis pages point there.

def test_data_processing_loads_the_example():
    app = _page("pages/6_🔍_Data_Processing.py")
    buttons = [b for b in app.button if b.key == "dp_load_example"]
    assert buttons, "no example button in the Data Processing loading tab"
    buttons[0].click().run()
    assert not app.exception, app.exception
    assert len(app.session_state["current_stream"]) == 96
    assert app.session_state["current_inventory"] is not None
    assert app.session_state["tab6_src_mode"] == "🌐 Use active stream"


@pytest.mark.parametrize("page", [
    "pages/1_📍_Earthquake_Location.py",
    "pages/2_📊_Source_Parameters.py",
    "pages/3_🌊_Moment_Tensor.py",
    "pages/5_📐_Focal_Mechanism.py",
])
def test_analysis_pages_point_to_data_processing(page):
    app = _page(page)
    keys = {b.key for b in app.button}
    assert not keys & {"eq_example_load", "mt_example_load", "fm_example_load"}
    texts = [str(c.value) for c in app.caption] + [str(c.value) for c in app.sidebar.caption]
    assert any("Load Waveforms & StationXML" in t for t in texts), page


def test_receiver_function_offers_the_example_project():
    app = _page("pages/4_📡_Receiver_Function.py")
    assert any(b.key == "rf_s_example_project" for b in app.button)
