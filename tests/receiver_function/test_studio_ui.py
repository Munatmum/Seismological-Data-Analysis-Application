"""End-to-end drive of the RF Studio page on the synthetic demo (no network).

Runs on old Streamlit (plain tabs: every tab renders) and new (lazy tabs: the test
selects the tab through its session key)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
PAGE = str(ROOT / "pages" / "4_📡_Receiver_Function.py")
TABS = ["1 · Event Selection & Coverage", "2 · Pre-processing & Rotation",
        "3 · Deconvolution & QC", "4 · H-κ Stacking & Results"]


def _clean(at):
    assert not at.exception, [e.value for e in at.exception]
    errs = [e.value for e in at.error]
    assert not errs, errs


def _button(at, text):
    hits = [b for b in at.button if text in str(b.label)]
    assert hits, f"no button containing {text!r}: {[b.label for b in at.button]}"
    return hits[0]


def _tab(at, i):
    at.session_state["rf_s_tab"] = TABS[i]


def _click(at, text, tab=None):
    b = _button(at, text)
    if tab is not None:
        _tab(at, tab)
    b.click().run()


@pytest.mark.slow
def test_studio_demo_end_to_end(tmp_path):
    at = AppTest.from_file(PAGE, default_timeout=300)
    at.run()
    _clean(at)
    # no project: the chooser shows the RF projects folder (redirected to tmp here)
    at.session_state["rf_s_projects_root"] = str(tmp_path)
    at.session_state["rf_s_pick_name"] = "RF_DEMO"
    at.run()
    _clean(at)
    _click(at, "Create & open")
    _clean(at)
    assert at.session_state["rf_project_root"] == str(tmp_path / "RF_DEMO")
    assert (tmp_path / "RF_DEMO" / "catalog.sqlite").exists()
    # Streamlit 1.35's test harness trips over widgets that vanished with the chooser,
    # so continue in a fresh session on the new project (as a browser reload would).
    at = AppTest.from_file(PAGE, default_timeout=300)
    at.session_state["rf_project_root"] = str(tmp_path / "RF_DEMO")

    at.session_state["rf_s_source"] = "Synthetic demo"
    at.run()
    _click(at, "Generate the demo dataset", 0)
    _clean(at)
    assert at.session_state["rf_s_remove_response"] is False      # demo setting kept
    assert at.session_state["rf_s_station"] == "XD.DEMO1"

    _tab(at, 1)
    at.run()
    _clean(at)
    _click(at, "Measure SNR", 1)
    _clean(at)

    _tab(at, 2)
    at.run()
    _click(at, "Run deconvolution", 2)
    _clean(at)
    assert "14 receiver function(s) computed" in " ".join(s.value for s in at.success)

    _tab(at, 3)
    at.run()
    _clean(at)
    metrics = {m.label: m.value for m in at.metric}
    h = float(metrics["Moho depth H"].split()[0])
    k = float(metrics["Vp/Vs κ"])
    assert abs(h - 32.0) < 2.0 and abs(k - 1.74) < 0.04, (h, k)

    _click(at, "Compute bootstrap", 3)
    _clean(at)
    metrics = {m.label: m.value for m in at.metric}
    assert "km" in metrics["H"]

    # Save all results: one folder per station, H-k from this session's result
    out = tmp_path / "saved"
    at.session_state["rf_s_rf_bulk_base_dir"] = str(out)
    _tab(at, 3)
    at.run()
    _click(at, "Save all results for XD.DEMO1", 3)
    _clean(at)
    sta = out / "XD.DEMO1"
    for f in ("XD.DEMO1_rf_metadata.csv", "XD.DEMO1_rf_stack.png", "XD.DEMO1_hk_stack.pdf",
              "XD.DEMO1_hk_result.csv", "XD.DEMO1_export_manifest.csv"):
        assert (sta / f).exists(), f
    assert "tab 4" in (sta / "XD.DEMO1_hk_result.csv").read_text()
    assert len(list((sta / "SAC").glob("*.sac"))) >= 3
    _click(at, "Save all stations", 3)
    _clean(at)
    assert "1 station folder(s) written" in " ".join(s.value for s in at.success)
    assert not (out / "XD.DEMO2").exists()      # deconvolved only at XD.DEMO1
    assert (out / "hk_results_all_stations.csv").exists()

    # change project -> chooser lists the project
    at.session_state["rf_s_projects_root"] = str(tmp_path)
    _click(at, "Change project")
    _clean(at)
    assert any("RF_DEMO" in str(b.label) for b in at.button)
