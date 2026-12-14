"""AI Dashboard -> ML Predictions: phase selector, honest summary, display domain."""
import os
import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAGE = [os.path.join(APP, "pages", f) for f in os.listdir(os.path.join(APP, "pages"))
        if f.startswith("2_") and f.endswith(".py")][0]


def _comp(sta, tag, phase, fc):
    f = np.linspace(0.78, 40, 101)
    d = 1e-6 / (1 + (f / fc) ** 2) * np.exp(-np.pi * f * 0.02)
    return {"station": sta, "event_id": f"{sta}_{tag}_COMPOSITE", "phase": phase,
            "composite_spectrum": d * 2 * np.pi * f, "frequency_axis": f, "dist": 30.0}


def _cnn_table(at):
    """The CNN results table (the page also shows an event-combination table after it)."""
    tabs = [d.value for d in at.dataframe if "σ log10 fc" in d.value.columns]
    assert len(tabs) == 1, f"expected one CNN table, found {len(tabs)}"
    return tabs[0]


@pytest.fixture
def at():
    from streamlit.testing.v1 import AppTest
    t = AppTest.from_file(PAGE, default_timeout=120)
    t.session_state["s_composites"] = [_comp("AVM", "2019.185.201405", "S", 3.0),
                                       _comp("AVM", "2019.186.003106", "S", 1.0)]
    t.session_state["p_composites"] = [_comp("AVM", "2019.185.201405", "P", 5.0)]
    t.run()
    assert not t.exception, t.exception
    return t


def test_phase_selector_and_table(at):
    at.button(key="ml_run_tab").click().run()
    assert not at.exception, at.exception
    ph = at.radio(key="ml_phase_sel")
    assert ph.value == "S"
    df = _cnn_table(at)
    assert set(df["phase"]) == {"S"} and len(df) == 2
    # two events: no "Network Mw" for a single station across events
    labels = [m.label for m in at.metric]
    assert not any(l.startswith(("Network Mw", "Event Mw")) for l in labels)
    ph.set_value("P").run()
    assert not at.exception, at.exception
    df = _cnn_table(at)
    assert set(df["phase"]) == {"P"} and len(df) == 1
    assert any(m.label.startswith(("Event Mw (P)", "Network Mw (P)")) for m in at.metric)


def test_display_domain_option(at):
    at.button(key="ml_run_tab").click().run()
    r = at.radio(key="ml_fit_domain")
    assert len(r.options) == 2 and r.options[0].startswith("Displacement")
    r.set_value(r.options[1]).run()
    assert not at.exception, at.exception
