"""
Tests for the application shell: the landing page and the user guide.

The landing page's Open buttons are gated on a status string, so a finished module
can be unreachable because one field was not updated. The navigation menu is built in
main.py, so a renamed page file breaks it. The guide is read from a file at run time,
so a rename or a bad path turns the help page into an error message without anything
else failing.

Run:  pytest tests/test_app_shell.py -v
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

LANDING = str(_ROOT / "main.py")
GUIDE_PAGE = str(_ROOT / "pages" / "0_📖_User_Guide.py")
GUIDE_TEXT = _ROOT / "docs" / "USER_GUIDE.md"
TIMEOUT = 90.0


# ---------------------------------------------------------------------------
# Landing page
# ---------------------------------------------------------------------------


def _landing():
    app = AppTest.from_file(LANDING, default_timeout=TIMEOUT).run()
    assert not app.exception
    return app


def test_the_landing_page_runs():
    app = _landing()
    assert any("Seismological Data Analysis Application" in str(m.value) for m in app.markdown)


@pytest.mark.parametrize("module_name", [
    "Earthquake Location", "Source Parameters", "Data Processing", "Receiver Function",
])
def test_every_finished_module_can_be_opened(module_name):
    """
    A finished module that cannot be reached from the landing page is, to a user, not
    finished.
    """
    app = _landing()
    labels = [str(b.label) for b in app.button]
    assert any(module_name in label and label.startswith("Open") for label in labels), \
        f"no Open button for {module_name}; buttons were {labels}"


def test_a_module_still_in_development_has_no_open_button():
    """The gate must also work in the other direction: every Open button belongs to
    a card whose status is Available."""
    app = _landing()
    labels = [str(b.label) for b in app.button if str(b.label).startswith("Open")]
    released = ["Earthquake Location", "Source Parameters", "Moment Tensor",
                "Receiver Function", "Focal Mechanism", "Data Processing", "User Guide"]
    for label in labels:
        assert any(name in label for name in released), f"unexpected Open button {label}"


def test_the_receiver_function_card_lists_what_the_module_actually_does():
    app = _landing()
    body = "\n".join(str(m.value) for m in app.markdown)
    for claim in ("H-κ", "deconvolution"):
        assert claim.lower() in body.lower(), f"{claim!r} missing from the module cards"


def test_the_guide_is_reachable_from_the_landing_page():
    app = _landing()
    assert any("User Guide" in str(b.label) for b in app.button)


def test_every_module_card_points_at_a_page_that_exists():
    """A switch_page target that does not exist fails only when somebody clicks it."""
    source = Path(LANDING).read_text(encoding="utf-8")
    targets = re.findall(r'"(pages/[^"]+\.py)"', source)
    assert targets, "no page targets found in main.py"
    missing = [t for t in set(targets) if not (_ROOT / t).exists()]
    assert not missing, f"main.py links to pages that do not exist: {missing}"


def test_the_navigation_menu_lists_every_page_once():
    source = Path(LANDING).read_text(encoding="utf-8")
    nav = re.findall(r'st\.Page\("(pages/[^"]+\.py)"', source)
    on_disk = sorted(p.relative_to(_ROOT).as_posix() for p in (_ROOT / "pages").glob("*.py"))
    assert sorted(nav) == on_disk, f"menu {sorted(nav)} != pages {on_disk}"


@pytest.mark.parametrize("page", ["pages/0_📖_User_Guide.py", "pages/3_🌊_Moment_Tensor.py",
                                  "pages/5_📐_Focal_Mechanism.py"])
def test_a_page_opens_through_the_navigation(page):
    app = _landing()
    app.switch_page(page).run()
    assert not app.exception, app.exception


# ---------------------------------------------------------------------------
# User guide
# ---------------------------------------------------------------------------


def test_the_guide_page_runs_and_has_a_table_of_contents():
    app = AppTest.from_file(GUIDE_PAGE, default_timeout=TIMEOUT).run()
    assert not app.exception
    assert app.radio, "the guide should offer section navigation"
    assert len(app.radio[0].options) >= 5


def test_the_guide_file_exists_where_the_page_looks_for_it():
    assert GUIDE_TEXT.exists(), f"the guide page reads {GUIDE_TEXT}, which is missing"
    assert GUIDE_TEXT.stat().st_size > 4000, "the guide looks truncated"


def test_selecting_a_section_shows_that_section():
    app = AppTest.from_file(GUIDE_PAGE, default_timeout=TIMEOUT).run()
    options = list(app.radio[0].options)
    target = next(o for o in options if "five-minute" in o.lower())
    app.radio[0].set_value(target).run()
    assert not app.exception
    body = "\n".join(str(m.value) for m in app.markdown)
    assert "Generate the demo dataset" in body


def test_the_whole_guide_can_be_shown_at_once():
    app = AppTest.from_file(GUIDE_PAGE, default_timeout=TIMEOUT).run()
    app.toggle[0].set_value(True).run()
    assert not app.exception
    body = "\n".join(str(m.value) for m in app.markdown)
    assert "Troubleshooting" in body and "five-minute tour" in body


def test_the_guide_covers_every_module_on_the_landing_page():
    """A guide that silently omits a module is worse than one that says it is thin."""
    text = GUIDE_TEXT.read_text(encoding="utf-8")
    for module_name in ("Receiver Function", "Data Processing", "Earthquake Location",
                        "Source Parameters"):
        assert module_name in text, f"the guide never mentions {module_name}"


def test_the_guide_names_every_receiver_function_tab():
    """The tabs are the module's navigation; a guide missing one strands the reader."""
    sys.path.insert(0, str(_ROOT))
    from modules.receiver_function.ui.studio import TAB_LABELS

    text = GUIDE_TEXT.read_text(encoding="utf-8")
    missing = [label for label in TAB_LABELS if label.split(" · ", 1)[1] not in text]
    assert not missing, f"tabs absent from the guide: {missing}"


def test_the_guide_gives_the_demo_answers_a_reader_can_check_against():
    """The five-minute tour is only a verification if it states the expected numbers."""
    text = GUIDE_TEXT.read_text(encoding="utf-8")
    from modules.receiver_function.core.demo_project import DemoSpec

    for station in DemoSpec().stations:
        assert f"{station.h_km:g} km" in text or f"{station.h_km:.0f} km" in text, \
            f"the guide does not state the true thickness of {station.station}"
        assert f"{station.kappa:g}" in text, \
            f"the guide does not state the true Vp/Vs of {station.station}"
