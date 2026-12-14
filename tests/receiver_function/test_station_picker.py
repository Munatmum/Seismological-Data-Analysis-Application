"""Wildcard station search: the stations are listed, one is chosen, events follow it.

The two network calls (station metadata, event catalogue) are replaced by fakes, so the
test runs offline; everything else is the real page."""
from pathlib import Path

from obspy import UTCDateTime
from obspy.core.event import Catalog, Event, Magnitude, Origin
from obspy.core.inventory import Inventory, Network, Site, Station
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
WRAPPER = '''
import sys
sys.path.insert(0, {root!r})
from tests.receiver_function.test_station_picker import install_fakes
install_fakes()
exec(open({page!r}, encoding="utf-8").read())
'''

STATIONS = [("AFIF", 23.93, 43.04), ("RANI", 21.31, 42.78), ("TAIF", 21.28, 40.35)]
CALLS = []


def _inventory(code="*"):
    stas = [Station(c, la, lo, 900, site=Site(f"{c} site"),
                    start_date=UTCDateTime("1995-11-01"), end_date=UTCDateTime("1997-02-28"))
            for c, la, lo in STATIONS if code in ("*", c)]
    return Inventory([Network("XI", stations=stas)], source="fake")


def _catalog():
    evs = []
    for k, (la, lo) in enumerate([(36.0, 70.0), (-5.0, 130.0), (40.0, 140.0)]):
        e = Event()
        e.origins = [Origin(time=UTCDateTime(1996, 3, 1 + k), latitude=la, longitude=lo,
                            depth=10000.0)]
        e.magnitudes = [Magnitude(mag=6.1 + 0.2 * k)]
        evs.append(e)
    return Catalog(events=evs)


def install_fakes():
    import modules.receiver_function.core.download as d

    def fake_inv(params, project, force_refresh=False):
        CALLS.append(("inv", params.station))
        return _inventory(params.station)

    def fake_events(params, project, latitude, longitude):
        CALLS.append(("events", params.station, round(latitude, 2), round(longitude, 2)))
        return _catalog()

    d.fetch_inventory = fake_inv
    d.fetch_events = fake_events


def test_wildcard_lists_stations_and_events_follow_the_choice(tmp_path):
    from modules.receiver_function.core.rf_db import RFProject

    RFProject(tmp_path / "P")
    page = tmp_path / "page.py"
    page.write_text(WRAPPER.format(root=str(ROOT),
                                   page=str(ROOT / "pages" / "4_📡_Receiver_Function.py")),
                    encoding="utf-8")
    at = AppTest.from_file(str(page), default_timeout=120)
    at.session_state["rf_project_root"] = str(tmp_path / "P")
    at.session_state["rf_s_source"] = "Fetch via FDSN"
    at.run()
    at.text_input[0].set_value("XI")
    at.text_input[1].set_value("*")
    [b for b in at.button if "Search station" in str(b.label)][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("3 stations matched" in m.value for m in at.markdown)
    opts = at.selectbox(key="rf_s_pick_sta").options
    assert [o.split(" ")[0] for o in opts] == ["XI.AFIF", "XI.RANI", "XI.TAIF"]
    assert not any("Event selection" in m.value for m in at.markdown)   # not before a pick

    at.selectbox(key="rf_s_pick_sta").set_value("XI.RANI").run()
    [b for b in at.button if "Search events for XI.RANI" in str(b.label)][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    state = at.session_state["rf_s_fdsn"]
    assert state["station"][:2] == ("XI", "RANI")
    assert [s.code for n in state["inv"] for s in n] == ["RANI"]       # download: RANI only
    assert state["params"]["station"] == "RANI"
    assert any("Event selection for XI.RANI: 3 teleseismic events" in m.value
               for m in at.markdown)
