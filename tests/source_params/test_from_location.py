"""
Source Parameters reads the waveforms of the Earthquake Location module directly.

The traces are taken from the Location session (``st.session_state["eqloc_v2"]``),
the located hypocentre and the picks are written into SAC headers of a copy, and
the Location project's StationXML provides the responses -- no upload.

The test strips every event header from the Ridgecrest example traces, so the
only way the distances and arrivals can reach Source Parameters is through the
Location project.

Run:  pytest tests/source_params/test_from_location.py -v
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils import examples  # noqa: E402

pytestmark = pytest.mark.skipif(not examples.available("ridgecrest"),
                                reason="Ridgecrest example data not present")


def _location_session(n_files: int = 18):
    """A Location session as the Location page leaves it: stream without any
    event headers, a located origin, P/S picks and the StationXML."""
    from obspy import Stream, UTCDateTime, read, read_inventory
    from modules.location.datamodel import Origin, Pick
    from modules.location.project import stations_from_inventory

    st = Stream()
    picks = []
    for f in sorted(glob.glob(str(examples.RIDGECREST_SAC_DIR / "*.sac")))[:n_files]:
        tr = read(f)[0]
        sac = tr.stats.sac
        ref = tr.stats.starttime - float(sac.get("b", 0.0))
        if tr.stats.channel.endswith("Z"):
            if sac.get("a", -12345) not in (None, -12345):
                picks.append(Pick(station=tr.stats.station, network=tr.stats.network,
                                  phase="P", time=ref + float(sac.a)))
            if sac.get("t0", -12345) not in (None, -12345):
                picks.append(Pick(station=tr.stats.station, network=tr.stats.network,
                                  phase="S", time=ref + float(sac.t0)))
        # remove everything the Location module would be the source of
        for k in ("evla", "evlo", "evdp", "dist", "gcarc", "az", "baz", "a", "t0",
                  "stla", "stlo"):
            sac.pop(k, None)
        st.append(tr)
    inv = read_inventory(str(examples.RIDGECREST_XML))
    origin = Origin(latitude=35.7687, longitude=-117.57547, depth_km=10.53,
                    time=UTCDateTime("2019-07-07T05:38:15Z"))
    proj = SimpleNamespace(stream=st, inventory=inv, origins=[origin], picks=picks,
                           magnitudes=[], stations=stations_from_inventory(inv),
                           current_event_id="38472279")
    return SimpleNamespace(project=proj)


def test_read_location_input_stamps_a_copy():
    from modules.source_params.from_location import read_location_input, location_status
    ss = _location_session()
    state = {"eqloc_v2": ss}
    status = location_status(state)
    assert status["has_stream"] and status["has_origin"]
    li = read_location_input(state)
    assert li.ready and li.inventory is not None
    assert li.n_picks_p > 5
    z = [tr for tr in li.stream if tr.stats.channel.endswith("Z")]
    assert all(abs(tr.stats.sac.evla - 35.7687) < 1e-3 for tr in z)
    assert sum(1 for tr in z if tr.stats.sac.get("a", -12345) != -12345) > 5
    # the Location project's own stream is untouched
    assert all("evla" not in tr.stats.sac for tr in ss.project.stream)
    # signature changes when the hypocentre moves
    sig = status["signature"]
    ss.project.origins[0].depth_km = 12.0
    assert location_status(state)["signature"] != sig


def test_source_parameters_page_loads_location_event_without_upload():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    page = str(_ROOT / "pages" / "2_📊_Source_Parameters.py")
    app = AppTest.from_file(page, default_timeout=240)
    app.session_state["eqloc_v2"] = _location_session()
    app.run()
    assert not app.exception, app.exception
    radio = [r for r in app.radio if r.key == "sp_input_source"][0]
    assert radio.value == "Earthquake Location (current event)"
    traces = app.session_state["traces"]
    assert len(traces) >= 12, len(traces)
    dists = [d for _tr, _n, d in traces]
    # hypocentral distances from the Location origin, not the 10 km fallback
    assert np.nanmax(dists) > 30 and len({round(d, 1) for d in dists}) > 3
    assert app.session_state["sp_loaded_signature"]
    # a second run with the same event does not reload
    app.run()
    assert not app.exception
    assert not any("Reading the waveforms" in str(i.value) for i in app.info)
