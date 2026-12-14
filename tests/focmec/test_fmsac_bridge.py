"""
FMSAC Web (Prof. A. K. Attia) inside the Focal Mechanism page.

* the served copy of his program differs from his original only by the lines
  that load bridge.js and takeoff_fix.js (the corrected take-off angles);
* the payload built from the Earthquake Location event carries the vertical
  traces with the located hypocentre and P picks in their SAC headers, the
  P polarities and the layered velocity model in FMSAC's format;
* a solution sent back by FMSAC becomes a mechanism the other modules read.

The browser side (loading through FMSAC's own handlers, Solve, sending the
result back) was checked with headless Chrome on the Ridgecrest example:
32 traces, 29 polarities, NP1 320/76/-168, 29/29 polarities fitted.

Run:  pytest tests/focmec/test_fmsac_bridge.py -v
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]
for p in (str(_ROOT), str(_ROOT / "tests" / "source_params")):
    if p not in sys.path:
        sys.path.insert(0, p)

from modules.focmec import fmsac  # noqa: E402
from utils import examples  # noqa: E402


def test_served_html_is_the_original_plus_two_lines():
    orig = Path(fmsac.ORIGINAL_HTML).read_bytes()
    served = (Path(fmsac.COMPONENT_DIR) / "index.html").read_bytes()
    for tag in (b'<script src="bridge.js"></script>', b'<script src="takeoff_fix.js"></script>'):
        assert served.count(tag) == 1
        served = served.replace(tag + b"\r\n", b"").replace(tag + b"\n", b"")
    assert served == orig
    assert (Path(fmsac.COMPONENT_DIR) / "bridge.js").exists()
    assert (Path(fmsac.COMPONENT_DIR) / "takeoff_fix.js").exists()


def test_velocity_model_in_fmsac_format_keeps_layers_constant():
    from modules.location.velocity import default_model
    text, name = fmsac.vmodel_text(default_model())
    nodes = [tuple(map(float, l.split())) for l in text.splitlines()
             if l.strip() and not l.startswith("#")]
    m = default_model()
    assert nodes[0][:2] == (0.0, pytest.approx(m.vp_kms[0], abs=1e-3))
    # top and base of the first layer carry the same Vp, the next node steps
    assert nodes[1][1] == pytest.approx(nodes[0][1])
    assert nodes[2][0] == pytest.approx(m.top_km[1])
    assert nodes[2][1] == pytest.approx(m.vp_kms[1], abs=1e-3)


@pytest.mark.skipif(not examples.available("ridgecrest"), reason="no example data")
def test_payload_from_location_event():
    from obspy import read
    from test_from_location import _location_session
    from modules.location.velocity import default_model
    from modules.mechanism import exchange
    ss = _location_session(1000)
    for p in ss.project.picks:
        if p.phase_type == "P":
            p.polarity = "+"
    ss.project.velocity_model = default_model()
    ctx = exchange.read_event_context({"eqloc_v2": ss})
    payload, sig, notes = fmsac.build_payload(ctx)
    assert payload and sig
    assert len(payload["sac_files"]) == 32                       # vertical only
    tr = read(io.BytesIO(base64.b64decode(payload["sac_files"][0]["b64"])))[0]
    assert tr.stats.channel.endswith("Z")
    assert abs(tr.stats.sac.evla - 35.7687) < 1e-3 and tr.stats.sac.dist > 0
    assert tr.stats.sac.get("a", -12345) != -12345
    assert payload["event"]["depth_km"] == pytest.approx(10.53)
    assert sum(v == "+" for v in payload["polarities"].values()) >= 25
    assert payload["vmodel_text"]
    # the Location project's own stream was not touched
    assert all("evla" not in t.stats.sac for t in ss.project.stream)
    # same event -> same signature (FMSAC is not reloaded on every rerun)
    assert fmsac.build_payload(ctx)[1] == sig


def test_solution_round_trip_and_publish():
    from modules.mechanism import exchange
    value = {"solution": {"strike": 320.0, "dip": 76.0, "rake": -168.0,
                          "aux": {"strike": 227.1, "dip": 78.4, "rake": -14.3},
                          "correct": 29, "wrong": 0, "nodal": 0, "used": 29,
                          "fitPct": 100.0, "manual": False},
             "stations": [{"id": "CI.CLC.HHZ", "az": 300.0, "tk": 120.0, "pol": "-"}]}
    sol = fmsac.solution_from_value(value)
    assert sol.plane1.as_tuple() == (320.0, 76.0, -168.0)
    assert sol.n_polarities == 29 and sol.fit_percent == 100.0
    txt = fmsac.solution_text(sol, "38472279")
    assert "320.00 76.00 -168.00" in txt and "29/29" in txt
    state = {}
    exchange.publish_focal_mechanism(state, sol, None, "38472279")
    assert exchange.read_focal_mechanism(state) is sol
    assert exchange.read_catalogue(state)[0]["strike"] == 320.0
    assert fmsac.solution_from_value({"solution": None}) is None
