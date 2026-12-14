"""Magnitudes must not depend on where the instrument response was removed.

Waveforms corrected to velocity on the Data Processing page and sent to
Earthquake Location together with the StationXML must not have their response
removed a second time: that would divide the amplitudes by the instrument gain
(Mw about 6 units too low for the Mw 4.5 Ridgecrest example).
"""
import os
import sys
import tempfile
import time
import warnings

import pytest

APP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, APP)
warnings.filterwarnings("ignore")

from utils import examples  # noqa: E402

pytestmark = pytest.mark.skipif(not examples.available("ridgecrest"),
                                reason="Ridgecrest example data not installed")


def _magnitudes(stream, inventory):
    from modules.location import MagnitudeConfig, compute_magnitudes, locate_event
    from modules.location.ui import LocationSession, _apply_dp_transfer, reference_model
    ss = LocationSession()
    _apply_dp_transfer(ss, {"token": time.time(), "stream": stream,
                            "inventory": inventory, "n_picks": 0})
    proj = ss.project
    proj.velocity_model = reference_model("socal")
    ss.invalidate_engine()
    eng = ss.engine()
    origin = locate_event(proj.picks, proj.stations, eng, ss.locator_config)
    mags = compute_magnitudes(proj.stream, proj.inventory, origin, proj.picks,
                              proj.stations, eng, MagnitudeConfig())
    return {m.magnitude_type: m.value for m in mags}


def _velocity(raw, inv):
    from modules.data_processing import preprocessing
    fs = min(tr.stats.sampling_rate for tr in raw)
    return preprocessing.remove_response(raw, inventory=inv, output="VEL",
                                         pre_filt=(0.01, 0.02, 0.4 * fs, 0.45 * fs),
                                         water_level=60)


def test_response_removed_once_whatever_the_route():
    raw, inv = examples.ridgecrest_stream(), examples.ridgecrest_inventory()
    m_raw = _magnitudes(raw, inv)
    m_vel = _magnitudes(_velocity(raw, inv), inv)
    assert abs(m_raw["Mw"] - 4.52) < 0.2, m_raw
    assert abs(m_vel["Mw"] - m_raw["Mw"]) < 0.05, (m_raw, m_vel)
    assert abs(m_vel["ML"] - m_raw["ML"]) < 0.05, (m_raw, m_vel)


def test_units_survive_a_sac_round_trip():
    from obspy import Stream, read
    from modules.mechanism.components import guess_units
    raw, inv = examples.ridgecrest_stream(), examples.ridgecrest_inventory()
    vel = _velocity(raw[:3], inv)
    out, d = Stream(), tempfile.mkdtemp()
    for i, tr in enumerate(vel):
        p = os.path.join(d, f"{i}.sac")
        tr.write(p, format="SAC")
        out += read(p)
    assert guess_units(out)[0] == "velocity"


def test_unknown_units_with_metadata_are_refused():
    from modules.location.magnitude import MagnitudeConfig, resolve_input_units
    raw, inv = examples.ridgecrest_stream(), examples.ridgecrest_inventory()
    vel = _velocity(raw[:3], inv)
    for tr in vel:
        tr.stats.processing = []
        tr.stats.sac["idep"] = 5
    with pytest.raises(ValueError):
        resolve_input_units(vel, inv, MagnitudeConfig())
    assert resolve_input_units(vel, inv, MagnitudeConfig(input_units="velocity"))[0] == "velocity"
