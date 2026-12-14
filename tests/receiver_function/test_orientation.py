"""Channels 1/2 must be rotated to N/E with the StationXML azimuths (II.RAYN case)."""
import numpy as np
from obspy import Stream, Trace, UTCDateTime
from obspy.core.inventory import Channel, Inventory, Network, Site, Station

from modules.receiver_function.core.preprocess import PreprocessParameters, prepare_record

T0 = UTCDateTime("2019-06-25T09:05:40")


def _inv(az1, az2):
    chans = [Channel("BH1", "10", 23.5, 45.5, 600, 0, azimuth=az1, dip=0, sample_rate=20, start_date=UTCDateTime(2000, 1, 1)),
             Channel("BH2", "10", 23.5, 45.5, 600, 0, azimuth=az2, dip=0, sample_rate=20, start_date=UTCDateTime(2000, 1, 1)),
             Channel("BHZ", "10", 23.5, 45.5, 600, 0, azimuth=0, dip=-90, sample_rate=20, start_date=UTCDateTime(2000, 1, 1))]
    sta = Station("RAYN", 23.5, 45.5, 600, channels=chans, site=Site("RAYN"),
                  start_date=UTCDateTime(2000, 1, 1))
    return Inventory([Network("II", stations=[sta])], source="test")


def _record(az1, az2, baz=40.0, dist=60.0):
    """Synthetic P pulse arriving at t_P with true motion along baz+180 (radial out)."""
    from modules.receiver_function.core.preprocess import theoretical_p_arrival
    sr = 20.0
    tp, _ = theoretical_p_arrival(dist, 10.0)
    n = int(400 * sr)
    t = np.arange(n) / sr
    arr = 100.0                                    # record starts 100 s before P
    pulse = np.exp(-((t - arr) / 0.5) ** 2)
    z = pulse
    r = 0.4 * pulse                                # radial = away from source
    az_r = np.radians(baz + 180.0)
    north, east = r * np.cos(az_r), r * np.sin(az_r)

    def proj(a):                                   # what a horizontal at azimuth a records
        return north * np.cos(np.radians(a)) + east * np.sin(np.radians(a))

    start = T0 + tp - arr
    hdr = dict(network="II", station="RAYN", location="10", sampling_rate=sr, starttime=start)
    st = Stream([Trace(proj(az1), header=dict(hdr, channel="BH1")),
                 Trace(proj(az2), header=dict(hdr, channel="BH2")),
                 Trace(z, header=dict(hdr, channel="BHZ"))])
    return st, baz, dist


def _prep(az1, az2, with_inv):
    st, baz, dist = _record(az1, az2)
    p = PreprocessParameters(remove_response=False, bandpass=(0.05, 2.0))
    return prepare_record(st, T0, dist, 10.0, baz, p, inventory=_inv(az1, az2) if with_inv else None)


def test_reversed_sensor_gives_positive_radial_with_metadata():
    rec = _prep(176.2, 266.2, with_inv=True)
    i = rec.arrival_index
    r, t = rec.components["R"], rec.components["T"]
    assert r[i - 5:i + 5].max() > 0.3 * rec.components["Z"][i - 5:i + 5].max()
    assert np.abs(t).max() < 0.05 * np.abs(r).max()
    assert any("rotated to Z/N/E" in n for n in rec.notes)


def test_without_metadata_the_reversal_is_reported_not_hidden():
    rec = _prep(176.2, 266.2, with_inv=False)
    i = rec.arrival_index
    assert rec.components["R"][i - 5:i + 5].min() < 0          # flipped, as before
    assert any("taken as north/east" in n for n in rec.notes)


def test_aligned_sensor_unchanged():
    rec = _prep(0.0, 90.0, with_inv=True)
    i = rec.arrival_index
    assert rec.components["R"][i - 5:i + 5].max() > 0


# --------------------------------------------------------------------------- band choice

def _set(loc, band, rate, n=200, comps="ZNE"):
    from obspy import Stream, Trace
    return Stream([Trace(np.zeros(n), header=dict(network="XX", station="S", location=loc,
                                                  channel=band + c, sampling_rate=rate))
                   for c in comps])


def test_bh_preferred_over_hh_in_one_location():
    from modules.receiver_function.core.preprocess import _select_sensor
    notes = []
    out = _select_sensor(_set("00", "HH", 100.0) + _set("00", "BH", 20.0), ("00",), notes)
    assert {t.stats.channel[:2] for t in out} == {"BH"} and len(out) == 3
    assert "used 00.BH?" in notes[0]


def test_falls_back_to_hh_when_bh_incomplete():
    from modules.receiver_function.core.preprocess import _select_sensor
    notes = []
    st = _set("00", "BH", 20.0, comps="ZN") + _set("00", "HH", 100.0)
    out = _select_sensor(st, ("00",), notes)
    assert {t.stats.channel[:2] for t in out} == {"HH"}


def test_location_priority_still_wins_over_band():
    from modules.receiver_function.core.preprocess import _select_sensor
    notes = []
    st = _set("10", "BH", 20.0) + _set("00", "HH", 100.0)
    out = _select_sensor(st, ("00", "10"), notes)
    assert {(t.stats.location, t.stats.channel[:2]) for t in out} == {("00", "HH")}


def test_rayn_style_two_locations_unchanged():
    from modules.receiver_function.core.preprocess import _select_sensor
    notes = []
    st = _set("00", "BH", 20.0, comps="12") + _set("10", "BH", 40.0, comps="Z12")
    out = _select_sensor(st, ("00", "10"), notes)
    assert {t.stats.location for t in out} == {"10"}
