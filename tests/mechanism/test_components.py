"""
Sensor selection, true orientation and the fitting window.

The mechanism modules must (1) use one sensor per station, never the vertical
of one instrument with the horizontals of another, (2) rotate channels coded
1/2 to true north and east with the StationXML or SAC orientation, and (3) fit
a window that contains the surface waves at every distance.  Each of these is
checked against a planted truth.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


T0 = None


def _truth(n=2000, dt=0.05, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    z = np.sin(2 * np.pi * 0.3 * t) + 0.1 * rng.standard_normal(n)
    nn = np.cos(2 * np.pi * 0.21 * t) + 0.1 * rng.standard_normal(n)
    e = np.sin(2 * np.pi * 0.17 * t + 0.4) + 0.1 * rng.standard_normal(n)
    return z, nn, e, dt


def _tr(data, cha, dt, sta="AAA", loc="00", net="XX", start=None):
    from obspy import Trace, UTCDateTime
    tr = Trace(np.asarray(data, dtype=float))
    tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel = net, sta, loc, cha
    tr.stats.delta = dt
    tr.stats.starttime = start or UTCDateTime("2026-01-01T00:00:00")
    return tr


def _rotated_12(nn, e, az1):
    """Channel 1 at azimuth az1, channel 2 at az1 + 90 (right-handed)."""
    a = math.radians(az1)
    c1 = nn * math.cos(a) + e * math.sin(a)
    c2 = -nn * math.sin(a) + e * math.cos(a)
    return c1, c2


def _inventory(sta, loc, band, az1, dt):
    from obspy import UTCDateTime
    from obspy.core.inventory import Channel, Inventory, Network, Station
    chans = []
    for code, az, dip in (("Z", 0.0, -90.0), ("1", az1, 0.0), ("2", (az1 + 90.0) % 360, 0.0)):
        chans.append(Channel(code=band + code, location_code=loc, latitude=0, longitude=0,
                             elevation=0, depth=0, azimuth=az, dip=dip,
                             sample_rate=1.0 / dt))
    s = Station(code=sta, latitude=0, longitude=0, elevation=0, channels=chans,
                start_date=UTCDateTime("2000-01-01"))
    return Inventory(networks=[Network(code="XX", stations=[s])], source="test")


def test_selection():
    from modules.mechanism.components import select_sensor
    z, nn, e, dt = _truth()
    trs = [_tr(z, "HHZ", dt, loc="10"), _tr(nn, "HHN", dt, loc="10"), _tr(e, "HHE", dt, loc="10"),
           _tr(z * 2, "BHZ", dt, loc="00"), _tr(nn * 2, "BHN", dt, loc="00"),
           _tr(e * 2, "BHE", dt, loc="00"), _tr(z * 3, "HHZ", dt, loc="00")]
    sen, note = select_sensor(trs)
    ok = sen is not None and {str(t.stats.location) + t.stats.channel[:2] for t in sen.values()} == {"00BH"}
    check("one sensor chosen: location 00 before 10, BH before HH, never mixed", ok, note)
    sen, note = select_sensor(trs[:3] + [trs[3]])            # 00 incomplete
    check("an incomplete sensor is passed over for a complete one",
          sen is not None and all(t.stats.location == "10" for t in sen.values()), note)
    sen, note = select_sensor([trs[0], trs[1]])
    check("no complete sensor -> None with a reason", sen is None and "no complete" in note, note)


def test_orientation():
    from modules.mechanism.components import zne_stream
    z, nn, e, dt = _truth()
    az1 = 33.0
    c1, c2 = _rotated_12(nn, e, az1)
    trs = [_tr(z, "BHZ", dt), _tr(c1, "BH1", dt), _tr(c2, "BH2", dt)]
    inv = _inventory("AAA", "00", "BH", az1, dt)
    out, notes = zne_stream(trs, inventory=inv)
    err = max(np.max(np.abs(out[1].data - nn)), np.max(np.abs(out[2].data - e)),
              np.max(np.abs(out[0].data - z)))
    check("BH1/BH2 at 33 deg rotated to true N/E with the StationXML", err < 1e-9,
          f"max error {err:.2e}; {notes[-1][:60]}")

    # the same through SAC cmpaz / cmpinc
    from obspy.core.util import AttribDict
    for tr, az, inc in zip(trs, (0.0, az1, az1 + 90.0), (0.0, 90.0, 90.0)):
        tr.stats.sac = AttribDict({"cmpaz": az, "cmpinc": inc})
    out, notes = zne_stream(trs)
    err = max(np.max(np.abs(out[1].data - nn)), np.max(np.abs(out[2].data - e)))
    check("... and with the SAC cmpaz/cmpinc headers when there is no StationXML",
          err < 1e-9, f"max error {err:.2e}")

    # writers that leave cmpinc = 0 everywhere must not be believed
    for tr in trs:
        tr.stats.sac = AttribDict({"cmpaz": 0.0, "cmpinc": 0.0})
    out, notes = zne_stream(trs)
    check("implausible SAC headers (cmpinc 0 on a horizontal) are ignored, and said so",
          any("not coded Z/N/E" in n for n in notes), notes[-1][:70] if notes else "")

    # nothing known: 1/2 kept as N/E but loudly
    for tr in trs:
        del tr.stats.sac
    out, notes = zne_stream(trs)
    check("1/2 without any orientation -> taken as N/E with a warning",
          np.allclose(out[1].data, c1) and any("not coded Z/N/E" in n for n in notes))

    # Z/N/E with no metadata: untouched, no notes
    out, notes = zne_stream([_tr(z, "BHZ", dt), _tr(nn, "BHN", dt), _tr(e, "BHE", dt)])
    check("an aligned Z/N/E sensor passes through unchanged and silently",
          np.allclose(out[1].data, nn) and not notes)


def test_units():
    from modules.mechanism.components import guess_units
    from obspy import Stream
    z, nn, e, dt = _truth()
    s = Stream([_tr(z * 1e-6, "BHZ", dt)])
    s[0].stats.processing = ["ObsPy 1.5.1: remove_response(output='VEL'::water_level=60)"]
    u, why = guess_units(s)
    check("units read from the processing history (VEL -> velocity)", u == "velocity", why)
    s = Stream([_tr(z * 5e4, "BHZ", dt)])
    u, why = guess_units(s)
    check("a large-amplitude stream with no correction is recognised as counts", u == "counts", why)
    s = Stream([_tr(z * 1e-6, "BHZ", dt)])
    u, why = guess_units(s)
    check("small amplitudes without history -> units not asserted", u is None, why)


class _Ray:
    def __init__(self, d, az):
        self.valid, self.distance_km, self.azimuth_deg = True, d, az


class _Geom:
    def get(self, code, phase):
        return _Ray(150.0, 40.0)


def test_traces_from_stream():
    from obspy import Stream
    from modules.mtinv.waveforms import traces_from_stream
    z, nn, e, dt = _truth(n=4000, dt=0.05)
    az1 = 71.0
    c1, c2 = _rotated_12(nn, e, az1)
    st = Stream([_tr(c1, "BH1", dt), _tr(z, "BHZ", dt), _tr(c2, "BH2", dt),
                 # a second sensor, deliberately different
                 _tr(-z, "HHZ", dt, loc="10"), _tr(e, "HHN", dt, loc="10"),
                 _tr(nn, "HHE", dt, loc="10")])
    inv = _inventory("AAA", "00", "BH", az1, dt)
    traces, rep = traces_from_stream(st, None, _Geom(), units="displacement",
                                     target_sampling_rate=0.0, inventory=inv)
    tr = traces[0]
    ok = (np.allclose(tr.data[:, 0], nn, atol=1e-6) and np.allclose(tr.data[:, 1], e, atol=1e-6)
          and np.allclose(tr.data[:, 2], -z, atol=1e-6))
    # detrend + taper change the ends; compare the centre
    mid = slice(500, 3500)
    ok = (np.allclose(tr.data[mid, 0], nn[mid], atol=0.05)
          and np.allclose(tr.data[mid, 1], e[mid], atol=0.05)
          and np.allclose(tr.data[mid, 2], -z[mid], atol=0.05))
    check("moment-tensor preparation: one sensor, rotated to N/E, Z down (NED)", ok,
          f"channels {tr.meta['channels']}")
    check("... and the choice is reported", any("ignored" in w for w in rep.warnings))


def test_window():
    from modules.mtinv.inversion import InversionConfig, station_window
    cfg = InversionConfig()
    t0, t1 = station_window(300.0, cfg, 1000.0)
    check("per-station window at 300 km opens before P and closes after the surface waves",
          abs(t0 - (300 / 8 - 10)) < 1e-9 and abs(t1 - (300 / 2.6 + cfg.window_post_s)) < 1e-9,
          f"{t0:.1f}-{t1:.1f} s")
    old = InversionConfig(window_mode="fixed", window_s=120.0)
    a, b = station_window(300.0, old)
    check("the old fixed 0-120 s window would end before the 300 km Rayleigh wave (115 s + coda)",
          b < 300 / 2.6 + cfg.window_post_s)
    _, t1 = station_window(600.0, cfg, 204.8)
    check("the window is clipped to the Green's function record", t1 == 204.8)


def test_zrt():
    from modules.focmec.amplitude import rotate_to_zrt
    from obspy import Stream
    z, nn, e, dt = _truth()
    az1 = 120.0
    c1, c2 = _rotated_12(nn, e, az1)
    inv = _inventory("AAA", "00", "BH", az1, dt)
    good = rotate_to_zrt(Stream([_tr(z, "BHZ", dt), _tr(nn, "BHN", dt), _tr(e, "BHE", dt)]), 63.0)
    got = rotate_to_zrt(Stream([_tr(z, "BHZ", dt), _tr(c1, "BH1", dt), _tr(c2, "BH2", dt)]), 63.0,
                        inventory=inv)
    err = max(np.max(np.abs(good[1] - got[1])), np.max(np.abs(good[2] - got[2])))
    check("S/P-ratio rotation to Z/R/T honours the sensor azimuth", err < 1e-9, f"{err:.1e}")


def test_response_copy():
    from obspy import read, read_inventory
    from modules.mechanism.components import guess_units, remove_response_copy
    raw = read()                                    # ObsPy's example RJOB record, counts
    inv = read_inventory()                          # ... and its StationXML
    before = raw[0].data.copy()
    u0, _ = guess_units(raw)
    fixed, failed = remove_response_copy(raw, inv, "VEL")
    u1, why = guess_units(fixed)
    peak = max(float(abs(t.data).max()) for t in fixed)
    check("raw example record recognised as counts", u0 == "counts")
    check("response removed on a copy: velocity, sub-mm/s, original untouched",
          u1 == "velocity" and peak < 1e-2 and not failed
          and np.array_equal(raw[0].data, before), f"peak {peak:.2e} m/s; {why}")
    raw2 = raw.copy()
    raw2[0].stats.station = "NOPE"
    fixed, failed = remove_response_copy(raw2, inv, "VEL")
    check("a channel without a response is reported, not silently kept",
          len(fixed) == 2 and len(failed) == 1)


def test_screening():
    from types import SimpleNamespace as N
    from modules.mechanism.components import screen_stations, FULL_SCALE_24BIT
    z, nn, e, dt = _truth()
    big = z / np.abs(z).max() * 2.0 * FULL_SCALE_24BIT
    raw = [_tr(z * 1e4, "HHZ", dt, sta="OK1"),
           _tr(np.clip(big, -FULL_SCALE_24BIT, FULL_SCALE_24BIT), "HHZ", dt, sta="CLIP")]
    traces = [N(station=f"S{i}", data=np.ones((10, 3)) * 1e-6, distance_km=50.0) for i in range(6)]
    traces.append(N(station="BIG", data=np.ones((10, 3)) * 1e-3, distance_km=50.0))
    bad = screen_stations(raw, traces)
    check("a record flat-topped at full scale is flagged as clipped", "CLIP" in bad and "OK1" not in bad,
          bad.get("CLIP", ""))
    check("a station 1000x the network median amplitude is flagged", "BIG" in bad
          and not any(k.startswith("S") for k in bad), bad.get("BIG", ""))


def test_record_screening():
    from types import SimpleNamespace as N
    from modules.mechanism.components import screen_records, screen_stations
    rng = np.random.default_rng(5)
    n, dt = 400, 1.0
    t = np.arange(n) * dt - 60.0                      # record starts 60 s before origin
    sig = np.where(t > 20, np.sin(2 * np.pi * 0.08 * t) * np.exp(-(t - 20) / 60.0), 0.0)
    def tr(sta, data, start=-60.0):
        return N(station=sta, data=data, dt=dt, distance_km=60.0, start_offset_s=start,
                 use_components=(True, True, True))
    good = np.stack([sig + 0.01 * rng.standard_normal(n) for _ in range(3)], axis=1)
    noisy = np.stack([0.2 * sig + rng.standard_normal(n) for _ in range(3)], axis=1)
    dead = good.copy(); dead[:, 1] = 0.0
    short = good[:150].copy()
    traces = [tr("GOOD", good), tr("NOISY", noisy), tr("DEAD", dead), tr("SHORT", short)]
    pt = {k: 10.0 for k in ("GOOD", "NOISY", "DEAD", "SHORT")}
    win = {k: (0.0, 120.0) for k in pt}
    off, comp = screen_records([], traces, pt, win, (0.05, 0.15))
    check("a clean station passes every record test", "GOOD" not in off and "GOOD" not in comp)
    check("a station with no signal above the noise is switched off (SNR)",
          "NOISY" in off and "signal-to-noise" in off["NOISY"], off.get("NOISY", ""))
    check("a dead component is switched off on its own, the station kept",
          "DEAD" not in off and comp.get("DEAD") == (True, False, True))
    check("a record that does not cover the fitting window is switched off",
          "SHORT" in off and "covers only" in off["SHORT"], off.get("SHORT", ""))
    raw = [_tr(np.r_[np.zeros(300), [5e5], np.zeros(300)] + rng.standard_normal(601), "HHN", 0.01, sta="GLT"),
           _tr(np.r_[rng.standard_normal(300), np.full(5, 9e6), rng.standard_normal(300)], "HHZ", 0.01, sta="CLP")]
    off, comp = screen_records(raw, [], {}, {}, (0.05, 0.15))
    check("an isolated one-sample glitch disables that component (N)", comp.get("GLT") == (False, True, True))
    check("a record sitting on its rail is flagged as clipped", "CLP" in screen_stations(raw, []))


if __name__ == "__main__":
    for f in (test_selection, test_orientation, test_units, test_traces_from_stream,
              test_window, test_zrt, test_response_copy, test_screening, test_record_screening):
        print(f.__name__)
        try:
            f()
        except Exception as exc:                     # pragma: no cover
            import traceback
            traceback.print_exc()
            check(f.__name__ + " raised", False, repr(exc))
    n_ok = sum(1 for c in CHECKS if c[1])
    print("=" * 70)
    print(f"{n_ok}/{len(CHECKS)} checks passed")
    sys.exit(0 if n_ok == len(CHECKS) else 1)
