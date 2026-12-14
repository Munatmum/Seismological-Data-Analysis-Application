"""
Offline checks of the download tab's engine (modules/data_processing/fdsn_fetch.py).

The FDSN services are replaced by fakes that answer like ObsPy's clients do:
an Inventory for station queries, a Stream for waveform queries, "No data"
(HTTP 204) and "Forbidden" (HTTP 403) errors where a real service would give
them.  The event is the 2023-02-06 Mw 7.8 Kahramanmaras earthquake (USGS
location); the stations are invented at chosen distances and azimuths.
"""
from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


EV_LAT, EV_LON, EV_DEP = 37.2256, 37.0143, 10.0
T0 = "2023-02-06T01:17:34"


def _dest(lat, lon, km, az):
    from obspy.geodetics import kilometers2degrees
    import math as m
    d = math.radians(kilometers2degrees(km))
    a, p1, l1 = math.radians(az), math.radians(lat), math.radians(lon)
    p2 = m.asin(m.sin(p1) * m.cos(d) + m.cos(p1) * m.sin(d) * m.cos(a))
    l2 = l1 + m.atan2(m.sin(a) * m.sin(d) * m.cos(p1), m.cos(d) - m.sin(p1) * m.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 540) % 360 - 180


# code, km, az, sensors {(loc, band): (components, az of '1')}, start, end
STATIONS = [
    ("KO.NEAR", 30, 10, {("", "HH"): ("ZNE", None), ("", "HN"): ("ZNE", None)}, None, None),
    ("KO.BBNO", 60, 100, {("", "HH"): ("ZNE", None)}, None, None),         # clips, no HN
    ("TU.TWO", 150, 200, {("00", "BH"): ("Z12", 37.0), ("10", "HH"): ("ZNE", None)}, None, None),
    ("TU.ONEC", 220, 280, {("", "HH"): ("Z", None)}, None, None),         # vertical only
    ("GE.MID", 400, 45, {("", "BH"): ("ZNE", None)}, None, None),
    ("GE.SOUTH", 500, 170, {("", "BH"): ("ZNE", None)}, None, None),
    ("IU.OLD", 300, 300, {("00", "BH"): ("ZNE", None)}, None, "2020-01-01"),  # closed
    ("II.FAR", 1800, 60, {("00", "BH"): ("ZNE", None)}, None, None),      # triplication
    ("IU.TELE", 5500, 330, {("00", "BH"): ("ZNE", None)}, None, None),
    ("IU.TELE2", 8000, 90, {("00", "BH"): ("ZNE", None)}, None, None),
    ("XX.NODATA", 100, 330, {("", "HH"): ("ZNE", None)}, None, None),
    ("XX.LOCKED", 120, 250, {("", "HH"): ("ZNE", None)}, None, None),
]


def _inventory(level="channel"):
    from obspy import UTCDateTime
    from obspy.core.inventory import Channel, Inventory, Network, Station
    from obspy.core.inventory.response import Response

    nets = {}
    for code, km, az, sensors, start, end in STATIONS:
        n, s = code.split(".")
        lat, lon = _dest(EV_LAT, EV_LON, km, az)
        chans = []
        for (loc, band), (comps, az1) in sensors.items():
            for c in comps:
                if c == "Z":
                    caz, dip = 0.0, -90.0
                elif c in "1N":
                    caz, dip = (az1 if c == "1" else 0.0), 0.0
                else:
                    caz, dip = ((az1 + 90.0) % 360 if c == "2" else 90.0), 0.0
                ch = Channel(code=band + c, location_code=loc, latitude=lat, longitude=lon,
                             elevation=100, depth=0, azimuth=caz, dip=dip, sample_rate=40.0,
                             start_date=UTCDateTime("2010-01-01"))
                if level == "response":
                    ch.response = Response.from_paz(
                        zeros=[0j, 0j], poles=[-0.037 + 0.037j, -0.037 - 0.037j],
                        stage_gain=1.5e9, input_units="M/S", output_units="COUNTS")
                chans.append(ch)
        st = Station(code=s, latitude=lat, longitude=lon, elevation=100, channels=chans,
                     start_date=UTCDateTime(start or "2010-01-01"),
                     end_date=UTCDateTime(end) if end else None)
        nets.setdefault(n, Network(code=n, stations=[])).stations.append(st)
    return Inventory(networks=list(nets.values()), source="test")


class FakeClient:
    def __init__(self, support_match=True):
        self.support_match = support_match
        self.calls = []

    def get_stations(self, **kw):
        self.calls.append(("stations", kw))
        if "matchtimeseries" in kw and not self.support_match:
            raise Exception("Bad request: unknown parameter matchtimeseries")
        inv = _inventory(kw.get("level", "channel"))
        if kw.get("station") and kw["station"] != "*":
            inv = inv.select(network=kw["network"], station=kw["station"])
        return inv

    def get_waveforms(self, network, station, location, channel, starttime, endtime):
        from obspy import Stream, Trace
        self.calls.append(("waveforms", (network, station, location, channel)))
        if station == "NODATA":
            raise Exception("No data available for request. HTTP Status code: 204")
        if station == "LOCKED":
            raise Exception("Forbidden: HTTP Status code: 403")
        rec = [x for x in STATIONS if x[0] == f"{network}.{station}"][0]
        loc = "" if location == "--" else location
        band = channel[:2]
        comps = rec[3].get((loc, band), ("", None))[0]
        st = Stream()
        sr = 40.0
        n = int((endtime - starttime) * sr)
        rng = np.random.default_rng(len(station))
        for c in comps:
            tr = Trace(rng.standard_normal(n) * 100.0)
            tr.stats.network, tr.stats.station, tr.stats.location = network, station, loc
            tr.stats.channel, tr.stats.sampling_rate, tr.stats.starttime = band + c, sr, starttime
            st.append(tr)
        if station == "NEAR":                # saturate the Z channel at a rail
            z = st.select(component="Z")[0]
            z.data = np.clip(z.data * 50.0, -2000.0, 2000.0)
        if station == "MID":                 # make a gap on the Z trace
            z = st.select(component="Z")[0]
            a, b = z.copy(), z.copy()
            a.trim(starttime, starttime + 100)
            b.trim(starttime + 130, endtime)
            st.remove(z)
            st += a
            st += b
        return st


class FakeCatalog:
    def get_events(self, **kw):
        from obspy import UTCDateTime
        from obspy.core.event import Catalog, Event, EventDescription, Magnitude, Origin
        evs = []
        for t, la, lo, dep, m in ((T0, EV_LAT, EV_LON, 10000.0, 7.8),
                                  ("2023-02-06T10:24:49", 38.024, 37.203, 10000.0, 7.5),
                                  ("2023-02-06T01:28:15", 37.14, 36.92, 10000.0, 6.7)):
            o = Origin(time=UTCDateTime(t), latitude=la, longitude=lo, depth=dep)
            mg = Magnitude(mag=m, magnitude_type="mww")
            e = Event(origins=[o], magnitudes=[mg],
                      event_descriptions=[EventDescription(text="Central Turkey", type="region name")])
            e.preferred_origin_id, e.preferred_magnitude_id = o.resource_id, mg.resource_id
            evs.append(e)
        return Catalog(events=evs)


def run():
    from obspy import read
    from obspy.io.sac import SACTrace
    from modules.data_processing import fdsn_fetch as F

    # --- events
    evs = F.search_events("USGS", "2023-02-06", "2023-02-07", 6.0, client=FakeCatalog())
    check("event search returns events, largest first",
          [round(e.magnitude, 1) for e in evs] == [7.8, 7.5, 6.7], evs[0].label())
    ev = evs[0]
    check("event id from origin time, folder name filesystem safe",
          ev.event_id == "20230206T011734" and F.event_folder_name(ev) == "20230206T011734_M7p8",
          F.event_folder_name(ev))

    # --- rules of thumb and arrivals
    check("clip radius rule: ~6 km at M4.5, ~50 km at M6.5, ~250 km at M7.8",
          5 < F.clip_radius_km(4.5) < 6.5 and 40 < F.clip_radius_km(6.5) < 60
          and 200 < F.clip_radius_km(7.8) < 300,
          f"{F.clip_radius_km(4.5):.1f}, {F.clip_radius_km(6.5):.0f}, {F.clip_radius_km(7.8):.0f} km")
    tp, ts = F.arrivals(60.0, 10.0)
    check("iasp91 P and S at 60° (P ~ 600 s, S ~ 1090 s)",
          590 < tp < 615 and 1070 < ts < 1110, f"P {tp:.1f} s, S {ts:.1f} s")
    w = F.time_window("regional", 400.0, None)
    check("regional window covers the surface wave + 120 s", w == (-60.0, 400 / 2.6 + 120.0), str(w))
    w = F.time_window("teleseismic", 6000.0, 700.0)
    check("teleseismic window P-100 to P+300", w == (600.0, 1000.0), str(w))

    # --- stations, with a service that refuses matchtimeseries
    fake = FakeClient(support_match=False)
    rows, invs, msgs = F.search_stations(ev, ["fake"], 0.0, 180.0, clients={"fake": fake})
    codes = [r.code for r in rows]
    check("closed station is left out; all others listed nearest first",
          "IU.OLD" not in codes and codes[0] == "KO.NEAR" and len(codes) == 11, ", ".join(codes))
    check("a service without 'only stations with data' is asked again, and that is said",
          any("ignored" in m for m in msgs), msgs[0])
    near = [r for r in rows if r.code == "GE.MID"][0]
    check("distance and azimuth computed from the event (400 km, az 45°)",
          abs(near.distance_km - 400) < 1 and abs(near.azimuth - 45) < 0.5,
          f"{near.distance_km:.1f} km, az {near.azimuth:.1f}")

    # --- regional suggestions for the M7.8
    info = F.suggest(rows, ev, "regional", n_max=10)
    by = {r.code: r for r in rows}
    check("near broadband that would clip: strong-motion HN chosen instead",
          by["KO.NEAR"].sensor == ".HN" and by["KO.NEAR"].suggested, "; ".join(by["KO.NEAR"].flags))
    check("broadband inside the clip radius without HN: flagged and not suggested",
          not by["KO.BBNO"].suggested and any("clip" in f for f in by["KO.BBNO"].flags))
    check("vertical-only station not suggested",
          not by["TU.ONEC"].suggested and any("only Z" in f for f in by["TU.ONEC"].flags))
    check("teleseismic and 13–30° stations are outside a regional dataset",
          not by["IU.TELE"].suggested and not by["II.FAR"].suggested
          and any("13–30" in f for f in by["II.FAR"].flags))
    check("regional suggestions say why (azimuth sector)",
          "sector" in by["GE.MID"].reason, by["GE.MID"].reason)
    check("M7.8 regional note gives the rule-of-thumb distance and clip radius",
          any("1500 km" in n for n in info["notes"]) and any("clip" in n for n in info["notes"]),
          info["notes"][0])
    sel = [r for r in rows if r.suggested]
    check("one station per azimuth sector before a second in any sector",
          len({int(r.azimuth // 30) for r in sel}) == len(sel), f"{len(sel)} suggested")

    # --- teleseismic suggestions
    info_t = F.suggest(rows, ev, "teleseismic")
    check("teleseismic purpose suggests only 30–95° stations",
          {r.code for r in rows if r.suggested} == {"IU.TELE", "IU.TELE2"})
    check("teleseismic purpose prefers BH over HH",
          by["IU.TELE"].sensor == "00.BH")
    small = F.manual_event(T0, EV_LAT, EV_LON, 10.0, 4.2)
    info_s = F.suggest(rows, small, "teleseismic")
    check("a small event gets a teleseismic warning", any("small" in n for n in info_s["notes"]),
          info_s["notes"][0][:70])
    summ = F.network_summary(rows)
    check("network summary counts stations per distance class",
          any(d["network"] == "IU" and d["teleseismic"] == 2 for d in summ))

    # --- preview
    F.suggest(rows, ev, "regional", n_max=20)
    prev_rows = [by[c] for c in ("KO.NEAR", "GE.MID", "XX.NODATA", "XX.LOCKED")]
    got, failed = F.fetch_preview(prev_rows, ev, clients={"fake": fake})
    check("preview: data for stations that have it, kept in memory",
          set(got) == {"KO.NEAR", "GE.MID"})
    check("preview: 'no data' and 'restricted' reported with the reason",
          failed.get("XX.NODATA") == "no data" and failed.get("XX.LOCKED", "").startswith("restricted"),
          str(failed))
    q = {d["station"]: d for d in F.preview_quality(got, rows, ev)}
    check("quality: a record held at its digitiser rail is called clipped",
          any("clipped" in p for p in q["KO.NEAR"]["problems"]), str(q["KO.NEAR"]["problems"]))
    check("quality: a record with a 30 s gap still covers > 80 % and is not flagged",
          q["GE.MID"]["problems"] == [] and q["GE.MID"]["coverage (%)"] < 100,
          f"coverage {q['GE.MID']['coverage (%)']} %")
    import obspy as _o
    noise = _o.Stream([t.copy() for t in got["GE.MID"]])
    for tr in noise:
        tr.data = np.sin(np.arange(tr.stats.npts) * 2 * np.pi * 0.05 / tr.stats.sampling_rate) * 1e5 \
            + np.random.default_rng(3).standard_normal(tr.stats.npts)
    q2 = F.preview_quality({"GE.MID": noise}, rows, ev)[0]
    check("quality: a smooth large long-period wave is NOT called clipped",
          not any("clipped" in p for p in q2["problems"]), str(q2["problems"]))
    short = _o.Stream([t.copy() for t in got["GE.SOUTH"]]) if "GE.SOUTH" in got else None
    sec = F.preview_section(got, rows, ev)
    mid = [d for d in sec if d["code"] == "GE.MID"][0]
    check("record section: a gap is drawn as a break (NaN), both segments kept",
          np.isnan(mid["t"]).sum() == 1 and np.nanmax(mid["t"]) > 200, f"{np.isnan(mid['t']).sum()} break(s)")
    check("record section: normalised traces, sorted by distance, P/S times attached",
          len(sec) == 2 and sec[0]["code"] == "KO.NEAR" and abs(np.max(np.abs(sec[0]["y"])) - 1) < 1e-9
          and sec[1]["tp"] is not None)

    # --- download
    tmp = tempfile.mkdtemp()
    try:
        dl_rows = [by[c] for c in ("KO.NEAR", "TU.TWO", "GE.MID", "XX.NODATA", "XX.LOCKED")]
        by["TU.TWO"].sensor = "00.BH"          # the rotated sensor, to test cmpaz
        opts = F.DownloadOptions(destination=tmp, remove_response=True)
        rep = F.download(dl_rows, ev, opts, clients={"fake": fake})
        folder = rep.event_folder
        check("download: 3 stations written, 2 failed with reasons",
              len(rep.downloaded) == 3 and len(rep.failed) == 2,
              str(rep.failure_reasons()))
        for f in ("stations.xml", "event.xml", "download_report.csv", "download_info.json"):
            check(f"download writes {f}", os.path.exists(os.path.join(folder, f)))
        sac = os.path.join(folder, "SAC", "BH", f"TU.TWO.00.BH1.{ev.event_id}.sac")
        check("SAC written per band folder", os.path.exists(sac))
        s = SACTrace.read(sac)
        tr = read(sac)[0]
        r = by["TU.TWO"]
        ok_o = abs((tr.stats.starttime + s.o) - ev.time) < 0.03
        ok_t8 = abs((tr.stats.starttime + s.t8) - (ev.time + r.tp)) < 0.03
        check("SAC: origin o, event and station headers", ok_o and abs(s.evla - EV_LAT) < 1e-4
              and abs(s.evdp - 10.0) < 1e-6 and abs(s.mag - 7.8) < 1e-6 and abs(s.dist - r.distance_km) < 0.1
              and s.kevnm.strip() == ev.event_id, f"o={s.o:.2f} s")
        check("SAC: theoretical P/S in t8/t9 (a and t0 left free for picks)",
              ok_t8 and s.kt8.strip() == "Ptheo" and s.kt9.strip() == "Stheo"
              and s.a is None and s.t0 is None)
        check("SAC: orientation of channel 1 from the StationXML (az 37°, horizontal)",
              abs(s.cmpaz - 37.0) < 1e-4 and abs(s.cmpinc - 90.0) < 1e-4, f"{s.cmpaz}, {s.cmpinc}")
        vel = os.path.join(folder, "SAC_vel", "BH", f"TU.TWO.00.BH1.{ev.event_id}.sac")
        sv = SACTrace.read(vel)
        check("velocity copy written with idep = IVEL and small amplitudes",
              os.path.exists(vel) and sv.idep == "ivel" and np.max(np.abs(sv.data)) < 1e-3,
              f"peak {np.max(np.abs(sv.data)):.2e}")
        segs = [f for f in os.listdir(os.path.join(folder, "SAC", "BH")) if f.startswith("GE.MID")]
        check("a gappy record gives one SAC file per segment (_seg2)",
              any("_seg2" in f for f in segs) and any("BHZ" in f and "_seg" not in f for f in segs),
              ", ".join(sorted(segs)))
        n_calls = len([c for c in fake.calls if c[0] == "waveforms"])
        rep2 = F.download(dl_rows, ev, opts, clients={"fake": fake})
        n_calls2 = len([c for c in fake.calls if c[0] == "waveforms"])
        check("re-running resumes: stations on disk skipped, only failures retried",
              len(rep2.skipped) == 3 and n_calls2 - n_calls == 2,
              f"{len(rep2.skipped)} skipped, {n_calls2 - n_calls} new requests")
        inv = __import__("obspy").read_inventory(os.path.join(folder, "stations.xml"))
        check("stations.xml holds responses for the downloaded stations",
              len(inv.get_contents()["channels"]) >= 9 and
              inv.get_response("TU.TWO.00.BH1", ev.time) is not None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:                                     # pragma: no cover
        import traceback
        traceback.print_exc()
        check("run raised", False, repr(exc))
    n_ok = sum(1 for c in CHECKS if c[1])
    print("=" * 70)
    print(f"{n_ok}/{len(CHECKS)} checks passed")
    sys.exit(0 if n_ok == len(CHECKS) else 1)
