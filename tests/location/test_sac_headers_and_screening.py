"""
Tests of phase picks in the SAC header, the event inspector's non-destructive
reads, the engine comparison, and the automatic picker's screening.

Each check guards a specific way the result could be wrong, so that a change
that breaks it fails loudly rather than quietly producing a plausible-looking
catalogue.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from obspy import Stream, Trace, UTCDateTime          # noqa: E402

from modules.location import compare, export as export_mod   # noqa: E402
from modules.location.autopick import (                      # noqa: E402
    aic_consensus, aic_onset, associate_p_picks, measure_polarity,
    screen_with_wadati, wadati_fit,
)
from modules.location.datamodel import Magnitude, Origin, Pick, Station  # noqa: E402
from modules.location.project import (                       # noqa: E402
    LocationProject, inventory_from_seed, stations_from_inventory,
)


# --------------------------------------------------------------------------
def _stream(start="2010-01-01T00:00:00", n=6000, rate=100.0):
    t0 = UTCDateTime(start)
    out = Stream()
    rng = np.random.default_rng(7)
    for cha in ("BHZ", "BHN", "BHE"):
        tr = Trace(data=rng.normal(0, 1.0, n).astype(np.float32))
        tr.stats.network, tr.stats.station = "XX", "AAA"
        tr.stats.channel, tr.stats.starttime = cha, t0
        tr.stats.sampling_rate = rate
        out += tr
    return out


def _stations():
    return {"AAA": Station(code="AAA", network="XX", latitude=27.5,
                           longitude=34.5, elevation_m=100.0)}


# --------------------------------------------------------------------------
def test_pick_headers_round_trip_through_a_real_sac_file():
    """a/ka/t0/kt0 and the first motion survive a write and a re-read."""
    import obspy

    st = _stream()
    t0 = st[0].stats.starttime
    picks = [
        Pick(station="AAA", network="XX", channel="BHZ", phase="Pg",
             time=t0 + 12.34, uncertainty_s=0.06, polarity="+", onset="i",
             weight_code=0, method="staaic"),
        Pick(station="AAA", network="XX", channel="BHN", phase="Sg",
             time=t0 + 21.50, uncertainty_s=0.30, polarity="?", onset="e",
             weight_code=2, method="staaic"),
    ]
    origin = Origin(latitude=27.4, longitude=34.6, depth_km=8.0, time=t0 + 1.0)
    st, report = export_mod.stamp_event_into_sac_headers(
        st, origin, picks=picks, stations=_stations(), event_id="ev1",
        magnitudes=[Magnitude(magnitude_type="ML", value=2.5)])
    assert report["picks"]["n_p_written"] == 3, report
    assert report["picks"]["n_s_written"] == 3, report
    assert report["picks"]["n_polarities"] == 1, "polarity belongs on Z only"

    d = tempfile.mkdtemp()
    try:
        res = export_mod.write_stream_as_sac(st, d, event_id="ev1")
        back = obspy.read(os.path.join(res["directory"], "*.sac"))
        for tr in back:
            s = tr.stats.sac
            assert abs(float(s["a"]) - 12.34) < 1e-3, s["a"]
            assert abs(float(s["t0"]) - 21.50) < 1e-3, s["t0"]
            assert abs(float(s["user5"]) - 0.06) < 1e-3
            assert abs(float(s["user6"]) - 0.30) < 1e-3
            assert str(s["kuser1"]).strip() == "i", "P onset"
            assert str(s["kuser2"]).strip() == "e", "S onset must not overwrite P's"
            assert abs(float(s["b"])) < 1e-9 and int(s["iztype"]) == 9
            vertical = tr.stats.channel.endswith("Z")
            assert str(s["ka"]).strip() == ("PgU" if vertical else "Pg")
        print("  pick headers survive a SAC write/read, onsets kept apart  OK")

        from modules.data_processing.sac_ppk import extract_sac_picks
        got = extract_sac_picks(back)
        z = [p for p in got if p["channel"] == "BHZ" and p["header_key"] == "a"][0]
        assert z["phase"] == "Pg" and z["polarity"] == "+", z
        h = [p for p in got if p["channel"] == "BHN" and p["header_key"] == "a"][0]
        assert h["polarity"] == "?", "no first motion on a horizontal"
        print("  Data Processing reads the phase and the first motion back  OK")

        from modules.focmec.observations import polarities_from_sac
        pols = polarities_from_sac(back)
        assert len(pols) == 1 and pols[0].polarity == 1, pols
        assert pols[0].meta["onset"] == "i"
        print("  Focal Mechanism reads the first motion and its onset  OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_focmec_still_reads_the_legacy_onset_prefixed_label():
    """``IPU`` / ``EPD`` -- SAC PPK's own spelling -- must not be dropped."""
    from modules.focmec.observations import polarities_from_sac

    for label, want, onset in (("IPU", 1, "i"), ("EPD", -1, "e"), ("PU", 1, "")):
        st = _stream()
        for tr in st:
            tr.stats.sac = {"ka": label, "a": 10.0, "b": 0.0}
        got = polarities_from_sac(st)
        assert len(got) == 1 and got[0].polarity == want, (label, got)
        assert got[0].meta["onset"] == onset, (label, got[0].meta)
    print("  legacy IPU/EPD labels still read, emergent onsets down-weighted  OK")


def test_withholding_a_hypocentre_clears_it_rather_than_skipping_it():
    """A hypocentre left by an earlier run must not survive a later refusal."""
    st = _stream()
    t0 = st[0].stats.starttime
    st, _ = export_mod.stamp_event_into_sac_headers(
        st, Origin(latitude=27.4, longitude=34.6, depth_km=8.0, time=t0 + 1.0),
        picks=[Pick(station="AAA", phase="P", time=t0 + 12.0, channel="BHZ")],
        stations=_stations(), event_id="ev")
    assert float(st[0].stats.sac["evla"]) == 27.4

    st, rep = export_mod.clear_hypocentre_headers(st)
    assert rep["n_headers_cleared"] > 0
    for tr in st:
        for k in ("evla", "evlo", "evdp", "o", "dist", "az", "baz"):
            assert abs(float(tr.stats.sac[k]) + 12345.0) < 1e-6, (k, tr.stats.sac[k])
        assert abs(float(tr.stats.sac["a"]) - 12.0) < 1e-3, "picks must survive"
    print("  event headers are cleared, pick headers kept  OK")


def test_reading_a_saved_event_does_not_disturb_the_working_session():
    d = tempfile.mkdtemp()
    try:
        proj = LocationProject.create(d, "t", velocity_model=None)
        t0 = UTCDateTime("2010-01-01T00:00:00")
        proj.picks = [Pick(station="AAA", phase="P", time=t0 + 5.0)]
        proj.origins = [Origin(latitude=1.0, longitude=2.0, depth_km=3.0, time=t0)]
        proj.save_event("E1", save_waveforms=False)

        proj.picks = [Pick(station="BBB", phase="P", time=t0 + 9.0)]
        proj.origins = [Origin(latitude=9.0, longitude=9.0, depth_km=9.0, time=t0)]
        proj.current_event_id = "E2"

        ev = proj.read_event("E1")
        assert ev.picks[0].station == "AAA"
        assert proj.picks[0].station == "BBB", "read_event must not overwrite"
        assert proj.current_event_id == "E2"
        print("  read_event leaves the working session alone  OK")

        proj.load_event("E1", load_waveforms=False)
        assert proj.picks[0].station == "AAA" and proj.current_event_id == "E1"
        print("  load_event still adopts the event  OK")

        ev = proj.read_event("E1")
        ev.picks[0].uncertainty_s = 0.42
        proj.update_event("E1", picks=ev.picks, note="edited")
        again = proj.read_event("E1")
        assert abs(again.picks[0].uncertainty_s - 0.42) < 1e-9
        assert again.origin is not None and again.origin.latitude == 1.0, \
            "update_event must not drop sections it was not given"
        assert again.meta.get("revisions"), "the edit should be on record"
        print("  update_event changes only what it is given  OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_association_keeps_the_arrivals_that_agree_with_each_other():
    """One impossible arrival must not be able to outvote the real ones."""
    t0 = UTCDateTime("2010-01-01T00:00:00")
    stations = {
        "A": Station(code="A", latitude=27.0, longitude=34.0),
        "B": Station(code="B", latitude=27.2, longitude=34.0),   # ~22 km
        "C": Station(code="C", latitude=27.4, longitude=34.0),   # ~44 km
        "D": Station(code="D", latitude=27.6, longitude=34.0),   # ~67 km
    }
    picks = [
        Pick(station="A", phase="P", time=t0 + 10.0, snr=20.0),
        Pick(station="B", phase="P", time=t0 + 11.0, snr=20.0),
        Pick(station="C", phase="P", time=t0 + 12.0, snr=20.0),
        Pick(station="D", phase="P", time=t0 + 400.0, snr=3.0),   # another event
    ]
    out, rep = associate_p_picks(picks, stations)
    kept = sorted(p.station for p in out if p.phase_type == "P" and p.use)
    assert kept == ["A", "B", "C"], (kept, rep)
    assert "D P" in rep["rejected"]
    print("  a 400 s outlier is rejected, the consistent three kept  OK")


def test_wadati_screen_is_not_dragged_by_the_point_it_should_reject():
    """Least squares tilts the line towards the outlier; Theil-Sen does not."""
    t0 = UTCDateTime("2010-01-01T00:00:00")
    picks = []
    for i, (tp, sp) in enumerate([(0.0, 8.0), (2.0, 9.6), (4.0, 11.2),
                                  (6.0, 12.8), (8.0, 30.0)]):
        sta = f"S{i}"
        picks.append(Pick(station=sta, phase="P", time=t0 + tp))
        picks.append(Pick(station=sta, phase="S", time=t0 + tp + sp))
    out, rep = screen_with_wadati(picks)
    rejected = {r.split()[0] for r in rep["rejected"]}
    assert rejected == {"S4"}, (rejected, rep)
    kept = [p for p in out if p.phase_type == "S" and p.use]
    assert len(kept) == 4, "the four consistent S readings must survive"
    fit = wadati_fit(picks)
    assert abs(fit["vp_vs"] - 1.8) < 0.05, fit["vp_vs"]
    print(f"  one bad S rejected, four kept, Vp/Vs {fit['vp_vs']:.2f}  OK")


def test_aic_consensus_reports_its_own_ambiguity():
    """Where the answer depends on the window, the spread must say so."""
    rng = np.random.default_rng(3)
    dt = 0.01
    n = 4000
    x = rng.normal(0, 1.0, n)
    x[2000:] += rng.normal(0, 8.0, n - 2000)          # one clean onset
    i, sharp, spread = aic_consensus(x, 2050, dt)
    assert abs(i - 2000) * dt < 0.25, (i, spread)
    assert spread < 0.15, spread
    print(f"  clean onset: index within {abs(i - 2000) * dt * 1000:.0f} ms, "
          f"spread {spread * 1000:.0f} ms  OK")

    y = rng.normal(0, 1.0, n)
    y[1800:1900] += rng.normal(0, 6.0, 100)           # a precursor
    y[2000:] += rng.normal(0, 8.0, n - 2000)
    _j, _s, spread2 = aic_consensus(y, 2050, dt)
    assert spread2 > spread, (spread, spread2)
    print(f"  ambiguous onset reports a larger spread "
          f"({spread2 * 1000:.0f} ms)  OK")


def test_polarity_is_not_read_off_a_noise_sample():
    """The first motion comes from the first real excursion, not the onset sample."""
    dt = 0.01
    n = 3000
    rng = np.random.default_rng(11)
    for sign in (+1, -1):
        data = rng.normal(0, 1.0, n)
        # a clean half cycle of known sign starting at sample 1500
        k = np.arange(15)
        data[1500:1515] += sign * 40.0 * np.sin(np.pi * k / 15.0)
        tr = Trace(data=data.astype(np.float32))
        tr.stats.sampling_rate = 1.0 / dt
        tr.stats.starttime = UTCDateTime("2010-01-01T00:00:00")
        tr.stats.channel = "BHZ"
        pol, ratio = measure_polarity(tr, tr.stats.starttime + 1500 * dt)
        want = "+" if sign > 0 else "-"
        assert pol == want, (sign, pol, ratio)
    print("  first motion read correctly for both signs  OK")

    # ...and refused when there is nothing above the noise
    data = rng.normal(0, 1.0, n)
    tr = Trace(data=data.astype(np.float32))
    tr.stats.sampling_rate = 1.0 / dt
    tr.stats.starttime = UTCDateTime("2010-01-01T00:00:00")
    tr.stats.channel = "BHZ"
    pol, _r = measure_polarity(tr, tr.stats.starttime + 15.0)
    assert pol == "?", pol
    print("  no first motion reported when none clears the noise  OK")


def test_pick_best_strategies_behave_as_documented():
    """rms is what L2 minimises, so selecting on it alone is not a choice.

    The default remains ``rms`` anyway, because the ``auto`` rule that corrects
    for the bias was measured against the 2010 Gulf of Aqaba events and made
    every one of them worse.  What is checked here is that each strategy does
    what its documentation says, and that the residual-tail statistic is
    reported either way so the analyst can see when it matters.
    """
    t0 = UTCDateTime("2010-01-01T00:00:00")

    def origin(rms, resids, label_depth=8.0):
        from modules.location.datamodel import StationResidual
        o = Origin(latitude=27.0, longitude=34.0, depth_km=label_depth, time=t0)
        o.rms_s = rms
        o.n_picks_used = len(resids)
        o.residuals = [
            StationResidual(station=f"S{i}", phase="P", observed=t0, predicted=t0,
                            residual_s=r, weight=1.0, sigma_s=0.1,
                            distance_km=50.0, azimuth_deg=0.0, takeoff_deg=45.0)
            for i, r in enumerate(resids)]
        return o

    # Well-behaved residuals -> L2 is the right estimator.
    clean = [0.10, -0.12, 0.08, -0.09, 0.15, -0.11]
    records = [
        {"likelihood": "EDT", "engine_kind": "1d", "label": "EDT / 1-D",
         "origin": origin(0.30, clean), "error": ""},
        {"likelihood": "L2", "engine_kind": "1d", "label": "L2 / 1-D",
         "origin": origin(0.20, clean), "error": ""},
    ]
    best = compare.pick_best(records, strategy="auto")
    assert best["likelihood"] == "L2", best["label"]
    assert best.get("residual_tail"), "the tail statistic must always be reported"
    print(f"  auto, clean residuals -> {best['label']}  OK")

    # One arrival far out -> EDT, even though L2 reports the lower rms.
    tailed = [0.10, -0.12, 0.08, -0.09, 0.15, 4.20]
    records = [
        {"likelihood": "EDT", "engine_kind": "1d", "label": "EDT / 1-D",
         "origin": origin(1.20, tailed), "error": ""},
        {"likelihood": "L2", "engine_kind": "1d", "label": "L2 / 1-D",
         "origin": origin(1.00, tailed), "error": ""},
    ]
    best = compare.pick_best(records, strategy="auto")
    assert best["likelihood"] == "EDT", best["label"]
    print(f"  auto, residual tail -> {best['label']} despite the higher rms  OK")

    # The shipped default takes the lower rms and says so, and still reports
    # the tail so the analyst can second-guess it.
    best = compare.pick_best(records)
    assert best["likelihood"] == "L2", best["label"]
    tail = best.get("residual_tail") or {}
    assert float(tail["max_over_robust"]) > 5.0, tail
    print(f"  default (rms) -> {best['label']}, tail "
          f"{float(tail['max_over_robust']):.0f}x still reported  OK")

    # And the statistic must not be the one that cannot fire: max|r|/rms is
    # bounded by sqrt(n) and would never cross a threshold of 5 here.
    assert float(tail["max_over_rms"]) < np.sqrt(float(tail["n"])) + 1e-9
    print(f"  max|r|/rms is {float(tail['max_over_rms']):.2f}, under its "
          f"sqrt(n) = {np.sqrt(float(tail['n'])):.2f} ceiling  OK")


def test_sweep_spread_is_the_worst_disagreement_not_the_average():
    t0 = UTCDateTime("2010-01-01T00:00:00")
    recs = []
    for i, (la, lo, dp) in enumerate([(27.00, 34.00, 5.0), (27.00, 34.00, 5.0),
                                      (27.00, 34.00, 5.0), (27.20, 34.00, 15.0)]):
        o = Origin(latitude=la, longitude=lo, depth_km=dp, time=t0)
        o.rms_s = 0.2
        recs.append({"likelihood": "L2", "engine_kind": "1d",
                     "label": f"r{i}", "origin": o, "error": ""})
    sp = compare.sweep_spread(recs)
    assert sp["depth_km"] == 10.0
    assert sp["horizontal_km"] > 10.0, sp
    print(f"  spread {sp['horizontal_km']:.1f} km / {sp['depth_km']:.1f} km, "
          f"driven by the outlying run  OK")


def test_seed_volume_yields_station_coordinates_not_null_island():
    """`read_inventory` on a full SEED leaves every station at 0, 0.

    The coordinates are in the volume, in blockette 50, but that path drops
    them — and it drops them *quietly*: the responses come through, so
    magnitudes compute and nothing looks broken, while every station sits at
    Null Island and the location is either refused or meaningless. Six of the
    seven remaining years of this archive have no StationXML and depend
    entirely on this repair, so it is checked against the real volumes.
    """
    import glob
    import obspy

    roots = sorted(glob.glob(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "Waveform", "201*")))
    seeds = []
    for r in roots:
        found = sorted(glob.glob(os.path.join(r, "*.seed")))
        if found:
            seeds.append(found[0])
    if not seeds:
        print("  no SEED volumes present; skipped")
        return

    checked = 0
    for path in seeds:
        plain = obspy.read_inventory(path)
        null = [s.code for n in plain for s in n
                if abs(float(s.latitude or 0.0)) < 1e-9
                and abs(float(s.longitude or 0.0)) < 1e-9]

        inv, note = inventory_from_seed(path)
        stas = stations_from_inventory(inv)
        assert stas, path
        missing = [c for c, s in stas.items() if not s.has_coordinates()]
        assert not missing, (os.path.basename(path), missing, note)

        n_resp = sum(1 for n in inv for s in n for c in s
                     if c.response is not None and c.response.response_stages)
        assert n_resp > 0, f"responses lost while repairing {path}"

        if null:
            assert "recovered" in note, note
        checked += 1
        print(f"  {os.path.basename(path)[:28]:28s} "
              f"{len(stas):2d} stations, {len(null):2d} were at 0,0 -> "
              f"{len(stas) - len(missing):2d} with coordinates, "
              f"{n_resp} responses  OK")
    print(f"  {checked} SEED volume(s) checked  OK")


def test_pick_times_are_exact_when_the_reference_is_not_the_trace_start():
    """SAC's reference has millisecond resolution; the arrival must not.

    A trace starting at .8299 s gets a reference rounded to .830, so `b`
    becomes -100 microseconds.  That is correct SAC, but a reader that assumes
    every time header is measured from the trace start is then wrong by that
    much on every pick in the file.  Small, and exactly the kind of error that
    is never noticed and never goes away.
    """
    import obspy
    from modules.data_processing.sac_ppk import extract_sac_picks

    st = _stream(start="2010-01-01T00:00:00.829900")
    t0 = st[0].stats.starttime
    assert t0.microsecond == 829900, t0
    picks = [Pick(station="AAA", network="XX", channel="BHZ", phase="P",
                  time=t0 + 12.345, uncertainty_s=0.05, polarity="+", onset="i")]
    origin = Origin(latitude=27.4, longitude=34.6, depth_km=8.0, time=t0 + 1.0)
    st, _rep = export_mod.stamp_event_into_sac_headers(
        st, origin, picks=picks, stations=_stations(), event_id="ev")

    d = tempfile.mkdtemp()
    try:
        res = export_mod.write_stream_as_sac(st, d, event_id="ev")
        back = obspy.read(os.path.join(res["directory"], "*.sac"))
        tr = back[0]
        b = float(tr.stats.sac["b"])
        assert abs(b) > 1e-9, "this test is pointless if b is zero"
        assert abs(b) < 1e-3, b

        # SAC's own arithmetic: reference + a
        reference = tr.stats.starttime - b
        got = reference + float(tr.stats.sac["a"])
        assert abs(got - (t0 + 12.345)) < 1e-6, (got, t0 + 12.345)

        # and the application's reader must agree with it
        p = [x for x in extract_sac_picks(back) if x["header_key"] == "a"][0]
        assert abs(p["time"] - (t0 + 12.345)) < 1e-6, (p["time"], t0 + 12.345)
        print(f"  b = {b * 1e6:+.0f} us; pick recovered to "
              f"{abs(p['time'] - (t0 + 12.345)) * 1e9:.0f} ns  OK")

        # the header value itself is untouched, so a rewrite reproduces the file
        assert abs(p["rel_time_s"] - float(tr.stats.sac["a"])) < 1e-4
        print("  header value preserved verbatim for round-tripping  OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_catalogue_map_survives_events_without_a_magnitude():
    """Plotly raises on a NaN marker size rather than skipping the point.

    An event that was located but whose spectral fit failed has a latitude and
    no Mw.  One such row was enough to take the whole Earthquake Location page
    down with a ValueError from deep inside plotly's validators -- not just the
    map, the page.  The size now comes from the first magnitude the event
    actually has, and an event with none is drawn small rather than dropped.
    """
    import pandas as pd
    import plotly.express as px

    rows = [
        {"event_id": "a", "latitude": 27.4, "longitude": 34.6, "depth_km": 6.0,
         "Mw": 2.8, "ML": 2.5, "Md": 3.2},
        {"event_id": "b", "latitude": 28.1, "longitude": 34.6, "depth_km": 20.0,
         "Mw": float("nan"), "ML": 2.6, "Md": 3.9},      # no Mw, has ML
        {"event_id": "c", "latitude": 28.3, "longitude": 34.3, "depth_km": 46.0,
         "Mw": float("nan"), "ML": float("nan"), "Md": float("nan")},  # none
    ]
    ok = pd.DataFrame(rows)

    # a size column that contains NaN
    try:
        px.scatter_map(ok, lat="latitude", lon="longitude", size="Mw",
                       hover_name="event_id", zoom=6)
        raised = False
    except Exception:
        raised = True
    except BaseException:                                  # pragma: no cover
        raised = True
    assert raised, "this test is pointless if plotly tolerates NaN sizes"
    print("  plotly still rejects a NaN marker size  OK")

    # ...and the shape the module now builds
    scales = [c for c in ("Mw", "ML", "Md", "mb") if c in ok]
    mag = ok[scales[0]].astype(float)
    for c in scales[1:]:
        mag = mag.fillna(ok[c].astype(float))
    floor = float(np.nanmin(mag.values))
    ok["marker_size"] = (mag - floor + 1.0).fillna(0.6)

    assert np.isfinite(ok["marker_size"].values).all(), ok["marker_size"].tolist()
    assert (ok["marker_size"].values > 0).all()
    assert len(ok) == 3, "an event without a magnitude must not be dropped"
    fig = px.scatter_map(ok, lat="latitude", lon="longitude", size="marker_size",
                         hover_name="event_id", zoom=6)
    assert len(fig.data[0].lat) == 3
    print(f"  three events plotted, sizes "
          f"{[round(float(v), 2) for v in ok['marker_size']]}  OK")

    # b falls back to ML rather than to the floor
    assert ok["marker_size"].iloc[1] > ok["marker_size"].iloc[2]
    print("  an event with only ML is sized from ML, not treated as unknown  OK")


def test_project_browser_finds_and_ranks_projects():
    """The browser's data layer: projects first, hidden folders out, no raising."""
    from modules.location.ui import is_project_dir, _list_subdirectories

    d = tempfile.mkdtemp()
    try:
        LocationProject.create(d, "beta")
        LocationProject.create(d, "alpha")
        os.makedirs(os.path.join(d, "plain_folder"), exist_ok=True)
        os.makedirs(os.path.join(d, ".hidden"), exist_ok=True)
        with open(os.path.join(d, "a_file.txt"), "w") as fh:
            fh.write("x")

        entries, err = _list_subdirectories(d)
        assert err == "", err
        names = [e[0] for e in entries]
        flags = [e[2] for e in entries]
        assert ".hidden" not in names, names
        assert "a_file.txt" not in names, "files are not folders"
        assert flags[:2] == [True, True] and flags[-1] is False, list(zip(names, flags))
        assert names[:2] == ["alpha.eqproj", "beta.eqproj"], names
        print(f"  {names} -> projects first, hidden and files excluded  OK")

        assert is_project_dir(os.path.join(d, "alpha.eqproj"))
        assert not is_project_dir(d)
        assert not is_project_dir(os.path.join(d, "plain_folder"))
        print("  a project is recognised by its project.json  OK")

        # a folder that cannot be listed reports why instead of raising
        entries, err = _list_subdirectories(os.path.join(d, "does_not_exist"))
        assert entries == [] and err, (entries, err)
        print(f"  unreadable folder reports {err!r} rather than raising  OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_the_interface_and_the_batch_run_the_same_picker():
    """The Pick tab's detector must be the one the batch driver uses.

    The built-in STA/LTA reads the vertical only and returns **P alone** -- it
    cannot produce an S arrival at all.  While that was the only detector the
    Pick tab offered, an event picked in the interface had no S, no distance
    and therefore no depth, while the same event picked by the batch driver had
    both.  Two pickers means two catalogues that cannot be compared, and the
    difference does not show up in any single result.
    """
    import modules.location.ui as ui
    from modules.location import autopick, picker

    # the batch driver delegates rather than keeping its own copy
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "tools", "locate_year.py")
    if os.path.exists(src):
        text = open(src, encoding="utf-8").read()
        assert "two_pass_pick(stream, stations, model, cfg, log)" in text
        assert "def predict_s_times(" not in text, "duplicate implementation"
        print("  the batch driver calls autopick.two_pass_pick  OK")

    for name in ("two_pass_pick", "pick_stream", "associate_p_picks",
                 "screen_with_wadati", "wadati_fit"):
        assert hasattr(autopick, name), name

    # the labels the Pick tab offers, and what each promises
    assert "P, S" in ui.AUTO_TWO_PASS and "P, S" in ui.AUTO_ONE_PASS
    assert "P only" in ui.AUTO_LEGACY_P
    assert ui.AUTO_LEGACY_P in ui._AUTO_DETECTOR_NOTES
    assert "produces no S arrivals" in ui._AUTO_DETECTOR_NOTES[ui.AUTO_LEGACY_P]
    print(f"  detectors offered: {ui.AUTO_TWO_PASS!r}, {ui.AUTO_ONE_PASS!r}, "
          f"{ui.AUTO_LEGACY_P!r}  OK")

    # and the single-pass detector is P-only, which is why it is labelled so
    sig = inspect_signature_defaults(picker.sta_lta_picks)
    assert sig.get("phase") == "P" and sig.get("components") == "Z", sig
    print("  the built-in detector is P-only, as its label says  OK")


def inspect_signature_defaults(fn):
    import inspect
    return {k: v.default for k, v in inspect.signature(fn).parameters.items()
            if v.default is not inspect.Parameter.empty}


def test_two_pass_picker_finds_S_on_a_real_event():
    """End to end on real waveforms: P *and* S, with first motions."""
    import glob
    import obspy

    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    seeds = sorted(glob.glob(os.path.join(root, "Waveform", "2010", "*.seed")))
    xml = sorted(glob.glob(os.path.join(root, "Waveform", "2010", "*SG.xml")))
    if not seeds or not xml:
        print("  no 2010 data present; skipped")
        return

    from modules.location.autopick import pick_stream, two_pass_pick
    from modules.location.project import safe_merge_stream, stations_from_inventory
    from modules.location.velocity import reference_model

    st_ = safe_merge_stream(obspy.read(seeds[0]))
    stations = stations_from_inventory(obspy.read_inventory(xml[0]))
    model = reference_model("arabian_shield")

    blind = pick_stream(st_)
    n_p = sum(1 for p in blind if p.phase_type == "P")
    n_s = sum(1 for p in blind if p.phase_type == "S")
    assert n_p >= 4 and n_s >= 1, (n_p, n_s)
    print(f"  single pass: {n_p} P, {n_s} S  OK")

    log = []
    both = two_pass_pick(st_, stations, model, log=log)
    n_p = sum(1 for p in both if p.phase_type == "P" and p.use)
    n_s = sum(1 for p in both if p.phase_type == "S" and p.use)
    n_pol = sum(1 for p in both if str(p.polarity) in ("+", "-"))
    assert n_s >= 4, f"the two-pass picker must recover S: {n_s}"
    assert n_pol >= 3, f"first motions: {n_pol}"
    assert log, "the picker should be able to say what it did"
    print(f"  two pass:    {n_p} P, {n_s} S, {n_pol} first motions  OK")
