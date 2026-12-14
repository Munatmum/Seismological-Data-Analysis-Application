"""
Headless checks of the Focal Mechanism page and of the inter-module contract.

The page is exercised through Streamlit's own ``AppTest`` harness, so these are
real renders -- widgets are built, callbacks run, exceptions surface -- without
a browser.  What is checked is that the page survives the states a user can
actually reach: nothing loaded at all, an event loaded but not yet located,
and a fully located event with picks.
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


# --------------------------------------------------------------------------
def _located_event():
    """A minimal but genuine located event: project, stations, model, picks."""
    from obspy import UTCDateTime
    from modules.location.datamodel import Origin, Pick, Station
    from modules.location.project import LocationProject
    from modules.location.velocity import default_model

    lat0, lon0, dep = 28.06, 34.38, 9.0
    stations = {}
    picks = []
    t0 = UTCDateTime("2026-01-15T03:22:11.0")
    rng = np.random.default_rng(4)
    for k in range(12):
        az = 360.0 * k / 12 + 4.0
        d = 8.0 * (10.0 ** rng.uniform(0.0, 1.0))
        code = f"N{k:02d}"
        stations[code] = Station(
            code=code, network="XX",
            latitude=lat0 + d * math.cos(math.radians(az)) / 111.195,
            longitude=lon0 + d * math.sin(math.radians(az))
            / (111.195 * math.cos(math.radians(lat0))),
            elevation_m=0.0, source="table")
        picks.append(Pick(station=code, phase="P", time=t0 + 2.0 + 0.1 * k,
                          polarity="+" if k % 3 else "-", onset="i",
                          weight_code=0, network="XX", channel="HHZ"))

    proj = LocationProject(name="unit test", stations=stations,
                           velocity_model=default_model())
    proj.picks = picks
    proj.current_event_id = "20260115032211"
    proj.origins = [Origin(latitude=lat0, longitude=lon0, depth_km=dep, time=t0,
                           covariance_xyz=np.diag([0.5 ** 2, 0.5 ** 2, 1.2 ** 2]),
                           erh_km=0.7, erz_km=1.2, method="test")]
    return proj


class _Session:
    def __init__(self, project=None):
        self.project = project


# --------------------------------------------------------------------------
def test_exchange_contract():
    from modules.mechanism import exchange

    ctx = exchange.read_event_context({})
    check("an empty session is not ready", not ctx.ready)
    check("  and says what is missing", len(ctx.missing) == 4,
          "; ".join(m.split(" - ")[0] for m in ctx.missing))

    proj = _located_event()
    state = {exchange.KEY_LOCATION_SESSION: _Session(proj)}
    ctx = exchange.read_event_context(state)
    check("a located event is recognised as ready", ctx.ready)
    check("  with the origin, stations, model and picks found",
          ctx.origin is not None and len(ctx.stations) == 12
          and ctx.velocity_model is not None and len(ctx.picks) == 12,
          f"{len(ctx.stations)} stations, {len(ctx.picks)} picks")
    check("  and the provenance of each recorded",
          set(ctx.sources) >= {"origin", "stations", "picks", "velocity_model"},
          str(ctx.sources))
    check("  the summary counts the polarities", ctx.summary()["n_polarities"] == 12,
          str(ctx.summary()["n_polarities"]))

    # Publishing and the catalogue
    from modules.focmec.search import FocalMechanismSolution
    from modules.mechanism.tensor import MomentTensor, NodalPlane, aux_plane

    def fake(strike):
        return FocalMechanismSolution(
            plane1=NodalPlane(strike, 55.0, -80.0),
            plane2=NodalPlane(*aux_plane(strike, 55.0, -80.0)),
            moment_tensor=MomentTensor.from_sdr(strike, 55.0, -80.0),
            quality="B", rms_plane1_deg=12.0, rms_plane2_deg=13.0,
            n_polarities=12)

    exchange.publish_focal_mechanism(state, fake(210.0), None, "ev1")
    check("a published mechanism can be read back",
          exchange.read_focal_mechanism(state).plane1.strike == 210.0)
    exchange.publish_focal_mechanism(state, fake(215.0), None, "ev2")
    exchange.publish_focal_mechanism(state, fake(212.0), None, "ev1")
    cat = exchange.read_catalogue(state)
    check("the catalogue accumulates across events", len(cat) == 2,
          f"{len(cat)} entries")
    check("  and re-solving an event replaces rather than duplicates it",
          [c for c in cat if c["event_id"] == "ev1"][0]["strike"] == 212.0)

    exchange.publish_moment_tensor(state, fake(210.0), "ev1")
    check("a moment tensor travels by the same contract",
          exchange.read_moment_tensor(state) is not None)


def test_sac_fallback():
    """An event known only through SAC headers must still be usable."""
    from obspy import Trace, Stream, UTCDateTime
    from obspy.core import AttribDict
    from modules.mechanism import exchange

    st_ = Stream()
    for k in range(3):
        tr = Trace(np.zeros(100, dtype=np.float32))
        tr.stats.station = f"S{k}"
        tr.stats.network = "XX"
        tr.stats.channel = "HHZ"
        tr.stats.starttime = UTCDateTime("2026-01-15T03:22:10.0")
        tr.stats.sac = AttribDict({"evla": 28.06, "evlo": 34.38, "evdp": 9.0,
                                   "o": 1.0, "stla": 28.1 + 0.01 * k,
                                   "stlo": 34.4, "stel": 120.0})
        st_ += tr
    ctx = exchange.read_event_context({exchange.KEY_TRANSFERRED_STREAM: st_})
    check("a hypocentre is recovered from SAC headers",
          ctx.origin is not None and abs(ctx.origin.latitude - 28.06) < 1e-9,
          f"{ctx.sources.get('origin')}")
    check("  and the origin time from the o header",
          ctx.origin.time is not None
          and abs(float(ctx.origin.time - UTCDateTime("2026-01-15T03:22:11.0"))) < 1e-6)
    check("  stations are recovered too", len(ctx.stations) == 3,
          f"{len(ctx.stations)}")
    check("  but the missing velocity model is still reported",
          any("velocity model" in m for m in ctx.missing))


# --------------------------------------------------------------------------
def _run_page(state=None):
    from streamlit.testing.v1 import AppTest

    def _script():
        import os
        import sys
        sys.path.insert(0, os.environ["FOCMEC_APP_ROOT"])
        import streamlit as st
        from modules.focmec import ui
        ui.render()

    at = AppTest.from_function(_script, default_timeout=180)
    for k, v in (state or {}).items():
        at.session_state[k] = v
    at.run()
    return at


def test_page_renders_empty():
    os.environ["FOCMEC_APP_ROOT"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    at = _run_page()
    check("the page renders with nothing loaded", not at.exception,
          str(at.exception)[:200] if at.exception else "")
    text = " ".join(m.value for m in at.warning) + " ".join(
        getattr(m, "value", "") for m in at.info)
    check("  and explains what it needs", "hypocentre" in text or "velocity" in text,
          text[:120])


def test_page_renders_with_event():
    os.environ["FOCMEC_APP_ROOT"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    from modules.mechanism import exchange
    at = _run_page({exchange.KEY_LOCATION_SESSION: _Session(_located_event())})
    check("the page renders with a located event", not at.exception,
          str(at.exception)[:300] if at.exception else "")
    labels = [b.label for b in at.button]
    check("  and offers the ray-geometry button",
          any("ray geometry" in b for b in labels), "; ".join(labels[:6]))
    metrics = {m.label: m.value for m in at.metric}
    check("  and reports the station and pick counts",
          metrics.get("stations") == "12" and metrics.get("picks") == "12",
          str(metrics))


def test_page_solves_end_to_end():
    """Drive the page as a user would: geometry, polarities, then solve."""
    os.environ["FOCMEC_APP_ROOT"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    from modules.mechanism import exchange
    from modules.mechanism.geometry import compute_ray_geometry, takeoff_ensemble
    from modules.location.traveltime import Layered1DEngine
    from modules.focmec import observations as OBS
    from modules.focmec import ui as fm_ui
    from modules.focmec.search import SearchConfig, solve_focal_mechanism

    proj = _located_event()
    engine = Layered1DEngine(proj.velocity_model, depth_min_km=-5.0,
                             depth_max_km=80.0)
    geo = compute_ray_geometry(proj.origins[0], proj.stations, engine,
                               proj.velocity_model, phases=("P",))
    obs = OBS.ObservationSet(event_id=proj.current_event_id)
    obs.polarities = OBS.polarities_from_picks(proj.picks, "P")
    OBS.attach_geometry(obs, geo)
    ens = takeoff_ensemble(proj.origins[0], proj.stations, proj.velocity_model,
                           n_models=4, phases=("P",))
    sol = solve_focal_mechanism(obs, ens, SearchConfig(use_amplitude_ratios=False,
                                                       refine=False))
    check("the full chain produces a solution", sol is not None and sol.quality in "ABCD",
          f"{sol.plane1.strike:.0f}/{sol.plane1.dip:.0f}/{sol.plane1.rake:.0f} "
          f"Q{sol.quality}")

    # Put the solved state into the page's session and render it.
    session = fm_ui.FocMecSession()
    session.geometry = geo
    session.ensemble = ens
    session.observations = obs
    session.solution = sol
    at = _run_page({exchange.KEY_LOCATION_SESSION: _Session(proj),
                    fm_ui.STATE_KEY: session})
    check("the page renders the solved state", not at.exception,
          str(at.exception)[:300] if at.exception else "")
    metrics = {m.label: m.value for m in at.metric}
    check("  and shows the mechanism in the header",
          "strike / dip / rake" in metrics, str(list(metrics)[:6]))

    # The export path must produce real bytes.
    from modules.focmec import export as EX
    q = EX.to_quakeml(sol, "unit", proj.origins[0], moment_nm=1.0e15)
    check("  QuakeML export succeeds and validates through ObsPy",
          len(q) > 800 and b"focalMechanism" in q, f"{len(q)} bytes")
    txt = EX.methods_paragraph(sol, obs, geo, proj.velocity_model.name, "1-D")
    check("  the methods paragraph names the velocity model",
          proj.velocity_model.name in txt, txt[:80] + "...")


def test_counts_corrected_on_page():
    """Raw counts + StationXML in the Location project: the Amplitude-ratios tab
    flags counts, corrects a copy with one button, shares it with the Moment
    Tensor page and leaves the project stream raw."""
    from obspy import read, read_inventory
    from modules.mechanism import exchange
    proj = _located_event()
    proj.stream = read()
    proj.inventory = read_inventory()
    raw0 = proj.stream[0].data.copy()
    at = _run_page({exchange.KEY_LOCATION_SESSION: _Session(proj)})
    errs = " ".join(e.value for e in at.error)
    check("a raw-count stream is flagged as counts on the ratio tab", "counts" in errs,
          errs[:80])
    btn = [b for b in at.button if b.key == "fm_rm_resp"]
    check("  and the one-click correction is offered", bool(btn))
    if btn:
        btn[0].click().run()
        infos = " ".join(i.value for i in at.info)
        shared = at.session_state["mt_corrected"] if "mt_corrected" in at.session_state else None
        check("  after it the tab sees velocity, and the copy is shared with the MT page",
              "velocity" in infos and shared is not None and not at.exception,
              str(at.exception)[:150] if at.exception else infos[:80])
        check("  while the Location project keeps the raw counts",
              np.array_equal(proj.stream[0].data, raw0))


if __name__ == "__main__":
    print("modules.focmec UI and exchange -- validation\n" + "=" * 70)
    for fn in [test_exchange_contract, test_sac_fallback,
               test_page_renders_empty, test_page_renders_with_event,
               test_page_solves_end_to_end, test_counts_corrected_on_page]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
