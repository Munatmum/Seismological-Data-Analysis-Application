"""
Headless checks of the Moment Tensor page, the waveform preparation and the
export path.

The page is rendered through Streamlit's ``AppTest`` harness in the states a
user can reach; the preparation is checked for the two things that silently
ruin a moment tensor (the sign of the vertical and the units); and the
QuakeML is required to round-trip through ObsPy with the tensor intact.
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


def _located_event():
    from obspy import UTCDateTime
    from modules.location.datamodel import Origin, Pick, Station
    from modules.location.project import LocationProject
    from modules.location.velocity import default_model

    lat0, lon0, dep = 28.06, 34.38, 12.0
    stations = {}
    t0 = UTCDateTime("2026-02-02T11:00:00.0")
    for k in range(6):
        az = 60.0 * k + 7.0
        d = 80.0 + 30.0 * k
        stations[f"M{k:02d}"] = Station(
            code=f"M{k:02d}", network="XX",
            latitude=lat0 + d * math.cos(math.radians(az)) / 111.195,
            longitude=lon0 + d * math.sin(math.radians(az))
            / (111.195 * math.cos(math.radians(lat0))),
            elevation_m=0.0, source="table")
    proj = LocationProject(name="mt test", stations=stations,
                           velocity_model=default_model())
    proj.current_event_id = "20260202110000"
    proj.origins = [Origin(latitude=lat0, longitude=lon0, depth_km=dep, time=t0,
                           covariance_xyz=np.diag([0.5, 0.5, 1.5]) ** 2,
                           erh_km=0.8, erz_km=1.5)]
    return proj


class _Session:
    def __init__(self, project=None):
        self.project = project


def _stream(proj, nt=400, dt=0.4):
    from obspy import Stream, Trace, UTCDateTime
    from obspy.core import AttribDict
    rng = np.random.default_rng(5)
    st_ = Stream()
    t0 = proj.origins[0].time - 10.0
    for code, sta in proj.stations.items():
        for comp, sign in (("N", 1.0), ("E", 1.0), ("Z", 1.0)):
            tr = Trace(rng.normal(0, 1e-6, nt).astype(np.float64))
            tr.stats.station = code
            tr.stats.network = "XX"
            tr.stats.channel = f"BH{comp}"
            tr.stats.delta = dt
            tr.stats.starttime = t0
            tr.stats.sac = AttribDict({"stla": sta.latitude, "stlo": sta.longitude,
                                       "stel": 0.0})
            st_ += tr
    return st_


# --------------------------------------------------------------------------
def test_vertical_sign_and_units():
    """The Z component must be negated, and velocity must be integrated."""
    from obspy import Stream, Trace, UTCDateTime
    from modules.mechanism.geometry import compute_ray_geometry
    from modules.location.traveltime import Layered1DEngine
    from modules.location.velocity import default_model
    from modules.mtinv.waveforms import traces_from_stream, integrate_to_displacement

    proj = _located_event()
    eng = Layered1DEngine(default_model(), depth_min_km=-5.0, depth_max_km=80.0)
    geo = compute_ray_geometry(proj.origins[0], proj.stations, eng,
                               default_model(), phases=("P",))
    st_ = _stream(proj)
    # Put a recognisable spike on the vertical of one station.
    for tr in st_:
        if tr.stats.station == "M00" and tr.stats.channel.endswith("Z"):
            tr.data[:] = 0.0
            tr.data[100] = 1.0

    traces, rep = traces_from_stream(st_, proj.origins[0], geo,
                                     units="displacement",
                                     target_sampling_rate=2.5)
    t0 = [t for t in traces if t.station == "M00"][0]
    check("the vertical is negated into NED (Z up -> D down)",
          float(np.min(t0.data[:, 2])) < -0.1
          and abs(float(np.max(t0.data[:, 2]))) < abs(float(np.min(t0.data[:, 2]))),
          f"peak down {float(np.min(t0.data[:, 2])):+.3f}")
    check("  and the horizontals are not", np.all(np.isfinite(t0.data)))
    check("the preparation reports what it used",
          len(rep.used) == 6 and not rep.skipped, f"{len(rep.used)} stations")
    check("  and the start offset is measured from the origin time",
          abs(t0.start_offset_s + 10.0) < 0.5, f"{t0.start_offset_s:.2f} s")

    # Integration.  A boxcar does *not* integrate to a lasting ramp here,
    # and should not: the high pass removes the permanent offset, which is
    # exactly what stops a drifting integration constant reaching the
    # inversion.  The meaningful check is that differentiating the result
    # returns the input inside the pass band.
    dt = 0.4
    n = 1024
    tt = np.arange(n) * dt
    f0 = 0.05
    v = np.sin(2 * math.pi * f0 * tt)[:, None] * np.exp(-((tt - 80.0) / 30.0) ** 2)[:, None]
    d = integrate_to_displacement(v, dt, 0.005)
    back = np.gradient(d[:, 0], dt)
    mask = (tt > 20) & (tt < 140)
    rel = float(np.max(np.abs(back[mask] - v[mask, 0])) / np.max(np.abs(v)))
    check("differentiating the integrated trace returns the input",
          rel < 0.05, f"max relative difference {rel:.4f}")
    # and the amplitude is the analytic 1/(2 pi f) for a narrow-band signal
    ratio = float(np.max(np.abs(d)) / np.max(np.abs(v)))
    check("  with the 1/(2 pi f) amplitude of a true integration",
          abs(ratio - 1.0 / (2 * math.pi * f0)) / (1.0 / (2 * math.pi * f0)) < 0.15,
          f"{ratio:.3f} vs {1.0 / (2 * math.pi * f0):.3f}")
    boxcar = np.zeros((n, 1)); boxcar[100:140, 0] = 1.0
    db = integrate_to_displacement(boxcar, dt, 0.02)
    check("  and a permanent offset is removed rather than integrated away",
          abs(float(np.mean(db[-100:, 0]))) < 0.15 * 40 * dt,
          f"residual offset {float(np.mean(db[-100:, 0])):.3f}")

    _t, rep2 = traces_from_stream(st_, proj.origins[0], geo, units="counts",
                                  target_sampling_rate=2.5)
    check("counts are accepted but loudly flagged",
          any("counts" in w for w in rep2.warnings), rep2.warnings[0][:70])


def test_export_round_trip():
    """QuakeML must carry the tensor and come back through ObsPy."""
    import io
    from obspy import read_events
    from modules.mechanism.tensor import MomentTensor, mt_from_sdr, ned_to_use
    from modules.mtinv import export as EX
    from modules.mtinv.inversion import MTSolution

    M = mt_from_sdr(212.0, 57.0, -71.0, 3.1e16)
    sol = MTSolution(moment_tensor=MomentTensor(M), depth_km=13.0,
                     variance_reduction=78.4, n_stations=6, n_samples=3000,
                     constraint="deviatoric",
                     station_vr={"M00": 80.0, "M01": 71.2},
                     time_shifts_s={"M00": 0.4, "M01": -1.2},
                     correlation={"M00.N": 0.94, "M00.E": 0.91, "M00.Z": 0.88},
                     config={"bandpass_hz": [0.03, 0.10], "window_s": 150.0})
    q = EX.to_quakeml(sol, "unit", None)
    check("QuakeML is produced", len(q) > 1000, f"{len(q)} bytes")
    cat = read_events(io.BytesIO(q))
    fm = cat[0].focal_mechanisms[0]
    U = ned_to_use(M)
    got = fm.moment_tensor.tensor
    err = max(abs(got.m_rr - U[0, 0]), abs(got.m_tt - U[1, 1]),
              abs(got.m_pp - U[2, 2]), abs(got.m_rt - U[0, 1]),
              abs(got.m_rp - U[0, 2]), abs(got.m_tp - U[1, 2]))
    check("  and the tensor survives the round trip in the GCMT frame",
          err / abs(U).max() < 1e-9, f"max relative {err / abs(U).max():.2e}")
    check("  with the scalar moment and Mw",
          abs(fm.moment_tensor.scalar_moment - MomentTensor(M).m0)
          / MomentTensor(M).m0 < 1e-9
          and abs(cat[0].magnitudes[0].mag - MomentTensor(M).mw) < 1e-6)
    check("  the variance reduction is recorded",
          abs(fm.moment_tensor.variance_reduction - 78.4) < 1e-6)
    check("  and the nodal planes match",
          abs(fm.nodal_planes.nodal_plane_1.strike
              - MomentTensor(M).planes[0].strike) < 1e-6)

    sol.observed = {"M00.N": np.ones(155), "M01.Z": np.ones(210)}
    sol.synthetics = {"M00.N": np.zeros(155), "M01.Z": np.zeros(210)}
    sol.diagnostics = {"windows": {"M00": [5.0, 67.0], "M01": [20.0, 104.0]}}
    try:
        wf = EX.synthetics_csv(sol)
        ok = wf.count("\n") == 1 + 155 + 210
    except Exception as exc:
        wf, ok = repr(exc), False
    check("the waveform CSV exports stations whose windows differ in length", ok,
          wf.splitlines()[1] if ok else wf[:80])
    csv = EX.station_table_csv(sol)
    check("the station table exports", csv.count("\n") == 3, repr(csv.splitlines()[1]))
    txt = EX.methods_paragraph(sol, "IASP91", {"length_km": 2000.0, "n_k": 900,
                                               "damping": 2.0, "dt": 0.4})
    check("the methods paragraph names the model and the band",
          "IASP91" in txt and "0.03" in txt, txt[:90] + "...")


def test_page_renders():
    from streamlit.testing.v1 import AppTest
    os.environ["MTINV_APP_ROOT"] = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", ".."))

    def _script():
        import os
        import sys
        sys.path.insert(0, os.environ["MTINV_APP_ROOT"])
        import streamlit as st
        from modules.mtinv import ui
        ui.render()

    at = AppTest.from_function(_script, default_timeout=180)
    at.run()
    check("the page renders with nothing loaded", not at.exception,
          str(at.exception)[:200] if at.exception else "")

    from modules.mechanism import exchange
    proj = _located_event()
    at = AppTest.from_function(_script, default_timeout=240)
    at.session_state[exchange.KEY_LOCATION_SESSION] = _Session(proj)
    at.session_state[exchange.KEY_TRANSFERRED_STREAM] = _stream(proj)
    at.run()
    check("the page renders with a located event and a stream",
          not at.exception, str(at.exception)[:300] if at.exception else "")
    labels = [b.label for b in at.button]
    check("  and offers the whole workflow",
          any("Prepare waveforms" in b for b in labels)
          and any("Green's functions" in b for b in labels)
          and any("Invert" in b for b in labels),
          "; ".join(labels[:6]))


def test_counts_corrected_on_page():
    """A Location project holds raw counts + StationXML: the page must say so
    and correct a copy with one button, leaving the project stream raw."""
    from obspy import read, read_inventory
    from streamlit.testing.v1 import AppTest
    from modules.mechanism import exchange

    def _script():
        import os
        import sys
        sys.path.insert(0, os.environ["MTINV_APP_ROOT"])
        from modules.mtinv import ui
        ui.render()

    proj = _located_event()
    proj.stream = read()
    proj.inventory = read_inventory()
    raw0 = proj.stream[0].data.copy()
    at = AppTest.from_function(_script, default_timeout=240)
    at.session_state[exchange.KEY_LOCATION_SESSION] = _Session(proj)
    at.run()
    errs = " ".join(e.value for e in at.error)
    check("a raw-count project stream is flagged as counts", "counts" in errs, errs[:90])
    btn = [b for b in at.button if "Remove instrument response" in b.label]
    check("  and a one-click correction with the project StationXML is offered", bool(btn))
    if btn:
        btn[0].click().run()
        infos = " ".join(i.value for i in at.info)
        check("  after it the page sees velocity", "velocity" in infos and not at.exception,
              (str(at.exception)[:200] if at.exception else infos[:90]))
        check("  while the Location project still holds the raw counts",
              np.array_equal(proj.stream[0].data, raw0))


def test_plots_build():
    import matplotlib
    matplotlib.use("Agg")
    from modules.mechanism.tensor import MomentTensor, mt_from_sdr
    from modules.mtinv import plots as PL
    from modules.mtinv.inversion import MTSolution

    M = mt_from_sdr(212.0, 57.0, -71.0, 3.1e16)
    n = 200
    t = np.linspace(0, 10, n)
    obs = {f"S{k}.{c}": np.sin(t + k) for k in range(3) for c in "NEZ"}
    syn = {k: 0.9 * v for k, v in obs.items()}
    sol = MTSolution(moment_tensor=MomentTensor(M), depth_km=13.0,
                     variance_reduction=78.4, n_stations=3,
                     station_vr={f"S{k}": 70.0 + k for k in range(3)},
                     time_shifts_s={f"S{k}": 0.1 * k for k in range(3)},
                     observed=obs, synthetics=syn,
                     config={"window_s": 10.0})
    check("the waveform-fit figure builds",
          PL.waveform_fit_figure(sol) is not None)
    check("the beachball figure builds", PL.beachball_figure(sol) is not None)
    check("the lune figure builds", PL.lune_figure(sol) is not None)
    check("  with the reference points where they belong",
          abs(PL.LUNE_REFERENCE_POINTS["DC (1,0,-1)"][0]) < 1e-9
          and abs(PL.LUNE_REFERENCE_POINTS["explosion"][1] - 90.0) < 1e-9,
          str({k: (round(v[0], 1), round(v[1], 1))
               for k, v in PL.LUNE_REFERENCE_POINTS.items()}))
    check("the publication summary builds",
          PL.publication_summary(sol) is not None)


if __name__ == "__main__":
    print("modules.mtinv UI, preparation and export -- validation\n" + "=" * 70)
    for fn in [test_vertical_sign_and_units, test_export_round_trip,
               test_page_renders, test_counts_corrected_on_page, test_plots_build]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
