"""Validation of the magnitude suite against synthetic sources."""
import os
import sys
import math
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
# the application root is two levels up (streamlit_app/tests/location)
for _up in (os.path.abspath(os.path.join(_HERE, "..")),
            os.path.abspath(os.path.join(_HERE, "..", ".."))):
    if _up not in sys.path:
        sys.path.insert(0, _up)
from obspy import Stream, Trace, UTCDateTime

from modules.location.velocity import LayeredVelocityModel, model_from_dict
from modules.location.traveltime import Layered1DEngine
from modules.location.datamodel import Origin, Pick, Station
from modules.location.magnitude import (
    MagnitudeConfig, brune_spectrum, fit_source_spectrum,
    geometrical_spreading, compute_mw_spectral, compute_ml, compute_md,
)
from test_locator import MODEL, make_network


def test_geometrical_spreading_homogeneous():
    """In a homogeneous medium the ray-theoretical spreading must equal the
    hypocentral distance."""
    m = LayeredVelocityModel(top_km=[0.0, 500.0], vp_kms=[6.0, 6.0],
                             vs_kms=[3.46, 3.46], name="homogeneous")
    eng = Layered1DEngine(m, depth_max_km=100.0)
    errs = []
    for depth in (3.0, 8.0, 20.0):
        for dlat in (0.05, 0.2, 0.5, 1.0):
            g = geometrical_spreading(eng, "P", 21.0, 40.0, depth,
                                      21.0 + dlat, 40.0, 0.0, mode="ray")
            rel = abs(g["spreading_km"] - g["hypocentral_km"]) / g["hypocentral_km"]
            errs.append(rel)
    print(f"  homogeneous spreading: max relative error {100*max(errs):.3f} %")
    assert max(errs) < 0.02


def test_spectral_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    f = np.logspace(np.log10(0.5), np.log10(30), 60)
    truth = dict(omega0=3.2e-6, fc=4.7, tstar=0.03)
    a = brune_spectrum(f, truth["omega0"], truth["fc"], truth["tstar"])
    a *= 10 ** rng.normal(0, 0.05, f.size)      # 12 % multiplicative scatter
    r = fit_source_spectrum(f, a)
    assert r["ok"]
    print(f"  spectral fit: Omega0 {r['omega0']:.3e} (true {truth['omega0']:.3e}), "
          f"fc {r['fc_hz']:.2f} Hz (true {truth['fc']}), "
          f"t* {r['tstar_s']:.4f} (true {truth['tstar']}), "
          f"rms {r['rms_log10']:.3f} log units")
    assert abs(math.log10(r["omega0"] / truth["omega0"])) < 0.05
    assert abs(math.log10(r["fc_hz"] / truth["fc"])) < 0.10
    assert abs(r["tstar_s"] - truth["tstar"]) < 0.02


def _brune_displacement_trace(omega0, fc, t_arrival, starttime, npts, dt,
                              noise_level, rng, station, channel, tstar=0.0):
    """Far-field Brune displacement pulse u(t) = A t exp(-2 pi fc t), whose
    Fourier transform is A / (2 pi fc + i omega)^2, i.e. an omega-square
    spectrum with plateau A/(2 pi fc)^2 and corner fc."""
    t = np.arange(npts) * dt
    t0 = float(t_arrival - starttime)
    A = omega0 * (2 * math.pi * fc) ** 2
    u = np.where(t >= t0, A * (t - t0) * np.exp(-2 * math.pi * fc * np.maximum(t - t0, 0)), 0.0)
    if tstar > 0:
        # apply the attenuation operator in the frequency domain
        F = np.fft.rfft(u)
        fr = np.fft.rfftfreq(npts, dt)
        F *= np.exp(-math.pi * fr * tstar)
        u = np.fft.irfft(F, n=npts)
    u = u + rng.normal(0, noise_level, npts)
    tr = Trace(data=u.astype(np.float64))
    tr.stats.delta = dt
    tr.stats.starttime = starttime
    tr.stats.station = station
    tr.stats.network = "SY"
    tr.stats.channel = channel
    return tr


def test_mw_end_to_end():
    """Synthesise displacement traces with a known seismic moment and check
    that the module recovers it."""
    m = model_from_dict(MODEL)
    eng = Layered1DEngine(m, depth_max_km=60.0)
    stations = make_network(n=8, radius_km=35.0)
    ot = UTCDateTime("2024-03-11T04:15:22.35Z")
    lat, lon, depth = 21.50, 40.20, 8.0

    target_m0 = 4.0e14          # N m  -> Mw 3.66
    fc = 3.5
    cfg = MagnitudeConfig(compute_mw=True, mw_phase="P", spreading="ray",
                          signal_window_s=6.0, noise_window_s=6.0,
                          fmin_hz=0.5, fmax_hz=25.0, min_snr=3.0,
                          fit_tstar=True)

    rho = float(m.density_at(depth)) * 1000.0
    c = float(m.velocity_at(depth, "P")) * 1000.0

    rng = np.random.default_rng(3)
    dt = 0.01
    npts = 3000
    start = ot - 5.0
    st = Stream()
    picks = []
    for code, sta in sorted(stations.items()):
        a = eng.compute("P", lat, lon, depth, sta.latitude, sta.longitude, sta.elevation_m)
        tt = float(a.time[0])
        g = geometrical_spreading(eng, "P", lat, lon, depth,
                                  sta.latitude, sta.longitude, sta.elevation_m, "ray")
        L = g["spreading_km"] * 1000.0
        # invert the moment relation to get the plateau this station should see
        omega0 = target_m0 * (cfg.radiation_p * cfg.free_surface) / (
            4 * math.pi * rho * c ** 3 * L)
        tr = _brune_displacement_trace(
            omega0, fc, ot + tt, start, npts, dt,
            noise_level=omega0 * 2.0e-3, rng=rng,
            station=code, channel="HHZ", tstar=0.02,
        )
        st += tr
        picks.append(Pick(station=code, network="SY", phase="P",
                          time=ot + tt, uncertainty_s=0.05, channel="HHZ"))

    origin = Origin(latitude=lat, longitude=lon, depth_km=depth, time=ot)
    mag = compute_mw_spectral(st, None, origin, picks, stations, eng, cfg)
    assert mag is not None, "no Mw computed"
    mw_true = (2 / 3) * (math.log10(target_m0) - 9.1)
    print(f"  Mw end-to-end: recovered {mag.value:.3f} +- {mag.uncertainty:.3f} "
          f"from {mag.station_count} stations (true {mw_true:.3f}); "
          f"M0 {mag.moment_nm:.3e} (true {target_m0:.3e}); "
          f"median fc {mag.diagnostics['median_fc_hz']:.2f} Hz (true {fc}); "
          f"scatter {mag.diagnostics['scatter_log10_m0']:.3f} log10 units")
    assert abs(mag.value - mw_true) < 0.15, "Mw bias too large"
    assert mag.diagnostics["scatter_log10_m0"] < 0.15
    assert abs(math.log10(mag.diagnostics["median_fc_hz"] / fc)) < 0.15


def test_ml_and_md_run():
    """ML and Md must produce sensible numbers and honour station corrections."""
    m = model_from_dict(MODEL)
    eng = Layered1DEngine(m, depth_max_km=60.0)
    stations = make_network(n=6, radius_km=30.0)
    ot = UTCDateTime("2024-03-11T04:15:22.35Z")
    lat, lon, depth = 21.50, 40.20, 8.0
    rng = np.random.default_rng(5)
    dt = 0.01
    npts = 6000
    start = ot - 5.0

    st = Stream()
    picks = []
    for code, sta in sorted(stations.items()):
        a = eng.compute("P", lat, lon, depth, sta.latitude, sta.longitude, sta.elevation_m)
        tt = float(a.time[0])
        t = np.arange(npts) * dt
        t0 = float(ot + tt - start)
        env = np.where(t >= t0, np.exp(-(t - t0) / 8.0), 0.0)
        data = env * rng.normal(0, 1.0, npts) * 1e-6 + rng.normal(0, 1e-10, npts)
        for ch in ("HHZ", "HHN", "HHE"):
            tr = Trace(data=data.copy())
            tr.stats.delta = dt
            tr.stats.starttime = start
            tr.stats.station = code
            tr.stats.network = "SY"
            tr.stats.channel = ch
            st += tr
        picks.append(Pick(station=code, network="SY", phase="P",
                          time=ot + tt, uncertainty_s=0.05, channel="HHZ"))

    origin = Origin(latitude=lat, longitude=lon, depth_km=depth, time=ot)
    cfg = MagnitudeConfig()
    ml = compute_ml(st, None, origin, picks, stations, cfg)
    md = compute_md(st, origin, picks, stations, cfg)
    assert ml is not None and np.isfinite(ml.value)
    assert md is not None and np.isfinite(md.value)
    print(f"  ML = {ml.value:.2f} +- {ml.uncertainty:.2f} ({ml.station_count} stations, "
          f"{ml.scale_reference})")
    print(f"  Md = {md.value:.2f} +- {md.uncertainty:.2f} ({md.station_count} stations, "
          f"median duration "
          f"{np.median([s['duration_s'] for s in md.station_magnitudes]):.1f} s)")

    # a +0.3 station correction must shift that station's ML by exactly +0.3
    code = sorted(stations)[0]
    before = [s["value"] for s in ml.station_magnitudes if s["station"] == code][0]
    stations[code].magnitude_corrections = {"ML": 0.3}
    ml2 = compute_ml(st, None, origin, picks, stations, cfg)
    after = [s["value"] for s in ml2.station_magnitudes if s["station"] == code][0]
    assert abs((after - before) - 0.3) < 1e-9
    print("  station correction applied exactly")


if __name__ == "__main__":
    print("Magnitude validation")
    test_geometrical_spreading_homogeneous()
    test_spectral_fit_recovers_parameters()
    test_mw_end_to_end()
    test_ml_and_md_run()
    print("ALL MAGNITUDE TESTS PASSED")
