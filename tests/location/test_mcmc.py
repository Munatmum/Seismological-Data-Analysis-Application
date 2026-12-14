"""Bayesian locator: recovery, convergence and velocity-scale identification."""
import os
import sys
import time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
# the application root is two levels up (streamlit_app/tests/location)
for _up in (os.path.abspath(os.path.join(_HERE, "..")),
            os.path.abspath(os.path.join(_HERE, "..", ".."))):
    if _up not in sys.path:
        sys.path.insert(0, _up)
from obspy import UTCDateTime

from modules.location.velocity import model_from_dict
from modules.location.traveltime import Layered1DEngine
from modules.location.mcmc import BayesianLocator, MCMCConfig
from modules.location.geodesy import geodetic_distance_az
from test_locator import MODEL, make_network, synth_picks


def test_mcmc_recovery():
    m = model_from_dict(MODEL)
    eng = Layered1DEngine(m, depth_max_km=60.0)
    stations = make_network()
    ot = UTCDateTime("2024-03-11T04:15:22.35Z")
    true = (21.46, 40.26, 9.0)
    picks = synth_picks(eng, stations, *true, ot, sigma_s=0.05, seed=11)

    cfg = MCMCConfig(n_chains=6, n_burn=2500, n_samples=6000, thin=4,
                     sigma_model_s=0.0, depth_max_km=40.0, xy_half_width_km=60.0)
    bl = BayesianLocator(picks, stations, eng, cfg)
    t0 = time.time()
    res = bl.run()
    o = bl.to_origin(res)
    el = time.time() - t0

    dh, _a, _b = geodetic_distance_az(true[0], true[1], o.latitude, o.longitude)
    dz = abs(o.depth_km - true[2])
    dt = abs(float(o.time - ot))
    print(f"  MCMC: dh={dh*1000:.0f} m dz={dz*1000:.0f} m dt={dt*1000:.0f} ms  "
          f"ERH={o.erh_km:.2f} ERZ={o.erz_km:.2f} km  acc={res['acceptance_rate']:.2f}  "
          f"maxRhat={np.nanmax(res['rhat']):.3f}  minESS={np.nanmin(res['ess']):.0f}  "
          f"[{el:.1f}s]")
    for nm in ("x_km", "y_km", "depth_km", "t0_s", "ln_alpha_P", "ln_alpha_S", "ln_noise"):
        s = o.diagnostics["parameters"][nm]
        print(f"     {nm:12s} {s['median']:9.4f}  [{s['lower']:9.4f}, {s['upper']:9.4f}]  "
              f"Rhat={s['rhat']:.3f} ESS={s['ess']:.0f}")
    assert dh < 2.0 and dz < 2.0
    assert np.nanmax(res["rhat"]) < 1.15, "chains have not converged"
    assert np.nanmin(res["ess"]) > 100, "effective sample size too small"
    # the hierarchical noise scale should recover sigma = 0.05 s
    lnn = o.diagnostics["parameters"]["ln_noise"]
    assert abs(lnn["median"]) < 0.6


def test_velocity_scale_identification():
    """Locate with a velocity model that is deliberately 4 % too fast; the
    sampler must absorb the error into ln_alpha rather than into depth."""
    m_true = model_from_dict(MODEL)
    eng_true = Layered1DEngine(m_true, depth_max_km=60.0)
    m_wrong = m_true.scaled(vp_factors=np.full(m_true.n_layers, 1.04),
                            vs_factors=np.full(m_true.n_layers, 1.04))
    eng_wrong = Layered1DEngine(m_wrong, depth_max_km=60.0)

    stations = make_network()
    ot = UTCDateTime("2024-03-11T04:15:22.35Z")
    true = (21.50, 40.20, 12.0)
    picks = synth_picks(eng_true, stations, *true, ot, sigma_s=0.03, seed=21)

    cfg = MCMCConfig(n_chains=6, n_burn=2500, n_samples=6000, thin=4,
                     sigma_model_s=0.0, sigma_ln_alpha=0.06,
                     depth_max_km=40.0, xy_half_width_km=60.0)
    bl = BayesianLocator(picks, stations, eng_wrong, cfg)
    res = bl.run()
    o = bl.to_origin(res)
    a = o.diagnostics["parameters"]["ln_alpha_P"]
    dh, _x, _y = geodetic_distance_az(true[0], true[1], o.latitude, o.longitude)
    print(f"  4% too-fast model: recovered ln_alpha_P = {a['median']:+.4f} "
          f"[{a['lower']:+.4f}, {a['upper']:+.4f}] (expected {np.log(1/1.04):+.4f})")
    print(f"     depth {o.depth_km:.2f} km (true {true[2]}), dh {dh:.2f} km, "
          f"ERZ {o.erz_km:.2f} km")
    assert abs(a["median"] - np.log(1 / 1.04)) < 0.03, "velocity scale not recovered"
    assert abs(o.depth_km - true[2]) < 3.0


def test_uncertainty_inflation_with_velocity_prior():
    """A wider velocity prior must produce a wider depth posterior -- the point
    of sampling the velocity model at all."""
    m = model_from_dict(MODEL)
    eng = Layered1DEngine(m, depth_max_km=60.0)
    stations = make_network()
    ot = UTCDateTime("2024-03-11T04:15:22.35Z")
    picks = synth_picks(eng, stations, 21.5, 40.2, 10.0, ot, sigma_s=0.05, seed=31)

    widths = {}
    for s_alpha in (0.001, 0.05):
        cfg = MCMCConfig(n_chains=4, n_burn=2000, n_samples=4000, thin=4,
                         sigma_model_s=0.0, sigma_ln_alpha=s_alpha,
                         depth_max_km=40.0, xy_half_width_km=60.0)
        bl = BayesianLocator(picks, stations, eng, cfg)
        res = bl.run()
        o = bl.to_origin(res)
        widths[s_alpha] = o.erz_km
        print(f"  sigma(ln alpha)={s_alpha:5.3f} -> ERZ = {o.erz_km:.3f} km, "
              f"origin-time sd = {o.time_uncertainty_s:.3f} s")
    assert widths[0.05] > widths[0.001], "velocity uncertainty did not inflate the depth error"


if __name__ == "__main__":
    print("Bayesian (MCMC) locator validation")
    test_mcmc_recovery()
    test_velocity_scale_identification()
    test_uncertainty_inflation_with_velocity_prior()
    print("ALL MCMC TESTS PASSED")
