"""
Tests for single-station IB-SPE attenuation and waveform loading.

1  t*_i = kappa_0 + R_i/(Q beta) for one station (Q is a single-station estimate)
2  K(f) referenced to unity in a low-frequency band
3  t* sampled jointly with (Omega0, fc) for each event
4  corner-frequency residual versus distance + plausibility flags
Run:  python -m pytest -q tests/source_params/test_single_station_attenuation.py   (or python <file>)
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.ibspe import IterativeBayesianInversion, BayesianMCMCConfig
from modules.ibspe.bayesian import run_event_mcmc
from modules.ibspe.distance_diagnostics import fc_distance_diagnostic_single, source_plausibility
from modules.ibspe.models import brune_velocity_spectrum, FREE_SURFACE_AMPLIFICATION

TRUE_KAPPA, TRUE_Q, BETA = 0.035, 300.0, 3.5


def _station_events(n=24, seed=4):
    """One station, events at 5-400 km, t* = kappa_0 + R/(Q beta), Brune sources."""
    rng = np.random.default_rng(seed)
    f = np.arange(0.2, 45.0, 0.1)
    evs, truth = [], {}
    for i in range(n):
        mw = rng.uniform(2.2, 3.8)
        M0 = 10 ** (1.5 * mw + 9.1)
        sd = 10 ** rng.uniform(np.log10(1.0), np.log10(10.0))
        fc = 0.37 * 3500 / ((7 / 16 * M0 / (sd * 1e6)) ** (1 / 3))
        R = float(np.exp(rng.uniform(np.log(5), np.log(400))))
        om = M0 * 0.63 * FREE_SURFACE_AMPLIFICATION / (4 * np.pi * 2700 * 3500 ** 3 * R * 1000)
        t = TRUE_KAPPA + R / (TRUE_Q * BETA)
        v = brune_velocity_spectrum(f, om, fc) * np.exp(-np.pi * f * t) * 10 ** rng.normal(0, 0.05, f.size)
        name = f"EV{i:02d}"
        evs.append({"name": name, "freqs": f, "spec": v, "dist_km": R})
        truth[name] = {"fc": fc, "Mw": mw, "t": t}
    return evs, truth


_RES = {}


def _run(mode):
    if mode not in _RES:
        evs, truth = _station_events()
        eng = IterativeBayesianInversion("S1", evs, phase="S", max_iterations=3, fmax=25.0,
                                         mcmc_config=BayesianMCMCConfig(n_walkers=16, n_steps=500, burn_in=200),
                                         attenuation_model=mode, propagate_t_star_uncertainty=(mode == "distance"))
        _RES[mode] = (eng.run_full_inversion(), truth)
    return _RES[mode]


def test_distance_model_separates_kappa_and_q():
    res, _ = _run("distance")
    assert res.attenuation_model == "distance" and res.kappa0_is_site_only
    assert abs(res.kappa_0_ms - 1000 * TRUE_KAPPA) < 8.0, res.kappa_0_ms
    assert 0.8 < res.Q_station / TRUE_Q < 1.25, res.Q_station


def test_distance_model_keeps_fc_and_stress_drop_physical():
    res, truth = _run("distance")
    df = res.summary_df
    tf = np.array([truth[e]["fc"] for e in df.event_id])
    inb = (tf > 0.8) & (tf < 15)
    lr = np.log(df.fc_median_Hz[inb] / tf[inb])
    mad = 1.4826 * np.median(np.abs(lr - np.median(lr)))
    assert abs(np.median(lr)) < 0.1 and mad < 0.2, (np.median(lr), mad)
    sd = df.stress_drop_median_MPa.astype(float)
    assert sd.between(0.01, 100).mean() > 0.9, sd.describe()
    # no event may be off by more than a factor of 2 in fc
    assert (np.abs(np.log(df.fc_median_Hz[inb] / tf[inb])) < np.log(2.0)).all(), lr.round(2).tolist()


def test_legacy_single_tstar_shows_leakage_and_new_model_removes_it():
    new, _ = _run("distance")
    old, _ = _run("station")
    assert old.distance_diagnostic["c_per_100km"] < -0.1          # fc falls with R
    assert abs(new.distance_diagnostic["c_per_100km"]) < abs(old.distance_diagnostic["c_per_100km"])
    assert new.distance_diagnostic["per_event"]["lnfc_residual_final"].notna().all()
    assert not new.distance_diagnostic["verdict"].startswith(("LEAKAGE", "OVER"))


def test_site_reference_band():
    res, _ = _run("distance")
    band = (res.f_site >= 0.5) & (res.f_site <= 1.5)
    assert abs(np.median(np.log10(res.site_amplification_K[band]))) < 1e-9


def test_event_mcmc_samples_t_star_jointly():
    f = np.linspace(0.5, 30, 200)
    v = brune_velocity_spectrum(f, 1e-6, 4.0) * np.exp(-np.pi * f * 0.05)
    v = v * 10 ** np.random.default_rng(0).normal(0, 0.03, f.size)
    cfg = BayesianMCMCConfig(n_walkers=16, n_steps=500, burn_in=200)
    r = run_event_mcmc("E", f, v, 20.0, config=cfg, t_star_prior=(0.05, 0.01))
    assert r.samples.shape[1] == 3
    assert r.t_star_samples is not None and abs(r.t_star_median - 0.05) < 0.02
    assert abs(np.log(r.fc_median / 4.0)) < 0.25


def test_plausibility_flags():
    df = pd.DataFrame({"fc_median_Hz": [3.0, 24.5, 2.0], "fc_app_pass0_Hz": [2.5, 20.0, 0.5],
                       "stress_drop_median_MPa": [3.0, 400.0, 1.0], "t_star_event_s": [0.05, 0.1, 0.05]})
    fl = source_plausibility(df, fmin=0.4, fmax=25.0)
    assert fl.iloc[0] == ""
    assert "upper band edge" in fl.iloc[1] and "outside" in fl.iloc[1]
    assert fl.iloc[2] == ""                      # a large but physical correction is not flagged


def test_single_station_leakage_regression():
    rng = np.random.default_rng(1)
    n = 40
    mw = rng.uniform(2, 4, n)
    R = rng.uniform(10, 400, n)
    fc = np.exp(3.0 - 0.9 * mw - 0.004 * R + rng.normal(0, 0.05, n))
    df = pd.DataFrame({"event_id": range(n), "fc_median_Hz": fc, "Mw_median": mw, "dist_km": R})
    out = fc_distance_diagnostic_single(df)
    assert out["ci_high"] < 0 and out["verdict"].startswith("LEAKAGE")
    df["fc_median_Hz"] = np.exp(3.0 - 0.9 * mw + rng.normal(0, 0.05, n))
    assert fc_distance_diagnostic_single(df)["verdict"].startswith("OK")


def test_waveform_loader_uses_private_staging_folder():
    page = os.path.join(ROOT, "pages", "2_📊_Source_Parameters.py")
    src = open(page, encoding="utf-8").read()
    assert 'os.path.join(tempfile.gettempdir(), "sp_sac")' not in src
    assert "tempfile.mkdtemp(prefix=\"sp_load_\")" in src and "shutil.rmtree(_stage_root" in src
    assert "_reset_derived_results()" in src


def _qf_events(n=40, q0=250.0, eta=0.5, seed=8):
    rng = np.random.default_rng(seed)
    f = np.arange(0.2, 45.0, 0.1)
    F, S, R = [], [], []
    for i in range(n):
        mw = rng.uniform(2.2, 3.8)
        M0 = 10 ** (1.5 * mw + 9.1)
        fc = 0.37 * 3500 / ((7 / 16 * M0 / (3e6)) ** (1 / 3))
        d = float(np.exp(rng.uniform(np.log(20), np.log(300))))
        om = M0 * 0.63 * 2 / (4 * np.pi * 2700 * 3500 ** 3 * d * 1000)
        v = brune_velocity_spectrum(f, om, fc) * np.exp(-np.pi * f ** (1 - eta) * d / (BETA * q0))
        F.append(f); S.append(v * 10 ** rng.normal(0, 0.05, f.size)); R.append(d)
    return F, S, R


def test_q_from_fc_invariance_constant_q():
    from modules.ibspe.q_invariance import estimate_q_fc_invariance
    F, S, R = _qf_events(eta=0.0, q0=600.0)
    r = estimate_q_fc_invariance(F, S, R, dict(rho=2700, beta=3500, F=0.63, free_surface=2.0), BETA, 0.4, 30.0, n_boot=10)
    assert r["status"] == "ok" and 0.8 < r["Q"] / 600.0 < 1.25, r.get("Q")


def test_frequency_dependent_q_single_station():
    from modules.ibspe.band_attenuation import estimate_q_frequency_dependence
    F, S, R = _qf_events(eta=0.5, q0=250.0)
    r = estimate_q_frequency_dependence(F, S, R, dict(rho=2700, beta=3500, F=0.63, free_surface=2.0), BETA,
                                        0.4, 30.0, n_boot=10)
    assert r["status"] == "ok"
    assert abs(r["eta"] - 0.5) <= 0.2, r["eta"]
    q10 = r["Q0"] * 10 ** r["eta"]
    assert 0.7 < q10 / (250 * 10 ** 0.5) < 1.4, q10


def test_s_window_needs_its_own_pick():
    from obspy import Trace
    from obspy.core import AttribDict
    from modules.source_params.windowing import extract_spectra
    tr = Trace(np.random.default_rng(0).normal(size=6000)); tr.stats.sampling_rate = 100.0
    tr.stats.sac = AttribDict({"b": 0.0, "a": 20.0, "t0": -12345.0})
    assert extract_spectra(tr, "x.sac", phase="S")[1] is None          # no S pick -> skipped
    tr.stats.sac["t0"] = 30.0
    out = extract_spectra(tr, "x.sac", phase="S", win_duration=2.0)
    assert out[1] is not None and out[5] is not None


def test_moment_distance_check_detects_drift():
    from modules.ibspe.moment_distance import moment_distance_check
    rng = np.random.default_rng(0)
    n = 30
    R = rng.uniform(40, 260, n)
    ml = rng.uniform(2, 4, n)
    mw = 0.8 * ml + 0.4 - 0.3 * R / 100 + rng.normal(0, 0.05, n)
    tags = [f"2011.{i + 1:03d}.1200{i % 10:02d}" for i in range(n)]
    df = pd.DataFrame({"event_id": [f"STA_{t}_COMPOSITE" for t in tags], "Mw_median": mw, "dist_km": R})
    out = moment_distance_check(df, dict(zip(tags, ml)), "ML")
    assert out["status"] == "ok" and out["ci_high"] < -0.2 and out["verdict"].startswith("MOMENT")
    flat = mw + 0.3 * R / 100
    df["Mw_median"] = flat
    assert not moment_distance_check(df, dict(zip(tags, ml)), "ML")["verdict"].startswith("MOMENT")


def test_between_station_comparison_finds_a_station_offset():
    from modules.ibspe.station_compare import classify_tables, compare_stations
    rng = np.random.default_rng(1)
    tags = [f"2012.{i + 1:03d}.010203" for i in range(15)]
    rows = []
    for sta, off, dist in (("A", 0.0, 60), ("B", 0.3, 150), ("C", -0.1, 240)):
        for t in tags:
            rows.append(dict(station=sta, event_id=f"{sta}_{t}_COMPOSITE",
                             fc_median_Hz=5 * np.exp(rng.normal(0, 0.1)),
                             Mw_median=3.0 + off + rng.normal(0, 0.05),
                             stress_drop_median_MPa=2 * np.exp(rng.normal(0, 0.2)),
                             dist_km=dist + rng.uniform(-10, 10)))
    stations, events, unknown = classify_tables([("e.csv", pd.DataFrame(rows))])
    assert unknown == [] and len(events) == 45
    res = compare_stations(events)
    assert res["status"] == "ok" and res["n_events"] == 15 and res["n_stations"] == 3
    off = res["offsets"].set_index("station")["d_Mw_median"]
    assert off["B"] > 0.15 > off["C"]
    assert "moment_vs_distance" in res


def test_resolution_status_and_band_limits():
    res, _ = _run("distance")
    assert res.Q_resolution in ("resolved", "resolved (narrow distance range)", "lower_bound")
    assert res.kappa0_resolution in ("resolved", "upper_bound")
    assert res.fmax == 25.0 and res.physics_params.get("kc")
    row = __import__("modules.ibspe.summary_tables", fromlist=["x"]).station_summary_row(res)
    for col in ("Q_resolution", "kappa0_resolution", "tau_t_star_ms", "fmax_Hz"):
        assert col in row.columns


def test_narrow_geometry_reports_bounds():
    """All events beyond 100 km: Q must come back as a lower bound, kappa_0 as an upper bound."""
    rng = np.random.default_rng(5)
    evs, _ = _station_events(n=20, seed=11)
    for e in evs:                      # squeeze the distances into 110-260 km
        e["dist_km"] = float(rng.uniform(110, 260))
    eng = IterativeBayesianInversion("FAR", evs, phase="S", max_iterations=2, fmax=25.0,
                                     mcmc_config=BayesianMCMCConfig(n_walkers=12, n_steps=300, burn_in=120),
                                     attenuation_model="distance", q_bootstrap=15)
    out = eng.run_full_inversion()
    assert out.kappa0_resolution == "upper_bound"
    assert out.Q_resolution in ("lower_bound", "resolved (narrow distance range)")


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} tests passed")
