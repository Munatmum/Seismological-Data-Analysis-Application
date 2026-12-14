"""kappa-distance (Anderson & Hough 1984) across stations: recovery and UI smoke test."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from modules.ibspe.station_compare import kappa_distance, plot_kappa_distance, plot_kappa_by_station  # noqa: E402


def _synthetic(k0=25.0, Q=1000.0, beta=3.5, n=30, noise=2.0, seed=3):
    rng = np.random.default_rng(seed)
    R = rng.uniform(10, 110, n)
    site = rng.normal(0, 5.0, n)
    t = k0 + site + 1000 * R / (Q * beta) + rng.normal(0, noise, n)
    st = pd.DataFrame({"station": [f"S{i:02d}" for i in range(n)], "phase": "S",
                       "attenuation_model": "station", "R_min_km": R - 5, "R_max_km": R + 5,
                       "kappa0_median_ms": t, "kappa0_16%_ms": t - noise, "kappa0_84%_ms": t + noise,
                       "kappa0_is_site_only": False, "n_events": 20})
    return st, site, R


def test_recovers_kappa0_and_Q():
    st, site, R = _synthetic()
    r = kappa_distance(st)
    assert r["status"] == "ok"
    assert abs(r["kappa0_ms"] - 25.0) < 5.0
    assert 600 < r["Q"] < 1800
    assert r["Q_16"] < 1000 < r["Q_84"] or abs(r["Q"] - 1000) < 300
    # site kappa0 = t* - path term, so it correlates with the true site term
    tab = r["table"]
    assert np.corrcoef(tab["site_kappa0_ms"], site + 25)[0, 1] > 0.8


def test_distance_model_station_uses_events_tstar_and_own_values():
    st, _, R = _synthetic(n=12)
    st.loc[0, ["attenuation_model", "Q_median", "Q_16%", "Q_84%", "kappa0_median_ms"]] = ["distance", 800, 600, 1100, 20.0]
    ev = pd.DataFrame({"station": "S00", "event_id": [f"S00_2019.18{i}.000000" for i in range(5)],
                       "dist_km": [20, 30, 40, 50, 60], "t_star_station_s": 0.033,
                       "t_star_event_s": [0.030, 0.032, 0.033, 0.034, 0.036]})
    r = kappa_distance(st, ev)
    row = r["table"].set_index("station").loc["S00"]
    assert abs(row["t_star_ms"] - 33.0) < 1e-6 and row["R_median_km"] == 40
    assert row["own_kappa0_ms"] == 20.0 and row["own_Q"] == 800
    assert row["t_star_16_ms"] < 33 < row["t_star_84_ms"]


def test_no_slope_is_flagged_as_bound():
    st, _, _ = _synthetic(Q=1e9, noise=4.0, n=10)
    r = kappa_distance(st)
    assert r["p_value"] > 0.01 or r["Q"] > 5000


def test_too_few():
    st, _, _ = _synthetic(n=3)
    assert kappa_distance(st)["status"] == "too_few"


def test_figures_draw():
    import matplotlib
    matplotlib.use("Agg")
    st, _, _ = _synthetic()
    st.loc[:4, "attenuation_model"] = "distance"
    st.loc[:4, "kappa0_is_site_only"] = True
    st.loc[:4, "Q_median"] = 900.0
    f = plot_kappa_distance(kappa_distance(st))
    assert len(f.axes) == 2
    g = plot_kappa_by_station(st)
    assert "whole-path" in g.axes[0].get_title()


def test_ui_block():
    from streamlit.testing.v1 import AppTest
    os.environ["KD_ROOT"] = ROOT

    def page():
        import sys as _s
        import os as _o
        _s.path.insert(0, _o.environ["KD_ROOT"])
        import numpy as _np
        import pandas as _pd
        from modules.ibspe.ui import _render_kappa_distance
        rng = _np.random.default_rng(1)
        R = rng.uniform(10, 110, 20)
        t = 25 + 1000 * R / (1000 * 3.5) + rng.normal(0, 3, 20)
        stdf = _pd.DataFrame({"station": [f"S{i}" for i in range(20)], "attenuation_model": "station",
                              "R_min_km": R - 3, "R_max_km": R + 3, "kappa0_median_ms": t,
                              "kappa0_16%_ms": t - 2, "kappa0_84%_ms": t + 2})
        _render_kappa_distance(stdf, _pd.DataFrame())

    at = AppTest.from_function(page, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    assert "Regional κ0" in labels and "Regional Q" in labels
