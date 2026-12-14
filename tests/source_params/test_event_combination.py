"""
Event-level source parameters with honest uncertainties
(modules/source_params/event_combination.py).

The central check is COVERAGE on synthetic data with a known truth: the
16-84 % interval must contain the true event value about 68 % of the time and
the 95 % interval about 95 % of the time, for 1 to 10 stations and for
between-station scatter from none to a factor of two.  The naive
inverse-variance mean (within-station uncertainty only) is shown to fail the
same test, which is why it is not used.

Validation run (1000 events per station count):
  68 % interval: 0.67-0.80;  95 % interval: 0.945-0.98;  naive 68 %: 0.15-0.46
  tau recovered to within 0.006 log10 units for tau = 0, 0.1, 0.2, 0.3.

Run:  pytest tests/source_params/test_event_combination.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from modules.source_params.event_combination import (  # noqa: E402
    combine_events, station_records_from_cnn_rows, station_records_from_ibspe_events)


def _synthetic(tau_true, ks, n_per_k, seed=3, param="fc", phase="S"):
    rng = np.random.default_rng(seed)
    rows, truth, eid = [], {}, 0
    for k in ks:
        for _ in range(n_per_k):
            mu = rng.uniform(0.0, 1.2)
            truth[f"E{eid}"] = mu
            for j in range(k):
                s = rng.uniform(0.03, 0.15)
                y = mu + rng.normal(0, tau_true) + rng.normal(0, s)
                rows.append(dict(event=f"E{eid}", phase=phase, station=f"S{j}", param=param,
                                 value=10 ** y, y=y, s=s, flag="", dist_km=50.0))
            eid += 1
    return pd.DataFrame(rows), truth


@pytest.mark.parametrize("tau_true", [0.0, 0.15, 0.3])
def test_intervals_have_their_nominal_coverage(tau_true):
    ks = [1, 2, 3, 5, 10]
    rec, truth = _synthetic(tau_true, ks, n_per_k=300)
    res = combine_events(rec)
    ev = res.events.set_index("event")
    tau_hat = float(np.sqrt(res.pooled[("S", "fc")].tau2))
    assert abs(tau_hat - tau_true) < 0.03
    for k in ks:
        sel = ev[ev.n_stations == k]
        t = np.array([truth[e] for e in sel.index])
        c68 = np.mean((t >= np.log10(sel["fc_Hz_16%"])) & (t <= np.log10(sel["fc_Hz_84%"])))
        c95 = np.mean((t >= np.log10(sel["fc_Hz_2.5%"])) & (t <= np.log10(sel["fc_Hz_97.5%"])))
        # never meaningfully below nominal (3 binomial SE), at most mildly conservative
        assert 0.68 - 3 * 0.027 <= c68 <= 0.88, (k, c68)
        assert 0.95 - 3 * 0.013 <= c95 <= 1.0, (k, c95)


def test_naive_within_station_average_undercovers():
    rec, truth = _synthetic(0.2, [5], n_per_k=300)
    hits = []
    for e, g in rec.groupby("event"):
        w = 1 / g.s ** 2
        m = (w * g.y).sum() / w.sum()
        hits.append(abs(m - truth[e]) <= 1 / np.sqrt(w.sum()))
    assert np.mean(hits) < 0.45          # far below 68 %: why it is not used


def test_single_station_carries_between_station_scatter():
    rec, _ = _synthetic(0.2, [4], n_per_k=200)
    one = pd.DataFrame([dict(event="ONE", phase="S", station="X", param="fc", value=10.0,
                             y=1.0, s=0.05, flag="", dist_km=30.0)])
    res = combine_events(pd.concat([rec, one], ignore_index=True))
    tau2 = res.pooled[("S", "fc")].tau2
    se = res.events.set_index("event").loc["ONE", "fc_Hz_se_log10"]
    assert se == pytest.approx(np.sqrt(0.05 ** 2 + tau2), rel=1e-6)
    assert "single station" in res.events.set_index("event").loc["ONE", "notes"]


def test_mw_interval_is_the_m0_interval_transformed():
    rec, _ = _synthetic(0.1, [3], n_per_k=50, param="M0")
    rec["y"] += 14.0
    rec["value"] = 10 ** rec["y"]
    ev = combine_events(rec).events
    for _, r in ev.iterrows():
        assert r["Mw"] == pytest.approx((2 / 3) * (np.log10(r["M0_Nm"]) - 9.1))
        assert r["Mw_16%"] == pytest.approx((2 / 3) * (np.log10(r["M0_Nm_16%"]) - 9.1))
        assert r["Mw_84%"] == pytest.approx((2 / 3) * (np.log10(r["M0_Nm_84%"]) - 9.1))


def _ibspe_rows(phase="S"):
    rows = []
    for sta, fc, mw, sd, rad in (("A", 3.0, 4.0, 3.0, 500.0), ("B", 3.6, 4.1, 4.2, 420.0),
                                 ("C", 2.5, 3.9, 2.1, 600.0)):
        rows.append({"station": sta, "phase": phase, "event_id": f"{sta}_2019.185.182659_COMPOSITE",
                     "fc_median_Hz": fc, "fc_16%": fc * 0.9, "fc_84%": fc * 1.1,
                     "Mw_median": mw, "Mw_16%": mw - 0.05, "Mw_84%": mw + 0.05,
                     "M0_median_Nm": f"{10 ** (1.5 * mw + 9.1):.3e}",
                     "stress_drop_median_MPa": sd, "stress_drop_16%": sd * 0.7,
                     "stress_drop_84%": sd * 1.4, "radius_median_m": rad, "dist_km": 40.0,
                     "ESS_fc": 800.0, "plausibility_flag": np.nan})
    return rows


def test_tables_written_before_the_new_columns_still_work():
    rec = station_records_from_ibspe_events(pd.DataFrame(_ibspe_rows()))
    m0 = rec[rec.param == "M0"]
    # M0 bounds from the Mw bounds: 0.05 magnitude units = 0.075 log10 M0
    assert np.allclose(m0["s"], 0.075, atol=1e-6)
    rad = rec[rec.param == "radius"]
    fcr = rec[rec.param == "fc"]
    assert np.allclose(rad["s"].values, fcr["s"].values, atol=1e-9)   # radius ~ 1/fc
    assert (rec["flag"] == "").all()                                 # NaN cells are not flags
    ev = combine_events(rec).events
    assert len(ev) == 1 and ev.iloc[0]["n_stations"] == 3
    assert "event" in ev and ev.iloc[0]["event"] == "2019.185.182659"


def test_p_and_s_are_combined_separately():
    df = pd.DataFrame(_ibspe_rows("S") + _ibspe_rows("P"))
    ev = combine_events(station_records_from_ibspe_events(df)).events
    assert sorted(ev["phase"]) == ["P", "S"]


def test_cnn_rows():
    rows = [dict(ok=True, station=s, event_id="X_2019.185.182659", phase="S", distance_km=30.0,
                 fc_hz=fc, sd_log10_fc=0.05, M0=1e15, M0_p16=8e14, M0_p84=1.25e15,
                 radius_m=500.0, radius_p16=450.0, radius_p84=560.0, stress_drop_mpa=3.0,
                 stress_drop_p16=2.0, stress_drop_p84=4.5, fc_outside_band=False)
            for s, fc in (("A", 3.0), ("B", 3.4), ("C", 2.7))]
    ev = combine_events(station_records_from_cnn_rows(rows)).events
    assert len(ev) == 1 and {"Mw", "fc_Hz", "stress_drop_MPa", "radius_m"} <= set(ev.columns)
    assert ev.iloc[0]["fc_Hz_16%"] < ev.iloc[0]["fc_Hz"] < ev.iloc[0]["fc_Hz_84%"]
