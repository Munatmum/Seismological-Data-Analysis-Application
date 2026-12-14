"""RF 'Save all results': every file is written for a processed demo station."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from modules.receiver_function.core.batch import DeconvolutionParameters, run_batch  # noqa: E402
from modules.receiver_function.core.demo_project import DemoSpec, create_demo_project  # noqa: E402
from modules.receiver_function.core.hk import HKParameters                        # noqa: E402
from modules.receiver_function.core.preprocess import PreprocessParameters        # noqa: E402
from modules.receiver_function.core.qc import QCThresholds                        # noqa: E402
from modules.receiver_function.core.rf_db import RFProject                        # noqa: E402
from modules.mechanism.bulk_save import write_items, planned_names  # noqa: E402
from modules.receiver_function.ui import bulk as rf_bulk                          # noqa: E402


@pytest.fixture(scope="module")
def proj(tmp_path_factory):
    root = tmp_path_factory.mktemp("rfb") / "project"
    create_demo_project(root, DemoSpec(n_events=8, n_bad_events=1, noise=0.015, bad_noise=0.8))
    p = RFProject(root)
    run_batch(p, preprocess_params=PreprocessParameters(
        remove_response=False, target_sampling_rate=20.0, bandpass=(0.05, 2.0), rotation="ZRT",
        window_start=-10.0, window_end=100.0),
        deconv_params=DeconvolutionParameters(method="iterative", gauss_a=2.5, tshift=10.0),
        thresholds=QCThresholds(min_snr=1.5, min_variance_reduction=40.0, max_rms_ratio=0.95))
    return p


def test_station_folder(proj, tmp_path):
    hp = HKParameters(h_min=20, h_max=50, h_step=0.5, k_min=1.6, k_max=1.9, k_step=0.01, vp=6.3)
    items = rf_bulk.build_items(proj, "XD", "DEMO1", "iterative", 2.5, hk_params=hp)
    assert not [it for it in items if it.get("skip")], [it.get("skip") for it in items]
    out = write_items(str(tmp_path / "XD.DEMO1"), items)
    assert not out["skipped"], out["skipped"]
    w = set(out["written"])
    for f in ["XD.DEMO1_rf_metadata.csv", "XD.DEMO1_rf_accepted.npz", "XD.DEMO1_rf_stack.csv",
              "XD.DEMO1_rf_gather_baz.png", "XD.DEMO1_rf_gather_rayp.pdf", "XD.DEMO1_rf_stack.png",
              "XD.DEMO1_rf_coverage.pdf", "XD.DEMO1_hk_result.csv", "XD.DEMO1_hk_grid.npz",
              "XD.DEMO1_hk_stack.png", "XD.DEMO1_rf_methods.txt"]:
        assert f in w, f
    sac = [x for x in w if x.startswith("SAC")]
    assert len(sac) >= 3
    z = np.load(tmp_path / "XD.DEMO1" / "XD.DEMO1_rf_accepted.npz")
    assert z["rf"].shape[0] == len(sac)
    import pandas as pd
    hk = pd.read_csv(tmp_path / "XD.DEMO1" / "XD.DEMO1_hk_result.csv")
    assert 25 < hk["H_km"][0] < 40 and "computed at save time" in hk["source"][0]
    meta = pd.read_csv(tmp_path / "XD.DEMO1" / "XD.DEMO1_rf_metadata.csv")
    assert meta["distance_deg"].notna().all()
    from obspy import read
    tr = read(str(tmp_path / "XD.DEMO1" / sac[0]))[0]
    assert tr.stats.sac.gcarc > 0                      # GCARC now filled (was -12345)
    assert os.path.exists(tmp_path / "XD.DEMO1" / "XD.DEMO1_export_manifest.csv")


def test_session_hk_is_used_and_no_rfs_is_skipped(proj, tmp_path):
    fake = {"row": {"station": "XD.DEMO2", "H_km": 38.0, "H_lo": 37, "H_hi": 39, "kappa": 1.75,
                    "kappa_lo": 1.7, "kappa_hi": 1.8, "n_rfs": 5, "w1": .7, "w2": .2, "w3": .1,
                    "method": "iterative", "gauss_a": 2.5},
            "h_axis": np.linspace(20, 50, 31), "k_axis": np.linspace(1.6, 1.9, 31),
            "stack": np.random.rand(31, 31), "h": 38.0, "k": 1.75, "h_ci": (37, 39),
            "k_ci": (1.7, 1.8), "n": 5, "vp": 6.3, "warnings": []}
    items = rf_bulk.build_items(proj, "XD", "DEMO2", "iterative", 2.5, hk_session=fake)
    out = write_items(str(tmp_path / "d2"), items)
    import pandas as pd
    assert "tab 4" in pd.read_csv(tmp_path / "d2" / "XD.DEMO2_hk_result.csv")["source"][0]
    items = rf_bulk.build_items(proj, "XD", "DEMO1", "iterative", 9.9)
    skipped = [it["name"] for it in items if it.get("skip")]
    assert "SAC" in skipped and "XD.DEMO1_hk_stack" in skipped
    assert "XD.DEMO1_rf_metadata.csv" not in planned_names([]) 


def test_project_table(proj):
    from modules.receiver_function.core.batch import compute_hk
    compute_hk(proj, "DEMO1", HKParameters(h_min=20, h_max=50, h_step=0.5, k_min=1.6, k_max=1.9,
                                           k_step=0.01, vp=6.3),
               method="iterative", gauss_a=2.5, network="XD", store=True)
    t = rf_bulk.project_hk_table(proj)
    assert "DEMO1" in t and "H_km" in t
