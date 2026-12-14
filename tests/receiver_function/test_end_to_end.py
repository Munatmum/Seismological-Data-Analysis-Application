"""
End-to-end acceptance test: the whole workflow on the offline demo project.

Covers the stated acceptance criteria that no unit test can:

  import -> preprocess -> deconvolve -> review -> H-kappa -> export

runs through, the answer matches the crust the demo was built from, nothing lives only
in memory (a fresh RFProject on the same directory sees everything), and re-running the
batch is idempotent.

Marked slow because it does real ObsPy I/O and TauP lookups.

Run:  pytest tests/receiver_function/test_end_to_end.py -v
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.receiver_function.core.batch import (                                # noqa: E402
    DeconvolutionParameters,
    compute_ccp,
    compute_hk,
    export_rfs,
    load_rf_arrays,
    run_batch,
    update_stack_correlations,
)
from modules.receiver_function.core.ccp import CCPParameters                       # noqa: E402
from modules.receiver_function.core.demo_project import DemoSpec, create_demo_project  # noqa: E402
from modules.receiver_function.core.hk import HKParameters                         # noqa: E402
from modules.receiver_function.core.preprocess import PreprocessParameters         # noqa: E402
from modules.receiver_function.core.provenance import reproduce                    # noqa: E402
from modules.receiver_function.core.qc import QCThresholds                         # noqa: E402
from modules.receiver_function.core.rf_db import Decision, RFProject               # noqa: E402

pytestmark = pytest.mark.slow


def _spec() -> DemoSpec:
    # Eight events is enough for a bootstrap and keeps the test to a couple of minutes.
    return DemoSpec(n_events=8, n_bad_events=2, noise=0.015, bad_noise=0.8)


def _preprocess() -> PreprocessParameters:
    return PreprocessParameters(
        remove_response=False,          # the demo waveforms are already ground motion
        target_sampling_rate=20.0,
        bandpass=(0.05, 2.0),
        rotation="ZRT",
        window_start=-10.0,
        window_end=100.0,
    )


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Build the demo project once and run the batch over it."""
    root = tmp_path_factory.mktemp("rf_demo")
    report = create_demo_project(root / "project", _spec())
    project = RFProject(root / "project")

    batch = run_batch(
        project,
        preprocess_params=_preprocess(),
        deconv_params=DeconvolutionParameters(method="iterative", gauss_a=2.5,
                                              tshift=10.0),
        thresholds=QCThresholds(min_snr=1.5, min_variance_reduction=40.0,
                                max_rms_ratio=0.95),
    )
    return {"root": root / "project", "project": project,
            "demo_report": report, "batch": batch}


# ===========================================================================
# Ingest
# ===========================================================================

def test_demo_project_ingests_everything(demo):
    report = demo["demo_report"]
    assert report["n_ingested"] == report["n_files"] > 0
    assert report["n_skipped"] == 0
    counts = report["counts"]
    assert counts["traces"] == report["n_files"]
    assert counts["stations"] == report["n_stations"]


def test_demo_records_its_ground_truth(demo):
    truth = demo["demo_report"]["truth"]
    assert set(truth) == {"XD.DEMO1", "XD.DEMO2"}
    assert truth["XD.DEMO1"]["H_km"] == 32.0
    assert truth["XD.DEMO2"]["H_km"] == 38.0


# ===========================================================================
# Batch: preprocess + deconvolve + QC
# ===========================================================================

def test_batch_produces_receiver_functions(demo):
    batch = demo["batch"]
    assert batch.n_processed > 0, f"nothing processed: {batch.failure_reasons()}"
    assert not batch.failed, f"failures: {batch.failure_reasons()}"
    assert batch.provenance_id is not None


def test_receiver_functions_are_on_disk_and_in_the_catalogue(demo):
    project = demo["project"]
    rows = project.list_rfs(accepted_only=False)
    assert len(rows) == demo["batch"].n_processed
    for row in rows:
        assert os.path.exists(row["path"])
        assert row["dt"] == pytest.approx(0.05)
        assert row["t0"] == pytest.approx(-10.0, abs=1e-6)


def test_noisy_events_are_auto_rejected_by_qc(demo):
    """The demo plants heavy noise on some events; QC must catch at least one."""
    project = demo["project"]
    rejected = [r for r in project.list_rfs(accepted_only=False) if r["accepted"] == 0]
    assert rejected, "QC accepted every trace, including the deliberately bad ones"
    for row in rejected:
        history = project.decision_history(int(row["id"]))
        assert history and history[-1]["actor"] == "auto:qc"
        assert history[-1]["reason"], "a rejection must carry its reason"


def test_direct_arrival_is_at_zero_lag(demo):
    """If preprocessing and the deconvolution time shift agree, the peak sits at t = 0."""
    project = demo["project"]
    matrix, time, rows = load_rf_arrays(project, station="DEMO1", accepted_only=True)
    assert matrix.shape[0] > 0
    for data in matrix:
        assert abs(float(time[int(np.argmax(np.abs(data)))])) < 0.3


# ===========================================================================
# Review
# ===========================================================================

def test_stack_correlations_are_computed_and_stored(demo):
    project = demo["project"]
    correlations = update_stack_correlations(project, station="DEMO1")
    assert correlations
    rows = {str(r["id"]): r for r in project.list_rfs(station="DEMO1",
                                                      accepted_only=False)}
    for rf_id, value in correlations.items():
        assert rows[rf_id]["xcorr_with_stack"] == pytest.approx(value, abs=1e-9)


def test_a_manual_decision_survives_and_is_identifiable(demo):
    project = demo["project"]
    row = project.list_rfs(station="DEMO1", accepted_only=True)[0]
    project.record_decision(Decision(rf_id=int(row["id"]), accepted=False,
                                     reason="manual test", actor="user"))
    assert int(row["id"]) in project.manual_decision_ids()
    # Restore it so the H-kappa test below still has its full gather.
    project.record_decision(Decision(rf_id=int(row["id"]), accepted=True,
                                     reason="restored", actor="user"))
    assert project.list_rfs(station="DEMO1", accepted_only=True)


# ===========================================================================
# H-kappa: the demo must return the crust it was built from
# ===========================================================================

@pytest.mark.parametrize("station,h_true,kappa_true",
                         [("DEMO1", 32.0, 1.74), ("DEMO2", 38.0, 1.78)])
def test_hk_recovers_the_demo_crust(demo, station, h_true, kappa_true):
    project = demo["project"]
    params = HKParameters(h_min=24.0, h_max=48.0, h_step=0.25,
                          k_min=1.62, k_max=1.92, k_step=0.005,
                          vp=round(h_true and 3.55 * 1.74, 3) if False else 6.2,
                          n_bootstrap=120, random_seed=5)
    result, result_id = compute_hk(project, station=station, params=params)

    assert result.n_traces >= 4
    assert result.h == pytest.approx(h_true, abs=3.0), \
        f"{station}: H = {result.h:.2f} km (truth {h_true})"
    assert result.kappa == pytest.approx(kappa_true, abs=0.06), \
        f"{station}: kappa = {result.kappa:.3f} (truth {kappa_true})"
    assert result_id is not None


def test_stored_hk_result_is_reproducible(demo):
    """The 'reproduce result' contract: recompute from the stored parameters and match."""
    project = demo["project"]
    _result, result_id = compute_hk(
        project, station="DEMO1",
        params=HKParameters(h_min=24.0, h_max=48.0, k_min=1.62, k_max=1.92,
                            vp=6.2, n_bootstrap=40, random_seed=5))
    report = reproduce(project, int(result_id))
    assert report["status"] == "reproduced", report.get("differences")


def test_hk_without_ray_parameters_says_so(demo, tmp_path):
    """A clear error beats an empty stack that looks like a null result."""
    project = RFProject(tmp_path / "empty")
    with pytest.raises(ValueError, match="no accepted receiver functions"):
        compute_hk(project, station="NOPE")


# ===========================================================================
# CCP
# ===========================================================================

def test_ccp_volume_builds_and_exports(demo, tmp_path):
    project = demo["project"]
    out = tmp_path / "volume.nc"
    volume, result_id, written = compute_ccp(
        project,
        params=CCPParameters(depth_max=60.0, depth_step=2.0, lat_step=0.1,
                             lon_step=0.1, bin_radius_km=40.0, min_hits=1),
        export_path=str(out),
    )
    assert volume.n_traces > 0
    assert volume.amplitude.shape == (volume.latitude.size, volume.longitude.size,
                                      volume.depth.size)
    assert volume.hits.max() >= 1
    assert result_id is not None
    assert written and os.path.exists(written)

    axis, section = volume.depth_section(along="latitude")
    assert section.shape == (axis.size, volume.depth.size)


# ===========================================================================
# Export and restart safety
# ===========================================================================

def test_export_to_sac_populates_headers(demo, tmp_path):
    from obspy import read

    project = demo["project"]
    report = export_rfs(project, out_dir=str(tmp_path / "sac"), fmt="SAC",
                        station="DEMO1")
    assert report["n_written"] > 0 and not report["failed"]

    trace = read(report["files"][0])[0]
    assert trace.stats.sac.b == pytest.approx(-10.0, abs=1e-3)
    assert trace.stats.sac.baz >= 0.0
    assert trace.stats.sac.user0 > 0.0, "the ray parameter must travel with the trace"


def test_project_survives_a_restart_with_nothing_in_memory(demo):
    """
    The persistence criterion: a brand-new RFProject on the same directory sees every
    trace, receiver function, decision and result.
    """
    original = demo["project"].counts()
    reopened = RFProject(demo["root"]).counts()
    assert reopened == original
    assert reopened["rfs"] > 0 and reopened["results"] > 0 and reopened["decisions"] > 0

    matrix, time, rows = load_rf_arrays(RFProject(demo["root"]), station="DEMO1")
    assert matrix.shape[0] > 0 and time.size > 0 and rows


def test_rerunning_the_batch_is_idempotent(demo):
    """Re-processing must update rows in place, not duplicate them."""
    project = demo["project"]
    before = project.counts()["rfs"]
    again = run_batch(project, preprocess_params=_preprocess(),
                      deconv_params=DeconvolutionParameters(method="iterative",
                                                            gauss_a=2.5, tshift=10.0),
                      thresholds=QCThresholds(min_snr=1.5, min_variance_reduction=40.0,
                                              max_rms_ratio=0.95))
    assert again.n_processed > 0
    assert project.counts()["rfs"] == before


def test_config_snapshot_is_written(demo):
    config = demo["project"].read_config()
    assert "demo_truth" in config
    assert config["demo_truth"]["XD.DEMO1"]["H_km"] == 32.0
