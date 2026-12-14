"""
Tests for the project catalogue and the import contract.

These cover the acceptance criteria that are about persistence rather than physics:
nothing lives only in memory, a restart loses nothing, a re-run of an interrupted
ingest resumes cleanly, and a manual decision survives an automatic sweep.

Run:  pytest tests/receiver_function/test_rf_db_and_import.py -v
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.receiver_function.core.provenance import (                        # noqa: E402
    MODULE_VERSION,
    compare_payloads,
    hash_inputs,
    register_reproducer,
    reproduce,
)
from modules.receiver_function.core.rf_db import (                             # noqa: E402
    SCHEMA_VERSION,
    Decision,
    QCFlag,
    RFProject,
    RFRecord,
    TraceRecord,
    connect,
)
from modules.receiver_function.core.rf_import import (                         # noqa: E402
    ingest_trace_bundle,
    validate_bundle,
    write_manifest,
)


@pytest.fixture()
def project(tmp_path) -> RFProject:
    return RFProject(tmp_path / "proj")


def _trace(net="XX", sta="ABC", event="EV1", **kw) -> TraceRecord:
    base = dict(network=net, station=sta, event_id=event, path=f"/tmp/{event}.mseed",
                sampling_rate=20.0, npts=2600, baz=123.4, rayp=0.061, magnitude=6.2)
    base.update(kw)
    return TraceRecord(**base)


# ===========================================================================
# Project layout and schema
# ===========================================================================

def test_project_creates_the_documented_layout(tmp_path):
    proj = RFProject(tmp_path / "p")
    for path in (proj.paths.waveforms, proj.paths.rf, proj.paths.exports, proj.paths.cache):
        assert path.is_dir(), f"{path} was not created"
    assert proj.paths.catalog.exists()


def test_schema_version_is_stamped(tmp_path):
    proj = RFProject(tmp_path / "p")
    with connect(proj.paths.catalog) as conn:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION


def test_foreign_keys_are_enforced(tmp_path):
    """A receiver function must not be able to reference a trace that does not exist."""
    proj = RFProject(tmp_path / "p")
    with pytest.raises(sqlite3.IntegrityError):
        with connect(proj.paths.catalog) as conn:
            conn.execute(
                "INSERT INTO rfs (trace_id, method, gauss_a, component, path, dt, npts,"
                " t0, accepted, created_at) VALUES (9999,'iterative',2.5,'R','x',0.05,"
                "100,0.0,1,'now')")


def test_refuses_to_open_a_newer_schema(tmp_path):
    proj = RFProject(tmp_path / "p")
    with connect(proj.paths.catalog) as conn:
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION + 5}")
    with pytest.raises(RuntimeError, match="Upgrade the application"):
        with connect(proj.paths.catalog):
            pass


def test_reopening_a_project_preserves_everything(tmp_path):
    """The restart-safety criterion: close, reopen, nothing lost."""
    root = tmp_path / "p"
    first = RFProject(root)
    trace_id = first.add_trace(_trace())
    first.add_rf(RFRecord(trace_id=trace_id, method="iterative", gauss_a=2.5,
                          path="rf/x.pkl", dt=0.05, npts=1024, baz=123.4, rayp=0.061))
    first.store_result("hk", {"H": 35.0, "kappa": 1.75}, {"vp": 6.3})
    del first

    second = RFProject(root)
    counts = second.counts()
    assert counts["traces"] == 1 and counts["rfs"] == 1 and counts["results"] == 1
    assert second.list_rfs()[0]["method"] == "iterative"


# ===========================================================================
# Rows
# ===========================================================================

def test_add_trace_creates_station_and_event_rows(project):
    project.add_trace(_trace())
    counts = project.counts()
    assert counts["stations"] == 1 and counts["events"] == 1 and counts["traces"] == 1


def test_re_adding_a_trace_updates_rather_than_duplicates(project):
    a = project.add_trace(_trace())
    b = project.add_trace(_trace(path="/tmp/new.mseed", baz=200.0))
    assert a == b, "the same station/event pair must map to one row"
    assert project.counts()["traces"] == 1
    row = project.list_traces()[0]
    assert row["path"] == "/tmp/new.mseed" and row["baz"] == pytest.approx(200.0)


def test_upsert_does_not_erase_existing_geometry_with_nulls(project):
    project.add_trace(_trace())
    project.add_trace(_trace(baz=None, rayp=None))
    row = project.list_traces()[0]
    assert row["baz"] == pytest.approx(123.4), "a later NULL must not wipe a known value"
    assert row["rayp"] == pytest.approx(0.061)


def test_list_traces_filters(project):
    project.add_trace(_trace(sta="ABC", event="E1"))
    project.add_trace(_trace(sta="DEF", event="E2"))
    assert len(project.list_traces()) == 2
    assert len(project.list_traces(station="ABC")) == 1
    assert len(project.list_traces(status="preprocessed")) == 0


def test_rf_uniqueness_is_per_method_and_gauss(project):
    tid = project.add_trace(_trace())
    common = dict(trace_id=tid, path="x", dt=0.05, npts=1024)
    a = project.add_rf(RFRecord(method="iterative", gauss_a=2.5, **common))
    b = project.add_rf(RFRecord(method="iterative", gauss_a=1.0, **common))
    c = project.add_rf(RFRecord(method="waterlevel", gauss_a=2.5, **common))
    d = project.add_rf(RFRecord(method="iterative", gauss_a=2.5, **common))
    assert len({a, b, c}) == 3, "different method/width combinations are different rows"
    assert d == a, "the same combination must update in place"


def test_station_listing_counts_traces_and_rfs(project):
    tid = project.add_trace(_trace())
    project.add_rf(RFRecord(trace_id=tid, method="iterative", gauss_a=2.5,
                            path="x", dt=0.05, npts=1024))
    row = project.list_stations()[0]
    assert row["n_traces"] == 1 and row["n_rfs"] == 1


# ===========================================================================
# Decisions: the audit trail
# ===========================================================================

def _rf_id(project) -> int:
    tid = project.add_trace(_trace())
    return project.add_rf(RFRecord(trace_id=tid, method="iterative", gauss_a=2.5,
                                   path="x", dt=0.05, npts=1024))


def test_decision_updates_state_and_appends_to_the_log(project):
    rf_id = _rf_id(project)
    project.record_decision(Decision(rf_id, accepted=False, reason="noisy", actor="user"))
    assert project.list_rfs()[0]["accepted"] == 0
    history = project.decision_history(rf_id)
    assert len(history) == 1 and history[0]["reason"] == "noisy"


def test_decision_history_is_append_only(project):
    rf_id = _rf_id(project)
    project.record_decision(Decision(rf_id, False, "noisy", "user"))
    project.record_decision(Decision(rf_id, True, "reinstated", "auto:threshold"))
    history = project.decision_history(rf_id)
    assert len(history) == 2, "an earlier decision must remain visible"
    assert [h["actor"] for h in history] == ["user", "auto:threshold"]
    assert project.list_rfs()[0]["accepted"] == 1, "current state is the latest decision"


def test_manual_decisions_are_identifiable(project):
    a = _rf_id(project)
    tid = project.add_trace(_trace(event="EV2"))
    b = project.add_rf(RFRecord(trace_id=tid, method="iterative", gauss_a=2.5,
                                path="y", dt=0.05, npts=1024))
    project.record_decision(Decision(a, False, "by hand", "user"))
    project.record_decision(Decision(b, False, "rule", "auto:threshold"))
    assert project.manual_decision_ids() == {a}


def test_bulk_decisions_apply_in_one_transaction(project):
    ids = []
    for i in range(5):
        tid = project.add_trace(_trace(event=f"EV{i}"))
        ids.append(project.add_rf(RFRecord(trace_id=tid, method="iterative", gauss_a=2.5,
                                           path=f"p{i}", dt=0.05, npts=1024)))
    n = project.record_decisions([Decision(i, False, "batch", "auto:threshold") for i in ids])
    assert n == 5
    assert all(r["accepted"] == 0 for r in project.list_rfs())
    assert len(project.list_rfs(accepted_only=True)) == 0


# ===========================================================================
# QC flags and results
# ===========================================================================

def test_qc_flags_round_trip(project):
    tid = project.add_trace(_trace())
    project.add_qc_flags([
        QCFlag("trace", tid, "SNR_LOW", passed=False, value=1.2, detail="low"),
        QCFlag("trace", tid, "COMPONENTS_OK", passed=True, value=3.0),
    ])
    assert len(project.list_qc_flags("trace", tid)) == 2
    failed = project.list_qc_flags("trace", tid, failed_only=True)
    assert len(failed) == 1 and failed[0]["code"] == "SNR_LOW"
    assert failed[0]["value"] == pytest.approx(1.2)


def test_results_store_payload_and_params_separately(project):
    rid = project.store_result("hk", {"H": 35.0, "kappa": 1.75},
                               {"vp": 6.3, "w1": 0.7}, label="ABC")
    row = project.get_result(rid)
    assert row["payload"]["H"] == 35.0
    assert row["params"]["vp"] == 6.3
    assert row["kind"] == "hk" and row["label"] == "ABC"


def test_config_snapshot_round_trips(project):
    project.write_config({"deconv": {"method": "iterative", "gauss_a": 2.5}})
    loaded = project.read_config()
    assert loaded["deconv"]["gauss_a"] == 2.5
    assert "_written_at" in loaded and loaded["_schema_version"] == SCHEMA_VERSION


# ===========================================================================
# Provenance and reproduction
# ===========================================================================

def test_hash_is_stable_and_discriminating():
    a = np.arange(10.0)
    assert hash_inputs(a) == hash_inputs(np.arange(10.0))
    assert hash_inputs(a) != hash_inputs(a + 1e-12)
    assert hash_inputs({"x": 1, "y": 2}) == hash_inputs({"y": 2, "x": 1})
    assert hash_inputs("ab", "c") != hash_inputs("a", "bc")


def test_provenance_round_trip(project):
    pid = project.record_provenance("m", "f", MODULE_VERSION, {"a": 1, "b": [1, 2]}, "abc")
    row = project.get_provenance(pid)
    assert row["module"] == "m" and row["input_hash"] == "abc"
    assert row["params"]["b"] == [1, 2]


def test_reproduce_reports_a_match(project):
    @register_reproducer("unit_test_kind")
    def _redo(_proj, result):
        return {"value": result["params"]["x"] * 2}

    pid = project.record_provenance("m", "f", MODULE_VERSION, {"x": 21})
    rid = project.store_result("unit_test_kind", {"value": 42}, {"x": 21},
                               provenance_id=pid)
    report = reproduce(project, rid)
    assert report["status"] == "reproduced" and report["matched"]


def test_reproduce_reports_a_mismatch_with_the_field_that_moved(project):
    @register_reproducer("unit_test_drift")
    def _redo(_proj, _result):
        return {"value": 99.0, "other": 1.0}

    pid = project.record_provenance("m", "f", MODULE_VERSION, {"x": 1})
    rid = project.store_result("unit_test_drift", {"value": 42.0, "other": 1.0},
                               {"x": 1}, provenance_id=pid)
    report = reproduce(project, rid)
    assert report["status"] == "mismatch" and not report["matched"]
    assert "value" in report["differences"] and "other" not in report["differences"]


def test_reproduce_flags_a_version_change(project):
    @register_reproducer("unit_test_version")
    def _redo(_proj, _result):
        return {"value": 1.0}

    pid = project.record_provenance("m", "f", "0.0.1-old", {"x": 1})
    rid = project.store_result("unit_test_version", {"value": 2.0}, {"x": 1},
                               provenance_id=pid)
    report = reproduce(project, rid)
    assert report["version_changed"] is True
    assert "module version changed" in report["message"]


def test_reproduce_without_a_registered_handler_says_so(project):
    rid = project.store_result("no_such_kind", {"a": 1}, {})
    report = reproduce(project, rid)
    assert report["status"] == "no_reproducer" and not report["matched"]


def test_reproduce_missing_result(project):
    assert reproduce(project, 999999)["status"] == "missing"


def test_compare_payloads_tolerances():
    ok, diff = compare_payloads({"a": 1.0}, {"a": 1.0 + 1e-12})
    assert ok and not diff
    ok, diff = compare_payloads({"a": 1.0}, {"a": 2.0})
    assert not ok and "a" in diff
    ok, _ = compare_payloads({"a": float("nan")}, {"a": float("nan")})
    assert ok, "NaN must compare equal to NaN, or every result looks unreproducible"


# ===========================================================================
# Import contract
# ===========================================================================

def _bundle(tmp_path, entries, files=("a.mseed",)) -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    for name in files:
        (bundle / name).write_bytes(b"\x00" * 512)
    write_manifest(bundle, entries)
    return bundle


def _entry(**kw):
    base = dict(file="a.mseed", network="XX", station="ABC", event_id="EV1",
                origin_time="2020-01-01T00:00:00Z", baz=123.4, rayp=0.061, magnitude=6.2)
    base.update(kw)
    return base


def test_valid_bundle_passes_validation(tmp_path):
    v = validate_bundle(_bundle(tmp_path, [_entry()]))
    assert v.ok and v.n_entries == 1 and not v.errors


def test_missing_manifest_is_reported(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    v = validate_bundle(empty)
    assert not v.ok and any("traces.json" in p.message for p in v.errors)


def test_invalid_json_is_reported(tmp_path):
    bundle = tmp_path / "b"
    bundle.mkdir()
    (bundle / "traces.json").write_text("{not json", encoding="utf-8")
    v = validate_bundle(bundle)
    assert not v.ok and any("invalid JSON" in p.message for p in v.errors)


def test_missing_required_fields_are_all_reported_at_once(tmp_path):
    """One pass must reveal every problem, not the first one only."""
    entry = _entry()
    del entry["network"]
    del entry["station"]
    v = validate_bundle(_bundle(tmp_path, [entry]))
    fields = {p.field for p in v.errors}
    assert {"network", "station"} <= fields


def test_missing_waveform_file_is_reported(tmp_path):
    v = validate_bundle(_bundle(tmp_path, [_entry(file="nope.mseed")]))
    assert any("not found" in p.message for p in v.errors)


def test_path_traversal_is_refused(tmp_path):
    """A manifest is untrusted input; it must not be able to reach outside the bundle."""
    v = validate_bundle(_bundle(tmp_path, [_entry(file="../../etc/passwd")]))
    assert any("outside the bundle" in p.message for p in v.errors)


def test_ray_parameter_in_s_per_degree_is_caught_with_a_hint(tmp_path):
    """
    The single most common import mistake. 6.8 s/deg is 0.061 s/km; importing it as
    s/km would make every S leg evanescent and empty the H-kappa stack.
    """
    v = validate_bundle(_bundle(tmp_path, [_entry(rayp=6.8)]))
    problem = next(p for p in v.problems if p.field == "rayp")
    assert problem.severity == "error"
    assert "s/deg" in problem.message and "0.0612" in problem.message


def test_out_of_range_back_azimuth_is_an_error(tmp_path):
    v = validate_bundle(_bundle(tmp_path, [_entry(baz=400.0)]))
    assert any(p.field == "baz" and p.severity == "error" for p in v.problems)


def test_absent_geometry_is_a_warning_not_an_error(tmp_path):
    entry = _entry()
    del entry["baz"]
    del entry["rayp"]
    v = validate_bundle(_bundle(tmp_path, [entry]))
    assert v.ok, "a record without geometry can still be stored and fixed later"
    assert {p.field for p in v.warnings} >= {"baz", "rayp"}


def test_duplicate_station_event_pairs_warn(tmp_path):
    v = validate_bundle(_bundle(tmp_path, [_entry(), _entry()]))
    assert any("duplicates entry" in p.message for p in v.warnings)


def test_ingest_writes_rows_and_copies_files(tmp_path):
    bundle = _bundle(tmp_path, [_entry(), _entry(station="DEF", event_id="EV2")],
                     files=("a.mseed",))
    proj = RFProject(tmp_path / "proj")
    report = ingest_trace_bundle(bundle, proj)

    assert report.n_ingested == 2 and report.n_skipped == 0
    assert proj.counts()["traces"] == 2 and proj.counts()["stations"] == 2
    for row in proj.list_traces():
        assert Path(row["path"]).exists()
        assert str(proj.paths.waveforms) in row["path"], "files must be copied in"
    assert report.provenance_id is not None


def test_ingest_is_idempotent(tmp_path):
    """An interrupted ingest is resumed by re-running it; nothing is duplicated."""
    bundle = _bundle(tmp_path, [_entry()])
    proj = RFProject(tmp_path / "proj")
    first = ingest_trace_bundle(bundle, proj)
    second = ingest_trace_bundle(bundle, proj)

    assert first.n_ingested == second.n_ingested == 1
    assert proj.counts()["traces"] == 1
    assert second.bytes_copied == 0, "an unchanged file must not be copied twice"


def test_ingest_imports_valid_entries_and_reports_the_rest(tmp_path):
    bundle = _bundle(tmp_path, [_entry(), _entry(event_id="EV2", file="missing.mseed")])
    proj = RFProject(tmp_path / "proj")
    report = ingest_trace_bundle(bundle, proj)

    assert report.n_ingested == 1 and report.n_skipped == 1
    assert report.skipped[0]["reasons"], "a skipped entry must carry its reason"
    assert "Ingested 1" in report.summary()


def test_ingest_can_reference_files_in_place(tmp_path):
    bundle = _bundle(tmp_path, [_entry()])
    proj = RFProject(tmp_path / "proj")
    report = ingest_trace_bundle(bundle, proj, copy_files=False)
    assert report.bytes_copied == 0
    assert str(bundle) in proj.list_traces()[0]["path"]


def test_ingest_accepts_a_path_and_creates_the_project(tmp_path):
    bundle = _bundle(tmp_path, [_entry()])
    report = ingest_trace_bundle(bundle, tmp_path / "fresh")
    assert report.n_ingested == 1
    assert (tmp_path / "fresh" / "catalog.sqlite").exists()


def test_report_serialises_for_logging(tmp_path):
    bundle = _bundle(tmp_path, [_entry()])
    report = ingest_trace_bundle(bundle, tmp_path / "proj")
    payload = report.as_dict()
    assert json.loads(json.dumps(payload))["n_ingested"] == 1
