"""
Tests for the interactive import path: reading headers, browsing, uploading.

The thing being protected here is that a user never has to hand-write a manifest. That
means the header reader must extract everything the files genuinely carry, must be honest
about what they do not carry, and must never mistake SAC's "undefined" marker for a
measurement -- which would put a back-azimuth of -12345 degrees into the catalogue and
rotate every record into nonsense.

Run:  pytest tests/receiver_function/test_import_interactive.py -v
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

obspy = pytest.importorskip("obspy")

from modules.receiver_function.core import rf_import                             # noqa: E402
from modules.receiver_function.core.rf_db import RFProject                       # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures: real files with real headers
# ---------------------------------------------------------------------------


def _stream(network="XD", station="TST", start="2020-03-01T12:00:00",
            channels=("BHZ", "BHN", "BHE"), rate=20.0, npts=600):
    from obspy import Stream, Trace, UTCDateTime

    rng = np.random.default_rng(4)
    traces = []
    for channel in channels:
        trace = Trace(data=rng.normal(0.0, 1.0, npts).astype(np.float32))
        trace.stats.network = network
        trace.stats.station = station
        trace.stats.channel = channel
        trace.stats.sampling_rate = rate
        trace.stats.starttime = UTCDateTime(start)
        traces.append(trace)
    return Stream(traces)


@pytest.fixture()
def mseed_folder(tmp_path) -> Path:
    folder = tmp_path / "mseed"
    folder.mkdir()
    _stream(station="AAA", start="2020-03-01T12:00:00").write(
        str(folder / "XD.AAA.2020-03-01.mseed"), format="MSEED")
    _stream(station="BBB", start="2020-04-02T06:30:00").write(
        str(folder / "XD.BBB.2020-04-02.mseed"), format="MSEED")
    return folder


@pytest.fixture()
def sac_folder(tmp_path) -> Path:
    """SAC files with the geometry headers a receiver-function workflow populates."""
    from obspy.core.util import AttribDict

    folder = tmp_path / "sac"
    folder.mkdir()
    stream = _stream(station="SAC1")
    for trace in stream:
        trace.stats.sac = AttribDict({
            "baz": 104.25, "gcarc": 61.8, "user0": 0.0612, "mag": 6.4,
            "evdp": 33.0, "kevnm": "2020EVENT1",
            # Left undefined on purpose: SAC writes -12345 for "no value".
            "evla": -12345.0, "evlo": -12345.0,
        })
    stream.write(str(folder / "XD.SAC1.2020-03-01.sac"), format="SAC")
    return folder


# ---------------------------------------------------------------------------
# Header inspection
# ---------------------------------------------------------------------------


def test_miniseed_headers_give_the_identity_but_not_the_geometry(mseed_folder):
    entries = rf_import.inspect_waveform_files(sorted(mseed_folder.glob("*.mseed")))
    assert len(entries) == 2, "one entry per station-event, not one per component"

    first = entries[0]
    assert first["network"] == "XD" and first["station"] == "AAA"
    assert first["origin_time"].startswith("2020-03-01T12:00:00")
    assert first["event_id"]
    # miniSEED carries no geometry at all; the panel must ask for these.
    assert first["baz"] is None and first["rayp"] is None


def test_three_components_collapse_into_one_entry(mseed_folder):
    entries = rf_import.inspect_waveform_files(sorted(mseed_folder.glob("*.mseed")))
    assert set(entries[0]["components"]) == {"Z", "N", "E"}
    assert len(entries[0]["_files"]) == 1


def test_sac_headers_supply_the_geometry(sac_folder):
    entry = rf_import.inspect_waveform_files(sorted(sac_folder.glob("*.sac")))[0]
    assert entry["baz"] == pytest.approx(104.25, abs=1e-2)
    assert entry["rayp"] == pytest.approx(0.0612, abs=1e-4)
    assert entry["distance_deg"] == pytest.approx(61.8, abs=1e-2)
    assert entry["magnitude"] == pytest.approx(6.4, abs=1e-2)
    assert entry["event_id"] == "2020EVENT1"


def test_each_header_value_says_where_it_came_from(sac_folder):
    """The panel shows this, so a user can see what was read and what they must supply."""
    entry = rf_import.inspect_waveform_files(sorted(sac_folder.glob("*.sac")))[0]
    sources = entry["_sources"]
    assert "SAC" in sources["baz"] and "BAZ" in sources["baz"]
    assert "USER0" in sources["rayp"]


def test_the_sac_undefined_marker_is_not_read_as_a_measurement():
    """
    -12345 is SAC's "no value". Treating it as data would put a station at latitude
    -12345 and is the classic silent failure of SAC header parsing.

    This exercises the absorber directly with a raw header dict, because ObsPy normalises
    the marker to None when it reads a file -- so going through a file would test ObsPy's
    guard, not this module's, and would keep passing if ours were deleted.
    """
    entry = {"baz": None, "distance_deg": None, "rayp": None, "_sources": {}}
    stats = SimpleNamespace(sac={"baz": -12345.0, "gcarc": -12345.0, "user0": 0.0655})
    rf_import._absorb_sac_header(entry, stats)

    assert entry["baz"] is None, "the undefined marker must not become a back-azimuth"
    assert entry["distance_deg"] is None
    assert entry["rayp"] == pytest.approx(0.0655), "a real value alongside it still lands"
    assert "rayp" in entry["_sources"] and "baz" not in entry["_sources"]


def test_a_header_value_already_supplied_is_not_overwritten():
    """First reader wins, so the three components of one record cannot fight each other."""
    entry = {"baz": 104.2, "_sources": {"baz": "SAC header BAZ"}}
    rf_import._absorb_sac_header(entry, SimpleNamespace(sac={"baz": 11.1}))
    assert entry["baz"] == pytest.approx(104.2)


def test_a_record_with_no_sac_block_is_left_alone():
    entry = {"baz": None, "_sources": {}}
    rf_import._absorb_sac_header(entry, SimpleNamespace())
    assert entry == {"baz": None, "_sources": {}}


# ---------------------------------------------------------------------------
# Merging one component per file
# ---------------------------------------------------------------------------


def test_sac_arrives_as_one_component_per_file(sac_folder):
    """
    The precondition the merge exists for. SAC stores a single component per file, so a
    three-component record is three files and a manifest entry -- which names one file --
    would otherwise import the vertical alone.
    """
    files = sorted(sac_folder.glob("*.sac"))
    assert len(files) == 3, [f.name for f in files]
    entry = rf_import.inspect_waveform_files(files)[0]
    assert len(entry["_files"]) == 3


def test_merging_produces_one_three_component_file(sac_folder):
    from obspy import read

    entries = rf_import.inspect_waveform_files(sorted(sac_folder.glob("*.sac")))
    merged, notes = rf_import.merge_component_files(entries, sac_folder)

    assert len(merged) == 1
    assert len(merged[0]["_files"]) == 1
    assert any("merged" in note for note in notes)

    stream = read(str(sac_folder / merged[0]["file"]))
    assert {tr.stats.channel[-1] for tr in stream} == {"Z", "N", "E"}
    assert merged[0]["_merged_from"] and len(merged[0]["_merged_from"]) == 3


def test_merging_keeps_the_geometry_read_from_the_headers(sac_folder):
    entries = rf_import.inspect_waveform_files(sorted(sac_folder.glob("*.sac")))
    merged, _notes = rf_import.merge_component_files(entries, sac_folder)
    assert merged[0]["baz"] == pytest.approx(104.25, abs=1e-2)
    assert merged[0]["rayp"] == pytest.approx(0.0612, abs=1e-4)


def test_a_single_file_record_is_passed_through_untouched(mseed_folder):
    entries = rf_import.inspect_waveform_files(sorted(mseed_folder.glob("*.mseed")))
    merged, notes = rf_import.merge_component_files(entries, mseed_folder)
    assert [e["file"] for e in merged] == [e["file"] for e in entries]
    assert not notes


def test_components_that_disagree_are_reported_rather_than_forced(tmp_path):
    """
    Aligning mismatched components is a processing decision. Import must not make it
    silently -- a resampled component would change every amplitude downstream.
    """
    folder = tmp_path / "mismatch"
    folder.mkdir()
    _stream(station="MIX", channels=("BHZ",), rate=20.0).write(
        str(folder / "z.sac"), format="SAC")
    _stream(station="MIX", channels=("BHN",), rate=40.0, npts=1200).write(
        str(folder / "n.sac"), format="SAC")

    entries = rf_import.inspect_waveform_files(sorted(folder.glob("*.sac")))
    merged, notes = rf_import.merge_component_files(entries, folder)
    assert any("sampling rate" in note for note in notes), notes
    assert all(not e.get("_merged_from") for e in merged)


def test_a_merged_folder_of_sac_files_ingests_three_components(sac_folder, tmp_path):
    """The whole point: what reaches the catalogue is a usable three-component record."""
    from obspy import read

    entries = rf_import.inspect_waveform_files(sorted(sac_folder.glob("*.sac")))
    merged, _notes = rf_import.merge_component_files(entries, sac_folder)
    rows = [{k: v for k, v in entry.items()
             if not k.startswith("_") and v not in (None, "")} for entry in merged]
    rf_import.write_manifest(sac_folder, rows)

    project = RFProject(tmp_path / "merged_project")
    report = rf_import.ingest_trace_bundle(sac_folder, project)
    assert report.n_ingested == 1

    row = project.list_traces()[0]
    stream = read(row["path"])
    assert len(stream) == 3, "the ingested record must carry all three components"


def test_an_unreadable_file_is_reported_not_skipped_silently(tmp_path):
    bad = tmp_path / "not_a_waveform.mseed"
    bad.write_bytes(b"this is not miniSEED")
    entries = rf_import.inspect_waveform_files([bad])
    assert len(entries) == 1
    assert entries[0]["_error"], "a file that cannot be read must say so"


def test_inspecting_nothing_returns_nothing(tmp_path):
    assert rf_import.inspect_waveform_files([]) == []


# ---------------------------------------------------------------------------
# The full route: inspect -> manifest -> validate -> ingest
# ---------------------------------------------------------------------------


def test_miniseed_without_a_back_azimuth_is_flagged_but_still_importable(mseed_folder,
                                                                        tmp_path):
    """
    A missing back-azimuth is a warning, not an error: the record is worth keeping and the
    geometry can be filled in later. It must not silently look complete, though.
    """
    entries = rf_import.inspect_waveform_files(sorted(mseed_folder.glob("*.mseed")))
    rows = [{k: v for k, v in entry.items()
             if not k.startswith("_") and v not in (None, "")} for entry in entries]
    rf_import.write_manifest(mseed_folder, rows)

    validation = rf_import.validate_bundle(mseed_folder)
    assert validation.ok
    assert any(p.field == "baz" for p in validation.warnings)
    assert not validation.errors


def test_a_manifest_written_from_the_table_round_trips(tmp_path, mseed_folder):
    """What the editable table produces must be exactly what the validator expects."""
    rows = [{"file": "XD.AAA.2020-03-01.mseed", "network": "XD", "station": "AAA",
             "event_id": "E1", "origin_time": "2020-03-01T12:00:00Z",
             "baz": 104.2, "rayp": 0.061}]
    path = rf_import.write_manifest(mseed_folder, rows)
    with open(path, encoding="utf-8") as handle:
        written = json.load(handle)
    assert written["traces"][0]["station"] == "AAA"
    assert rf_import.validate_bundle(mseed_folder).ok


# ---------------------------------------------------------------------------
# Upload staging and the folder browser
# ---------------------------------------------------------------------------


class _FakeUpload:
    """Stands in for Streamlit's UploadedFile, which is just a named buffer."""

    def __init__(self, name: str, payload: bytes) -> None:
        self.name = name
        self._payload = payload
        self.size = len(payload)

    def getbuffer(self) -> bytes:
        return self._payload


def test_uploads_are_written_with_their_own_names(tmp_path):
    from modules.receiver_function.ui import browse

    written = browse.save_uploads(
        [_FakeUpload("a.mseed", b"one"), _FakeUpload("b.mseed", b"two")],
        tmp_path / "incoming")
    assert [p.name for p in written] == ["a.mseed", "b.mseed"]
    assert (tmp_path / "incoming" / "a.mseed").read_bytes() == b"one"


def test_an_upload_name_cannot_escape_the_staging_folder(tmp_path):
    """
    A filename is attacker-controlled input even when the attacker is a tired user with a
    strange folder layout. Only the basename is ever used.
    """
    from modules.receiver_function.ui import browse

    written = browse.save_uploads([_FakeUpload("../../escaped.mseed", b"x")],
                                  tmp_path / "incoming")
    assert written[0].parent == (tmp_path / "incoming")
    assert written[0].name == "escaped.mseed"
    assert not (tmp_path.parent / "escaped.mseed").exists()


def test_restaging_clears_files_the_user_deselected(tmp_path):
    """
    Otherwise a file removed from the selection stays on disk and gets ingested anyway --
    the user would see a record they had explicitly taken out.
    """
    from modules.receiver_function.ui import browse

    staging = tmp_path / "incoming"
    browse.save_uploads([_FakeUpload("keep.mseed", b"1"),
                         _FakeUpload("drop.mseed", b"2")], staging)
    browse.save_uploads([_FakeUpload("keep.mseed", b"1")], staging, clear_first=True)

    assert (staging / "keep.mseed").exists()
    assert not (staging / "drop.mseed").exists()


def test_home_candidates_are_all_real_directories():
    from modules.receiver_function.ui import browse

    candidates = browse.home_candidates()
    assert candidates, "there should always be at least the working directory"
    assert all(p.is_dir() for p in candidates)


def test_human_size_reads_sensibly():
    from modules.receiver_function.ui import browse

    assert browse.human_size(512).endswith("B")
    assert "MB" in browse.human_size(5 * 1024 * 1024)
