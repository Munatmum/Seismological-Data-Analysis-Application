"""Project-level behaviour of the receiver-function module: the quality thresholds on the
demo data and the catalogue token that invalidates cached reads."""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.receiver_function.ui import state as S                              # noqa: E402


def test_the_demo_records_survive_the_default_quality_thresholds(tmp_path):
    """Clean demo records are accepted and the deliberately noisy ones rejected."""
    from modules.receiver_function.core.batch import DeconvolutionParameters, run_batch
    from modules.receiver_function.core.demo_project import DemoSpec, DemoStation, create_demo_project
    from modules.receiver_function.core.preprocess import PreprocessParameters
    from modules.receiver_function.core.qc import QCThresholds
    from modules.receiver_function.core.rf_db import RFProject

    root = tmp_path / "qc_demo"
    n_events, n_bad = 10, 2
    create_demo_project(root, spec=DemoSpec(
        stations=[DemoStation("XD", "QCD", 17.6, 42.75, h_km=34.0)],
        n_events=n_events, n_bad_events=n_bad))

    project = RFProject(root)
    run_batch(project,
              preprocess_params=PreprocessParameters(remove_response=False),
              deconv_params=DeconvolutionParameters(method="iterative", gauss_a=2.5),
              thresholds=QCThresholds())

    rows = project.list_rfs()
    accepted = [r for r in rows if int(r["accepted"])]
    assert len(rows) == n_events
    assert len(accepted) == n_events - n_bad, (
        "expected exactly the clean records to survive; "
        f"got {len(accepted)} of {len(rows)}: "
        + "; ".join(str((project.decision_history(r['id']) or [{}])[-1].get('reason'))
                    for r in rows if not int(r['accepted'])))


def test_catalog_token_changes_when_the_catalogue_changes(tmp_path):
    """A write to the catalogue changes the token, so cached readers re-read."""
    from modules.receiver_function.core.rf_db import RFProject

    project = RFProject(tmp_path / "token_project")
    before = S.catalog_token(project.root)
    project.upsert_station("XD", "TOK", 1.0, 2.0, 3.0)
    after = S.catalog_token(project.root)
    assert before != after, "a write must change the token, or readers serve stale rows"


def test_catalog_token_of_a_missing_project_is_well_defined(tmp_path):
    token = S.catalog_token(tmp_path / "does_not_exist")
    assert token[1] == -1 and token[2] == -1
