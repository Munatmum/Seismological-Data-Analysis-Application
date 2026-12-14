"""Mw must not be reported for data that are not ground motion in metres."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from modules.mtinv.inversion import TraceData, check_data_units, MTSolution  # noqa: E402
from modules.mechanism.tensor import MomentTensor, mt_from_sdr  # noqa: E402


def _tr(peak, units):
    d = np.zeros((100, 3)); d[50, 0] = peak
    return TraceData(station="X", data=d, dt=0.4, distance_km=50, azimuth_deg=0,
                     meta={"units": units})


def test_counts_label():
    ok, why = check_data_units([_tr(1e-4, "counts")], 4.0)
    assert not ok and "counts" in why


def test_counts_with_wrong_unit_setting():
    ok, why = check_data_units([_tr(2e6, "displacement")], 11.2)
    assert not ok and "not ground motion" in why


def test_impossible_mw():
    ok, why = check_data_units([_tr(1e-3, "velocity")], 10.5)
    assert not ok and "impossible" in why


def test_real_displacement_ok():
    assert check_data_units([_tr(3e-3, "velocity")], 5.4) == (True, "")


def test_solution_text():
    mt = MomentTensor(mt_from_sdr(10, 80, 5, m0=1e17))
    s = MTSolution(moment_tensor=mt, depth_km=10, variance_reduction=70)
    assert s.magnitude_valid and s.mw_text == f"{s.mw:.2f}"
    s.diagnostics.update(magnitude_valid=False, magnitude_note="the data are in counts")
    assert s.mw_text == "n/a (counts)"
