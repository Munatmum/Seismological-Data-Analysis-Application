"""Tests of the magnitude constants and the location error ellipse."""
import math

import numpy as np

from modules.location.magnitude import MagnitudeConfig, _log_a0
from modules.location.locator import covariance_to_ellipsoid


def test_hutton_boore_and_richter_use_the_x2800_conversion():
    # Both relations give -log A0 = 3.0 at 100 km for A in mm on a x2800 WA.
    # For A in nm at magnification 1 that is 3.0 + log10(2800) - 6 = 0.447.
    expected = 3.0 + math.log10(2800.0) - 6.0
    assert abs(_log_a0(100.0, "hutton_boore") - expected) < 1e-9
    assert abs(_log_a0(100.0, "richter") - expected) < 1e-9


def test_relations_agree_with_iaspei_to_the_magnification_difference():
    # IASPEI (2013) was tied to Hutton & Boore with a 2080 magnification, so at
    # 100 km the two differ only by log10(2800/2080) = 0.129.
    diff = _log_a0(100.0, "hutton_boore") - _log_a0(100.0, "iaspei")
    assert abs(diff - math.log10(2800.0 / 2080.0)) < 0.01


def test_erh_and_erz_are_one_sigma():
    cov = np.diag([4.0, 1.0, 9.0])          # sigma_x 2 km, sigma_y 1 km, sigma_z 3 km
    _semi, _vec, erh, erz, major, _minor, _az = covariance_to_ellipsoid(cov, 0.68)
    assert abs(erh - 2.0) < 1e-9
    assert abs(erz - 3.0) < 1e-9
    assert major > erh                      # the plotted 68 % ellipse is still scaled


def test_p_waves_have_their_own_corner_constant():
    cfg = MagnitudeConfig()
    assert cfg.stress_drop_k == 0.37 and cfg.stress_drop_k_p == 0.32
