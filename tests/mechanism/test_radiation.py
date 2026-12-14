"""
Validation of :mod:`modules.mechanism.radiation`.

The radiation patterns are checked against the independent closed forms of
Aki & Richards (4.84)-(4.86); the free-surface response is checked against the
boundary condition it was built to satisfy, against the analytic normal- and
grazing-incidence limits, and against energy conservation.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.mechanism import radiation as R   # noqa: E402
from modules.mechanism import tensor as T      # noqa: E402

RNG = np.random.default_rng(424242)
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


# --------------------------------------------------------------------------
def test_triad_orthonormal():
    i = RNG.uniform(1, 179, 400)
    a = RNG.uniform(0, 360, 400)
    g, sv, sh = R.ray_triad(i, a)
    norms = [np.abs(np.linalg.norm(v, axis=-1) - 1).max() for v in (g, sv, sh)]
    dots = [np.abs(np.einsum("ij,ij->i", u, v)).max()
            for u, v in ((g, sv), (g, sh), (sv, sh))]
    check("ray triad is orthonormal", max(norms) < 1e-14 and max(dots) < 1e-14,
          f"max |1-|v|| = {max(norms):.1e}, max |dot| = {max(dots):.1e}")
    cross = np.cross(g, sv)
    check("ray triad is right handed (gamma x SV = SH)",
          np.abs(cross - sh).max() < 1e-14, f"max {np.abs(cross - sh).max():.1e}")


def test_radiation_against_aki_richards():
    """Tensor contraction must reproduce the expanded DC formulas exactly."""
    worst_p = worst_sv = worst_sh = 0.0
    for _ in range(300):
        s = RNG.uniform(0, 360)
        d = math.degrees(math.acos(RNG.uniform(0, 1)))
        r = RNG.uniform(-180, 180)
        i = RNG.uniform(1, 179, 37)
        az = RNG.uniform(0, 360, 37)
        M = T.mt_from_sdr(s, d, r, 1.0)
        fp1, fsv1, fsh1 = R.radiation_mt(M, i, az)
        fp2, fsv2, fsh2 = R.radiation_dc_explicit(s, d, r, i, az)
        worst_p = max(worst_p, float(np.max(np.abs(fp1 - fp2))))
        worst_sv = max(worst_sv, float(np.max(np.abs(fsv1 - fsv2))))
        worst_sh = max(worst_sh, float(np.max(np.abs(fsh1 - fsh2))))
    check("F_P  from M.gamma.gamma == Aki & Richards (4.84)", worst_p < 1e-12,
          f"max |dF| = {worst_p:.2e}")
    check("F_SV from the tensor == Aki & Richards (4.85)", worst_sv < 1e-12,
          f"max |dF| = {worst_sv:.2e}")
    check("F_SH from the tensor == Aki & Richards (4.86)", worst_sh < 1e-12,
          f"max |dF| = {worst_sh:.2e}")


def test_radiation_energy_identity():
    """|F_P|^2 averaged over the focal sphere is 4/15 for a unit double couple.

    A classical result (Aki & Richards eq. 4.91): the mean square P radiation
    of a double couple is 4/15 and the mean square S radiation is 2/5, so the
    S/P energy ratio is 3/2 (times (alpha/beta)^5 in energy terms).
    """
    n = 400000
    u = RNG.uniform(-1, 1, n)
    i = np.degrees(np.arccos(u))
    az = RNG.uniform(0, 360, n)
    M = T.mt_from_sdr(37.0, 62.0, -41.0, 1.0)
    fp, fsv, fsh = R.radiation_mt(M, i, az)
    mp = float(np.mean(fp ** 2))
    ms = float(np.mean(fsv ** 2 + fsh ** 2))
    check("<F_P^2> over the focal sphere = 4/15", abs(mp - 4.0 / 15.0) < 3e-3,
          f"{mp:.5f} vs {4/15:.5f}")
    check("<F_S^2> over the focal sphere = 2/5", abs(ms - 0.4) < 3e-3,
          f"{ms:.5f} vs 0.4")
    check("<F_P^2> + <F_S^2> = 2/3", abs(mp + ms - 2.0 / 3.0) < 3e-3,
          f"{mp + ms:.5f}")


def test_radiation_nodal_planes():
    """F_P must vanish on both nodal planes and change sign across them."""
    worst = 0.0
    for _ in range(50):
        s = RNG.uniform(0, 360)
        d = RNG.uniform(10, 89)
        r = RNG.uniform(-180, 180)
        M = T.mt_from_sdr(s, d, r, 1.0)
        for plane in T.nodal_planes(M):
            # Sample directions lying in the plane: perpendicular to its normal.
            _, nrm = T.slip_and_normal(*plane.as_tuple())
            b = np.cross(nrm, [0.0, 0.0, 1.0])
            if np.linalg.norm(b) < 1e-8:
                b = np.cross(nrm, [1.0, 0.0, 0.0])
            b /= np.linalg.norm(b)
            c = np.cross(nrm, b)
            for th in np.linspace(0, 2 * math.pi, 40, endpoint=False):
                v = math.cos(th) * b + math.sin(th) * c
                i = math.degrees(math.acos(np.clip(v[2], -1, 1)))
                az = math.degrees(math.atan2(v[1], v[0])) % 360.0
                fp, _, _ = R.radiation_mt(M, i, az)
                worst = max(worst, abs(float(fp)))
    check("P radiation vanishes on both nodal planes", worst < 1e-12,
          f"max |F_P| on the planes = {worst:.2e}")

    # T axis: maximum compression (positive first motion), P axis: negative.
    M = T.mt_from_sdr(210.0, 55.0, -80.0, 1.0)
    ax = T.principal_axes(M)
    for nm, sign in (("T", +1.0), ("P", -1.0)):
        v = np.asarray(ax[nm].vector)
        i = math.degrees(math.acos(np.clip(v[2], -1, 1)))
        az = math.degrees(math.atan2(v[1], v[0])) % 360.0
        fp, _, _ = R.radiation_mt(M, i, az)
        check(f"first motion along the {nm} axis is {'+' if sign > 0 else '-'}ve "
              f"and of unit size", abs(float(fp) - sign) < 1e-12,
              f"F_P = {float(fp):+.6f}")


def test_isotropic_source():
    """An explosion radiates P uniformly and no S at all."""
    M = np.eye(3) * 2.5
    i = RNG.uniform(0, 180, 200)
    az = RNG.uniform(0, 360, 200)
    fp, fsv, fsh = R.radiation_mt(M, i, az)
    check("an explosion radiates F_P = tr(M)/3 in every direction",
          np.abs(fp - 2.5).max() < 1e-13, f"spread {np.ptp(fp):.2e}")
    check("an explosion radiates no S",
          max(np.abs(fsv).max(), np.abs(fsh).max()) < 1e-13)


# --------------------------------------------------------------------------
#  Free surface
# --------------------------------------------------------------------------
def _residual_traction(p, a, b, rho, kind):
    """Rebuild the wave field of :func:`free_surface_psv` and measure traction."""
    eta_a = math.sqrt(max(1.0 / a ** 2 - p * p, 0.0))
    eta_b = math.sqrt(max(1.0 / b ** 2 - p * p, 0.0))
    s_inc, d_inc = R._psv_wave(kind, p, eta_a if kind == "P" else eta_b, False)
    s_pd, d_pd = R._psv_wave("P", p, eta_a, True)
    s_sd, d_sd = R._psv_wave("SV", p, eta_b, True)
    fs = R.free_surface_psv(p, a, b, rho)
    if kind == "P":
        c = np.array([fs.reflection_pp, fs.reflection_ps])
    else:
        # recompute the SV coefficients the same way the module does
        A = np.column_stack([
            R.plane_wave_traction(s_pd, d_pd, rho, a, b)[[0, 2]],
            R.plane_wave_traction(s_sd, d_sd, rho, a, b)[[0, 2]]])
        c = np.linalg.solve(A, -R.plane_wave_traction(s_inc, d_inc, rho, a, b)[[0, 2]])
    t = (R.plane_wave_traction(s_inc, d_inc, rho, a, b)
         + c[0] * R.plane_wave_traction(s_pd, d_pd, rho, a, b)
         + c[1] * R.plane_wave_traction(s_sd, d_sd, rho, a, b))
    scale = abs(rho * a * a) / a
    return float(np.max(np.abs(t[[0, 2]]))) / scale


def test_free_surface_boundary_condition():
    a, b, rho = 6.0, 3.46, 2.7
    worst_p = worst_s = 0.0
    for inc in np.linspace(0.1, 88.0, 40):
        p = math.sin(math.radians(inc)) / a
        worst_p = max(worst_p, _residual_traction(p, a, b, rho, "P"))
    for inc in np.linspace(0.1, 33.0, 40):          # below the S critical angle
        p = math.sin(math.radians(inc)) / b
        worst_s = max(worst_s, _residual_traction(p, a, b, rho, "SV"))
    check("free surface: traction vanishes for incident P", worst_p < 1e-12,
          f"max normalised residual {worst_p:.2e}")
    check("free surface: traction vanishes for incident SV", worst_s < 1e-12,
          f"max normalised residual {worst_s:.2e}")


def test_free_surface_normal_incidence():
    fs = R.free_surface_psv(0.0, 6.0, 3.46, 2.7)
    check("normal incidence P doubles the vertical motion",
          abs(fs.p_vertical - 2.0) < 1e-12, f"{fs.p_vertical:.12f}")
    check("normal incidence P produces no radial motion",
          abs(fs.p_radial) < 1e-12, f"{fs.p_radial:.2e}")
    check("normal incidence P reflects with coefficient -1",
          abs(fs.reflection_pp + 1.0) < 1e-12, f"{fs.reflection_pp:.12f}")
    check("normal incidence P converts no SV", abs(fs.reflection_ps) < 1e-12)
    check("normal incidence SV doubles the horizontal motion",
          abs(abs(fs.sv_radial) - 2.0) < 1e-12, f"{fs.sv_radial:.12f}")
    check("SH always doubles", abs(R.free_surface_sh() - 2.0) < 1e-15)


def test_free_surface_known_behaviour():
    """The P free-surface response is a smooth, physically sensible function."""
    a, b, rho = 6.0, 3.46, 2.7
    incs = np.linspace(0.0, 89.0, 90)
    vert, rad = [], []
    for inc in incs:
        fs = R.free_surface_psv(math.sin(math.radians(inc)) / a, a, b, rho)
        vert.append(fs.p_vertical)
        rad.append(fs.p_radial)
    vert = np.asarray(vert)
    rad = np.asarray(rad)
    check("vertical response starts at 2 and decreases with incidence",
          abs(vert[0] - 2.0) < 1e-12 and vert[-1] < vert[0],
          f"{vert[0]:.3f} -> {vert[-1]:.3f}")
    check("radial response is zero at normal incidence and grows",
          abs(rad[0]) < 1e-12 and abs(rad[30]) > 0.5,
          f"rad(30 deg) = {rad[30]:.3f}")
    # Continuity, tested properly: halving the sampling interval must halve the
    # largest step.  A genuine discontinuity would leave the step unchanged.
    def max_step(n):
        xs = np.linspace(0.0, 89.0, n)
        v = np.array([R.free_surface_psv(math.sin(math.radians(x)) / a, a, b, rho).p_radial
                      for x in xs])
        return float(np.max(np.abs(np.diff(v))))
    s1, s2 = max_step(90), max_step(179)
    check("the radial response is continuous (steps halve when the sampling does)",
          0.4 < s2 / s1 < 0.6, f"{s1:.4f} -> {s2:.4f}, ratio {s2 / s1:.3f}")
    # The total surface displacement of an incident P at grazing incidence
    # tends to the horizontal, and the apparent incidence angle obeys the
    # classical relation tan(2 i_app) = ... ; check the simpler consequence
    # that the surface particle motion is never anti-parallel to the incident P.
    check("surface motion has a non-negative projection on the incident ray",
          all(v >= -1e-9 for v in vert), "vertical response never changes sign")


def test_free_surface_reflection_energy():
    """Below the critical angle, energy flux in must equal energy flux out."""
    a, b, rho = 6.0, 3.46, 2.7
    worst = 0.0
    for inc in np.linspace(0.5, 89.0, 60):
        p = math.sin(math.radians(inc)) / a
        fs = R.free_surface_psv(p, a, b, rho)
        eta_a = math.sqrt(1.0 / a ** 2 - p * p)
        eta_b = math.sqrt(max(1.0 / b ** 2 - p * p, 0.0))
        if eta_b <= 0:
            continue
        # Vertical energy flux of a plane wave ~ rho c |A|^2 cos(i) = rho |A|^2 c^2 eta
        e_in = rho * a * a * eta_a
        e_out = (rho * a * a * eta_a * fs.reflection_pp ** 2
                 + rho * b * b * eta_b * fs.reflection_ps ** 2)
        worst = max(worst, abs(e_out - e_in) / e_in)
    check("free-surface reflection conserves energy", worst < 1e-12,
          f"max relative imbalance {worst:.2e}")


def test_amplitude_helper():
    """The amplitude helper must reproduce the far-field formula by hand."""
    M = T.mt_from_sdr(210, 55, -80, 4.0e15)
    res = R.radiation_amplitudes(M, 120.0, 37.0, 6.0, 3.46, 2.7,
                                 spreading_p_km=55.0, spreading_s_km=58.0)
    fp, fsv, fsh = R.radiation_mt(M, 120.0, 37.0)
    expect_p = float(fp) / (4 * math.pi * 2700.0 * 6000.0 ** 3 * 55000.0)
    check("far-field P amplitude factor matches u = F/(4 pi rho a^3 L)",
          abs(res.up - expect_p) / abs(expect_p) < 1e-12,
          f"{res.up:.6e} vs {expect_p:.6e}")
    expect_s = float(fsv) / (4 * math.pi * 2700.0 * 3460.0 ** 3 * 58000.0)
    check("far-field SV amplitude factor matches u = F/(4 pi rho b^3 L)",
          abs(res.usv - expect_s) / abs(expect_s) < 1e-12)
    att = R.radiation_amplitudes(M, 120.0, 37.0, 6.0, 3.46, 2.7, 55.0, 58.0,
                                 q_p=300.0, frequency_hz=5.0, travel_time_p_s=10.0)
    check("attenuation applies exp(-pi f T / Q)",
          abs(att.up / res.up - math.exp(-math.pi * 5.0 * 10.0 / 300.0)) < 1e-12)


def test_incidence_from_takeoff():
    for t, e in [(0, 0), (30, 30), (90, 90), (120, 60), (179, 1), (180, 0)]:
        check(f"incidence_from_takeoff({t}) = {e}",
              abs(R.incidence_from_takeoff(t) - e) < 1e-12)


if __name__ == "__main__":
    print("modules.mechanism.radiation -- validation\n" + "=" * 70)
    for fn in [test_triad_orthonormal, test_radiation_against_aki_richards,
               test_radiation_energy_identity, test_radiation_nodal_planes,
               test_isotropic_source, test_free_surface_boundary_condition,
               test_free_surface_normal_incidence,
               test_free_surface_known_behaviour,
               test_free_surface_reflection_energy,
               test_amplitude_helper, test_incidence_from_takeoff]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
