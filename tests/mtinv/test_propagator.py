"""
Validation of :mod:`modules.mtinv.propagator`.

The scattering matrices are checked against the conditions that define them
(continuity of displacement and traction, vanishing traction at the free
surface), against conservation of energy flux, against the analytic normal-
incidence limits, and against the degenerate cases where the answer is known
exactly -- an interface with no contrast, and a stack of identical layers.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.mtinv import propagator as P                  # noqa: E402

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


M1 = (5.8, 3.35, 2.65)          # upper medium: vp, vs, rho
M2 = (6.8, 3.90, 2.95)          # lower medium


def _slownesses(n=25, vmax=6.8):
    """Sub-critical horizontal slownesses for both media."""
    return np.linspace(1e-4, 0.95 / vmax, n).astype(complex)


# --------------------------------------------------------------------------
def test_no_contrast_interface():
    p = _slownesses()
    RD, TD, RU, TU = P.interface_psv(p, M1, M1)
    I2 = np.eye(2)
    check("an interface with no contrast does not reflect P-SV",
          np.max(np.abs(RD)) < 1e-12 and np.max(np.abs(RU)) < 1e-12,
          f"max |R| = {max(np.max(np.abs(RD)), np.max(np.abs(RU))):.2e}")
    check("  and transmits the identity",
          np.max(np.abs(TD - I2)) < 1e-12 and np.max(np.abs(TU - I2)) < 1e-12,
          f"max |T - I| = {np.max(np.abs(TD - I2)):.2e}")
    rd, td, ru, tu = P.interface_sh(p, M1, M1)
    check("  the same for SH",
          np.max(np.abs(rd)) < 1e-12 and np.max(np.abs(td - 1)) < 1e-12)


def test_boundary_conditions_hold():
    """Displacement and traction must be continuous with the computed matrices."""
    p = _slownesses(18)
    RD, TD, RU, TU = P.interface_psv(p, M1, M2)
    shape = p.shape

    def state(kind, medium, down):
        vp, vs, rho = medium
        eta = P.vertical_slowness(vp if kind == "P" else vs, p)
        return P._psv_state(kind, p, eta, down,
                            np.full(shape, rho, dtype=complex),
                            np.full(shape, vp, dtype=complex),
                            np.full(shape, vs, dtype=complex))

    worst = 0.0
    for inc, col in (("P", 0), ("SV", 1)):
        lhs = state(inc, M1, True) \
            + RD[..., 0, col][..., None] * state("P", M1, False) \
            + RD[..., 1, col][..., None] * state("SV", M1, False)
        rhs = TD[..., 0, col][..., None] * state("P", M2, True) \
            + TD[..., 1, col][..., None] * state("SV", M2, True)
        worst = max(worst, float(np.max(np.abs(lhs - rhs)) / np.max(np.abs(lhs))))
    check("downgoing incidence satisfies continuity", worst < 1e-12,
          f"max relative jump {worst:.2e}")

    worst = 0.0
    for inc, col in (("P", 0), ("SV", 1)):
        lhs = state(inc, M2, False) \
            + RU[..., 0, col][..., None] * state("P", M2, True) \
            + RU[..., 1, col][..., None] * state("SV", M2, True)
        rhs = TU[..., 0, col][..., None] * state("P", M1, False) \
            + TU[..., 1, col][..., None] * state("SV", M1, False)
        worst = max(worst, float(np.max(np.abs(lhs - rhs)) / np.max(np.abs(lhs))))
    check("upgoing incidence satisfies continuity", worst < 1e-12,
          f"max relative jump {worst:.2e}")

    # SH
    rd, td, ru, tu = P.interface_sh(p, M1, M2)
    def sh_state(medium, down):
        vp, vs, rho = medium
        eta = P.vertical_slowness(vs, p)
        return P._sh_state(p, eta, down, np.full(shape, rho, dtype=complex),
                           np.full(shape, vs, dtype=complex))
    lhs = sh_state(M1, True) + rd[..., None] * sh_state(M1, False)
    rhs = td[..., None] * sh_state(M2, True)
    check("SH continuity holds too",
          np.max(np.abs(lhs - rhs)) / np.max(np.abs(lhs)) < 1e-12)


def test_energy_conservation():
    """Below the critical angle the reflected and transmitted fluxes add up."""
    p = np.linspace(1e-4, 0.99 / 6.8, 40).astype(complex)
    RD, TD, RU, TU = P.interface_psv(p, M1, M2)
    vp1, vs1, rho1 = M1
    vp2, vs2, rho2 = M2
    ea1 = P.vertical_slowness(vp1, p).real
    eb1 = P.vertical_slowness(vs1, p).real
    ea2 = P.vertical_slowness(vp2, p).real
    eb2 = P.vertical_slowness(vs2, p).real
    # vertical energy flux of a unit-displacement plane wave ~ rho c^2 eta
    f1 = np.array([rho1 * vp1 ** 2 * ea1, rho1 * vs1 ** 2 * eb1])
    f2 = np.array([rho2 * vp2 ** 2 * ea2, rho2 * vs2 ** 2 * eb2])

    worst = 0.0
    ok_mask = (eb2 > 1e-9)          # everything still propagating below
    for col, fin in ((0, f1[0]), (1, f1[1])):
        out = (np.abs(RD[..., 0, col]) ** 2 * f1[0]
               + np.abs(RD[..., 1, col]) ** 2 * f1[1]
               + np.abs(TD[..., 0, col]) ** 2 * f2[0]
               + np.abs(TD[..., 1, col]) ** 2 * f2[1])
        rel = np.abs(out[ok_mask] - fin[ok_mask]) / fin[ok_mask]
        worst = max(worst, float(np.max(rel)))
    check("P-SV interface conserves energy flux (pre-critical)", worst < 1e-12,
          f"max relative imbalance {worst:.2e}")

    rd, td, ru, tu = P.interface_sh(p, M1, M2)
    out = np.abs(rd) ** 2 * f1[1] + np.abs(td) ** 2 * f2[1]
    rel = np.abs(out[ok_mask] - f1[1][ok_mask]) / f1[1][ok_mask]
    check("SH interface conserves energy flux", float(np.max(rel)) < 1e-12,
          f"max relative imbalance {float(np.max(rel)):.2e}")


def test_normal_incidence_limits():
    """At vertical incidence the coefficients take their textbook values."""
    p = np.array([1e-12], dtype=complex)
    RD, TD, RU, TU = P.interface_psv(p, M1, M2)
    vp1, vs1, rho1 = M1
    vp2, vs2, rho2 = M2
    z1, z2 = rho1 * vp1, rho2 * vp2
    # With the polarisation rule of modules.mtinv.propagator (an up-going
    # wave polarised along its own propagation direction) the normal-incidence
    # P reflection is (Z2 - Z1)/(Z1 + Z2), derived here from scratch:
    #   displacement   1 - R = T        (up-going P points up, down-going down)
    #   traction       Z1 + R Z1 = T Z2
    r_expect = (z2 - z1) / (z1 + z2)
    t_expect = 2.0 * z1 / (z1 + z2)
    check("normal-incidence P reflection = (Z2 - Z1)/(Z1 + Z2)",
          abs(RD[0, 0, 0].real - r_expect) < 1e-9 and abs(RD[0, 0, 0].imag) < 1e-12,
          f"{RD[0, 0, 0].real:+.6f} vs {r_expect:+.6f}")
    check("normal-incidence P transmission = 2 Z1/(Z1 + Z2)",
          abs(TD[0, 0, 0].real - t_expect) < 1e-9,
          f"{TD[0, 0, 0].real:.6f} vs {t_expect:.6f}")
    check("  with no P-to-SV conversion at vertical incidence",
          abs(RD[0, 1, 0]) < 1e-9 and abs(TD[0, 1, 0]) < 1e-9)
    zs1, zs2 = rho1 * vs1, rho2 * vs2
    rd, td, _ru, _tu = P.interface_sh(p, M1, M2)
    check("normal-incidence SH reflection = (Zs1 - Zs2)/(Zs1 + Zs2)",
          abs(rd[0].real - (zs1 - zs2) / (zs1 + zs2)) < 1e-9,
          f"{rd[0].real:+.6f} vs {(zs1 - zs2) / (zs1 + zs2):+.6f}")


def test_free_surface():
    p = np.array([1e-12], dtype=complex)
    R_free, W = P.free_surface_psv_operators(p, M1)
    check("normal-incidence free surface reflects P with coefficient -1",
          abs(R_free[0, 0, 0] + 1.0) < 1e-9, f"{R_free[0, 0, 0]:.6f}")
    check("  and converts no SV", abs(R_free[0, 1, 0]) < 1e-9)
    check("  the surface displacement doubles",
          abs(abs(W[0, 1, 0]) - 2.0) < 1e-9, f"|u_z| = {abs(W[0, 1, 0]):.6f}")
    check("  with no radial motion", abs(W[0, 0, 0]) < 1e-9)

    # Traction must vanish at the surface for any incidence.
    pp = _slownesses(20, 5.8)
    R_free, W = P.free_surface_psv_operators(pp, M1)
    vp, vs, rho = M1
    shape = pp.shape

    def state(kind, down):
        eta = P.vertical_slowness(vp if kind == "P" else vs, pp)
        return P._psv_state(kind, pp, eta, down,
                            np.full(shape, rho, dtype=complex),
                            np.full(shape, vp, dtype=complex),
                            np.full(shape, vs, dtype=complex))

    worst = 0.0
    for inc, col in (("P", 0), ("SV", 1)):
        tot = state(inc, False) \
            + R_free[..., 0, col][..., None] * state("P", True) \
            + R_free[..., 1, col][..., None] * state("SV", True)
        worst = max(worst, float(np.max(np.abs(tot[..., 2:4]))
                                 / np.max(np.abs(tot[..., 0:2]))))
    check("free-surface traction vanishes at every incidence", worst < 1e-12,
          f"max |t| / |u| = {worst:.2e}")

    # and the displacement operator agrees with the independent implementation
    # already validated in modules.mechanism.radiation
    from modules.mechanism.radiation import free_surface_psv as fs_ref
    worst = 0.0
    for pv in (0.0, 0.05, 0.10, 0.15):
        a, _Wa = P.free_surface_psv_operators(np.array([pv], dtype=complex), M1)
        _R, Wm = P.free_surface_psv_operators(np.array([pv], dtype=complex), M1)
        ref = fs_ref(pv, M1[0], M1[1], M1[2])
        # |vertical| and |radial| for incident P must agree in magnitude
        worst = max(worst, abs(abs(Wm[0, 1, 0]) - abs(ref.p_vertical)),
                    abs(abs(Wm[0, 0, 0]) - abs(ref.p_radial)))
    check("  and matches the independent free-surface code in magnitude",
          worst < 1e-9, f"max difference {worst:.2e}")


def test_stack_degenerate_cases():
    """A uniform stack reflects nothing; one interface reflects exactly RD."""
    p = _slownesses(15, 6.8)
    omega = 2 * math.pi * 1.0

    uniform = P.LayerStack(top_km=np.array([0.0, 10.0, 25.0, 40.0]),
                           vp_kms=np.full(4, 6.0), vs_kms=np.full(4, 3.5),
                           rho_gcm3=np.full(4, 2.7))
    vp, vs = uniform.complex_velocities(omega)
    R = P.reflection_below(uniform, 0, p, omega, vp, vs, "psv")
    check("a uniform stack has zero downward reflection",
          np.max(np.abs(R)) < 1e-12, f"max |R| = {np.max(np.abs(R)):.2e}")
    r = P.reflection_below(uniform, 0, p, omega, vp, vs, "sh")
    check("  the same for SH", np.max(np.abs(r)) < 1e-12)

    two = P.LayerStack(top_km=np.array([0.0, 15.0]),
                       vp_kms=np.array([M1[0], M2[0]]),
                       vs_kms=np.array([M1[1], M2[1]]),
                       rho_gcm3=np.array([M1[2], M2[2]]))
    vp, vs = two.complex_velocities(omega)
    R = P.reflection_below(two, 1, p, omega, vp, vs, "psv")
    check("below the only interface there is nothing to reflect",
          np.max(np.abs(R)) < 1e-12)
    R0 = P.reflection_below(two, 0, p, omega, vp, vs, "psv")
    RD, _TD, _RU, _TU = P.interface_psv(p, M1, M2)
    ea = P.vertical_slowness(vp[0], p)
    eb = P.vertical_slowness(vs[0], p)
    E = np.zeros(p.shape + (2, 2), dtype=complex)
    E[..., 0, 0] = np.exp(1j * omega * ea * 15.0)
    E[..., 1, 1] = np.exp(1j * omega * eb * 15.0)
    expect = E @ RD @ E
    check("one interface gives the interface coefficient with the layer phase",
          np.max(np.abs(R0 - expect)) < 1e-12,
          f"max difference {np.max(np.abs(R0 - expect)):.2e}")


def test_split_is_a_no_op():
    """Splitting a layer at the source depth must change nothing."""
    p = _slownesses(12, 6.8)
    omega = 2 * math.pi * 0.8
    s = P.LayerStack(top_km=np.array([0.0, 12.0, 30.0]),
                     vp_kms=np.array([5.8, 6.5, 8.0]),
                     vs_kms=np.array([3.35, 3.75, 4.6]),
                     rho_gcm3=np.array([2.65, 2.85, 3.3]))
    a = P.solve_stack(s, 12.0, p, omega)         # already an interface
    b = P.solve_stack(s, 7.0, p, omega)          # splits the first layer
    c = P.solve_stack(s.split_at(7.0), 7.0, p, omega)
    check("splitting is idempotent",
          np.max(np.abs(b.RD - c.RD)) < 1e-14
          and np.max(np.abs(b.RU - c.RU)) < 1e-14,
          f"max difference {np.max(np.abs(b.RD - c.RD)):.2e}")
    check("splitting a uniform layer inserts no reflector",
          s.split_at(7.0).n_layers == s.n_layers + 1
          and abs(s.split_at(7.0).vp_kms[1] - s.vp_kms[0]) < 1e-15)
    check("the source-level operators are finite everywhere",
          np.all(np.isfinite(a.RD)) and np.all(np.isfinite(a.RU))
          and np.all(np.isfinite(a.TU)) and np.all(np.isfinite(a.W)))


def test_evanescent_branch():
    """Past the critical slowness the vertical slowness must be +i, not -i."""
    p = np.array([0.3], dtype=complex)           # 1/p = 3.3 km/s < vp
    eta = P.vertical_slowness(6.0, p)
    check("evanescent vertical slowness has a positive imaginary part",
          eta[0].imag > 0 and abs(eta[0].real) < 1e-12, f"eta = {eta[0]:.6f}")
    # and the resulting wave decays downward
    amp = abs(np.exp(1j * 2 * math.pi * 1.0 * eta[0] * 10.0))
    check("  so the wave decays away from the interface", amp < 1e-3,
          f"amplitude after 10 km = {amp:.3e}")


def test_attenuation_enters_the_velocities():
    s = P.LayerStack(top_km=np.array([0.0]), vp_kms=np.array([6.0]),
                     vs_kms=np.array([3.5]), rho_gcm3=np.array([2.7]),
                     q_p=np.array([200.0]), q_s=np.array([100.0]))
    vp, vs = s.complex_velocities(2 * math.pi * 1.0, reference_hz=1.0)
    # Negative, because this module propagates with exp(+i omega eta z):
    # see the note in LayerStack.complex_velocities.
    check("Q makes the velocities complex",
          vp[0].imag < 0 and vs[0].imag < 0,
          f"vp = {vp[0]:.4f}, vs = {vs[0]:.4f}")
    check("  with the imaginary part -1/(2Q) of the real part",
          abs(vp[0].imag / vp[0].real + 1 / 400.0) < 1e-9
          and abs(vs[0].imag / vs[0].real + 1 / 200.0) < 1e-9)
    vp2, _ = s.complex_velocities(2 * math.pi * 10.0, reference_hz=1.0)
    check("  and dispersion making higher frequencies faster",
          vp2[0].real > vp[0].real,
          f"{vp[0].real:.5f} km/s at 1 Hz -> {vp2[0].real:.5f} km/s at 10 Hz")


if __name__ == "__main__":
    print("modules.mtinv.propagator -- validation\n" + "=" * 70)
    for fn in [test_no_contrast_interface, test_boundary_conditions_hold,
               test_energy_conservation, test_normal_incidence_limits,
               test_free_surface, test_stack_degenerate_cases,
               test_split_is_a_no_op, test_evanescent_branch,
               test_attenuation_enters_the_velocities]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
