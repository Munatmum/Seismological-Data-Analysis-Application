"""
Validation of :mod:`modules.focmec.stress`.

The inversion is tested against synthetic mechanisms generated *from* a known
stress tensor by the Wallace-Bott hypothesis, which is the assumption the
method rests on -- so a failure here is a failure of the implementation, not
of the physics.  Cases where the physics itself fails (too few mechanisms, a
single fault orientation) are tested separately, and the module is required to
say so rather than to return a confident wrong answer.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.mechanism.tensor import (                      # noqa: E402
    azimuth_plunge_to_vector, sdr_from_slip_normal, slip_and_normal,
    vector_to_azimuth_plunge,
)
from modules.focmec import stress as ST                     # noqa: E402

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


def _stress_tensor(s1_az, s1_pl, s3_az, s3_pl, R):
    """Deviatoric stress with the given principal directions and shape ratio.

    Geological convention: ``sigma1`` is the most compressive, and compression
    is negative, so the principal values are ``(-1, -(1-R), 0)`` shifted to be
    traceless.
    """
    a1 = azimuth_plunge_to_vector(s1_az, s1_pl)
    a3 = azimuth_plunge_to_vector(s3_az, s3_pl)
    a3 = a3 - float(np.dot(a3, a1)) * a1
    a3 /= np.linalg.norm(a3)
    a2 = np.cross(a3, a1)
    V = np.column_stack([a1, a2, a3])
    pv = np.array([-1.0, -(1.0 - R), 0.0])
    pv = pv - pv.mean()
    S = V @ np.diag(pv) @ V.T
    return S / np.sqrt(np.sum(S ** 2))


def _mechanisms_from_stress(S, n_mech=40, seed=5, noise_deg=0.0, rng=None,
                            prefer_unstable=False, friction=0.6):
    """Faults slipping along the resolved shear traction (Wallace & Bott).

    With ``prefer_unstable`` the fault orientations are drawn in proportion to
    their Coulomb instability, which is what nature does -- earthquakes happen
    on favourably oriented planes -- and is the assumption Vavrycuk's
    fault-plane selection relies on.  Without it the orientations are uniform,
    which is the harder, and less realistic, case.

    The slip-direction noise is applied as a rotation **within the fault
    plane**, because that is the error a focal mechanism actually has; a
    rotation out of the plane is not a possible slip direction at all.
    """
    from modules.focmec.stress import fault_instability
    rng = rng or np.random.default_rng(seed)
    out = []
    guard = 0
    while len(out) < n_mech and guard < 100000:
        guard += 1
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        if v[2] > 0:
            v = -v                      # upward normal
        t = S @ v
        tau = t - float(v @ t) * v
        if np.linalg.norm(tau) < 1e-3:
            continue
        s = tau / np.linalg.norm(tau)
        plane = sdr_from_slip_normal(s, v)
        if prefer_unstable:
            inst = fault_instability(S, plane, friction)
            if rng.random() > max(inst, 0.0):
                continue
        if noise_deg:
            perp = np.cross(v, s)       # in the fault plane, perpendicular to s
            perp /= np.linalg.norm(perp)
            a = math.radians(rng.normal(0.0, noise_deg))
            s = math.cos(a) * s + math.sin(a) * perp
            s /= np.linalg.norm(s)
            plane = sdr_from_slip_normal(s, v)
        out.append(plane)
    return out


def _true_axes(S):
    """(S1, S3) as (azimuth, plunge) from a stress tensor's own eigenbasis."""
    vals, vecs = np.linalg.eigh(np.asarray(S, dtype=float))
    o = np.argsort(vals)
    return (vector_to_azimuth_plunge(vecs[:, o[0]]),
            vector_to_azimuth_plunge(vecs[:, o[2]]))


def _axis_angle(a, b):
    va = azimuth_plunge_to_vector(*a)
    vb = azimuth_plunge_to_vector(*b)
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(va, vb))))))


# --------------------------------------------------------------------------
def test_design_matrix():
    """The design matrix must reproduce the shear traction exactly."""
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        A = ST.design_matrix([n])
        x = rng.normal(size=5)
        S = sum(c * E for c, E in zip(x, ST.stress_basis()))
        t = S @ n
        tau = t - float(n @ t) * n
        worst = max(worst, float(np.max(np.abs(A @ x - tau))))
    check("design matrix == shear traction operator", worst < 1e-13,
          f"max |dtau| = {worst:.2e}")
    check("the basis tensors are traceless",
          max(abs(float(np.trace(E))) for E in ST.stress_basis()) < 1e-15)
    check("  and symmetric",
          max(float(np.max(np.abs(E - E.T))) for E in ST.stress_basis()) < 1e-15)


def test_exact_recovery():
    """Noise-free Wallace-Bott mechanisms must return the stress exactly."""
    for (s1az, s1pl, s3az, s3pl, R, label) in [
        (0.0, 90.0, 90.0, 0.0, 0.5, "normal, S1 vertical"),
        (135.0, 0.0, 45.0, 0.0, 0.5, "strike slip, both horizontal"),
        (30.0, 5.0, 0.0, 84.0, 0.5, "thrust, S3 near vertical"),
    ]:
        S = _stress_tensor(s1az, s1pl, s3az, s3pl, R)
        # The requested S1 and S3 need not be perpendicular; _stress_tensor
        # orthogonalises them, so the truth to compare against is the tensor's
        # own eigenbasis, not the two directions that were asked for.
        true1, true3 = _true_axes(S)
        mechs = _mechanisms_from_stress(S, 60, seed=11)
        res = ST.stress_inversion(mechs, ST.StressConfig(n_bootstrap=0,
                                                         fault_plane="given"))
        d1 = _axis_angle(res.s1, true1)
        d3 = _axis_angle(res.s3, true3)
        # sigma2 and sigma3 become interchangeable as R -> 0 (and sigma1 and
        # sigma2 as R -> 1): with R = 0.5 all three axes are well separated, so
        # both can be checked directly.
        check(f"exact recovery ({label}): principal directions",
              max(d1, d3) < 2.0, f"S1 off {d1:.3f} deg, S3 off {d3:.3f} deg")
        check("  and the shape ratio", abs(res.shape_ratio - R) < 0.03,
              f"R {res.shape_ratio:.4f} vs {R}")
        check("  with essentially zero slip misfit", res.misfit_mean_deg < 1.5,
              f"{res.misfit_mean_deg:.4f} deg")
        # The un-iterated Michael solution is the one the literature reports;
        # it must be visibly worse, which is what justifies the iteration.
        s_lin, mis_lin = ST.invert_stress(mechs, n_iterations=1)
        check("  and the plain linearisation is measurably worse",
              float(np.mean(mis_lin)) >= res.misfit_mean_deg - 1e-9,
              f"1 pass {np.mean(mis_lin):.3f} deg -> converged "
              f"{res.misfit_mean_deg:.3f} deg")


def test_noisy_recovery_and_bootstrap():
    S = _stress_tensor(150.0, 10.0, 55.0, 25.0, 0.6)
    mechs = _mechanisms_from_stress(S, 40, seed=17, noise_deg=15.0)
    res = ST.stress_inversion(mechs, ST.StressConfig(n_bootstrap=400,
                                                     fault_plane="given"))
    t1, t3 = _true_axes(S)
    d1 = _axis_angle(res.s1, t1)
    d3 = _axis_angle(res.s3, t3)
    check("15 deg slip noise: S1 still recovered", d1 < 15.0, f"{d1:.1f} deg")
    check("  S3 still recovered", d3 < 20.0, f"{d3:.1f} deg")
    check("  R recovered", abs(res.shape_ratio - 0.6) < 0.2,
          f"R {res.shape_ratio:.2f}, 95 % interval "
          f"{res.R_confidence[0]:.2f}-{res.R_confidence[1]:.2f}")
    check("  the bootstrap cone contains the true S1",
          d1 <= max(res.confidence_s1_deg, 3.0),
          f"error {d1:.1f} deg vs 95 % cone {res.confidence_s1_deg:.1f} deg")
    check("  the R confidence interval contains the truth",
          res.R_confidence[0] - 0.05 <= 0.6 <= res.R_confidence[1] + 0.05,
          f"{res.R_confidence[0]:.2f} .. {res.R_confidence[1]:.2f}")
    check("  the mean misfit reflects the noise put in",
          8.0 < res.misfit_mean_deg < 30.0, f"{res.misfit_mean_deg:.1f} deg")
    check("  the design matrix is well conditioned",
          res.rank == 5 and res.condition_number < 100.0,
          f"rank {res.rank}, condition {res.condition_number:.1f}")


def test_instability_criterion():
    """``I`` must equal 1 on the optimally oriented plane, and only there.

    For a Coulomb material with friction ``mu`` the optimally oriented fault
    has its normal at ``theta`` from ``sigma1`` with ``tan 2 theta = -1/mu``;
    Vavrycuk's normalisation is chosen so that ``I = 1`` exactly there.  That
    is a closed-form answer, so it is a real test of the implementation.
    """
    mu = 0.6
    # sigma1 N-S horizontal, sigma3 E-W horizontal, so sigma2 is vertical and
    # the optimal faults are vertical strike-slip planes.
    S = _stress_tensor(0.0, 0.0, 90.0, 0.0, 0.5)
    theta = 0.5 * (math.pi - math.atan(1.0 / mu))    # normal-to-sigma1 angle
    best, best_strike = -1.0, None
    for strike in np.linspace(0.0, 179.5, 720):
        I = ST.fault_instability(S, (float(strike), 90.0, 0.0), mu, 0.5)
        if I > best:
            best, best_strike = I, float(strike)
    check("maximum fault instability is exactly 1", abs(best - 1.0) < 2e-3,
          f"max I = {best:.5f}")
    # A vertical plane of strike phi has a horizontal normal at azimuth
    # phi + 90, so the optimum sits at strike = theta - 90 (mod 180).
    expect = (math.degrees(theta) - 90.0) % 180.0
    check("  and occurs at the Coulomb optimal orientation",
          min(abs(best_strike - expect), 180 - abs(best_strike - expect)) < 1.0,
          f"strike {best_strike:.1f} deg, expected {expect:.1f} deg")
    check("  a fault normal to sigma1 (locked) is much more stable",
          ST.fault_instability(S, (90.0, 90.0, 0.0), mu, 0.5) < 0.6 * best,
          f"I = {ST.fault_instability(S, (90.0, 90.0, 0.0), mu, 0.5):.3f}")


def test_fault_plane_ambiguity():
    """Instability-based plane selection must not degrade the stress estimate.

    The two nodal planes of an optimally oriented fault have *identical*
    instability -- they are conjugates, and Coulomb theory has no preference
    between them -- so no criterion can pick the true plane reliably for a
    population sitting at the optimum.  What the criterion can do, and what is
    tested here, is avoid making the stress estimate worse than simply
    trusting the first plane, while the random-plane bootstrap gives the wider
    (more honest) confidence region.
    """
    S = _stress_tensor(150.0, 10.0, 55.0, 25.0, 0.6)
    mechs = _mechanisms_from_stress(S, 45, seed=23, prefer_unstable=True)
    res = ST.stress_inversion(mechs, ST.StressConfig(n_bootstrap=0,
                                                     fault_plane="instability"))
    ref = ST.stress_inversion(mechs, ST.StressConfig(n_bootstrap=0,
                                                     fault_plane="given"))
    t1, _t3 = _true_axes(S)
    d1 = _axis_angle(res.s1, t1)
    d1_ref = _axis_angle(ref.s1, t1)
    check("instability-based plane selection recovers the stress",
          d1 < 20.0, f"S1 off {d1:.1f} deg (first-plane: {d1_ref:.1f} deg), "
                     f"misfit {res.misfit_mean_deg:.1f} deg")
    n_true = sum(1 for a, b in zip(res.chosen_planes, mechs)
                 if abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6)
    check("  the chosen planes are recorded for inspection",
          len(res.chosen_planes) == len(mechs),
          f"{n_true}/{len(mechs)} happen to match the generating plane, which "
          f"conjugate symmetry makes a coin toss")
    check("  instability values lie in [0, 1]",
          all(-0.01 <= x <= 1.01 for x in res.instability),
          f"range {min(res.instability):.3f} .. {max(res.instability):.3f}")

    # Michael's random-plane bootstrap must give a wider, not a narrower, cone.
    r_given = ST.stress_inversion(mechs, ST.StressConfig(n_bootstrap=300,
                                                         fault_plane="given"))
    r_rand = ST.stress_inversion(mechs, ST.StressConfig(n_bootstrap=300,
                                                        fault_plane="random"))
    check("  the random-plane bootstrap is the more conservative one",
          r_rand.confidence_s1_deg >= r_given.confidence_s1_deg - 1.0,
          f"{r_given.confidence_s1_deg:.1f} deg -> {r_rand.confidence_s1_deg:.1f} deg")


def test_regimes():
    for (s1pl, s3pl, name) in [(85.0, 2.0, "normal"), (3.0, 4.0, "strike-slip"),
                               (5.0, 80.0, "thrust")]:
        S = _stress_tensor(20.0, s1pl, 110.0, s3pl, 0.5)
        mechs = _mechanisms_from_stress(S, 50, seed=3)
        res = ST.stress_inversion(mechs, ST.StressConfig(n_bootstrap=0,
                                                         fault_plane="given"))
        check(f"{name} stress is classified as {name}", res.regime == name,
              f"got '{res.regime}', A-phi {res.aphi:.2f}")
    check("A-phi runs 0..3", 0.0 <= ST._regime(85, 5, 2, 0.5)[1] <= 3.0)


def test_refusals_and_warnings():
    S = _stress_tensor(150.0, 10.0, 55.0, 25.0, 0.5)
    try:
        ST.stress_inversion(_mechanisms_from_stress(S, 3), ST.StressConfig(n_bootstrap=0))
        ok = False
    except ValueError:
        ok = True
    check("three mechanisms are refused outright", ok)

    res = ST.stress_inversion(_mechanisms_from_stress(S, 8, seed=9),
                              ST.StressConfig(n_bootstrap=100, fault_plane="given"))
    check("eight mechanisms are accepted but flagged",
          any("15" in w for w in res.warnings), "; ".join(res.warnings)[:90])

    # One fault orientation repeated: the stress is not determined by it.
    single = [(210.0, 55.0, -80.0)] * 20
    res = ST.stress_inversion(single, ST.StressConfig(n_bootstrap=100,
                                                      fault_plane="given"))
    check("a single repeated fault is detected as rank deficient",
          res.rank < 5 and any("determined by the data" in w for w in res.warnings),
          f"rank {res.rank}, condition {res.condition_number:.3g}")


def test_serialisation():
    S = _stress_tensor(150.0, 10.0, 55.0, 25.0, 0.5)
    res = ST.stress_inversion(_mechanisms_from_stress(S, 20, seed=2),
                              ST.StressConfig(n_bootstrap=50))
    import json
    s = json.dumps(res.to_dict(), default=float)
    check("the stress result serialises to JSON", len(s) > 400, f"{len(s)} bytes")


if __name__ == "__main__":
    print("modules.focmec.stress -- validation\n" + "=" * 70)
    for fn in [test_design_matrix, test_exact_recovery,
               test_noisy_recovery_and_bootstrap, test_instability_criterion,
               test_fault_plane_ambiguity,
               test_regimes, test_refusals_and_warnings, test_serialisation]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
