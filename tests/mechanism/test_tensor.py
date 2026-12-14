"""
Validation of :mod:`modules.mechanism.tensor`.

Every check here is against an independent closed form, an algebraic identity
or a published reference value -- never against another function in the same
file computing the same thing a second way, except where the two derivations
are genuinely independent (the dyadic and the expanded Aki & Richards form).
"""
from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.mechanism import tensor as T   # noqa: E402

RNG = np.random.default_rng(20260920)
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


def _random_sdr(n):
    """Uniform-in-orientation sample of (strike, dip, rake)."""
    strike = RNG.uniform(0, 360, n)
    dip = np.degrees(np.arccos(RNG.uniform(0, 1, n)))       # uniform on the sphere
    rake = RNG.uniform(-180, 180, n)
    return np.column_stack([strike, dip, rake])


# --------------------------------------------------------------------------
def test_dyadic_matches_aki_richards():
    """M = M0 (s n + n s) must equal the expanded eq. (4.83) term by term."""
    worst = 0.0
    for s, d, r in _random_sdr(500):
        a = T.mt_from_sdr(s, d, r, 1.0)
        b = T.mt_from_sdr_explicit(s, d, r, 1.0)
        worst = max(worst, float(np.max(np.abs(a - b))))
    check("dyadic form == Aki & Richards eq. (4.83)", worst < 1e-12,
          f"max |dM| = {worst:.2e}")


def test_double_couple_properties():
    """A shear dislocation is traceless with eigenvalues (+M0, 0, -M0)."""
    worst_tr = worst_ev = 0.0
    for s, d, r in _random_sdr(500):
        M = T.mt_from_sdr(s, d, r, 3.7e15)
        worst_tr = max(worst_tr, abs(float(np.trace(M))) / 3.7e15)
        ev = np.sort(np.linalg.eigvalsh(M))[::-1] / 3.7e15
        worst_ev = max(worst_ev, float(np.max(np.abs(ev - np.array([1.0, 0.0, -1.0])))))
    check("double couple is traceless", worst_tr < 1e-14, f"max |tr|/M0 = {worst_tr:.2e}")
    check("double couple eigenvalues are (+M0, 0, -M0)", worst_ev < 1e-12,
          f"max |dlambda|/M0 = {worst_ev:.2e}")


def test_sdr_roundtrip():
    """strike/dip/rake -> tensor -> nodal planes must return the input plane."""
    worst = 0.0
    bad = None
    for s, d, r in _random_sdr(800):
        if d < 1.0:            # a horizontal plane has no defined strike
            continue
        M = T.mt_from_sdr(s, d, r, 1.0)
        p1, p2 = T.nodal_planes(M)
        e = min(_plane_distance((s, d, r), p1.as_tuple()),
                _plane_distance((s, d, r), p2.as_tuple()))
        if e > worst:
            worst, bad = e, (s, d, r)
    check("SDR -> M -> nodal planes round-trips", worst < ANG_TOL,
          f"max error {worst:.2e} deg at {bad}")


#: Tolerance for angles recovered through an ``arccos`` of a dot product.  The
#: dot product of two unit vectors that agree to machine precision differs from
#: 1 by ~1e-16, and ``arccos`` turns that into ~1e-8 rad = 6e-7 deg: the loss is
#: in the measurement, not in the code under test.
ANG_TOL = 1.0e-4


def _plane_distance(a, b):
    """Angular difference between two (strike, dip, rake) triples, in degrees.

    Compared through the slip and normal vectors so that the 0/360 wrap and the
    (s, n) -> (-s, -n) equivalence do not produce spurious differences.
    """
    sa, na = T.slip_and_normal(*a)
    sb, nb = T.slip_and_normal(*b)
    d1 = np.degrees(np.arccos(np.clip(abs(float(np.dot(sa, sb))), -1, 1)))
    d2 = np.degrees(np.arccos(np.clip(abs(float(np.dot(na, nb))), -1, 1)))
    return max(d1, d2)


def test_aux_plane_involution():
    """Taking the auxiliary plane twice returns the original plane."""
    worst = 0.0
    for s, d, r in _random_sdr(500):
        if d < 1.0:
            continue
        back = T.aux_plane(*T.aux_plane(s, d, r))
        worst = max(worst, _plane_distance((s, d, r), back))
    check("auxiliary plane is an involution", worst < ANG_TOL, f"max {worst:.2e} deg")


def test_aux_plane_is_orthogonal():
    """The two nodal planes of a double couple are perpendicular."""
    worst = 0.0
    for s, d, r in _random_sdr(400):
        _, n1 = T.slip_and_normal(s, d, r)
        _, n2 = T.slip_and_normal(*T.aux_plane(s, d, r))
        worst = max(worst, abs(float(np.dot(n1, n2))))
    check("nodal planes are mutually perpendicular", worst < 1e-12,
          f"max |n1.n2| = {worst:.2e}")


def test_known_mechanisms():
    """Textbook end members, checked against their known tensors and axes."""
    # Pure vertical strike-slip on a N-S right-lateral fault:
    # strike 0, dip 90, rake 180 -> M_NE = -M0 (A&R eq. 4.83), P at 135, T at 45.
    M = T.mt_from_sdr(0.0, 90.0, 180.0, 1.0)
    expect = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    check("vertical right-lateral N-S strike slip tensor",
          np.max(np.abs(M - expect)) < 1e-12,
          f"max |dM| = {np.max(np.abs(M - expect)):.2e}")
    ax = T.principal_axes(M)
    # Right-lateral slip puts the P axis 45 deg clockwise of the strike --
    # the San Andreas (strike ~N40W, right lateral) has P at ~N5E.
    check("  its P axis is horizontal at 045 deg",
          abs(ax["P"].plunge) < 1e-6 and min(abs(ax["P"].azimuth - 45.0),
                                             abs(ax["P"].azimuth - 225.0)) < 1e-6,
          f"az {ax['P'].azimuth:.3f} pl {ax['P'].plunge:.3f}")
    check("  its T axis is horizontal at 315 deg",
          abs(ax["T"].plunge) < 1e-6 and min(abs(ax["T"].azimuth - 315.0),
                                             abs(ax["T"].azimuth - 135.0)) < 1e-6,
          f"az {ax['T'].azimuth:.3f} pl {ax['T'].plunge:.3f}")

    # A 45 deg thrust on a N-S fault shortens horizontally E-W and extends
    # vertically, so its tensor is diagonal with Myy = -M0, Mzz = +M0.
    M = T.mt_from_sdr(0.0, 45.0, 90.0, 1.0)
    check("45 deg thrust on a N-S fault is diag(0, -M0, +M0)",
          abs(M[2, 2] - 1.0) < 1e-12 and abs(M[1, 1] + 1.0) < 1e-12
          and abs(M[0, 0]) < 1e-12 and np.max(np.abs(M - np.diag(np.diag(M)))) < 1e-12,
          f"diag = {np.diag(M)}")
    ax = T.principal_axes(M)
    check("  its P axis is horizontal E-W",
          abs(ax["P"].plunge) < 1e-9, f"plunge {ax['P'].plunge:.3f}")
    check("  its T axis plunges 90 deg (vertical)",
          abs(ax["T"].plunge - 90.0) < 1e-6, f"plunge {ax['T'].plunge:.3f}")


def test_frame_conversions():
    """NED <-> USE must be an exact involution and preserve the invariants."""
    worst = 0.0
    inv = 0.0
    for s, d, r in _random_sdr(300):
        M = T.mt_from_sdr(s, d, r, 2.0e14)
        back = T.use_to_ned(T.ned_to_use(M))
        worst = max(worst, float(np.max(np.abs(M - back))) / 2.0e14)
        inv = max(inv, abs(float(np.trace(T.ned_to_use(M)) - np.trace(M))) / 2.0e14)
    check("NED <-> USE round-trips exactly", worst < 1e-15, f"max {worst:.2e}")
    check("NED <-> USE preserves the trace", inv < 1e-15, f"max {inv:.2e}")

    # A vertical dip-slip source has Mrr = Mzz; check one explicit component map.
    M = T.mt_from_sdr(30.0, 60.0, -120.0, 1.0)
    U = T.ned_to_use(M)
    ok = (abs(U[0, 0] - M[2, 2]) < 1e-14 and abs(U[1, 1] - M[0, 0]) < 1e-14
          and abs(U[2, 2] - M[1, 1]) < 1e-14 and abs(U[0, 1] - M[0, 2]) < 1e-14
          and abs(U[0, 2] + M[1, 2]) < 1e-14 and abs(U[1, 2] + M[0, 1]) < 1e-14)
    check("USE components map as (Mrr,Mtt,Mpp,Mrt,Mrp,Mtp) = (Mzz,Mxx,Myy,Mxz,-Myz,-Mxy)", ok)


def test_decomposition_end_members():
    """Explosion, pure CLVD and pure DC must decompose to 100 % of themselves."""
    d = T.decompose(np.eye(3) * 1.0e13)
    check("explosion is 100 % isotropic",
          abs(d.iso_percent - 100.0) < 1e-9 and abs(d.dc_percent) < 1e-9
          and abs(d.clvd_percent) < 1e-9, f"{d.iso_percent:.4f} %")
    check("  its lune latitude is +90 deg", abs(d.lune_delta - 90.0) < 1e-6,
          f"{d.lune_delta:.4f}")
    check("  its Hudson k is +1", abs(d.hudson_k - 1.0) < 1e-9, f"{d.hudson_k:.4f}")

    d = T.decompose(np.eye(3) * -1.0e13)
    check("implosion is -100 % isotropic", abs(d.iso_percent + 100.0) < 1e-9)

    clvd = np.diag([2.0, -1.0, -1.0]) * 1.0e13
    d = T.decompose(clvd)
    check("pure CLVD is 100 % CLVD",
          abs(abs(d.clvd_percent) - 100.0) < 1e-9 and abs(d.dc_percent) < 1e-9,
          f"{d.clvd_percent:+.4f} %")
    check("  its |epsilon| is 0.5", abs(abs(d.epsilon) - 0.5) < 1e-12,
          f"{d.epsilon:+.6f}")
    check("  its |lune longitude| is 30 deg", abs(abs(d.lune_gamma) - 30.0) < 1e-6,
          f"{d.lune_gamma:+.4f}")
    check("  its |Hudson T| is 1", abs(abs(d.hudson_t) - 1.0) < 1e-12,
          f"{d.hudson_t:+.4f}")

    worst_dc = 0.0
    worst_m0 = 0.0
    for s, dd, r in _random_sdr(300):
        M0 = 4.4e15
        dec = T.decompose(T.mt_from_sdr(s, dd, r, M0))
        worst_dc = max(worst_dc, abs(dec.dc_percent - 100.0))
        for m in (dec.m0_dc, dec.m0_silver_jordan, dec.m0_bowers_hudson):
            worst_m0 = max(worst_m0, abs(m - M0) / M0)
    check("random double couples decompose to 100 % DC", worst_dc < 1e-9,
          f"max deviation {worst_dc:.2e} %")
    check("all three scalar-moment definitions agree for a DC", worst_m0 < 1e-12,
          f"max relative difference {worst_m0:.2e}")
    check("lune longitude of a DC is 0", abs(T.decompose(
        T.mt_from_sdr(12, 34, 56, 1.0)).lune_gamma) < 1e-9)


def test_percentages_sum():
    """iso + dc + clvd = 100 % for any tensor, by construction."""
    worst = 0.0
    for _ in range(400):
        A = RNG.normal(size=(3, 3))
        M = A + A.T
        d = T.decompose(M)
        worst = max(worst, abs(abs(d.iso_percent) + abs(d.dc_percent)
                               + abs(d.clvd_percent) - 100.0))
    check("|iso| + |dc| + |clvd| = 100 % for random tensors", worst < 1e-9,
          f"max deviation {worst:.2e}")


def test_lune_roundtrip():
    """(gamma, delta) -> eigenvalues -> (gamma, delta) must be the identity."""
    worst = 0.0
    for g in np.linspace(-30, 30, 13):
        for dl in np.linspace(-89, 89, 15):
            lam = T.lune_to_eigenvalues(g, dl)
            gg, dd = T.lune_coordinates(np.diag(lam))
            worst = max(worst, max(abs(gg - g), abs(dd - dl)))
    check("lune coordinates round-trip", worst < 1e-6, f"max {worst:.2e} deg")


def test_tape_tape_parameterisation():
    """A Tape & Tape tensor must have the requested source type and moment."""
    worst_g = worst_d = worst_m = 0.0
    for g in (-30, -15, 0, 12, 30):
        for dl in (-60, -20, 0, 35, 80):
            M = T.tape_tape_to_mt(g, dl, 210.0, 55.0, -80.0, m0=1.3e15)
            dec = T.decompose(M)
            worst_g = max(worst_g, abs(dec.lune_gamma - g))
            worst_d = max(worst_d, abs(dec.lune_delta - dl))
            worst_m = max(worst_m, abs(dec.m0_silver_jordan - 1.3e15) / 1.3e15)
    check("Tape & Tape parameterisation reproduces (gamma, delta)",
          max(worst_g, worst_d) < 1e-6, f"max {max(worst_g, worst_d):.2e} deg")
    check("Tape & Tape parameterisation reproduces M0", worst_m < 1e-12,
          f"max {worst_m:.2e}")
    check("its gamma = delta = 0 case is a pure double couple",
          T.decompose(T.tape_tape_to_mt(0, 0, 210, 55, -80)).dc_percent > 100 - 1e-9)


def test_kagan_angle():
    """Kagan angle: zero for identical, symmetric, bounded by 120 deg."""
    worst_self = 0.0
    for s, d, r in _random_sdr(200):
        worst_self = max(worst_self, T.kagan_angle((s, d, r), (s, d, r)))
    check("Kagan angle of a mechanism with itself is 0", worst_self < 1e-7,
          f"max {worst_self:.2e} deg")

    # The auxiliary plane describes the *same* source: the angle must be 0.
    worst_aux = 0.0
    for s, d, r in _random_sdr(200):
        worst_aux = max(worst_aux, T.kagan_angle((s, d, r), T.aux_plane(s, d, r)))
    check("Kagan angle to the auxiliary plane is 0", worst_aux < 1e-7,
          f"max {worst_aux:.2e} deg")

    asym = 0.0
    mx = 0.0
    a = _random_sdr(200)
    b = _random_sdr(200)
    for p, q in zip(a, b):
        k1 = T.kagan_angle(p, q)
        k2 = T.kagan_angle(q, p)
        asym = max(asym, abs(k1 - k2))
        mx = max(mx, k1)
    check("Kagan angle is symmetric", asym < 1e-9, f"max |k(a,b)-k(b,a)| = {asym:.2e}")
    check("Kagan angle never exceeds 120 deg", mx <= 120.0 + 1e-9,
          f"max observed {mx:.3f} deg")

    # A 90 deg rotation of a vertical strike-slip about the vertical axis maps
    # right-lateral to left-lateral on the conjugate plane: the same source.
    check("strike-slip rotated 90 deg about the vertical is the same source",
          T.kagan_angle((0, 90, 180), (90, 90, 0)) < 1e-7,
          f"{T.kagan_angle((0, 90, 180), (90, 90, 0)):.3e} deg")
    # Two vertical strike-slip sources differing only in strike share the
    # vertical B axis, so the rotation between them is exactly that difference
    # in strike -- until the 90 deg symmetry of the double couple folds it back.
    # At 90 deg the sense of slip has reversed (left lateral N-S becomes right
    # lateral N-S), so the P and T axes have exchanged: a 90 deg rotation, the
    # largest separation two vertical strike-slip sources can have.
    for dstrike, expect in [(0, 0), (12, 12), (20, 20), (44, 44),
                            (50, 50), (70, 70), (90, 90)]:
        k = T.kagan_angle((0, 90, 0), (dstrike, 90, 0))
        check(f"  strike-slip pair {dstrike:>3} deg apart -> Kagan {expect} deg",
              abs(k - expect) < 1e-6, f"{k:.6f} deg")
    # Thrust and normal on the same plane are related by a 90 deg rotation
    # about their common (horizontal) null axis.
    k = T.kagan_angle((0, 45, 90), (0, 45, -90))
    check("thrust vs normal on the same plane is a 90 deg rotation",
          abs(k - 90.0) < 1e-6, f"{k:.6f} deg")


def test_mw_scale():
    """Mw from M0 must satisfy the IASPEI definition at reference points."""
    check("Mw(M0 = 10^16.1 N m) = 4.666...",
          abs(T.mw_from_m0(10 ** 16.1) - (2.0 / 3.0) * (16.1 - 9.1)) < 1e-12)
    worst = 0.0
    for mw in np.linspace(-1, 9, 41):
        worst = max(worst, abs(T.mw_from_m0(T.m0_from_mw(mw)) - mw))
    check("Mw <-> M0 round-trips", worst < 1e-12, f"max {worst:.2e}")


def test_momenttensor_object():
    mt = T.MomentTensor.from_sdr(210.0, 55.0, -80.0, m0=2.5e15, source="unit test")
    check("MomentTensor reports the requested Mw",
          abs(mt.mw - T.mw_from_m0(2.5e15)) < 1e-9, f"Mw {mt.mw:.4f}")
    check("MomentTensor recognises a pure double couple", mt.is_double_couple)
    back = T.MomentTensor.from_dict(mt.to_dict())
    check("MomentTensor serialises and reloads",
          np.max(np.abs(back.m - mt.m)) < 1e-9)
    check("best_double_couple of a DC is itself",
          T.kagan_angle(mt.planes[0].as_tuple(),
                        mt.best_double_couple().planes[0].as_tuple()) < 1e-7)
    mt2 = T.MomentTensor(T.mt_from_sdr(210, 55, -80, 1.0) + np.eye(3) * 0.35)
    check("an isotropic component is detected",
          mt2.decomposition.iso_percent > 20.0,
          f"iso {mt2.decomposition.iso_percent:.1f} %")
    check("  and its best double couple is unchanged in orientation",
          T.kagan_angle(mt2.planes[0].as_tuple(), (210, 55, -80)) < 1e-7)


def test_normalisation():
    """Out-of-range angles must normalise to the canonical description."""
    for s, d, r in [(210, 55, -80), (30, 89, 179), (0, 1, -1)]:
        a = T.normalise_strike_dip_rake(s + 720, d, r)
        check(f"normalise({s}+720, {d}, {r})", _plane_distance(a, (s, d, r)) < 1e-9,
              f"-> {tuple(round(x, 4) for x in a)}")


if __name__ == "__main__":
    print("modules.mechanism.tensor -- validation\n" + "=" * 70)
    for fn in [test_dyadic_matches_aki_richards, test_double_couple_properties,
               test_sdr_roundtrip, test_aux_plane_involution,
               test_aux_plane_is_orthogonal, test_known_mechanisms,
               test_frame_conversions, test_decomposition_end_members,
               test_percentages_sum, test_lune_roundtrip,
               test_tape_tape_parameterisation, test_kagan_angle,
               test_mw_scale, test_momenttensor_object, test_normalisation]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
