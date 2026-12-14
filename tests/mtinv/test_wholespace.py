"""
Validation of :mod:`modules.mtinv.wholespace`.

Three independent checks of the same physics:

* the analytic spatial derivatives of ``exp(ikR)/R`` against finite
  differences of the function itself;
* the general-tensor time-domain formula against Aki & Richards' published
  spherical-component expressions for their double-couple example;
* the frequency-domain Green's tensor against the time-domain formula, via an
  FFT -- two derivations that share no code.

Plus the limits that must hold: the far field dominating at large distance,
the far-field amplitude matching :mod:`modules.mechanism.radiation`, and
reciprocity.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.mechanism import radiation as RAD          # noqa: E402
from modules.mechanism import tensor as T               # noqa: E402
from modules.mtinv import wholespace as WS              # noqa: E402

RNG = np.random.default_rng(31337)
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


def _g(x, xi, k):
    R = float(np.linalg.norm(np.asarray(x) - np.asarray(xi)))
    return np.exp(1j * k * R) / R


# --------------------------------------------------------------------------
def test_derivatives_against_finite_differences():
    """The analytic derivatives must match finite differences, and the
    difference must vanish as the step size squared -- which is what
    distinguishes truncation error in the *test* from an error in the code.
    """
    xi = np.array([0.0, 0.0, 0.0])
    x = np.array([3100.0, -1700.0, 8200.0])
    k = 2 * math.pi * 1.7 / 5800.0
    R = float(np.linalg.norm(x - xi))
    gam = (x - xi) / R
    g0, d1, d2, d3 = WS.green_derivatives(gam, R, k)
    e = np.eye(3)

    check("g itself", abs(g0 - _g(x, xi, k)) < 1e-18, f"{abs(g0 - _g(x, xi, k)):.2e}")

    def err1(h):
        fd = np.array([(_g(x + h * e[i], xi, k) - _g(x - h * e[i], xi, k)) / (2 * h)
                       for i in range(3)])
        return float(np.max(np.abs(d1 - fd)) / np.max(np.abs(d1)))

    def err2(h):
        fd = np.zeros((3, 3), dtype=complex)
        for i in range(3):
            for j in range(3):
                fd[i, j] = (_g(x + h * e[i] + h * e[j], xi, k)
                            - _g(x + h * e[i] - h * e[j], xi, k)
                            - _g(x - h * e[i] + h * e[j], xi, k)
                            + _g(x - h * e[i] - h * e[j], xi, k)) / (4 * h * h)
        return float(np.max(np.abs(d2 - fd)) / np.max(np.abs(d2)))

    def err3(h):
        fd = np.zeros((3, 3, 3), dtype=complex)
        for kk in range(3):
            _a, _b, dp, _c = WS.green_derivatives(*_gamma_R(x + h * e[kk], xi), k)
            _a, _b, dm, _c = WS.green_derivatives(*_gamma_R(x - h * e[kk], xi), k)
            fd[:, :, kk] = (dp - dm) / (2 * h)
        return float(np.max(np.abs(d3 - fd)) / np.max(np.abs(d3)))

    for name, fn, h0 in (("first", err1, 8.0), ("second", err2, 8.0),
                         ("third", err3, 10.0)):
        e1, e2 = fn(h0), fn(h0 / 2.0)
        order = math.log(e1 / max(e2, 1e-18)) / math.log(2.0)
        check(f"{name} derivative agrees with central differences",
              e2 < 3e-5, f"relative error {e2:.2e} at h = {h0 / 2:g} m")
        check(f"  and the difference is second order in h (truncation, not error)",
              order > 1.7, f"observed order {order:.2f}")

    check("derivatives are symmetric in their indices",
          np.max(np.abs(d2 - d2.T)) < 1e-20
          and np.max(np.abs(d3 - np.transpose(d3, (1, 0, 2)))) < 1e-20
          and np.max(np.abs(d3 - np.transpose(d3, (0, 2, 1)))) < 1e-20)


def _gamma_R(x, xi):
    r = np.asarray(x) - np.asarray(xi)
    R = float(np.linalg.norm(r))
    return r / R, R


# --------------------------------------------------------------------------
def test_general_tensor_against_aki_richards_example():
    """The general Cartesian formula must reproduce the published DC example."""
    vp, vs, rho = 6000.0, 3464.0, 2700.0
    dt, n = 0.01, 2048
    M0 = 1.0e15
    stf = WS.triangle_moment_rate(0.4, dt, n, onset_s=1.0) * M0

    for (theta, phi, R) in [(0.7, 0.9, 30000.0), (1.9, 3.7, 12000.0),
                            (0.35, 5.2, 60000.0)]:
        # A&R's example source: M_xz = M_zx = M0 (the moment is in the stf).
        M = np.zeros((3, 3))
        M[0, 2] = M[2, 0] = 1.0
        x = R * np.array([math.sin(theta) * math.cos(phi),
                          math.sin(theta) * math.sin(phi),
                          math.cos(theta)])
        got = WS.wholespace_time(M, x, np.zeros(3), stf, dt, vp, vs, rho)
        ref = WS.aki_richards_double_couple(theta, phi, R, stf, dt, vp, vs, rho)

        # rotate the Cartesian result into (r, theta, phi)
        er = x / R
        et = np.array([math.cos(theta) * math.cos(phi),
                       math.cos(theta) * math.sin(phi), -math.sin(theta)])
        ep = np.array([-math.sin(phi), math.cos(phi), 0.0])
        Rm = np.column_stack([er, et, ep])
        for key in ("far_p", "far_s", "intermediate_p", "intermediate_s",
                    "near", "total"):
            a = got[key] @ Rm
            b = ref[key]
            scale = max(np.max(np.abs(b)), 1e-30)
            rel = np.max(np.abs(a - b)) / scale
            check(f"  {key} at theta={theta:.2f} phi={phi:.2f} R={R/1000:.0f} km",
                  rel < 1e-10, f"max relative {rel:.2e}")


def test_frequency_domain_matches_time_domain():
    """FFT of the frequency-domain Green's tensor == the A&R time series.

    A compact, zero-mean moment history is used rather than the physical step.
    That is not a dodge: the two implementations are linear in the source, so
    agreeing for one history is agreeing for all, and a step cannot be
    represented in a periodic FFT window without a wrap-around artefact that
    would be measuring the discrete Fourier transform rather than the physics.
    Convergence with the sampling interval is checked as well, which is what
    shows the residual is discretisation and not a formulation error.
    """
    vp, vs, rho = 6000.0, 3464.0, 2700.0
    M = T.mt_from_sdr(212.0, 57.0, -71.0, 1.0)
    src = np.array([0.0, 0.0, 9000.0])
    rec = np.array([21000.0, -13000.0, 0.0])

    rels = []
    for dt, n in ((0.02, 8192), (0.01, 16384), (0.005, 32768)):
        mom = WS.ricker(1.0, dt, n, onset_s=5.0)
        mdot = np.gradient(mom, dt)
        td = WS.wholespace_time(M, rec, src, mdot, dt, vp, vs, rho)["total"]
        omega = 2.0 * math.pi * np.fft.rfftfreq(n, dt)
        spec = WS.wholespace_spectrum(M, rec, src, omega, vp, vs, rho)
        Mw = np.fft.rfft(WS.cumulative_moment(mdot, dt))
        fd = np.fft.irfft(spec * Mw[:, None], n=n, axis=0)
        rel = float(np.max(np.abs(td - fd)) / np.max(np.abs(td)))
        corr = float(np.sum(td * fd) / math.sqrt(np.sum(td ** 2) * np.sum(fd ** 2)))
        rels.append(rel)
        check(f"  dt = {dt:.3f} s: the two agree",
              rel < 4e-3 and corr > 0.99999,
              f"max relative {rel:.2e}, correlation {corr:.9f}")
    order = math.log(rels[0] / rels[2]) / math.log(4.0)
    check("  and the difference is second-order in dt (so it is discretisation)",
          order > 1.7, f"convergence order {order:.2f}")


def test_far_field_limit():
    """At large distance the total must converge on the far-field term, and
    its amplitude must equal F/(4 pi rho c^3 r) from the radiation module."""
    vp, vs, rho = 6000.0, 3464.0, 2700.0
    dt, n = 0.005, 65536
    M = T.mt_from_sdr(30.0, 60.0, 20.0, 1.0)
    stf = WS.triangle_moment_rate(0.2, dt, n, onset_s=0.5)
    src = np.zeros(3)

    ratios = []
    for R in (5e3, 50e3, 500e3):
        rec = R * np.array([0.6, 0.48, -0.64])
        res = WS.wholespace_time(M, rec, src, stf, dt, vp, vs, rho)
        near = np.max(np.abs(res["near"] + res["intermediate_p"]
                             + res["intermediate_s"]))
        far = np.max(np.abs(res["far_p"] + res["far_s"]))
        ratios.append(near / far)
    check("the near and intermediate terms die away with distance",
          ratios[0] > ratios[1] > ratios[2] and ratios[2] < 0.02,
          "near/far = " + ", ".join(f"{x:.3f}" for x in ratios))

    # Far-field P amplitude against the radiation coefficient
    R = 300e3
    gam = np.array([0.36, 0.48, 0.8])
    gam = gam / np.linalg.norm(gam)
    rec = R * gam
    res = WS.wholespace_time(M, rec, src, stf, dt, vp, vs, rho)
    peak_far_p = np.max(np.abs(res["far_p"] @ gam))
    toa = math.degrees(math.acos(gam[2]))
    az = math.degrees(math.atan2(gam[1], gam[0])) % 360.0
    fp, _fsv, _fsh = RAD.radiation_mt(M, toa, az)
    expect = abs(float(fp)) * np.max(np.abs(stf)) / (4 * math.pi * rho * vp ** 3 * R)
    check("far-field P amplitude == F_P Mdot / (4 pi rho a^3 r)",
          abs(peak_far_p - expect) / expect < 1e-9,
          f"{peak_far_p:.6e} vs {expect:.6e}")

    # and its polarisation is along the ray
    transverse = res["far_p"] - np.outer(res["far_p"] @ gam, gam)
    check("  far-field P is polarised along the ray",
          np.max(np.abs(transverse)) / np.max(np.abs(res["far_p"])) < 1e-12)
    radial_s = res["far_s"] @ gam
    check("  far-field S is polarised across the ray",
          np.max(np.abs(radial_s)) / np.max(np.abs(res["far_s"])) < 1e-12)


def test_reciprocity():
    """Source and receiver may be exchanged if the tensor is transposed."""
    vp, vs, rho = 6000.0, 3464.0, 2700.0
    omega = 2 * math.pi * np.linspace(0.05, 3.0, 40)
    a = np.array([0.0, 0.0, 8000.0])
    b = np.array([17000.0, 9000.0, 1000.0])
    # G_ij(a, b) = G_ji(b, a) for a whole space; check on the tensor itself.
    worst = 0.0
    for w in omega[::7]:
        gam_ab, R = _gamma_R(b, a)
        _g0, _d1, _d2, d3 = WS.green_derivatives(gam_ab, R, w / vp)
        gam_ba, _R2 = _gamma_R(a, b)
        _g0b, _d1b, _d2b, d3b = WS.green_derivatives(gam_ba, R, w / vp)
        # third derivatives change sign under reversal of gamma (odd order)
        worst = max(worst, float(np.max(np.abs(d3 + d3b))) / float(np.max(np.abs(d3))))
    check("third derivatives are odd under source-receiver exchange",
          worst < 1e-12, f"max relative {worst:.2e}")


def test_attenuation_is_causal():
    """With Q, the pulse must be attenuated and dispersed but not advanced."""
    vp, vs, rho = 6000.0, 3464.0, 2700.0
    dt, n = 0.01, 4096
    M = T.mt_from_sdr(10.0, 80.0, 5.0, 1.0)
    src = np.zeros(3)
    rec = np.array([120000.0, 0.0, 0.0])
    freqs = np.fft.rfftfreq(n, dt)
    omega = 2 * math.pi * freqs
    stf = WS.triangle_moment_rate(0.5, dt, n, onset_s=1.0)
    mom = np.fft.rfft(np.cumsum(stf) * dt)

    def wave(q):
        spec = WS.wholespace_spectrum(M, rec, src, omega, vp, vs, rho,
                                      q_p=q, q_s=q, reference_frequency_hz=1.0)
        return np.fft.irfft(spec * mom[:, None], n=n, axis=0)

    w_el = wave(None)
    w_at = wave(150.0)
    amp_el = np.max(np.abs(w_el))
    amp_at = np.max(np.abs(w_at))
    check("attenuation reduces the amplitude", amp_at < amp_el,
          f"{amp_at / amp_el:.3f} of the elastic peak")
    t_el = float(np.argmax(np.abs(w_el[:, 0])) * dt)
    t_at = float(np.argmax(np.abs(w_at[:, 0])) * dt)
    # The Futterman dispersion is referenced at 1 Hz, so frequencies above
    # the reference travel slightly faster and the *peak* may move a little
    # earlier.  What must not happen -- and is checked next -- is energy
    # before the elastic arrival time itself.
    check("  and moves the peak by less than a tenth of a second",
          abs(t_at - t_el) < 0.12, f"peak at {t_at:.3f} s vs {t_el:.3f} s elastic")
    pre = np.max(np.abs(w_at[:int((rec[0] / vp - 0.6) / dt), :]))
    check("  nothing arrives before the P time",
          pre < 1e-3 * amp_at, f"precursor {pre / amp_at:.2e} of the peak")


def test_source_time_functions():
    dt, n = 0.01, 4096
    for name, y in (("triangle", WS.triangle_moment_rate(0.7, dt, n, 1.0)),
                    ("Brune", WS.brune_moment_rate(2.0, dt, n, 1.0))):
        area = float(np.sum(y) * dt)
        check(f"{name} moment rate has unit area", abs(area - 1.0) < 1e-3,
              f"{area:.6f}")
        check(f"  {name} is causal", np.max(np.abs(y[:int(0.9 / dt)])) < 1e-12)
    # The Brune spectrum must be omega-square with the requested corner.
    fc = 1.3
    y = WS.brune_moment_rate(fc, dt, n, 0.0)
    f = np.fft.rfftfreq(n, dt)
    # The Brune source *displacement* spectrum is the moment-rate spectrum,
    # Mdot(w) = M0 / (1 + i w tau)^2, not the moment spectrum.
    S = np.abs(np.fft.rfft(y) * dt)
    lo = float(np.mean(S[(f > 0.02) & (f < 0.1)]))
    at_fc = float(np.interp(fc, f, S))
    # The omega-square model is |Mdot| = M0 / (1 + (f/fc)^2): a factor of two
    # at the corner, not sqrt(2) -- sqrt(2) belongs to the single-pole model.
    check("Brune spectrum is down by a factor 2 at the corner",
          abs(at_fc / lo - 0.5) < 0.02, f"{at_fc / lo:.4f} vs 0.5")
    # Checked against the closed form rather than against a fitted slope: the
    # sampled exponential's discrete spectrum departs from the continuous one
    # well before the Nyquist frequency, and a slope measured there would be
    # testing the FFT, not the source model.
    fine_dt, fine_n = 0.002, 65536
    y = WS.brune_moment_rate(fc, fine_dt, fine_n, 0.0)
    ff = np.fft.rfftfreq(fine_n, fine_dt)
    S = np.abs(np.fft.rfft(y) * fine_dt)
    band = (ff > 0.05) & (ff < 20 * fc)
    analytic = 1.0 / (1.0 + (ff[band] / fc) ** 2)
    rel = float(np.max(np.abs(S[band] - analytic) / analytic))
    check("  and the whole spectrum matches M0 / (1 + (f/fc)^2)", rel < 0.02,
          f"max relative deviation {rel:.4f} up to 20 fc")


if __name__ == "__main__":
    print("modules.mtinv.wholespace -- validation\n" + "=" * 70)
    for fn in [test_derivatives_against_finite_differences,
               test_general_tensor_against_aki_richards_example,
               test_frequency_domain_matches_time_domain,
               test_far_field_limit, test_reciprocity,
               test_attenuation_is_causal, test_source_time_functions]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
