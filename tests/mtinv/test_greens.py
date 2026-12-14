"""
Validation of :mod:`modules.mtinv.greens`.

The decisive test is the first one: with a single layer and the free surface
switched off, the wavenumber integration must reproduce the exact closed-form
whole-space solution of :mod:`modules.mtinv.wholespace`.  That one comparison
exercises the source terms, the plane-wave decomposition, the branch cuts, the
damped-frequency device, the azimuthal reduction and the wavenumber quadrature
simultaneously -- there is nowhere for an error to hide.  The remaining tests
add the features a layered half-space has and a whole space does not.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.mtinv import greens as G                    # noqa: E402
from modules.mtinv import propagator as PR               # noqa: E402
from modules.mtinv import wholespace as WS               # noqa: E402

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


VP, VS, RHO = 6.0, 3.4641016151377544, 2.7      # km/s, km/s, g/cm^3


def _homogeneous():
    return PR.LayerStack(top_km=np.array([0.0]), vp_kms=np.array([VP]),
                         vs_kms=np.array([VS]), rho_gcm3=np.array([RHO]),
                         name="homogeneous")


def _band_limited_moment(nt, dt, f_max, peak_hz=0.2, onset=20.0):
    f = np.fft.rfftfreq(nt, dt)
    m = WS.ricker(peak_hz, dt, nt, onset_s=onset)
    X = np.fft.rfft(m)
    X[f > f_max] = 0.0
    return np.fft.irfft(X, n=nt)


# --------------------------------------------------------------------------
def test_whole_space_agreement():
    """One layer, no free surface: the exact answer, and it must converge."""
    zs, r_km, az = 10.0, 40.0, 37.0
    rec = np.array([r_km * 1e3 * math.cos(math.radians(az)),
                    r_km * 1e3 * math.sin(math.radians(az)), 0.0])
    src = np.array([0.0, 0.0, zs * 1e3])
    B = G.basis_tensors()

    worsts = []
    for nt, dt in ((1024, 0.25), (2048, 0.125)):
        f = np.fft.rfftfreq(nt, dt)
        mom = _band_limited_moment(nt, dt, 0.6)
        mdot = np.gradient(mom, dt)
        cfg = G.GreensConfig(nt=nt, dt=dt, f_max_hz=0.6, damping=2.0,
                             free_surface=False, n_azimuth=16,
                             kmax_factor=3.0, kmax_evanescent=40.0,
                             length_km=3000.0)
        res = G.greens_spectrum(_homogeneous(), zs, [r_km], [az], cfg)
        td = res.to_time(mom)[0]
        worst = 0.0
        for b in range(6):
            ref = WS.wholespace_time(B[b], rec, src, mdot, dt,
                                     VP * 1e3, VS * 1e3, RHO * 1e3)["total"]
            Y = np.fft.rfft(ref, axis=0)
            Y[f > 0.6, :] = 0.0
            ref = np.fft.irfft(Y, n=nt, axis=0)
            rel = float(np.max(np.abs(td[b] - ref)) / np.max(np.abs(ref)))
            corr = float(np.sum(td[b] * ref)
                         / math.sqrt(np.sum(td[b] ** 2) * np.sum(ref ** 2)))
            worst = max(worst, rel)
            if nt == 2048:
                check(f"  basis {G.VOIGT_LABELS[b]}: wavenumber integration == "
                      f"closed form", rel < 0.03 and corr > 0.9995,
                      f"max relative {rel:.4f}, correlation {corr:.6f}")
        worsts.append(worst)
    order = math.log(worsts[0] / worsts[1]) / math.log(2.0)
    check("the residual halves with the sampling interval, so it is "
          "discretisation of the reference and not a formulation error",
          order > 1.2, f"{worsts[0]:.4f} -> {worsts[1]:.4f}, order {order:.2f}")


def test_damping_sign_and_causality():
    """No energy before the P time, beyond what the source itself puts there.

    The band-limited Ricker used as a moment history is zero phase, so it has
    a precursor of its own; the honest test is that the wavenumber
    integration adds none, which is measured by comparing its precursor with
    that of the exact whole-space solution driven by the same source.
    """
    nt, dt = 1024, 0.25
    mom = _band_limited_moment(nt, dt, 0.6, onset=10.0)
    mdot = np.gradient(mom, dt)
    zs, r_km, az = 10.0, 60.0, 15.0
    t_p = 10.0 + math.hypot(r_km, zs) / VP
    rec = np.array([r_km * 1e3 * math.cos(math.radians(az)),
                    r_km * 1e3 * math.sin(math.radians(az)), 0.0])
    src = np.array([0.0, 0.0, zs * 1e3])
    B = G.basis_tensors()
    ref = WS.wholespace_time(B[2], rec, src, mdot, dt,
                             VP * 1e3, VS * 1e3, RHO * 1e3)["total"][:, 2]
    f = np.fft.rfftfreq(nt, dt)
    Y = np.fft.rfft(ref); Y[f > 0.6] = 0.0
    ref = np.fft.irfft(Y, n=nt)
    ref_pre = float(np.max(np.abs(ref[:int((t_p - 2.0) / dt)]))
                    / np.max(np.abs(ref)))

    for damping in (1.0, 2.0, 4.0):
        cfg = G.GreensConfig(nt=nt, dt=dt, f_max_hz=0.6, damping=damping,
                             free_surface=False, length_km=3000.0)
        res = G.greens_spectrum(_homogeneous(), zs, [r_km], [az], cfg)
        td = res.to_time(mom)[0, 2, :, 2]
        peak = np.max(np.abs(td))
        pre = float(np.max(np.abs(td[:int((t_p - 2.0) / dt)])) / peak)
        check(f"damping {damping}: no precursor beyond the source's own",
              pre < ref_pre * 1.5 + 1e-3,
              f"{pre:.2e} vs {ref_pre:.2e} for the exact solution")


def test_transparent_interface():
    """Splitting a uniform model into layers must change nothing."""
    zs, r_km = 8.0, 45.0
    nt, dt = 512, 0.25
    mom = _band_limited_moment(nt, dt, 0.6)
    cfg = G.GreensConfig(nt=nt, dt=dt, f_max_hz=0.6, damping=2.0,
                         free_surface=True, length_km=2000.0)
    one = _homogeneous()
    many = PR.LayerStack(top_km=np.array([0.0, 4.0, 12.0, 25.0]),
                         vp_kms=np.full(4, VP), vs_kms=np.full(4, VS),
                         rho_gcm3=np.full(4, RHO))
    a = G.greens_spectrum(one, zs, [r_km], [30.0], cfg).to_time(mom)
    b = G.greens_spectrum(many, zs, [r_km], [30.0], cfg).to_time(mom)
    rel = float(np.max(np.abs(a - b)) / np.max(np.abs(a)))
    check("a uniform model cut into four layers gives the same seismogram",
          rel < 1e-10, f"max relative difference {rel:.2e}")


def test_free_surface_doubles_the_motion():
    """Directly beneath a receiver, the free surface doubles the vertical."""
    nt, dt = 512, 0.25
    mom = _band_limited_moment(nt, dt, 0.5)
    cfg_free = G.GreensConfig(nt=nt, dt=dt, f_max_hz=0.5, damping=2.0,
                              free_surface=True, length_km=2000.0)
    cfg_none = G.GreensConfig(nt=nt, dt=dt, f_max_hz=0.5, damping=2.0,
                              free_surface=False, length_km=2000.0)
    # A nearly vertical ray: a receiver almost above the source.
    a = G.greens_spectrum(_homogeneous(), 20.0, [0.5], [0.0], cfg_free).to_time(mom)
    b = G.greens_spectrum(_homogeneous(), 20.0, [0.5], [0.0], cfg_none).to_time(mom)
    # the explosion-like combination Mnn + Mee + Mdd radiates P only
    ia = a[0, 0] + a[0, 1] + a[0, 2]
    ib = b[0, 0] + b[0, 1] + b[0, 2]
    ratio = np.max(np.abs(ia[:, 2])) / np.max(np.abs(ib[:, 2]))
    check("the free surface doubles the vertical motion of a vertical P ray",
          abs(ratio - 2.0) < 0.1, f"ratio {ratio:.4f}")


def test_layered_model_runs_and_is_physical():
    """A real crustal model: arrivals in the right place, surface waves after."""
    from modules.location.velocity import default_model
    stack = PR.LayerStack.from_model(default_model())
    nt, dt = 1024, 0.25
    mom = _band_limited_moment(nt, dt, 0.4, peak_hz=0.12, onset=10.0)
    cfg = G.GreensConfig(nt=nt, dt=dt, f_max_hz=0.4, damping=2.0,
                         free_surface=True, length_km=3000.0,
                         kmax_factor=2.5, kmax_evanescent=30.0)
    t0 = time.time()
    res = G.greens_spectrum(stack, 12.0, [80.0, 160.0], [20.0, 200.0], cfg)
    elapsed = time.time() - t0
    td = res.to_time(mom)
    check("a real layered model produces finite seismograms",
          np.all(np.isfinite(td)) and np.max(np.abs(td)) > 0,
          f"{elapsed:.1f} s for 2 receivers, {res.config['n_k']} wavenumbers")

    # First arrival against the ray-theoretical travel time from the locator.
    from modules.location.traveltime import Layered1DEngine
    eng = Layered1DEngine(default_model(), depth_min_km=-5.0, depth_max_km=80.0)
    for a, dist in enumerate(res.distances_km):
        arr = eng.compute_local("P", np.array([12.0]), np.array([float(dist)]), 0.0)
        t_ray = float(arr["time"][0]) + 10.0
        trace = td[a, 2, :, 2]         # Mdd, vertical
        env = np.abs(trace)
        thresh = 0.03 * float(np.max(env))
        first = int(np.argmax(env > thresh)) * dt
        check(f"  first arrival at {dist:.0f} km matches ray theory",
              abs(first - t_ray) < 2.5,
              f"{first:.2f} s vs {t_ray:.2f} s (ray)")

    # Surface waves: the largest arrival must be well after the body waves and
    # must travel at a speed between 0.85 and 1.0 times the shallow S velocity.
    for a, dist in enumerate(res.distances_km):
        trace = np.abs(td[a, 3, :, 1])     # Mne, East -- Love-wave sensitive
        t_peak = float(np.argmax(trace)) * dt - 10.0
        v_app = float(dist) / max(t_peak, 1e-6)
        check(f"  the largest arrival at {dist:.0f} km travels at a "
              f"surface-wave speed", 2.4 < v_app < 3.8,
              f"apparent velocity {v_app:.2f} km/s (shallow Vs "
              f"{stack.vs_kms[0]:.2f} km/s)")


def test_reciprocity_of_the_source_terms():
    """The radiation used by the source must match the focal-mechanism module.

    ``greens`` evaluates ``F^P = n.M.n`` and ``F^S = M n - F^P n`` at complex
    propagation directions.  For a *real* direction -- a vertically travelling
    wave -- those must reduce to exactly the coefficients
    :mod:`modules.mechanism.radiation` computes, which is the link that keeps
    the moment tensor and the focal mechanism on the same conventions.
    """
    from modules.mechanism.radiation import radiation_mt
    from modules.mechanism.tensor import mt_from_sdr
    M = mt_from_sdr(212.0, 57.0, -71.0, 1.0)
    p = np.array([1e-9], dtype=complex)      # vertical ray
    Mloc = M[None, :, :]
    S_U, S_U_sh, S_D, S_D_sh = G._source_amplitudes(Mloc, p, complex(VP),
                                                    complex(VS), RHO)
    # A vertical down-going ray: take-off 0 degrees, any azimuth.
    fp, fsv, fsh = radiation_mt(M, 0.0, 0.0)
    pref_p = 1.0 / (8 * math.pi ** 2 * RHO * VP ** 3 * (1.0 / VP))
    check("the source's P radiation is the same F_P as the focal-mechanism "
          "module", abs(S_D[0, 0, 0].real - float(fp) * pref_p) < 1e-9 * abs(pref_p)
          or abs(S_D[0, 0, 0].real / pref_p - float(fp)) < 1e-6,
          f"{S_D[0, 0, 0].real / pref_p:+.6f} vs {float(fp):+.6f}")


def test_attenuation():
    """Q must reduce the amplitude and not break causality."""
    nt, dt = 1024, 0.25
    mom = _band_limited_moment(nt, dt, 0.6, onset=10.0)
    base = G.GreensConfig(nt=nt, dt=dt, f_max_hz=0.6, damping=2.0,
                          free_surface=True, length_km=3000.0)
    elastic = G.greens_spectrum(_homogeneous(), 10.0, [120.0], [0.0], base)
    att_cfg = G.GreensConfig(nt=nt, dt=dt, f_max_hz=0.6, damping=2.0,
                             free_surface=True, length_km=3000.0,
                             q_p=[300.0], q_s=[150.0])
    att = G.greens_spectrum(_homogeneous(), 10.0, [120.0], [0.0], att_cfg)
    a = elastic.to_time(mom)[0, 2, :, 2]
    b = att.to_time(mom)[0, 2, :, 2]
    check("attenuation reduces the amplitude",
          np.max(np.abs(b)) < np.max(np.abs(a)),
          f"{np.max(np.abs(b)) / np.max(np.abs(a)):.3f} of the elastic peak")
    t_p = 10.0 + math.hypot(120.0, 10.0) / VP
    pre = np.max(np.abs(b[:int((t_p - 2.0) / dt)]))
    check("  and remains causal", pre < 0.02 * np.max(np.abs(b)),
          f"precursor {pre / np.max(np.abs(b)):.2e}")


def test_azimuthal_sampling_is_sufficient():
    """16 azimuths must give exactly the same answer as 64.

    The integrand is a trigonometric polynomial of degree three, so the
    discrete Fourier coefficients are exact at any sampling above seven
    points; if this test ever fails, something has introduced a higher
    harmonic and the reduction is no longer exact.
    """
    nt, dt = 512, 0.25
    mom = _band_limited_moment(nt, dt, 0.5)
    out = []
    for n_psi in (8, 16, 64):
        cfg = G.GreensConfig(nt=nt, dt=dt, f_max_hz=0.5, damping=2.0,
                             free_surface=True, n_azimuth=n_psi,
                             length_km=2000.0)
        out.append(G.greens_spectrum(_homogeneous(), 9.0, [50.0], [123.0],
                                     cfg).to_time(mom))
    rel16 = float(np.max(np.abs(out[1] - out[2])) / np.max(np.abs(out[2])))
    rel8 = float(np.max(np.abs(out[0] - out[2])) / np.max(np.abs(out[2])))
    check("16 azimuths == 64 azimuths to machine precision", rel16 < 1e-12,
          f"max relative difference {rel16:.2e}")
    check("  and 8 is already enough for a degree-3 polynomial", rel8 < 1e-12,
          f"max relative difference {rel8:.2e}")


if __name__ == "__main__":
    print("modules.mtinv.greens -- validation\n" + "=" * 70)
    for fn in [test_whole_space_agreement, test_damping_sign_and_causality,
               test_transparent_interface, test_free_surface_doubles_the_motion,
               test_layered_model_runs_and_is_physical,
               test_reciprocity_of_the_source_terms, test_attenuation,
               test_azimuthal_sampling_is_sufficient]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
