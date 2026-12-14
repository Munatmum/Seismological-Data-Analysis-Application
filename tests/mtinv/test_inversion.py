"""
Validation of :mod:`modules.mtinv.inversion`.

Synthetic-recovery tests: a known moment tensor is propagated through the same
Green's functions the inversion will use, noise is added, and the inversion is
required to get the tensor back.  That is circular for the *propagation* -- it
cannot detect an error in :mod:`modules.mtinv.greens`, which is why that
module is validated separately against the exact whole-space solution -- but
it is exactly the right test for the inversion itself: the design matrix, the
constraints, the alignment, the depth search and the uncertainty estimates.

The cases that matter are the ones where an inversion can be confidently
wrong: a spurious CLVD from one noisy station, a depth that is not resolved,
and a time shift being absorbed into the mechanism.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from modules.mechanism.tensor import (                       # noqa: E402
    MomentTensor, kagan_angle, matrix_from_voigt, mt_from_sdr, mw_from_m0,
    voigt_from_matrix,
)
from modules.mtinv import greens as G                        # noqa: E402
from modules.mtinv import inversion as INV                   # noqa: E402
from modules.mtinv import propagator as PR                   # noqa: E402
from modules.mtinv import wholespace as WS                   # noqa: E402

RNG = np.random.default_rng(2026)
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("  PASS  " if ok else "  FAIL  ") + name + (("   " + detail) if detail else ""))
    return ok


NT, DT = 512, 0.4                 # 204.8 s at 2.5 sps -- regional MT sampling
BAND = (0.03, 0.10)


def _crust():
    """A simple two-layer crust over a mantle half-space."""
    return PR.LayerStack(top_km=np.array([0.0, 18.0, 33.0]),
                         vp_kms=np.array([5.9, 6.6, 8.0]),
                         vs_kms=np.array([3.40, 3.80, 4.55]),
                         rho_gcm3=np.array([2.65, 2.90, 3.30]),
                         name="test crust")


def _network(n=6, rmin=60.0, rmax=220.0, seed=1):
    rng = np.random.default_rng(seed)
    r = np.exp(np.linspace(math.log(rmin), math.log(rmax), n))
    az = (np.arange(n) * (360.0 / n) + rng.uniform(-12, 12, n)) % 360.0
    return r, az


def _greens(depth, r, az, nt=NT, dt=DT):
    cfg = G.GreensConfig(nt=nt, dt=dt, f_max_hz=0.25, damping=2.0,
                         free_surface=True, n_azimuth=16,
                         kmax_factor=2.0, kmax_evanescent=20.0)
    return G.greens_spectrum(_crust(), depth, r, az, cfg)


def _step_moment(nt=NT, dt=DT, rise_s=2.0, onset_s=8.0):
    """A causal moment history: a smooth step of unit final moment."""
    t = np.arange(nt) * dt - onset_s
    x = np.clip(t / rise_s, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)          # smoothstep


def _make_traces(gres, M_true, r, az, noise=0.0, shift_s=None, seed=3,
                 nt=NT, dt=DT):
    """Synthetic three-component records from a known tensor."""
    rng = np.random.default_rng(seed)
    mom = _step_moment(nt, dt)
    gt = gres.to_time(mom)                       # (n_rec, 6, nt, 3)
    mv = voigt_from_matrix(M_true)
    traces = []
    for a in range(len(r)):
        d = np.einsum("b,btc->tc", mv, gt[a])
        if shift_s:
            s = shift_s[a] if np.ndim(shift_s) else shift_s
            d = INV._shift_series(d, s / dt)
        if noise:
            scale = noise * float(np.max(np.abs(d)))
            d = d + rng.normal(0.0, scale, d.shape)
        traces.append(INV.TraceData(station=f"T{a:02d}", data=d, dt=dt,
                                    distance_km=float(r[a]),
                                    azimuth_deg=float(az[a]),
                                    start_offset_s=0.0, network="XX"))
    return traces


# --------------------------------------------------------------------------
def test_design_matrix_is_linear():
    """The predicted data must be exactly linear in the six components."""
    r, az = _network(4)
    gres = _greens(10.0, r, az)
    M1 = mt_from_sdr(210.0, 55.0, -80.0, 2.0e16)
    M2 = mt_from_sdr(30.0, 40.0, 110.0, 1.0e16)
    cfg = INV.InversionConfig(bandpass_hz=BAND, window_s=150.0)
    mom = _step_moment()
    tr = _make_traces(gres, M1, r, az)
    A, d, rows, _w = INV.build_design(gres, tr, cfg, mom)
    v1, v2 = voigt_from_matrix(M1), voigt_from_matrix(M2)
    lin = float(np.max(np.abs(A @ (v1 + 3.0 * v2) - (A @ v1 + 3.0 * (A @ v2)))))
    scale = float(np.max(np.abs(A @ v1)))
    check("the design matrix is exactly linear", lin / scale < 1e-12,
          f"max relative {lin / scale:.2e}")
    check("  and the data vector matches the forward calculation",
          float(np.max(np.abs(d - A @ v1))) / scale < 1e-9,
          f"max relative {float(np.max(np.abs(d - A @ v1))) / scale:.2e}")


def test_noise_free_recovery():
    """With no noise the tensor must come back essentially exactly."""
    r, az = _network(6)
    gres = _greens(10.0, r, az)
    for sdr, m0 in [((210.0, 55.0, -80.0), 2.0e16),
                    ((15.0, 80.0, 5.0), 8.0e15),
                    ((130.0, 30.0, 95.0), 5.0e16)]:
        M = mt_from_sdr(*sdr, m0)
        tr = _make_traces(gres, M, r, az)
        cfg = INV.InversionConfig(bandpass_hz=BAND, window_s=150.0,
                                  constraint="deviatoric", n_shift_iterations=1)
        sol = INV.invert_moment_tensor(gres, tr, cfg, _step_moment())
        k = kagan_angle(sdr, sol.moment_tensor.planes[0].as_tuple())
        check(f"noise-free recovery of {sdr}",
              k < 1.0 and sol.variance_reduction > 99.5,
              f"Kagan {k:.3f} deg, Mw {sol.mw:.3f} vs {mw_from_m0(m0):.3f}, "
              f"VR {sol.variance_reduction:.2f} %")
        check("  and the moment is right",
              abs(sol.mw - mw_from_m0(m0)) < 0.02,
              f"{sol.mw:.4f} vs {mw_from_m0(m0):.4f}")
        lens = sorted({len(v) for v in sol.observed.values()})
        check("  and every station's own fit is perfect, though their windows differ",
              min(sol.station_vr.values()) > 99.0 and len(lens) > 1
              and all(abs(v) < 1e-9 for v in sol.time_shifts_s.values()),
              f"station VR min {min(sol.station_vr.values()):.2f} %, "
              f"window lengths {lens[0]}-{lens[-1]} samples")
        check("  with no spurious non-double-couple component",
              sol.moment_tensor.decomposition.dc_percent > 98.0,
              f"DC {sol.moment_tensor.decomposition.dc_percent:.1f} %, "
              f"CLVD {sol.moment_tensor.decomposition.clvd_percent:+.1f} %")


def test_noisy_recovery():
    r, az = _network(8)
    gres = _greens(10.0, r, az)
    M = mt_from_sdr(210.0, 55.0, -80.0, 2.0e16)
    for noise in (0.05, 0.15, 0.30):
        tr = _make_traces(gres, M, r, az, noise=noise, seed=11)
        cfg = INV.InversionConfig(bandpass_hz=BAND, window_s=150.0,
                                  constraint="deviatoric", n_shift_iterations=2)
        sol = INV.invert_moment_tensor(gres, tr, cfg, _step_moment())
        k = kagan_angle((210.0, 55.0, -80.0),
                        sol.moment_tensor.planes[0].as_tuple())
        check(f"{100 * noise:.0f} % noise: mechanism recovered", k < 15.0,
              f"Kagan {k:.1f} deg, VR {sol.variance_reduction:.0f} %, "
              f"Mw {sol.mw:.2f}, CLVD "
              f"{sol.moment_tensor.decomposition.clvd_percent:+.0f} %")


def test_constraints():
    """Full, deviatoric and double-couple must behave as advertised."""
    r, az = _network(7)
    gres = _greens(12.0, r, az)
    M = mt_from_sdr(210.0, 55.0, -80.0, 2.0e16)
    tr = _make_traces(gres, M, r, az, noise=0.08, seed=5)
    mom = _step_moment()
    out = {}
    for constraint in ("full", "deviatoric", "dc"):
        cfg = INV.InversionConfig(bandpass_hz=BAND, window_s=150.0,
                                  constraint=constraint, n_shift_iterations=2,
                                  dc_d_strike=10.0, dc_d_dip=10.0, dc_d_rake=10.0)
        out[constraint] = INV.invert_moment_tensor(gres, tr, cfg, mom)

    check("the deviatoric solution is exactly traceless",
          abs(float(np.trace(out["deviatoric"].moment_tensor.m)))
          / out["deviatoric"].moment_tensor.m0 < 1e-12,
          f"tr/M0 = {abs(float(np.trace(out['deviatoric'].moment_tensor.m))) / out['deviatoric'].moment_tensor.m0:.2e}")
    check("the double-couple solution is exactly a double couple",
          out["dc"].moment_tensor.decomposition.dc_percent > 99.999,
          f"DC {out['dc'].moment_tensor.decomposition.dc_percent:.4f} %")
    check("more freedom never fits worse",
          out["full"].variance_reduction >= out["deviatoric"].variance_reduction - 1e-6
          >= out["dc"].variance_reduction - 1e-6,
          f"full {out['full'].variance_reduction:.2f} >= dev "
          f"{out['deviatoric'].variance_reduction:.2f} >= dc "
          f"{out['dc'].variance_reduction:.2f} %")
    for c, s in out.items():
        k = kagan_angle((210.0, 55.0, -80.0), s.moment_tensor.planes[0].as_tuple())
        check(f"  {c}: the mechanism is still right", k < 15.0,
              f"Kagan {k:.1f} deg")


def test_time_shifts_are_found():
    """A mis-timed station must be realigned, not absorbed into the tensor."""
    r, az = _network(6)
    gres = _greens(10.0, r, az)
    M = mt_from_sdr(210.0, 55.0, -80.0, 2.0e16)
    true_shifts = [0.0, 3.2, 0.0, -2.4, 0.0, 1.6]
    tr = _make_traces(gres, M, r, az, noise=0.03, shift_s=true_shifts, seed=7)
    cfg = INV.InversionConfig(bandpass_hz=BAND, window_s=150.0,
                              constraint="deviatoric", max_shift_s=8.0,
                              n_shift_iterations=4)
    sol = INV.invert_moment_tensor(gres, tr, cfg, _step_moment())
    got = [sol.time_shifts_s[f"T{a:02d}"] for a in range(6)]
    err = max(abs(g - t) for g, t in zip(got, true_shifts))
    check("the imposed time shifts are recovered", err < 1.2,
          "found " + ", ".join(f"{g:+.1f}" for g in got)
          + " vs " + ", ".join(f"{t:+.1f}" for t in true_shifts))
    k = kagan_angle((210.0, 55.0, -80.0), sol.moment_tensor.planes[0].as_tuple())
    check("  and the mechanism survives the misalignment", k < 12.0,
          f"Kagan {k:.1f} deg, VR {sol.variance_reduction:.0f} %")

    # Without realignment the answer must be visibly worse -- that is what
    # justifies doing it at all.
    cfg0 = INV.InversionConfig(bandpass_hz=BAND, window_s=150.0,
                               constraint="deviatoric", n_shift_iterations=1)
    sol0 = INV.invert_moment_tensor(gres, tr, cfg0, _step_moment())
    check("  and not realigning is measurably worse",
          sol0.variance_reduction < sol.variance_reduction - 2.0,
          f"{sol0.variance_reduction:.0f} % without vs "
          f"{sol.variance_reduction:.0f} % with realignment")


def test_depth_scan():
    """The depth must be recovered from the waveforms, with a real curve."""
    r, az = _network(6)
    true_depth = 14.0
    gres_true = _greens(true_depth, r, az)
    M = mt_from_sdr(210.0, 55.0, -80.0, 2.0e16)
    tr = _make_traces(gres_true, M, r, az, noise=0.05, seed=13)
    cache = {}

    def factory(z):
        if z not in cache:
            cache[z] = _greens(z, r, az)
        return cache[z]

    depths = [5.0, 9.0, 14.0, 20.0, 28.0]
    cfg = INV.InversionConfig(bandpass_hz=BAND, window_s=150.0,
                              constraint="deviatoric", n_shift_iterations=2)
    t0 = time.time()
    scan = INV.depth_scan(factory, tr, depths, cfg, _step_moment())
    z, vr = scan.curve()
    check("the depth scan finds the true depth",
          abs(scan.best.depth_km - true_depth) < 5.1,
          f"best {scan.best.depth_km:.0f} km vs {true_depth:.0f} km, "
          f"VR " + " ".join(f"{v:.0f}" for v in vr) + " %"
          + f"  ({time.time() - t0:.0f} s)")
    check("  and the curve is peaked, not flat",
          float(np.max(vr) - np.min(vr)) > 5.0,
          f"VR range {np.max(vr) - np.min(vr):.1f} %")


def test_jackknife_and_bootstrap():
    """The uncertainty estimates must react to a genuinely bad station."""
    r, az = _network(7)
    gres = _greens(10.0, r, az)
    M = mt_from_sdr(210.0, 55.0, -80.0, 2.0e16)
    tr = _make_traces(gres, M, r, az, noise=0.05, seed=17)
    cfg = INV.InversionConfig(bandpass_hz=BAND, window_s=150.0,
                              constraint="deviatoric", n_shift_iterations=1,
                              downweight_bad_stations=False)

    jk = INV.jackknife_stations(gres, tr, cfg, _step_moment())
    check("the jackknife runs over every station",
          len(jk["leave_one_out"]) == 7, f"{len(jk['leave_one_out'])} results")
    check("  and a well-covered network does not depend on any one station",
          jk["max_kagan_deg"] < 20.0,
          f"largest leave-one-out change {jk['max_kagan_deg']:.1f} deg")

    boot = INV.bootstrap_stations(gres, tr, n=40, config=cfg,
                                  moment_history=_step_moment())
    check("the bootstrap produces a spread",
          boot["n"] >= 30 and boot["kagan"]["std"] > 0.0,
          f"{boot['n']} resamples, Kagan sd {boot['kagan']['std']:.1f} deg")
    mw_true = mw_from_m0(MomentTensor(M).m0)
    check("  centred on the true source (each resample uses its own stations' "
          "Green's functions)",
          abs(boot["mw"]["mean"] - mw_true) < 0.05 and boot["kagan"]["mean"] < 15.0,
          f"Mw {boot['mw']['mean']:.2f} +- {boot['mw']['std']:.2f} (true {mw_true:.2f}), "
          f"mean Kagan {boot['kagan']['mean']:.1f} deg")
    # Green's functions for a subset, inverted with the full list (one unticked):
    g_sub = _greens(10.0, r[1:], az[1:])
    tr2 = [INV.TraceData(**{**t.__dict__}) for t in tr]
    tr2[0].use = False
    s_sub = INV.invert_moment_tensor(g_sub, tr2, cfg, _step_moment())
    check("an unticked station does not shift the pairing of traces and Green's functions",
          kagan_angle(s_sub.moment_tensor.planes[0].as_tuple(), (210.0, 55.0, -80.0)) < 10.0
          and abs(s_sub.mw - mw_true) < 0.05,
          f"Mw {s_sub.mw:.2f}, VR {s_sub.variance_reduction:.0f} %")
    check("  and does not claim a CLVD that is not there",
          not boot["clvd_significant"]
          or abs(boot["clvd_percent"]["mean"]) < 25.0,
          f"CLVD {boot['clvd_percent']['mean']:+.0f} +- "
          f"{boot['clvd_percent']['std']:.0f} %, 5-95 "
          f"{boot['clvd_percent']['p5']:+.0f} to {boot['clvd_percent']['p95']:+.0f}")

    # Now break one station badly: it must show up in the jackknife.
    bad = [INV.TraceData(**{**t.__dict__}) for t in tr]
    bad[3].data = bad[3].data * -1.5          # reversed polarity and mis-scaled
    jk2 = INV.jackknife_stations(gres, bad, cfg, _step_moment())
    worst = jk2["worst"]
    check("a reversed station is exposed by the jackknife",
          worst["dropped"] == bad[3].station and worst["kagan_deg"] > 10.0,
          f"dropping {worst['dropped']} changes the mechanism by "
          f"{worst['kagan_deg']:.0f} deg")


def test_isotropic_source_is_recovered():
    """A full inversion must be able to see an explosion, and a deviatoric
    one must not be able to."""
    r, az = _network(7)
    gres = _greens(4.0, r, az)
    M = np.eye(3) * 1.0e15 + mt_from_sdr(30.0, 45.0, 90.0, 4.0e14)
    tr = _make_traces(gres, M, r, az, noise=0.03, seed=23)
    mom = _step_moment()
    full = INV.invert_moment_tensor(
        gres, tr, INV.InversionConfig(bandpass_hz=BAND, window_s=150.0,
                                      constraint="full", n_shift_iterations=1), mom)
    dev = INV.invert_moment_tensor(
        gres, tr, INV.InversionConfig(bandpass_hz=BAND, window_s=150.0,
                                      constraint="deviatoric",
                                      n_shift_iterations=1), mom)
    true_iso = MomentTensor(M).decomposition.iso_percent
    check("a full inversion recovers the isotropic component",
          abs(full.moment_tensor.decomposition.iso_percent - true_iso) < 12.0,
          f"{full.moment_tensor.decomposition.iso_percent:+.0f} % vs "
          f"{true_iso:+.0f} % true")
    check("  a deviatoric inversion reports none, by construction",
          abs(dev.moment_tensor.decomposition.iso_percent) < 1e-9)
    check("  and fits visibly worse because of it",
          dev.variance_reduction < full.variance_reduction,
          f"{dev.variance_reduction:.1f} % vs {full.variance_reduction:.1f} %")


def test_serialisation():
    r, az = _network(4)
    gres = _greens(10.0, r, az)
    M = mt_from_sdr(210.0, 55.0, -80.0, 2.0e16)
    tr = _make_traces(gres, M, r, az)
    sol = INV.invert_moment_tensor(
        gres, tr, INV.InversionConfig(bandpass_hz=BAND, window_s=150.0,
                                      n_shift_iterations=1), _step_moment())
    import json
    s = json.dumps(sol.to_dict(), default=float)
    check("the solution serialises to JSON", len(s) > 800, f"{len(s)} bytes")
    check("  and carries the per-station fit and shifts",
          len(sol.station_vr) == 4 and len(sol.time_shifts_s) == 4)


if __name__ == "__main__":
    print("modules.mtinv.inversion -- validation\n" + "=" * 70)
    for fn in [test_design_matrix_is_linear, test_noise_free_recovery,
               test_noisy_recovery, test_constraints,
               test_time_shifts_are_found, test_depth_scan,
               test_jackknife_and_bootstrap, test_isotropic_source_is_recovered,
               test_serialisation]:
        print(f"\n{fn.__name__}")
        fn()
    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print("\n" + "=" * 70)
    print(f"{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    sys.exit(1 if n_bad else 0)
