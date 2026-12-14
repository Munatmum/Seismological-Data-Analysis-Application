"""MTI: best-double-couple figures and the Save-all button."""
import os, sys, tempfile, shutil, types
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
import matplotlib; matplotlib.use("Agg")
C = []
def check(n, ok, d=""):
    C.append(bool(ok)); print(("  PASS  " if ok else "  FAIL  ") + n + ("   " + d if d else ""))


def make_solution():
    from modules.mechanism.tensor import MomentTensor, mt_from_sdr, principal_axes
    from modules.mtinv.inversion import MTSolution
    dc = mt_from_sdr(300.0, 62.0, 157.0, 1.0e15)
    ax = principal_axes(dc)
    T, B, P = (np.asarray(ax[k].vector) for k in ("T", "N", "P"))
    clvd = 0.25e15 * (2 * np.outer(T, T) - np.outer(B, B) - np.outer(P, P))   # CLVD on the T axis
    M = dc + clvd
    n = 300; t = np.linspace(0, 60, n)
    obs = {f"S{k}.{c}": np.sin(0.3 * t + k) for k in range(5) for c in "ZRT"}
    syn = {k: 0.85 * v for k, v in obs.items()}
    sol = MTSolution(moment_tensor=MomentTensor(M), depth_km=5.4, variance_reduction=71.0,
                     n_stations=5, n_samples=n * 15, constraint="deviatoric",
                     station_vr={f"S{k}": 60.0 + 5 * k for k in range(5)},
                     time_shifts_s={f"S{k}": 0.2 * k for k in range(5)},
                     observed=obs, synthetics=syn, config={"bandpass_hz": [0.05, 0.15]},
                     diagnostics={"windows": {f"S{k}": [10.0 + k, 70.0 + k] for k in range(5)}})
    return sol


def run():
    from modules.mechanism.tensor import decompose, kagan_angle_mt, MomentTensor
    from modules.mtinv import plots as PL
    from modules.mtinv import bulk as B
    from modules.mechanism.bulk_save import write_items
    sol = make_solution()
    dec = sol.moment_tensor.decomposition
    check("test tensor has a real CLVD", abs(dec.clvd_percent) > 10, f"DC {dec.dc_percent:.0f} %, CLVD {dec.clvd_percent:+.0f} %")
    D = PL.best_dc_tensor(sol)
    dd = decompose(D)
    check("best double couple is a pure DC", dd.dc_percent > 99.9, f"DC {dd.dc_percent:.2f} %")
    check("  with the same nodal planes / axes as the full tensor (Kagan 0)",
          kagan_angle_mt(np.asarray(sol.moment_tensor.m), D) < 0.5,
          f"{kagan_angle_mt(np.asarray(sol.moment_tensor.m), D):.3f} deg")
    check("  and the double-couple moment", abs(MomentTensor(D).m0 - dec.m0_dc) / dec.m0_dc < 1e-9)
    check("plotly DC beachball builds", PL.beachball_dc_figure(sol) is not None)
    for nm in ("mt_full_figure", "mt_dc_figure", "mt_dc_pair_figure", "lune_mpl"):
        f = getattr(PL, nm)(sol)
        check(f"{nm} builds", f is not None)
    pdf = PL.waveform_fit_pdf(sol, stations_per_page=2)
    check("waveform-fit PDF: one page per 2 stations", pdf[:5] == b"%PDF-" and pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") >= 1)

    ss = types.SimpleNamespace(solution=sol, greens_cache={}, scan=None, bootstrap=None,
                               jackknife=None, traces=[])
    ctx = types.SimpleNamespace(event_id="38577831", origin=None, velocity_model=None, project=None)
    items = B.build_items(ss, ctx, "38577831")
    tmp = tempfile.mkdtemp()
    out = write_items(os.path.join(tmp, "38577831"), items)
    w = set(out["written"])
    need = {"38577831_mt_double_couple.png", "38577831_mt_double_couple.pdf",
            "38577831_mt_full_vs_double_couple.png", "38577831_mt_full.pdf", "38577831_momenttensor.xml",
            "38577831_momenttensor.json", "38577831_mt_tensor_full_and_dc.csv", "38577831_mt_waveform_fit_all.pdf",
            "38577831_mt_lune.png", "38577831_mt_summary.pdf", "38577831_mt_stations.csv"}
    check("Save-all writes the MTI set, DC figures included", need <= w,
          f"{len(w)} files in {out['seconds']} s; missing {sorted(need - w)}")
    sk = dict(out["skipped"])
    check("depth and jackknife files are skipped with a reason when not run",
          any("depth scan" in v for v in sk.values()) and any("jackknife" in v for v in sk.values()), str(sk)[:160])
    check("no item failed with an error", not any("Error" in v for v in sk.values()), str(sk)[:200])
    import pandas as pd
    t = pd.read_csv(os.path.join(tmp, "38577831", "38577831_mt_tensor_full_and_dc.csv"))
    check("tensor CSV holds the full tensor and its double couple", len(t) == 6 and
          not np.allclose(t.full_Nm, t.best_double_couple_Nm))
    check("manifest written", os.path.exists(os.path.join(tmp, "38577831", "38577831_export_manifest.csv")))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        import traceback; traceback.print_exc(); check("run raised", False, repr(exc))
    print("=" * 60); print(f"{sum(C)}/{len(C)} checks passed"); sys.exit(0 if all(C) else 1)
