"""Bulk 'Save all results' of the Source Parameters Export Suite, on a synthetic inversion."""
import os, sys, time, tempfile, shutil, pickle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import matplotlib; matplotlib.use("Agg")
from modules.ibspe import SyntheticCatalogGenerator, BayesianMCMCConfig, IterativeBayesianInversion
from modules.ibspe.bulk_export import save_all_results, planned_files, zip_folder
CHECKS = []
def check(n, ok, d=""):
    CHECKS.append(bool(ok)); print(("  PASS  " if ok else "  FAIL  ") + n + ("   " + d if d else ""))

def make_result(tag="SYN1"):
    gen = SyntheticCatalogGenerator(n_events=6, true_t_star=0.045, seed=7)
    events, true_cat, _ = gen.generate()
    eng = IterativeBayesianInversion(station_id=tag, events=events, phase="S",
                                     mcmc_config=BayesianMCMCConfig(n_walkers=16, n_steps=400, burn_in=150, thin=2),
                                     max_iterations=2, convergence_tolerance=0.05)
    p0 = eng.run_pass_0(); res = eng.run_full_inversion()
    return res, p0, events, true_cat

if __name__ == "__main__":
    res, p0, events, true_cat = make_result()
    with open("/tmp/ibspe_syn.pkl", "wb") as fh:
        pickle.dump((res, p0, events, true_cat), fh)
    tmp = tempfile.mkdtemp(); folder = os.path.join(tmp, "SYN1")
    t = time.time()
    out = save_all_results(res, p0, events, "SYN1", "S", folder, true_catalog=true_cat)
    dt = time.time() - t
    files = set(os.listdir(folder))
    check("folder created and files written", len(out["written"]) >= 20, f"{len(out['written'])} written in {dt:.1f} s")
    must = {"SYN1_events.csv", "SYN1_station.csv", "SYN1_S_ibspe_summary.csv", "run_ibspe_SYN1_S.py",
            "SYN1_S_all_converged_fits.pdf", "SYN1_S_all_corner_plots.pdf", "SYN1_S_fig5_stress_drop_scaling.png",
            "SYN1_S_fig5_stress_drop_scaling.pdf", "SYN1_S_figA_ratio_overlay.png", "SYN1_S_fig8_site_response.png",
            "SYN1_export_manifest.csv"}
    check("the BDAS-style core set is present", must <= files, ", ".join(sorted(must - files)))
    check("every written file is in the planned list (no surprise names)",
          set(out["written"]) <= set(planned_files("SYN1", "S")))
    sk = dict(out["skipped"])
    check("items that do not apply are skipped with a reason, not an error",
          all(("Error" not in r) for r in sk.values()), "; ".join(f"{k}: {v}" for k, v in sk.items()))
    import pandas as pd
    ev = pd.read_csv(os.path.join(folder, "SYN1_events.csv"))
    check("events table has one row per event", len(ev) == 6, f"{len(ev)} rows")
    with open(os.path.join(folder, "SYN1_S_all_corner_plots.pdf"), "rb") as fh:
        head = fh.read(5)
    check("multi-page PDFs are real PDFs", head == b"%PDF-")
    # keep existing
    mt = os.path.getmtime(os.path.join(folder, "SYN1_events.csv"))
    out2 = save_all_results(res, p0, events, "SYN1", "S", folder, true_catalog=true_cat, overwrite=False,
                            cached_fits_pdf=out["fits_pdf"], cached_corners_pdf=out["corners_pdf"])
    check("'keep files already there' writes nothing new and leaves files untouched",
          len(out2["written"]) == 0 and os.path.getmtime(os.path.join(folder, "SYN1_events.csv")) == mt)
    t = time.time()
    out3 = save_all_results(res, p0, events, "SYN1", "S", folder, true_catalog=true_cat,
                            cached_fits_pdf=out["fits_pdf"], cached_corners_pdf=out["corners_pdf"])
    check("re-save reusing the session's PDFs is faster", time.time() - t < dt, f"{time.time() - t:.1f} s vs {dt:.1f} s")
    z = zip_folder(folder)
    check("ZIP of the folder", z[:2] == b"PK" and len(z) > 1000, f"{len(z) / 1e6:.1f} MB")
    shutil.rmtree(tmp, ignore_errors=True)
    print("=" * 60); print(f"{sum(CHECKS)}/{len(CHECKS)} checks passed"); sys.exit(0 if all(CHECKS) else 1)
