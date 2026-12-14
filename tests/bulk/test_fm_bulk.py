"""Focal Mechanism: Save-all button, with and without a moment tensor in the session."""
import os, sys, tempfile, shutil, types
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests", "focmec")); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib; matplotlib.use("Agg")
C = []
def check(n, ok, d=""):
    C.append(bool(ok)); print(("  PASS  " if ok else "  FAIL  ") + n + ("   " + d if d else ""))


def solved_session():
    import test_ui_and_exchange as T
    from modules.mechanism.geometry import compute_ray_geometry, takeoff_ensemble
    from modules.location.traveltime import Layered1DEngine
    from modules.focmec import observations as OBS
    from modules.focmec import ui as fm_ui
    from modules.focmec.search import SearchConfig, solve_focal_mechanism
    proj = T._located_event()
    eng = Layered1DEngine(proj.velocity_model, depth_min_km=-5.0, depth_max_km=80.0)
    geo = compute_ray_geometry(proj.origins[0], proj.stations, eng, proj.velocity_model, phases=("P",))
    obs = OBS.ObservationSet(event_id=proj.current_event_id)
    obs.polarities = OBS.polarities_from_picks(proj.picks, "P")
    OBS.attach_geometry(obs, geo)
    ens = takeoff_ensemble(proj.origins[0], proj.stations, proj.velocity_model, n_models=4, phases=("P",))
    sol = solve_focal_mechanism(obs, ens, SearchConfig(use_amplitude_ratios=False, refine=False))
    s = fm_ui.FocMecSession()
    s.geometry, s.ensemble, s.observations, s.solution = geo, ens, obs, sol
    return s, proj


def run():
    from modules.focmec import bulk as B
    from modules.mechanism.bulk_save import write_items
    from test_mt_bulk import make_solution
    ss, proj = solved_session()
    ctx = types.SimpleNamespace(event_id="EVT1", origin=proj.origins[0], velocity_model=proj.velocity_model,
                                project=None, magnitudes=[])
    tmp = tempfile.mkdtemp()
    out = write_items(os.path.join(tmp, "EVT1"), B.build_items(ss, ctx, "EVT1", None))
    w = set(out["written"]); sk = dict(out["skipped"])
    need = {"EVT1_focalmechanism.xml", "EVT1_focmec.json", "EVT1_focmec_stations.csv", "EVT1_focmec_ensemble.csv",
            "EVT1.focmec", "EVT1.hash", "EVT1_focmec_methods.txt", "EVT1_fm_beachball.png", "EVT1_fm_beachball.pdf",
            "EVT1_fm_beachball_labelled.png", "EVT1_fm_PT_axes.png"}
    check("Save-all writes the FMS set", need <= w, f"{len(w)} files in {out['seconds']} s; missing {sorted(need - w)}")
    check("ratio fit and MT comparison skipped with reasons",
          any("amplitude ratios" in v for v in sk.values()) and any("moment tensor" in v for v in sk.values()), str(sk)[:200])
    check("no item failed with an error", not any("Error" in v for v in sk.values()), str(sk)[:200])
    out2 = write_items(os.path.join(tmp, "EVT1b"), B.build_items(ss, ctx, "EVT1", make_solution()))
    check("with a moment tensor in the session, the FMS-vs-MT figure is written",
          "EVT1_fm_vs_moment_tensor.png" in out2["written"], str(out2["skipped"])[:160])
    shutil.rmtree(tmp, ignore_errors=True)
    return ss, proj


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        import traceback; traceback.print_exc(); check("run raised", False, repr(exc))
    print("=" * 60); print(f"{sum(C)}/{len(C)} checks passed"); sys.exit(0 if all(C) else 1)
