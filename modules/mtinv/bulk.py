"""Items for the Moment Tensor page's "Save all results" button (see modules/mechanism/bulk_save.py)."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from modules.mechanism.bulk_save import safe_name

from . import export as export_mod
from . import plots as mt_plots


def build_items(ss, ctx, eid: str) -> List[Dict[str, Any]]:
    """Describe every file; nothing is drawn until the button calls ``make``."""
    sol = ss.solution
    e = safe_name(eid)
    vm = getattr(getattr(ctx, "velocity_model", None), "name", "")
    gcfg = {}
    if ss.greens_cache:
        k = min(ss.greens_cache, key=lambda x: abs(x[0] - sol.depth_km))
        gcfg = ss.greens_cache[k].config

    def _qml():
        return export_mod.to_quakeml(sol, eid, ctx.origin, bootstrap=ss.bootstrap)

    def _json():
        return json.dumps(export_mod.solution_to_dict(sol, eid, ctx.origin, ss.bootstrap,
                                                      ss.jackknife, ss.scan), indent=2, default=float)

    def _jk():
        import pandas as pd
        rows = [{"dropped": r["dropped"], "kagan_deg": r["kagan_deg"], "d_mw": r["d_mw"],
                 "d_dc_percent": r["d_dc_percent"], "d_clvd_percent": r["d_clvd_percent"],
                 "d_iso_percent": r["d_iso_percent"], "variance_reduction": r["variance_reduction"]}
                for r in ss.jackknife["leave_one_out"]]
        return pd.DataFrame(rows).to_csv(index=False)

    def _tensor():
        import numpy as np
        m = np.asarray(sol.moment_tensor.m, float)
        dc = mt_plots.best_dc_tensor(sol)
        lines = ["component,full_Nm,best_double_couple_Nm"]
        for (i, j), nm in zip([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)],
                              ["Mnn", "Mee", "Mdd", "Mne", "Mnd", "Med"]):
            lines.append(f"{nm},{m[i, j]:.6e},{dc[i, j]:.6e}")
        return "\n".join(lines) + "\n"

    items: List[Dict[str, Any]] = [
        {"name": f"{e}_momenttensor.xml", "kind": "bytes", "make": _qml},
        {"name": f"{e}_momenttensor.json", "kind": "text", "make": _json},
        {"name": f"{e}_mt_tensor_full_and_dc.csv", "kind": "text", "make": _tensor},
        {"name": f"{e}_mt_stations.csv", "kind": "text", "make": lambda: export_mod.station_table_csv(sol)},
        {"name": f"{e}_mt_waveforms.csv", "kind": "text", "make": lambda: export_mod.synthetics_csv(sol)},
        {"name": f"{e}_mt_depth.csv", "kind": "text", "make": lambda: export_mod.depth_curve_csv(ss.scan),
         "skip": "" if ss.scan is not None else "no depth scan run (Depth tab)"},
        {"name": f"{e}_mt_jackknife.csv", "kind": "text", "make": _jk,
         "skip": "" if ss.jackknife else "jackknife not run (Uncertainty tab)"},
        {"name": f"{e}_mt_methods.txt", "kind": "text",
         "make": lambda: export_mod.methods_paragraph(sol, vm, gcfg, ss.scan, ss.bootstrap, ss.jackknife)},
        {"name": f"{e}_mt_full", "kind": "figure", "make": lambda: mt_plots.mt_full_figure(sol)},
        {"name": f"{e}_mt_double_couple", "kind": "figure", "make": lambda: mt_plots.mt_dc_figure(sol)},
        {"name": f"{e}_mt_full_vs_double_couple", "kind": "figure", "make": lambda: mt_plots.mt_dc_pair_figure(sol)},
        {"name": f"{e}_mt_summary", "kind": "figure", "make": lambda: mt_plots.publication_summary(sol, ss.scan)},
        {"name": f"{e}_mt_lune", "kind": "figure", "make": lambda: mt_plots.lune_mpl(sol, ss.bootstrap)},
        {"name": f"{e}_mt_depth_curve", "kind": "figure", "make": lambda: mt_plots.depth_curve_mpl(ss.scan, sol),
         "skip": "" if ss.scan is not None else "no depth scan run (Depth tab)"},
        {"name": f"{e}_mt_stations_map", "kind": "figure",
         "make": lambda: mt_plots.station_map_mpl(ss.traces, sol)},
        {"name": f"{e}_mt_waveform_fit_all.pdf", "kind": "bytes", "make": lambda: mt_plots.waveform_fit_pdf(sol),
         "none_reason": "no waveforms in the solution"},
    ]
    return items
