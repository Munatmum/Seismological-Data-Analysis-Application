"""Items for the Focal Mechanism page's "Save all results" button (see modules/mechanism/bulk_save.py)."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from modules.mechanism.bulk_save import safe_name

from . import export as export_mod
from . import plots as fm_plots


def build_items(ss, ctx, eid: str, mt_solution=None) -> List[Dict[str, Any]]:
    """Describe every file; nothing is drawn until the button calls ``make``."""
    sol = ss.solution
    e = safe_name(eid)
    vm = getattr(getattr(ctx, "velocity_model", None), "name", "")
    has_obs = ss.observations is not None
    has_ratios = any(r.get("kind") != "polarity" for r in (sol.station_table or []))

    def _qml():
        moment = None
        for m in getattr(ctx, "magnitudes", None) or []:
            if str(getattr(m, "magnitude_type", "")).lower() == "mw":
                moment = getattr(m, "moment_nm", None)
                break
        return export_mod.to_quakeml(sol, eid, ctx.origin, moment_nm=moment)

    def _methods():
        return export_mod.methods_paragraph(
            sol, ss.observations, ss.geometry, vm,
            getattr(ss.geometry, "engine", "") if ss.geometry else "", ss.amplitude_config)

    proj = getattr(ss, "projection", None) or fm_plots.BB.EQUAL_AREA
    items: List[Dict[str, Any]] = [
        {"name": f"{e}_focalmechanism.xml", "kind": "bytes", "make": _qml},
        {"name": f"{e}_focmec.json", "kind": "text",
         "make": lambda: json.dumps(export_mod.solution_to_dict(sol, eid, ctx.origin), indent=2, default=float)},
        {"name": f"{e}_focmec_stations.csv", "kind": "text", "make": lambda: export_mod.station_table_csv(sol)},
        {"name": f"{e}_focmec_ensemble.csv", "kind": "text", "make": lambda: export_mod.ensemble_csv(sol)},
        {"name": f"{e}.focmec", "kind": "text", "make": lambda: export_mod.to_focmec_input(ss.observations, eid),
         "skip": "" if has_obs else "no observations"},
        {"name": f"{e}.hash", "kind": "text",
         "make": lambda: export_mod.to_hash_input(ss.observations, eid, ctx.origin),
         "skip": "" if has_obs else "no observations"},
        {"name": f"{e}_focmec_methods.txt", "kind": "text", "make": _methods},
        {"name": f"{e}_fm_beachball", "kind": "figure",
         "make": lambda: fm_plots.publication_figure(sol, proj)},
        {"name": f"{e}_fm_beachball_labelled", "kind": "figure",
         "make": lambda: fm_plots.labelled_beachball_figure(sol, proj)},
        {"name": f"{e}_fm_PT_axes", "kind": "figure", "make": lambda: fm_plots.pt_axes_mpl(sol, proj),
         "none_reason": "no acceptable-solution ensemble"},
        {"name": f"{e}_fm_ratio_fit", "kind": "figure", "make": lambda: fm_plots.ratio_fit_mpl(sol),
         "skip": "" if has_ratios else "no S/P amplitude ratios were used"},
        {"name": f"{e}_fm_vs_moment_tensor", "kind": "figure",
         "make": lambda: fm_plots.fm_vs_mt_figure(sol, mt_solution, proj),
         "skip": "" if mt_solution is not None else "no moment tensor for this event in the session"},
    ]
    if getattr(ss, "stress_result", None) is not None:
        items.append({"name": f"{e}_stress.csv", "kind": "text",
                      "make": lambda: export_mod.stress_to_csv(ss.stress_result)})
    return items
