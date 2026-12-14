"""
Save every result of one station's IB-SPE inversion into its project folder.

The Export Suite's "💾 Save all results" button calls :func:`save_all_results`.
It writes the same set of files that were saved by hand for BDAS, with the same
names, into ``<base>/<STATION>/``:

    <STA>_events.csv              events with station terms  (summary_tables.events_with_station_terms)
    <STA>_station.csv             Q, kappa0, stress-drop row (summary_tables.station_summary_row)
    <STA>_residual.csv            fc residual vs distance    (result.distance_diagnostic['per_event'])
    <STA>_tstar.csv               per-event apparent t*      (iterations[-1].attenuation_per_event)
    <STA>_Q(f) table.csv          Q(f) bootstrap table       (only if Q(f) was estimated)
    <STA>_<PH>_ibspe_summary.csv  converged summary table
    run_ibspe_<STA>_<PH>.py       standalone reproducible script
    <STA>_<PH>_all_converged_fits.pdf   all event fits, multi-page
    <STA>_<PH>_all_corner_plots.pdf     all corner plots, multi-page
    <STA>_<PH>_figA_ratio_overlay  figB_q_diagnostic  figC_stacked_slope  figD_tstar_posterior
    <STA>_<PH>_fig3_trajectory  fig5_stress_drop_scaling  fig8_site_response  fc_residual_distance
    <STA>_figE_tstar_distance  <STA>_figF_Qf  <STA>_moment_vs_distance     (each .png 300 dpi + .pdf)
    <STA>_export_manifest.csv     what was written, skipped and why

Nothing here runs unless the button is pressed, so the page is not slowed on
ordinary reruns.  Figures are drawn one at a time on the non-interactive
backend and closed at once; multi-page PDFs already built in this session are
reused rather than drawn again.  Each item is independent: one figure that
cannot be drawn (for example Figure E for a station-average attenuation model)
is recorded in the manifest and the rest are still written.
"""
from __future__ import annotations

import io
import os
import time
from typing import Any, Callable, Dict, List, Optional


import pandas as pd

__all__ = ["save_all_results", "planned_files", "zip_folder"]


def _safe(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "._-() ") else "_" for c in str(name)).strip()


def planned_files(station: str, phase: str, extras: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    """The file names the button writes (for the listing shown before saving)."""
    s, p = _safe(station), _safe(phase)
    figs = [f"{s}_{p}_{n}" for n in ("figA_ratio_overlay", "figB_q_diagnostic", "figC_stacked_slope",
                                     "figD_tstar_posterior", "fig3_trajectory",
                                     "fig5_stress_drop_scaling", "fig8_site_response",
                                     "fc_residual_distance")]
    figs += [f"{s}_figE_tstar_distance", f"{s}_figF_Qf", f"{s}_moment_vs_distance"]
    out = [f"{s}_events.csv", f"{s}_station.csv", f"{s}_residual.csv", f"{s}_tstar.csv",
           f"{s}_Q(f) table.csv", f"{s}_{p}_ibspe_summary.csv", f"run_ibspe_{s}_{p}.py",
           f"{s}_{p}_all_converged_fits.pdf", f"{s}_{p}_all_corner_plots.pdf"]
    for f in figs:
        out += [f + ".png", f + ".pdf"]
    for x in extras or []:
        out += [x["base"] + ".png", x["base"] + ".pdf"] if x["kind"] == "figure" else [x["base"] + ".pdf"]
    return out


def save_all_results(result, pass0, events_payload, station: str, phase: str, folder: str,
                     qf: Optional[Dict[str, Any]] = None,
                     true_catalog: Optional[Dict[str, Any]] = None,
                     cached_fits_pdf: Optional[bytes] = None,
                     cached_corners_pdf: Optional[bytes] = None,
                     overwrite: bool = True,
                     extras: Optional[List[Dict[str, Any]]] = None,
                     progress: Optional[Callable[[float, str], None]] = None) -> Dict[str, Any]:
    """Write all tables and figures of one inversion into ``folder``.

    Returns ``{'folder', 'written': [...], 'skipped': [(name, reason)], 'seconds',
    'fits_pdf', 'corners_pdf'}``; the two PDF byte strings are returned so the
    page can keep them for its own download buttons.

    ``extras`` are items the Source Parameters page supplies from its Results
    tab (waveform stack, individual spectra, spectra overlay), because they are
    drawn from data that live on that page: dicts with ``base`` (file name
    without extension), ``kind`` (``'pdf'`` -> ``make()`` returns bytes;
    ``'figure'`` -> ``make()`` returns a Matplotlib figure, saved as PNG + PDF),
    ``make`` and optionally ``skip`` (a reason not to write it).
    """
    import matplotlib.pyplot as plt

    from . import plot_generator as PG
    from .band_attenuation import plot_q_frequency_dependence
    from .exporter import (create_all_corner_plots_pdf, create_all_fits_pdf,
                           export_reproducible_script, export_results_to_csv)
    from .moment_distance import plot_moment_distance
    from .summary_tables import events_with_station_terms, station_summary_row

    t0 = time.time()
    os.makedirs(folder, exist_ok=True)
    s, p = _safe(station), _safe(phase)
    written: List[str] = []
    skipped: List[tuple] = []
    last = result.iterations[-1]
    qf_ok = bool(qf) and qf.get("status") == "ok" and qf.get("station", station) == station

    def path(name):
        return os.path.join(folder, name)

    def exists(name):
        return (not overwrite) and os.path.exists(path(name))

    # ---- tables -------------------------------------------------------------
    def tables():
        yield f"{s}_events.csv", lambda: events_with_station_terms(result)
        yield f"{s}_station.csv", lambda: station_summary_row(result, qf if qf_ok else None)
        dd = getattr(result, "distance_diagnostic", {}) or {}
        yield f"{s}_residual.csv", (lambda: dd["per_event"]) if isinstance(dd, dict) and \
            dd.get("per_event") is not None else None
        pe = getattr(last, "attenuation_per_event", None)
        yield f"{s}_tstar.csv", (lambda: pe) if pe is not None else None   # distance model only
        yield f"{s}_Q(f) table.csv", (lambda: qf["table"]) if qf_ok and qf.get("table") is not None else None
        yield f"{s}_{p}_ibspe_summary.csv", lambda: result.summary_df

    # ---- single figures (callable -> Figure) --------------------------------
    is_dist = getattr(last, "attenuation_model", "station") == "distance"
    md = getattr(result, "moment_distance", None)
    if not isinstance(md, dict):
        # The Final Posteriors tab normally computes this (with catalogue
        # magnitudes when they are available). If it was never opened, run the
        # check here without them, so the file exists or the true reason is known.
        try:
            from .moment_distance import moment_distance_check
            md = moment_distance_check(result.summary_df, None)
        except Exception:                                         # noqa: BLE001
            md = None
    dd0 = getattr(result, "distance_diagnostic", {}) or {}
    figs = [
        (f"{s}_{p}_figA_ratio_overlay", lambda: PG.plot_fig2a_ratio_overlay(
            events_payload=events_payload, iteration_state=last, station_id=station, phase=phase)),
        (f"{s}_{p}_figB_q_diagnostic", lambda: PG.plot_fig2b_q_diagnostic(
            iteration_state=last, station_id=station, phase=phase)),
        (f"{s}_{p}_figC_stacked_slope", lambda: PG.plot_fig2c_stacked_residual_slope(
            iteration_state=last, station_id=station, true_t_star=None, phase=phase)),
        (f"{s}_{p}_figD_tstar_posterior", lambda: PG.plot_fig2d_tstar_posterior(
            iteration_state=last, station_id=station, true_t_star=None, phase=phase)),
        (f"{s}_{p}_fig3_trajectory", lambda: PG.plot_fig3_convergence_trajectory(
            inversion_result=result, true_catalog=true_catalog)),
        (f"{s}_{p}_fig5_stress_drop_scaling", lambda: PG.plot_fig5_stress_drop_scaling(
            inversion_result=result, station_id=station, phase=phase)),
        (f"{s}_{p}_fig8_site_response", lambda: PG.plot_fig8_site_response_and_kappa(
            inversion_result=result, phase=phase)),
        (f"{s}_{p}_fc_residual_distance", (lambda: PG.plot_fc_residual_vs_distance(result))
         if isinstance(getattr(result, "distance_diagnostic", None), dict)
         and result.distance_diagnostic.get("per_event") is not None else None),
        (f"{s}_figE_tstar_distance", (lambda: PG.plot_tstar_vs_distance(result)) if is_dist else None),
        (f"{s}_figF_Qf", (lambda: plot_q_frequency_dependence(qf, q_constant=getattr(result, "Q_station", None)))
         if qf_ok else None),
        (f"{s}_moment_vs_distance", (lambda: plot_moment_distance(md, station_id=station))
         if isinstance(md, dict) and md.get("status") == "ok" else None),
    ]
    def _rng():
        try:
            d = result.summary_df["dist_km"].astype(float)
            return f" (events at {d.min():.0f}-{d.max():.0f} km, ratio {d.max() / max(d.min(), 1e-3):.2f})"
        except Exception:                                         # noqa: BLE001
            return ""
    why_none = {
        f"{s}_{p}_fc_residual_distance": (str(dd0.get("verdict")) if isinstance(dd0, dict) and dd0.get("verdict")
                                          else "no corner-frequency/distance diagnostic in this result")
                                         + " Needs >= 5 events and R_max/R_min >= 1.5" + _rng(),
        f"{s}_figE_tstar_distance": "attenuation model is station-average, not distance: the 'auto' choice "
                                    "needs >= 5 events and R_max/R_min >= 2" + _rng(),
        f"{s}_figF_Qf": "Q(f) not estimated for this station (button in Attenuation & Residuals tab)",
        f"{s}_moment_vs_distance": ((str(md.get("verdict")) + " Needs >= 5 events and R_max/R_min >= 1.3" + _rng())
                                    if isinstance(md, dict) and md.get("verdict") else
                                    "moment-vs-distance check could not be computed"),
    }

    extras = list(extras or [])
    n_steps = 6 + len(figs) + 3 + len(extras)
    step = [0]

    def tick(msg):
        step[0] += 1
        if progress:
            progress(min(1.0, step[0] / n_steps), msg)

    # tables
    for name, fn in tables():
        tick(name)
        if fn is None:
            reason = {f"{s}_residual.csv": why_none[f"{s}_{p}_fc_residual_distance"],
                      f"{s}_tstar.csv": "per-event t* exists only in the distance attenuation model; "
                                        + why_none[f"{s}_figE_tstar_distance"],
                      f"{s}_Q(f) table.csv": why_none[f"{s}_figF_Qf"]}.get(name, "not available for this result")
            skipped.append((name, reason))
            continue
        if exists(name):
            skipped.append((name, "already in the folder (kept)"))
            continue
        try:
            df = fn()
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)
            df.to_csv(path(name), index=False)
            written.append(name)
        except Exception as exc:                                  # noqa: BLE001
            skipped.append((name, f"{type(exc).__name__}: {str(exc)[:120]}"))

    # script
    name = f"run_ibspe_{s}_{p}.py"
    tick(name)
    if exists(name):
        skipped.append((name, "already in the folder (kept)"))
    else:
        try:
            with open(path(name), "w", encoding="utf-8") as fh:
                fh.write(export_reproducible_script(inversion_result=result))
            written.append(name)
        except Exception as exc:                                  # noqa: BLE001
            skipped.append((name, f"{type(exc).__name__}: {str(exc)[:120]}"))

    # figures: one at a time, closed immediately
    for base, fn in figs:
        tick(base)
        if fn is None:
            skipped.append((base + ".png/.pdf", why_none.get(base, "not available")))
            continue
        if exists(base + ".png") and exists(base + ".pdf"):
            skipped.append((base + ".png/.pdf", "already in the folder (kept)"))
            continue
        fig = None
        try:
            fig = fn()
            fig.savefig(path(base + ".png"), dpi=300, bbox_inches="tight")
            fig.savefig(path(base + ".pdf"), bbox_inches="tight")
            written += [base + ".png", base + ".pdf"]
        except Exception as exc:                                  # noqa: BLE001
            skipped.append((base + ".png/.pdf", f"{type(exc).__name__}: {str(exc)[:120]}"))
        finally:
            if fig is not None:
                plt.close(fig)
            plt.close("all")

    # multi-page PDFs (reuse the session's copies when they exist)
    fits_name = f"{s}_{p}_all_converged_fits.pdf"
    tick(fits_name)
    fits_pdf = cached_fits_pdf
    if exists(fits_name):
        skipped.append((fits_name, "already in the folder (kept)"))
    else:
        try:
            if fits_pdf is None:
                fits_pdf = create_all_fits_pdf(events_payload=events_payload, pass0_state=pass0,
                                               final_result=result, true_catalog=true_catalog,
                                               is_final=True)
            with open(path(fits_name), "wb") as fh:
                fh.write(fits_pdf)
            written.append(fits_name)
        except Exception as exc:                                  # noqa: BLE001
            skipped.append((fits_name, f"{type(exc).__name__}: {str(exc)[:120]}"))
        plt.close("all")

    corners_name = f"{s}_{p}_all_corner_plots.pdf"
    tick(corners_name)
    corners_pdf = cached_corners_pdf
    if exists(corners_name):
        skipped.append((corners_name, "already in the folder (kept)"))
    else:
        try:
            if corners_pdf is None:
                corners_pdf = create_all_corner_plots_pdf(event_results_dict=last.event_results,
                                                          true_catalog=true_catalog)
            with open(path(corners_name), "wb") as fh:
                fh.write(corners_pdf)
            written.append(corners_name)
        except Exception as exc:                                  # noqa: BLE001
            skipped.append((corners_name, f"{type(exc).__name__}: {str(exc)[:120]}"))
        plt.close("all")

    # items from the Results tab (waveform stack, individual spectra, overlay)
    for x in extras:
        base, kind = x["base"], x.get("kind", "pdf")
        names = [base + ".pdf"] if kind == "pdf" else [base + ".png", base + ".pdf"]
        label = "/".join(names) if len(names) > 1 else names[0]
        tick(base)
        if x.get("skip"):
            skipped.append((label, x["skip"]))
            continue
        if all(exists(n) for n in names):
            skipped.append((label, "already in the folder (kept)"))
            continue
        obj = None
        try:
            obj = x["make"]()
            if obj is None:
                skipped.append((label, "nothing to draw (no data loaded on the Results tab)"))
            elif kind == "pdf":
                with open(path(names[0]), "wb") as fh:
                    fh.write(obj)
                written.append(names[0])
            else:
                obj.savefig(path(names[0]), dpi=300, bbox_inches="tight")
                obj.savefig(path(names[1]), bbox_inches="tight")
                written += names
        except Exception as exc:                                  # noqa: BLE001
            skipped.append((label, f"{type(exc).__name__}: {str(exc)[:120]}"))
        finally:
            if kind == "figure" and obj is not None:
                plt.close(obj)
            plt.close("all")

    # manifest
    tick("manifest")
    man = [{"file": w, "status": "written", "note": ""} for w in written] + \
          [{"file": n, "status": "skipped", "note": r} for n, r in skipped]
    pd.DataFrame(man).to_csv(path(f"{s}_export_manifest.csv"), index=False)
    return {"folder": folder, "written": written, "skipped": skipped,
            "seconds": round(time.time() - t0, 1), "fits_pdf": fits_pdf, "corners_pdf": corners_pdf}


def zip_folder(folder: str, prefix: str = "") -> bytes:
    """ZIP of the files directly inside ``folder`` whose names start with ``prefix``."""
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(folder)):
            fp = os.path.join(folder, f)
            if os.path.isfile(fp) and (not prefix or f.startswith(prefix) or f.startswith("run_ibspe_" + prefix)):
                z.write(fp, arcname=f)
    return buf.getvalue()
