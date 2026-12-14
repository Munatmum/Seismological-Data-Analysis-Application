"""
Items for the Receiver Function page's "Save all results" button.

One folder per station (``<base>/<NET.STA>/``) holding everything a report
chapter or a later re-analysis needs: the accepted receiver functions (SAC and
one NumPy archive), their metadata, the stacks, the gather and coverage
figures, and the H-kappa result with its heatmap.  The writer is the shared one
in ``modules/mechanism/bulk_save.py``; nothing here is computed until the button
is pressed.
"""
from __future__ import annotations

import io
import json
from typing import Any, Dict, List, Optional

import numpy as np

META_COLUMNS = ["id", "network", "station", "event_code", "origin_time", "ev_lat", "ev_lon",
                "depth_km", "magnitude", "baz", "rayp", "distance_deg", "method", "gauss_a",
                "component", "snr", "rms_ratio", "variance_reduction", "xcorr_with_stack",
                "accepted", "path"]


def _safe(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "._-() ") else "_" for c in str(name)).strip() or "item"


class _StationData:
    """Loads the station's RFs once, on first use, and shares them between items."""

    def __init__(self, project, net: str, code: str, method: str, gauss_a: float):
        self.project, self.net, self.code = project, net, code
        self.method, self.gauss_a = method, float(gauss_a)
        self._arr = None
        self._stack = {}

    def all_rows(self) -> List[Dict[str, Any]]:
        return self.project.list_rfs(network=self.net, station=self.code, method=self.method,
                                     gauss_a=self.gauss_a)

    def arrays(self):
        if self._arr is None:
            from modules.receiver_function.core.batch import load_rf_arrays

            m, t, rows = load_rf_arrays(self.project, network=self.net, station=self.code,
                                        method=self.method, gauss_a=self.gauss_a,
                                        accepted_only=True)
            rows = [r for r in rows if "_load_error" not in r]
            self._arr = (np.asarray(m, float), np.asarray(t, float), rows)
        return self._arr

    def stack(self, moveout: bool):
        if moveout not in self._stack:
            from modules.receiver_function.core.stacking import stack_traces

            m, t, rows = self.arrays()
            if m.shape[0] == 0:
                self._stack[moveout] = None
            else:
                rp = [float(r.get("rayp") or np.nan) for r in rows]
                use = moveout and all(np.isfinite(rp))
                self._stack[moveout] = stack_traces(m, t, rayps=rp if use else None,
                                                    apply_moveout=use, n_bootstrap=200)
        return self._stack[moveout]


def _metadata_csv(d: _StationData) -> str:
    import pandas as pd

    rows = d.all_rows()
    if not rows:
        return ""
    df = pd.DataFrame(rows)
    cols = [c for c in META_COLUMNS if c in df.columns]
    return df[cols].to_csv(index=False)


def _npz(d: _StationData) -> Optional[bytes]:
    m, t, rows = d.arrays()
    if m.shape[0] == 0:
        return None
    buf = io.BytesIO()
    np.savez_compressed(
        buf, rf=m.astype(np.float32), time=t,
        rf_id=np.array([int(r["id"]) for r in rows]),
        event=np.array([str(r.get("event_code", "")) for r in rows]),
        baz=np.array([float(r.get("baz") or np.nan) for r in rows]),
        rayp=np.array([float(r.get("rayp") or np.nan) for r in rows]),
        method=np.array(d.method), gauss_a=np.array(d.gauss_a))
    return buf.getvalue()


def _gather(d: _StationData, key: str, label: str):
    from modules.receiver_function.core.plotting import plot_rf_gather

    m, t, rows = d.arrays()
    if m.shape[0] == 0:
        return None
    vals = [float(r.get(key) or np.nan) for r in rows]
    if not all(np.isfinite(vals)):
        return None
    return plot_rf_gather(m, t, sort_values=vals, sort_label=label,
                          title=f"{d.net}.{d.code}  receiver functions ({d.method}, a = {d.gauss_a:g})")


def _stack_fig(d: _StationData, moveout: bool):
    from modules.receiver_function.core.plotting import plot_stack

    s = d.stack(moveout)
    if s is None:
        return None
    how = "moveout-corrected" if s.parameters.get("apply_moveout") else "no moveout correction"
    fig = plot_stack(s, kind="linear", title=f"{d.net}.{d.code}  linear stack ({how})")
    try:                       # the shared axis lost its tick labels in plot_stack
        from matplotlib.ticker import AutoLocator, ScalarFormatter

        top, bottom = fig.axes[0], fig.axes[-1]
        bottom.xaxis.set_major_locator(AutoLocator())
        bottom.xaxis.set_major_formatter(ScalarFormatter())
        top.tick_params(labelbottom=False)
    except Exception:                                             # noqa: BLE001
        pass
    return fig


def _stack_csv(d: _StationData) -> Optional[str]:
    import pandas as pd

    s = d.stack(True)
    if s is None:
        return None
    df = pd.DataFrame({"time_s": s.time, "linear": s.linear, "phase_weighted": s.phase_weighted,
                       "coherence": s.coherence})
    if s.std_error is not None and np.size(s.std_error) == np.size(s.time):
        df["std_error"] = s.std_error
    if s.bootstrap_lo is not None:
        df["boot95_lo"], df["boot95_hi"] = s.bootstrap_lo, s.bootstrap_hi
    df.attrs = {}
    head = (f"# {d.net}.{d.code} {d.method} a={d.gauss_a:g} n={s.n_traces}; "
            f"moveout={bool(s.parameters.get('apply_moveout'))}\n")
    return head + df.to_csv(index=False)


def _coverage_fig(d: _StationData):
    import matplotlib.pyplot as plt

    rows = d.all_rows()
    if not rows:
        return None
    baz = np.radians([float(r.get("baz") or np.nan) for r in rows])
    dist = np.array([float(r.get("distance_deg") or np.nan) for r in rows])
    acc = np.array([bool(r.get("accepted")) for r in rows])
    fig = plt.figure(figsize=(5.2, 5.2))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    rad = dist if np.isfinite(dist).any() else np.ones(len(rows))
    ax.scatter(baz[~acc], rad[~acc], s=22, facecolors="none", edgecolors="0.55",
               label=f"rejected ({int((~acc).sum())})")
    ax.scatter(baz[acc], rad[acc], s=26, c="#c0392b", label=f"accepted ({int(acc.sum())})")
    if np.isfinite(dist).any():
        ax.set_rlim(0, max(100.0, float(np.nanmax(dist)) + 5))
        ax.set_rlabel_position(157)
    else:
        ax.set_yticklabels([])
    good = np.sort(np.degrees(baz[acc & np.isfinite(baz)]) % 360)
    gap = float(np.max(np.diff(np.r_[good, good[0] + 360]))) if good.size > 1 else 360.0
    ax.set_title(f"{d.net}.{d.code}  back-azimuth coverage\nlargest gap {gap:.0f}°"
                 + ("  (radius: distance, °)" if np.isfinite(dist).any() else ""), fontsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.12, -0.12), fontsize=8, frameon=False)
    return fig


def _sac_action(d: _StationData):
    def make(folder: str) -> List[str]:
        import os

        from modules.receiver_function.core.batch import export_rfs

        rep = export_rfs(d.project, out_dir=os.path.join(folder, "SAC"), fmt="SAC",
                         network=d.net, station=d.code, method=d.method, gauss_a=d.gauss_a,
                         accepted_only=True)
        if rep.get("failed"):
            with open(os.path.join(folder, "SAC", "_failed.json"), "w") as fh:
                json.dump(rep["failed"], fh, indent=1)
        return list(rep.get("files") or [])
    return make


class _HK:
    """H-kappa result: the one computed in tab 4 this session, else computed now."""

    def __init__(self, d: _StationData, session: Optional[Dict[str, Any]], params):
        self.d, self.session, self.params = d, session, params
        self._res = None

    def get(self) -> Optional[Dict[str, Any]]:
        if self._res is None:
            if self.session:
                self._res = dict(self.session, source="tab 4 result of this session")
            else:
                from modules.receiver_function.core.batch import compute_hk

                res, _ = compute_hk(self.d.project, self.d.code, self.params, method=self.d.method,
                                    gauss_a=self.d.gauss_a, network=self.d.net, store=False)
                p = self.params
                self._res = {
                    "row": res.as_row(f"{self.d.net}.{self.d.code}") | {
                        "method": self.d.method, "gauss_a": self.d.gauss_a,
                        "w1": p.w1, "w2": p.w2, "w3": p.w3},
                    "h_axis": res.h_axis, "k_axis": res.k_axis, "stack": res.stack,
                    "h": res.h, "k": res.kappa, "h_ci": res.h_ci, "k_ci": res.k_ci,
                    "n": res.n_traces, "vp": res.vp, "warnings": list(res.warnings),
                    "source": "computed at save time with the tab-4 settings (not stored in the project)"}
        return self._res

    def csv(self) -> str:
        import pandas as pd

        r = self.get()
        row = dict(r["row"], source=r["source"], warnings=" | ".join(r.get("warnings") or []))
        return pd.DataFrame([row]).to_csv(index=False)

    def grid_npz(self) -> bytes:
        r = self.get()
        buf = io.BytesIO()
        np.savez_compressed(buf, h_axis=r["h_axis"], k_axis=r["k_axis"], stack=r["stack"],
                            h=r["h"], kappa=r["k"], h_ci=np.asarray(r["h_ci"]),
                            k_ci=np.asarray(r["k_ci"]), vp=r["vp"])
        return buf.getvalue()

    def fig(self):
        import matplotlib.pyplot as plt

        r = self.get()
        row = r["row"]
        z = r["stack"] / (float(np.max(r["stack"])) or 1.0)
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        cs = ax.contourf(r["k_axis"], r["h_axis"], z, levels=24, cmap="RdYlBu_r")
        ax.contour(r["k_axis"], r["h_axis"], z, levels=[0.9, 0.95], colors="k", linewidths=0.5)
        fig.colorbar(cs, ax=ax, label="normalised stack")
        ax.plot(r["k"], r["h"], "w+", ms=14, mew=2.2)
        ch, ck = r["h_ci"], r["k_ci"]
        if all(np.isfinite(v) for v in (*ch, *ck)):
            ax.add_patch(plt.Rectangle((ck[0], ch[0]), ck[1] - ck[0], ch[1] - ch[0],
                                       fill=False, ec="w", ls="--", lw=1.0))
        ax.set_xlabel(r"$V_P/V_S$ ($\kappa$)")
        ax.set_ylabel("Moho depth H (km)")
        ax.set_title(f"{self.d.net}.{self.d.code}   H = {r['h']:.1f} km, κ = {r['k']:.3f}"
                     f"   (n = {r['n']})", fontsize=9)
        ax.text(0.02, 0.02, f"Vp {r['vp']:.2f} km/s; w = {float(row['w1']):.2f}/"
                f"{float(row['w2']):.2f}/{float(row['w3']):.2f}; dashed: 95% bootstrap",
                transform=ax.transAxes, fontsize=7, color="w")
        fig.tight_layout()
        return fig


def _methods_txt(d: _StationData, hk: Optional[_HK]) -> str:
    rows = d.all_rows()
    n_acc = sum(1 for r in rows if r.get("accepted"))
    lines = [f"Station {d.net}.{d.code}: {len(rows)} receiver functions computed with the "
             f"{d.method} deconvolution (Gaussian a = {d.gauss_a:g}); {n_acc} accepted after "
             "quality control and manual review."]
    if hk is not None:
        r = hk.get()
        row = r["row"]
        lines.append(
            f"H-kappa stacking (Zhu & Kanamori, 2000) with weights {float(row['w1']):.2f}/"
            f"{float(row['w2']):.2f}/{float(row['w3']):.2f} and crustal Vp = {r['vp']:.2f} km/s "
            f"gives H = {row['H_km']:.1f} km (95% bootstrap {row['H_lo']:.1f}-{row['H_hi']:.1f}) "
            f"and Vp/Vs = {row['kappa']:.3f} ({row['kappa_lo']:.3f}-{row['kappa_hi']:.3f}) "
            f"from {row['n_rfs']} receiver functions [{r['source']}].")
    lines.append("Files: SAC/ holds the accepted RFs (B = start time before P, BAZ, GCARC, "
                 "USER0 = ray parameter, USER1 = Gaussian a, USER2 = variance reduction); "
                 "*_rf_accepted.npz holds the same traces on a common time axis.")
    return "\n\n".join(lines) + "\n"


def build_items(project, net: str, code: str, method: str, gauss_a: float,
                hk_session: Optional[Dict[str, Any]] = None, hk_params=None,
                n_accepted: Optional[int] = None) -> List[Dict[str, Any]]:
    """Describe the files for one station (cheap; drawing happens on ``make``)."""
    d = _StationData(project, net, code, method, gauss_a)
    s = _safe(f"{net}.{code}")
    if n_accepted is None:
        n_accepted = len(project.list_rfs(network=net, station=code, method=method,
                                          gauss_a=float(gauss_a), accepted_only=True))
    none_acc = "" if n_accepted else f"no accepted receiver functions at a = {float(gauss_a):g} ({method})"
    hk_ok = n_accepted >= 3 and (hk_session is not None or hk_params is not None)
    hk = _HK(d, hk_session, hk_params) if hk_ok else None
    hk_skip = "" if hk_ok else "H-κ needs at least 3 accepted receiver functions"
    return [
        {"name": f"{s}_rf_metadata.csv", "kind": "text", "make": lambda: _metadata_csv(d),
         "none_reason": "no receiver functions for these settings"},
        {"name": f"{s}_rf_accepted.npz", "kind": "bytes", "make": lambda: _npz(d), "skip": none_acc},
        {"name": "SAC", "kind": "action", "label": "SAC/ (one file per accepted RF)",
         "make": _sac_action(d), "skip": none_acc},
        {"name": f"{s}_rf_stack.csv", "kind": "text", "make": lambda: _stack_csv(d), "skip": none_acc},
        {"name": f"{s}_rf_gather_baz", "kind": "figure",
         "make": lambda: _gather(d, "baz", "back-azimuth (deg)"), "skip": none_acc,
         "none_reason": "back-azimuth missing"},
        {"name": f"{s}_rf_gather_rayp", "kind": "figure",
         "make": lambda: _gather(d, "rayp", "ray parameter (s/km)"), "skip": none_acc,
         "none_reason": "ray parameter missing"},
        {"name": f"{s}_rf_stack", "kind": "figure", "make": lambda: _stack_fig(d, True),
         "skip": none_acc},
        {"name": f"{s}_rf_coverage", "kind": "figure", "make": lambda: _coverage_fig(d),
         "none_reason": "no receiver functions for these settings"},
        {"name": f"{s}_hk_result.csv", "kind": "text", "make": (hk.csv if hk else None),
         "skip": hk_skip},
        {"name": f"{s}_hk_grid.npz", "kind": "bytes", "make": (hk.grid_npz if hk else None),
         "skip": hk_skip},
        {"name": f"{s}_hk_stack", "kind": "figure", "make": (hk.fig if hk else None),
         "skip": hk_skip},
        {"name": f"{s}_rf_methods.txt", "kind": "text", "make": lambda: _methods_txt(d, hk)},
    ]


def project_hk_table(project) -> str:
    """Every stored H-kappa result in the project (the table at the bottom of tab 4)."""
    import pandas as pd

    rows = []
    for s in project.list_results(kind="hk"):
        p = s.get("payload") or json.loads(s.get("payload_json") or "{}")
        q = s.get("params") or json.loads(s.get("params_json") or "{}")
        rows.append({"network": s.get("network") or q.get("network"),
                     "station": s.get("label"), "H_km": p.get("H_km"), "H_lo": p.get("H_lo"),
                     "H_hi": p.get("H_hi"), "kappa": p.get("kappa"), "kappa_lo": p.get("kappa_lo"),
                     "kappa_hi": p.get("kappa_hi"), "Vp": p.get("vp"), "n_rfs": p.get("n_rfs"),
                     "method": q.get("method"), "gauss_a": q.get("gauss_a"), "w1": q.get("w1"),
                     "w2": q.get("w2"), "w3": q.get("w3"), "saved": str(s.get("created_at"))[:19]})
    return pd.DataFrame(rows).to_csv(index=False) if rows else ""
