"""
One-click "Save all results" for the Moment Tensor, Focal Mechanism and
Receiver Function pages (the Source Parameters page has its own, in
modules/ibspe/bulk_export.py, written the same way).

A page describes what it can save as a list of *items*; nothing is computed
until :func:`write_items` is called by the button:

    {"name": "EVT_mt_stations.csv", "kind": "text",   "make": callable -> str}
    {"name": "EVT_momenttensor.xml", "kind": "bytes", "make": callable -> bytes}
    {"name": "EVT_mt_beachball",     "kind": "figure", "make": callable -> matplotlib Figure}
                                     (written as .png at 300 dpi and .pdf)
    {"name": "SAC", "kind": "action", "make": callable(folder) -> list of files written}
                                     (for writers that make many files themselves)
    {"name": ..., "skip": "reason"}  -> recorded in the manifest, not written

Each item is independent: one that fails is recorded with its error and the
others are still written.  A manifest CSV lists every file written or skipped.
"""
from __future__ import annotations

import io
import os
import time
from typing import Any, Callable, Dict, List, Optional

__all__ = ["write_items", "planned_names", "zip_folder", "safe_name", "default_base"]


def safe_name(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "._-() ") else "_" for c in str(name)).strip() or "item"


def default_base(*parts: str) -> str:
    """``<app root>/Waveform/Projects/<parts...>``."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, "Waveform", "Projects", *parts)


def _files_of(item: Dict[str, Any]) -> List[str]:
    if item.get("kind") == "action":
        return [item.get("label", item["name"] + "/ (several files)")]
    if item.get("kind") == "figure":
        return [item["name"] + ".png", item["name"] + ".pdf"]
    return [item["name"]]


def planned_names(items: List[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    for it in items:
        if not it.get("skip"):
            out += _files_of(it)
    return out


def write_items(folder: str, items: List[Dict[str, Any]], overwrite: bool = True,
                manifest_name: Optional[str] = None,
                progress: Optional[Callable[[float, str], None]] = None) -> Dict[str, Any]:
    """Write every item into ``folder``; returns ``{folder, written, skipped, seconds}``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = time.time()
    os.makedirs(folder, exist_ok=True)
    written: List[str] = []
    skipped: List[tuple] = []
    n = max(1, len(items))
    for i, it in enumerate(items):
        names = _files_of(it)
        label = "/".join(names) if len(names) > 1 else names[0]
        if progress:
            progress(i / n, label)
        if it.get("skip"):
            skipped.append((label, str(it["skip"])))
            continue
        paths = [os.path.join(folder, nm) for nm in names]
        if it.get("kind") == "action":
            try:
                made = it["make"](folder) or []
                if made:
                    written += [os.path.relpath(str(f), folder) for f in made]
                else:
                    skipped.append((label, it.get("none_reason", "nothing to write")))
            except Exception as exc:                              # noqa: BLE001
                skipped.append((label, f"{type(exc).__name__}: {str(exc)[:160]}"))
            plt.close("all")
            continue
        if not overwrite and all(os.path.exists(p) for p in paths):
            skipped.append((label, "already in the folder (kept)"))
            continue
        obj = None
        try:
            obj = it["make"]()
            kind = it.get("kind", "bytes")
            if obj is None:
                skipped.append((label, it.get("none_reason", "nothing to write")))
            elif kind == "figure":
                obj.savefig(paths[0], dpi=300, bbox_inches="tight")
                obj.savefig(paths[1], bbox_inches="tight")
                written += names
            elif kind == "text":
                with open(paths[0], "w", encoding="utf-8", newline="") as fh:
                    fh.write(obj if isinstance(obj, str) else str(obj))
                written.append(names[0])
            else:
                with open(paths[0], "wb") as fh:
                    fh.write(obj if isinstance(obj, (bytes, bytearray)) else str(obj).encode("utf-8"))
                written.append(names[0])
        except Exception as exc:                                  # noqa: BLE001
            skipped.append((label, f"{type(exc).__name__}: {str(exc)[:160]}"))
        finally:
            if it.get("kind") == "figure" and obj is not None:
                try:
                    plt.close(obj)
                except Exception:                                 # noqa: BLE001
                    pass
            plt.close("all")
    import csv
    manifest_name = manifest_name or f"{safe_name(os.path.basename(os.path.normpath(folder)))}_export_manifest.csv"
    with open(os.path.join(folder, manifest_name), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "status", "note"])
        for nm in written:
            w.writerow([nm, "written", ""])
        for nm, why in skipped:
            w.writerow([nm, "skipped", why])
    if progress:
        progress(1.0, "done")
    return {"folder": folder, "written": written, "skipped": skipped,
            "seconds": round(time.time() - t0, 1)}


def zip_folder(folder: str) -> bytes:
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(folder)):
            fp = os.path.join(folder, f)
            if os.path.isfile(fp):
                z.write(fp, arcname=f)
    return buf.getvalue()


def render_save_block(st, key: str, title: str, subfolder: str, default_base_dir: str,
                      build_items: Callable[[], List[Dict[str, Any]]],
                      caption: str = "", wide: Optional[Dict[str, Any]] = None) -> None:
    """The Streamlit block shared by the three pages.

    ``build_items`` is called on every rerun but must only *describe* the files
    (cheap); the drawing happens in each item's ``make`` when the button is pressed.
    """
    wide = wide or {}
    st.markdown(f"#### 📦 {title}")
    if caption:
        st.caption(caption)
    bkey = f"{key}_bulk_base_dir"
    if bkey not in st.session_state:
        st.session_state[bkey] = default_base_dir
    base = st.text_input("Project folder (a sub-folder is made for each event or station)",
                         key=bkey, help="Remembered for the rest of the session.")
    target = os.path.join(base, safe_name(subfolder))
    c1, c2 = st.columns([2, 1])
    c1.markdown(f"Destination: `{target}`")
    keep = c2.checkbox("Keep files already there", value=False, key=f"{key}_bulk_keep",
                       help="Off: files of the same name are replaced. On: only missing files are written.")
    items = build_items()
    plan = planned_names(items)
    skips = [(nm, it["skip"]) for it in items if it.get("skip") for nm in _files_of(it)]
    with st.expander(f"Files that will be written ({len(plan)})"
                     + (f", {len(skips)} not available" if skips else "")):
        st.write(", ".join(plan) if plan else "nothing yet")
        for nm, why in skips:
            st.caption(f"{nm}: {why}")
    if st.button(f"💾 Save all results for {subfolder}", type="primary", key=f"{key}_bulk_go", **wide):
        bar = st.progress(0.0, text="starting ...")
        out = write_items(target, items, overwrite=not keep,
                          manifest_name=f"{safe_name(subfolder)}_export_manifest.csv",
                          progress=lambda f, m: bar.progress(min(1.0, f), text=f"writing {m}"))
        out["subfolder"] = subfolder
        st.session_state[f"{key}_bulk_last"] = out
    last = st.session_state.get(f"{key}_bulk_last")
    if last and last.get("subfolder") == subfolder:
        st.success(f"{len(last['written'])} file(s) written to `{last['folder']}` in {last['seconds']} s.")
        if last["skipped"]:
            with st.expander(f"{len(last['skipped'])} item(s) not written, and why"):
                for nm, why in last["skipped"]:
                    st.caption(f"{nm}: {why}")
        if st.button("Prepare a ZIP of this folder", key=f"{key}_bulk_zipbtn"):
            st.session_state[f"{key}_bulk_zip"] = (subfolder, zip_folder(last["folder"]))
        z = st.session_state.get(f"{key}_bulk_zip")
        if z and z[0] == subfolder:
            st.download_button(f"⬇️ Download {subfolder}.zip", z[1], f"{safe_name(subfolder)}.zip",
                               "application/zip", key=f"{key}_bulk_zipdl")
