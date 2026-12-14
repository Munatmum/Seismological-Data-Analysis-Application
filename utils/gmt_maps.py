"""
================================================================================
 gmt_maps.py  --  every geographic map in the application, drawn with GMT
================================================================================

All maps in the application are drawn with the Generic Mapping Tools through
PyGMT (Wessel et al., 2019, G-cubed 20, 5556-5564; Tian et al., PyGMT).  One
module holds the shared pieces -- region and projection choice, the basemap,
symbols, rendering to bytes, showing in Streamlit -- so every page produces
maps with the same look, and a change of style is made in one place.

Each public ``*_map`` function draws one kind of map and returns the finished
figure as bytes in the requested format: PNG for the screen, PDF/EPS/SVG for a
manuscript.  The same call therefore gives the figure on the page and the file
that goes into a paper.

Installation
------------
PyGMT needs the GMT 6 library, which pip cannot install.  Use conda:

    conda install -c conda-forge pygmt

``available()`` reports whether PyGMT and GMT can be loaded; callers show a
plain fallback (and say why) when they cannot, so a machine without GMT still
runs the rest of the application.

Basemap
-------
``relief=True`` shades the land and sea floor with SRTM15+/ETOPO topography
(``@earth_relief``) that GMT downloads from its data server on first use and
caches in ``~/.gmt``.  If the download fails (no network) the map falls back to
flat land and water colours rather than failing.
"""

from __future__ import annotations

import io
import math
import re
import os
import tempfile
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "country_at", "state_at", "nearest_countries", "describe_location", "LAST",
    "available", "unavailable_reason", "show", "fallback_note",
    "station_event_map", "catalogue_map", "fdsn_station_map",
    "rf_coverage_map", "rf_stations_map", "rf_ccp_profile_map",
    "rf_station_event_global_map", "rf_ccp_depth_map", "simple_station_map",
    "relief_resolution",
]

# GMT's C library keeps global state; PyGMT is not safe to call from two
# threads at once, and Streamlit runs every browser session on its own thread.
_LOCK = threading.RLock()

_STATUS: Dict[str, Any] = {}

#: Colours shared by every map (colour-blind safe; matches the Plotly palette
#: used elsewhere in the application).
COL = {
    "land": "#f1efe8",
    "water": "#dbe9f6",
    "coast": "0.35p,#555555",
    "border": "0.4p,#888888,-",
    "station": "#1f4e79",
    "station_used": "#2e7d32",
    "station_unused": "#9e9e9e",
    "event": "#c62828",
    "ellipse": "#c62828",
    "accent": "#ef6c00",
    "muted": "#9e9e9e",
}


# ----------------------------------------------------------------------------
#  Availability
# ----------------------------------------------------------------------------
def available() -> bool:
    """True when PyGMT imports and the GMT library answers."""
    if "ok" not in _STATUS:
        try:
            with _LOCK:
                import pygmt  # noqa: F401
                from pygmt.clib import Session
                with Session() as lib:
                    _STATUS["version"] = lib.info.get("version", "?")
            _STATUS["ok"] = True
        except Exception as exc:                               # noqa: BLE001
            _STATUS["ok"] = False
            _STATUS["why"] = f"{type(exc).__name__}: {exc}"
    return bool(_STATUS["ok"])


def unavailable_reason() -> str:
    available()
    return _STATUS.get("why", "")


def fallback_note(alternative: str = "the alternative renderer") -> str:
    """One line for the page when GMT is not installed."""
    return (f"GMT (PyGMT) is not installed on this computer, so the map is drawn "
            f"with {alternative}. GMT can be installed with `conda install -c "
            f"conda-forge pygmt`." + (f" ({unavailable_reason()})"
                                      if unavailable_reason() else ""))


def choose(key: str, alternative: str = "Plotly (interactive)",
           label: str = "Map drawn with") -> bool:
    """Let the user choose between GMT (the default) and the alternative
    renderer of a map.  Returns True when the map is to be drawn with GMT,
    which requires GMT to be installed; otherwise the caller draws the
    alternative.  When GMT is chosen but not installed, a note says so."""
    import streamlit as st
    options = ["GMT", alternative]
    choice = st.radio(label, options, index=0, horizontal=True,
                      key=f"{key}__renderer",
                      help="GMT draws a static map with coastlines, borders and "
                           f"optional relief. {alternative} is the renderer used "
                           "when GMT is not installed.")
    if choice != "GMT":
        return False
    if available():
        return True
    st.info(fallback_note(alternative))
    return False


def show(png: bytes, caption: Optional[str] = None,
         download_name: Optional[str] = None, key: Optional[str] = None,
         where: Optional[Tuple[float, float]] = None) -> None:
    """Show a rendered GMT map in Streamlit, full width.  ``where`` = (lon, lat)
    of the epicentre adds a one-line statement of the country (or state) it
    lies in, or the nearest coasts when it is offshore."""
    import streamlit as st
    if where is not None:
        try:
            st.markdown(f"**📍 {describe_location(float(where[0]), float(where[1]))}**")
        except Exception:                                      # noqa: BLE001
            pass
    if LAST.get("relief_requested") and not LAST.get("relief_drawn"):
        st.caption("Shaded topography could not be drawn"
                   + (f" ({LAST['relief_error']})" if LAST.get("relief_error") else "")
                   + "; the map shows land, sea and borders only.")
    try:
        st.image(png, caption=caption, use_container_width=True)
    except TypeError:                                   # older Streamlit
        st.image(png, caption=caption, use_column_width=True)
    if download_name:
        import re
        download_name = re.sub(r"[^A-Za-z0-9._-]+", "_", download_name)
        st.download_button("Download map (PNG)", png, file_name=download_name,
                           mime="image/png", key=key)


# ----------------------------------------------------------------------------
#  Geometry helpers
# ----------------------------------------------------------------------------
def _finite(lons, lats):
    lo = np.asarray(lons, float).ravel()
    la = np.asarray(lats, float).ravel()
    m = np.isfinite(lo) & np.isfinite(la)
    return lo[m], la[m]


def region_from_points(lons: Sequence[float], lats: Sequence[float],
                       pad_frac: float = 0.15, min_pad_deg: float = 0.05,
                       aspect: Optional[float] = None) -> List[float]:
    """[W, E, S, N] enclosing the points with a margin.

    ``aspect`` (width / height on the page) widens whichever side is short so
    the map fills a panel of that shape.
    """
    lo, la = _finite(lons, lats)
    if lo.size == 0:
        return [-180.0, 180.0, -80.0, 80.0]
    # handle the dateline: work in 0..360 if that is more compact
    lo360 = np.mod(lo, 360.0)
    if (lo.max() - lo.min()) > 180.0 and (lo360.max() - lo360.min()) < (lo.max() - lo.min()):
        lo = lo360
    w, e, s, n = lo.min(), lo.max(), la.min(), la.max()
    pad = max(pad_frac * max(e - w, n - s), min_pad_deg)
    w, e, s, n = w - pad, e + pad, s - pad, n + pad
    if aspect:
        k = max(math.cos(math.radians(0.5 * (s + n))), 0.2)
        width_km, height_km = (e - w) * k, (n - s)
        if width_km / height_km < aspect:
            extra = 0.5 * (aspect * height_km / k - (e - w))
            w, e = w - extra, e + extra
        else:
            extra = 0.5 * ((e - w) * k / aspect - (n - s))
            s, n = s - extra, n + extra
    s, n = max(s, -89.5), min(n, 89.5)
    if e - w > 360.0:
        w, e = -180.0, 180.0
    return [float(w), float(e), float(s), float(n)]


def _span_km(region: Sequence[float]) -> float:
    w, e, s, n = region
    k = math.cos(math.radians(0.5 * (s + n)))
    return max((e - w) * 111.2 * k, (n - s) * 111.2)


def relief_resolution(region: Sequence[float]) -> str:
    """Earth-relief grid fine enough for the map but not needlessly large."""
    span = _span_km(region)
    for limit, res in ((30, "03s"), (120, "15s"), (400, "30s"), (1200, "01m"),
                       (3000, "02m"), (8000, "05m")):
        if span <= limit:
            return res
    return "10m"


def _coast_resolution(region: Sequence[float]) -> str:
    span = _span_km(region)
    if span < 60:
        return "f"
    if span < 400:
        return "h"
    if span < 2000:
        return "i"
    if span < 8000:
        return "l"
    return "c"


def destination_point(lat: float, lon: float, az_deg: float, dist_km):
    """Great-circle destination (spherical Earth, R = 6371 km)."""
    R = 6371.0
    d = np.asarray(dist_km, float) / R
    a = math.radians(az_deg)
    p1 = math.radians(lat)
    l1 = math.radians(lon)
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(a))
    l2 = l1 + np.arctan2(np.sin(a) * np.sin(d) * np.cos(p1),
                         np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), (np.degrees(l2) + 540.0) % 360.0 - 180.0


def small_circle(lat: float, lon: float, radius_km: float, n: int = 181):
    la, lo = zip(*[destination_point(lat, lon, a, radius_km)
                   for a in np.linspace(0.0, 360.0, n)])
    return np.asarray(lo, float), np.asarray(la, float)


def _nice_step(span_km: float, target: int = 5) -> float:
    for step in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000):
        if span_km / step <= target:
            return float(step)
    return 5000.0


# ----------------------------------------------------------------------------
#  Figure plumbing
# ----------------------------------------------------------------------------
def _pygmt():
    import pygmt
    return pygmt


def _config(pygmt):
    pygmt.config(FONT_ANNOT_PRIMARY="8p,Helvetica,#333333",
                 FONT_LABEL="9p,Helvetica,#333333",
                 FONT_TITLE="11p,Helvetica-Bold,#222222",
                 MAP_FRAME_TYPE="fancy", MAP_FRAME_WIDTH="2.5p",
                 FORMAT_GEO_MAP="ddd:mmF", MAP_TITLE_OFFSET="6p",
                 PS_PAGE_COLOR="white")


#: what the last map call could and could not draw (read by the pages to tell
#: the user, e.g. that the topography could not be downloaded)
LAST: Dict[str, Any] = {}


def _basemap(fig, region, projection, title: str = "", relief: bool = False,
             borders: bool = True, frame: Optional[Sequence[str]] = None,
             land: Optional[str] = None, water: Optional[str] = None,
             country_labels: bool = True, avoid=None, avoid_boxes=()) -> bool:
    """Draw relief (optional), land/water, coast, national and state borders and
    country names.  Returns True when shaded relief was drawn."""
    pygmt = _pygmt()
    fr = list(frame) if frame is not None else ["af", "WSne"]
    if title:
        # the title modifier must ride on the axes string, not stand alone
        idx = next((i for i, f in enumerate(fr) if f[:1] in "WSENwsen"), None)
        if idx is None:
            fr.append(f"+t{title}")
        else:
            fr[idx] = fr[idx] + f"+t{title}"
    drew_relief = False
    LAST["relief_requested"] = bool(relief)
    LAST["relief_error"] = ""
    if relief:
        try:
            grid = pygmt.datasets.load_earth_relief(
                resolution=relief_resolution(region), region=region,
                registration=None)
            fig.basemap(region=region, projection=projection, frame=fr)
            fig.grdimage(grid=grid, cmap="geo", shading=True, transparency=15)
            drew_relief = True
        except Exception as exc:                               # noqa: BLE001
            LAST["relief_error"] = f"{type(exc).__name__}: {exc}"[:300]
    LAST["relief_drawn"] = drew_relief
    res = _coast_resolution(region)
    kw: Dict[str, Any] = dict(region=region, projection=projection,
                              resolution=res, shorelines=COL["coast"],
                              area_thresh=10 if res in "fh" else 100)
    if borders:
        # 1 = national borders, 2 = state/province borders (US, Canada, Mexico,
        # Brazil, Australia, ...); GMT draws level 2 only where it exists
        kw["borders"] = ["1/0.8p,#555555", "2/0.35p,#8a8a8a,4_2"]
    if drew_relief:
        fig.coast(**kw)
    else:
        fig.coast(land=land or COL["land"], water=water or COL["water"],
                  frame=fr, **kw)
    if country_labels:
        _m = re.search(r"([\d.]+)c$", str(projection))
        _country_labels(fig, region, size_pt=7.5,
                        width_cm=float(_m.group(1)) if _m else 16.0, avoid=avoid,
                        avoid_boxes=avoid_boxes)
    return drew_relief


# ----------------------------------------------------------------------------
#  Countries (DCW-GMT outlines, utils/data/dcw_countries.json.gz)
# ----------------------------------------------------------------------------
_COUNTRIES: List[Dict[str, Any]] = []
_STATES: List[Dict[str, Any]] = []


def _load_dcw() -> None:
    if _COUNTRIES:
        return
    import gzip
    import json
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                        "dcw_countries.json.gz")
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:                                          # noqa: BLE001
        data = {}
    for key, dest in (("countries", _COUNTRIES), ("states", _STATES)):
        for c in data.get(key, []):
            c["_rings"] = [np.asarray(r, float) for r in c["rings"]]
            c["_holes"] = [np.asarray(r, float) for r in c.get("holes", [])]
            dest.append(c)


def _countries() -> List[Dict[str, Any]]:
    _load_dcw()
    return _COUNTRIES


def _containing(items, lon, lat):
    for c in items:
        w, s_, e, n = c["bbox"]
        if not (s_ <= lat <= n and w <= lon <= e):
            continue
        if any(_inside(r, lon, lat) for r in c["_rings"]) and \
                not any(_inside(h, lon, lat) for h in c["_holes"]):
            return c
    return None


def _inside(ring: np.ndarray, x: float, y: float) -> bool:
    from matplotlib.path import Path
    return bool(Path(ring).contains_point((x, y)))


def country_at(lon: float, lat: float) -> Optional[str]:
    """Name of the country containing the point, or None at sea."""
    lon = ((lon + 180.0) % 360.0) - 180.0
    c = _containing(_countries(), lon, lat)
    return c["name"] if c else None


def state_at(lon: float, lat: float) -> Optional[str]:
    """State or province containing the point, where DCW-GMT has them
    (Argentina, Australia, Brazil, Canada, China, India, Norway, Russia, USA)."""
    _load_dcw()
    lon = ((lon + 180.0) % 360.0) - 180.0
    c = _containing(_STATES, lon, lat)
    return c["state"] if c else None


def nearest_countries(lon: float, lat: float, max_km: float = 150.0,
                      n: int = 3) -> List[Tuple[str, float]]:
    """Countries whose outline lies within ``max_km`` of the point, nearest
    first, with the distance to the nearest vertex of the outline (outlines
    are simplified to ~1 km)."""
    lon = ((lon + 180.0) % 360.0) - 180.0
    dlat = max_km / 111.19
    dlon = dlat / max(math.cos(math.radians(lat)), 0.05)
    out = []
    for c in _countries():
        w, s_, e, n_ = c["bbox"]
        if lat < s_ - dlat or lat > n_ + dlat or lon < w - dlon or lon > e + dlon:
            continue
        best = np.inf
        for r in c["_rings"]:
            p1, p2 = np.radians(lat), np.radians(r[:, 1])
            dl = np.radians(r[:, 0] - lon)
            cosd = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
            best = min(best, float(6371.0 * np.arccos(np.clip(cosd, -1, 1)).min()))
        if best <= max_km:
            out.append((c["name"], best))
    return sorted(out, key=lambda t: t[1])[:n]


def describe_location(lon: float, lat: float) -> str:
    """One line for the page: the country of an epicentre, or the nearest
    coasts when it is offshore."""
    name = country_at(lon, lat)
    if name:
        st_ = state_at(lon, lat)
        where = f"{st_}, {name}" if st_ else name
        return f"Epicentre in {where} ({lat:.3f}°, {lon:.3f}°)."
    near = nearest_countries(lon, lat)
    if near:
        return (f"Epicentre offshore ({lat:.3f}°, {lon:.3f}°); nearest coasts: "
                + ", ".join(f"{nm} {d:.0f} km" for nm, d in near) + ".")
    return f"Epicentre offshore ({lat:.3f}°, {lon:.3f}°), more than 150 km from any coast."


def _merc_y(lat):
    lat = np.clip(np.asarray(lat, float), -85.0, 85.0)
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def _to_cm(region, width_cm, lon, lat):
    """Mercator map coordinates (cm from the lower-left corner)."""
    w, e, s_, n = region
    sc = width_cm / np.radians(e - w)
    x = (np.asarray(lon, float) - w) * np.pi / 180.0 * sc
    y = (_merc_y(lat) - _merc_y(s_)) * sc
    return x, y, float((_merc_y(n) - _merc_y(s_)) * sc)


def _visible_labels(region, items, nx: int = 30, min_frac: float = 0.02,
                    avoid=None, width_cm: float = 16.0, size_pt: float = 8.0,
                    text_of=None, avoid_boxes=()):
    """Where to write the names of the regions (countries or states) that are
    actually visible in ``region``: the land inside the frame is sampled on a
    grid and each name goes at its most interior visible sample, so a country
    whose centre lies outside the map is still named.  Returns
    [(item, lon, lat, fraction_of_frame)], largest first."""
    from matplotlib.path import Path
    w, e, s_, n = region
    ny = max(8, int(round(nx * (n - s_) / max(e - w, 1e-6))))
    ny = min(ny, 40)
    gx, gy = np.meshgrid(np.linspace(w, e, nx + 2)[1:-1], np.linspace(s_, n, ny + 2)[1:-1])
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    out = []
    for c in items:
        bw, bs, be, bn = c["bbox"]
        if be < w or bw > e or bn < s_ or bs > n:
            continue
        mask = np.zeros(len(pts), bool)
        for r in c["_rings"]:
            mask |= Path(r).contains_points(pts)
        for h in c.get("_holes", []):
            mask &= ~Path(h).contains_points(pts)
        k = int(mask.sum())
        if k == 0 or k < min_frac * len(pts):
            continue
        k_all = mask.copy()
        if avoid is not None and len(avoid[0]):
            # keep the name's text box clear of stations / epicentre
            gxc, gyc, _h = _to_cm(region, width_cm, pts[:, 0], pts[:, 1])
            ax, ay, _h = _to_cm(region, width_cm, avoid[0], avoid[1])
            txt = text_of(c) if text_of else c.get("name", "")
            half_w = 0.5 * len(txt) * size_pt * 0.0353 * 0.62 + 0.25
            half_h = 0.5 * size_pt * 0.0353 * 1.3 + 0.55     # room for state line
            for xi, yi in zip(ax, ay):
                mask &= ~((np.abs(gxc - xi) < half_w) & (np.abs(gyc - yi) < half_h))
            for (bx0, by0, bx1, by1) in avoid_boxes:
                mask &= ~((gxc > bx0 - half_w) & (gxc < bx1 + half_w) &
                          (gyc > by0 - half_h) & (gyc < by1 + half_h))
            if not mask.any():
                mask = k_all                      # nowhere clear: fall back
        grid = mask.reshape(ny, nx)
        # interior score: same-region samples in the 5 x 5 neighbourhood
        pad = np.pad(grid.astype(int), 2)
        score = sum(pad[2 + i:2 + i + ny, 2 + j:2 + j + nx]
                    for i in range(-2, 3) for j in range(-2, 3)) * grid
        cen = pts[k_all].mean(axis=0)
        d = np.hypot(gx - cen[0], gy - cen[1])
        best = np.lexsort((d.ravel(), -score.ravel()))[0]
        out.append((c, float(gx.ravel()[best]), float(gy.ravel()[best]), k / len(pts)))
    return sorted(out, key=lambda t: -t[3])


def _declutter(cands, region, width_cm: float, size_pt: float, max_labels: int):
    """Drop labels whose text boxes would overlap a larger one's."""
    w, e, s_, n = region
    deg_per_cm = (e - w) / width_cm
    ch = size_pt * 0.0353 * 0.62 * deg_per_cm            # character width (deg)
    hh = size_pt * 0.0353 * 1.3 * deg_per_cm             # line height (deg)
    kept, boxes = [], []
    for c, x, y, f, txt in cands:
        half = 0.5 * len(txt) * ch
        box = (x - half, x + half, y - hh / 2, y + hh / 2)
        if any(not (box[1] < b[0] or box[0] > b[1] or box[3] < b[2] or box[2] > b[3])
               for b in boxes):
            continue
        # keep the text inside the frame
        x = min(max(x, w + half), e - half)
        kept.append((x, y, txt)); boxes.append(box)
        if len(kept) >= max_labels:
            break
    return kept


def _state_items():
    _load_dcw()
    return _STATES


def _country_labels(fig, region, size_pt: float = 8, max_labels: int = 10,
                    width_cm: float = 16.0, avoid=None, avoid_boxes=()) -> None:
    """Name the countries visible in the map (and, on regional maps, the
    first-level states/provinces DCW provides: US, Canada, Australia, Brazil,
    Argentina, China, India, Norway, Russia)."""
    try:
        cands = [(c, x, y, f, c["name"].upper())
                 for c, x, y, f in _visible_labels(
                     region, _countries(), avoid=avoid, width_cm=width_cm, size_pt=size_pt,
                     text_of=lambda c: c["name"], avoid_boxes=avoid_boxes)]
        st_c = []
        if _span_km(region) < 1500:
            st_c = [(c, x, y, f, c["state"])
                    for c, x, y, f in _visible_labels(
                        region, _state_items(), avoid=avoid, width_cm=width_cm,
                        size_pt=size_pt - 1, text_of=lambda c: c["state"],
                        avoid_boxes=avoid_boxes)]
        rows = _declutter(cands, region, width_cm, size_pt, max_labels)
        if rows:
            fig.text(x=[r[0] for r in rows], y=[r[1] for r in rows],
                     text=[r[2] for r in rows], font=f"{size_pt}p,Helvetica-Bold,#5a5a5a",
                     justify="CM", fill="white@45", clearance="1p/1p")
        if st_c:
            # the state that contains a country label is written right under it;
            # other visible states keep their own interior points
            under, used_states = [], set()
            for x, y, _t in rows:
                sname = state_at(x, y)
                if sname:
                    under.append((x, y, sname))
                    used_states.add(sname)
            if under:
                fig.text(x=[r[0] for r in under], y=[r[1] for r in under],
                         text=[r[2] for r in under],
                         font=f"{size_pt - 1}p,Helvetica-Oblique,#6a6a6a",
                         justify="CM", offset="0c/-0.33c", fill="white@45",
                         clearance="1p/1p")
            st_c = [t for t in st_c if t[4] not in used_states]
            rows2 = _declutter(st_c, region, width_cm, size_pt - 1, max_labels)
            if rows2:
                fig.text(x=[r[0] for r in rows2], y=[r[1] for r in rows2],
                         text=[r[2] for r in rows2],
                         font=f"{size_pt - 1}p,Helvetica-Oblique,#6a6a6a",
                         justify="CM", fill="white@45", clearance="1p/1p")
    except Exception:                                          # noqa: BLE001
        pass


def _inset_corner(region, width_cm, lons, lats, inset_w=4.4, inset_h=3.4,
                  corners=("TR", "BL", "TL", "BR")) -> str:
    """The corner where the locator inset hides the fewest stations/events
    (ties go to the first corner listed)."""
    if not len(lons):
        return corners[0]
    x, y, H = _to_cm(region, width_cm, lons, lats)
    best, best_n = corners[0], None
    for c in corners:
        x0 = width_cm - inset_w - 0.4 if c[1] == "R" else 0.0
        y0 = H - inset_h - 0.4 if c[0] == "T" else 0.0
        n = int(np.sum((x >= x0) & (x <= x0 + inset_w + 0.4) &
                       (y >= y0) & (y <= y0 + inset_h + 0.4)))
        if best_n is None or n < best_n:
            best, best_n = c, n
    return best


def _corner_box(region, width_cm, corner, w=4.4, h=3.4):
    """(x0, y0, x1, y1) in map cm of a box tucked into ``corner``."""
    _x, _y, H = _to_cm(region, width_cm, [region[0]], [region[2]])
    x0 = width_cm - w - 0.2 if corner[1] == "R" else 0.0
    y0 = H - h - 0.2 if corner[0] == "T" else 0.0
    return (x0, y0, x0 + w + 0.2, y0 + h + 0.2)


def _locator_inset(fig, main_region, point: Optional[Tuple[float, float]] = None,
                   width_cm: float = 4.4, position: str = "jTR+o0.15c/0.15c") -> None:
    """A small locator map: the surrounding countries, named, with the extent
    of the main map outlined and the epicentre marked."""
    w, e, s_, n = main_region
    cx, cy = 0.5 * (w + e), 0.5 * (s_ + n)
    half = max(9.0, 3.0 * max(e - w, n - s_))
    half = min(half, 60.0)
    k = max(math.cos(math.radians(cy)), 0.2)
    reg = [cx - half / k * 0.75, cx + half / k * 0.75, max(cy - half * 0.6, -85.0),
           min(cy + half * 0.6, 85.0)]
    if reg[1] - reg[0] > 340:
        reg[0], reg[1] = -180.0, 180.0
    # GMT needs the inset size in -D (+w); without it the inset has zero size
    def _my(lat):
        return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    h_cm = width_cm * (_my(reg[3]) - _my(reg[2])) / math.radians(reg[1] - reg[0])
    h_cm = float(min(max(h_cm, 1.5), 1.4 * width_cm))
    pos = position if "+w" in position else position.replace(
        "+o", f"+w{width_cm:g}c/{h_cm:.2f}c+o", 1)
    try:
        with fig.inset(position=pos, box="+gwhite+p0.6p,#666666"):
            fig.coast(region=reg, projection=f"M{width_cm}c", land="#e6e1d6",
                      water="#d4e4f2", shorelines="0.2p,#888888",
                      borders=["1/0.4p,#555555", "2/0.2p,#999999"], resolution="l",
                      area_thresh=500)
            # names of the countries in view; where few countries are visible
            # (e.g. inside the US) the states are named as well
            vis = _visible_labels(reg, _countries(), nx=24, min_frac=0.01)
            cands = [(c, x, y, f, c["name"]) for c, x, y, f in vis]
            rows = _declutter(cands, reg, width_cm, 5.5, 7)
            if len(rows) < 4:
                st_vis = _visible_labels(reg, _state_items(), nx=24, min_frac=0.03)
                st_rows = _declutter([(c, x, y, f, c["state"]) for c, x, y, f in st_vis],
                                     reg, width_cm, 5.0, 6)
            else:
                st_rows = []
            if rows:
                fig.text(x=[r[0] for r in rows], y=[r[1] for r in rows],
                         text=[r[2].upper() if st_rows else r[2] for r in rows],
                         font="5.5p,Helvetica-Bold,#333333" if st_rows else "5.5p,Helvetica,#333333",
                         justify="CM", offset="0c/0.22c" if st_rows else "0c/0c")
            if st_rows:
                fig.text(x=[r[0] for r in st_rows], y=[r[1] for r in st_rows],
                         text=[r[2] for r in st_rows], font="5p,Helvetica-Oblique,#555555",
                         justify="CM")
            # extent of the main map
            fig.plot(x=[w, e, e, w, w], y=[s_, s_, n, n, s_], pen="1.0p,#c62828")
            if point is not None:
                fig.plot(x=[point[0]], y=[point[1]], style="a0.22c", fill="#c62828",
                         pen="0.25p,black")
    except Exception:                                          # noqa: BLE001
        pass


def _render(fig, fmt: str = "png", dpi: int = 200) -> bytes:
    fmt = fmt.lower().lstrip(".")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f"map.{fmt}")
        kw: Dict[str, Any] = dict(crop=True)
        if fmt in ("png", "jpg", "tif"):
            kw["dpi"] = int(dpi)
        fig.savefig(path, **kw)
        with open(path, "rb") as fh:
            return fh.read()


def _scalebar(fig, region):
    span = _span_km(region)
    if span > 6000:
        return
    L = _nice_step(span, 4)
    lat = 0.5 * (region[2] + region[3])
    spec = f"jBR+o0.35c/0.35c+c{lat:.3f}+w{L:g}k+f+l"
    box = "+gwhite@20+p0.3p,#999999"
    try:
        # PyGMT >= 0.19 has Figure.scalebar; older releases use basemap(map_scale=)
        if hasattr(fig, "scalebar"):
            try:
                fig.scalebar(position=f"jBR+o0.35c/0.35c", length=f"{L:g}k",
                             fancy=True, label=True, box=True)
                return
            except Exception:                                  # noqa: BLE001
                pass
        fig.basemap(map_scale=spec, box=box)
    except Exception:                                          # noqa: BLE001
        pass


#: Symbol sizes (cm) and pens for every map.  Kept small on purpose: a station
#: is a point, so its symbol only has to be legible, not prominent; the
#: epicentre is marked a little larger so it stays findable among stations.
SYM = dict(station=0.20, station_unused=0.17, station_pen="0.3p,black",
           event=0.30, event_pen="0.35p,black", small_event=0.06,
           label_font="6p,Helvetica,#222222", label_offset="0c/0.16c")


def _legend_entries(fig, entries, position: str = "jTL+o0.2c") -> None:
    """Draw a legend from explicit entries, so the symbols in it have the same
    size as on the map and the rows are evenly spaced.

    ``entries``: (gmt_symbol, size, fill, pen, text); ``gmt_symbol`` "e" takes
    size "0/major/minor".  Empty fill or pen = "-"."""
    if not entries:
        return
    lines = []
    for i, (sym, size, fill, pen, text) in enumerate(entries):
        if i:
            lines.append("G 0.09c")
        sz = size if isinstance(size, str) else f"{size:g}c"
        lines.append(f"S 0.25c {sym} {sz} {fill or '-'} {pen or '-'} 0.55c {text}")
    width = 1.0 + 0.115 * max(len(e[4]) for e in entries)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write("\n".join(lines) + "\n")
        path = fh.name
    try:
        fig.legend(spec=path, position=f"{position}+w{width:.2f}c",
                   box="+gwhite@10+p0.3p,#9a9a9a+c0.12c/0.15c")
    except Exception:                                          # noqa: BLE001
        pass
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _legend(fig, position: str = "jTL+o0.2c"):
    try:
        fig.legend(position=position + "+l1.45", box="+gwhite@10+p0.3p,#9a9a9a+c0.12c/0.15c")
    except Exception:                                          # noqa: BLE001
        pass


def _label(fig, lons, lats, texts, font=None, offset=None):
    font = font or SYM["label_font"]
    offset = offset or SYM["label_offset"]
    lo, la = np.asarray(lons, float), np.asarray(lats, float)
    if lo.size == 0:
        return
    fig.text(x=lo, y=la, text=[str(t) for t in texts], font=font,
             justify="CB", offset=offset, fill="white@40", clearance="0.5p/0.5p",
             no_clip=False)


def _projection_for(region, width_cm: float) -> str:
    w, e, s, n = region
    span = _span_km(region)
    if span > 9000 or (e - w) >= 300:
        return f"W{0.5 * (w + e):.3f}/{width_cm}c"
    return f"M{width_cm}c"


# ============================================================================
#  1. Location module: stations, epicentre, ellipse
# ============================================================================
def station_event_map(stations: Iterable[Dict[str, Any]],
                      event: Optional[Dict[str, Any]] = None,
                      other_events: Optional[Sequence[Tuple[float, float, float]]] = None,
                      show_rays: bool = False, show_rings: bool = True,
                      show_labels: bool = True, relief: bool = False,
                      title: str = "", width_cm: float = 16.0,
                      fmt: str = "png", dpi: int = 200, locator: bool = True) -> bytes:
    """Network map for one located event.

    ``stations``: dicts with ``code, lat, lon`` and ``used`` (True when the
    station contributed a pick).  ``event``: dict with ``lat, lon`` and
    optionally ``depth_km``, ``ell_major_km``, ``ell_minor_km`` (semi-axes,
    68 %) and ``ell_az_deg``.  ``other_events``: (lat, lon, depth) background
    seismicity.
    """
    st_list = [s for s in stations
               if s.get("lat") is not None and s.get("lon") is not None
               and np.isfinite(s["lat"]) and np.isfinite(s["lon"])]
    lons = [s["lon"] for s in st_list]
    lats = [s["lat"] for s in st_list]
    if event is not None:
        lons.append(event["lon"])
        lats.append(event["lat"])
    if not lons:
        raise ValueError("nothing to plot: no station or event coordinates")
    region = region_from_points(lons, lats, pad_frac=0.18, aspect=1.25)
    with _LOCK:
        pygmt = _pygmt()
        fig = pygmt.Figure()
        with pygmt.config():
            _config(pygmt)
            proj = _projection_for(region, width_cm)
            inset_c = _inset_corner(region, width_cm, lons, lats,
                                    corners=("TR", "BL", "TL")) if locator else None
            _basemap(fig, region, proj, title=title, relief=relief,
                     avoid=(np.asarray(lons, float), np.asarray(lats, float)),
                     avoid_boxes=([_corner_box(region, width_cm, inset_c)] if inset_c else [])
                     + [_corner_box(region, width_cm, "BR", w=width_cm * 0.33, h=1.4)])
            legend: List[Tuple[str, Any, str, str, str]] = []

            if other_events:
                oe = np.asarray(other_events, float)
                fig.plot(x=oe[:, 1], y=oe[:, 0], style=f"c{SYM['small_event']}c",
                         fill="#555555@40")
                legend.append(("c", SYM["small_event"] * 1.5, "#555555@40", "-",
                               "other events"))

            if event is not None:
                elat, elon = float(event["lat"]), float(event["lon"])
                if show_rays:
                    for s in st_list:
                        if s.get("used"):
                            fig.plot(x=[elon, s["lon"]], y=[elat, s["lat"]],
                                     pen="0.3p,#000000@70")
                if show_rings:
                    dmax = max((_gc_km(elat, elon, s["lat"], s["lon"]) for s in st_list),
                               default=0.0)
                    if dmax > 0:
                        step = _nice_step(dmax, 5)
                        r = step
                        while r <= dmax + step:
                            x, y = small_circle(elat, elon, r)
                            fig.plot(x=x, y=y, pen="0.3p,#000000@65,4_2")
                            fig.text(x=x[0], y=y[0], text=f"{r:g} km",
                                     font="5.5p,Helvetica,#666666", justify="CB",
                                     offset="0c/0.06c", no_clip=False)
                            r += step

            unused = [s for s in st_list if not s.get("used")]
            used = [s for s in st_list if s.get("used")]
            if unused:
                fig.plot(x=[s["lon"] for s in unused], y=[s["lat"] for s in unused],
                         style=f"t{SYM['station_unused']}c",
                         fill=COL["station_unused"] + "@35", pen="0.25p,#555555")
                legend.append(("t", SYM["station_unused"], COL["station_unused"] + "@35",
                               "0.25p,#555555", "station (no pick)"))
            if used:
                fig.plot(x=[s["lon"] for s in used], y=[s["lat"] for s in used],
                         style=f"t{SYM['station']}c", fill=COL["station_used"],
                         pen=SYM["station_pen"])
                legend.append(("t", SYM["station"], COL["station_used"],
                               SYM["station_pen"], "station (used)"))
            if show_labels and st_list:
                lab = used if used else st_list
                _label(fig, [s["lon"] for s in lab], [s["lat"] for s in lab],
                       [s["code"] for s in lab])

            if event is not None:
                maj = event.get("ell_major_km")
                mnr = event.get("ell_minor_km")
                az = event.get("ell_az_deg")
                if maj is not None and mnr is not None and az is not None \
                        and np.isfinite(maj) and np.isfinite(mnr) and maj > 0:
                    # GMT -SE takes azimuth and FULL axis lengths in km (true scale)
                    fig.plot(data=np.array([[elon, elat, float(az),
                                             2 * float(maj), 2 * float(max(mnr, 1e-3))]]),
                             style="E", pen="0.6p," + COL["ellipse"],
                             fill=COL["ellipse"] + "@85")
                    # drawn to true scale; say so when it is hidden by the star
                    km_per_cm = ((region[1] - region[0]) * 111.2
                                 * math.cos(math.radians(elat)) / width_cm)
                    hidden = 2 * float(maj) / km_per_cm < SYM["event"]
                    legend.append(("e", "0/0.34c/0.20c", COL["ellipse"] + "@85",
                                   "0.6p," + COL["ellipse"],
                                   "68 % ellipse (smaller than star)" if hidden
                                   else "68 % confidence ellipse"))
                fig.plot(x=[elon], y=[elat], style=f"a{SYM['event']}c", fill=COL["event"],
                         pen=SYM["event_pen"])
                legend.append(("a", SYM["event"], COL["event"], SYM["event_pen"],
                               "epicentre"))
            _scalebar(fig, region)
            # inset and legend go in the corners that hide the fewest symbols
            free = [c for c in ("TL", "BL", "TR") if c != inset_c]
            leg_c = _inset_corner(region, width_cm, lons, lats, inset_w=4.0,
                                  inset_h=0.45 * len(legend) + 0.3, corners=tuple(free))
            _legend_entries(fig, legend, f"j{leg_c}+o0.2c")
            if locator:
                _locator_inset(fig, region,
                               (float(event["lon"]), float(event["lat"])) if event else None,
                               position=f"j{inset_c}+o0.15c/0.15c")
        return _render(fig, fmt, dpi)


def _gc_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return 6371.0 * math.acos(max(-1.0, min(1.0, c)))


# ============================================================================
#  2. Location module: catalogue map
# ============================================================================
def catalogue_map(lons: Sequence[float], lats: Sequence[float],
                  depths: Sequence[float], mags: Optional[Sequence[float]] = None,
                  stations: Optional[Iterable[Dict[str, Any]]] = None,
                  relief: bool = False, title: str = "", width_cm: float = 17.0,
                  fmt: str = "png", dpi: int = 200) -> bytes:
    """Catalogue epicentres coloured by depth and sized by magnitude.

    Events without a magnitude keep the smallest symbol rather than being
    dropped: where an event is remains worth seeing.
    """
    lo = np.asarray(lons, float)
    la = np.asarray(lats, float)
    dp = np.asarray(depths, float) if depths is not None else np.zeros_like(lo)
    dp = np.where(np.isfinite(dp), dp, 0.0)
    if mags is not None:
        mg = np.asarray(mags, float)
        if np.isfinite(mg).any():
            floor = float(np.nanmin(mg))
            size = 0.06 + 0.05 * np.where(np.isfinite(mg), mg - floor, 0.0)
        else:
            size = np.full(lo.size, 0.09)
    else:
        size = np.full(lo.size, 0.09)
    # magnitude key: whole magnitudes inside the data range (at most 3)
    mag_key: List[Tuple[float, float]] = []
    if mags is not None and np.isfinite(np.asarray(mags, float)).any():
        mg_ = np.asarray(mags, float)
        lo_m, hi_m = float(np.nanmin(mg_)), float(np.nanmax(mg_))
        ks = list(range(int(math.ceil(lo_m)), int(math.floor(hi_m)) + 1)) or [round(lo_m, 1)]
        if len(ks) > 3:
            ks = [ks[0], ks[len(ks) // 2], ks[-1]]
        mag_key = [(float(k), 0.06 + 0.05 * (float(k) - lo_m)) for k in ks]
    st_list = [s for s in (stations or []) if s.get("lat") is not None]
    region = region_from_points(list(lo) + [s["lon"] for s in st_list],
                                list(la) + [s["lat"] for s in st_list],
                                pad_frac=0.12, aspect=1.3)
    with _LOCK:
        pygmt = _pygmt()
        fig = pygmt.Figure()
        with pygmt.config():
            _config(pygmt)
            proj = _projection_for(region, width_cm)
            _basemap(fig, region, proj, title=title, relief=relief,
                     avoid=(np.asarray(list(lo) + [s["lon"] for s in st_list], float),
                            np.asarray(list(la) + [s["lat"] for s in st_list], float)))
            zmax = float(np.nanmax(dp)) if dp.size else 10.0
            zmax = max(zmax, 1.0)
            pygmt.makecpt(cmap="turbo", series=[0.0, zmax * 1.02], reverse=False)
            order = np.argsort(-size)       # big first so small ones stay visible
            fig.plot(x=lo[order], y=la[order], size=size[order], fill=dp[order],
                     cmap=True, style="cc", pen="0.2p,black")
            fig.colorbar(frame=["af", "x+lDepth (km)"],
                         position="JMR+o0.4c/0c+w60%/0.3c")
            if st_list:
                fig.plot(x=[s["lon"] for s in st_list], y=[s["lat"] for s in st_list],
                         style=f"t{SYM['station']}c", fill=COL["station"],
                         pen=SYM["station_pen"])
            _scalebar(fig, region)
            all_lo = list(lo) + ([s["lon"] for s in st_list] if st_list else [])
            all_la = list(la) + ([s["lat"] for s in st_list] if st_list else [])
            inset_c = _inset_corner(region, width_cm, all_lo, all_la,
                                    corners=("TR", "TL", "BL"))
            entries = [("c", sz, "#bdbdbd", "0.2p,black", f"M {m:g}") for m, sz in mag_key]
            if st_list:
                entries.append(("t", SYM["station"], COL["station"], SYM["station_pen"],
                                "station"))
            if entries:
                free = tuple(c for c in ("TL", "BL", "TR") if c != inset_c)
                leg_c = _inset_corner(region, width_cm, all_lo, all_la, inset_w=3.0,
                                      inset_h=0.45 * len(entries) + 0.3, corners=free)
                _legend_entries(fig, entries, f"j{leg_c}+o0.2c")
            _locator_inset(fig, region, None, position=f"j{inset_c}+o0.15c/0.15c")
        return _render(fig, fmt, dpi)


# ============================================================================
#  3. Data processing: FDSN station search result
# ============================================================================
def fdsn_station_map(event: Dict[str, Any], groups: Sequence[Tuple[str, str, List[Tuple[float, float]]]],
                     relief: bool = False, width_cm: float = 18.0,
                     fmt: str = "png", dpi: int = 200) -> bytes:
    """Stations returned by an FDSN search, coloured by selection group.

    ``groups``: (label, colour, [(lon, lat), ...]).  Beyond 25 degrees the map
    switches to an azimuthal-equidistant projection centred on the event, so
    distance from the event reads directly.
    """
    elon, elat = float(event["lon"]), float(event["lat"])
    pts = [p for _l, _c, ps in groups for p in ps]
    far = max((_gc_km(elat, elon, p[1], p[0]) / 111.19 for p in pts), default=1.0)
    with _LOCK:
        pygmt = _pygmt()
        fig = pygmt.Figure()
        with pygmt.config():
            _config(pygmt)
            if far > 25:
                horizon = min(180.0, max(30.0, 10.0 * math.ceil(far * 1.1 / 10.0)))
                region = "g"
                proj = f"E{elon:.3f}/{elat:.3f}/{horizon:.0f}/{width_cm * 0.75:.1f}c"
                fig.coast(region=region, projection=proj, land=COL["land"],
                          water=COL["water"], shorelines=COL["coast"],
                          resolution="l", area_thresh=1000, frame="g30")
                for r in (30, 60, 90, 120, 150):
                    if r < horizon:
                        x, y = small_circle(elat, elon, r * 111.19, 361)
                        fig.plot(x=x, y=y, pen="0.3p,#000000@60,4_2")
                region_for_scale = None
            else:
                region = region_from_points([p[0] for p in pts] + [elon],
                                            [p[1] for p in pts] + [elat],
                                            pad_frac=0.08, min_pad_deg=0.8, aspect=2.0)
                proj = f"M{width_cm}c"
                _basemap(fig, region, proj, relief=relief)
                region_for_scale = region
            legend = []
            for label, colour, ps in groups:
                if not ps:
                    continue
                fig.plot(x=[p[0] for p in ps], y=[p[1] for p in ps],
                         style=f"t{SYM['station']}c", fill=colour, pen=SYM["station_pen"])
                legend.append(("t", SYM["station"], colour, SYM["station_pen"],
                               f"{label} ({len(ps)})"))
            fig.plot(x=[elon], y=[elat], style=f"a{SYM['event']}c", fill=COL["event"],
                     pen=SYM["event_pen"])
            legend.append(("a", SYM["event"], COL["event"], SYM["event_pen"], "event"))
            if region_for_scale:
                _scalebar(fig, region_for_scale)
                allx = [p[0] for p in pts] + [elon]
                ally = [p[1] for p in pts] + [elat]
                inset_c = _inset_corner(region_for_scale, width_cm, allx, ally,
                                        corners=("TR", "TL", "BL"))
                free = tuple(c for c in ("BL", "TL", "TR") if c != inset_c)
                leg_c = _inset_corner(region_for_scale, width_cm, allx, ally, inset_w=3.6,
                                      inset_h=0.45 * len(legend) + 0.3, corners=free)
                _locator_inset(fig, region_for_scale, (elon, elat),
                               position=f"j{inset_c}+o0.15c/0.15c")
                _legend_entries(fig, legend, f"j{leg_c}+o0.2c")
            else:
                _legend_entries(fig, legend, "jBL+o0.2c")
        return _render(fig, fmt, dpi)


# ============================================================================
#  4. Receiver functions
# ============================================================================
def rf_coverage_map(slat: float, slon: float, code: str,
                    events: Sequence[Dict[str, Any]], width_cm: float = 12.0,
                    fmt: str = "png", dpi: int = 200) -> bytes:
    """Teleseismic event distribution around one station, azimuthal
    equidistant and centred on it, with rings at 30 and 90 degrees."""
    with _LOCK:
        pygmt = _pygmt()
        fig = pygmt.Figure()
        with pygmt.config():
            _config(pygmt)
            proj = f"E{slon:.3f}/{slat:.3f}/180/{width_cm}c"
            fig.coast(region="g", projection=proj, land="#c8c8c8", water="#dbe9f6",
                      shorelines="0.2p,#888888", resolution="c", area_thresh=5000,
                      frame=[f"wsen+tEvents around {code}"])
            for r in (30, 90):
                x, y = small_circle(slat, slon, r * 111.19, 361)
                fig.plot(x=x, y=y, pen="0.6p,#333333,4_2")
            inc = [e for e in events if e.get("include", True) and e.get("lat") is not None]
            exc = [e for e in events if not e.get("include", True) and e.get("lat") is not None]
            for e in inc:
                fig.plot(x=[slon, e["lon"]], y=[slat, e["lat"]], pen="0.25p,#808080@70")
            if exc:
                fig.plot(x=[e["lon"] for e in exc], y=[e["lat"] for e in exc],
                         style="c0.10c", fill="#9e9e9e@40", pen="0.2p,#555555",
                         label="excluded")
            if inc:
                mags = np.array([float(e.get("mag") or 5.5) for e in inc])
                pygmt.makecpt(cmap="hot", series=[5.5, 8.0], reverse=True)
                fig.plot(x=[e["lon"] for e in inc], y=[e["lat"] for e in inc],
                         size=0.10 + 0.07 * (mags - mags.min() + 0.5), fill=mags,
                         cmap=True, style="cc", pen="0.25p,black")
                fig.colorbar(frame=["a0.5", "x+lM"], position="JMR+o0.3c/0c+w45%/0.25c")
            fig.plot(x=[slon], y=[slat], style="a0.30c", fill="#c62828",
                     pen="0.35p,white", label=code)
            _legend(fig, "jBL+o0.1c")
        return _render(fig, fmt, dpi)


def rf_stations_map(stations: Sequence[Dict[str, Any]], chosen: Optional[str] = None,
                    width_cm: float = 14.0, relief: bool = False,
                    fmt: str = "png", dpi: int = 200) -> bytes:
    """Stations matched by a query (dicts with net, sta, lat, lon); the chosen
    one (``NET.STA``) is starred."""
    lons = [x["lon"] for x in stations]
    lats = [x["lat"] for x in stations]
    region = region_from_points(lons, lats, pad_frac=0.4, min_pad_deg=2.0, aspect=1.6)
    with _LOCK:
        pygmt = _pygmt()
        fig = pygmt.Figure()
        with pygmt.config():
            _config(pygmt)
            proj = _projection_for(region, width_cm)
            _basemap(fig, region, proj, relief=relief)
            fig.plot(x=lons, y=lats, style="i0.20c", fill="#1565c0",
                     pen="0.3p,white", label="stations")
            if len(stations) <= 60:
                _label(fig, lons, lats, [x["sta"] for x in stations])
            codes = [f"{x['net']}.{x['sta']}" for x in stations]
            if chosen in codes:
                x = stations[codes.index(chosen)]
                fig.plot(x=[x["lon"]], y=[x["lat"]], style="a0.30c", fill="#ef6c00",
                         pen="0.35p,black", label=chosen)
            _scalebar(fig, region)
            _legend(fig)
        return _render(fig, fmt, dpi)


def rf_ccp_profile_map(stations: Sequence[Dict[str, Any]],
                       swath: Tuple[Sequence[float], Sequence[float]],
                       line: Tuple[Sequence[float], Sequence[float]],
                       ends: Tuple[float, float, float, float],
                       pierce_in: Tuple[Sequence[float], Sequence[float]],
                       pierce_out: Tuple[Sequence[float], Sequence[float]],
                       pp_depth: float, width_cm: float = 15.0, relief: bool = False,
                       fmt: str = "png", dpi: int = 200) -> bytes:
    """CCP profile A-B, its swath and the piercing points at one depth."""
    a_lat, a_lon, b_lat, b_lon = ends
    lons = list(pierce_in[1]) + list(pierce_out[1]) + [a_lon, b_lon] + [s["lon"] for s in stations]
    lats = list(pierce_in[0]) + list(pierce_out[0]) + [a_lat, b_lat] + [s["lat"] for s in stations]
    region = region_from_points(lons, lats, pad_frac=0.1, min_pad_deg=0.5, aspect=1.4)
    with _LOCK:
        pygmt = _pygmt()
        fig = pygmt.Figure()
        with pygmt.config():
            _config(pygmt)
            proj = _projection_for(region, width_cm)
            _basemap(fig, region, proj, relief=relief)
            sl, so = swath
            fig.plot(x=list(so) + [so[0]], y=list(sl) + [sl[0]], fill="#4682b4@80",
                     pen="0.5p,#4682b4", close=True)
            if len(pierce_out[0]):
                fig.plot(x=pierce_out[1], y=pierce_out[0], style="c0.07c",
                         fill="#9e9e9e@30", label="piercing points (outside swath)")
            if len(pierce_in[0]):
                fig.plot(x=pierce_in[1], y=pierce_in[0], style="c0.07c",
                         fill="#1565c0@20", label=f"piercing points at {pp_depth:g} km")
            fig.plot(x=line[1], y=line[0], pen="1.6p,#c62828", label="profile")
            fig.text(x=[a_lon, b_lon], y=[a_lat, b_lat], text=["A", "B"],
                     font="12p,Helvetica-Bold,#c62828", offset="0.25c/0.25c",
                     fill="white@30")
            fig.plot(x=[s["lon"] for s in stations], y=[s["lat"] for s in stations],
                     style="i0.20c", fill="#222222", pen="0.3p,white", label="stations")
            if len(stations) <= 60:
                _label(fig, [s["lon"] for s in stations], [s["lat"] for s in stations],
                       [str(s["code"]).split(".")[-1] for s in stations])
            _scalebar(fig, region)
            _legend(fig)
        return _render(fig, fmt, dpi)


def rf_station_event_global_map(stations: Sequence[Dict[str, Any]],
                                events: Sequence[Dict[str, Any]],
                                width_cm: float = 18.0,
                                fmt: str = "png", dpi: int = 200) -> bytes:
    """Global distribution of teleseismic events and the stations (Robinson)."""
    with _LOCK:
        pygmt = _pygmt()
        fig = pygmt.Figure()
        with pygmt.config():
            _config(pygmt)
            st_lon = [float(s["longitude"]) for s in stations if s.get("longitude") is not None]
            lon0 = float(np.mean(st_lon)) if st_lon else 0.0
            fig.coast(region="d", projection=f"N{lon0:.1f}/{width_cm}c",
                      land="#e6e3da", water="#eef4fa", shorelines="0.2p,#777777",
                      resolution="c", area_thresh=5000,
                      frame=["g60", "wsen+tStation and event distribution"])
            ev = [e for e in events if e.get("longitude") is not None and e.get("latitude") is not None]
            if ev:
                mags = np.array([float(e.get("magnitude") or 5.5) for e in ev])
                fig.plot(x=[float(e["longitude"]) for e in ev],
                         y=[float(e["latitude"]) for e in ev],
                         size=0.08 + 0.06 * np.maximum(mags - 5.0, 0.0), style="cc",
                         fill="#ef6c00@25", pen="0.2p,white", label=f"{len(ev)} events+S0.2c")
            st_lat = [float(s["latitude"]) for s in stations if s.get("latitude") is not None]
            if st_lon:
                fig.plot(x=st_lon, y=st_lat, style="t0.20c", fill="#1f4e79",
                         pen="0.3p,black", label=f"{len(st_lon)} stations")
            _legend(fig, "jBL+o0.2c")
        return _render(fig, fmt, dpi)


def rf_ccp_depth_map(longitude, latitude, depths, depth_window: Tuple[float, float],
                     width_cm: float = 14.0, fmt: str = "png", dpi: int = 200) -> bytes:
    """Depth of the strongest positive conversion in a window, on a map."""
    import xarray as xr
    lon = np.asarray(longitude, float)
    lat = np.asarray(latitude, float)
    z = np.asarray(depths, float)
    if lon.ndim == 2:
        lon = lon[0, :]
    if lat.ndim == 2:
        lat = lat[:, 0]
    if z.shape != (lat.size, lon.size) and z.shape == (lon.size, lat.size):
        z = z.T
    grid = xr.DataArray(z, coords={"lat": lat, "lon": lon}, dims=("lat", "lon"))
    region = [float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())]
    with _LOCK:
        pygmt = _pygmt()
        fig = pygmt.Figure()
        with pygmt.config():
            _config(pygmt)
            proj = f"M{width_cm}c"
            fig.basemap(region=region, projection=proj,
                        frame=["af", f"WSne+tDepth of strongest conversion, "
                                     f"{depth_window[0]:.0f}-{depth_window[1]:.0f} km"])
            finite = z[np.isfinite(z)]
            lo_z, hi_z = (float(finite.min()), float(finite.max())) if finite.size else depth_window
            if hi_z <= lo_z:
                hi_z = lo_z + 1.0
            pygmt.makecpt(cmap="viridis", series=[lo_z, hi_z], reverse=True)
            fig.grdimage(grid=grid, cmap=True, nan_transparent=True)
            fig.coast(shorelines="0.5p,black", borders=["1/0.4p,#555555,-"],
                      resolution=_coast_resolution(region))
            fig.colorbar(frame=["af", "x+lconversion depth (km)"],
                         position="JMR+o0.4c/0c+w80%/0.3c")
        return _render(fig, fmt, dpi)


# ============================================================================
#  5. Generic station map (utils.mapping.StationsMap)
# ============================================================================
def simple_station_map(names: Sequence[str], lats: Sequence[float], lons: Sequence[float],
                       event: Optional[Tuple[float, float]] = None,
                       relief: bool = True, width_cm: float = 16.0,
                       fmt: str = "png", dpi: int = 200) -> bytes:
    stations = [dict(code=n, lat=float(a), lon=float(o), used=True)
                for n, a, o in zip(names, lats, lons)]
    ev = dict(lat=event[0], lon=event[1]) if event else None
    return station_event_map(stations, ev, show_rings=bool(ev), relief=relief,
                             width_cm=width_cm, fmt=fmt, dpi=dpi)
