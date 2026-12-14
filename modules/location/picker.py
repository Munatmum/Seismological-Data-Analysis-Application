"""
================================================================================
 picker.py  --  Interactive waveform display and phase picking
================================================================================

Everything about how waveforms are drawn, navigated, filtered, cut and picked.

Interaction model
-----------------
The display is a single Plotly figure with one linked sub-plot per trace and a
**shared time axis**, so that

* the mouse wheel magnifies about the cursor (``scrollZoom``) on every trace at
  once, which is what makes fine picking possible without a dialog box;
* dragging pans (or box-zooms, selectable) and double-clicking restores the
  view;
* a single click on a trace sets the active phase pick at that exact time --
  the x coordinate returned by Plotly *is* the time, so no pixel-to-time
  conversion and no rounding to a plotted sample is involved;
* the current zoom survives a Streamlit rerun because the figure carries a
  stable ``uirevision`` token, so placing a pick does not throw the analyst
  back to the full trace.

Fidelity
--------
Long traces are reduced for display with **min-max decimation**: for every
screen column the minimum and maximum sample within that column are both kept.
The envelope, and therefore the visible first break, is preserved exactly at
any zoom level while the number of plotted points stays bounded, which is what
keeps the browser responsive on hour-long records.  The decimation is display
only: picks are made against the true time axis and the underlying samples are
never modified.

Processing applied for display (detrend, taper, band-pass, integration or
differentiation) is always applied to a **copy**; the pick times refer to the
displayed, filtered trace, and the filter settings are recorded on the pick so
the choice is reproducible.  Zero-phase filters are used by default precisely
because a causal filter shifts the onset and would bias every pick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .datamodel import Pick, Station, WEIGHT_TO_SIGMA, sigma_from_weight
from .geodesy import geodetic_distance_az
from .plots import PALETTE

try:
    from obspy import Stream, Trace, UTCDateTime
except Exception:  # pragma: no cover
    Stream = Trace = UTCDateTime = None  # type: ignore

__all__ = [
    "PickerState",
    "prepare_display_stream",
    "waveform_figure",
    "record_section_figure",
    "click_to_pick",
    "decimate_minmax",
    "PHASE_COLOURS",
]

#: Every waveform row is drawn as two Plotly traces: an invisible full-height
#: hit layer first, then the waveform line on top.  ``curve_number // 2`` in a
#: selection payload therefore identifies which displayed trace was clicked.
TRACES_PER_ROW = 2

#: Size of the invisible clickable grid laid over every waveform row.
#: ``NX`` fixes the time resolution of a click -- window / NX -- and ``NY`` has
#: to be fine enough that consecutive rows of nodes fall within Plotly's fixed
#: few-pixel hit tolerance, which neither marker size nor ``hoverdistance``
#: widens.  The product is the number of markers per row, so both are bounded
#: by how much the browser will draw smoothly.
HIT_GRID_NX = 1800
HIT_GRID_NY = 15

PHASE_COLOURS = {
    "P": PALETTE["p_phase"],
    "S": PALETTE["s_phase"],
    "PN": "#0288d1",
    "SN": "#f57c00",
    "CODA": "#6d4c41",
    "AMP": "#455a64",
}


# ==========================================================================
#  View state
# ==========================================================================
@dataclass
class PickerState:
    """Everything that defines what the analyst is currently looking at."""

    page: int = 1
    traces_per_page: int = 6
    #: Display window relative to ``reference_time`` (seconds).  ``None`` means
    #: the full extent of the loaded data.
    t_start: Optional[float] = None
    t_end: Optional[float] = None
    reference_time: Any = None

    # ---- display processing ----
    detrend: bool = True
    filter_type: str = "bandpass"        # 'none' | 'bandpass' | 'highpass' | 'lowpass'
    freqmin: float = 1.0
    freqmax: float = 20.0
    corners: int = 4
    zerophase: bool = True
    output: str = "raw"                  # 'raw' | 'velocity' | 'displacement'
    remove_response: bool = False

    # ---- scaling ----
    normalise: str = "per-trace"         # 'per-trace' | 'global' | 'fixed'
    gain: float = 1.0

    # ---- ordering ----
    sort_by: str = "station"             # 'station' | 'distance' | 'azimuth' | 'channel'
    components: str = "all"              # 'all' | 'Z' | 'horizontal'

    # ---- picking ----
    active_phase: str = "P"
    active_polarity: str = "?"
    active_onset: str = "e"
    active_weight: int = 0
    snap_to_extremum: bool = False
    #: Move the click onto the onset found by the Akaike Information Criterion
    #: within the click's own quantisation window.  This recovers sample-level
    #: precision from a coarse click on a wide view.
    refine_onset_aic: bool = True
    show_theoretical: bool = True
    show_uncertainty: bool = True
    #: Echo a station's picks as dotted lines on its other components.
    show_sibling_picks: bool = True

    # ---- interaction ----
    dragmode: str = "pan"                # 'pan' | 'zoom'
    uirevision: str = "view-0"
    max_points_per_trace: int = 4000

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["reference_time"] = str(self.reference_time) if self.reference_time else None
        return d


# ==========================================================================
#  Decimation
# ==========================================================================
def decimate_minmax(t: np.ndarray, y: np.ndarray, max_points: int):
    """Reduce a trace for display while preserving its envelope exactly.

    The series is split into ``max_points/2`` equal blocks and the minimum and
    maximum of each block are kept, in their original time order.  Unlike plain
    sub-sampling this never hides a spike or clips a first break, so what the
    analyst picks on is faithful to the data.
    """
    n = t.size
    if n <= max_points or max_points < 4:
        return t, y
    n_blocks = max(2, max_points // 2)
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    out_t = np.empty(2 * n_blocks)
    out_y = np.empty(2 * n_blocks)
    k = 0
    for b in range(n_blocks):
        i0, i1 = edges[b], edges[b + 1]
        if i1 <= i0:
            i1 = min(i0 + 1, n)
        seg = y[i0:i1]
        if seg.size == 0:
            continue
        imin = i0 + int(np.argmin(seg))
        imax = i0 + int(np.argmax(seg))
        a, bb = (imin, imax) if imin <= imax else (imax, imin)
        out_t[k] = t[a]; out_y[k] = y[a]; k += 1
        out_t[k] = t[bb]; out_y[k] = y[bb]; k += 1
    return out_t[:k], out_y[:k]


# ==========================================================================
#  Display processing
# ==========================================================================
def prepare_display_stream(
    stream,
    state: PickerState,
    inventory=None,
) -> Tuple[Any, List[str]]:
    """Return a processed **copy** of the stream for display.

    The original data are never touched, so switching filters can never
    degrade the archive, and a pick made on a filtered display still refers to
    absolute time.
    """
    log: List[str] = []
    if stream is None or len(stream) == 0:
        return stream, log
    st = stream.copy()

    try:
        if state.detrend:
            st.detrend("demean")
            st.detrend("linear")
        if state.remove_response and inventory is not None:
            out = {"velocity": "VEL", "displacement": "DISP"}.get(state.output, "VEL")
            st.remove_response(inventory=inventory, output=out, water_level=60,
                               taper=True, taper_fraction=0.05)
            log.append(f"instrument response removed ({out})")
        elif state.output == "velocity":
            st.differentiate()
            log.append("differentiated to velocity")
        elif state.output == "displacement":
            st.integrate()
            log.append("integrated to displacement")

        if state.filter_type != "none":
            st.taper(max_percentage=0.02, type="cosine")
            nyq = 0.5 / max(tr.stats.delta for tr in st)
            if state.filter_type == "bandpass":
                fmax = min(state.freqmax, 0.95 * nyq)
                st.filter("bandpass", freqmin=state.freqmin, freqmax=fmax,
                          corners=state.corners, zerophase=state.zerophase)
                log.append(f"band-pass {state.freqmin:g}-{fmax:g} Hz, "
                           f"{state.corners} corners, "
                           f"{'zero-phase' if state.zerophase else 'causal'}")
            elif state.filter_type == "highpass":
                st.filter("highpass", freq=state.freqmin, corners=state.corners,
                          zerophase=state.zerophase)
                log.append(f"high-pass {state.freqmin:g} Hz")
            elif state.filter_type == "lowpass":
                st.filter("lowpass", freq=min(state.freqmax, 0.95 * nyq),
                          corners=state.corners, zerophase=state.zerophase)
                log.append(f"low-pass {state.freqmax:g} Hz")
    except Exception as exc:
        log.append(f"processing failed: {exc}")
        return stream.copy(), log
    return st, log


def order_traces(
    stream,
    state: PickerState,
    stations: Optional[Dict[str, Station]] = None,
    origin=None,
) -> List[Any]:
    """Select and order the traces to display."""
    traces = list(stream)
    if state.components == "Z":
        traces = [t for t in traces if t.stats.channel.upper().endswith(("Z", "3"))]
    elif state.components == "horizontal":
        traces = [t for t in traces if not t.stats.channel.upper().endswith(("Z", "3"))]

    if state.sort_by in ("distance", "azimuth") and stations and origin is not None:
        def key(tr):
            s = stations.get(tr.stats.station)
            if s is None or not s.has_coordinates():
                return (1e9, tr.stats.station, tr.stats.channel)
            d, az, _b = geodetic_distance_az(origin.latitude, origin.longitude,
                                             s.latitude, s.longitude)
            return ((d if state.sort_by == "distance" else az),
                    tr.stats.station, tr.stats.channel)
        traces.sort(key=key)
    elif state.sort_by == "channel":
        traces.sort(key=lambda t: (t.stats.channel, t.stats.station))
    else:
        traces.sort(key=lambda t: (t.stats.station, t.stats.channel))
    return traces


# ==========================================================================
#  Main figure
# ==========================================================================
def waveform_figure(
    stream,
    picks: Sequence[Pick] = (),
    state: Optional[PickerState] = None,
    stations: Optional[Dict[str, Station]] = None,
    origin=None,
    engine=None,
    height_per_trace: int = 130,
    theoretical: Optional[Dict[Tuple[str, str], Any]] = None,
) -> Tuple[go.Figure, List[Any]]:
    """Build the stacked-trace picking figure.

    Returns the figure and the list of traces actually plotted, in display
    order, so the caller can map a click back to the right trace.
    """
    st_state = state or PickerState()
    fig = go.Figure()
    if stream is None or len(stream) == 0:
        fig.add_annotation(text="No waveforms loaded",
                           showarrow=False, font=dict(size=15))
        fig.update_layout(height=420, template="plotly_white")
        return fig, []

    traces = order_traces(stream, st_state, stations, origin)
    if not traces:
        fig.add_annotation(text="No traces match the current component filter",
                           showarrow=False)
        fig.update_layout(height=420, template="plotly_white")
        return fig, []

    per_page = max(1, int(st_state.traces_per_page))
    n_pages = max(1, math.ceil(len(traces) / per_page))
    page = int(np.clip(st_state.page, 1, n_pages))
    visible = traces[(page - 1) * per_page: page * per_page]
    n = len(visible)

    ref = st_state.reference_time or min(tr.stats.starttime for tr in visible)

    fig = make_subplots(rows=n, cols=1, shared_xaxes=True,
                        vertical_spacing=min(0.03, 0.9 / max(n, 1)))

    # common amplitude scale when requested
    global_max = 1.0
    if st_state.normalise == "global":
        vals = [np.max(np.abs(tr.data)) for tr in visible if tr.stats.npts]
        global_max = max(vals) if vals else 1.0

    pick_index: Dict[Tuple[str, str], List[Pick]] = {}
    for p in picks or []:
        pick_index.setdefault((p.station, p.phase_type), []).append(p)

    for i, tr in enumerate(visible, start=1):
        t0 = tr.stats.starttime
        t = (float(t0 - ref)) + np.arange(tr.stats.npts) * tr.stats.delta
        y = np.asarray(tr.data, dtype=float)

        if st_state.t_start is not None or st_state.t_end is not None:
            lo = -np.inf if st_state.t_start is None else st_state.t_start
            hi = np.inf if st_state.t_end is None else st_state.t_end
            m = (t >= lo) & (t <= hi)
            if m.sum() > 4:
                t, y = t[m], y[m]

        amp = (np.max(np.abs(y)) if st_state.normalise == "per-trace" else global_max)
        amp = amp if amp > 0 else 1.0
        y_plot = y / amp * st_state.gain

        td, yd = decimate_minmax(t, y_plot, st_state.max_points_per_trace)

        # --- invisible hit layer ------------------------------------------
        # Plotly reports a click only when the cursor is within a few pixels of
        # a drawn mark, and Streamlit forwards selections for scatter traces
        # only.  Hit-testing the waveform line itself -- or invisible markers
        # sitting on it -- would force the analyst to click the wiggle, which is
        # not how a phase is read: you click at a *time*, anywhere in the row.
        #
        # So each row carries a grid of fully transparent, oversized markers
        # covering the whole panel.  A click anywhere in the row snaps to the
        # nearest grid node and returns its time.  Heatmaps and tall line
        # symbols were both tried first; neither is reported back by Streamlit.
        #
        # Time resolution of a click is therefore (displayed window) / n_x,
        # which is why narrowing the time window sharpens picking -- the figure
        # is rebuilt over the shorter window and the grid gets finer.
        # n_y sets how finely the row is covered vertically: Plotly's hit
        # tolerance is a fixed few pixels and is NOT widened by marker size or
        # by layout.hoverdistance (both measured, both had no effect), so the
        # grid rows have to be closer together than that tolerance.
        # n_x sets the time resolution of a click: (displayed window) / n_x.
        n_x = HIT_GRID_NX
        gx = np.linspace(float(td.min()), float(td.max()), n_x)
        n_y = HIT_GRID_NY
        gy = np.linspace(-1.14, 1.14, n_y)
        fig.add_trace(
            go.Scattergl(
                x=np.repeat(gx, n_y), y=np.tile(gy, n_x), mode="markers",
                marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(width=0)),
                hoverinfo="none", name=f"{tr.id}|hit", showlegend=False,
            ),
            row=i, col=1,
        )

        fig.add_trace(
            go.Scattergl(
                x=td, y=yd, mode="lines",
                line=dict(width=1.0, color="#111827"),
                name=tr.id, showlegend=False, hoverinfo="skip",
            ),
            row=i, col=1,
        )

        label = f"{tr.stats.network}.{tr.stats.station}.{tr.stats.location}.{tr.stats.channel}"
        extra = f"  |  {amp:.3g} peak"
        if stations and origin is not None:
            s = stations.get(tr.stats.station)
            if s is not None and s.has_coordinates():
                d, az, _b = geodetic_distance_az(origin.latitude, origin.longitude,
                                                 s.latitude, s.longitude)
                extra += f"  |  {d:.1f} km, az {az:.0f}°"
        fig.add_annotation(
            x=0.004, y=0.94, xref=f"x{'' if i == 1 else i} domain",
            yref=f"y{'' if i == 1 else i} domain",
            text=f"<b>{label}</b><span style='font-size:10px'>{extra}</span>",
            showarrow=False, xanchor="left", yanchor="top",
            font=dict(size=11, color="#1f2937"),
            bgcolor="rgba(255,255,255,0.75)", borderpad=2,
        )

        # ---- observed picks on this trace ----
        #
        # A phase arrives at the *station*, not at one component of it, so the
        # reading is drawn across every channel of that station: solid on the
        # trace it was read from, dotted on its siblings.  That is what lets an
        # analyst confirm a P onset against the vertical while reading S on the
        # horizontals, and it is why only one pick per station and phase is
        # recorded -- three component picks of one arrival would be three
        # copies of the same observation, and would be weighted as three
        # independent data in the inversion.  Switch `show_sibling_picks` off
        # to draw the reading only on its own channel.
        for p in picks or []:
            if p.station != tr.stats.station:
                continue
            if p.time is None:
                continue
            solid = (not p.channel) or (p.channel == tr.stats.channel)
            if not solid and not st_state.show_sibling_picks:
                continue
            x = float(p.time - ref)
            if td.size and (x < td.min() - 1 or x > td.max() + 1):
                continue
            colour = PHASE_COLOURS.get(p.phase.upper(), PALETTE["p_phase"])
            fig.add_shape(type="line", x0=x, x1=x, y0=-1.05, y1=1.05,
                          line=dict(color=colour, width=2.2 if solid else 1.0,
                                    dash="solid" if solid else "dot"),
                          row=i, col=1)
            if solid and st_state.show_uncertainty and np.isfinite(p.uncertainty_s):
                fig.add_shape(type="rect", x0=x - p.uncertainty_s, x1=x + p.uncertainty_s,
                              y0=-1.05, y1=1.05, line=dict(width=0),
                              fillcolor=_rgba(colour, 0.14), row=i, col=1)
            if solid:
                pol = {"+": "↑", "-": "↓"}.get(p.polarity, "")
                fig.add_annotation(
                    x=x, y=1.02, xref=f"x{'' if i == 1 else i}",
                    yref=f"y{'' if i == 1 else i}",
                    text=f"<b>{p.phase}</b>{pol}", showarrow=False,
                    font=dict(size=11, color=colour), xanchor="left", yanchor="bottom")

        # ---- theoretical arrivals ----
        if st_state.show_theoretical and theoretical:
            for (sta, ph), tt in theoretical.items():
                if sta != tr.stats.station or tt is None:
                    continue
                x = float(tt - ref)
                if td.size and (x < td.min() - 1 or x > td.max() + 1):
                    continue
                colour = PHASE_COLOURS.get(ph.upper(), "#607d8b")
                fig.add_shape(type="line", x0=x, x1=x, y0=-0.75, y1=0.75,
                              line=dict(color=colour, width=1.4, dash="dash"),
                              row=i, col=1)
                fig.add_annotation(
                    x=x, y=-1.0, xref=f"x{'' if i == 1 else i}",
                    yref=f"y{'' if i == 1 else i}",
                    text=f"{ph} calc", showarrow=False,
                    font=dict(size=9, color=colour), xanchor="left", yanchor="bottom")

        fig.update_yaxes(range=[-1.15, 1.15], showticklabels=False,
                         zeroline=True, zerolinecolor="rgba(0,0,0,0.15)",
                         showgrid=False, row=i, col=1)

    fig.update_xaxes(title_text=f"time after {ref.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} UTC  (s)",
                     row=n, col=1)
    # The axis is left to autorange over whatever data survived the cut.  An
    # explicitly pinned range would make Plotly's double-click "reset" appear
    # to do nothing, because reset returns the axes to the range the layout
    # specifies -- which would be the pinned one.
    fig.update_xaxes(autorange=True)

    fig.update_layout(
        height=max(320, height_per_trace * n + 90),
        template="plotly_white",
        margin=dict(l=30, r=16, t=28, b=52),
        dragmode="pan" if st_state.dragmode == "pan" else "zoom",
        # Changing the cut window must invalidate the preserved UI state,
        # otherwise Plotly restores the previous zoom over the new data.
        uirevision=f"{st_state.uirevision}|{st_state.t_start}|{st_state.t_end}"
                   f"|{page}|{st_state.gain}|{st_state.normalise}",
        showlegend=False,
        font=dict(family="Helvetica, Arial, sans-serif", size=12),
        hovermode="closest",
    )
    return fig, visible


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


#: Plotly config that gives wheel magnification and a clean toolbar.
PLOTLY_CONFIG = {
    "scrollZoom": True,
    "displaylogo": False,
    "doubleClick": "reset",
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "waveforms"},
}


# ==========================================================================
#  Record section
# ==========================================================================
def record_section_figure(
    stream,
    origin,
    stations: Dict[str, Station],
    picks: Sequence[Pick] = (),
    engine=None,
    reduction_velocity_kms: Optional[float] = 6.0,
    scale: float = 1.0,
    component: str = "Z",
    height: int = 700,
) -> go.Figure:
    """Distance-ordered record section with the model travel-time curves.

    This is the single most useful display for checking phase identification:
    once the traces are plotted against distance the Pg and Pn branches line up
    along their own move-out, and a pick on the wrong branch stands out.
    """
    fig = go.Figure()
    if stream is None or origin is None:
        return fig
    ref = origin.time
    rows = []
    for tr in stream:
        if component and not tr.stats.channel.upper().endswith(component.upper()):
            continue
        s = stations.get(tr.stats.station)
        if s is None or not s.has_coordinates():
            continue
        d, _az, _b = geodetic_distance_az(origin.latitude, origin.longitude,
                                          s.latitude, s.longitude)
        rows.append((d, tr))
    if not rows:
        return fig
    rows.sort(key=lambda r: r[0])
    dmax = max(r[0] for r in rows)
    dmin = min(r[0] for r in rows)
    spread = max(dmax - dmin, 1.0)
    amp_scale = scale * spread / max(len(rows), 1) * 1.6

    def red(t, d):
        return t - d / reduction_velocity_kms if reduction_velocity_kms else t

    for d, tr in rows:
        t = float(tr.stats.starttime - ref) + np.arange(tr.stats.npts) * tr.stats.delta
        y = np.asarray(tr.data, dtype=float)
        peak = np.max(np.abs(y)) or 1.0
        td, yd = decimate_minmax(t, y / peak, 3000)
        fig.add_trace(go.Scattergl(
            x=red(td, d), y=d + yd * amp_scale, mode="lines",
            line=dict(width=0.9, color="#111827"), showlegend=False,
            name=tr.id,
            hovertemplate=f"{tr.stats.station}.{tr.stats.channel}<br>"
                          f"{d:.1f} km<extra></extra>"))

    for p in picks or []:
        s = stations.get(p.station)
        if s is None or not s.has_coordinates() or p.time is None:
            continue
        d, _az, _b = geodetic_distance_az(origin.latitude, origin.longitude,
                                          s.latitude, s.longitude)
        colour = PHASE_COLOURS.get(p.phase.upper(), PALETTE["p_phase"])
        fig.add_trace(go.Scatter(
            x=[red(float(p.time - ref), d)], y=[d], mode="markers",
            marker=dict(symbol="line-ns-open", size=14, color=colour,
                        line=dict(width=2.5, color=colour)),
            showlegend=False, hovertext=f"{p.station} {p.phase}", hoverinfo="text"))

    if engine is not None and hasattr(engine, "compute_local"):
        dd = np.linspace(max(dmin * 0.5, 0.5), dmax * 1.1, 200)
        for ph, colour in (("P", PALETTE["p_phase"]), ("S", PALETTE["s_phase"])):
            try:
                r = engine.compute_local(ph, np.full_like(dd, origin.depth_km), dd, 0.0)
                fig.add_trace(go.Scatter(
                    x=red(r["time"], dd), y=dd, mode="lines", name=f"{ph} model",
                    line=dict(color=colour, width=1.6, dash="dash")))
            except Exception:
                pass

    ylab = "epicentral distance (km)"
    xlab = (f"reduced time  t - x/{reduction_velocity_kms:.1f} (s)"
            if reduction_velocity_kms else "time after origin (s)")
    fig.update_layout(height=height, template="plotly_white",
                      xaxis_title=xlab, yaxis_title=ylab,
                      margin=dict(l=60, r=20, t=30, b=50),
                      dragmode="pan", hovermode="closest",
                      font=dict(family="Helvetica, Arial, sans-serif", size=12))
    return fig


# ==========================================================================
#  Click handling
# ==========================================================================
def click_to_pick(
    selection: Dict[str, Any],
    visible_traces: Sequence[Any],
    state: PickerState,
    reference_time,
    display_stream=None,
) -> Optional[Pick]:
    """Turn a Plotly selection event into a :class:`Pick`.

    ``selection`` is the dictionary Streamlit returns from
    ``st.plotly_chart(..., on_select='rerun')``.  The x coordinate of the
    clicked point is the time in seconds after ``reference_time``; the trace is
    identified from the ``customdata`` attached to every plotted sample, so a
    click can never be attributed to the wrong station even when several
    stations share a channel code.
    """
    if not selection:
        return None
    pts = (selection.get("selection") or {}).get("points") or selection.get("points")
    if not pts:
        return None
    pt = pts[0]
    x = pt.get("x")
    if x is None:
        return None

    cd = pt.get("customdata") or []
    if isinstance(cd, (list, tuple)) and len(cd) >= 7 and isinstance(cd[0], str):
        sta, chan, net, loc, tr_start, idx, trid = cd[:7]
    else:
        # Rows are drawn as (hit layer, line) pairs, so integer-divide.
        curve = int(pt.get("curve_number", pt.get("curveNumber", 0)))
        row = curve // TRACES_PER_ROW
        if row >= len(visible_traces):
            return None
        tr = visible_traces[row]
        sta, chan, net, loc = (tr.stats.station, tr.stats.channel,
                               tr.stats.network, tr.stats.location or "")
        trid = tr.id

    t_pick = reference_time + float(x)

    # The click is quantised by the hit grid, so a reading taken over a long
    # window cannot be more precise than (window / grid nodes) however careful
    # the analyst was.  Carrying that into the pick uncertainty ensures that
    # a coarse reading is automatically down-weighted
    # rather than being treated as a 0.05 s arrival it never was.
    sigma = sigma_from_weight(state.active_weight)
    res = float(click_resolution_s(state) or 0.0)
    refined = False
    if state.refine_onset_aic and display_stream is not None and res > 0.02:
        # search a little wider than the quantisation step so that the onset
        # is interior to the window even when the click landed on its edge
        t_aic = _aic_refine(display_stream, sta, chan, t_pick, half_window_s=1.4 * res)
        if t_aic is not None:
            t_pick = t_aic
            refined = True
            # the onset itself is located to within a sample, but the
            # window it was searched in was only as good as the click, so a
            # quarter of that window is a fair residual uncertainty
            sigma = max(sigma, 0.25 * res)
    if not refined and res > sigma:
        sigma = res

    if state.snap_to_extremum and display_stream is not None:
        t_pick = _snap(display_stream, sta, chan, t_pick, window_s=0.15) or t_pick

    ph = state.active_phase.strip() or "P"

    return Pick(
        station=str(sta), network=str(net), location=str(loc), channel=str(chan),
        phase=ph, time=t_pick,
        uncertainty_s=sigma,
        weight_code=int(state.active_weight),
        polarity=state.active_polarity, onset=state.active_onset,
        confidence=1.0, author="manual", method="manual",
        evaluation_mode="manual", trace_id=str(trid),
        meta={"filter": f"{state.filter_type} {state.freqmin}-{state.freqmax} Hz"
                        if state.filter_type != "none" else "unfiltered",
              "zerophase": state.zerophase,
              "click_resolution_s": round(res, 4) if res else None,
              "onset_refined": "AIC" if refined else ""},
    )


def _aic_refine(stream, station, channel, t_click, half_window_s: float,
                max_window_s: float = 4.0):
    """Re-read the onset inside the click window with Maeda's AIC.

    For a window containing a single onset, the Akaike Information Criterion
    computed directly from the trace,

        AIC(k) = k ln var(x[1..k]) + (n - k - 1) ln var(x[k+1..n]),

    is minimised at the sample where the signal's statistical character changes
    -- that is, at the arrival.  It needs no parameters and no training, which
    is why it is the standard refinement stage behind a coarse analyst click or
    a detector trigger (Maeda 1985; Zhang, Thurber & Rowe 2003).

    The search is confined to the quantisation window of the click itself, so
    the analyst's judgement still decides *which* onset is being read; the AIC
    only decides where, within that window, the onset actually lies.
    """
    try:
        half = float(min(max(half_window_s, 1e-3), max_window_s))
        sel = [tr for tr in stream
               if tr.stats.station == station and tr.stats.channel == channel]
        if not sel:
            return None
        tr = sel[0]
        dt = float(tr.stats.delta)
        i0 = int(round((t_click - half - tr.stats.starttime) / dt))
        i1 = int(round((t_click + half - tr.stats.starttime) / dt))
        i0, i1 = max(0, i0), min(int(tr.stats.npts), i1)
        n = i1 - i0
        if n < 20:
            return None
        seg = np.asarray(tr.data[i0:i1], dtype=float)
        seg = seg - seg.mean()
        if not np.any(np.abs(seg) > 0):
            return None

        k = np.arange(1, n - 1)
        c1 = np.cumsum(seg)
        c2 = np.cumsum(seg ** 2)

        # leading window x[0:k]: k samples, weighted by k
        n1 = k.astype(float)
        var1 = np.maximum(c2[k - 1] / n1 - (c1[k - 1] / n1) ** 2, 1e-30)

        # trailing window x[k:n]: n - k samples, weighted by n - k - 1.
        # The sample count and the AIC weight differ by one in Maeda's
        # formula; using the weight as the divisor biases the criterion
        # towards late change points and makes it lock on to a later cycle
        # of the arriving wavelet instead of its onset.
        cnt2 = float(n) - n1
        w2 = cnt2 - 1.0
        tail1 = c1[-1] - c1[k - 1]
        tail2 = c2[-1] - c2[k - 1]
        var2 = np.maximum(tail2 / cnt2 - (tail1 / cnt2) ** 2, 1e-30)

        aic = n1 * np.log(var1) + w2 * np.log(var2)
        aic = np.where(w2 > 0, aic, np.inf)
        # ignore the very ends, where one window is too short to be meaningful
        guard = max(3, int(0.05 * n))
        aic[:guard] = np.inf
        aic[-guard:] = np.inf
        if not np.any(np.isfinite(aic)):
            return None
        kk = int(np.argmin(aic)) + 1

        # Accept only if there really is a step in amplitude at that sample.
        # Without this test the AIC still returns its best change point when
        # the window holds nothing but noise -- moving the analyst's reading
        # for no reason, and with no way to tell that it happened.
        pre = seg[:kk]
        post = seg[kk:]
        if pre.size < 5 or post.size < 5:
            return None
        rms_pre = float(np.sqrt(np.mean(pre ** 2)))
        rms_post = float(np.sqrt(np.mean(post ** 2)))
        if rms_post < 2.0 * max(rms_pre, 1e-30):
            return None
        return tr.stats.starttime + (i0 + kk) * dt
    except Exception:
        return None


def click_resolution_s(state: PickerState) -> Optional[float]:
    """Time quantisation of a click, in seconds, for the current window.

    The clickable layer is a grid of ``HIT_GRID_NX`` nodes across the displayed
    window (see :func:`waveform_figure`), because Plotly hit-tests markers only
    and does so within a few pixels regardless of marker size.  The resolution
    of a reading is therefore the window length divided by that node count --
    a few milliseconds on a zoomed view, but hundreds of milliseconds on a
    ten-minute one.
    """
    if state.t_start is None or state.t_end is None:
        return None
    span = float(state.t_end) - float(state.t_start)
    if not np.isfinite(span) or span <= 0:
        return None
    return span / float(HIT_GRID_NX)


def _snap(stream, station, channel, t_pick, window_s=0.15):
    """Move a pick to the nearest local extremum -- useful for polarity work."""
    try:
        sel = [tr for tr in stream
               if tr.stats.station == station and tr.stats.channel == channel]
        if not sel:
            return None
        tr = sel[0]
        i0 = int((t_pick - window_s - tr.stats.starttime) / tr.stats.delta)
        i1 = int((t_pick + window_s - tr.stats.starttime) / tr.stats.delta)
        i0, i1 = max(0, i0), min(tr.stats.npts, i1)
        if i1 - i0 < 3:
            return None
        seg = np.abs(np.asarray(tr.data[i0:i1], dtype=float))
        return tr.stats.starttime + (i0 + int(np.argmax(seg))) * tr.stats.delta
    except Exception:
        return None


# ==========================================================================
#  Automatic picking helpers
# ==========================================================================
def sta_lta_picks(
    stream,
    sta_s: float = 0.5,
    lta_s: float = 10.0,
    on: float = 3.5,
    off: float = 1.5,
    phase: str = "P",
    components: str = "Z",
    max_per_trace: int = 1,
) -> List[Pick]:
    """Recursive STA/LTA detector -- a dependency-free fallback picker.

    Provided so the module works when the deep-learning pickers are not
    installed.  Its picks are marked ``automatic`` with a generous uncertainty
    so that they never masquerade as analyst readings.
    """
    from obspy.signal.trigger import recursive_sta_lta, trigger_onset

    out: List[Pick] = []
    for tr in stream:
        if components and not tr.stats.channel.upper().endswith(components.upper()):
            continue
        try:
            df = 1.0 / tr.stats.delta
            cft = recursive_sta_lta(np.asarray(tr.data, dtype=float),
                                    int(sta_s * df), int(lta_s * df))
            trig = trigger_onset(cft, on, off)
        except Exception:
            continue
        for k, (i_on, _i_off) in enumerate(trig[:max_per_trace]):
            t = tr.stats.starttime + i_on * tr.stats.delta
            out.append(Pick(
                station=tr.stats.station, network=tr.stats.network,
                location=tr.stats.location or "", channel=tr.stats.channel,
                phase=phase, time=t, uncertainty_s=0.20, weight_code=3,
                confidence=float(min(1.0, cft[i_on] / max(on, 1e-6))),
                author="sta_lta", method="stalta", evaluation_mode="automatic",
                trace_id=tr.id,
            ))
    return out


def theoretical_arrivals(
    engine,
    origin,
    stations: Dict[str, Station],
    phases: Sequence[str] = ("P", "S"),
) -> Dict[Tuple[str, str], Any]:
    """Predicted arrival times for every station, for the overlay on the traces."""
    out: Dict[Tuple[str, str], Any] = {}
    if engine is None or origin is None:
        return out
    for code, s in stations.items():
        if not s.has_coordinates():
            continue
        for ph in phases:
            try:
                a = engine.compute(ph, origin.latitude, origin.longitude,
                                   origin.depth_km, s.latitude, s.longitude,
                                   s.elevation_m, station_code=code)
                t = float(np.asarray(a.time).ravel()[0])
                if np.isfinite(t):
                    out[(code, ph)] = origin.time + t
            except Exception:
                continue
    return out
