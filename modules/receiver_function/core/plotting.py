"""
Figures for the receiver-function module: interactive panels and publication output.

Colour is assigned by the job it does, not by taste:

* **Receiver-function amplitude is polarity data** -- a positive conversion means a
  velocity increase, a negative one a decrease -- so it gets a DIVERGING map with a
  neutral midpoint and a symmetric range about zero. An asymmetric range would make a
  velocity increase and decrease of equal size look different, which is a
  misrepresentation, not a style choice.
* **H-kappa stack energy and CCP hit counts are magnitude** -- one hue, light to dark.
  Never a rainbow: a rainbow map invents boundaries where the data is smooth and hides
  real gradients where it is steep.
* **Series identity** (deconvolution methods, iterations) uses a fixed categorical order,
  never a cycled one, so a method keeps its colour when another is added or removed.

The palette is validated for colour-vision deficiency and for contrast against the chart
surface (adjacent-pair CVD Delta E >= 8, normal-vision Delta E >= 15). Because two of the
categorical slots sit below 3:1 contrast on a light surface, every multi-series figure
carries a legend AND direct labels, so identity is never colour-alone.

Matplotlib is used for anything destined for a PDF; Plotly for the panels the user
clicks. Both read the same palette so the screen and the paper agree.
"""
from __future__ import annotations

import io
from typing import Any, Dict, Optional, Sequence, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

__all__ = [
    "PALETTE",
    "SERIES",
    "rf_amplitude_cmap",
    "magnitude_cmap",
    "style_axes",
    "figure_to_bytes",
    "plot_rf_gather",
    "plotly_rf_gather",
    "plot_method_comparison",
    "plot_hk_grid",
    "plot_hk_publication_figure",
    "plot_harmonic_decomposition",
    "plot_stack",
    "plot_ccp_section",
    "plot_ccp_map",
    "plot_inversion",
    "plot_station_event_map",
]


#: Validated design tokens. Light/dark surfaces, ink steps, and the three colour roles.
PALETTE: Dict[str, Any] = {
    "surface": "#fcfcfb",
    "surface_dark": "#1a1a19",
    "ink": "#0b0b0b",
    "ink_secondary": "#52514e",
    "ink_muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    # Fixed categorical order -- assigned by slot, never cycled.
    "series": ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
               "#e87ba4", "#008300", "#4a3aa7", "#e34948"),
    # Single-hue sequential ramp, light -> dark (magnitude).
    "sequential": ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
                   "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
                   "#0d366b"),
    # Diverging arms with a neutral (not hued) midpoint (polarity).
    "diverging_low": ("#0d366b", "#1c5cab", "#2a78d6", "#86b6ef"),
    "diverging_mid": "#f0efec",
    "diverging_high": ("#f0a6a6", "#e34948", "#b52d2d", "#6e1414"),
    "good": "#0ca30c",
    "warning": "#fab219",
    "critical": "#d03b3b",
}

#: Convenience alias for the categorical order.
SERIES: Tuple[str, ...] = PALETTE["series"]

_POSITIVE_FILL = PALETTE["diverging_high"][1]      # red: velocity increase
_NEGATIVE_FILL = PALETTE["diverging_low"][2]       # blue: velocity decrease


def rf_amplitude_cmap() -> LinearSegmentedColormap:
    """Diverging map for receiver-function and CCP amplitude; neutral at zero."""
    colours = list(PALETTE["diverging_low"]) + [PALETTE["diverging_mid"]] + \
        list(PALETTE["diverging_high"])
    return LinearSegmentedColormap.from_list("rf_polarity", colours, N=256)


def magnitude_cmap() -> LinearSegmentedColormap:
    """Single-hue sequential map for stack energy and hit counts."""
    return LinearSegmentedColormap.from_list("rf_magnitude",
                                             list(PALETTE["sequential"]), N=256)


def _symmetric_norm(data: np.ndarray) -> TwoSlopeNorm:
    """
    Normalisation centred on zero with equal arms.

    A diverging map on an asymmetric range puts "no anomaly" somewhere other than the
    neutral colour, so equal positive and negative amplitudes stop looking equal.
    """
    finite = np.asarray(data, dtype=float)
    finite = finite[np.isfinite(finite)]
    span = float(np.nanmax(np.abs(finite))) if finite.size else 1.0
    span = span if span > 0 else 1.0
    return TwoSlopeNorm(vmin=-span, vcenter=0.0, vmax=span)


def style_axes(ax: plt.Axes, xlabel: str = "", ylabel: str = "", title: str = "",
               grid_axis: str = "both") -> plt.Axes:
    """Recessive grid and axes, ink-token text, no chart junk."""
    ax.set_facecolor(PALETTE["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PALETTE["axis"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=PALETTE["ink_muted"], labelsize=8.5, width=0.8)
    if grid_axis != "none":
        ax.grid(True, axis=grid_axis, color=PALETTE["grid"], linewidth=0.6, alpha=0.9)
        ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=PALETTE["ink_secondary"], fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=PALETTE["ink_secondary"], fontsize=9.5)
    if title:
        ax.set_title(title, color=PALETTE["ink"], fontsize=11, fontweight="semibold",
                     loc="left", pad=8)
    return ax


def _new_figure(figsize: Tuple[float, float]) -> plt.Figure:
    fig = plt.figure(figsize=figsize, facecolor=PALETTE["surface"])
    return fig


def figure_to_bytes(fig: plt.Figure, fmt: str = "pdf", dpi: int = 300) -> bytes:
    """Serialise a figure for download. Vector for PDF/SVG, 300 dpi for raster."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt, dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buffer.seek(0)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Gathers
# ---------------------------------------------------------------------------


def plot_rf_gather(
    traces: Sequence[np.ndarray],
    time: np.ndarray,
    sort_values: Optional[Sequence[float]] = None,
    sort_label: str = "back-azimuth (deg)",
    accepted: Optional[Sequence[bool]] = None,
    scale: float = 1.0,
    title: str = "Receiver function gather",
    time_range: Tuple[float, float] = (-2.0, 30.0),
    figsize: Tuple[float, float] = (7.0, 8.5),
    annotate_times: Optional[Dict[str, float]] = None,
) -> plt.Figure:
    """
    Wiggle gather with polarity fills, one trace per row, ordered by a property.

    Args:
        traces: receiver functions on a common time base.
        time: seconds relative to the direct P.
        sort_values: the property to order and label rows by (back-azimuth, ray
            parameter). Rows are drawn at their VALUE on the y axis, not at their index,
            so gaps in coverage stay visible instead of being closed up.
        sort_label: y-axis label.
        accepted: per-trace accept flag; rejected traces are drawn in muted grey so the
            rejection is visible rather than hidden.
        scale: wiggle amplitude multiplier.
        annotate_times: optional ``{name: delay}`` markers, e.g. predicted phase times.

    Returns:
        A matplotlib figure.
    """
    matrix = np.atleast_2d(np.asarray(traces, dtype=float))
    t = np.asarray(time, dtype=float)
    n = matrix.shape[0]
    if n == 0:
        raise ValueError("no traces to plot")
    if matrix.shape[1] != t.size:
        raise ValueError(f"{matrix.shape[1]} samples but {t.size} times")

    values = (np.arange(n, dtype=float) if sort_values is None
              else np.asarray(sort_values, dtype=float))
    order = np.argsort(values)
    flags = (np.ones(n, dtype=bool) if accepted is None
             else np.asarray(accepted, dtype=bool))

    spacing = (float(np.ptp(values)) / max(n - 1, 1)) if np.ptp(values) > 0 else 1.0
    peak = float(np.nanmax(np.abs(matrix))) or 1.0
    gain = scale * 1.6 * spacing / peak

    fig = _new_figure(figsize)
    ax = fig.add_subplot(111)
    style_axes(ax, "time after P (s)", sort_label, title, grid_axis="x")

    window = (t >= time_range[0]) & (t <= time_range[1])
    for idx in order:
        base = float(values[idx])
        y = base + matrix[idx][window] * gain
        if flags[idx]:
            ax.fill_betweenx(y * 0 + base, 0, 0)   # keeps the baseline in the legend order
            ax.fill_between(t[window], base, y, where=(y >= base),
                            color=_POSITIVE_FILL, alpha=0.85, linewidth=0)
            ax.fill_between(t[window], base, y, where=(y < base),
                            color=_NEGATIVE_FILL, alpha=0.85, linewidth=0)
            ax.plot(t[window], y, color=PALETTE["ink"], linewidth=0.5)
        else:
            ax.plot(t[window], y, color=PALETTE["ink_muted"], linewidth=0.5,
                    alpha=0.5, linestyle=":")

    ax.axvline(0.0, color=PALETTE["ink_secondary"], linewidth=1.0, alpha=0.7)
    if annotate_times:
        for i, (name, delay) in enumerate(sorted(annotate_times.items(),
                                                 key=lambda kv: kv[1])):
            colour = SERIES[i % len(SERIES)]
            ax.axvline(float(delay), color=colour, linewidth=1.2, linestyle="--",
                       alpha=0.9)
            ax.annotate(name, xy=(float(delay), ax.get_ylim()[1]),
                        xytext=(2, -10), textcoords="offset points",
                        color=colour, fontsize=8, rotation=90, va="top")

    ax.set_xlim(*time_range)
    n_rejected = int(np.count_nonzero(~flags))
    caption = f"{int(np.count_nonzero(flags))} accepted"
    if n_rejected:
        caption += f", {n_rejected} rejected (dotted)"
    ax.annotate(caption, xy=(0.99, 0.005), xycoords="axes fraction", ha="right",
                fontsize=8.5, color=PALETTE["ink_muted"])
    fig.tight_layout()
    return fig


def plotly_rf_gather(
    traces: Sequence[np.ndarray],
    time: np.ndarray,
    metadata: Sequence[Dict[str, Any]],
    sort_key: str = "baz",
    accepted_key: str = "accepted",
    scale: float = 1.0,
    time_range: Tuple[float, float] = (-2.0, 30.0),
    height: int = 700,
):
    """
    Interactive gather: hover shows the full metadata of a trace, click selects it.

    Args:
        traces: receiver functions on a common time base.
        time: shared time axis.
        metadata: one dict per trace; every key is shown on hover. ``id`` is carried in
            ``customdata`` so the caller can map a click back to a database row.
        sort_key: metadata key to order rows by.
        accepted_key: metadata key holding the accept flag.

    Returns:
        A Plotly Figure. Raises ImportError with an actionable message if Plotly is
        absent, rather than failing obscurely inside the panel.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:                                    # pragma: no cover
        raise ImportError(
            "the interactive gather needs Plotly: pip install plotly") from exc

    matrix = np.atleast_2d(np.asarray(traces, dtype=float))
    t = np.asarray(time, dtype=float)
    meta = list(metadata)
    if len(meta) != matrix.shape[0]:
        raise ValueError(f"{matrix.shape[0]} traces but {len(meta)} metadata entries")

    values = np.array([float(m.get(sort_key, i) or 0.0) for i, m in enumerate(meta)])
    order = np.argsort(values)
    spacing = (float(np.ptp(values)) / max(len(meta) - 1, 1)) if np.ptp(values) > 0 else 1.0
    peak = float(np.nanmax(np.abs(matrix))) or 1.0
    gain = scale * 1.6 * spacing / peak

    window = (t >= time_range[0]) & (t <= time_range[1])
    figure = go.Figure()

    for idx in order:
        entry = meta[int(idx)]
        base = float(values[idx])
        y = base + matrix[idx][window] * gain
        is_accepted = bool(entry.get(accepted_key, True))
        hover = "<br>".join(
            f"<b>{k}</b>: {v}" for k, v in entry.items() if not k.startswith("_"))

        figure.add_trace(go.Scatter(
            x=t[window], y=y, mode="lines",
            line=dict(color=PALETTE["ink"] if is_accepted else PALETTE["ink_muted"],
                      width=1.0, dash="solid" if is_accepted else "dot"),
            fill="tonexty" if False else None,
            name=str(entry.get("label", entry.get("event_code", f"trace {idx}"))),
            customdata=[entry.get("id", int(idx))] * int(np.count_nonzero(window)),
            hovertemplate=hover + "<extra></extra>",
            opacity=1.0 if is_accepted else 0.45,
            showlegend=False,
        ))

    figure.add_vline(x=0.0, line=dict(color=PALETTE["ink_secondary"], width=1))
    figure.update_layout(
        height=height,
        paper_bgcolor=PALETTE["surface"], plot_bgcolor=PALETTE["surface"],
        font=dict(color=PALETTE["ink_secondary"], size=11),
        xaxis=dict(title="time after P (s)", range=list(time_range),
                   gridcolor=PALETTE["grid"], zeroline=False),
        yaxis=dict(title=sort_key, gridcolor=PALETTE["grid"], zeroline=False),
        margin=dict(l=60, r=20, t=30, b=50),
        hovermode="closest",
        clickmode="event+select",
    )
    return figure


def plot_method_comparison(
    results: Dict[str, Any],
    time_range: Tuple[float, float] = (-2.0, 30.0),
    figsize: Tuple[float, float] = (8.0, 5.0),
    title: str = "Deconvolution method comparison",
) -> plt.Figure:
    """
    The three estimators on one event, overlaid, with their fit statistics.

    Args:
        results: ``{method_name: DeconvolutionResult}``.

    Returns:
        A figure with a legend and direct labels, so the methods are distinguishable
        without relying on colour.
    """
    if not results:
        raise ValueError("no results to compare")

    fig = _new_figure(figsize)
    ax = fig.add_subplot(111)
    style_axes(ax, "time after P (s)", "amplitude", title, grid_axis="both")

    for slot, (name, result) in enumerate(sorted(results.items())):
        colour = SERIES[slot % len(SERIES)]
        t = np.asarray(result.time, dtype=float)
        window = (t >= time_range[0]) & (t <= time_range[1])
        label = (f"{name}  (VR {result.variance_reduction:.0f}%, "
                 f"a = {result.gauss_a:g})")
        ax.plot(t[window], np.asarray(result.rf)[window], color=colour, linewidth=1.6,
                label=label)
        # Direct label at the trace's own maximum, so identity survives greyscale.
        peak_idx = int(np.argmax(np.asarray(result.rf)[window]))
        ax.annotate(name, xy=(t[window][peak_idx], result.rf[window][peak_idx]),
                    xytext=(4, 4), textcoords="offset points", color=colour,
                    fontsize=8.5, fontweight="semibold")

    ax.axvline(0.0, color=PALETTE["ink_secondary"], linewidth=1.0, alpha=0.7)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=PALETTE["ink_secondary"],
              loc="upper right")
    ax.set_xlim(*time_range)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# H-kappa
# ---------------------------------------------------------------------------


def plot_hk_grid(
    result: Any,
    ax: Optional[plt.Axes] = None,
    show_bootstrap: bool = True,
    title: str = "H-kappa stack",
) -> plt.Axes:
    """
    The stack surface with the picked maximum and the bootstrap confidence region.

    Energy is magnitude, so it uses the single-hue sequential ramp. The bootstrap cloud
    is drawn as a contour of its own 2-D density, which shows the real shape of the
    uncertainty -- usually a diagonal ridge, because H and kappa trade off -- rather than
    an error cross that implies they are independent.
    """
    if ax is None:
        fig = _new_figure((6.4, 5.2))
        ax = fig.add_subplot(111)

    stack = np.asarray(result.stack, dtype=float)
    mesh = ax.pcolormesh(result.k_axis, result.h_axis, stack, cmap=magnitude_cmap(),
                         shading="auto", rasterized=True)
    colourbar = ax.figure.colorbar(mesh, ax=ax, pad=0.02)
    colourbar.set_label("stack amplitude", color=PALETTE["ink_secondary"], fontsize=9)
    colourbar.ax.tick_params(colors=PALETTE["ink_muted"], labelsize=8)

    if show_bootstrap and getattr(result, "h_bootstrap", np.array([])).size > 20:
        try:
            from scipy.stats import gaussian_kde

            h_b = np.asarray(result.h_bootstrap, dtype=float)
            k_b = np.asarray(result.k_bootstrap, dtype=float)
            if np.ptp(h_b) > 0 and np.ptp(k_b) > 0:
                kde = gaussian_kde(np.vstack([k_b, h_b]))
                kk, hh = np.meshgrid(result.k_axis, result.h_axis)
                density = kde(np.vstack([kk.ravel(), hh.ravel()])).reshape(kk.shape)
                density = density / density.max()
                ax.contour(result.k_axis, result.h_axis, density, levels=[0.05, 0.32],
                           colors=[PALETTE["ink"]], linewidths=[0.8, 1.4],
                           linestyles=["dotted", "solid"])
        except Exception:                                          # noqa: BLE001
            pass

    ax.plot([result.kappa], [result.h], marker="o", markersize=8,
            markerfacecolor="none", markeredgecolor=PALETTE["critical"],
            markeredgewidth=2.0, zorder=5)

    label = (f"H = {result.h:.1f} km\n"
             f"kappa = {result.kappa:.3f}\n"
             f"Vp = {result.vp:.2f} km/s\n"
             f"n = {result.n_traces}")
    if np.isfinite(result.h_ci[0]):
        label = (f"H = {result.h:.1f} [{result.h_ci[0]:.1f}, {result.h_ci[1]:.1f}] km\n"
                 f"kappa = {result.kappa:.3f} "
                 f"[{result.k_ci[0]:.3f}, {result.k_ci[1]:.3f}]\n"
                 f"Vp = {result.vp:.2f} km/s\nn = {result.n_traces}")
    ax.annotate(label, xy=(0.03, 0.97), xycoords="axes fraction", va="top",
                fontsize=8.5, color=PALETTE["ink"],
                bbox=dict(boxstyle="round,pad=0.4", facecolor=PALETTE["surface"],
                          edgecolor=PALETTE["axis"], linewidth=0.7, alpha=0.92))

    style_axes(ax, "Vp/Vs", "crustal thickness H (km)", title, grid_axis="none")
    ax.invert_yaxis()
    return ax


def plot_hk_publication_figure(
    hk_result: Any,
    traces: Sequence[np.ndarray],
    time: np.ndarray,
    rayps: Optional[Sequence[float]] = None,
    station: str = "",
    figsize: Tuple[float, float] = (11.0, 6.2),
) -> plt.Figure:
    """
    The combined figure for a paper: accepted gather on the left, H-kappa grid on the
    right, with the solution's predicted phase times drawn on the gather.

    Drawing the predicted times on the data is the point: it lets a reader check that the
    stack maximum corresponds to arrivals actually present in the traces, which a
    stand-alone energy grid never shows.
    """
    fig = _new_figure(figsize)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.28)

    ax_gather = fig.add_subplot(grid[0, 0])
    matrix = np.atleast_2d(np.asarray(traces, dtype=float))
    t = np.asarray(time, dtype=float)
    values = (np.arange(matrix.shape[0], dtype=float) if rayps is None
              else np.asarray(rayps, dtype=float))

    spacing = (float(np.ptp(values)) / max(matrix.shape[0] - 1, 1)) if np.ptp(values) > 0 else 1.0
    peak = float(np.nanmax(np.abs(matrix))) or 1.0
    gain = 1.6 * spacing / peak
    window = (t >= -2.0) & (t <= 30.0)

    for row, base in zip(matrix, values):
        y = float(base) + row[window] * gain
        ax_gather.fill_between(t[window], float(base), y, where=(y >= float(base)),
                               color=_POSITIVE_FILL, alpha=0.85, linewidth=0)
        ax_gather.fill_between(t[window], float(base), y, where=(y < float(base)),
                               color=_NEGATIVE_FILL, alpha=0.85, linewidth=0)
        ax_gather.plot(t[window], y, color=PALETTE["ink"], linewidth=0.45)

    times = hk_result.moho_times
    for slot, (name, delay) in enumerate(sorted(times.items(), key=lambda kv: kv[1])):
        colour = SERIES[slot % len(SERIES)]
        ax_gather.axvline(delay, color=colour, linewidth=1.3, linestyle="--", alpha=0.9)
        ax_gather.annotate(name, xy=(delay, ax_gather.get_ylim()[1]),
                           xytext=(2, -8), textcoords="offset points",
                           color=colour, fontsize=8, rotation=90, va="top")

    ax_gather.axvline(0.0, color=PALETTE["ink_secondary"], linewidth=1.0, alpha=0.7)
    ax_gather.set_xlim(-2.0, 30.0)
    style_axes(ax_gather, "time after P (s)",
               "ray parameter (s/km)" if rayps is not None else "trace",
               f"{station} accepted receiver functions".strip(), grid_axis="x")

    ax_hk = fig.add_subplot(grid[0, 1])
    plot_hk_grid(hk_result, ax=ax_hk, title=f"{station} H-kappa stack".strip())

    if hk_result.warnings:
        fig.text(0.01, -0.02, "  •  ".join(hk_result.warnings[:2]), fontsize=8,
                 color=PALETTE["critical"], ha="left", va="top", wrap=True)
    return fig


# ---------------------------------------------------------------------------
# Harmonics, stacks
# ---------------------------------------------------------------------------


def plot_harmonic_decomposition(
    decomposition: Dict[str, np.ndarray],
    time: np.ndarray,
    time_range: Tuple[float, float] = (-2.0, 30.0),
    figsize: Tuple[float, float] = (7.5, 6.0),
) -> plt.Figure:
    """
    Isotropic and harmonic terms of a back-azimuthal gather, stacked vertically.

    Terms are offset on a shared amplitude scale rather than given their own axes, so the
    reader can see directly how small the anisotropic terms are relative to the
    isotropic one -- which is the whole question.
    """
    t = np.asarray(time, dtype=float)
    window = (t >= time_range[0]) & (t <= time_range[1])

    names = [k for k in ("constant", "cos1", "sin1", "cos2", "sin2")
             if k in decomposition]
    if not names:
        raise ValueError("no harmonic terms present in the decomposition")

    labels = {"constant": "isotropic (A0)", "cos1": "cos(baz)", "sin1": "sin(baz)",
              "cos2": "cos(2 baz)", "sin2": "sin(2 baz)"}
    peak = max(float(np.nanmax(np.abs(decomposition[n][window]))) for n in names) or 1.0
    offset_step = 2.4 * peak

    fig = _new_figure(figsize)
    ax = fig.add_subplot(111)
    for slot, name in enumerate(names):
        base = -slot * offset_step
        y = base + decomposition[name][window]
        colour = SERIES[slot % len(SERIES)]
        ax.axhline(base, color=PALETTE["grid"], linewidth=0.6)
        ax.plot(t[window], y, color=colour, linewidth=1.5)
        ax.annotate(labels.get(name, name), xy=(time_range[0], base),
                    xytext=(4, 6), textcoords="offset points",
                    color=colour, fontsize=9, fontweight="semibold")

    if "residual_rms" in decomposition:
        base = -len(names) * offset_step
        ax.axhline(base, color=PALETTE["grid"], linewidth=0.6)
        ax.plot(t[window], base + decomposition["residual_rms"][window],
                color=PALETTE["ink_muted"], linewidth=1.2)
        ax.annotate("unmodelled RMS", xy=(time_range[0], base), xytext=(4, 6),
                    textcoords="offset points", color=PALETTE["ink_muted"], fontsize=9)

    ax.axvline(0.0, color=PALETTE["ink_secondary"], linewidth=1.0, alpha=0.7)
    ax.set_yticks([])
    ax.set_xlim(*time_range)
    n = int(decomposition.get("n_traces", [0])[0]) if "n_traces" in decomposition else 0
    style_axes(ax, "time after P (s)", "",
               f"Harmonic decomposition ({n} receiver functions)" if n
               else "Harmonic decomposition", grid_axis="x")
    fig.tight_layout()
    return fig


def plot_stack(
    stack_result: Any,
    kind: str = "linear",
    time_range: Tuple[float, float] = (-2.0, 30.0),
    figsize: Tuple[float, float] = (7.5, 4.2),
    title: str = "",
) -> plt.Figure:
    """
    A stack with its bootstrap band and the phase coherence beneath it.

    The coherence is drawn as a separate panel sharing the time axis, never as a second
    y-scale on the same axes: two different quantities on one frame invites reading one
    as the other.
    """
    t = np.asarray(stack_result.time, dtype=float)
    window = (t >= time_range[0]) & (t <= time_range[1])
    data = stack_result.preferred(kind)

    fig = _new_figure(figsize)
    # Explicit margins rather than tight_layout: tight_layout cannot honour a gridspec's
    # own hspace and warns that the result may be wrong. Fixed margins also make the
    # figure reproducible at any DPI, which matters for a publication export.
    grid = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.12,
                            left=0.11, right=0.97, top=0.91, bottom=0.13)
    ax = fig.add_subplot(grid[0])

    if stack_result.bootstrap_lo is not None:
        ax.fill_between(t[window], stack_result.bootstrap_lo[window],
                        stack_result.bootstrap_hi[window],
                        color=PALETTE["sequential"][2], alpha=0.55, linewidth=0,
                        label="95% bootstrap band")
    ax.fill_between(t[window], 0, data[window], where=(data[window] >= 0),
                    color=_POSITIVE_FILL, alpha=0.8, linewidth=0)
    ax.fill_between(t[window], 0, data[window], where=(data[window] < 0),
                    color=_NEGATIVE_FILL, alpha=0.8, linewidth=0)
    ax.plot(t[window], data[window], color=PALETTE["ink"], linewidth=1.3,
            label=f"{kind} stack (n = {stack_result.n_traces})")
    ax.axvline(0.0, color=PALETTE["ink_secondary"], linewidth=1.0, alpha=0.7)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=PALETTE["ink_secondary"])
    ax.set_xlim(*time_range)
    ax.set_xticklabels([])
    style_axes(ax, "", "amplitude", title or f"{kind.capitalize()} stack",
               grid_axis="both")

    ax_coh = fig.add_subplot(grid[1], sharex=ax)
    ax_coh.fill_between(t[window], 0, stack_result.coherence[window],
                        color=PALETTE["sequential"][7], alpha=0.75, linewidth=0)
    ax_coh.set_ylim(0, 1)
    style_axes(ax_coh, "time after P (s)", "coherence", grid_axis="x")
    return fig


# ---------------------------------------------------------------------------
# CCP
# ---------------------------------------------------------------------------


def plot_ccp_section(
    volume: Any,
    along: str = "latitude",
    index: Optional[int] = None,
    figsize: Tuple[float, float] = (9.0, 4.6),
    depth_range: Optional[Tuple[float, float]] = None,
) -> plt.Figure:
    """
    A migrated depth section. Unilluminated cells are left blank, not coloured zero.

    Amplitude is polarity data, so the section uses the diverging map on a range
    symmetric about zero.
    """
    axis_values, section = volume.depth_section(along=along, index=index)
    fig = _new_figure(figsize)
    ax = fig.add_subplot(111)

    mesh = ax.pcolormesh(axis_values, volume.depth, section.T,
                         cmap=rf_amplitude_cmap(), norm=_symmetric_norm(section),
                         shading="auto", rasterized=True)
    colourbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    colourbar.set_label("RF amplitude", color=PALETTE["ink_secondary"], fontsize=9)
    colourbar.ax.tick_params(colors=PALETTE["ink_muted"], labelsize=8)

    ax.invert_yaxis()
    if depth_range:
        ax.set_ylim(depth_range[1], depth_range[0])
    covered = float(np.mean(np.isfinite(section)))
    style_axes(ax, f"{along} (deg)", "depth (km)",
               f"CCP section ({covered:.0%} of cells illuminated, "
               f"{volume.n_traces} traces)", grid_axis="none")
    fig.tight_layout()
    return fig


def plot_ccp_map(
    volume: Any,
    depth_window: Tuple[float, float] = (25.0, 60.0),
    figsize: Tuple[float, float] = (6.8, 5.6),
) -> plt.Figure:
    """
    Map of the depth of the strongest positive conversion in a depth window.

    Depth is magnitude, so this uses the sequential ramp -- reversed, so that deeper is
    darker, matching the section above it.
    """
    depths = volume.depth_of_extremum(depth_window=depth_window)
    fig = _new_figure(figsize)
    ax = fig.add_subplot(111)

    mesh = ax.pcolormesh(volume.longitude, volume.latitude, depths,
                         cmap=magnitude_cmap(), shading="auto", rasterized=True)
    colourbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    colourbar.set_label("conversion depth (km)", color=PALETTE["ink_secondary"],
                        fontsize=9)
    colourbar.ax.tick_params(colors=PALETTE["ink_muted"], labelsize=8)

    style_axes(ax, "longitude (deg)", "latitude (deg)",
               f"Depth of strongest conversion, {depth_window[0]:.0f}-"
               f"{depth_window[1]:.0f} km", grid_axis="both")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Inversion
# ---------------------------------------------------------------------------


def plot_inversion(result: Any, figsize: Tuple[float, float] = (11.0, 5.2)) -> plt.Figure:
    """
    Posterior Vs profile with its credible band, alongside the fit to each data set.

    Three panels, because three different quantities are being shown; none of them share
    an axis with another.
    """
    setup = result.setup
    n_data = int(setup.rf_observed is not None) + int(setup.periods is not None)
    fig = _new_figure(figsize)
    grid = fig.add_gridspec(1, 1 + max(n_data, 1), wspace=0.32)

    ax_vs = fig.add_subplot(grid[0, 0])
    ax_vs.fill_betweenx(result.depth_grid, result.vs_p16, result.vs_p84,
                        color=PALETTE["sequential"][3], alpha=0.6, linewidth=0,
                        label="16-84% posterior")
    ax_vs.plot(result.vs_median, result.depth_grid, color=SERIES[0], linewidth=2.0,
               label="posterior median")
    depth_best, vs_best = result.best_profile.step_profile(
        max_depth=float(result.depth_grid[-1]))
    ax_vs.plot(vs_best, depth_best, color=PALETTE["ink"], linewidth=1.2,
               linestyle="--", label="best fitting")
    ax_vs.invert_yaxis()
    ax_vs.legend(frameon=False, fontsize=8.5, labelcolor=PALETTE["ink_secondary"],
                 loc="lower left")
    style_axes(ax_vs, "Vs (km/s)", "depth (km)", "Shear velocity posterior")

    column = 1
    if setup.rf_observed is not None and result.rf_predicted is not None:
        ax_rf = fig.add_subplot(grid[0, column])
        t = np.asarray(setup.rf_time, dtype=float)
        window = (t >= setup.rf_window[0]) & (t <= setup.rf_window[1])
        ax_rf.plot(t[window], np.asarray(setup.rf_observed)[window],
                   color=PALETTE["ink"], linewidth=1.6, label="observed")
        ax_rf.plot(t[window], np.asarray(result.rf_predicted)[window],
                   color=SERIES[1], linewidth=1.4, linestyle="--", label="predicted")
        ax_rf.legend(frameon=False, fontsize=8.5, labelcolor=PALETTE["ink_secondary"])
        style_axes(ax_rf, "time after P (s)", "amplitude",
                   f"Receiver function fit (chi2 = {result.rf_misfit:.2f})")
        column += 1

    if setup.periods is not None and result.dispersion_predicted is not None:
        ax_disp = fig.add_subplot(grid[0, column])
        ax_disp.plot(setup.periods, setup.phase_velocity, marker="o", markersize=6,
                     linestyle="none", color=PALETTE["ink"], label="observed")
        ax_disp.plot(setup.periods, result.dispersion_predicted, color=SERIES[1],
                     linewidth=1.6, linestyle="--", label="predicted")
        ax_disp.legend(frameon=False, fontsize=8.5, labelcolor=PALETTE["ink_secondary"])
        style_axes(ax_disp, "period (s)", "phase velocity (km/s)",
                   f"Dispersion fit (chi2 = {result.dispersion_misfit:.2f})")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Distribution map
# ---------------------------------------------------------------------------


def plot_station_event_map(
    stations: Sequence[Dict[str, Any]],
    events: Sequence[Dict[str, Any]],
    figsize: Tuple[float, float] = (8.0, 5.4),
) -> plt.Figure:
    """
    Global event distribution with the station location, on a Cartopy projection when
    available and a plain equirectangular frame otherwise.

    The point of the figure is azimuthal coverage: an uneven distribution is the single
    most common reason a receiver-function dataset cannot resolve dip or anisotropy, and
    it is obvious here and nowhere else.
    """
    fig = _new_figure(figsize)
    projection = None
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        projection = ccrs.Robinson()
        ax = fig.add_subplot(111, projection=projection)
        ax.set_global()
        ax.add_feature(cfeature.LAND, facecolor="#f2f1ec", edgecolor="none")
        ax.add_feature(cfeature.COASTLINE, edgecolor=PALETTE["axis"], linewidth=0.5)
        transform = ccrs.PlateCarree()
    except Exception:                                              # noqa: BLE001
        ax = fig.add_subplot(111)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_aspect("equal")
        style_axes(ax, "longitude (deg)", "latitude (deg)", "", grid_axis="both")
        transform = None

    def scatter(lons, lats, **kwargs):
        if transform is not None:
            return ax.scatter(lons, lats, transform=transform, **kwargs)
        return ax.scatter(lons, lats, **kwargs)

    ev_lon = [float(e["longitude"]) for e in events
              if e.get("longitude") is not None and e.get("latitude") is not None]
    ev_lat = [float(e["latitude"]) for e in events
              if e.get("longitude") is not None and e.get("latitude") is not None]
    ev_mag = [float(e.get("magnitude") or 5.5) for e in events
              if e.get("longitude") is not None and e.get("latitude") is not None]

    if ev_lon:
        sizes = [6.0 + 9.0 * max(m - 5.0, 0.0) for m in ev_mag]
        scatter(ev_lon, ev_lat, s=sizes, c=SERIES[1], alpha=0.75,
                edgecolors=PALETTE["surface"], linewidths=0.5,
                label=f"{len(ev_lon)} events", zorder=4)

    st_lon = [float(s["longitude"]) for s in stations if s.get("longitude") is not None]
    st_lat = [float(s["latitude"]) for s in stations if s.get("latitude") is not None]
    if st_lon:
        scatter(st_lon, st_lat, s=110, marker="^", c=SERIES[0],
                edgecolors=PALETTE["ink"], linewidths=0.8,
                label=f"{len(st_lon)} stations", zorder=5)

    ax.legend(frameon=False, fontsize=9, labelcolor=PALETTE["ink_secondary"],
              loc="lower left")
    ax.set_title("Station and event distribution", color=PALETTE["ink"], fontsize=11,
                 fontweight="semibold", loc="left", pad=8)
    fig.tight_layout()
    return fig
