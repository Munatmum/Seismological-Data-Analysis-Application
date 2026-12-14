"""
Publication-Quality Plot Generator for Iterative Bayesian Source Parameter Estimation (IB-SPE)
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Ellipse
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union

from .models import compute_source_spectrum, brune_velocity_spectrum
from .bayesian import MCMCEventResult
from .iterative_engine import IterationState, InversionResult


# Global publication styling configuration
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.0


def apply_spectral_plot_style(ax: plt.Axes, spec_data: Optional[np.ndarray] = None, is_ratio: bool = False):
    """
    Apply publication spectral plot style with non-stretched rectangular shape (equal aspect ratio across log scales).
    """
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.5, 100.0)
    ax.set_aspect(1.0 / 1.5, adjustable='box')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    
    for line in ax.get_lines():
        if line.get_linewidth() < 0.8:
            continue
        line.set_linewidth(1.5)
        
    if is_ratio:
        ymax = 10.0
        # Dynamically determine ymin from the plotted attenuation curves/residuals down to full decay
        valid_ys = []
        for line in ax.get_lines():
            if line.get_transform() == ax.transData:
                yd = np.asarray(line.get_ydata(), dtype=float)
                m = np.isfinite(yd) & (yd > 0)
                if np.any(m):
                    valid_ys.append(yd[m])
        if spec_data is not None:
            spec_clean = np.asarray(spec_data, dtype=float).flatten()
            sm = np.isfinite(spec_clean) & (spec_clean > 0)
            if np.any(sm):
                valid_ys.append(spec_clean[sm])
                
        if valid_ys:
            line_mins = [float(np.min(yd)) for yd in valid_ys if len(yd) > 0]
            min_y = min(line_mins) if line_mins else 0.01
            min_y_clamped = max(min_y, 1e-6)
            ymin = 10.0 ** (np.floor(np.log10(min_y_clamped)))
            if ymax / ymin < 100.0:
                ymin = ymax / 1000.0
        else:
            ymin = ymax / 1000.0
        ax.set_ylim(ymin, ymax)
    else:
        if spec_data is not None:
            spec_clean = np.asarray(spec_data, dtype=float)
            spec_clean = spec_clean[np.isfinite(spec_clean) & (spec_clean > 0)]
            if len(spec_clean) > 0:
                p1 = np.percentile(spec_clean, 1)
                p99 = np.percentile(spec_clean, 99)
                if p99 <= p1:
                    p99 = np.max(spec_clean)
                    p1 = np.min(spec_clean)
                if p99 <= p1:
                    p99 = p1 * 10.0
                    p1 = p1 / 10.0
                ymax = 10.0 ** (np.ceil(np.log10(p99)) + 0.3)
                ymin = 10.0 ** (np.floor(np.log10(p1)) - 0.3)
                if ymax / ymin < 10.0:
                    ymin = ymax / 100.0
                ax.set_ylim(ymin, ymax)


def draw_confidence_ellipse(
    x_samples: np.ndarray,
    y_samples: np.ndarray,
    ax: plt.Axes,
    n_std: float = 1.645,  # ~90% for 2D normal
    facecolor: str = 'none',
    edgecolor: str = 'red',
    alpha: float = 0.5,
    linestyle: str = '-',
    linewidth: float = 1.2
) -> Optional[Ellipse]:
    """
    Draw a 2D covariance confidence ellipse for posterior samples.
    """
    if len(x_samples) < 5 or len(y_samples) < 5:
        return None
        
    cov = np.cov(x_samples, y_samples)
    if not np.all(np.isfinite(cov)):
        return None
        
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    
    vals = np.maximum(vals, 1e-12)
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2.0 * n_std * np.sqrt(vals)
    
    ell = Ellipse(
        xy=(np.mean(x_samples), np.mean(y_samples)),
        width=width,
        height=height,
        angle=theta,
        facecolor=facecolor,
        edgecolor=edgecolor,
        alpha=alpha,
        linestyle=linestyle,
        linewidth=linewidth
    )
    ax.add_patch(ell)
    return ell


# =========================================================================
# Figure 1: Spectral Fit (Pass 0 Biased vs. Converged Fit)
# =========================================================================
def _event_date_label(event_id: str) -> str:
    """'2010-05-21 08:23' from event ids such as HAQS_2010.141.082331_COMPOSITE or
    20190707_053817; the id itself when no date can be read."""
    import re
    from datetime import datetime, timedelta
    s = str(event_id)
    m = re.search(r"(\d{4})\.(\d{3})\.(\d{2})(\d{2})(\d{2})", s)
    if m:
        d = datetime(int(m.group(1)), 1, 1) + timedelta(days=int(m.group(2)) - 1)
        return f"{d:%Y-%m-%d} {m.group(3)}:{m.group(4)}"
    m = re.search(r"(\d{4})(\d{2})(\d{2})[_T](\d{2})(\d{2})(\d{2})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)}"
    return s


def fit_panel_inputs(ev: Optional[Dict], phase: Optional[str] = None,
                     window_s: Optional[float] = None) -> Dict:
    """Keyword arguments for ``plot_fig1_initial_biased_fit`` taken from one entry of
    the IB-SPE events payload: the full-resolution spectrum, the noise spectrum,
    the hypocentral distance, the station, the phase and the window length."""
    if not ev:
        return {}
    out = {"station": ev.get("station"), "dist_km": ev.get("dist_km"),
           "phase": phase, "window_s": window_s}
    try:
        out["full_f"] = np.asarray(ev["freqs"], dtype=float)
        out["full_v"] = np.asarray(ev["spec"], dtype=float)
    except Exception:
        pass
    if ev.get("noise_spec") is not None and ev.get("noise_freqs") is not None:
        out["noise_f"] = np.asarray(ev["noise_freqs"], dtype=float)
        out["noise_v"] = np.asarray(ev["noise_spec"], dtype=float)
    return out


def plot_fig1_initial_biased_fit(
    event_id: str,
    f: np.ndarray,
    v_obs: np.ndarray,
    pass0_result: Optional[MCMCEventResult] = None,
    final_result: Optional[MCMCEventResult] = None,
    true_params: Optional[Dict[str, float]] = None,
    is_final: bool = False,
    iteration_k: Optional[int] = None,
    t_star: Optional[float] = None,
    title: Optional[str] = None,
    full_f: Optional[np.ndarray] = None,
    full_v: Optional[np.ndarray] = None,
    noise_f: Optional[np.ndarray] = None,
    noise_v: Optional[np.ndarray] = None,
    dist_km: Optional[float] = None,
    window_s: Optional[float] = None,
    phase: Optional[str] = None,
    station: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Figure 1: spectral fit of one event, in the layout of the published figure
    (one panel 3.6 x 3.5 inches):
      - the observed spectrum at full resolution, the pre-P noise and the observed
        spectrum binned at 20 per decade (the data the fit uses);
      - the converged fit (source and attenuation t*) and the Pass 0 fit (source only),
        with a vertical line at the fitted corner frequency;
      - legend at the upper right; M0, Mw, stress drop, source radius and t* at the
        lower left; date, station, distance and window in the title.
    Passing ``ax`` draws into an existing panel (see ``plot_fit_panels``).
    """
    from .bayesian import log_bin_spectrum

    if ax is None:
        fig, ax = plt.subplots(figsize=(3.6, 3.5), dpi=150)
    else:
        fig = ax.figure

    active_res = final_result if (is_final and final_result is not None) else (pass0_result or final_result)

    # Binned observed spectrum: the data the likelihood is evaluated on
    if pass0_result is not None and getattr(pass0_result, 'raw_v_obs', None) is not None:
        fb, vb = pass0_result.f, pass0_result.raw_v_obs
    elif active_res is not None and getattr(active_res, 'raw_v_obs', None) is not None:
        fb, vb = active_res.f, active_res.raw_v_obs
    elif active_res is not None and getattr(active_res, 'v_obs', None) is not None:
        fb, vb = active_res.f, active_res.v_obs
    else:
        n = min(len(f), len(v_obs))
        fb, vb = f[:n], v_obs[:n]
    fb = np.asarray(fb, dtype=float)
    vb = np.asarray(vb, dtype=float)
    f_lo = float(np.nanmin(fb)) if fb.size else 0.4
    f_hi = float(np.nanmax(fb)) if fb.size else 40.0

    # 1. Observed spectrum at full resolution
    if full_f is not None and full_v is not None and len(full_f) == len(full_v):
        k = (full_f > 0) & (full_v > 0) & np.isfinite(full_v)
        ax.loglog(full_f[k], full_v[k], color='#9db4f0', lw=0.6, label='Observed, full resolution')
    # 2. Pre-P noise, binned like the data
    if noise_f is not None and noise_v is not None and len(noise_f) == len(noise_v):
        k = (noise_f >= f_lo) & (noise_f <= f_hi) & (noise_v > 0) & np.isfinite(noise_v)
        if np.count_nonzero(k) > 5:
            try:
                nfb, (nvb,) = log_bin_spectrum(noise_f[k], noise_v[k], bins_per_decade=20)
                ax.loglog(nfb, nvb, color='#a8a8a8', lw=1.0, label='Pre-P noise (binned)')
            except Exception:
                pass
    # 3. Observed spectrum binned at 20 per decade (fitted)
    ax.loglog(fb, vb, color='#1f3fd1', lw=1.6, label='Observed, binned 20/decade (fitted)')

    m_type = str(getattr(active_res, 'model_type', 'brune')).lower() if active_res else "brune"
    if any(s in m_type for s in ("omega", "cube", "3")):
        n_label = "$n$ = 3"
    elif "boat" in m_type:
        n_label = "Boatwright"
    else:
        n_label = "$n$ = 2"

    ff = np.logspace(np.log10(max(min(0.2, f_lo), 1e-3)), np.log10(f_hi), 300)
    fc_line = None
    curves = []
    if is_final and final_result is not None:
        if t_star is None and np.isfinite(getattr(final_result, "t_star_median", np.nan)):
            t_star = float(final_result.t_star_median)
        t_eff = max(float(t_star), 0.0) if (t_star is not None and np.isfinite(t_star)) else 0.0
        fit = compute_source_spectrum(ff, final_result.omega0_median, final_result.fc_median,
                                      model_type=final_result.model_type) * np.exp(-np.pi * ff * t_eff)
        ax.loglog(ff, fit, color='#d62728', ls='--', lw=1.6,
                  label=f"Converged fit: $f_c$ = {final_result.fc_median:.2f} Hz, {n_label}")
        curves.append(fit)
        fc_line = final_result.fc_median
        if pass0_result is not None:
            pz = compute_source_spectrum(ff, pass0_result.omega0_median, pass0_result.fc_median,
                                         model_type=pass0_result.model_type)
            ax.loglog(ff, pz, color='#6b6b6b', ls=':', lw=1.6,
                      label=f"Pass 0: $f_c$ = {pass0_result.fc_median:.2f} Hz")
            curves.append(pz)
    elif pass0_result is not None:
        pz = compute_source_spectrum(ff, pass0_result.omega0_median, pass0_result.fc_median,
                                     model_type=pass0_result.model_type)
        ax.loglog(ff, pz, color='#d62728', ls='--', lw=1.6,
                  label=f"Pass 0 fit: $f_c$ = {pass0_result.fc_median:.2f} Hz, {n_label}")
        curves.append(pz)
        fc_line = pass0_result.fc_median
    if true_params is not None and "fc" in true_params and "Omega0" in true_params:
        vt = compute_source_spectrum(ff, true_params["Omega0"], true_params["fc"], model_type="brune")
        ax.loglog(ff, vt, color='#2ca02c', ls='-.', lw=1.4, label=f"True: $f_c$ = {true_params['fc']:.2f} Hz")
        curves.append(vt)
    if fc_line is not None and np.isfinite(fc_line):
        ax.axvline(fc_line, color='#f47230', ls=':', lw=1.4, zorder=1)

    # Parameter box (lower left)
    if active_res is not None:
        lines = [f"$M_0$: {active_res.M0_median:.2e} N m",
                 f"$M_W$: {active_res.Mw_median:.2f}",
                 f"$\\Delta\\sigma$: {active_res.stress_drop_median:.2f} MPa",
                 f"$r$: {active_res.radius_median / 1000.0:.2f} km"]
        if is_final and t_star is not None and np.isfinite(t_star) and t_star > 0:
            lines.append(f"$t^*$: {t_star * 1000.0:.1f} ms")
        ax.text(0.04, 0.04, "\n".join(lines), transform=ax.transAxes, fontsize=6.8,
                va='bottom', ha='left', zorder=6,
                bbox=dict(boxstyle='square,pad=0.4', fc='white', ec='#9a9a9a'))

    # Axes: limits leave room above the data for the legend, as in the published figure
    ref = vb[(vb > 0) & np.isfinite(vb)]
    if full_f is not None and full_v is not None and len(full_f) == len(full_v):
        k = (full_f > f_lo) & (full_f < f_hi) & (full_v > 0) & np.isfinite(full_v)
        if np.any(k):
            ref = np.concatenate([ref, full_v[k]])
    if ref.size:
        top = max([float(ref.max())] + [float(np.nanmax(c)) for c in curves if np.size(c)])
        ax.set_ylim(float(ref.min()) * 0.3, top * 40.0)
    ax.set_xlim(0.15, 100.0)
    ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.grid(False, which='minor')
    ax.tick_params(which='both', direction='in', top=True, right=True, labelsize=7.5)
    ax.set_xlabel('Frequency (Hz)', fontsize=8.5)
    ax.set_ylabel('Velocity amplitude |$V(f)$| (m)', fontsize=8.5)

    if title is None:
        head = _event_date_label(event_id)
        if station:
            head += f" · {station}"
        sub = []
        if dist_km is not None and np.isfinite(float(dist_km)):
            sub.append(f"$R$ = {float(dist_km):.0f} km")
        if window_s is not None and np.isfinite(float(window_s)):
            sub.append(f"{phase or ''} window {float(window_s):g} s".strip())
        view = (f"converged fit (iteration {iteration_k})" if (is_final and iteration_k is not None)
                else "converged fit" if is_final else "Pass 0 fit")
        sub.append(view)
        title = head + "\n" + ", ".join(sub)
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=6.2, loc='upper right')
    if ax is fig.axes[0] and len(fig.axes) == 1:
        fig.tight_layout()
    return fig


def plot_fit_panels(panels: List[Dict]) -> plt.Figure:
    """Up to four spectral fits side by side (1 x 1, 1 x 2 or 2 x 2), each panel the
    size of the published figure (3.6 x 3.5 inches). ``panels`` holds keyword
    arguments for ``plot_fig1_initial_biased_fit``; panels are lettered (a)-(d)."""
    n = max(1, min(4, len(panels)))
    nr, nc = (1, 1) if n == 1 else (1, 2) if n == 2 else (2, 2)
    fig, axs = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.5 * nr), dpi=150, squeeze=False)
    for i, ax in enumerate(axs.flat):
        if i >= n:
            ax.set_visible(False)
            continue
        plot_fig1_initial_biased_fit(ax=ax, **panels[i])
        if n > 1:
            ax.text(-0.16, 1.13, f"({'abcd'[i]})", transform=ax.transAxes, fontsize=9,
                    fontweight='bold', va='bottom', ha='left')
    fig.tight_layout()
    return fig


# =========================================================================
# Figure A: Ratio Overlay (Obs/Syn Ratio vs Frequency)
# =========================================================================
def plot_fig2a_ratio_overlay(
    events_payload: List[Dict[str, Union[str, np.ndarray, float]]],
    iteration_state: IterationState,
    station_id: str,
    phase: Optional[str] = None
) -> plt.Figure:
    """
    Figure A: Ratio Overlay
    Plot of Obs/Syn Ratio vs Frequency in Log-log scale for all events, adopting Analysis Tab style.
    """
    fig, ax = plt.subplots(figsize=(5.5, 7.5), dpi=150)
    
    if not phase:
        phase = getattr(iteration_state, "phase", None) or "P"
    
    f_common = iteration_state.f_common
    all_ratios = []
    
    for ev in events_payload:
        ev_id = str(ev.get("name", ""))
        f_ev = np.asarray(ev["freqs"], dtype=float)
        v_ev = np.asarray(ev["spec"], dtype=float)
        
        if ev_id in iteration_state.event_results:
            ev_res = iteration_state.event_results[ev_id]
            v_mod = compute_source_spectrum(f_ev, ev_res.omega0_median, ev_res.fc_median, model_type=ev_res.model_type)
            ratio = np.clip(v_ev / np.maximum(v_mod, 1e-30), 1e-6, 1e6)
            
            ax.loglog(f_ev, ratio, color='blue', alpha=0.15, lw=0.6)
            
            if len(f_common) > 0:
                r_interp = np.interp(f_common, f_ev, ratio, left=np.nan, right=np.nan)
                all_ratios.append(r_interp)
                
    ax.plot([], [], color='blue', alpha=0.5, lw=1.5, label="Individual Ratios (A/S)")
    
    if all_ratios:
        all_ratios = np.array(all_ratios)
        med_ratio = np.nanmedian(all_ratios, axis=0)
        valid_mask = np.isfinite(med_ratio)
        if np.any(valid_mask):
            ax.loglog(f_common[valid_mask], med_ratio[valid_mask], color='blue', lw=1.8, label="Median Ratio")
            
    ax.axhline(1.0, color='red', ls='--', lw=1.2, alpha=0.7, label="Ideal Fit (1.0)")
    
    sample_data = all_ratios if (isinstance(all_ratios, np.ndarray) and all_ratios.size > 0) else np.array([0.1, 1.0, 10.0])
    apply_spectral_plot_style(ax, sample_data, is_ratio=True)
    
    ax.set_xlabel("Frequency (Hz)", fontsize=10, fontweight='bold')
    ax.set_ylabel("Obs / Syn Ratio", fontsize=10, fontweight='bold')
    ax.set_title(f"Figure A: Ratio Overlay — Station {station_id} ({phase})", fontsize=10.5, fontweight='bold')
    ax.legend(loc='lower left', fontsize=8, framealpha=0.85)
    
    fig.tight_layout()
    return fig


# =========================================================================
# Figure B: Global Residuals Overlay (Q / Attenuation Diagnostic)
# =========================================================================
def plot_fig2b_q_diagnostic(
    iteration_state: IterationState,
    station_id: str,
    phase: Optional[str] = None
) -> plt.Figure:
    """
    Figure B: Global Residuals Overlay (Q Diagnostic)
    Visualizes the global t* fitting process and residual decay across frequency.
    """
    fig, ax = plt.subplots(figsize=(5.5, 7.5), dpi=150)
    
    if not phase:
        phase = getattr(iteration_state, "phase", None) or "P"
    
    f_common = iteration_state.f_common
    tstar = iteration_state.t_star_j
    all_res = []
    
    for ev_id, res_arr in iteration_state.event_residuals.items():
        if len(res_arr) == len(f_common):
            ratio_arr = 10.0 ** res_arr
            ax.loglog(f_common, ratio_arr, color='black', alpha=0.08, lw=0.4)
            all_res.append(ratio_arr)
            
    stacked_ratio = 10.0 ** iteration_state.stacked_residual
    ax.loglog(f_common, stacked_ratio, color='blue', alpha=0.8, lw=1.4, label="Avg Ratio (A/S)")
    
    if tstar > 0 and len(f_common) > 0:
        fit_slope = -(np.pi * tstar) / np.log(10.0)
        valid_mask = np.isfinite(iteration_state.stacked_residual)
        intercept_log10 = float(np.median(iteration_state.stacked_residual[valid_mask] - fit_slope * f_common[valid_mask])) if np.any(valid_mask) else 0.0
        # High-resolution frequency grid covering the full common band for a smooth, unclipped decay line
        f_dense = np.logspace(np.log10(np.min(f_common)), np.log10(np.max(f_common)), num=200)
        fit_curve = 10.0 ** (intercept_log10 + fit_slope * f_dense)
        ax.loglog(f_dense, fit_curve, color='red', ls='--', lw=2.0, label=f"Global Fit (t*={tstar:.4f} s)")
        
    sample_data = np.array(all_res) if all_res else stacked_ratio
    apply_spectral_plot_style(ax, sample_data, is_ratio=True)
    
    ax.set_xlabel("Frequency (Hz)", fontsize=10, fontweight='bold')
    ax.set_ylabel("Obs / Syn", fontsize=10, fontweight='bold')
    ax.set_title(f"Figure B: Global Residuals Overlay — {station_id} ({phase})", fontsize=10.5, fontweight='bold')
    ax.legend(loc='lower left', fontsize=8, framealpha=0.85)
    
    ax.text(0.08, 0.92, f"{phase}-wave", transform=ax.transAxes, fontsize=11, fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="#cccccc"))
            
    fig.tight_layout()
    return fig


# =========================================================================
# Figure C: Stacked Residuals & Attenuation Slope
# =========================================================================
def plot_fig2c_stacked_residual_slope(
    iteration_state: IterationState,
    station_id: str,
    true_t_star: Optional[Union[float, str]] = None,
    phase: Optional[str] = None
) -> plt.Figure:
    """
    Figure C: High-frequency stacked spectral residuals across all events with robust linear regression slope.
    """
    fig, ax1 = plt.subplots(figsize=(5.5, 7.5), dpi=150)
    
    if not phase:
        phase = getattr(iteration_state, "phase", None) or "P"
    
    f_common = iteration_state.f_common
    stacked_res = iteration_state.stacked_residual
    t_star = iteration_state.t_star_j
    
    # Safely extract numeric true_t_star
    val_true_t = None
    if true_t_star is not None:
        try:
            val_true_t = float(true_t_star)
        except (ValueError, TypeError):
            val_true_t = None
    
    for ev_id, res_arr in iteration_state.event_residuals.items():
        if len(res_arr) == len(f_common):
            ax1.plot(f_common, res_arr, color='#999999', alpha=0.35, linewidth=0.6)
            
    ax1.plot(f_common, stacked_res, color='#d62728', linewidth=2.0, label=r'Median Stack $R_j(f)$')
    
    if len(f_common) > 0 and t_star > 0:
        fit_slope = -(np.pi * t_star) / np.log(10.0)
        valid_mask = np.isfinite(stacked_res)
        intercept = float(np.median(stacked_res[valid_mask] - fit_slope * f_common[valid_mask])) if np.any(valid_mask) else 0.0
        res_fit_line = intercept + fit_slope * f_common
        ax1.plot(f_common, res_fit_line, color='black', linestyle='--', linewidth=1.8,
                 label=fr'Fitted $t^* = {t_star:.4f}$ s')
                 
    if val_true_t is not None and len(f_common) > 0:
        true_slope = -(np.pi * val_true_t) / np.log(10.0)
        valid_mask = np.isfinite(stacked_res)
        intercept_true = float(np.median(stacked_res[valid_mask] - true_slope * f_common[valid_mask])) if np.any(valid_mask) else 0.0
        ax1.plot(f_common, intercept_true + true_slope * f_common, color='#2ca02c', linestyle='-.', linewidth=1.8,
                 label=fr'True $t^* = {val_true_t:.4f}$ s')
                 
    ax1.set_xlabel('Frequency (Hz)', fontsize=10, fontweight='bold')
    ax1.set_ylabel(r'$\log_{10}$ Spectral Residual', fontsize=10, fontweight='bold')
    ax1.set_title(f'Figure C: Stacked Residuals & Slope — {station_id} ({phase})', fontsize=10.5, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='best', fontsize=8, framealpha=0.85)
    
    fig.tight_layout()
    return fig


# =========================================================================
# Figure D: Station t* Posterior Distribution
# =========================================================================
def plot_fig2d_tstar_posterior(
    iteration_state: IterationState,
    station_id: str,
    true_t_star: Optional[Union[float, str]] = None,
    phase: Optional[str] = None
) -> plt.Figure:
    """
    Figure D: Station t* posterior probability density function p(tj* | Rj).
    """
    fig, ax2 = plt.subplots(figsize=(5.5, 7.5), dpi=150)
    
    if not phase:
        phase = getattr(iteration_state, "phase", None) or "P"
        
    samples = iteration_state.t_star_posterior_samples
    t_star = iteration_state.t_star_j
    
    val_true_t = None
    if true_t_star is not None:
        try:
            val_true_t = float(true_t_star)
        except (ValueError, TypeError):
            val_true_t = None
    
    if samples is not None and len(samples) > 10:
        counts, bins, _ = ax2.hist(samples, bins=25, density=True, color='#4575b4', alpha=0.65, edgecolor='black', label=r'Posterior $p(t_j^* \mid R_j)$')
        x_prior = np.linspace(0.001, max(float(np.max(samples)), 0.15), 200)
        prior_pdf = (np.sqrt(2) / (0.08 * np.sqrt(np.pi))) * np.exp(-(x_prior ** 2) / (2 * (0.08 ** 2)))
        ax2.plot(x_prior, prior_pdf, color='#e41a1c', linestyle='--', linewidth=1.6, label='Prior')
        ax2.axvline(t_star, color='black', linestyle='-', linewidth=2.0, label=fr'Median $t^* = {t_star:.4f}$ s')
        if val_true_t is not None:
            ax2.axvline(val_true_t, color='#2ca02c', linestyle='-.', linewidth=2.0, label=fr'True $t^* = {val_true_t:.4f}$ s')
    else:
        ax2.text(0.5, 0.5, f"t* = {t_star:.4f} s\n(Initial state)", horizontalalignment='center', verticalalignment='center')
        
    ax2.set_xlabel(r'Attenuation Operator $t^*$ (seconds)', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Probability Density', fontsize=10, fontweight='bold')
    ax2.set_title(fr'Figure D: Posterior $p(t^*_j)$ — {station_id} ({phase})', fontsize=10.5, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='upper right', fontsize=8, framealpha=0.85)
    
    fig.tight_layout()
    return fig


def plot_fig2_residual_attenuation(
    iteration_state: IterationState,
    station_id: str,
    true_t_star: Optional[float] = None,
    phase: Optional[str] = None
) -> plt.Figure:
    """
    Combined 2-panel figure for residual attenuation analysis (Figures C and D combined).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 5.0), dpi=150)
    
    if not phase:
        phase = getattr(iteration_state, "phase", None) or "P"
    
    f_common = iteration_state.f_common
    stacked_res = iteration_state.stacked_residual
    t_star = iteration_state.t_star_j
    
    for ev_id, res_arr in iteration_state.event_residuals.items():
        if len(res_arr) == len(f_common):
            ax1.plot(f_common, res_arr, color='#999999', alpha=0.35, linewidth=0.8)
            
    ax1.plot(f_common, stacked_res, color='#d62728', linewidth=2.0, label=r'Median Stack $R_j(f)$')
    
    if len(f_common) > 0 and t_star > 0:
        fit_slope = -(np.pi * t_star) / np.log(10.0)
        valid_mask = np.isfinite(stacked_res)
        intercept = float(np.median(stacked_res[valid_mask] - fit_slope * f_common[valid_mask])) if np.any(valid_mask) else 0.0
        res_fit_line = intercept + fit_slope * f_common
        ax1.plot(f_common, res_fit_line, color='black', linestyle='--', linewidth=1.8,
                 label=fr'Fitted $t^* = {t_star:.4f}$ s')
                 
    if true_t_star is not None and len(f_common) > 0:
        true_slope = -(np.pi * true_t_star) / np.log(10.0)
        intercept_true = stacked_res[0] - true_slope * f_common[0]
        ax1.plot(f_common, intercept_true + true_slope * f_common, color='#2ca02c', linestyle='-.', linewidth=1.8,
                 label=fr'True $t^* = {true_t_star:.4f}$ s')
                 
    ax1.set_xlabel('Frequency (Hz)', fontsize=10, fontweight='bold')
    ax1.set_ylabel(r'$\log_{10}$ Spectral Residual', fontsize=10, fontweight='bold')
    ax1.set_title(f'(C) Stacked Residuals & Slope — {station_id} ({phase})', fontsize=10.5, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='best', fontsize=8, framealpha=0.85)
    
    samples = iteration_state.t_star_posterior_samples
    if samples is not None and len(samples) > 10:
        ax2.hist(samples, bins=25, density=True, color='#4575b4', alpha=0.65, edgecolor='black', label=r'Posterior $p(t_j^* \mid R_j)$')
        x_prior = np.linspace(0.001, max(float(np.max(samples)), 0.15), 200)
        prior_pdf = (np.sqrt(2) / (0.08 * np.sqrt(np.pi))) * np.exp(-(x_prior ** 2) / (2 * (0.08 ** 2)))
        ax2.plot(x_prior, prior_pdf, color='#e41a1c', linestyle='--', linewidth=1.6, label='Prior')
        ax2.axvline(t_star, color='black', linestyle='-', linewidth=2.0, label=fr'Median $t^* = {t_star:.4f}$ s')
        if true_t_star is not None:
            ax2.axvline(true_t_star, color='#2ca02c', linestyle='-.', linewidth=2.0, label=fr'True $t^* = {true_t_star:.4f}$ s')
    else:
        ax2.text(0.5, 0.5, f"t* = {t_star:.4f} s", horizontalalignment='center')
        
    ax2.set_xlabel(r'Attenuation Operator $t^*$ (seconds)', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Probability Density', fontsize=10, fontweight='bold')
    ax2.set_title(fr'(D) Posterior $p(t^*_j)$ — {station_id} ({phase})', fontsize=10.5, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='upper right', fontsize=8, framealpha=0.85)
    
    fig.tight_layout()
    return fig


# =========================================================================
# Figure 3: Iterative Convergence Trajectory
# =========================================================================
def plot_fig3_convergence_trajectory(
    inversion_result: InversionResult,
    true_catalog: Optional[Dict[str, Dict[str, float]]] = None
) -> plt.Figure:
    """
    Figure 3: Iterative Convergence Trajectory
    2D Trajectory plot showing parameter updates from Iteration 0 to Final.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.2), dpi=150)
    
    states = inversion_result.iterations
    all_events = list(states[0].event_results.keys())
    
    for ev_id in all_events:
        fc_trajectory = []
        sd_trajectory = []
        
        for k, st in enumerate(states):
            if ev_id in st.event_results:
                ev_k = st.event_results[ev_id]
                fc_trajectory.append(ev_k.fc_median)
                sd_trajectory.append(ev_k.stress_drop_median)
                
        if len(fc_trajectory) > 1:
            log_fc = np.log10(np.maximum(fc_trajectory, 1e-4))
            log_sd = np.log10(np.maximum(sd_trajectory, 1e-4))
            
            ax1.plot(log_fc, log_sd, color='#888888', linestyle='-', linewidth=1.0, alpha=0.7)
            ax1.scatter(log_fc[0], log_sd[0], color='#d62728', s=45, zorder=3, edgecolors='black')
            if len(log_fc) > 2:
                ax1.scatter(log_fc[1:-1], log_sd[1:-1], color='#ff7f0e', s=30, zorder=3)
            ax1.scatter(log_fc[-1], log_sd[-1], color='#2ca02c', marker='*', s=120, zorder=4, edgecolors='black')
            
            if true_catalog and ev_id in true_catalog:
                t_fc = true_catalog[ev_id].get("fc", 1.0)
                t_sd = true_catalog[ev_id].get("stress_drop_mpa", 1.0)
                ax1.scatter(np.log10(t_fc), np.log10(t_sd), color='black', marker='x', s=70, linewidth=2.0, zorder=5)
                
    ax1.plot([], [], 'o', color='#d62728', markeredgecolor='black', label='Pass 0 (Biased)')
    ax1.plot([], [], 'o', color='#ff7f0e', label='Iteration Updates')
    ax1.plot([], [], '*', color='#2ca02c', markeredgecolor='black', markersize=12, label='Final Converged')
    if true_catalog:
        ax1.plot([], [], 'x', color='black', markeredgewidth=2, markersize=8, label='Ground Truth')
        
    ax1.set_xlabel(r'$\log_{10} f_c$ (Hz)', fontsize=10, fontweight='bold')
    ax1.set_ylabel(r'$\log_{10} \Delta\sigma$ (MPa)', fontsize=10, fontweight='bold')
    ax1.set_title('(A) 2D Parameter Trajectory Rebound', fontsize=10.5, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='best', fontsize=8, framealpha=0.85)
    
    iter_nums = [st.iteration_k for st in states]
    t_stars = [st.t_star_j for st in states]
    max_dfc_pct = [st.max_delta_fc * 100.0 for st in states]
    
    ax2.plot(iter_nums, t_stars, marker='s', color='#1f77b4', linewidth=2.0, label=r'Station $t^*$ (s)')
    ax2.set_xlabel('Iteration Step $k$', fontsize=10, fontweight='bold')
    ax2.set_ylabel(r'Station Attenuation $t^*$ (seconds)', fontsize=10, fontweight='bold', color='#1f77b4')
    ax2.tick_params(axis='y', labelcolor='#1f77b4')
    ax2.set_xticks(iter_nums)
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    ax2_twin = ax2.twinx()
    ax2_twin.plot(iter_nums[1:], max_dfc_pct[1:], marker='^', color='#d62728', linestyle='--', linewidth=1.8, label=r'Max $\Delta f_c$ (%)')
    ax2_twin.axhline(5.0, color='gray', linestyle=':', label='Convergence Threshold (5%)')
    ax2_twin.set_ylabel(r'Max Relative Update $\Delta f_c$ (%)', fontsize=10, fontweight='bold', color='#d62728')
    ax2_twin.tick_params(axis='y', labelcolor='#d62728')
    
    ax2.set_title('(B) Attenuation & Parameter Convergence', fontsize=10.5, fontweight='bold')
    
    fig.tight_layout()
    return fig


# =========================================================================
# Figure 4: Final Posterior Distributions (Corner Plot)
# =========================================================================
def plot_fig4_corner_posterior(
    event_res: MCMCEventResult,
    true_params: Optional[Dict[str, float]] = None
) -> plt.Figure:
    """
    Figure 4: Publication Corner / Triangle Plot for an Event
    """
    ln_w0 = event_res.samples[:, 0]
    ln_fc = event_res.samples[:, 1]
    
    log10_w0 = ln_w0 / np.log(10.0)
    log10_fc = ln_fc / np.log(10.0)
    log10_sd = np.log10(np.maximum(event_res.stress_drop_samples, 1e-6))
    mw = event_res.Mw_samples
    
    data = [
        (r'$\log_{10}\Omega_0$ (m$\cdot$s)', log10_w0, np.log10(true_params.get("Omega0", 1.0)) if true_params and "Omega0" in true_params else None),
        (r'$\log_{10} f_c$ (Hz)', log10_fc, np.log10(true_params.get("fc", 1.0)) if true_params and "fc" in true_params else None),
        (r'$\log_{10}\Delta\sigma$ (MPa)', log10_sd, np.log10(true_params.get("stress_drop_mpa", 1.0)) if true_params and "stress_drop_mpa" in true_params else None),
        (r'$M_w$', mw, true_params.get("Mw", None) if true_params else None)
    ]
    
    # Compute robust, tight axis ranges using median and IQR (covers ~99.8% of posterior distribution)
    ranges = []
    for name, arr, _ in data:
        med = float(np.median(arr))
        q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
        iqr = max(q75 - q25, 1e-4)
        
        # Robust bounds: median +/- 3.2 * IQR, bounded by 0.5th-99.5th percentiles
        p_low = max(float(np.percentile(arr, 0.5)), med - 3.2 * iqr)
        p_high = min(float(np.percentile(arr, 99.5)), med + 3.2 * iqr)
        
        span = max(p_high - p_low, 1e-4)
        pad = span * 0.15
        ranges.append((p_low - pad, p_high + pad))
        
    n_dim = len(data)
    fig, axes = plt.subplots(n_dim, n_dim, figsize=(8.5, 8.5), dpi=150)
    
    for i in range(n_dim):
        for j in range(n_dim):
            ax = axes[i, j]
            if j > i:
                ax.axis('off')
                continue
                
            name_i, x_i, t_i = data[i]
            name_j, x_j, t_j = data[j]
            xlim_j = ranges[j]
            ylim_i = ranges[i]
            
            if i == j:
                ax.hist(x_i, bins=25, range=xlim_j, density=True, color='#6baed6', edgecolor='#3182bd', alpha=0.7)
                med_val = np.median(x_i)
                p16 = np.percentile(x_i, 16)
                p84 = np.percentile(x_i, 84)
                
                ax.axvline(med_val, color='black', linestyle='-', linewidth=1.5)
                ax.axvline(p16, color='black', linestyle='--', linewidth=1.0)
                ax.axvline(p84, color='black', linestyle='--', linewidth=1.0)
                
                if t_i is not None:
                    ax.axvline(t_i, color='#2ca02c', linestyle='-', linewidth=2.0)
                    
                ax.set_title(fr'{name_i} = ${med_val:.2f}_{{-{med_val-p16:.2f}}}^{{+{p84-med_val:.2f}}}$', fontsize=9.0)
                ax.set_xlim(xlim_j)
                ax.set_yticks([])
            else:
                valid_mask = (x_j >= xlim_j[0]) & (x_j <= xlim_j[1]) & (x_i >= ylim_i[0]) & (x_i <= ylim_i[1])
                valid_indices = np.where(valid_mask)[0]
                if len(valid_indices) > 0:
                    sub_idx = np.random.choice(valid_indices, size=min(400, len(valid_indices)), replace=False)
                    ax.scatter(x_j[sub_idx], x_i[sub_idx], color='#08519c', alpha=0.25, s=6, rasterized=True)
                
                x_j_clean = x_j[valid_mask] if np.sum(valid_mask) > 10 else x_j
                x_i_clean = x_i[valid_mask] if np.sum(valid_mask) > 10 else x_i
                draw_confidence_ellipse(x_j_clean, x_i_clean, ax, n_std=1.0, edgecolor='#e6550d', linewidth=1.5, alpha=0.8)
                draw_confidence_ellipse(x_j_clean, x_i_clean, ax, n_std=2.0, edgecolor='#e6550d', linestyle='--', linewidth=1.2, alpha=0.7)
                
                if t_j is not None and t_i is not None:
                    ax.plot(t_j, t_i, marker='+', color='#2ca02c', markersize=10, markeredgewidth=2.0)
                    
                ax.set_xlim(xlim_j)
                ax.set_ylim(ylim_i)
                
            if i == n_dim - 1:
                ax.set_xlabel(name_j, fontsize=9.5, fontweight='bold')
            else:
                ax.set_xticklabels([])
                
            if j == 0 and i != 0:
                ax.set_ylabel(name_i, fontsize=9.5, fontweight='bold')
            elif j != 0:
                ax.set_yticklabels([])
                
            ax.grid(True, linestyle=':', alpha=0.5)
            
    fig.suptitle(f'Figure 4: Joint Posterior Distributions — Event {event_res.event_id}', fontsize=11.5, fontweight='bold', y=0.99)
    fig.tight_layout()
    return fig


# =========================================================================
# Figure 5: Multi-Event Stress-Drop Scaling
# =========================================================================
def plot_fig5_stress_drop_scaling(
    inversion_result: InversionResult,
    station_id: str,
    phase: Optional[str] = None
) -> plt.Figure:
    """
    Figure 5: Multi-Event Stress-Drop Scaling with 2D Uncertainty Ellipses
    """
    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=150)
    
    ph = phase or getattr(inversion_result, "phase", "")
    ph_suffix = f" ({ph})" if ph else ""
    
    final_state = inversion_result.iterations[-1]
    well_identified_count = 0
    flagged_count = 0
    all_m0 = []
    all_sd = []
    
    for ev_id, res in final_state.event_results.items():
        m0_med = res.M0_median
        sd_med = res.stress_drop_median
        is_well = (res.identifiability_flag == "Well-identified")
        
        if np.isfinite(m0_med) and m0_med > 0 and np.isfinite(sd_med) and sd_med > 0:
            all_m0.append(m0_med)
            all_sd.append(sd_med)
        
        if is_well:
            well_identified_count += 1
            pt_color = '#1f77b4'
            alpha_val = 0.85
            edge_c = '#08519c'
        else:
            flagged_count += 1
            pt_color = 'none'
            alpha_val = 0.5
            edge_c = '#d62728'
            
        m0_err = [[max(0.0, m0_med - res.M0_p16)], [max(0.0, res.M0_p84 - m0_med)]]
        sd_err = [[max(0.0, sd_med - res.stress_drop_p16)], [max(0.0, res.stress_drop_p84 - sd_med)]]
        
        ax.errorbar(m0_med, sd_med, xerr=m0_err, yerr=sd_err,
                    fmt='o', color=edge_c, ecolor=edge_c, elinewidth=1.2, capsize=2.5,
                    markersize=6.5, markerfacecolor=pt_color, alpha=alpha_val, zorder=3)
                    
    ax.plot([], [], 'o', color='#08519c', markerfacecolor='#1f77b4', markersize=7, label=f'Well-Identified Events (N={well_identified_count})')
    if flagged_count > 0:
        ax.plot([], [], 'o', color='#d62728', markerfacecolor='none', markersize=7, label=f'Flagged / Trade-off Dominant (N={flagged_count})')
        
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    if all_m0 and all_sd:
        min_m0 = max(min(all_m0) * 0.3, 1e8)
        max_m0 = min(max(all_m0) * 3.0, 1e20)
        min_sd = max(min(all_sd) * 0.3, 1e-3)
        max_sd = min(max(all_sd) * 3.0, 1e4)
        if max_sd / min_sd < 10.0:
            min_sd = min_sd * 0.5
            max_sd = max_sd * 2.0
        ax.set_xlim(min_m0, max_m0)
        ax.set_ylim(min_sd, max_sd)
    else:
        min_sd, max_sd = 1e-2, 1e2
        ax.set_xlim(1e12, 1e16)
        ax.set_ylim(min_sd, max_sd)
        
    # ---- Resolution envelope -------------------------------------------------
    # The band that was fitted sets the corner frequencies that can be measured at all.
    # Above fc = 0.9 fmax (and below fc = 1.1 fmin) the stress drop is a bound, not a
    # measurement, so the corresponding limits are drawn as shaded regions.
    _fmin = float(getattr(inversion_result, "fmin", 0.0) or 0.0)
    _fmax = float(getattr(inversion_result, "fmax", 0.0) or 0.0)
    _phys = getattr(inversion_result, "physics_params", {}) or {}
    _kc = float(_phys.get("kc", 0.37))
    _beta_r = float(_phys.get("beta_radius") or _phys.get("beta", 3500.0))
    if _fmax > 0 and _fmin > 0 and all_m0:
        m0_line = np.logspace(np.log10(ax.get_xlim()[0]), np.log10(ax.get_xlim()[1]), 60)

        def _sd_at_fc(fc):
            r = _kc * _beta_r / fc
            return (7.0 / 16.0) * m0_line / r ** 3 / 1e6

        sd_hi = _sd_at_fc(0.9 * _fmax)      # highest measurable corner -> upper limit
        sd_lo = _sd_at_fc(1.1 * _fmin)      # lowest measurable corner -> lower limit
        ax.plot(m0_line, sd_hi, color='#444444', linestyle='-.', linewidth=1.2, zorder=2,
                label=fr'Resolution limit: $f_c = 0.9\,f_{{max}}$ = {0.9 * _fmax:.0f} Hz')
        ax.fill_between(m0_line, sd_hi, ax.get_ylim()[1], color='#999999', alpha=0.12, zorder=0)
        if sd_lo.max() > ax.get_ylim()[0]:
            ax.plot(m0_line, sd_lo, color='#444444', linestyle=':', linewidth=1.2, zorder=2,
                    label=fr'$f_c = 1.1\,f_{{min}}$ = {1.1 * _fmin:.1f} Hz')
            ax.fill_between(m0_line, ax.get_ylim()[0], sd_lo, color='#999999', alpha=0.12, zorder=0)

    # Draw standard stress-drop reference lines only within the visible y-limits
    ref_sds = [0.01, 0.1, 1.0, 10.0, 100.0]
    for sd in ref_sds:
        if min_sd <= sd <= max_sd:
            ax.axhline(sd, color='#bbbbbb', linestyle=':', linewidth=0.8, zorder=1)
            ax.text(0.98, sd, f'{sd} MPa', color='#777777', fontsize=7.5, 
                    verticalalignment='bottom', horizontalalignment='right',
                    transform=ax.get_yaxis_transform(), zorder=2, clip_on=True)
        
    ax.set_xlabel(r'Seismic Moment $M_0$ (N$\cdot$m)', fontsize=10, fontweight='bold')
    ax.set_ylabel(r'Static Stress Drop $\Delta\sigma$ (MPa)', fontsize=10, fontweight='bold')
    ax.set_title(f'Figure 5: Multi-Event Stress-Drop Scaling — Station {station_id}{ph_suffix}', fontsize=11, fontweight='bold', pad=10)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.6)
    ax.legend(loc='lower right', fontsize=8.5, framealpha=0.85)
    
    fig.tight_layout()
    return fig


# =========================================================================
# Figure 6: Model Comparison (LOO-CV)
# =========================================================================
def plot_fig6_model_comparison(
    loo_df: pd.DataFrame,
    title: str = "Spectral Model Comparison (PSIS-LOO CV)"
) -> plt.Figure:
    """
    Figure 6: Model Comparison via LOO-CV Expected Log Predictive Density (ELPD)
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=150)
    
    if loo_df.empty or "model" not in loo_df.columns:
        ax.text(0.5, 0.5, "No model comparison data available", horizontalalignment='center')
        return fig
        
    models = loo_df["model"].tolist()
    delta_elpd = loo_df["delta_elpd"].tolist()
    se_elpd = loo_df["se_elpd"].tolist()
    
    y_pos = np.arange(len(models))
    colors = ['#2ca02c' if d == 0 else '#1f77b4' for d in delta_elpd]
    
    ax.barh(y_pos, delta_elpd, xerr=se_elpd, align='center', color=colors, alpha=0.8, edgecolor='black', capsize=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=9.5, fontweight='bold')
    ax.invert_yaxis()
    
    ax.set_xlabel(r'$\Delta$ ELPD (Relative to Best Model)', fontsize=10, fontweight='bold')
    ax.set_title(f'Figure 6: {title}', fontsize=11, fontweight='bold', pad=10)
    ax.axvline(0, color='black', linestyle='--', linewidth=1.0)
    ax.grid(True, linestyle='--', alpha=0.6)
    
    fig.tight_layout()
    return fig


# =========================================================================
# Figure 7: Coverage Validation & Calibration
# =========================================================================
def plot_fig7_coverage_validation(
    coverage_df: pd.DataFrame
) -> plt.Figure:
    """
    Figure 7: Bayesian Posterior Coverage Calibration Plot
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=150)
    
    if coverage_df.empty or "nominal_coverage" not in coverage_df.columns:
        ax.text(0.5, 0.5, "No coverage validation data available", horizontalalignment='center')
        return fig
        
    nom = coverage_df["nominal_coverage"].to_numpy()
    obs_fc = coverage_df["observed_fc"].to_numpy()
    se_fc = coverage_df.get("observed_fc_se", np.zeros_like(obs_fc)).to_numpy()
    obs_w0 = coverage_df.get("observed_Omega0", np.zeros_like(nom)).to_numpy()
    obs_sd = coverage_df.get("observed_stress_drop", np.zeros_like(nom)).to_numpy()
    
    ax.plot([0.3, 1.0], [0.3, 1.0], 'k--', linewidth=1.5, label='Ideal Calibration ($y=x$)')
    ax.errorbar(nom, obs_fc, yerr=se_fc, fmt='o-', color='#1f77b4', linewidth=2.0, markersize=7, capsize=4, label=r'Corner Frequency $f_c$')
    ax.plot(nom, obs_w0, 's--', color='#2ca02c', linewidth=1.8, markersize=6, label=r'Displacement Plateau $\Omega_0$')
    ax.plot(nom, obs_sd, '^:', color='#d62728', linewidth=1.8, markersize=6, label=r'Stress Drop $\Delta\sigma$')
    
    ax.set_xlim(0.4, 1.02)
    ax.set_ylim(0.4, 1.05)
    ax.set_xlabel('Nominal Credible Interval Coverage', fontsize=10, fontweight='bold')
    ax.set_ylabel('Empirical Coverage Fraction', fontsize=10, fontweight='bold')
    ax.set_title('Figure 7: Posterior Calibration & Coverage Validation', fontsize=11, fontweight='bold', pad=10)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='lower right', fontsize=8.5, framealpha=0.85)
    
    fig.tight_layout()
    return fig


# =========================================================================
# Figure 8: Isolated Site Response K(f) and kappa_0
# =========================================================================
def plot_fig8_site_response_and_kappa(
    inversion_result: InversionResult,
    phase: Optional[str] = None
) -> plt.Figure:
    """
    Figure 8: Decoupled Site Response K(f) and Near-Surface Attenuation (kappa_0)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)
    
    ph = phase or getattr(inversion_result, "phase", "")
    ph_suffix = f" ({ph})" if ph else ""
    
    f_site = inversion_result.f_site
    K_med = inversion_result.site_amplification_K
    K_p16 = inversion_result.site_amplification_K_p16
    K_p84 = inversion_result.site_amplification_K_p84
    
    if len(f_site) > 0 and len(K_med) == len(f_site):
        ax1.plot(f_site, K_med, color='#1f77b4', linewidth=2.0, label='Median Site Amplification $K(f)$')
        ax1.fill_between(f_site, K_p16, K_p84, color='#1f77b4', alpha=0.25, label=r'$16^{\rm th}-84^{\rm th}$ Percentile Band')
        
        peak_idx = np.argmax(K_med)
        f0 = f_site[peak_idx]
        amp0 = K_med[peak_idx]
        ax1.plot(f0, amp0, marker='v', color='#d62728', markersize=8, label=fr'Resonance $f_0 = {f0:.2f}$ Hz ($K={amp0:.1f}\times$)')
        
    ax1.axhline(1.0, color='black', linestyle='--', alpha=0.7)
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlabel('Frequency (Hz)', fontsize=10, fontweight='bold')
    ax1.set_ylabel('Station residual factor $K(f)$ (relative)', fontsize=10, fontweight='bold')
    ax1.set_title(f'(A) Station Residual Spectrum (relative) — {inversion_result.station_id}{ph_suffix}', fontsize=10.5, fontweight='bold')
    ax1.grid(True, which='both', linestyle='--', alpha=0.6)
    ax1.legend(loc='best', fontsize=8, framealpha=0.85)
    
    pass0_fc = []
    final_fc = []
    pass0_res = inversion_result.pass_0_state.event_results
    final_res = inversion_result.iterations[-1].event_results
    
    for ev_id, ev_f in final_res.items():
        if ev_id in pass0_res:
            pass0_fc.append(pass0_res[ev_id].fc_median)
            final_fc.append(ev_f.fc_median)
            
    if pass0_fc and final_fc:
        max_val = max(max(pass0_fc), max(final_fc)) * 1.2
        min_val = min(min(pass0_fc), min(final_fc)) * 0.8
        
        ax2.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.7, label='1:1 Reference (No Bias)')
        ax2.scatter(pass0_fc, final_fc, color='#2ca02c', edgecolor='black', s=50, zorder=3, label='Recovered Source $f_c$')
        for p0, fn in zip(pass0_fc, final_fc):
            ax2.annotate('', xy=(p0, fn), xytext=(p0, p0),
                         arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.0, alpha=0.6))
                         
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel(r'Pass 0 Apparent $f_c^{(0)}$ (Hz) [Biased]', fontsize=10, fontweight='bold')
    ax2.set_ylabel(r'Final Converged $f_c$ (Hz) [Corrected]', fontsize=10, fontweight='bold')
    _k_lab = r'$\kappa_0$' if getattr(inversion_result, 'kappa0_is_site_only', False) else r'station $t^*$'
    ax2.set_title(fr'(B) $f_c$ Recovery — {_k_lab} = {inversion_result.kappa_0_ms:.1f} ms', fontsize=10.5, fontweight='bold')
    ax2.grid(True, which='both', linestyle='--', alpha=0.6)
    ax2.legend(loc='lower right', fontsize=8, framealpha=0.85)
    
    fig.tight_layout()
    return fig


def plot_fc_residual_vs_distance(inversion_result) -> plt.Figure:
    """
    Corner-frequency residual (magnitude trend removed) versus hypocentral
    distance, before (Pass 0) and after (final) the attenuation correction.
    """
    dd = getattr(inversion_result, "distance_diagnostic", {}) or {}
    pe = dd.get("per_event")
    has_p0 = pe is not None and "lnfc_residual_pass0" in pe
    fig, axes = plt.subplots(1, 2 if has_p0 else 1, figsize=(11.5 if has_p0 else 6.2, 4.6), dpi=150,
                             sharey=True, squeeze=False)
    axes = axes[0]
    if pe is None or len(pe) == 0:
        axes[0].text(0.5, 0.5, dd.get("verdict", "Diagnostic unavailable"), ha="center", va="center",
                     wrap=True, transform=axes[0].transAxes, fontsize=9)
        return fig
    panels = ([("pass0", "Pass 0 (no attenuation correction)", "#d62728", dd.get("pass0"))] if has_p0 else []) + \
             [("final", "Final (attenuation corrected)", "#2ca02c", dd)]
    for ax, (key, title, col, st) in zip(axes, panels):
        x = pe["dist_km"].values
        y = pe[f"lnfc_residual_{key}"].values
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[ok], y[ok], s=36, color=col, edgecolor="black", linewidth=0.5, zorder=3)
        if st is not None and np.isfinite(st.get("c_per_100km", np.nan)) and ok.sum() >= 2:
            c = st["c_per_100km"] / 100.0
            xx = np.linspace(x[ok].min(), x[ok].max(), 50)
            yy = c * (xx - x[ok].mean()) + y[ok].mean()
            ax.plot(xx, yy, "k-", lw=2)
            for lim in (st["ci_low"], st["ci_high"]):
                ax.plot(xx, lim / 100.0 * (xx - x[ok].mean()) + y[ok].mean(), "k--", lw=0.8, alpha=0.6)
            title += (f"\nslope {st['c_per_100km']:+.3f} per 100 km "
                      f"(95% CI {st['ci_low']:+.3f} to {st['ci_high']:+.3f})")
        ax.axhline(0.0, color="grey", lw=0.8, ls=":")
        ax.set_xlabel("Hypocentral distance R (km)", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.grid(True, alpha=0.4, ls="--")
    axes[0].set_ylabel(r"Corner-frequency residual $\ln f_c - (a + b\,M_w)$", fontsize=10, fontweight="bold")
    fig.suptitle(f"Corner-frequency residual vs distance — station {inversion_result.station_id}",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_tstar_vs_distance(inversion_result) -> plt.Figure:
    """
    Figure E. (A) How Q is determined: slope c of ln fc versus distance (at fixed Mw) for
    each trial Q; Q is where c = 0. (B) t* = kappa_0 + R/(Q beta) versus distance with its
    16-84 % band, and the apparent per-event t* from residual slopes (a lower bound when
    fc is fitted freely).
    """
    st_f = inversion_result.iterations[-1]
    pe = getattr(st_f, "attenuation_per_event", None)
    inv = getattr(st_f, "q_invariance", None)
    has_inv = isinstance(inv, dict) and inv.get("status") == "ok"
    fig, axes = plt.subplots(1, 2 if has_inv else 1, figsize=(12 if has_inv else 7.2, 4.8), dpi=150, squeeze=False)
    axes = axes[0]
    if has_inv:
        ax = axes[0]
        qg = np.asarray(inv["q_grid"], float)
        finite = np.isfinite(qg)
        k_idx = int(np.argmin(np.abs(np.asarray(inv["kappa_grid"]) - inv["kappa0"])))
        row = inv["table"][k_idx]
        c = np.asarray(row["c"]); ok = np.asarray(row["ok"]) & finite
        ax.plot(qg[ok], c[ok], "o-", color="#1f77b4", ms=4, label=fr"$\kappa_0$ = {inv['kappa0'] * 1000:.0f} ms")
        if np.any(~ok & finite):
            ax.plot(qg[~ok & finite], c[~ok & finite], "x", color="0.6", label="fc at band edge (excluded)")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(inv["Q"], color="#d62728", lw=2, label=f"Q = {inv['Q']:.0f}")
        if np.isfinite(inv.get("Q_p16", np.nan)):
            ax.axvspan(inv["Q_p16"], inv["Q_p84"], color="#d62728", alpha=0.15, label="bootstrap 16-84 %")
        ax.set_xscale("log")
        ax.set_xlabel("Trial quality factor Q", fontsize=10, fontweight="bold")
        ax.set_ylabel("d ln fc / dR at fixed Mw (per 100 km)", fontsize=10, fontweight="bold")
        ax.set_title("(A) Q from distance invariance of fc", fontsize=10.5, fontweight="bold")
        ax.grid(True, which="both", alpha=0.4, ls="--"); ax.legend(fontsize=8)
    ax = axes[-1]
    if pe is not None and len(pe):
        ax.errorbar(pe["R_km"], pe["t_star_apparent_s"], yerr=pe["t_star_se_s"], fmt="o", ms=4,
                    color="#1f77b4", ecolor="0.7", capsize=2, alpha=0.8,
                    label="apparent t* (residual slope; lower bound)")
    draws = st_f.tstar_regression_samples
    Rmax = float(pe["R_km"].max()) if pe is not None and len(pe) else 300.0
    R = np.linspace(0.0, Rmax * 1.05, 100)
    if draws is not None and len(draws):
        t = draws[:, :1] + draws[:, 1:2] * R[None, :]
        ax.fill_between(R, np.percentile(t, 16, 0), np.percentile(t, 84, 0), color="k", alpha=0.15, lw=0)
        ax.plot(R, np.median(t, 0), "k-", lw=2,
                label=fr"$t^* = \kappa_0 + R/(Q\beta)$: $\kappa_0$ = {st_f.kappa0_s * 1000:.1f} ms, Q = {st_f.q_median:.0f}")
    ax.set_xlabel("Hypocentral distance R (km)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Whole-path attenuation t* (s)", fontsize=10, fontweight="bold")
    ax.set_title(f"({'B' if has_inv else 'A'}) Attenuation vs distance — {inversion_result.station_id}",
                 fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.4, ls="--"); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
