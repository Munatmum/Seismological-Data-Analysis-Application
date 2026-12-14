"""
Source Parameters Module
Comprehensive Earthquake Source Parameter Workflow:
- Waveform Ingestion (SAC / Data Processing stream)
- Multi-Motion Amplitude Spectral Extraction (Displacement, Velocity, Acceleration)
- Flexible Arrival & Coda Windowing (Pick Markers, Fixed Duration, Adaptive S-P, Full Coda)
- Station RMS Compositing
- Inspection Results & Multi-Motion Diagnostics
- 🔬 Iterative Bayesian Source Parameter Estimation (IB-SPE)
- 🧠 AI Quality Control & Parameter Prediction Dashboard
"""

from __future__ import annotations
import os
import tempfile
import shutil
import io
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import streamlit as st

# Local module imports
from modules.source_params.spectral import (
    get_motion_config,
    one_sided_amp_spectrum,
    taper_frac_for_duration,
    convert_spectrum_domain,
    apply_spectral_plot_style
)
from modules.source_params.waveform_io import load_corrected_traces
from modules.source_params.windowing import (
    TAPER_SECONDS,
    compute_snr_weights,
    extract_spectra,
)
from modules.source_params.composite import compute_station_composites
from modules.ibspe.ui import render_ibspe_tab

# Optional AI / ML dependencies
try:
    from sklearn.ensemble import IsolationForest, RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False


# =============================================================================
# Helper Utilities & Plot Download
# =============================================================================

def _figure_bytes(cache_key, make_fig) -> Dict[str, bytes]:
    """PNG (150 dpi) and vector PDF of a figure, drawn once and kept in the
    session.  The figure is drawn again only when ``cache_key`` changes (new
    spectra, another trace, motion type or SNR threshold), so interaction
    elsewhere on the page does not redraw or re-encode the spectrum plots."""
    cache = st.session_state.setdefault("_spectra_fig_cache", {})
    if cache_key not in cache:
        fig = make_fig()
        try:
            b_png, b_pdf = io.BytesIO(), io.BytesIO()
            fig.savefig(b_png, format="png", bbox_inches="tight", dpi=150)
            fig.savefig(b_pdf, format="pdf", bbox_inches="tight")
        finally:
            plt.close(fig)
        if len(cache) > 40:                     # keep the session small
            cache.clear()
        cache[cache_key] = {"png": b_png.getvalue(), "pdf": b_pdf.getvalue()}
    return cache[cache_key]


def _spectra_key(kind: str, phase: str, specs, idx=None):
    """Cache key that changes when the spectra or the display settings do."""
    ss = st.session_state
    return (kind, phase, id(specs), len(specs or []), ss.get("motion_type"),
            ss.get("snr_threshold"), idx)


def download_bytes_buttons(figb: Dict[str, bytes], filename: str, label: str, key: str):
    """PNG and PDF download buttons for bytes made by ``_figure_bytes``."""
    stem = filename[:-4] if filename.endswith(".png") else filename
    col1, col2 = st.columns(2)
    col1.download_button(label=f"{label} (PNG)", data=figb["png"], file_name=f"{stem}.png",
                         mime="image/png", key=f"{key}_png")
    col2.download_button(label=f"{label} (PDF)", data=figb["pdf"], file_name=f"{stem}.pdf",
                         mime="application/pdf", key=f"{key}_pdf")


def download_figure_button(fig: plt.Figure, filename: str, label: str = "📥 Download", key: Optional[str] = None):
    """Render clean download buttons for a matplotlib figure in both PNG and Vector PDF formats."""
    col1, col2 = st.columns(2)
    with col1:
        buf_png = io.BytesIO()
        fig.savefig(buf_png, format="png", bbox_inches="tight", dpi=150)
        buf_png.seek(0)
        png_fname = filename if filename.endswith(".png") else f"{filename}.png"
        st.download_button(
            label=f"{label} (PNG)",
            data=buf_png.getvalue(),
            file_name=png_fname,
            mime="image/png",
            key=f"{key}_png" if key else None
        )
    with col2:
        buf_pdf = io.BytesIO()
        fig.savefig(buf_pdf, format="pdf", bbox_inches="tight")
        buf_pdf.seek(0)
        pdf_fname = filename.replace(".png", ".pdf") if filename.endswith(".png") else f"{filename}.pdf"
        st.download_button(
            label=f"{label} (PDF)",
            data=buf_pdf.getvalue(),
            file_name=pdf_fname,
            mime="application/pdf",
            key=f"{key}_pdf" if key else None
        )


def create_all_individual_spectra_pdf(
    freqs_list: List[np.ndarray],
    specs_list: List[np.ndarray],
    noise_specs_list: Optional[List[Optional[np.ndarray]]],
    trace_names: List[str],
    motion_type: str = "Velocity",
    phase: str = "P",
    snr_threshold: float = 2.0,
    dpi: int = 150
) -> bytes:
    """
    Generate in-memory multi-page PDF containing spectral inspection plots for all individual traces.
    Vectorized rendering ensures fast execution, minimal memory overhead, and publication quality.
    """
    pdf_buffer = io.BytesIO()
    with PdfPages(pdf_buffer) as pdf_doc:
        for idx, (f, s, name) in enumerate(zip(freqs_list, specs_list, trace_names)):
            noise_s = noise_specs_list[idx] if noise_specs_list and idx < len(noise_specs_list) else None
            fig = plot_single_trace_spectrum(
                f, s, noise_s, name,
                motion_type=motion_type,
                snr_threshold=snr_threshold
            )
            pdf_doc.savefig(fig, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()




# =============================================================================
# AI Quality Control & ML Prediction (Lazy Initialized)
# =============================================================================

class SeismicAIAssistant:
    def __init__(self):
        self.quality_model = None
        self.quality_history = []
        self.spectral_features = []
        self._initialized = False

    def _ensure_model(self):
        if not self._initialized and AI_AVAILABLE:
            try:
                self.quality_model = IsolationForest(contamination=0.1, random_state=42)
                self._initialized = True
            except Exception as e:
                print(f"AI quality model init error: {e}")

    def assess_trace_quality(self, trace, trace_name: str) -> Dict[str, Any]:
        """Trace quality assessment."""
        quality_score = 100
        issues = []
        try:
            data = trace.data
            snr = self.calculate_snr(data)
            if snr < 3.0:
                issues.append(f"Low SNR: {snr:.1f} dB")
                quality_score -= 30
            elif snr < 6.0:
                issues.append(f"Moderate SNR: {snr:.1f} dB")
                quality_score -= 15

            if np.any(np.abs(data) > 0.95 * np.max(np.abs(data))):
                if np.sum(np.abs(data) > 0.95 * np.max(np.abs(data))) > 10:
                    issues.append("Possible clipping detected")
                    quality_score -= 40

            drift = np.abs(np.mean(data[-100:]) - np.mean(data[:100])) / (np.std(data) + 1e-12)
            if drift > 2.0:
                issues.append(f"Baseline drift: {drift:.1f}σ")
                quality_score -= 20

            quality_score = max(0, min(100, quality_score))
            report = {
                "trace_name": trace_name,
                "quality_score": quality_score,
                "snr": snr,
                "issues": issues,
                "passed": quality_score >= 60,
                "sampling_rate": trace.stats.sampling_rate,
                "npts": len(data)
            }
            self.quality_history.append(report)
            return report
        except Exception as e:
            return {
                "trace_name": trace_name,
                "quality_score": 0,
                "snr": 0,
                "issues": [f"Quality assessment failed: {str(e)}"],
                "passed": False
            }

    def calculate_snr(self, data: np.ndarray) -> float:
        """Estimate signal-to-noise ratio in decibels."""
        try:
            n = len(data)
            noise_window = data[:max(int(n * 0.1), 10)]
            signal_window = data[int(n * 0.2):int(n * 0.6)]
            noise_rms = np.sqrt(np.mean(noise_window ** 2))
            signal_rms = np.sqrt(np.mean(signal_window ** 2))
            if noise_rms == 0:
                return 50.0
            return 20.0 * np.log10(max(signal_rms / noise_rms, 1e-6))
        except Exception:
            return 0.0

    def detect_anomalous_spectra(self, frequencies: np.ndarray, spectra: List[np.ndarray]) -> Dict[str, Any]:
        """Detect spectral outliers."""
        self._ensure_model()
        # 'is None', not 'not model': newer scikit-learn gives ensembles a __len__
        # that fails on an unfitted model ('no attribute estimators_')
        if not AI_AVAILABLE or self.quality_model is None or len(spectra) < 4:
            return {"anomalies_detected": False, "anomalous_indices": [], "scores": []}
        try:
            # shape features: each spectrum on a common log-frequency grid, log10
            # amplitude with its own median removed (so overall size is ignored)
            # one frequency array for all spectra, or one per spectrum
            per = (isinstance(frequencies, (list, tuple)) and len(frequencies) == len(spectra)
                   and all(np.ndim(x) == 1 for x in frequencies))
            flist = ([np.asarray(x, dtype=float) for x in frequencies] if per
                     else [np.asarray(frequencies, dtype=float)] * len(spectra))
            lo = max(max(x[x > 0].min() for x in flist), 0.05)
            hi = min(x.max() for x in flist)
            if not hi > lo:
                return {"anomalies_detected": False, "anomalous_indices": [], "scores": []}
            grid = np.logspace(np.log10(lo), np.log10(hi), 40)
            feats = []
            for f, sp in zip(flist, spectra):
                sp = np.asarray(sp, dtype=float)
                ff = f[:len(sp)] if len(sp) <= len(f) else np.linspace(f.min(), f.max(), len(sp))
                ok = (ff > 0) & (sp > 0) & np.isfinite(sp)
                v = np.interp(np.log10(grid), np.log10(ff[ok]), np.log10(sp[ok]))
                feats.append(v - np.median(v))
            features = np.array(feats)
            # contamination="auto": flag what is unusual in this set, rather than
            # a fixed share of the spectra
            self.quality_model = IsolationForest(contamination="auto", random_state=42)
            preds = self.quality_model.fit_predict(features)
            scores = self.quality_model.score_samples(features)
            anom_idx = [i for i, p in enumerate(preds) if p == -1]
            return {
                "anomalies_detected": len(anom_idx) > 0,
                "anomalous_indices": anom_idx,
                "scores": scores.tolist()
            }
        except Exception:
            return {"anomalies_detected": False, "anomalous_indices": [], "scores": []}


class MLSourcePredictor:
    """
    Source parameters from a 1-D CNN deep ensemble (modules/ml/source_params).

    The networks were trained on synthetic Brune spectra with path attenuation,
    site terms, scatter and noise-limited bands, and predict log10 Omega0,
    log10 fc and t* with an uncertainty for each station composite.  M0, Mw,
    radius and stress drop then follow from the same physics the IB-SPE tab
    uses (modules/ibspe/models.compute_source_physics), with the uncertainty
    propagated by Monte Carlo.  Inference needs NumPy only.
    """

    def __init__(self):
        self.model = None
        self.prediction_history: List[Dict[str, Any]] = []
        self.last_rows: List[Dict[str, Any]] = []
        self.last_event: Dict[str, Any] = {}
        self.last_comps: List[Dict[str, Any]] = []

    def load(self):
        if self.model is None:
            from modules.ml.source_params.model import load_source_params_model
            self.model = load_source_params_model()
        return self.model

    def predict_composites(self, composites, motion: str, fmin=None, fmax=None,
                           **physics) -> List[Dict[str, Any]]:
        from modules.ml.source_params.model import network_average
        model = self.load()
        if not model.is_available():
            raise RuntimeError(model.error)
        rows = model.predict_composites(composites, motion=motion, fmin=fmin, fmax=fmax,
                                        **physics)
        self.last_rows = rows
        self.last_comps = list(composites)
        self.last_event = network_average(rows)
        for r in rows:
            if r.get("ok"):
                self.prediction_history.append({
                    "station": r["station"], "event": r["event_id"], "phase": r["phase"],
                    "Mw": round(r["Mw"], 2),
                    "Mw 16–84": f"{r['Mw_p16']:.2f}–{r['Mw_p84']:.2f}",
                    "fc (Hz)": round(r["fc_hz"], 2),
                    "σ log10 fc": round(r["sd_log10_fc"], 2),
                    "t* (s)": round(r["tstar_s"], 4),
                    "σ t*": round(r["sd_tstar_s"], 4),
                    "Δσ (MPa)": round(r["stress_drop_mpa"], 2),
                    "Δσ 16–84": f"{r['stress_drop_p16']:.2f}–{r['stress_drop_p84']:.2f}",
                    "fc outside band": r["fc_outside_band"],
                    "method": r["method"],
                })
        return rows


class RealTimeAIMonitor:
    def __init__(self):
        self.steps = []

    def log_processing_step(self, step_name: str, success: bool = True, details: str = ""):
        self.steps.append({
            "step": step_name,
            "success": success,
            "details": details,
            "time": datetime.now().strftime("%H:%M:%S")
        })


def get_ai_assistant() -> SeismicAIAssistant:
    if 'ai_assistant' not in st.session_state:
        st.session_state.ai_assistant = SeismicAIAssistant()
    return st.session_state.ai_assistant


def get_ml_predictor() -> MLSourcePredictor:
    # an instance left in the session by an older version of this page lacks
    # the CNN methods: replace it
    if not hasattr(st.session_state.get('ml_predictor'), 'predict_composites'):
        st.session_state.ml_predictor = MLSourcePredictor()
    return st.session_state.ml_predictor


def get_ai_monitor() -> RealTimeAIMonitor:
    if 'ai_monitor' not in st.session_state:
        st.session_state.ai_monitor = RealTimeAIMonitor()
    return st.session_state.ai_monitor



# =============================================================================
# Plotting & Visualization Modules
# =============================================================================

def render_waveform_stack_paged(phase: str, win_duration: float) -> None:
    """Draw the raw-vs-processed waveform stack a page at a time.

    The stack is paged, because one figure for every trace exceeds image size
    limits for large data sets; the full set can be downloaded as a multi-page PDF.
    """
    traces = st.session_state.traces or []
    raw = st.session_state.raw_traces or []
    n = len(traces)
    if n == 0:
        return
    key = phase.lower()
    c1, c2, c3 = st.columns([1, 1, 2])
    per_page = int(c1.selectbox("Traces per page", [10, 20, 30, 40], index=1,
                                key=f"stack_pp_{key}"))
    n_pages = max(1, int(np.ceil(n / per_page)))
    page = int(c2.number_input(f"Page (of {n_pages})", 1, n_pages, 1, 1,
                               key=f"stack_page_{key}"))
    i0, i1 = (page - 1) * per_page, min(n, page * per_page)
    c3.caption(f"Showing traces {i0 + 1}–{i1} of {n}.")

    def _fig(a, b):
        return plot_seismograms_with_window(
            traces[a:b], raw[a:b] if len(raw) == n else raw,
            phase=phase, win_duration=win_duration,
            window_mode=st.session_state.window_mode,
            pre_pad_s=st.session_state.pre_pad_s,
            motion_type=st.session_state.motion_type,
            output_dir=st.session_state.output_dir)

    with st.spinner(f"Rendering {phase}-waveform stack (page {page})..."):
        fig = _fig(i0, i1)
    if fig is None:
        return
    st.pyplot(fig, dpi=100)
    download_figure_button(fig, f"{key}_waveforms_stack_p{page}.png",
                           f"📥 Download this page", key=f"dl_{key}_wave_stack_{page}")
    plt.close(fig)

    if n_pages > 1 and st.button(f"Build a PDF of all {n_pages} pages",
                                 key=f"stack_pdf_btn_{key}"):
        buf = io.BytesIO()
        with st.spinner("Rendering every page..."):
            with PdfPages(buf) as pdf:
                for k in range(n_pages):
                    f = _fig(k * per_page, min(n, (k + 1) * per_page))
                    if f is not None:
                        pdf.savefig(f, bbox_inches="tight")
                        plt.close(f)
        st.download_button(f"📥 Download all {n} traces (PDF)", buf.getvalue(),
                           file_name=f"{key}_waveforms_stack_all.pdf",
                           mime="application/pdf", key=f"stack_pdf_dl_{key}")


def plot_seismograms_with_window(
    traces,
    raw_traces,
    phase: str = 'P',
    win_duration: float = 2.0,
    window_mode: Optional[str] = None,
    pre_pad_s: Optional[float] = None,
    sp_ratio: Optional[float] = None,
    motion_type: str = "Velocity",
    output_dir: str = "plots"
) -> Optional[plt.Figure]:
    """
    Plot dual-column waveform stack comparing Raw data (left) vs Preprocessed data (right)
    with highlighted phase extraction windows and exact window timing in legends and titles.
    """
    os.makedirs(output_dir, exist_ok=True)
    if not traces:
        return None

    cfg = get_motion_config(motion_type)
    n_traces = len(traces)
    fig, axes = plt.subplots(n_traces, 2, figsize=(20, max(4, n_traces * 1.85)), sharex=False)
    if n_traces == 1:
        axes = np.array([axes])

    # Preprocessed waveform line color: Red for P-wave, Blue for S-wave
    proc_line_color = '#B91C1C' if phase == 'P' else '#0284C7'
    # Window highlight and arrival line: Blue for P-wave, Red for S-wave for visual contrast
    color = '#0284C7' if phase == 'P' else '#DC2626'
    span_color = '#93C5FD' if phase == 'P' else '#FCA5A5'

    def get_coords(trace):
        if hasattr(trace.stats, 'sac') and trace.stats.sac:
            stla = getattr(trace.stats.sac, 'stla', None)
            stlo = getattr(trace.stats.sac, 'stlo', None)
            if stla is not None and stlo is not None:
                return f"({stla:.2f}, {stlo:.2f})"
        return "N/A"

    # Map raw_traces by fname and basename for guaranteed 1-to-1 event alignment
    raw_map = {}
    for r_item in (raw_traces or []):
        if isinstance(r_item, tuple) and len(r_item) >= 2:
            r_tr, r_fn = r_item[0], r_item[1]
            raw_map[r_fn] = r_tr
            raw_map[os.path.basename(r_fn)] = r_tr
            if "(" in r_fn and ")" in r_fn:
                inner = r_fn[r_fn.find("(") + 1 : r_fn.rfind(")")].strip()
                raw_map[inner] = r_tr

    for i, (tr, fname, dist) in enumerate(traces):
        ax_raw = axes[i, 0]
        ax_proc = axes[i, 1]

        # Retrieve exact matching raw trace for this specific preprocessed waveform
        raw_tr = raw_map.get(fname)
        if raw_tr is None and "(" in fname and ")" in fname:
            inner = fname[fname.find("(") + 1 : fname.rfind(")")].strip()
            raw_tr = raw_map.get(inner)
        if raw_tr is None:
            raw_tr = raw_map.get(os.path.basename(fname))
        if raw_tr is None and raw_traces and i < len(raw_traces):
            raw_tr = raw_traces[i][0] if isinstance(raw_traces[i], tuple) else raw_traces[i]
        if raw_tr is None:
            raw_tr = tr

        times = tr.times()
        raw_times = raw_tr.times()
        sac_hdr = getattr(raw_tr.stats, 'sac', None) or getattr(tr.stats, 'sac', None)
        b = getattr(sac_hdr, 'b', 0.0) if sac_hdr else 0.0

        if phase == 'P':
            t_start = getattr(sac_hdr, 'a', None) if sac_hdr else None
            t_end = getattr(sac_hdr, 'f', None) if sac_hdr else None
            pick_code = 'a'
        else:
            t_start = getattr(sac_hdr, 't0', None) if sac_hdr else None
            t_end = getattr(sac_hdr, 't1', None) or getattr(sac_hdr, 'f', None) if sac_hdr else None
            pick_code = 't0'

        if t_start is None and sac_hdr:
            t_start = getattr(sac_hdr, 't0' if phase == 'P' else 'a', None)

        t_p = getattr(sac_hdr, 'a', None) if sac_hdr else None
        t_s = getattr(sac_hdr, 't0', None) if sac_hdr else None
        sp_time = (t_s - t_p) if (t_p is not None and t_s is not None and t_s > t_p) else None

        pad = pre_pad_s if pre_pad_s is not None else 0.1
        if t_start is not None:
            pick_rel = t_start - b
            win_start_rel = max(0.0, pick_rel - pad)
        else:
            pick_rel = None
            win_start_rel = 0.0

        mode_str = str(window_mode or 'Fixed Duration from Arrival').lower()
        if "pick" in mode_str or "marker" in mode_str:
            if t_start is not None and t_end is not None and t_end > t_start:
                win_end_rel = max(win_start_rel + 0.1, t_end - b)
            else:
                win_end_rel = win_start_rel + (win_duration + pad)
        elif "adaptive" in mode_str:
            if phase == 'P' and sp_time is not None:
                eff_dur = min(win_duration, (sp_ratio or 0.8) * sp_time)
                win_end_rel = win_start_rel + eff_dur + pad
            elif phase == 'S' and sp_time is not None:
                eff_dur = max(win_duration, 1.2 * sp_time)
                win_end_rel = win_start_rel + eff_dur + pad
            else:
                win_end_rel = win_start_rel + (win_duration + pad)
        elif "coda" in mode_str or "full" in mode_str:
            if t_end is not None and t_end > t_start:
                win_end_rel = max(win_start_rel + 0.1, t_end - b)
            else:
                win_end_rel = float(raw_times[-1]) if len(raw_times) > 0 else (win_start_rel + win_duration)
        else:
            win_end_rel = win_start_rel + (win_duration + pad)

        win_dur_actual = max(0.1, win_end_rel - win_start_rel)
        wmode_name = window_mode or "Fixed Duration from Arrival"

        # -------------------------------------------------------------
        # Left Subplot: Raw Waveform
        # -------------------------------------------------------------
        ax_raw.plot(raw_times, raw_tr.data, color='#1E293B', lw=0.6, label="Raw Data")
        if pick_rel is not None:
            ax_raw.axvspan(win_start_rel, win_end_rel, color=span_color, alpha=0.35, label=f"{phase}-Extraction Window ({win_dur_actual:.2f}s)")
            ax_raw.axvline(pick_rel, color=color, linestyle='--', lw=1.2, label=f"Arrival Pick ({pick_code})")

        ax_raw.set_ylabel("Counts", fontsize=8.5)
        ax_raw.set_xlabel("Time from Trace Start (s)", fontsize=8.5)
        ax_raw.set_title(
            f"Raw: {fname} | Dist: {dist:.1f} km | {phase}-Win: {win_dur_actual:.2f}s [{wmode_name}]",
            fontsize=9.5,
            fontweight='bold',
            loc='left'
        )
        ax_raw.grid(True, linestyle=':', alpha=0.55)
        ax_raw.tick_params(labelsize=8)
        if i == 0:
            ax_raw.legend(loc='upper right', fontsize=7.5, framealpha=0.85)

        # -------------------------------------------------------------
        # Right Subplot: Preprocessed Waveform
        # -------------------------------------------------------------
        ax_proc.plot(times, tr.data, color=proc_line_color, lw=0.6, label="Deconvolved")
        if pick_rel is not None:
            ax_proc.axvspan(win_start_rel, win_end_rel, color=span_color, alpha=0.35, label=f"{phase}-Window [{win_start_rel:.2f}s, {win_end_rel:.2f}s]")
            ax_proc.axvline(pick_rel, color=color, linestyle='--', lw=1.2)

        loc_str = get_coords(tr)
        ax_proc.set_ylabel(f"{motion_type} ({cfg['time_unit']})", fontsize=8.5)
        ax_proc.set_xlabel("Time from Trace Start (s)", fontsize=8.5)
        ax_proc.set_title(
            f"Preprocessed: {fname} | Loc: {loc_str} | Bounds: [{win_start_rel:.2f}s, {win_end_rel:.2f}s]",
            fontsize=9.5,
            fontweight='bold',
            loc='left'
        )
        ax_proc.grid(True, linestyle=':', alpha=0.55)
        ax_proc.tick_params(labelsize=8)
        if i == 0:
            ax_proc.legend(loc='upper right', fontsize=7.5, framealpha=0.85)

    plt.tight_layout()
    return fig


def plot_all_individual_spectra(
    freqs_list: List[np.ndarray],
    spectra: List[np.ndarray],
    motion_type: str = "Velocity",
    phase: str = "P",
    output_dir: str = "plots"
) -> plt.Figure:
    """Plot overlay of all extracted individual spectra with proper frequency-domain units."""
    os.makedirs(output_dir, exist_ok=True)
    cfg = get_motion_config(motion_type)

    fig, ax = plt.subplots(figsize=(7, 5))
    min_len = min(len(f) for f in freqs_list)

    from matplotlib.collections import LineCollection
    segs = [np.column_stack((np.asarray(f_arr[:min_len], float),
                             np.asarray(s_arr[:min_len], float)))
            for f_arr, s_arr in zip(freqs_list, spectra)]
    ax.add_collection(LineCollection(segs, colors='#334155', alpha=0.4, linewidths=0.6))
    ax.autoscale_view()

    apply_spectral_plot_style(ax, [s[:min_len] for s in spectra])
    ax.set_xlabel("Frequency (Hz)", fontsize=11)
    ax.set_ylabel(cfg["fas_label"], fontsize=11)
    ax.set_title(f"Extracted {phase}-Wave Spectra Overlay ({motion_type})", fontsize=12, fontweight='bold')
    plt.tight_layout()
    return fig


def _full_spectra(phase: str):
    """Frequencies and spectra over the whole band, one pair per trace.

    The SNR-masked spectra (``all_<phase>_specs``) keep only the frequencies
    above the SNR threshold, while the noise spectra cover the whole band; the
    inspector and its PDF need both on the same frequencies, so they use the
    unmasked spectra, which the SNR panel then classifies.
    """
    ss = st.session_state
    k = phase.lower()
    fu = ss.get(f"all_{k}_freqs_unmasked") or []
    su = ss.get(f"all_{k}_specs_unmasked") or []
    fm = ss.get(f"all_{k}_freqs") or []
    sm = ss.get(f"all_{k}_specs") or []
    if len(fu) == len(su) == len(sm) and len(su):
        return list(fu), list(su)
    return list(fm), list(sm)


def plot_single_trace_spectrum(
    freqs: np.ndarray,
    spec: np.ndarray,
    noise_spec: Optional[np.ndarray],
    fname: str,
    motion_type: str = "Velocity",
    snr_threshold: float = 2.0
) -> plt.Figure:
    """Detailed visual inspection of a single trace spectrum vs its noise floor."""
    cfg = get_motion_config(motion_type)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

    valid = (freqs > 0) & (spec > 0)
    f_val = freqs[valid]
    s_val = spec[valid]

    # Subplot 1: Signal & Noise Spectrum
    ax1.plot(f_val, s_val, color='#1E40AF', lw=1.2, label=f"Signal Spectrum ({cfg['fas_unit']})")
    if noise_spec is not None and len(noise_spec) == len(freqs):
        n_val = noise_spec[valid]
        ax1.plot(f_val, n_val, color='#94A3B8', lw=1.0, linestyle='--', label=f"Pre-Arrival Noise Floor ({cfg['fas_unit']})")

    apply_spectral_plot_style(ax1, s_val)
    ax1.set_aspect('auto')          # fill the panel; the SNR panel shares its x axis
    ax1.set_ylabel(cfg["fas_label"], fontsize=10)
    ax1.set_title(f"Spectral Extraction Inspection: {fname}", fontsize=11, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=8)

    # Subplot 2: SNR Curve
    if noise_spec is not None and len(noise_spec) == len(freqs):
        snr = np.divide(s_val, np.maximum(noise_spec[valid], 1e-30))
        ax2.plot(f_val, snr, color='#059669', lw=1.0, label="SNR")
        ax2.axhline(snr_threshold, color='#DC2626', linestyle=':', lw=1.2, label=f"Threshold ({snr_threshold})")
        ax2.set_yscale('log')
        ax2.set_ylabel("SNR", fontsize=9)
        ax2.legend(loc='upper right', fontsize=8)

    ax2.set_xscale('log')
    ax2.set_xlabel("Frequency (Hz)", fontsize=10)
    ax2.grid(True, which='both', linestyle=':', alpha=0.5)

    plt.tight_layout()
    return fig


# =============================================================================
# AI Dashboard Visualizations (Tab 4)
# =============================================================================

def _ml_physics_from_state() -> Dict[str, float]:
    """Physical constants for converting CNN spectral parameters to source parameters."""
    ss = st.session_state
    return {
        "rho": float(ss.get("ml_rho", 2700.0)),
        "beta": float(ss.get("ml_beta", 3500.0)),
        "alpha": float(ss.get("ml_alpha", 6000.0)),
        "free_surface": float(ss.get("ml_free_surface", 2.0)),
    }


def _plot_cnn_fit(row, comp, motion, show_as="Displacement"):
    """Station composite with the CNN's Brune model and its band.

    The CNN always fits the DISPLACEMENT spectrum (the composite is converted
    from the extracted domain first).  ``show_as`` only changes the display:
    "Displacement" shows what the network fitted; any other value shows data and
    model in the extracted domain (velocity or acceleration), with the model
    multiplied by (2 pi f)^n.
    """
    f = np.asarray(comp["frequency_axis"], float)
    a = np.asarray(comp["composite_spectrum"], float)
    w = 2 * np.pi * np.maximum(f, 1e-6)
    m = motion.lower()
    n_ext = 0 if m.startswith("disp") else (2 if m.startswith("acc") else 1)
    disp = a / w ** n_ext
    n_show = 0 if str(show_as).lower().startswith("disp") else n_ext
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.loglog(f, disp * w ** n_show, color="0.35", lw=1.0, label="observed composite")
    ff = np.logspace(np.log10(max(f.min(), 0.05)), np.log10(f.max()), 300)
    model = row["omega0"] / (1 + (ff / row["fc_hz"]) ** 2) * np.exp(-np.pi * ff * row["tstar_s"])
    ax.loglog(ff, model * (2 * np.pi * ff) ** n_show, color="#c0392b", lw=2.0,
              label=f"CNN: fc {row['fc_hz']:.2f} Hz, t* {row['tstar_s']:.3f} s")
    lo = 10 ** (row["log10_fc"] - row["sd_log10_fc"])
    hi = 10 ** (row["log10_fc"] + row["sd_log10_fc"])
    ax.axvspan(lo, hi, color="#c0392b", alpha=0.12, label="fc ± 1σ")
    ax.axvspan(*row["band_hz"], color="#2c7fb8", alpha=0.05, label="band seen by the CNN")
    ax.set_xlabel("Frequency (Hz)")
    ylab = {0: "Displacement amplitude (m·s)", 1: "Velocity amplitude (m)",
            2: "Acceleration amplitude (m/s)"}[n_show]
    ax.set_ylabel(ylab)
    ax.set_title(f"{row['station']} {row['phase']} — {row['event_id']}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def _cnn_table(rows):
    """One table row per successful prediction, built from the rows shown."""
    out = []
    for r in rows:
        if not r.get("ok"):
            continue
        out.append({
            "station": r["station"], "event": r["event_id"], "phase": r["phase"],
            "dist (km)": round(r.get("distance_km", np.nan), 1),
            "Mw": round(r["Mw"], 2),
            "Mw 16–84": f"{r['Mw_p16']:.2f}–{r['Mw_p84']:.2f}",
            "fc (Hz)": round(r["fc_hz"], 2),
            "σ log10 fc": round(r["sd_log10_fc"], 2),
            "t* (s)": round(r["tstar_s"], 4),
            "σ t*": round(r["sd_tstar_s"], 4),
            "Δσ (MPa)": round(r["stress_drop_mpa"], 2),
            "Δσ 16–84": f"{r['stress_drop_p16']:.2f}–{r['stress_drop_p84']:.2f}",
            "M0 (N m)": f"{r['M0']:.3e}",
            "M0 16–84": f"{r['M0_p16']:.3e}–{r['M0_p84']:.3e}",
            "radius (m)": round(r["radius_m"], 1),
            "radius 16–84": f"{r['radius_p16']:.1f}–{r['radius_p84']:.1f}",
            "Ω0": f"{r['omega0']:.3e}",
            "σ log10 Ω0": round(r["sd_log10_omega0"], 3),
            "fc outside band": r["fc_outside_band"],
        })
    return pd.DataFrame(out)


def _event_tag(event_id):
    parts = str(event_id).split("_")
    return parts[1] if len(parts) >= 3 else str(event_id)


def create_ai_dashboard():
    """AI Quality Control and ML Prediction Dashboard."""
    st.header("🧠 AI Analysis Dashboard")
    ai_tab1, ai_tab2, ai_tab3, ai_tab4, ai_tab5 = st.tabs([
        "Quality Assessment", "Anomaly Detection", "ML Predictions",
        "Processing Monitor", "AI Summary"
    ], key="sp_ai_tabs")

    assistant = get_ai_assistant()
    predictor = get_ml_predictor()
    monitor = get_ai_monitor()

    with ai_tab1:
        st.subheader("Waveform Quality Assessment")
        if assistant.quality_history:
            df_q = pd.DataFrame(assistant.quality_history)
            st.dataframe(df_q, use_container_width=True)
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric("Average Quality Score", f"{df_q['quality_score'].mean():.1f} / 100")
            with col_m2:
                st.metric("Passed Traces", f"{df_q['passed'].sum()} / {len(df_q)}")
        else:
            st.info("Run AI Quality Check from the sidebar to populate quality assessments.")

    with ai_tab2:
        st.subheader("Spectral Anomaly Detection")
        # Each phase is screened on its own, as soon as its spectra exist, and
        # every spectrum on its own frequencies (the SNR mask differs per trace).
        _any = False
        for _ph in ("P", "S"):
            _k = _ph.lower()
            _specs = st.session_state.get(f"all_{_k}_specs") or []
            if not _specs:
                continue
            _any = True
            _freqs = st.session_state.get(f"all_{_k}_freqs") or []
            _comp = st.session_state.get(f"all_{_k}_composite_traces") or []
            _names = ([str(t[1]) for t in _comp] if len(_comp) == len(_specs)
                      else [f"trace {i}" for i in range(len(_specs))])
            st.markdown(f"**{_ph}-wave spectra ({len(_specs)})**")
            if len(_specs) < 4:
                st.info("At least four spectra are needed to compare their shapes.")
                continue
            res = assistant.detect_anomalous_spectra(_freqs, _specs)
            if res.get("anomalies_detected"):
                st.warning(f"{len(res['anomalous_indices'])} of {len(_specs)} spectra have an "
                           "unusual shape compared with the others:")
                st.write(", ".join(_names[i] for i in res["anomalous_indices"] if i < len(_names)))
            else:
                st.success("No spectrum differs markedly in shape from the others.")
        if not _any:
            st.info("Extract P or S spectra in the Analysis tab first.")

    with ai_tab3:
        st.subheader("ML Source Parameters — 1-D CNN ensemble")
        st.caption(
            "An ensemble of 1-D convolutional networks, trained on synthetic Brune spectra "
            "(path t*, site terms, scatter, noise-limited bands), reads each station composite as "
            "displacement on a fixed log-frequency grid and predicts log10 Ω₀, log10 fc and "
            "t* with an uncertainty. M₀, Mw, radius and Δσ follow from the same physics as "
            "the IB-SPE tab. Compare with IB-SPE before relying on either.")
        c1, c2, c3, c4 = st.columns(4)
        c1.number_input("Density ρ (kg/m³)", value=2700.0, step=100.0, key="ml_rho")
        c2.number_input("S velocity β (m/s)", value=3500.0, step=100.0, key="ml_beta")
        c3.number_input("P velocity α (m/s)", value=6000.0, step=100.0, key="ml_alpha")
        c4.number_input("Free-surface factor", value=2.0, step=0.1, key="ml_free_surface")
        comps = (st.session_state.get('s_composites') or []) + \
                (st.session_state.get('p_composites') or [])
        if st.button("Run CNN on station composites", disabled=not comps, key="ml_run_tab"):
            try:
                predictor.predict_composites(
                    comps, motion=st.session_state.motion_type,
                    fmin=st.session_state.f_min, fmax=st.session_state.f_max,
                    **_ml_physics_from_state())
            except Exception as exc:                          # noqa: BLE001
                st.error(f"ML prediction unavailable: {exc}")
        if not comps:
            st.info("Compute station composites in the Analysis tab first.")
        rows_all = predictor.last_rows
        comps_all = getattr(predictor, "last_comps", None) or comps
        if rows_all and len(comps_all) != len(rows_all):
            comps_all = comps        # composites recomputed since the run
        if rows_all:
            phases = [p for p in ("S", "P") if any(r.get("phase") == p for r in rows_all)]
            ph = st.radio("Phase", phases, horizontal=True, key="ml_phase_sel") \
                if len(phases) > 1 else phases[0]
            sel = [(r, c) for r, c in zip(rows_all, comps_all) if r.get("phase") == ph]
            rows = [r for r, _ in sel]
            good = [r for r in rows if r.get("ok")]
            events = sorted({_event_tag(r["event_id"]) for r in good})
            stations = sorted({r["station"] for r in good})
            if good and len(events) == 1:
                from modules.ml.source_params.model import network_average
                ev = network_average(good)
                # event values with uncertainties that include the between-station
                # scatter (random effects; see the event table further down)
                from modules.source_params.event_combination import (
                    combine_events, station_records_from_cnn_rows)
                _cb = combine_events(station_records_from_cnn_rows(good)).events
                _e = _cb.iloc[0] if len(_cb) else None
                _rng = (lambda a, b, nd: f"16–84 %: {a:.{nd}f}–{b:.{nd}f}")
                m = st.columns(4)
                if _e is not None and "Mw" in _e:
                    m[0].metric(f"Event Mw ({ph})", f"{_e['Mw']:.2f}",
                                _rng(_e["Mw_16%"], _e["Mw_84%"], 2), delta_color="off",
                                help="Random-effects combination of the station moments")
                    m[1].metric("Event fc", f"{_e['fc_Hz']:.2f} Hz",
                                _rng(_e["fc_Hz_16%"], _e["fc_Hz_84%"], 2), delta_color="off")
                    m[2].metric("Event Δσ", f"{_e['stress_drop_MPa']:.2f} MPa",
                                _rng(_e["stress_drop_MPa_16%"], _e["stress_drop_MPa_84%"], 2),
                                delta_color="off")
                else:
                    m[0].metric(f"Network Mw ({ph})", f"{ev['Mw']:.2f}")
                    m[1].metric("Median fc", f"{ev['fc_hz']:.2f} Hz")
                    m[2].metric("Median Δσ", f"{ev['stress_drop_mpa']:.2f} MPa")
                m[3].metric("Median t*", f"{ev['tstar_s']:.3f} s",
                            help="t* is a path quantity, so it is not combined into an event value")
            elif good:
                st.caption(f"{len(good)} {ph} spectra from {len(events)} events at "
                           f"{len(stations)} station(s). The values below are medians over "
                           "these spectra, not the source of one event; a network Mw is "
                           "shown only when the composites belong to a single event.")
                m = st.columns(4)
                m[0].metric(f"{ph} spectra", f"{len(good)}")
                m[1].metric("Median fc", f"{np.median([r['fc_hz'] for r in good]):.2f} Hz")
                m[2].metric("Median Δσ",
                            f"{np.median([r['stress_drop_mpa'] for r in good]):.2f} MPa")
                m[3].metric("Median t*", f"{np.median([r['tstar_s'] for r in good]):.3f} s")
            bad = [r for r in rows if not r.get("ok")]
            if bad:
                st.warning(f"{len(bad)} composite(s) skipped: "
                           + "; ".join(f"{r.get('event_id', r.get('station', '?'))}: "
                                       f"{r.get('reason', '')}" for r in bad))
            flagged = [r["event_id"] for r in good if r["fc_outside_band"]]
            if flagged:
                st.warning("fc lies outside the usable band for " + ", ".join(flagged)
                           + " — that corner is extrapolated, not measured.")
            df_ml = _cnn_table(rows)
            st.dataframe(df_ml, use_container_width=True)
            if len(df_ml):
                st.download_button("📥 Download CNN results (CSV)",
                                   df_ml.to_csv(index=False).encode("utf-8"),
                                   file_name=f"cnn_{'_'.join(stations)[:40]}_{ph}.csv",
                                   mime="text/csv", key="ml_csv_dl")
                from modules.source_params.event_combination import station_records_from_cnn_rows
                from modules.source_params.event_combination_ui import render_event_table
                render_event_table(station_records_from_cnn_rows(rows_all), key="cnn_evcomb",
                                   source_label="cnn")
            ok_rows = [(r, c) for r, c in sel if r.get("ok")]
            if ok_rows:
                labels = [f"{r['station']} {r['phase']} {r['event_id']}" for r, _ in ok_rows]
                cc1, cc2 = st.columns([3, 2])
                pick = cc1.selectbox("Inspect fit", range(len(labels)),
                                     format_func=lambda i: labels[i], key="ml_fit_sel")
                ext = st.session_state.motion_type
                opts = ["Displacement (what the CNN fits)"]
                if not str(ext).lower().startswith("disp"):
                    opts.append(f"{ext} (extracted spectrum)")
                show = cc2.radio("Show spectrum as", opts, key="ml_fit_domain")
                pick = min(pick, len(ok_rows) - 1)
                fig = _plot_cnn_fit(ok_rows[pick][0], ok_rows[pick][1], ext,
                                    show_as=show.split(" ")[0])
                st.pyplot(fig)
                plt.close(fig)
            meta = predictor.load().meta if predictor.model else {}
            if meta:
                with st.expander("Model card (training priors and held-out accuracy)"):
                    st.json(meta)

    with ai_tab4:
        st.subheader("Processing Monitor")
        if monitor.steps:
            st.dataframe(pd.DataFrame(monitor.steps), use_container_width=True)
        else:
            st.info("Workflow steps will be logged here in real time.")

    with ai_tab5:
        st.subheader("AI System Summary")
        st.markdown(f"""
        - **Scikit-Learn (QC)**: {'Active ✅' if AI_AVAILABLE else 'Disabled ❌'}
        - **Source-parameter CNN**: {'Loaded ✅' if (predictor.model and predictor.model.is_available()) else 'Not loaded yet'}
        - **Assessed Waveforms**: {len(assistant.quality_history)}
        - **ML Predictions Generated**: {len(predictor.prediction_history)}
        - **Monitored Pipeline Steps**: {len(monitor.steps)}
        """)


# =============================================================================
# Main Application Flow & UI Orchestration
# =============================================================================

def _bulk_extras_builder(phase: str, station: str, include_stack: bool = True,
                         include_spectra: bool = True) -> List[Dict[str, Any]]:
    """Results-tab items for the IB-SPE Export Suite's "Save all results" button.

    Returns cheap descriptions only; each ``make`` draws its file when the
    button is pressed.  The waveforms and spectra live on this page, so the
    builder is registered in session state for modules/ibspe/ui.py to call.
    Items are skipped, with the reason, when the waveforms loaded here are not
    the station being saved.
    """
    import re as _re

    ss = st.session_state
    ph = phase.upper()
    k = ph.lower()
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(station))
    traces = ss.get("traces") or []
    comp = ss.get(f"all_{k}_composite_traces") or []
    names = [str(t[1]) for t in (comp or traces)]
    pat = _re.compile(rf"(^|[._/\\ -]){_re.escape(str(station))}([._/\\ -]|$)", _re.IGNORECASE)
    mismatch = ""
    if names and not any(pat.search(os.path.basename(n)) for n in names):
        mismatch = (f"the waveforms loaded on the Results tab are not station {station} "
                    f"(e.g. {os.path.basename(names[0])})")

    out: List[Dict[str, Any]] = []
    if include_stack:
        def _stack():
            raw = ss.get("raw_traces") or []
            n = len(traces)
            if n == 0:
                return None
            win = ss.get("win_s") if ph == "S" else ss.get("win_p")
            buf = io.BytesIO()
            with PdfPages(buf) as pdf:
                for a in range(0, n, 20):
                    b = min(n, a + 20)
                    fig = plot_seismograms_with_window(
                        traces[a:b], raw[a:b] if len(raw) == n else raw, phase=ph,
                        win_duration=win, window_mode=ss.get("window_mode"),
                        pre_pad_s=ss.get("pre_pad_s"), motion_type=ss.get("motion_type", "Velocity"),
                        output_dir=ss.get("output_dir", "plots"))
                    if fig is not None:
                        pdf.savefig(fig, bbox_inches="tight")
                        plt.close(fig)
            return buf.getvalue()
        out.append({"base": f"{safe}_{ph}_waveforms_stack_all", "kind": "pdf", "make": _stack,
                    "skip": mismatch or ("" if traces else "no waveforms loaded on the Results tab")})
    if include_spectra:
        specs = ss.get(f"all_{k}_specs") or []
        freqs = ss.get(f"all_{k}_freqs") or []
        noise = ss.get(f"all_{k}_noise_specs")
        spec_names = [str(t[1]) for t in comp] if len(comp) == len(specs) else \
            [str(t[1]) for t in traces[:len(specs)]]
        no_spec = "" if specs else f"no {ph}-spectra extracted on the Results tab"

        def _spectra_pdf():
            cached = ss.get(f"{k}_pdf_bytes")
            if cached is not None:
                return cached
            return create_all_individual_spectra_pdf(
                *_full_spectra(k), noise, spec_names, motion_type=ss.get("motion_type", "Velocity"),
                phase=ph, snr_threshold=ss.get("snr_threshold", 2.0))

        def _overlay():
            return plot_all_individual_spectra(freqs, specs, motion_type=ss.get("motion_type", "Velocity"),
                                               phase=ph, output_dir=ss.get("output_dir", "plots"))
        out.append({"base": f"{safe}_{ph}_individual_spectra_all", "kind": "pdf", "make": _spectra_pdf,
                    "skip": mismatch or no_spec})
        out.append({"base": f"{safe}_{ph}_spectra_overlay", "kind": "figure", "make": _overlay,
                    "skip": mismatch or no_spec})
    return out


def _render_data_status(slot) -> None:
    """Sidebar summary of what is loaded: waveforms, then P and S spectra."""
    ss = st.session_state
    with slot.container():
        if ss.get("traces"):
            st.success(f"Waveforms: {len(ss.traces)} traces ({ss.get('motion_type', '')})")
        else:
            st.warning("Waveforms: none loaded")
        n_p = len(ss.get("all_p_specs") or [])
        n_s = len(ss.get("all_s_specs") or [])
        st.info(f"P spectra: {n_p if n_p else 'not extracted'}  \nS spectra: {n_s if n_s else 'not extracted'}")


def main():
    st.set_page_config(page_title="Source Parameters", page_icon="📊", layout="wide")

    # Output directory setup
    if 'output_dir' not in st.session_state:
        st.session_state.output_dir = os.path.join(tempfile.gettempdir(), "espc_output")
    os.makedirs(st.session_state.output_dir, exist_ok=True)

    # State initialization
    for k in ['traces', 'raw_traces', 'all_p_specs', 'all_p_freqs', 'all_p_specs_unmasked',
              'all_p_specs_unmasked_freqs', 'all_p_composite_traces', 'p_composites',
              'all_s_specs', 'all_s_freqs', 'all_s_specs_unmasked', 'all_s_specs_unmasked_freqs',
              'all_s_composite_traces', 's_composites']:
        if k not in st.session_state:
            st.session_state[k] = []

    if 'motion_type' not in st.session_state:
        st.session_state.motion_type = "Velocity"
    if 'win_p' not in st.session_state:
        st.session_state.win_p = 2.0
    if 'win_s' not in st.session_state:
        st.session_state.win_s = 2.0
    if 'f_min' not in st.session_state:
        st.session_state.f_min = 0.4
    if 'f_max' not in st.session_state:
        st.session_state.f_max = 40.0
    if 'snr_threshold' not in st.session_state:
        st.session_state.snr_threshold = 2.0
    if 'pre_pad_s' not in st.session_state:
        st.session_state.pre_pad_s = 0.1
    if 'log_messages' not in st.session_state:
        st.session_state.log_messages = "⚡ Ready to load waveforms.\n"
    if 'show_p_waveforms' not in st.session_state:
        st.session_state.show_p_waveforms = False
    if 'show_p_indiv_specs' not in st.session_state:
        st.session_state.show_p_indiv_specs = False
    if 'show_s_waveforms' not in st.session_state:
        st.session_state.show_s_waveforms = False
    if 'show_s_indiv_specs' not in st.session_state:
        st.session_state.show_s_indiv_specs = False
    if 'p_pdf_bytes' not in st.session_state:
        st.session_state.p_pdf_bytes = None
    if 's_pdf_bytes' not in st.session_state:
        st.session_state.s_pdf_bytes = None

    def update_log(msg: str):
        st.session_state.log_messages += f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n"

    # Keys holding results DERIVED from the currently loaded waveforms. They are cleared
    # whenever a new set is loaded so nothing from a previous load survives into the next.
    _DERIVED_LIST_KEYS = [
        'traces', 'raw_traces',
        'all_p_specs', 'all_p_freqs', 'all_p_specs_unmasked', 'all_p_freqs_unmasked',
        'all_p_specs_unmasked_freqs', 'all_p_composite_traces', 'all_p_noise_specs', 'p_composites',
        'all_s_specs', 'all_s_freqs', 'all_s_specs_unmasked', 'all_s_freqs_unmasked',
        'all_s_specs_unmasked_freqs', 'all_s_composite_traces', 'all_s_noise_specs', 's_composites',
    ]
    _DERIVED_NONE_KEYS = [
        'p_pdf_bytes', 's_pdf_bytes', 'ibspe_result', 'ibspe_pass0', 'ibspe_all_fits_pdf',
        'ibspe_all_corners_pdf', 'ibspe_loo_df', 'ibspe_comp_results',
    ]

    def _reset_derived_results():
        for k in _DERIVED_LIST_KEYS:
            st.session_state[k] = []
        for k in _DERIVED_NONE_KEYS:
            st.session_state[k] = None
        for k in ('ibspe_events_used', 'ibspe_station_id', 'ibspe_phase_type'):
            st.session_state.pop(k, None)
        st.session_state.show_p_waveforms = False
        st.session_state.show_p_indiv_specs = False
        st.session_state.show_s_waveforms = False
        st.session_state.show_s_indiv_specs = False


    # =========================================================================
    # Sidebar Controls
    # =========================================================================
    with st.sidebar:
        st.header("⚙️ Configuration")

        if st.button("🔄 Reset Analysis", help="Clears spectra, traces, and composites"):
            _reset_derived_results()
            st.session_state.log_messages = "♻️ Reset complete.\n"
            st.rerun()

        st.subheader("1. Input Waveforms")
        # The waveforms come straight from the Earthquake Location module: the
        # same traces, picks and hypocentre, with the responses the Location
        # project already holds.  Nothing has to be uploaded again.
        from modules.source_params.from_location import location_status
        from utils import examples as _examples
        loc_stat = location_status(st.session_state)
        has_stream = bool(st.session_state.get('source_params_stream'))

        SRC_LOC = "Earthquake Location (current event)"
        SRC_DP = "Data Processing transfer"
        SRC_EX = "Example event (Ridgecrest)"
        SRC_UP = "Upload SAC files"
        sources = []
        if loc_stat["has_stream"]:
            sources.append(SRC_LOC)
        if has_stream:
            sources.append(SRC_DP)
        if _examples.available("ridgecrest") and _examples.MODULE_EXAMPLES:
            sources.append(SRC_EX)
        sources.append(SRC_UP)
        # A new transfer from Data Processing is selected and loaded at once.
        _dp_tok = st.session_state.get("dp_to_sp_token")
        if has_stream and _dp_tok and _dp_tok != st.session_state.get("sp_dp_seen_token"):
            st.session_state["sp_input_source"] = SRC_DP
            st.session_state["sp_dp_seen_token"] = _dp_tok
            st.session_state["sp_dp_autoload"] = True
            # Waveforms whose response was removed in Data Processing must not
            # be corrected a second time here.
            try:
                from modules.mechanism.components import guess_units as _gu
                _u, _why = _gu(st.session_state.get("source_params_stream"))
            except Exception:                                    # noqa: BLE001
                _u, _why = None, ""
            st.session_state["already_deconvolved"] = _u in ("displacement", "velocity",
                                                             "acceleration")
            st.session_state["sp_dp_units"] = (_u, _why)
        if st.session_state.get("sp_input_source") not in sources:
            st.session_state["sp_input_source"] = sources[0]
        input_source = st.radio("Waveform source", sources, key="sp_input_source",
                                help="The Earthquake Location event is used automatically "
                                     "when one is open: its traces, picks and located "
                                     "hypocentre are read directly, no upload needed.")
        use_example = input_source == SRC_EX
        if not _examples.MODULE_EXAMPLES and _examples.available("ridgecrest"):
            _examples.pointer_note()
        st.session_state["sp_use_example"] = use_example
        uploaded_sac = None
        loc_inventory = None

        if input_source == SRC_LOC:
            _ss_loc = st.session_state.get("eqloc_v2")
            _proj_loc = getattr(_ss_loc, "project", None)
            loc_inventory = getattr(_proj_loc, "inventory", None)
            st.success(
                f"📍 {loc_stat['event_id'] or 'Current event'}: {loc_stat['n_traces']} "
                "trace(s) from Earthquake Location"
                + ("" if loc_stat["has_origin"] else " (not located yet)"))
            if not loc_stat["has_origin"]:
                st.caption("Locate the event on the Earthquake Location page so the "
                           "hypocentral distances come from your solution.")
            st.checkbox("Reload automatically when the Location event changes",
                        value=True, key="sp_auto_load")
        elif input_source == SRC_DP:
            st.success(f"📥 Transferred Stream: {len(st.session_state.source_params_stream)} traces")
            if st.button("Clear Stream", key="clr_stream"):
                st.session_state.source_params_stream = None
                st.rerun()
        elif input_source == SRC_EX:
            st.caption("Example: " + _examples.RIDGECREST_TITLE + ". SCSN catalogue "
                       "Mw 4.52, depth 10.5 km. " + " ".join(_examples.CITATIONS[:2]))
        else:
            if not loc_stat["has_stream"]:
                st.caption("No event is open on the Earthquake Location page. Open one "
                           "there and this page reads its waveforms directly, or upload "
                           "SAC files here.")
            uploaded_sac = st.file_uploader("Upload SAC Files", type=['sac', 'SAC'], accept_multiple_files=True, key="sac_upload")

        # Units of the waveforms that will be read: the response is removed
        # only from raw counts, never a second time.
        _u, _why, _src_name = None, "", ""
        if input_source == SRC_DP:
            _u, _why = st.session_state.get("sp_dp_units", (None, ""))
            _src_name = "Data Processing"
        elif input_source == SRC_LOC and loc_stat.get("has_stream"):
            _u, _why = loc_stat.get("units"), loc_stat.get("units_evidence", "")
            _src_name = "Earthquake Location"
        _physical = _u in ("displacement", "velocity", "acceleration")
        if _src_name and _u == "counts":
            st.caption(f"The waveforms from {_src_name} are raw counts; the "
                       "instrument response is removed here.")
        elif _src_name and _physical:
            st.caption(f"The waveforms from {_src_name} are already in **{_u}** "
                       f"({_why}), so the instrument response is not removed again.")
        is_pre_deconvolved = st.checkbox("Waveforms already deconvolved (in ground motion)",
                                         value=(True if _physical else
                                                False if use_example else
                                                st.session_state.get('already_deconvolved', False)),
                                         disabled=use_example or _physical)
        st.session_state.already_deconvolved = is_pre_deconvolved

        uploaded_xml = None
        uploaded_paz = None
        if not is_pre_deconvolved and not use_example:
            if input_source == SRC_LOC and loc_inventory is not None:
                st.caption("Instrument responses: the StationXML loaded in the "
                           "Earthquake Location project.")
            elif input_source == SRC_DP and st.session_state.get("dp_to_sp_inventory") is not None:
                st.caption("Instrument responses: the StationXML loaded in Data Processing.")
            else:
                if input_source == SRC_LOC:
                    st.warning("The Location project has no instrument responses. "
                               "Load a StationXML there, or add one here.")
                uploaded_xml = st.file_uploader("StationXML (.xml)", type=['xml', 'stationxml'], key="xml_upload")
                uploaded_paz = st.file_uploader("SAC PAZ Files", accept_multiple_files=True, key="paz_upload")

        st.subheader("2. Spectra Extraction")

        # Multi-Motion selection
        motion_options = ["Velocity", "Displacement", "Acceleration"]
        selected_motion = st.selectbox(
            "Motion Type / Amplitude Spectrum",
            motion_options,
            index=motion_options.index(st.session_state.motion_type),
            help="Select motion domain for deconvolution and Fourier Amplitude Spectra extraction."
        )
        st.session_state.motion_type = selected_motion
        cfg = get_motion_config(selected_motion)

        st.caption(
            f"**Units:** Time: `{cfg['time_unit']}` | FAS: `{cfg['fas_unit']}` | PSD: `{cfg['psd_unit']}`"
        )

        window_modes = [
            "Fixed Duration from Arrival",
            "SAC Pick Markers (a ➔ f / t0 ➔ t1)",
            "Adaptive S-P Window",
            "Full Phase Coda"
        ]
        st.session_state.window_mode = st.selectbox("Windowing Strategy", window_modes, index=0)

        c_w1, c_w2 = st.columns(2)
        with c_w1:
            st.session_state.win_p = st.number_input("P-Duration (s)", 0.5, 30.0, float(st.session_state.win_p), 0.5)
        with c_w2:
            st.session_state.win_s = st.number_input("S-Duration (s)", 0.5, 30.0, float(st.session_state.win_s), 0.5)

        c_p1, c_p2 = st.columns(2)
        with c_p1:
            st.session_state.pre_pad_s = st.number_input("Pre-Arrival (s)", 0.0, 5.0, float(st.session_state.pre_pad_s), 0.05)
        with c_p2:
            st.session_state.snr_threshold = st.number_input("SNR Threshold", 1.0, 10.0, float(st.session_state.snr_threshold), 0.5)

        c_f1, c_f2 = st.columns(2)
        with c_f1:
            st.session_state.f_min = st.number_input("Min Freq (Hz)", 0.01, 50.0, float(st.session_state.f_min), 0.1)
        with c_f2:
            st.session_state.f_max = st.number_input("Max Freq (Hz)", 0.5, 200.0, float(st.session_state.f_max), 1.0)

        # ---------------------------------------------------------------------
        # Workflow Buttons (P-Wave & S-Wave)
        # ---------------------------------------------------------------------
        st.subheader("3. P-Wave Workflow")
        c_p_btn1, c_p_btn2 = st.columns(2)
        with c_p_btn1:
            load_btn = st.button("📁 Load Waveform", use_container_width=True)
            extract_p_btn = st.button("📊 Extract P-Spectra", use_container_width=True)
            composite_p_btn = st.button("🌀 Compute Composite P", use_container_width=True)
        with c_p_btn2:
            plot_p_waveforms_btn = st.button("🖼️ P-Wave Plots", use_container_width=True)
            plot_p_indiv_spec_btn = st.button("📈 Plot Individual P-Spectra", use_container_width=True)

        st.subheader("4. S-Wave Workflow")
        c_s_btn1, c_s_btn2 = st.columns(2)
        with c_s_btn1:
            extract_s_btn = st.button("📊 Extract S-Spectra", use_container_width=True)
            composite_s_btn = st.button("🌀 Compute Composite S", use_container_width=True)
        with c_s_btn2:
            plot_s_waveforms_btn = st.button("🖼️ S-Wave Plots", use_container_width=True)
            plot_s_indiv_spec_btn = st.button("📈 Plot Individual S-Spectra", use_container_width=True)

        st.subheader("5. AI Features")
        c_ai1, c_ai2 = st.columns(2)
        with c_ai1:
            ai_check_btn = st.button("🤖 AI Quality Check", use_container_width=True)
        with c_ai2:
            ml_pred_btn = st.button("📊 ML Prediction", use_container_width=True)

        # Plot button listeners. The plots are drawn in the Results tab; a
        # message in the Analysis tab says so once they are drawn.
        plot_notices = []
        if plot_p_waveforms_btn:
            if not st.session_state.traces:
                st.warning("Please load waveforms first.")
            else:
                st.session_state.show_p_waveforms = True
                plot_notices.append('🖼️ P-wave waveform stack plotted. See the **Results** tab → **P-Wave Results**.')

        if plot_p_indiv_spec_btn:
            if not st.session_state.all_p_specs:
                st.warning("Please extract P-spectra first.")
            else:
                st.session_state.show_p_indiv_specs = True
                plot_notices.append('📈 Individual P-wave spectra plotted. See the **Results** tab → **P-Wave Results**.')

        if plot_s_waveforms_btn:
            if not st.session_state.traces:
                st.warning("Please load waveforms first.")
            else:
                st.session_state.show_s_waveforms = True
                plot_notices.append('🖼️ S-wave waveform stack plotted. See the **Results** tab → **S-Wave Results**.')

        if plot_s_indiv_spec_btn:
            if not st.session_state.all_s_specs:
                st.warning("Please extract S-spectra first.")
            else:
                st.session_state.show_s_indiv_specs = True
                plot_notices.append('📈 Individual S-wave spectra plotted. See the **Results** tab → **S-Wave Results**.')

        # Status indicator
        st.markdown("---")
        st.subheader("Data Status")
        # Filled now and again at the end of the run, so that waveforms loaded or
        # spectra extracted further down this page are shown at once.
        _status_slot = st.empty()
        _render_data_status(_status_slot)

    # =========================================================================
    # Main Tabs Layout
    # =========================================================================
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Analysis",
        "Results",
        "🔬 Iterative Bayesian (IB-SPE)",
        "AI Dashboard",
        "Logs",
        "About & Help"
    ], key="sp_main_tabs")

    # -------------------------------------------------------------------------
    # TAB 1: Analysis Workflow Execution
    # -------------------------------------------------------------------------
    with tab1:
        st.header("Seismic Analysis Workflow")

        # Load Waveform Action.  With the Earthquake Location event as the source
        # the load also runs by itself whenever that event (its traces, picks or
        # hypocentre) has changed since the last load.
        auto_load = (input_source == SRC_LOC
                     and st.session_state.get("sp_auto_load", True)
                     and loc_stat["signature"]
                     and loc_stat["signature"] != st.session_state.get("sp_loaded_signature"))
        if input_source == SRC_DP and st.session_state.pop("sp_dp_autoload", False):
            auto_load = True
            st.info("📥 Reading the waveforms sent from Data Processing...")
        elif auto_load:
            st.info("📍 Reading the waveforms of the current Earthquake Location event...")
        if load_btn or auto_load:
            has_transferred = input_source == SRC_DP and bool(st.session_state.get('source_params_stream'))
            loc_in = None
            if input_source == SRC_LOC:
                from modules.source_params.from_location import read_location_input
                loc_in = read_location_input(st.session_state)
                for _n in loc_in.notes:
                    update_log("ℹ️ " + _n)
                    st.caption(_n)
                if not loc_in.ready:
                    loc_in = None
            if input_source == SRC_LOC and loc_in is None:
                st.error("The Earthquake Location page has no waveforms for the current event.")
            elif input_source == SRC_UP and not uploaded_sac:
                st.error("Please upload SAC files, or open an event on the Earthquake Location page.")
            else:
                with st.spinner(f"Loading and correcting waveforms to {st.session_state.motion_type}..."):
                    # Private staging folders for this load only, deleted afterwards, so
                    # that files from earlier loads cannot enter the analysis.
                    _reset_derived_results()
                    _stage_root = tempfile.mkdtemp(prefix="sp_load_")
                    temp_sac = os.path.join(_stage_root, "sac")
                    temp_paz = os.path.join(_stage_root, "paz")
                    os.makedirs(temp_sac, exist_ok=True)
                    os.makedirs(temp_paz, exist_ok=True)

                    if use_example:
                        from utils import examples as _examples
                        for path in _examples.ridgecrest_sac_files():
                            shutil.copy(path, os.path.join(temp_sac, path.name))
                    elif uploaded_sac:
                        for uf in uploaded_sac:
                            with open(os.path.join(temp_sac, uf.name), "wb") as f:
                                f.write(uf.getbuffer())
                    elif loc_in is not None:
                        for idx, tr in enumerate(loc_in.stream):
                            fname = f"{tr.stats.network}.{tr.stats.station}.{tr.stats.channel}_{idx}.sac"
                            tr.write(os.path.join(temp_sac, fname), format="SAC")
                        update_log(f"📍 {loc_in.source}: {loc_in.describe()}")
                    elif has_transferred:
                        for idx, tr in enumerate(st.session_state.source_params_stream):
                            fname = f"{tr.stats.network}.{tr.stats.station}.{tr.stats.channel}_{idx}.sac"
                            tr.write(os.path.join(temp_sac, fname), format="SAC")

                    if uploaded_paz:
                        for uf in uploaded_paz:
                            with open(os.path.join(temp_paz, uf.name), "wb") as f:
                                f.write(uf.getbuffer())

                    inv = None
                    if use_example:
                        from utils import examples as _examples
                        inv = _examples.ridgecrest_inventory()
                    elif uploaded_xml:
                        try:
                            from obspy import read_inventory
                            inv = read_inventory(uploaded_xml)
                        except Exception:
                            pass
                    elif loc_in is not None and loc_in.inventory is not None:
                        inv = loc_in.inventory
                    elif has_transferred and st.session_state.get("dp_to_sp_inventory") is not None:
                        inv = st.session_state.get("dp_to_sp_inventory")

                    try:
                        traces, raw_traces = load_corrected_traces(
                            sac_dir=temp_sac,
                            paz_dir=temp_paz,
                            f_min=st.session_state.f_min,
                            f_max=st.session_state.f_max,
                            motion_type=st.session_state.motion_type,
                            log_callback=update_log,
                            already_deconvolved=st.session_state.already_deconvolved,
                            inventory=inv
                        )
                    finally:
                        shutil.rmtree(_stage_root, ignore_errors=True)
                    st.session_state.traces = traces
                    st.session_state.raw_traces = raw_traces
                    # remember which Location event these traces came from, so the
                    # automatic reload runs once per change and not on every rerun
                    st.session_state["sp_loaded_signature"] = (
                        loc_stat["signature"] if input_source == SRC_LOC else None)
                    st.session_state["sp_loaded_source"] = input_source
                    st.session_state.show_p_waveforms = False
                    st.session_state.show_p_indiv_specs = False
                    st.session_state.show_s_waveforms = False
                    st.session_state.show_s_indiv_specs = False
                    st.session_state.p_pdf_bytes = None
                    st.session_state.s_pdf_bytes = None
                    if traces:
                        st.success(f"✅ Successfully loaded {len(traces)} waveforms in {st.session_state.motion_type} domain ({cfg['time_unit']}).")
                        get_ai_monitor().log_processing_step("Load Waveform", True, f"Loaded {len(traces)} traces")
                    else:
                        st.error("❌ No waveforms could be parsed. Check files and station metadata.")

        # Extract P-Spectra Action
        if extract_p_btn:
            if not st.session_state.traces:
                st.warning("Please load waveforms first.")
            else:
                with st.spinner(f"Extracting P-wave {st.session_state.motion_type} spectra..."):
                    st.session_state.all_p_specs = []
                    st.session_state.all_p_freqs = []
                    st.session_state.all_p_specs_unmasked = []
                    st.session_state.all_p_freqs_unmasked = []
                    st.session_state.all_p_composite_traces = []
                    st.session_state.all_p_noise_specs = []
                    st.session_state.show_p_indiv_specs = False
                    st.session_state.p_pdf_bytes = None

                    for tr, fname, dist in st.session_state.traces:
                        full_spec, p_spec, full_f, p_f, sig_win, noise_win = extract_spectra(
                            tr, fname, phase='P',
                            win_duration=st.session_state.win_p,
                            window_mode=st.session_state.window_mode,
                            pre_pad_s=st.session_state.pre_pad_s,
                            motion_type=st.session_state.motion_type,
                            log_callback=update_log
                        )
                        if p_spec is not None:
                            _, noise_spec_raw = one_sided_amp_spectrum(
                                noise_win, tr.stats.sampling_rate,
                                taper_frac=taper_frac_for_duration(len(noise_win), tr.stats.sampling_rate,
                                                                  taper_seconds=TAPER_SECONDS))
                            base_dom = getattr(tr.stats, 'motion_domain', 'Velocity')
                            noise_spec = convert_spectrum_domain(p_f, noise_spec_raw, from_domain=base_dom, to_domain=st.session_state.motion_type)
                            weights, snr = compute_snr_weights(p_f, p_spec, p_f, noise_spec, st.session_state.snr_threshold)
                            mask = weights == 1.0
                            if np.sum(mask) >= 6:
                                st.session_state.all_p_specs.append(p_spec[mask])
                                st.session_state.all_p_freqs.append(p_f[mask])
                            else:
                                st.session_state.all_p_specs.append(p_spec)
                                st.session_state.all_p_freqs.append(p_f)
                            st.session_state.all_p_specs_unmasked.append(p_spec)
                            st.session_state.all_p_freqs_unmasked.append(p_f)
                            st.session_state.all_p_composite_traces.append((tr, fname, dist))
                            st.session_state.all_p_noise_specs.append(noise_spec)

                    count = len(st.session_state.all_p_specs)
                    st.success(f"✅ Extracted {count} P-wave spectra in {st.session_state.motion_type} FAS ({cfg['fas_unit']}).")
                    get_ai_monitor().log_processing_step("Extract P-Spectra", True, f"Extracted {count} spectra")

        # Compute Composite P Action
        if composite_p_btn:
            if not st.session_state.all_p_specs_unmasked:
                st.warning("Please extract P-wave spectra first.")
            else:
                with st.spinner("Synthesizing Station RMS Composites (P)..."):
                    comps = compute_station_composites(
                        st.session_state.all_p_specs_unmasked,
                        getattr(st.session_state, 'all_p_freqs_unmasked', [st.session_state.all_p_freqs[0]] * len(st.session_state.all_p_specs_unmasked)),
                        st.session_state.all_p_composite_traces,
                        phase='P',
                        snr_threshold=st.session_state.snr_threshold,
                        noise_specs=st.session_state.all_p_noise_specs,
                        f_min=st.session_state.f_min,
                        f_max=st.session_state.f_max,
                        log_callback=update_log
                    )
                    st.session_state.p_composites = comps
                    st.success(f"✅ Generated {len(comps)} station composites (P-wave).")

        # Extract S-Spectra Action
        if extract_s_btn:
            if not st.session_state.traces:
                st.warning("Please load waveforms first.")
            else:
                with st.spinner(f"Extracting S-wave {st.session_state.motion_type} spectra..."):
                    st.session_state.all_s_specs = []
                    st.session_state.all_s_freqs = []
                    st.session_state.all_s_specs_unmasked = []
                    st.session_state.all_s_freqs_unmasked = []
                    st.session_state.all_s_composite_traces = []
                    st.session_state.all_s_noise_specs = []
                    st.session_state.show_s_indiv_specs = False
                    st.session_state.s_pdf_bytes = None

                    for tr, fname, dist in st.session_state.traces:
                        full_spec, s_spec, full_f, s_f, sig_win, noise_win = extract_spectra(
                            tr, fname, phase='S',
                            win_duration=st.session_state.win_s,
                            window_mode=st.session_state.window_mode,
                            pre_pad_s=st.session_state.pre_pad_s,
                            motion_type=st.session_state.motion_type,
                            log_callback=update_log
                        )
                        if s_spec is not None:
                            _, noise_spec_raw = one_sided_amp_spectrum(
                                noise_win, tr.stats.sampling_rate,
                                taper_frac=taper_frac_for_duration(len(noise_win), tr.stats.sampling_rate,
                                                                  taper_seconds=TAPER_SECONDS))
                            base_dom = getattr(tr.stats, 'motion_domain', 'Velocity')
                            noise_spec = convert_spectrum_domain(s_f, noise_spec_raw, from_domain=base_dom, to_domain=st.session_state.motion_type)
                            weights, snr = compute_snr_weights(s_f, s_spec, s_f, noise_spec, st.session_state.snr_threshold)
                            mask = weights == 1.0
                            if np.sum(mask) >= 6:
                                st.session_state.all_s_specs.append(s_spec[mask])
                                st.session_state.all_s_freqs.append(s_f[mask])
                            else:
                                st.session_state.all_s_specs.append(s_spec)
                                st.session_state.all_s_freqs.append(s_f)
                            st.session_state.all_s_specs_unmasked.append(s_spec)
                            st.session_state.all_s_freqs_unmasked.append(s_f)
                            st.session_state.all_s_composite_traces.append((tr, fname, dist))
                            st.session_state.all_s_noise_specs.append(noise_spec)

                    count = len(st.session_state.all_s_specs)
                    st.success(f"✅ Extracted {count} S-wave spectra in {st.session_state.motion_type} FAS ({cfg['fas_unit']}).")
                    get_ai_monitor().log_processing_step("Extract S-Spectra", True, f"Extracted {count} spectra")

        # Compute Composite S Action
        if composite_s_btn:
            if not st.session_state.all_s_specs_unmasked:
                st.warning("Please extract S-wave spectra first.")
            else:
                with st.spinner("Synthesizing Station RMS Composites (S)..."):
                    comps = compute_station_composites(
                        st.session_state.all_s_specs_unmasked,
                        getattr(st.session_state, 'all_s_freqs_unmasked', [st.session_state.all_s_freqs[0]] * len(st.session_state.all_s_specs_unmasked)),
                        st.session_state.all_s_composite_traces,
                        phase='S',
                        snr_threshold=st.session_state.snr_threshold,
                        noise_specs=st.session_state.all_s_noise_specs,
                        f_min=st.session_state.f_min,
                        f_max=st.session_state.f_max,
                        log_callback=update_log
                    )
                    st.session_state.s_composites = comps
                    st.success(f"✅ Generated {len(comps)} station composites (S-wave).")

        # Filled at the end of the Results tab, once the requested plots are drawn
        plot_notice_slot = st.empty()

        # AI Triggers from sidebar
        if ai_check_btn:
            if not st.session_state.traces:
                st.warning("Load waveforms first.")
            else:
                assistant = get_ai_assistant()
                try:
                    from modules.ml.quality.model import TraceQC
                    trs = [t for t, _f, _d in st.session_state.traces]
                    names = [f for _t, f, _d in st.session_state.traces]
                    rows = TraceQC().assess(trs, names)
                    assistant.quality_history = [{
                        "trace_name": r["trace_name"],
                        "quality_score": r["quality_score"],
                        "passed": r["passed"],
                        "snr_db": round(r.get("snr_db", float("nan")), 1),
                        "snr_basis": r.get("snr_basis", ""),
                        "unusual_in_set": r.get("unusual_in_set", False),
                        "anomaly_score": round(r.get("anomaly_score", float("nan")), 3),
                        "issues": "; ".join(r["flags"]) or "—",
                    } for r in rows]
                    n_bad = sum(1 for r in rows if not r["passed"])
                    st.success(f"🤖 Quality-checked {len(rows)} waveforms: {n_bad} with physical "
                               "flags. Details in the AI Dashboard.")
                except Exception as exc:                      # noqa: BLE001
                    st.error(f"Quality check failed: {exc}")

        if ml_pred_btn:
            comps = (st.session_state.get('s_composites') or []) + \
                    (st.session_state.get('p_composites') or [])
            if not comps:
                st.warning("Compute station composites (P and/or S) first — the CNN "
                           "works on the vector-sum composite of each station.")
            else:
                try:
                    rows = get_ml_predictor().predict_composites(
                        comps, motion=st.session_state.motion_type,
                        fmin=st.session_state.f_min, fmax=st.session_state.f_max,
                        **_ml_physics_from_state())
                    ev = get_ml_predictor().last_event
                    n_ok = sum(1 for r in rows if r.get("ok"))
                    if ev.get("ok"):
                        st.success(f"🧠 CNN: network Mw {ev['Mw']:.2f}, median Δσ "
                                   f"{ev['stress_drop_mpa']:.2f} MPa, median fc "
                                   f"{ev['fc_hz']:.2f} Hz from {n_ok} station spectra. "
                                   "Details in the AI Dashboard → ML Predictions.")
                    else:
                        st.warning("The CNN could not use any composite: "
                                   + "; ".join(r.get("reason", "") for r in rows[:3]))
                except Exception as exc:                      # noqa: BLE001
                    st.error(f"ML prediction unavailable: {exc}")

        # Data Overview Table
        if st.session_state.traces:
            st.subheader("Loaded Waveforms Inventory")
            df_info = []
            for tr, fname, dist in st.session_state.traces:
                df_info.append({
                    "Station": getattr(tr.stats, 'station', 'UNK'),
                    "Channel": getattr(tr.stats, 'channel', 'UNK'),
                    "Sampling Rate (Hz)": tr.stats.sampling_rate,
                    "Points": tr.stats.npts,
                    "Distance (km)": round(dist, 1),
                    "Motion Type": st.session_state.motion_type,
                    "Unit": cfg["time_unit"]
                })
            st.dataframe(pd.DataFrame(df_info), use_container_width=True)
        else:
            st.info("💡 Use the sidebar to load waveforms and extract spectra. Results will be displayed in the **Results** tab.")

    # -------------------------------------------------------------------------
    # TAB 2: Results Display (P-Wave & S-Wave)
    # -------------------------------------------------------------------------
    with tab2:
        st.header("Results & Inspection")
        results_tab1, results_tab2 = st.tabs(["P-Wave Results", "S-Wave Results"])

        # P-WAVE RESULTS SUBTAB
        with results_tab1:
            st.subheader("P-Wave Spectral & Windowing Inspection")

            # 1. Waveform Stack Display
            if st.session_state.traces:
                if not st.session_state.get('show_p_waveforms', False):
                    st.info("ℹ️ P-wave waveform stack is hidden to keep execution fast. Click **🖼️ P-Wave Plots** in the sidebar or below to display.")
                    if st.button("🖼️ Show P-Waveform Stack", key="show_p_wave_inline"):
                        st.session_state.show_p_waveforms = True
                        st.rerun()
                else:
                    with st.expander("📐 Waveform Stack (P-Window Extraction)", expanded=True):
                        col_hw, _ = st.columns([1, 4])
                        with col_hw:
                            if st.button("🙈 Hide P-Waveform Stack", key="hide_p_wave"):
                                st.session_state.show_p_waveforms = False
                                st.rerun()
                        render_waveform_stack_paged('P', st.session_state.win_p)
            else:
                st.info("No waveforms loaded to display stack.")

            # 2. Individual Spectral Plots & Inspection
            if st.session_state.all_p_specs:
                st.markdown("---")
                st.subheader(f"P-Wave Individual Spectra ({st.session_state.motion_type})")
                if not st.session_state.get('show_p_indiv_specs', False):
                    st.info("ℹ️ Individual P-wave spectra plots are hidden to keep execution fast. Click **📈 Plot Individual P-Spectra** in the sidebar or below to display.")
                    if st.button("📈 Show Individual P-Spectra", key="show_p_specs_inline"):
                        st.session_state.show_p_indiv_specs = True
                        st.rerun()
                else:
                    col_hs, _ = st.columns([1, 4])
                    with col_hs:
                        if st.button("🙈 Hide Individual P-Spectra", key="hide_p_specs"):
                            st.session_state.show_p_indiv_specs = False
                            st.rerun()

                    col_sp1, col_sp2 = st.columns([1, 1])

                    with col_sp1:
                        st.markdown("**All Extracted Spectra Overlay**")
                        _ovl_p = _figure_bytes(
                            _spectra_key("overlay", "P", st.session_state.all_p_specs),
                            lambda: plot_all_individual_spectra(
                                st.session_state.all_p_freqs,
                                st.session_state.all_p_specs,
                                motion_type=st.session_state.motion_type,
                                phase='P',
                                output_dir=st.session_state.output_dir))
                        st.image(_ovl_p["png"], use_container_width=True)
                        download_bytes_buttons(_ovl_p, f"p_spectra_overlay_{st.session_state.motion_type.lower()}.png", "📥 Download Overlay Plot", key="dl_p_overlay")

                    with col_sp2:
                        st.markdown("**Single Trace Spectral Inspector (Signal vs Noise)**")
                        _comp_p = st.session_state.get('all_p_composite_traces') or []
                        trace_names = ([t[1] for t in _comp_p] if len(_comp_p) == len(st.session_state.all_p_specs)
                                       else [t[1] for t in st.session_state.traces[:len(st.session_state.all_p_specs)]])
                        selected_idx = st.selectbox("Select Trace to Inspect", range(len(trace_names)), format_func=lambda i: trace_names[i], key="sel_p_trace_inspect")
                        if selected_idx is not None and selected_idx < len(st.session_state.all_p_specs):
                            noise_s = st.session_state.all_p_noise_specs[selected_idx] if hasattr(st.session_state, 'all_p_noise_specs') and selected_idx < len(st.session_state.all_p_noise_specs) else None
                            _fp, _sp = _full_spectra("P")
                            fig_single = _figure_bytes(
                                _spectra_key("single", "P", _sp, selected_idx),
                                lambda: plot_single_trace_spectrum(
                                    _fp[selected_idx],
                                    _sp[selected_idx],
                                    noise_s,
                                    trace_names[selected_idx],
                                    motion_type=st.session_state.motion_type,
                                    snr_threshold=st.session_state.snr_threshold))
                            st.image(fig_single["png"], use_container_width=True)
                            
                            st.markdown("---")
                            st.markdown("##### 📥 Export Spectral Plots")

                            # 1. Current Inspected Plot (PNG & Vector PDF)
                            clean_cur_name = os.path.basename(trace_names[selected_idx]).replace("/", "_").replace("\\", "_")
                            st.caption(f"**Current Trace Plot:** `{clean_cur_name}`")
                            c_cur_png, c_cur_pdf = st.columns(2)
                            with c_cur_png:
                                buf_png = io.BytesIO(fig_single["png"])
                                st.download_button(
                                    label="📥 Download Current (PNG)",
                                    data=buf_png.getvalue(),
                                    file_name=f"p_spectrum_{selected_idx+1:02d}_{clean_cur_name}.png",
                                    mime="image/png",
                                    key=f"dl_p_single_{selected_idx}_png"
                                )
                            with c_cur_pdf:
                                buf_pdf = io.BytesIO(fig_single["pdf"])
                                st.download_button(
                                    label="📄 Download Current (Vector PDF)",
                                    data=buf_pdf.getvalue(),
                                    file_name=f"p_spectrum_{selected_idx+1:02d}_{clean_cur_name}.pdf",
                                    mime="application/pdf",
                                    key=f"dl_p_single_{selected_idx}_pdf"
                                )

                            # 2. All Individual Spectra Batch Export (Multi-Page PDF)
                            st.caption(f"**All Individual P-Spectra ({len(trace_names)} Traces):**")
                            if st.session_state.get('p_pdf_bytes') is not None:
                                st.download_button(
                                    label="📄 Download All Spectra (Multi-Page PDF)",
                                    data=st.session_state.p_pdf_bytes,
                                    file_name=f"all_individual_p_spectra_{st.session_state.motion_type.lower()}.pdf",
                                    mime="application/pdf",
                                    key="dl_p_all_pdf",
                                    use_container_width=True
                                )
                            else:
                                if st.button("📄 Generate All Spectra (Multi-Page PDF)", key="gen_p_pdf_btn", help="Fast, vector-quality multi-page PDF document", use_container_width=True):
                                    with st.spinner("Generating unified Multi-Page PDF for all individual P-spectra..."):
                                        st.session_state.p_pdf_bytes = create_all_individual_spectra_pdf(
                                            *_full_spectra("P"),
                                            getattr(st.session_state, 'all_p_noise_specs', None),
                                            trace_names,
                                            motion_type=st.session_state.motion_type,
                                            phase="P",
                                            snr_threshold=st.session_state.snr_threshold
                                        )
                                        st.rerun()
            else:
                st.info("No P-spectra extracted yet. Click **Extract P-Spectra** in the sidebar.")

        # S-WAVE RESULTS SUBTAB
        with results_tab2:
            st.subheader("S-Wave Spectral & Windowing Inspection")

            # 1. Waveform Stack Display
            if st.session_state.traces:
                if not st.session_state.get('show_s_waveforms', False):
                    st.info("ℹ️ S-wave waveform stack is hidden to keep execution fast. Click **🖼️ S-Wave Plots** in the sidebar or below to display.")
                    if st.button("🖼️ Show S-Waveform Stack", key="show_s_wave_inline"):
                        st.session_state.show_s_waveforms = True
                        st.rerun()
                else:
                    with st.expander("📐 Waveform Stack (S-Window Extraction)", expanded=True):
                        col_hsw, _ = st.columns([1, 4])
                        with col_hsw:
                            if st.button("🙈 Hide S-Waveform Stack", key="hide_s_wave"):
                                st.session_state.show_s_waveforms = False
                                st.rerun()
                        render_waveform_stack_paged('S', st.session_state.win_s)
            else:
                st.info("No waveforms loaded to display stack.")

            # 2. Individual Spectral Plots & Inspection
            if st.session_state.all_s_specs:
                st.markdown("---")
                st.subheader(f"S-Wave Individual Spectra ({st.session_state.motion_type})")
                if not st.session_state.get('show_s_indiv_specs', False):
                    st.info("ℹ️ Individual S-wave spectra plots are hidden to keep execution fast. Click **📈 Plot Individual S-Spectra** in the sidebar or below to display.")
                    if st.button("📈 Show Individual S-Spectra", key="show_s_specs_inline"):
                        st.session_state.show_s_indiv_specs = True
                        st.rerun()
                else:
                    col_hss, _ = st.columns([1, 4])
                    with col_hss:
                        if st.button("🙈 Hide Individual S-Spectra", key="hide_s_specs"):
                            st.session_state.show_s_indiv_specs = False
                            st.rerun()

                    col_ss1, col_ss2 = st.columns([1, 1])

                    with col_ss1:
                        st.markdown("**All Extracted Spectra Overlay**")
                        _ovl_s = _figure_bytes(
                            _spectra_key("overlay", "S", st.session_state.all_s_specs),
                            lambda: plot_all_individual_spectra(
                                st.session_state.all_s_freqs,
                                st.session_state.all_s_specs,
                                motion_type=st.session_state.motion_type,
                                phase='S',
                                output_dir=st.session_state.output_dir))
                        st.image(_ovl_s["png"], use_container_width=True)
                        download_bytes_buttons(_ovl_s, f"s_spectra_overlay_{st.session_state.motion_type.lower()}.png", "📥 Download Overlay Plot", key="dl_s_overlay")

                    with col_ss2:
                        st.markdown("**Single Trace Spectral Inspector (Signal vs Noise)**")
                        _comp_s = st.session_state.get('all_s_composite_traces') or []
                        trace_names_s = ([t[1] for t in _comp_s] if len(_comp_s) == len(st.session_state.all_s_specs)
                                         else [t[1] for t in st.session_state.traces[:len(st.session_state.all_s_specs)]])
                        selected_idx_s = st.selectbox("Select Trace to Inspect", range(len(trace_names_s)), format_func=lambda i: trace_names_s[i], key="sel_s_trace_inspect")
                        if selected_idx_s is not None and selected_idx_s < len(st.session_state.all_s_specs):
                            noise_s_arr = st.session_state.all_s_noise_specs[selected_idx_s] if hasattr(st.session_state, 'all_s_noise_specs') and selected_idx_s < len(st.session_state.all_s_noise_specs) else None
                            _fs, _ss = _full_spectra("S")
                            fig_single_s = _figure_bytes(
                                _spectra_key("single", "S", _ss, selected_idx_s),
                                lambda: plot_single_trace_spectrum(
                                    _fs[selected_idx_s],
                                    _ss[selected_idx_s],
                                    noise_s_arr,
                                    trace_names_s[selected_idx_s],
                                    motion_type=st.session_state.motion_type,
                                    snr_threshold=st.session_state.snr_threshold))
                            st.image(fig_single_s["png"], use_container_width=True)
                            
                            st.markdown("---")
                            st.markdown("##### 📥 Export Spectral Plots")

                            # 1. Current Inspected Plot (PNG & Vector PDF)
                            clean_cur_name_s = os.path.basename(trace_names_s[selected_idx_s]).replace("/", "_").replace("\\", "_")
                            st.caption(f"**Current Trace Plot:** `{clean_cur_name_s}`")
                            c_cur_png_s, c_cur_pdf_s = st.columns(2)
                            with c_cur_png_s:
                                buf_png = io.BytesIO(fig_single_s["png"])
                                st.download_button(
                                    label="📥 Download Current (PNG)",
                                    data=buf_png.getvalue(),
                                    file_name=f"s_spectrum_{selected_idx_s+1:02d}_{clean_cur_name_s}.png",
                                    mime="image/png",
                                    key=f"dl_s_single_{selected_idx_s}_png"
                                )
                            with c_cur_pdf_s:
                                buf_pdf = io.BytesIO(fig_single_s["pdf"])
                                st.download_button(
                                    label="📄 Download Current (Vector PDF)",
                                    data=buf_pdf.getvalue(),
                                    file_name=f"s_spectrum_{selected_idx_s+1:02d}_{clean_cur_name_s}.pdf",
                                    mime="application/pdf",
                                    key=f"dl_s_single_{selected_idx_s}_pdf"
                                )

                            # 2. All Individual Spectra Batch Export (Multi-Page PDF)
                            st.caption(f"**All Individual S-Spectra ({len(trace_names_s)} Traces):**")
                            if st.session_state.get('s_pdf_bytes') is not None:
                                st.download_button(
                                    label="📄 Download All Spectra (Multi-Page PDF)",
                                    data=st.session_state.s_pdf_bytes,
                                    file_name=f"all_individual_s_spectra_{st.session_state.motion_type.lower()}.pdf",
                                    mime="application/pdf",
                                    key="dl_s_all_pdf",
                                    use_container_width=True
                                )
                            else:
                                if st.button("📄 Generate All Spectra (Multi-Page PDF)", key="gen_s_pdf_btn", help="Fast, vector-quality multi-page PDF document", use_container_width=True):
                                    with st.spinner("Generating unified Multi-Page PDF for all individual S-spectra..."):
                                        st.session_state.s_pdf_bytes = create_all_individual_spectra_pdf(
                                            *_full_spectra("S"),
                                            getattr(st.session_state, 'all_s_noise_specs', None),
                                            trace_names_s,
                                            motion_type=st.session_state.motion_type,
                                            phase="S",
                                            snr_threshold=st.session_state.snr_threshold
                                        )
                                        st.rerun()
            else:
                st.info("No S-spectra extracted yet. Click **Extract S-Spectra** in the sidebar.")

    # -------------------------------------------------------------------------
    # TAB 3: Iterative Bayesian Source Parameter Estimation (IB-SPE)
    # -------------------------------------------------------------------------
    if plot_notices:
        with plot_notice_slot.container():
            for _msg in plot_notices:
                st.success(_msg)

    with tab3:
        st.session_state["ibspe_bulk_extras_builder"] = _bulk_extras_builder
        render_ibspe_tab()

    # -------------------------------------------------------------------------
    # TAB 4: AI Dashboard
    # -------------------------------------------------------------------------
    with tab4:
        create_ai_dashboard()

    # -------------------------------------------------------------------------
    # TAB 5: Logs
    # -------------------------------------------------------------------------
    with tab5:
        st.header("Analysis Logs")
        st.text_area("Live Event Log", st.session_state.log_messages, height=450, key="log_view")
        if st.button("Clear Log Console"):
            st.session_state.log_messages = "Logs cleared.\n"
            st.rerun()

    # -------------------------------------------------------------------------
    # TAB 6: About & Help
    # -------------------------------------------------------------------------
    with tab6:
        st.header("About & Documentation")
        st.markdown("""
        ### Source Parameters & Amplitude Spectra

        This module extracts physically normalized seismic Fourier Amplitude Spectra (FAS) and provides
        hierarchical source parameter inversion using **Iterative Bayesian Inversion (IB-SPE)**.

        #### Motion Types & Dimensions
        | Motion Type | Time-Domain Unit | Fourier Amplitude Spectrum (FAS) | Power Spectral Density (PSD) |
        | :--- | :--- | :--- | :--- |
        | **Displacement** | $\\text{m}$ | $\\text{m}\\cdot\\text{s}$ (or $\\text{m}/\\text{Hz}$) | $\\text{m}^2/\\text{Hz}$ (or $\\text{m}^2\\cdot\\text{s}$) |
        | **Velocity** | $\\text{m}/\\text{s}$ | $\\text{m}$ (or $(\\text{m}/\\text{s})/\\text{Hz}$) | $(\\text{m}/\\text{s})^2/\\text{Hz}$ (or $\\text{m}^2/\\text{s}$) |
        | **Acceleration** | $\\text{m}/\\text{s}^2$ | $\\text{m}/\\text{s}$ (or $(\\text{m}/\\text{s}^2)/\\text{Hz}$) | $(\\text{m}/\\text{s}^2)^2/\\text{Hz}$ |

        #### Theoretical Brune (1970) Source Models:
        - **Displacement**: $\\Omega(f) = \\frac{\\Omega_0}{1 + (f/f_c)^n}$
        - **Velocity**: $V(f) = 2\\pi f \\cdot \\Omega(f) = \\frac{2\\pi f \\cdot \\Omega_0}{1 + (f/f_c)^n}$
        - **Acceleration**: $A(f) = (2\\pi f)^2 \\cdot \\Omega(f) = \\frac{(2\\pi f)^2 \\cdot \\Omega_0}{1 + (f/f_c)^n}$

        #### Workflow Guide:
        1. **Load Waveforms**: Upload SAC files or transfer from Data Processing. Specify StationXML or PAZs if instrument deconvolution is required.
        2. **Configure Extraction**: Select desired motion type (`Displacement`, `Velocity`, or `Acceleration`), windowing strategy, and frequency range.
        3. **Extract Phase Spectra**: Window P-waves and S-waves, taper edges, and isolate pre-arrival noise floors for SNR thresholding.
        4. **Inspect Results**: Check shaded window alignments in the Waveform Stack and verify frequency-domain spectra in the Results tab.
        5. **Iterative Bayesian (IB-SPE)**: Proceed to the IB-SPE tab for hierarchical MCMC source inversion, path $t^*$ attenuation correction, and site response isolation.
        """)

    # Refresh the sidebar status with what this run loaded or extracted.
    _render_data_status(_status_slot)


if __name__ == "__main__":
    main()
