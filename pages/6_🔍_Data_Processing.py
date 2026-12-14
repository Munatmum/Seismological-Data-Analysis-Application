"""
Advanced Seismic Data Processing, SAC PPK & Spectral QC Workbench (rdseed & SAC Pro)
Streamlit Application Page
"""
import streamlit as st
import sys
import os
import io
import glob
import tempfile
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import obspy
from obspy import Stream, Trace, Inventory, UTCDateTime

# Path configuration for reliable imports across all environments
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
root_dir = os.path.abspath(os.path.join(current_dir, '..', '..'))

for p in [parent_dir, root_dir, os.path.join(root_dir, 'backend')]:
    if p not in sys.path:
        sys.path.insert(0, p)

from modules.data_processing import (
    loader, preprocessing, metadata, converter, extractor, sac_ppk, sac_header
)
from modules.data_processing.metadata import MetadataManager

from utils.plotting import plot_waveforms_plotly

# Set Page Config
st.set_page_config(
    page_title="Data Processing, rdseed & SAC PPK",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        font-size: 1.02rem;
        color: #555;
        margin-bottom: 1rem;
    }
    .metric-badge {
        display: inline-block;
        background: #E3F2FD;
        color: #0D47A1;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.88rem;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .folder-box {
        background-color: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 6px;
        padding: 10px 14px;
        margin-top: 6px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if 'current_stream' not in st.session_state:
    st.session_state.current_stream = None
if 'processed_stream' not in st.session_state:
    st.session_state.processed_stream = None
if 'current_inventory' not in st.session_state:
    st.session_state.current_inventory = None
if 'archive_inspection' not in st.session_state:
    st.session_state.archive_inspection = None

# Dedicated state for Tab 5 (Spectrum QC) and Tab 6 (SAC PPK)
if 'spec_qc_stream' not in st.session_state:
    st.session_state.spec_qc_stream = None
if 'spec_qc_selected_ids' not in st.session_state:
    st.session_state.spec_qc_selected_ids = None
if 'sac_inspector_stream' not in st.session_state:
    st.session_state.sac_inspector_stream = None

if 'ppk_stream' not in st.session_state:
    st.session_state.ppk_stream = None
if 'manual_picks' not in st.session_state:
    st.session_state.manual_picks = []
if 'ppk_page_num' not in st.session_state:
    st.session_state.ppk_page_num = 1
if 'ppk_picking_mode' not in st.session_state:
    st.session_state.ppk_picking_mode = 'P'
if 'ppk_is_cut_active' not in st.session_state:
    st.session_state.ppk_is_cut_active = False
if 'ppk_cut_start' not in st.session_state:
    st.session_state.ppk_cut_start = 0.0
if 'ppk_cut_end' not in st.session_state:
    st.session_state.ppk_cut_end = 30.0
# MARKALL: one click marks the same arrival on every component of that station
if 'ppk_mark_all_components' not in st.session_state:
    st.session_state.ppk_mark_all_components = True


def ppk_sibling_traces(stream, ref_trace, tolerance_s: float = 1.0):
    """Every trace recording the same ground motion as ``ref_trace``.

    Same network, station and location code, overlapping in time, but a
    different channel -- i.e. the other components of the same sensor.  The
    time tolerance allows for the sub-sample start-time differences that are
    normal between components of one instrument.
    """
    out = []
    if ref_trace is None or stream is None:
        return out
    for tr in stream:
        if tr is ref_trace:
            continue
        if tr.stats.station != ref_trace.stats.station:
            continue
        if (tr.stats.network or "") != (ref_trace.stats.network or ""):
            continue
        if (tr.stats.location or "") != (ref_trace.stats.location or ""):
            continue
        if tr.stats.channel == ref_trace.stats.channel:
            continue
        # Components of one sensor are often cut at starts a few seconds apart (up to
        # ~11 s in the IS data), so overlap in time is the test, not equal start times.
        if (tr.stats.starttime > ref_trace.stats.endtime + tolerance_s
                or tr.stats.endtime < ref_trace.stats.starttime - tolerance_s):
            continue
        out.append(tr)
    return out


def ppk_record_pick(stream, trace, phase, abs_time, weight, polarity):
    """Add (or replace) one phase pick on one trace, as a manual_picks entry.

    The absolute arrival time is the thing that is physically true, so each
    trace stores its own relative time measured from its own start -- the
    components of one sensor do not always start on exactly the same sample.
    """
    rel_t = float(abs_time - trace.stats.starttime)
    trace_st_str = str(trace.stats.starttime.isoformat())
    sta = trace.stats.station
    chan = trace.stats.channel

    st.session_state.manual_picks = [
        p for p in st.session_state.manual_picks
        if not (
            p.get('station') == sta
            and p.get('phase') == phase
            and (p.get('channel') == chan or not p.get('channel'))
            and (not p.get('trace_starttime') or p.get('trace_starttime') == trace_st_str)
        )
    ]
    st.session_state.manual_picks.append({
        "network": trace.stats.network,
        "station": sta,
        "location": trace.stats.location,
        "channel": chan,
        "trace_id": trace.id,
        "trace_starttime": trace_st_str,
        "phase": phase,
        "rel_time_s": round(rel_t, 4),
        "time": abs_time,
        "time_str": abs_time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        if hasattr(abs_time, 'strftime') else str(abs_time),
        "weight": weight,
        "polarity": polarity,
    })
    return rel_t


# Download files are built when the button is pressed, not on every rerun:
# writing and zipping a few hundred traces took ~27 s per click otherwise.
_DL_LAZY = "callable" in (getattr(st.download_button, "__doc__", "") or "")


def _lazy_download(label, build, file_name, mime, key, **kw):
    """A download button whose bytes come from ``build()`` only when needed."""
    if _DL_LAZY:
        st.download_button(label, data=build, file_name=file_name, mime=mime, key=key, **kw)
        return
    if st.button(f"Prepare: {label}", key=key + "_prep", **kw):   # older Streamlit
        st.session_state[key + "_bytes"] = build()
    data = st.session_state.get(key + "_bytes")
    if data:
        st.download_button(label, data=data, file_name=file_name, mime=mime, key=key, **kw)


def _sac_zip_bytes(stream, inventory) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        paths = converter.write_sac_files(stream, output_dir=tmp, inventory=inventory)
        return extractor.create_zip_archive(paths, base_dir=tmp).getvalue()


def _mseed_bytes(stream) -> bytes:
    buf = io.BytesIO()
    stream.write(buf, format="MSEED")
    return buf.getvalue()


def _qc_metrics_cached(tr):
    """Spectral QC metrics of one trace, remembered for this session."""
    d = tr.data
    sig = (tr.id, str(tr.stats.starttime), int(tr.stats.npts), float(tr.stats.sampling_rate),
           float(np.nansum(d)) if len(d) else 0.0,
           float(np.nanmax(np.abs(d))) if len(d) else 0.0)
    cache = st.session_state.setdefault("_dp_qc_cache", {})
    if sig not in cache:
        if len(cache) > 20000:
            cache.clear()
        cache[sig] = sac_ppk.compute_spectrum_qc_metrics(tr)
    return cache[sig]


def _ppk_rerun():
    """Rerun the SAC PPK fragment alone when possible, otherwise the page."""
    try:
        st.rerun(scope="fragment")
    except TypeError:                       # Streamlit without rerun scopes
        st.rerun()
    except Exception as exc:                # not allowed during a full-page run
        from streamlit.errors import StreamlitAPIException
        if not isinstance(exc, StreamlitAPIException):
            raise
        st.rerun()


def render_folder_selector(label: str, default_path: str, key_prefix: str) -> str:
    """
    Interactive Folder Selection & Destination Manager Widget.
    Provides preset buttons, custom path entry, status indicator, and directory browsing.
    """
    st.markdown(f"**📁 {label}**")
    
    preset_col1, preset_col2, preset_col3 = st.columns(3)
    p1 = preset_col1.button("Default Folder", key=f"{key_prefix}_preset_def")
    p2 = preset_col2.button("./extracted_data", key=f"{key_prefix}_preset_ext")
    p3 = preset_col3.button("./data/sac_output", key=f"{key_prefix}_preset_sac")

    current_val = default_path
    if p1:
        current_val = default_path
    elif p2:
        current_val = "./extracted_data"
    elif p3:
        current_val = "./data/sac_output"

    dest_folder = st.text_input(
        "Destination Path (relative or absolute)",
        value=current_val,
        key=f"{key_prefix}_path_input"
    )

    abs_path = os.path.abspath(dest_folder)
    folder_exists = os.path.exists(abs_path)
    
    st.markdown(
        f"<div class='folder-box'>"
        f"📍 <strong>Target Directory:</strong> <code>{abs_path}</code><br/>"
        f"Status: {'✅ Directory exists' if folder_exists else '✨ Directory will be created on save'}"
        f"</div>",
        unsafe_allow_html=True
    )
    return dest_folder


def render_header():
    st.markdown('<div class="main-header">🔍 Seismic Workbench & SAC Studio</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Multi-event extraction (rdseed), format conversion, response studio, '
        'signal conditioning, spectral quality control (QC) & culling, and interactive SAC PPK multi-waveform picking.</div>',
        unsafe_allow_html=True
    )


def main():
    render_header()

    # Organized Tabs (Spectrum QC & SAC PPK placed as the LAST two tabs)
    def _src_default(key):
        """'Use active stream' is the default once a stream is loaded; a choice
        already made by the user (or set by the loading tab) is kept."""
        if key in st.session_state and st.session_state[key] in ("📁 Upload", "🌐 Use active stream"):
            return {}
        st.session_state.pop(key, None)
        has_active = (st.session_state.get("processed_stream") is not None
                      or st.session_state.get("current_stream") is not None)
        return {"index": 1 if has_active else 0}

    tab0, tab_load, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🌐 Download Data (FDSN)",
        "📂 Load Waveforms & StationXML",
        "🗂️ SEED / MiniSEED Extractor (rdseed)",
        "🔄 Format Converter & SAC Header Studio",
        "📡 Instrument Response & PAZ Studio",
        "⚙️ Signal Conditioning & Preprocessing",
        "🔬 Spectrum Inspection & QC Culling",
        "🎯 SAC PPK (Phase Picker Studio)"
    ], key="dp_main_tabs")

    # =========================================================================
    # TAB 0: Download from FDSN data centres (event -> stations -> preview -> download)
    # =========================================================================
    with tab0:
        from modules.data_processing.fetch_ui import render_download_tab
        render_download_tab()

    # =========================================================================
    # TAB: Load waveforms and station metadata for the whole page
    # =========================================================================
    with tab_load:
        from modules.data_processing.load_tab import render_load_tab
        render_load_tab(loader)

    # =========================================================================
    # TAB 1: SEED / MiniSEED Extractor (rdseed Pro)
    # =========================================================================
    with tab1:
        st.subheader("🗂️ Demultiplex & Extract Waveforms / Responses (rdseed Pro)")
        st.markdown(
            "Extract multiplexed multi-station / multi-event **SEED**, **MiniSEED**, or **ZIP** archives into "
            "individual SAC/MiniSEED traces, StationXML, RESP files, and SAC Poles & Zeros."
        )

        # The example data are offered in the "Load Waveforms & StationXML" tab.

        col_input1, col_input2 = st.columns([1.2, 1])

        with col_input1:
            st.markdown("##### 1. Select Waveform Archive")
            uploaded_archive = st.file_uploader(
                "Upload SEED / MiniSEED / SAC / ZIP File",
                type=['mseed', 'miniseed', 'seed', 'sac', 'zip', 'ms', 'dataless'],
                key="tab1_uploader"
            )
            server_path = st.text_input(
                "Or Local Server File/Folder Path",
                value="",
                placeholder="C:/data/events/2026_download.mseed or /path/to/archive",
                key="tab1_server_path"
            )

        with col_input2:
            st.markdown("##### 2. Optional Station Metadata (StationXML / RESP)")
            uploaded_meta = st.file_uploader(
                "Upload StationXML / Dataless SEED",
                type=['xml', 'stationxml', 'dataless', 'seed'],
                key="tab1_meta_uploader"
            )
            meta_server_path = st.text_input(
                "Or Server Metadata Path",
                value="",
                placeholder="C:/data/metadata/stations.xml",
                key="tab1_meta_path"
            )

        # Load Metadata
        loaded_inv = None
        if uploaded_meta:
            try:
                loaded_inv = loader.load_inventory(uploaded_meta)
                st.session_state.current_inventory = loaded_inv
            except Exception as e:
                st.warning(f"Could not parse uploaded metadata: {e}")
        elif meta_server_path and os.path.exists(meta_server_path):
            try:
                loaded_inv = loader.load_inventory(meta_server_path)
                st.session_state.current_inventory = loaded_inv
            except Exception as e:
                st.warning(f"Could not load metadata from path: {e}")

        # Load Waveforms & Probe for Embedded Metadata
        raw_stream = None
        active_seed_source = None
        if uploaded_archive is not None:
            active_seed_source = uploaded_archive
            try:
                raw_stream = loader.load_waveform(uploaded_archive)
            except Exception as e:
                st.error(f"Error reading archive: {e}")
        elif server_path and (os.path.exists(server_path) or os.path.isdir(server_path)):
            active_seed_source = server_path
            try:
                raw_stream = loader.load_waveform(server_path)
            except Exception as e:
                st.error(f"Error reading server path: {e}")

        # Probe for embedded station metadata / responses directly inside the SEED archive
        seed_inventory = None
        if active_seed_source is not None:
            try:
                seed_inventory = loader.extract_inventory_from_seed(active_seed_source)
            except Exception:
                seed_inventory = None

        if loaded_inv is None and seed_inventory is not None and len(seed_inventory) > 0:
            loaded_inv = seed_inventory
            st.session_state.current_inventory = loaded_inv

        # Visual notification when embedded SEED metadata/responses are detected
        if seed_inventory is not None and len(seed_inventory) > 0:
            total_seed_stas = sum(len(net) for net in seed_inventory)
            total_seed_chas = sum(len(sta) for net in seed_inventory for sta in net)
            has_resp = any(getattr(cha, 'response', None) is not None for net in seed_inventory for sta in net for cha in sta)
            st.success(
                f"✨ **Embedded Station Metadata & Responses detected inside the SEED archive.** "
                f"Found **{len(seed_inventory)}** network(s), **{total_seed_stas}** station(s), and "
                f"**{total_seed_chas}** channel(s)"
                f"{' with instrument response stages' if has_resp else ''}. "
                f"Response (RESP) files, SAC Poles & Zeros (SAC_PZs), and StationXML will be extracted directly from this file — "
                f"**no external StationXML is required.**"
            )

        if raw_stream and len(raw_stream) > 0:
            st.session_state.current_stream = raw_stream
            insp = extractor.inspect_archive(raw_stream)
            st.session_state.archive_inspection = insp

            st.divider()
            st.markdown("#### 📊 Archive Inspection Summary")

            mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
            mcol1.metric("Total Traces", insp['total_traces'])
            mcol2.metric("Stations", len(insp['stations']))
            mcol3.metric("Networks", len(insp['networks']))
            mcol4.metric("Sampling Rates", ", ".join([str(r) for r in insp['sampling_rates']]))
            mcol5.metric("Timespan", f"{round(insp['duration_sec'], 1)} s")

            st.markdown(
                f"<div style='margin-top: 5px; margin-bottom: 12px;'>"
                f"<span class='metric-badge'>Stations: {', '.join(insp['stations'][:8])}{'...' if len(insp['stations']) > 8 else ''}</span>"
                f"<span class='metric-badge'>Channels: {', '.join(insp['channels'])}</span>"
                f"<span class='metric-badge'>Start: {insp['start_time']}</span>"
                f"<span class='metric-badge'>End: {insp['end_time']}</span>"
                f"</div>",
                unsafe_allow_html=True
            )

            with st.expander("📋 Detailed Trace Inventory Table", expanded=True):
                st.dataframe(insp['traces_df'], use_container_width=True, height=220)

            if not insp['gaps_df'].empty:
                with st.expander("⚠️ Data Gaps & Overlaps Detected", expanded=False):
                    st.dataframe(insp['gaps_df'], use_container_width=True)

            st.divider()
            st.markdown("#### ⚙️ Extraction & Demultiplexing Configuration")

            active_inv = loaded_inv or st.session_state.current_inventory or seed_inventory
            has_meta = (active_inv is not None and len(active_inv) > 0) or (active_seed_source is not None and seed_inventory is not None)

            ecol1, ecol2, ecol3 = st.columns(3)
            with ecol1:
                target_format = st.selectbox("Waveform Format", ["SAC", "MSEED"], key="tab1_target_fmt")
                org_scheme = st.selectbox(
                    "Directory Organization",
                    ["station", "sds", "date", "flat", "organized"],
                    format_func=lambda x: {
                        "station": "📁 Subfolder by Station (STA/NET.STA...)",
                        "sds": "📁 SDS Structure (YEAR/NET/STA/CHA.D/)",
                        "date": "📁 Subfolder by Date (YYYY-MM-DD/)",
                        "flat": "📄 Flat (all files in destination root)",
                        "organized": "🗂️ Categorized (waveforms/, metadata/, responses/)"
                    }.get(x, x),
                    key="tab1_org_scheme"
                )

            with ecol2:
                st.markdown("**rdseed Extraction Targets:**")
                extract_wf = st.checkbox("Extract Waveforms", value=True, key="tab1_ex_wf")
                extract_pz = st.checkbox(
                    "Extract SAC Poles & Zeros (SAC_PZs)",
                    value=True,
                    disabled=not has_meta,
                    help="Extract SAC Poles and Zeros with poles, zeros, sensitivity, and normalization factor A0" + (" (Enabled from embedded SEED)" if seed_inventory else ""),
                    key="tab1_ex_pz"
                )
                extract_resp = st.checkbox(
                    "Extract Response Files (RESP)",
                    value=True,
                    disabled=not has_meta,
                    help="Extract authentic rdseed-format RESP files" + (" directly from SEED container" if seed_inventory else ""),
                    key="tab1_ex_resp"
                )
                extract_xml = st.checkbox(
                    "Extract StationXML",
                    value=True,
                    disabled=not has_meta,
                    help="Generate stations.xml inventory file" + (" from embedded SEED metadata" if seed_inventory else ""),
                    key="tab1_ex_xml"
                )
                extract_csv = st.checkbox(
                    "Extract Station Summary Table (CSV)",
                    value=True,
                    disabled=not has_meta,
                    help="Export station coordinates and sensor table as CSV",
                    key="tab1_ex_csv"
                )

            with ecol3:
                st.markdown("**Preprocessing on Extraction:**")
                merge_traces = st.checkbox("Merge continuous traces", value=False, key="tab1_merge_tr")
                gap_fill = st.selectbox("Gap fill method", ["None", "0", "interpolate"], index=0, key="tab1_gap_fill")

            # Interactive Folder Selection
            st.divider()
            out_folder_name = render_folder_selector(
                "Select Output Destination Directory",
                default_path="./extracted_seismic_data",
                key_prefix="tab1_out"
            )

            bcol1, bcol2, bcol3 = st.columns([1.2, 1, 1])

            if bcol1.button("🚀 Extract All to Destination Folder", type="primary", use_container_width=True, key="tab1_extract_btn"):
                with st.spinner("Extracting waveforms, responses, and metadata..."):
                    try:
                        fill_val = 0.0 if gap_fill == "0" else (gap_fill if gap_fill == "interpolate" else None)
                        res = extractor.extract_seed_bundle(
                            stream=raw_stream,
                            output_dir=out_folder_name,
                            inventory=active_inv,
                            seed_source=active_seed_source,
                            extract_waveforms=extract_wf,
                            waveform_format=target_format,
                            subfolder_scheme=org_scheme,
                            extract_stationxml=extract_xml,
                            extract_pazs=extract_pz,
                            extract_resp=extract_resp,
                            extract_station_csv=extract_csv,
                            merge_continuous_traces=merge_traces,
                            gap_fill_value=fill_val
                        )
                        st.success(
                            f"✅ Successfully extracted **{res['total_files']}** files into `{res['output_dir']}`!\n\n"
                            f"• Waveforms: {len(res['waveform_files'])}\n"
                            f"• RESP files: {len(res['response_files'])}\n"
                            f"• SAC_PZs files: {len(res['paz_files'])}\n"
                            f"• Metadata files: {len(res['metadata_files'])}"
                        )
                    except Exception as e:
                        st.error(f"Extraction failed: {e}")

            if bcol2.button("📦 Create & Download ZIP", use_container_width=True, key="tab1_zip_btn"):
                with st.spinner("Demultiplexing and generating complete ZIP package..."):
                    try:
                        with tempfile.TemporaryDirectory() as tmp_dir:
                            fill_val = 0.0 if gap_fill == "0" else (gap_fill if gap_fill == "interpolate" else None)
                            res = extractor.extract_seed_bundle(
                                stream=raw_stream,
                                output_dir=tmp_dir,
                                inventory=active_inv,
                                seed_source=active_seed_source,
                                extract_waveforms=extract_wf,
                                waveform_format=target_format,
                                subfolder_scheme=org_scheme,
                                extract_stationxml=extract_xml,
                                extract_pazs=extract_pz,
                                extract_resp=extract_resp,
                                extract_station_csv=extract_csv,
                                merge_continuous_traces=merge_traces,
                                gap_fill_value=fill_val
                            )
                            all_files = res['waveform_files'] + res['response_files'] + res['paz_files'] + res['metadata_files']
                            zip_buffer = extractor.create_zip_archive(all_files, base_dir=tmp_dir)

                        st.download_button(
                            label="⬇️ Download ZIP Archive",
                            data=zip_buffer.getvalue(),
                            file_name="extracted_seismic_bundle.zip",
                            mime="application/zip",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Failed to generate ZIP: {e}")

            if bcol3.button("📡 Extract RESP & PAZ Only", disabled=not has_meta, use_container_width=True, help="Fast extraction of only response and PAZ files without writing waveforms", key="tab1_quick_resp_btn"):
                with st.spinner("Extracting response and PAZ files from SEED metadata..."):
                    try:
                        res_p = extractor.extract_responses_and_pazs(
                            source_or_inventory=active_seed_source or active_inv,
                            output_dir=out_folder_name,
                            extract_pazs=extract_pz,
                            extract_resp=extract_resp,
                            extract_stationxml=extract_xml,
                            extract_station_csv=extract_csv,
                            subfolder_scheme=org_scheme
                        )
                        st.success(
                            f"✅ Extracted **{res_p['total_files']}** response/metadata files into `{out_folder_name}`!\n\n"
                            f"• RESP files: {len(res_p['response_files'])}\n"
                            f"• SAC_PZs files: {len(res_p['paz_files'])}\n"
                            f"• StationXML / CSV: {len(res_p['metadata_files'])}"
                        )
                    except Exception as e:
                        st.error(f"Response extraction failed: {e}")

    # =========================================================================
    # =========================================================================
    # TAB 2: Format Converter & SAC Header Studio
    # =========================================================================
    with tab2:
        st.subheader("🔄 Waveform Format Converter & SAC Header Studio")
        st.markdown(
            "Bidirectional waveform format conversion (**MiniSEED ⟷ SAC ⟷ ASCII ⟷ WAV**) and "
            "**Interactive SAC Header Inspector & Batch Enricher** to audit headers, populate missing event/station metadata, "
            "and automatically compute geodetic distances (`DIST`, `GCARC`, `AZ`, `BAZ`)."
        )

        tab2_tool_mode = st.radio(
            "Select Tool Mode",
            [
                "🔄 Waveform Format Converter (MiniSEED ⟷ SAC)",
                "🏷️ SAC Header Inspector & Batch Enricher (Auto-Compute Geodetics & Hypocenter)"
            ],
            horizontal=True,
            key="tab2_tool_mode"
        )

        if "Format Converter" in tab2_tool_mode:
            ccol1, ccol2 = st.columns(2)

            with ccol1:
                st.markdown("##### 1. Source Files")
                conv_files = st.file_uploader(
                    "Upload File(s) to Convert",
                    type=['mseed', 'miniseed', 'sac', 'seed', 'ms'],
                    accept_multiple_files=True,
                    key="tab2_conv_uploader"
                )
                conv_meta = st.file_uploader(
                    "Optional StationXML for SAC Headers",
                    type=['xml', 'stationxml'],
                    key="tab2_meta_uploader"
                )

            with ccol2:
                st.markdown("##### 2. Conversion Settings")
                target_fmt = st.selectbox("Target Format", ["SAC", "MSEED", "ASCII", "WAV"], index=0, key="tab2_target_fmt")
                conv_subfolder = st.selectbox(
                    "Grouping",
                    ["flat", "station", "date", "sds"],
                    format_func=lambda x: {
                        "flat": "Flat (all in target directory)",
                        "station": "Subfolders by Station (STA/)",
                        "date": "Subfolders by Date (YYYY-MM-DD/)",
                        "sds": "SDS Hierarchy"
                    }.get(x, x),
                    key="tab2_grouping"
                )

            conv_out_dir = render_folder_selector(
                "Select Output Destination for Converted Files",
                default_path="./converted_waveforms",
                key_prefix="tab2_out"
            )

            if conv_files and len(conv_files) > 0:
                st.info(f"Selected {len(conv_files)} file(s) for conversion to **{target_fmt}**.")

                if st.button("🚀 Convert and Save Files", type="primary", key="tab2_run_btn"):
                    inv_to_use = None
                    if conv_meta:
                        try:
                            inv_to_use = loader.load_inventory(conv_meta)
                        except Exception:
                            pass
                    elif st.session_state.current_inventory:
                        inv_to_use = st.session_state.current_inventory

                    with st.spinner("Converting files..."):
                        try:
                            temp_in_paths = []
                            with tempfile.TemporaryDirectory() as temp_in_dir:
                                for uf in conv_files:
                                    tp = os.path.join(temp_in_dir, uf.name)
                                    with open(tp, "wb") as f:
                                        f.write(uf.getbuffer())
                                    temp_in_paths.append(tp)

                                out_paths, errs = converter.convert_files(
                                    input_paths=temp_in_paths,
                                    output_dir=conv_out_dir,
                                    target_format=target_fmt,
                                    inventory=inv_to_use,
                                    subfolder_by=conv_subfolder if conv_subfolder != "flat" else None
                                )

                            if out_paths:
                                st.success(f"✅ Successfully converted {len(out_paths)} files into `{conv_out_dir}`.")
                                if errs:
                                    st.warning(f"Encountered {len(errs)} errors:\n" + "\n".join(errs[:5]))

                                zip_buf = extractor.create_zip_archive(out_paths, base_dir=conv_out_dir)
                                st.download_button(
                                    label="⬇️ Download Converted Files as ZIP",
                                    data=zip_buf.getvalue(),
                                    file_name=f"converted_{target_fmt.lower()}_files.zip",
                                    mime="application/zip"
                                )
                        except Exception as e:
                            st.error(f"Conversion failed: {e}")

        else:
            # Mode 2: SAC Header Inspector & Batch Enricher
            def _cb_enrich_sac_headers():
                st_to_enrich = st.session_state.get("sac_inspector_stream")
                if not st_to_enrich or len(st_to_enrich) == 0:
                    return

                inv_to_use = None
                insp_meta_file = st.session_state.get("tab2_insp_meta_up")
                use_active_inv = st.session_state.get("tab2_use_active_inv", False)
                if insp_meta_file:
                    try:
                        inv_to_use = loader.load_inventory(insp_meta_file)
                        st.session_state.current_inventory = inv_to_use
                    except Exception:
                        pass
                elif use_active_inv and st.session_state.get("current_inventory"):
                    inv_to_use = st.session_state.current_inventory

                evla_val = float(st.session_state.get("tab2_evla_in", 0.0))
                evlo_val = float(st.session_state.get("tab2_evlo_in", 0.0))
                evdp_val = float(st.session_state.get("tab2_evdp_in", 10.0))
                mag_val = float(st.session_state.get("tab2_mag_in", 3.0))
                ot_val = str(st.session_state.get("tab2_ot_in", "") or "").strip()
                force_recomp = bool(st.session_state.get("tab2_force_recomp_dist", False))

                ev_dict = {
                    "latitude": evla_val if (evla_val != 0.0 or evlo_val != 0.0) else None,
                    "longitude": evlo_val if (evla_val != 0.0 or evlo_val != 0.0) else None,
                    "depth": evdp_val if evdp_val is not None else None,
                    "magnitude": mag_val if mag_val != 0.0 else None,
                    "origin_time": ot_val if ot_val else None
                }

                enriched_st, summary = sac_header.enrich_sac_headers(
                    stream=st_to_enrich,
                    event_info=ev_dict,
                    inventory=inv_to_use,
                    force_recompute_dist=force_recomp
                )
                st.session_state.sac_inspector_stream = enriched_st
                st.session_state.tab2_enrich_msg = (
                    f"Enriched {summary['total_traces']} traces! "
                    f"Updated event coords on {summary['event_coords_updated']} traces, "
                    f"station coords on {summary['station_coords_updated']} traces, and "
                    f"computed DIST on {summary['distance_calculated']} traces."
                )

            st.markdown("##### 1. Waveform Stream Source")
            insp_src_col1, insp_src_col2 = st.columns([1.3, 1])

            with insp_src_col1:
                insp_src_mode = st.radio(
                    "Waveform source",
                    ["📁 Upload", "🌐 Use active stream"],
                    horizontal=True,
                    key="tab2_insp_src_mode",
                    **_src_default("tab2_insp_src_mode")
                )

            insp_stream = None

            if "📁" in insp_src_mode:
                with insp_src_col1:
                    insp_upload = st.file_uploader(
                        "Upload SAC / MiniSEED File(s) to Inspect",
                        type=['sac', 'mseed', 'miniseed', 'seed', 'ms'],
                        accept_multiple_files=True,
                        key="tab2_insp_upload"
                    )
                    insp_path = st.text_input(
                        "Or Local Folder / File Path",
                        value="",
                        placeholder="C:/data/sac_files or ./extracted_seismic_data",
                        key="tab2_insp_path"
                    )

                with insp_src_col2:
                    st.markdown("**Waveform Buffer Control**")
                    if st.button("🔄 Reload Original Waveforms", use_container_width=True, help="Discards header modifications and reloads the original uploaded files from disk"):
                        st.session_state.tab2_force_reload = True
                        st.session_state.pop("tab2_enrich_msg", None)
                        st.rerun()

                # Input signature, so that enriched waveforms are not overwritten on reruns.
                upload_sig = tuple((getattr(f, "name", ""), getattr(f, "size", 0)) for f in insp_upload) if insp_upload else None
                path_sig = (insp_path, os.path.getmtime(insp_path) if (insp_path and os.path.exists(insp_path)) else 0) if insp_path else None
                force_reload = st.session_state.pop("tab2_force_reload", False)

                new_upload = (upload_sig is not None) and (upload_sig != st.session_state.get("tab2_last_upload_sig") or force_reload)
                new_path = (path_sig is not None) and (path_sig != st.session_state.get("tab2_last_path_sig") or force_reload)

                if new_upload:
                    try:
                        st_comb = Stream()
                        for f in insp_upload:
                            sub = loader.load_waveform(f)
                            for tr in sub:
                                st_comb.append(tr)
                        st.session_state.sac_inspector_stream = st_comb
                        st.session_state.tab2_last_upload_sig = upload_sig
                        st.session_state.pop("tab2_enrich_msg", None)
                    except Exception as e:
                        st.error(f"Error loading files: {e}")
                elif new_path:
                    try:
                        st.session_state.sac_inspector_stream = loader.load_waveform(insp_path)
                        st.session_state.tab2_last_path_sig = path_sig
                        st.session_state.pop("tab2_enrich_msg", None)
                    except Exception as e:
                        st.error(f"Error loading path: {e}")
                elif not insp_upload and not insp_path:
                    st.session_state.tab2_last_upload_sig = None
                    st.session_state.tab2_last_path_sig = None
                    st.session_state.sac_inspector_stream = None
                    st.session_state.pop("tab2_enrich_msg", None)

                insp_stream = st.session_state.get("sac_inspector_stream")
            else:
                insp_stream = st.session_state.get("sac_inspector_stream") or st.session_state.get("processed_stream") or st.session_state.get("current_stream") or st.session_state.get("ppk_stream")
                if insp_stream:
                    st.session_state.sac_inspector_stream = insp_stream

            if insp_stream and len(insp_stream) > 0:
                st.divider()
                st.markdown("##### 2. SAC Header Audit & Diagnostic Status")

                df_headers = sac_header.inspect_sac_headers(insp_stream)

                tot_traces = len(df_headers)
                complete_count = sum(1 for s in df_headers['Status'] if 'Complete' in s)
                missing_dist_count = sum(1 for s in df_headers['Status'] if 'Missing DIST' in s or 'Computeable' in s)
                missing_ev_count = sum(1 for s in df_headers['Status'] if 'Missing EVLA' in s or 'Missing EVDP' in s)
                missing_sta_count = sum(1 for s in df_headers['Status'] if 'Missing STLA' in s)

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Total Traces", tot_traces)
                m2.metric("Complete Traces", complete_count, f"{round(complete_count/max(1, tot_traces)*100)}%")
                m3.metric("Need DIST", missing_dist_count)
                m4.metric("Need Hypocenter", missing_ev_count)
                m5.metric("Need Station Coords", missing_sta_count)

                st.dataframe(df_headers, use_container_width=True, height=280)
                st.download_button(
                    label="⬇️ Export SAC Header Table (CSV)",
                    data=df_headers.to_csv(index=False),
                    file_name="sac_header_audit.csv",
                    mime="text/csv",
                    key="tab2_export_audit_csv"
                )

                st.divider()
                st.markdown("##### 2b. Complete Written SAC Headers & SAC `lh` (List Header) Inspector")
                st.markdown(
                    "Inspect all actual written headers present in the SAC files (equivalent to running `lh` in the SAC desktop application). "
                    "Review all headers across all loaded traces simultaneously in a complete catalog table, or view the authentic terminal format for any selected trace."
                )

                lh_tab1, lh_tab2 = st.tabs(["📋 Complete Written Headers Table", "💻 Authentic SAC Terminal View (SAC> lh)"])

                with lh_tab1:
                    df_all_sac = sac_header.get_all_sac_headers_df(insp_stream)
                    st.dataframe(df_all_sac, use_container_width=True, height=300)
                    st.download_button(
                        label="⬇️ Export Complete Written SAC Headers (CSV)",
                        data=df_all_sac.to_csv(index=False),
                        file_name="all_written_sac_headers.csv",
                        mime="text/csv",
                        key="tab2_export_all_sac_csv"
                    )

                with lh_tab2:
                    trace_opts = [
                        f"Trace {i+1}: {tr.id} ({getattr(tr.stats, '_sac_filename', tr.id + '.sac')})"
                        for i, tr in enumerate(insp_stream)
                    ]
                    sel_tr_col1, _ = st.columns([2, 1])
                    with sel_tr_col1:
                        sel_idx = st.selectbox(
                            "Select Trace to List Header (lh)",
                            options=range(len(trace_opts)),
                            format_func=lambda x: trace_opts[x],
                            key="tab2_lh_trace_sel"
                        )
                    target_tr = insp_stream[sel_idx]
                    sac_fn = getattr(target_tr.stats, "_sac_filename", None) or f"{target_tr.id}.sac"
                    lh_output = sac_header.format_sac_lh(target_tr, file_index=sel_idx + 1, file_name=sac_fn)

                    st.markdown(f"**SAC Terminal Output for `{sac_fn}`:**")
                    st.code(lh_output, language="text")

                    st.download_button(
                        label=f"⬇️ Download Header for Trace {sel_idx+1} (TXT)",
                        data=lh_output,
                        file_name=f"{target_tr.id}_sac_lh.txt",
                        mime="text/plain",
                        key="tab2_download_single_lh"
                    )

                st.divider()
                st.markdown("##### 3. Event Hypocenter & Metadata Enrichment Configuration")
                st.caption("Provide event coordinates and depth to automatically calculate epicentral distance (DIST), great-circle arc (GCARC), and azimuths (AZ, BAZ) for all stations.")

                # Extract default values from existing headers if available
                def_evla = 0.0
                def_evlo = 0.0
                def_evdp = 10.0
                def_mag = 3.0
                def_ot = ""
                for tr in insp_stream:
                    sac = getattr(tr.stats, 'sac', {}) or {}
                    if sac.get('evla') is not None and sac.get('evla') != -12345.0:
                        def_evla = float(sac['evla'])
                    if sac.get('evlo') is not None and sac.get('evlo') != -12345.0:
                        def_evlo = float(sac['evlo'])
                    if sac.get('evdp') is not None and sac.get('evdp') != -12345.0:
                        raw_dp = float(sac['evdp'])
                        def_evdp = raw_dp / 1000.0 if raw_dp > 1000.0 else raw_dp
                    if sac.get('mag') is not None and sac.get('mag') != -12345.0:
                        def_mag = float(sac['mag'])
                    if def_evla != 0.0 and def_evlo != 0.0:
                        break

                ec1, ec2, ec3, ec4, ec5 = st.columns(5)
                evla_in = ec1.number_input("Event Latitude (EVLA)", -90.0, 90.0, value=def_evla, step=0.01, format="%.4f", key="tab2_evla_in")
                evlo_in = ec2.number_input("Event Longitude (EVLO)", -180.0, 360.0, value=def_evlo, step=0.01, format="%.4f", key="tab2_evlo_in")
                evdp_in = ec3.number_input("Event Depth km (EVDP)", 0.0, 700.0, value=def_evdp, step=0.5, format="%.2f", key="tab2_evdp_in")
                mag_in = ec4.number_input("Magnitude (MAG)", -2.0, 10.0, value=def_mag, step=0.1, format="%.2f", key="tab2_mag_in")
                ot_in = ec5.text_input("Origin Time (O)", value=def_ot, placeholder="YYYY-MM-DDTHH:MM:SS", key="tab2_ot_in")

                st.markdown("##### 4. Station Metadata & Geodetic Options")
                sc1, sc2 = st.columns([1.2, 1])
                with sc1:
                    insp_meta_file = st.file_uploader(
                        "Attach StationXML / Dataless SEED to Populate Missing STLA / STLO / STEL",
                        type=['xml', 'stationxml', 'dataless', 'seed'],
                        key="tab2_insp_meta_up"
                    )
                with sc2:
                    use_active_inv = st.checkbox(
                        "Use active inventory from Response / Extractor tab if available",
                        value=bool(st.session_state.current_inventory is not None),
                        key="tab2_use_active_inv"
                    )
                    force_recomp = st.checkbox(
                        "Force recompute DIST from coordinates even if DIST already exists",
                        value=False,
                        help="Check this if you updated the hypocenter and need all station distances refreshed.",
                        key="tab2_force_recomp_dist"
                    )

                st.divider()
                st.markdown("##### 5. Enrich Headers, Save & Cross-Module Transfer")

                act1, act2 = st.columns([1.2, 1.8])
                with act1:
                    if st.button("⚡ Auto-Compute & Enrich SAC Headers", type="primary", use_container_width=True, on_click=_cb_enrich_sac_headers, key="tab2_enrich_btn"):
                        # If for any edge case callback was not invoked, run directly and rerun
                        if not st.session_state.get("tab2_enrich_msg"):
                            _cb_enrich_sac_headers()
                            st.rerun()

                if st.session_state.get("tab2_enrich_msg"):
                    st.success(f"✅ {st.session_state.tab2_enrich_msg}")

                # Folder destination selector
                enrich_out_dir = render_folder_selector(
                    "Destination Directory for Enriched SAC Waveforms",
                    default_path="./data/sac_enriched_waveforms",
                    key_prefix="tab2_enrich_save"
                )

                s_col1, s_col2, s_col3, s_col4 = st.columns(4)

                with s_col1:
                    if st.button("📁 Save to Folder", use_container_width=True, key="tab2_save_folder_btn"):
                        inv_active = st.session_state.current_inventory
                        paths = converter.write_sac_files(
                            st.session_state.sac_inspector_stream,
                            output_dir=enrich_out_dir,
                            inventory=inv_active
                        )
                        st.success(f"Saved {len(paths)} enriched SAC files with all headers to `{enrich_out_dir}`.")

                with s_col2:
                    _insp = st.session_state.sac_inspector_stream
                    _inv2 = st.session_state.current_inventory
                    _lazy_download("⬇️ Download ZIP", lambda: _sac_zip_bytes(_insp, _inv2),
                                   "enriched_sac_waveforms.zip", "application/zip",
                                   key="tab2_download_zip_btn", use_container_width=True)

                with s_col3:
                    if st.button("📊 Send to Source Params", type="primary", use_container_width=True, key="tab2_send_src_btn"):
                        st.session_state.source_params_stream = st.session_state.sac_inspector_stream.copy()
                        for k in ['traces', 'raw_traces', 'all_full_specs', 'all_p_specs', 'all_s_specs']:
                            st.session_state.pop(k, None)
                        import time as _time
                        st.session_state["dp_to_sp_token"] = _time.time()
                        st.session_state["dp_to_sp_inventory"] = st.session_state.get('current_inventory')
                        st.success(f"✅ Sent {len(st.session_state.sac_inspector_stream)} waveforms with enriched headers "
                                   "to Source Parameters; they are loaded there automatically.")
                        try:
                            st.page_link("pages/2_📊_Source_Parameters.py", label="Open Source Parameters", icon="📊")
                        except Exception:
                            st.info("👉 Open Source Parameters in the sidebar.")

                with s_col4:
                    if st.button("🎯 Send to SAC PPK", use_container_width=True, key="tab2_send_ppk_btn"):
                        st.session_state.ppk_stream = st.session_state.sac_inspector_stream.copy()
                        st.session_state.processed_stream = st.session_state.sac_inspector_stream.copy()
                        st.success(f"✅ Transferred {len(st.session_state.sac_inspector_stream)} waveforms to SAC PPK Tab.")
            else:
                st.info("Upload or select waveform files above to inspect and enrich SAC headers.")

    # =========================================================================
    # TAB 3: Instrument Response & PAZ Studio (StationXML <-> SAC_PZs)
    # =========================================================================
    with tab3:
        st.subheader("📡 Instrument Response, Poles & Zeros Studio (StationXML ⟷ SAC_PZs)")
        st.markdown(
            "Inspect instrument sensitivities and Bode response curves, **extract individual SAC Poles & Zeros (SAC_PZs) "
            "files from a multi-station StationXML**, or **combine multiple SAC_PZs files into a single unified StationXML**."
        )

        paz_mode = st.radio(
            "Select Response Operation",
            [
                "📡 Bode Response & Poles/Zeros Viewer",
                "📤 Extract SAC_PZs Files from StationXML (XML ➔ Multiple SAC_PZs)",
                "📥 Convert Multiple SAC_PZs to Single StationXML (SAC_PZs ➔ XML)"
            ],
            horizontal=True,
            key="tab3_paz_mode"
        )

        # ---------------------------------------------------------------------
        # SUB-MODE 1: Bode Viewer & Channel Inspector
        # ---------------------------------------------------------------------
        if "Bode Response" in paz_mode:
            st.markdown("##### 1. Station Metadata Source")
            resp_meta_file = st.file_uploader(
                "Upload StationXML, Full SEED, Dataless SEED, or RESP File",
                type=['xml', 'stationxml', 'resp', 'dataless', 'seed'],
                key="tab3_resp_meta"
            )

            active_inv = None
            if resp_meta_file:
                try:
                    active_inv = loader.load_inventory(resp_meta_file)
                    st.session_state.current_inventory = active_inv
                except Exception as e:
                    st.error(f"Failed to parse metadata: {e}")
            elif st.session_state.current_inventory:
                active_inv = st.session_state.current_inventory

            if active_inv:
                mgr = metadata.MetadataManager(active_inv)
                st_df = mgr.to_dataframe()

                st.markdown("##### 2. Station & Channel Selection")
                rcol1, rcol2, rcol3 = st.columns(3)

                nets = sorted(list(set(st_df['Net'].unique())))
                sel_net = rcol1.selectbox("Network", nets, key="resp_net_sel")

                stas = sorted(list(set(st_df[st_df['Net'] == sel_net]['Sta'].unique())))
                sel_sta = rcol2.selectbox("Station", stas, key="resp_sta_sel")

                sta_row = st_df[(st_df['Net'] == sel_net) & (st_df['Sta'] == sel_sta)].iloc[0]
                channels = sta_row['Channels'] if isinstance(sta_row['Channels'], list) else []
                sel_cha = rcol3.selectbox("Channel", channels if channels else ["BHZ", "HHZ", "SHZ"], key="resp_cha_sel")

                resp_obj = mgr.get_channel_response(sel_net, sel_sta, sel_cha)

                if resp_obj:
                    paz = None
                    try:
                        paz = resp_obj.get_paz()
                    except Exception:
                        if hasattr(resp_obj, 'response_stages'):
                            for stage in resp_obj.response_stages:
                                if hasattr(stage, 'poles') and hasattr(stage, 'zeros'):
                                    paz = stage
                                    break

                    sens = resp_obj.instrument_sensitivity
                    
                    a0_val = getattr(paz, 'normalization_factor', getattr(paz, 'a0', None)) if paz else None
                    stage_gain_val = getattr(paz, 'stage_gain', None) if paz else None
                    poles = getattr(paz, 'poles', []) if paz else []
                    zeros = getattr(paz, 'zeros', []) if paz else []

                    st.markdown("##### 3. Response Parameters")
                    pcol1, pcol2, pcol3 = st.columns(3)
                    pcol1.metric("Sensitivity", f"{sens.value:.4e}" if sens else "N/A", f"{sens.input_units} ➔ {sens.output_units}" if sens else "")
                    pcol2.metric("A0 Normalization", f"{a0_val:.4e}" if a0_val is not None else "N/A")
                    pcol3.metric("Stage Gain", f"{stage_gain_val:.4e}" if stage_gain_val is not None else "N/A")

                    if paz:
                        pzcol1, pzcol2 = st.columns(2)
                        with pzcol1:
                            st.markdown(f"**Poles ({len(poles)}):**")
                            poles_df = pd.DataFrame([{"Real": p.real, "Imag": p.imag} for p in poles])
                            st.dataframe(poles_df, use_container_width=True)
                        with pzcol2:
                            st.markdown(f"**Zeros ({len(zeros)}):**")
                            zeros_df = pd.DataFrame([{"Real": z.real, "Imag": z.imag} for z in zeros])
                            st.dataframe(zeros_df, use_container_width=True)

                    st.markdown("##### 4. Bode Frequency Response (Amplitude & Phase)")
                    unit_choice = st.radio("Response Output Unit", ["VEL (Velocity)", "DISP (Displacement)", "ACC (Acceleration)"], horizontal=True, key="resp_unit_choice")
                    unit_code = unit_choice.split()[0]

                    bode_data = mgr.compute_bode_plot_data(sel_net, sel_sta, sel_cha, output_unit=unit_code)

                    if bode_data:
                        # Centered scientific publication layout
                        b_l, b_center, b_r = st.columns([0.05, 0.9, 0.05])
                        with b_center:
                            with st.container(border=True):
                                st.markdown(
                                    f"<div style='text-align:center; font-weight:600; font-size:1.02rem; color:#1E293B; margin-bottom: 6px;'>"
                                    f"Instrument Frequency Response Curve &bull; <code>{sel_net}.{sel_sta}..{sel_cha}</code> &bull; Output: <strong>{unit_choice}</strong>"
                                    f"</div>",
                                    unsafe_allow_html=True
                                )

                                fig = make_subplots(
                                    rows=2, cols=1,
                                    shared_xaxes=True,
                                    vertical_spacing=0.07,
                                    subplot_titles=[
                                        f"<b>Amplitude Response |H(f)| ({unit_code})</b>",
                                        "<b>Phase Response &Phi;(f) (degrees)</b>"
                                    ]
                                )
                                
                                # Amplitude curve
                                fig.add_trace(go.Scatter(
                                    x=bode_data['frequencies'],
                                    y=bode_data['amplitude'],
                                    mode='lines',
                                    name='Amplitude',
                                    line=dict(color='#1E88E5', width=2.4),
                                    hovertemplate='Freq: %{x:.3e} Hz<br>Gain: %{y:.3e}<extra></extra>'
                                ), row=1, col=1)

                                # Phase curve
                                fig.add_trace(go.Scatter(
                                    x=bode_data['frequencies'],
                                    y=bode_data['phase_deg'],
                                    mode='lines',
                                    name='Phase',
                                    line=dict(color='#D32F2F', width=2.4),
                                    hovertemplate='Freq: %{x:.3e} Hz<br>Phase: %{y:.1f}°<extra></extra>'
                                ), row=2, col=1)

                                # Horizontal reference grid lines for phase
                                fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8", opacity=0.7, row=2, col=1)
                                fig.add_hline(y=90, line_dash="dot", line_color="#CBD5E1", opacity=0.5, row=2, col=1)
                                fig.add_hline(y=-90, line_dash="dot", line_color="#CBD5E1", opacity=0.5, row=2, col=1)
                                fig.add_hline(y=180, line_dash="dot", line_color="#E2E8F0", opacity=0.4, row=2, col=1)
                                fig.add_hline(y=-180, line_dash="dot", line_color="#E2E8F0", opacity=0.4, row=2, col=1)

                                # X and Y Axis Scientific Formatting
                                fig.update_xaxes(
                                    type="log",
                                    title_text="Frequency (Hz)",
                                    showgrid=True,
                                    gridcolor="#E2E8F0",
                                    gridwidth=1,
                                    zeroline=False,
                                    row=2, col=1
                                )
                                fig.update_xaxes(
                                    type="log",
                                    showgrid=True,
                                    gridcolor="#E2E8F0",
                                    gridwidth=1,
                                    zeroline=False,
                                    row=1, col=1
                                )
                                fig.update_yaxes(
                                    type="log",
                                    title_text=f"Gain (Counts / {unit_code})",
                                    showgrid=True,
                                    gridcolor="#E2E8F0",
                                    gridwidth=1,
                                    zeroline=False,
                                    row=1, col=1
                                )
                                fig.update_yaxes(
                                    title_text="Phase (degrees)",
                                    showgrid=True,
                                    gridcolor="#E2E8F0",
                                    gridwidth=1,
                                    zeroline=False,
                                    row=2, col=1
                                )
                                
                                fig.update_layout(
                                    height=520,
                                    margin=dict(l=55, r=30, t=35, b=40),
                                    plot_bgcolor="#FFFFFF",
                                    paper_bgcolor="#FFFFFF",
                                    showlegend=False,
                                    hovermode="x unified"
                                )

                                st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No frequency response curve could be computed for the selected channel.")
                else:
                    st.warning(f"No instrument response attached for {sel_net}.{sel_sta}.{sel_cha}")
            else:
                st.info("Upload a StationXML or Dataless SEED file above to inspect instrument responses and Poles & Zeros.")

        # ---------------------------------------------------------------------
        # SUB-MODE 2: Extract SAC_PZs from StationXML
        # ---------------------------------------------------------------------
        elif "Extract SAC_PZs" in paz_mode:
            st.markdown("##### 📤 Extract Individual SAC_PZs Files from StationXML or SEED Archive")
            st.markdown(
                "Upload a StationXML or SEED / Dataless SEED file (containing one or multiple stations/networks). "
                "This tool will extract standard **SAC Poles & Zeros (`SAC_PZs_NET_STA_LOC_CHA...`)** files for each channel."
            )

            xml_upload = st.file_uploader(
                "Upload StationXML, Full SEED, or Dataless SEED File",
                type=['xml', 'stationxml', 'seed', 'dataless'],
                key="tab3_extract_xml_upload"
            )

            src_inv = None
            if xml_upload:
                try:
                    src_inv = loader.load_inventory(xml_upload)
                except Exception as e:
                    st.error(f"Failed to read StationXML: {e}")
            elif st.session_state.current_inventory:
                src_inv = st.session_state.current_inventory
                st.info("Using active StationXML from session.")

            if src_inv:
                pzs_dict = metadata.inventory_to_sac_pzs_dict(src_inv)
                
                if pzs_dict:
                    st.success(f"✅ Extracted **{len(pzs_dict)} SAC_PZs response files** from StationXML.")

                    # Summary table
                    summary_records = []
                    for fname, content in pzs_dict.items():
                        meta_parsed = metadata.parse_sac_pz_content(content)
                        summary_records.append({
                            "Filename": fname,
                            "Network": meta_parsed["network"],
                            "Station": meta_parsed["station"],
                            "Channel": meta_parsed["channel"],
                            "Location": meta_parsed["location"] or "--",
                            "Zeros Count": len(meta_parsed["zeros"]),
                            "Poles Count": len(meta_parsed["poles"]),
                            "Sensitivity": meta_parsed["sensitivity"],
                            "A0 Normalization": meta_parsed["a0"]
                        })
                    st.dataframe(pd.DataFrame(summary_records), use_container_width=True)

                    # Preview selected SAC_PZ file
                    with st.expander("👁️ Preview SAC_PZs File Content", expanded=False):
                        sel_pzs_fname = st.selectbox("Select File to View", list(pzs_dict.keys()), key="tab3_pzs_preview_sel")
                        if sel_pzs_fname:
                            st.code(pzs_dict[sel_pzs_fname], language="text")

                    st.divider()
                    st.markdown("##### Export SAC_PZs Files")
                    pzs_dest = render_folder_selector(
                        "Select Destination Directory to Save SAC_PZs Files",
                        default_path="./data/sac_pazs",
                        key_prefix="tab3_pzs_extract"
                    )

                    ecol1, ecol2 = st.columns(2)
                    with ecol1:
                        if st.button("📁 Save SAC_PZs Files to Folder", type="primary", use_container_width=True, key="tab3_save_pzs_btn"):
                            os.makedirs(pzs_dest, exist_ok=True)
                            for fn, cont in pzs_dict.items():
                                with open(os.path.join(pzs_dest, fn), "w", encoding="utf-8") as pf:
                                    pf.write(cont)
                            st.success(f"Saved {len(pzs_dict)} SAC_PZs files into `{pzs_dest}`.")

                    with ecol2:
                        # Build ZIP
                        with tempfile.TemporaryDirectory() as tmp_pzs_dir:
                            pzs_paths = []
                            for fn, cont in pzs_dict.items():
                                fp = os.path.join(tmp_pzs_dir, fn)
                                with open(fp, "w", encoding="utf-8") as pf:
                                    pf.write(cont)
                                pzs_paths.append(fp)
                            pzs_zip = extractor.create_zip_archive(pzs_paths, base_dir=tmp_pzs_dir)

                        st.download_button(
                            label="📦 Download All SAC_PZs as ZIP",
                            data=pzs_zip.getvalue(),
                            file_name="extracted_sac_pazs.zip",
                            mime="application/zip",
                            use_container_width=True,
                            key="tab3_download_pzs_zip"
                        )
                else:
                    st.warning("No Poles and Zeros responses found in the provided StationXML.")
            else:
                st.info("Upload a StationXML file above to extract individual SAC_PZs files.")

        # ---------------------------------------------------------------------
        # SUB-MODE 3: Convert Multiple SAC_PZs to Single StationXML
        # ---------------------------------------------------------------------
        elif "Convert Multiple SAC_PZs" in paz_mode:
            st.markdown("##### 📥 Combine Multiple Response SAC_PZs Files into Single StationXML")
            st.markdown(
                "Upload multiple **SAC_PZs** response files (or specify a folder). "
                "This tool will parse all poles, zeros, gains, coordinates, and channel metadata, then build a **single unified StationXML (.xml)** file."
            )

            pzs_uploads = st.file_uploader(
                "Upload Multiple SAC_PZs Files (Extensionless or .txt, .pz, .pzs)",
                type=None,
                accept_multiple_files=True,
                key="tab3_pzs_multi_upload"
            )
            pzs_folder_path = st.text_input(
                "Or Local Folder Containing SAC_PZs Files",
                value="",
                placeholder="C:/data/pazs or ./data/sac_pazs",
                key="tab3_pzs_folder_path"
            )

            paz_sources = []
            if pzs_uploads and len(pzs_uploads) > 0:
                paz_sources.extend(pzs_uploads)
            elif pzs_folder_path and os.path.isdir(pzs_folder_path):
                import glob
                found = glob.glob(os.path.join(pzs_folder_path, "*"))
                for fp in found:
                    if os.path.isfile(fp):
                        paz_sources.append(fp)

            if paz_sources:
                st.info(f"Loaded **{len(paz_sources)} SAC_PZs files** for conversion.")

                try:
                    combined_inv = metadata.sac_pzs_to_inventory(paz_sources)
                    mgr_comb = metadata.MetadataManager(combined_inv)
                    comb_df = mgr_comb.to_dataframe()

                    st.success(f"✅ Successfully constructed StationXML with **{len(combined_inv.networks)} Networks**, **{len(comb_df)} Stations**.")
                    st.dataframe(comb_df, use_container_width=True)

                    st.divider()
                    st.markdown("##### Export Combined StationXML")
                    
                    xml_dest = render_folder_selector(
                        "Select Destination Directory to Save StationXML",
                        default_path="./data/metadata",
                        key_prefix="tab3_save_comb_xml"
                    )

                    x_col1, x_col2, x_col3 = st.columns(3)

                    # XML Bytes for download
                    xml_buf = io.BytesIO()
                    combined_inv.write(xml_buf, format="STATIONXML")
                    xml_bytes = xml_buf.getvalue()

                    with x_col1:
                        st.download_button(
                            label="⬇️ Download StationXML (.xml)",
                            data=xml_bytes,
                            file_name="combined_stations.xml",
                            mime="application/xml",
                            use_container_width=True,
                            key="tab3_down_xml_btn"
                        )

                    with x_col2:
                        if st.button("📁 Save StationXML to Folder", type="primary", use_container_width=True, key="tab3_save_xml_btn"):
                            os.makedirs(xml_dest, exist_ok=True)
                            out_xml_path = os.path.join(xml_dest, "combined_stations.xml")
                            combined_inv.write(out_xml_path, format="STATIONXML")
                            st.success(f"Saved StationXML to `{out_xml_path}`.")

                    with x_col3:
                        if st.button("🌐 Set as Active Project StationXML", use_container_width=True, key="tab3_set_active_xml"):
                            st.session_state.current_inventory = combined_inv
                            if 'project' in st.session_state:
                                st.session_state.project.inventory = combined_inv
                            st.success("Set as active metadata across all processing and location modules.")

                except Exception as e:
                    st.error(f"Error converting SAC_PZs to StationXML: {e}")
            else:
                st.info("Upload multiple SAC_PZs files or specify a directory path above to generate a unified StationXML.")

    # =========================================================================
    # TAB 4: Signal Conditioning & Preprocessing
    # =========================================================================
    with tab4:
        st.subheader("⚙️ Signal Conditioning, Filtering & Preprocessing")
        st.markdown(
            "Apply zero-phase digital filtering, detrending, instrument deconvolution, component rotation, "
            "and save the modified stream with embedded SAC headers for downstream modules."
        )

        wf_upload = st.file_uploader(
            "Upload Waveform(s) to Process",
            type=['mseed', 'sac', 'miniseed', 'seed'],
            accept_multiple_files=True,
            key="tab4_wf_upload"
        )

        stream = None
        if wf_upload:
            try:
                if len(wf_upload) == 1:
                    stream = loader.load_waveform(wf_upload[0])
                else:
                    st_comb = Stream()
                    for f in wf_upload:
                        sub = loader.load_waveform(f)
                        for tr in sub:
                            st_comb.append(tr)
                    stream = st_comb
                st.session_state.current_stream = stream
            except Exception as e:
                st.error(f"Error reading file: {e}")
        elif st.session_state.current_stream:
            stream = st.session_state.current_stream

        if stream:
            with st.expander("⚙️ Signal Conditioning Pipeline Controls", expanded=True):
                pcol1, pcol2, pcol3, pcol4 = st.columns(4)

                with pcol1:
                    st.markdown("**Basic Conditioning**")
                    detrend_opt = st.checkbox("Detrend & Demean", value=True, key="tab4_detrend")
                    taper_opt = st.checkbox("Cosine / Hann Taper", value=True, key="tab4_taper")
                    taper_pct = st.number_input("Taper %", value=0.05, min_value=0.01, max_value=0.5, step=0.01, key="tab4_taper_pct")

                with pcol2:
                    st.markdown("**Frequency Filtering**")
                    filter_type = st.selectbox("Filter Type", [None, "bandpass", "lowpass", "highpass", "bandstop"], key="tab4_filt_type")
                    if filter_type == "bandpass":
                        fmin = st.number_input("Freq Min (Hz)", value=0.5, step=0.1, key="tab4_fmin")
                        fmax = st.number_input("Freq Max (Hz)", value=10.0, step=0.5, key="tab4_fmax")
                    elif filter_type == "lowpass":
                        fmin = None
                        fmax = st.number_input("Freq Max (Hz)", value=5.0, step=0.5, key="tab4_fmax_lp")
                    elif filter_type == "highpass":
                        fmin = st.number_input("Freq Min (Hz)", value=0.1, step=0.1, key="tab4_fmin_hp")
                        fmax = None
                    elif filter_type == "bandstop":
                        fmin = st.number_input("Stop Min (Hz)", value=48.0, step=1.0, key="tab4_fmin_bs")
                        fmax = st.number_input("Stop Max (Hz)", value=52.0, step=1.0, key="tab4_fmax_bs")
                    else:
                        fmin = None
                        fmax = None

                with pcol3:
                    st.markdown("**Instrument Deconvolution**")
                    deconv_opt = st.checkbox("Remove Response", value=False, key="tab4_deconv")
                    deconv_unit = st.selectbox("Deconv Target Unit", ["VEL (m/s)", "DISP (m)", "ACC (m/s²)"], key="tab4_deconv_unit")
                    deconv_code = deconv_unit.split()[0]
                    water_lvl = st.number_input("Water Level (dB)", value=60.0, step=10.0, key="tab4_water_lvl")

                with pcol4:
                    st.markdown("**Sampling & Integration**")
                    resample_opt = st.checkbox("Resample Stream", value=False, key="tab4_resample")
                    target_fs = st.number_input("Target Sampling Rate (Hz)", value=100.0, step=10.0, key="tab4_target_fs")
                    calc_integ = st.selectbox("Calculus Op", ["None", "Integrate", "Differentiate"], key="tab4_calc_integ")

                tab4_xml_file = None
                tab4_paz_files = None
                resp_mode = "Session Active StationXML"

                if deconv_opt:
                    with st.container(border=True):
                        st.markdown("##### 📡 Instrument Response Provider")
                        rcol1, rcol2 = st.columns([1, 2])
                        with rcol1:
                            resp_mode = st.radio(
                                "Response Source",
                                ["Session Active StationXML", "Upload StationXML (.xml)", "Upload SAC_PZs File(s)"],
                                key="tab4_resp_mode"
                            )
                        with rcol2:
                            if resp_mode == "Upload StationXML (.xml)":
                                tab4_xml_file = st.file_uploader("Upload StationXML File", type=['xml', 'stationxml'], key="tab4_xml_file")
                            elif resp_mode == "Upload SAC_PZs File(s)":
                                tab4_paz_files = st.file_uploader("Upload SAC_PZs Response File(s)", accept_multiple_files=True, key="tab4_paz_files")
                            else:
                                if st.session_state.current_inventory:
                                    try:
                                        n_sta = len(st.session_state.current_inventory.get_contents().get('stations', []))
                                        st.success(f"✅ Active StationXML available in session ({n_sta} stations).")
                                    except Exception:
                                        st.success("✅ Active StationXML available in session.")
                                else:
                                    st.info("ℹ️ No active StationXML in session. You can upload one here or in Tab 3.")

                apply_btn = st.button("⚡ Apply Processing Pipeline", type="primary", use_container_width=True, key="tab4_apply_btn")

            if apply_btn:
                with st.spinner("Processing waveforms..."):
                    try:
                        # Order: detrend + taper -> remove the response with a
                        # pre-filter -> band filter -> resample.
                        res_st = preprocessing.preprocess_stream(
                            stream=stream.copy(),
                            detrend=detrend_opt,
                            taper=taper_opt,
                            filter_type=None,
                            taper_max_percentage=taper_pct,
                        )

                        if deconv_opt:
                            inv_to_use = None
                            if resp_mode == "Upload StationXML (.xml)" and tab4_xml_file:
                                try:
                                    inv_to_use = loader.load_inventory(tab4_xml_file)
                                    st.session_state.current_inventory = inv_to_use
                                except Exception as e:
                                    st.error(f"Failed to parse StationXML: {e}")
                            elif resp_mode == "Upload SAC_PZs File(s)" and tab4_paz_files:
                                try:
                                    inv_to_use = metadata.sac_pzs_to_inventory(tab4_paz_files)
                                    st.session_state.current_inventory = inv_to_use
                                except Exception as e:
                                    st.error(f"Failed to parse SAC_PZs: {e}")
                            elif st.session_state.current_inventory:
                                inv_to_use = st.session_state.current_inventory

                            if inv_to_use:
                                _fs = min(float(tr.stats.sampling_rate) for tr in res_st)
                                _f2 = (float(fmin) if fmin and filter_type in ("bandpass", "highpass")
                                       else 0.02)
                                _pre_filt = (0.5 * _f2, _f2, 0.40 * _fs, 0.45 * _fs)
                                res_st = preprocessing.remove_response(
                                    res_st,
                                    inventory=inv_to_use,
                                    output=deconv_code,
                                    pre_filt=_pre_filt,
                                    water_level=water_lvl
                                )
                                st.info(f"✅ Instrument response removed → {deconv_code}.")
                            else:
                                st.warning("⚠️ Cannot remove response: No StationXML or SAC_PZs response provided.")

                        # band filter after deconvolution, then resample (with an
                        # anti-alias low-pass) last
                        res_st = preprocessing.preprocess_stream(
                            stream=res_st,
                            detrend=False,
                            taper=False,
                            filter_type=filter_type,
                            freq_min=fmin,
                            freq_max=fmax,
                        )
                        if resample_opt and target_fs:
                            _nyq = 0.5 * float(target_fs)
                            if any(tr.stats.sampling_rate > target_fs for tr in res_st):
                                res_st.filter("lowpass", freq=0.8 * _nyq, corners=8, zerophase=True)
                            res_st = preprocessing.preprocess_stream(
                                stream=res_st, detrend=False, taper=False,
                                sampling_rate=target_fs)

                        if calc_integ != "None":
                            if calc_integ.lower() == "integrate":
                                # integration turns any residual offset into drift:
                                # remove it and high-pass first
                                res_st.detrend("linear")
                                res_st.taper(max_percentage=0.05)
                                _hp = (float(fmin) if fmin and filter_type in ("bandpass", "highpass")
                                       else 0.02)
                                res_st.filter("highpass", freq=_hp, corners=4, zerophase=True)
                            res_st = preprocessing.integrate_or_differentiate(res_st, operation=calc_integ.lower())

                        if st.session_state.manual_picks:
                            sac_ppk.apply_picks_to_sac_headers(res_st, st.session_state.manual_picks)

                        st.session_state.processed_stream = res_st
                        st.success("✅ Waveform processing completed.")
                    except Exception as e:
                        st.error(f"Processing error: {e}")

            active_disp_stream = st.session_state.processed_stream if st.session_state.processed_stream else stream
            is_processed = (st.session_state.processed_stream is not None)

            # Native Streamlit Bordered Box for Waveforms
            with st.container(border=True):
                st.markdown(
                    f"**📊 Waveform Visualizer Box** ({len(active_disp_stream)} traces) &nbsp;•&nbsp; "
                    f"Status: `{'⚡ Processed Stream' if is_processed else '📄 Raw Stream'}`"
                )
                fig = plot_waveforms_plotly(active_disp_stream, title=None, height_per_trace=150)
                st.plotly_chart(fig, use_container_width=True)

            st.divider()
            save_proc_dir = render_folder_selector(
                "Select Destination Directory to Save Processed Waveforms",
                default_path="./modified_seismic_data",
                key_prefix="tab4_save"
            )

            exp_col1, exp_col2, exp_col3 = st.columns(3)
            _disp4 = active_disp_stream
            _inv4 = st.session_state.current_inventory
            with exp_col1:
                _lazy_download("⬇️ Download Processed MiniSEED (.mseed)",
                               lambda: _mseed_bytes(_disp4), "processed_waveforms.mseed",
                               "application/octet-stream", key="tab4_dl_mseed",
                               use_container_width=True)

            with exp_col2:
                _lazy_download("⬇️ Download Processed SAC Files (.zip)",
                               lambda: _sac_zip_bytes(_disp4, _inv4), "processed_sac_files.zip",
                               "application/zip", key="tab4_dl_saczip",
                               use_container_width=True)

            with exp_col3:
                if st.button("📁 Save Files to Destination Folder", use_container_width=True, key="tab4_save_local_btn"):
                    converter.write_sac_files(
                        active_disp_stream,
                        output_dir=save_proc_dir,
                        inventory=st.session_state.current_inventory
                    )
                    st.success(f"Saved modified SAC files with embedded headers to `{save_proc_dir}`.")
        else:
            st.info("Upload or load waveforms to begin signal processing.")

    # =========================================================================
    # TAB 5: Spectrum Inspection & QC Culling (Dedicated I/O)
    # =========================================================================
    with tab5:
        st.subheader("🔬 Spectrum Inspection & Trace QC Culling Workbench")
        st.markdown(
            "Inspect amplitude spectra and power spectral densities (PSD). Identify and **deselect/cull traces with poor spectral shape, "
            "resonant noise spikes, low SNR, or clipping** to curate high-quality datasets."
        )

        st.markdown("##### 1. Waveform Data Source (Independent Input)")
        src_mode_tab5 = st.radio(
            "Waveform source",
            ["📁 Upload", "🌐 Use active stream"],
            horizontal=True,
            key="tab5_src_mode",
            **_src_default("tab5_src_mode")
        )

        spec_stream = None

        if "📁" in src_mode_tab5:
            spec_upload = st.file_uploader(
                "Upload Waveform File(s) for Spectrum QC (SAC / MiniSEED)",
                type=['mseed', 'sac', 'miniseed', 'seed', 'ms'],
                accept_multiple_files=True,
                key="tab5_spec_upload"
            )
            spec_path = st.text_input(
                "Or Local Folder / File Path",
                value="",
                placeholder="C:/data/sac_picks or ./converted_waveforms",
                key="tab5_spec_path"
            )

            if spec_upload and len(spec_upload) > 0:
                try:
                    st_comb = Stream()
                    for f in spec_upload:
                        sub = loader.load_waveform(f)
                        for tr in sub:
                            st_comb.append(tr)
                    spec_stream = st_comb
                    st.session_state.spec_qc_stream = spec_stream
                except Exception as e:
                    st.error(f"Error loading files: {e}")
            elif spec_path and (os.path.exists(spec_path) or os.path.isdir(spec_path)):
                try:
                    spec_stream = loader.load_waveform(spec_path)
                    st.session_state.spec_qc_stream = spec_stream
                except Exception as e:
                    st.error(f"Error loading path: {e}")
            elif st.session_state.spec_qc_stream:
                spec_stream = st.session_state.spec_qc_stream
        else:
            spec_stream = st.session_state.processed_stream or st.session_state.current_stream

        if spec_stream and len(spec_stream) > 0:
            st.markdown(f"**Loaded {len(spec_stream)} traces for Spectrum QC.**")

            all_ids = [tr.id for tr in spec_stream]
            if st.session_state.spec_qc_selected_ids is None or len(st.session_state.spec_qc_selected_ids) != len(all_ids):
                st.session_state.spec_qc_selected_ids = set(all_ids)

            # Compute QC metrics for all traces
            qc_records = []
            for tr in spec_stream:
                qc = _qc_metrics_cached(tr)
                qc_records.append({
                    "Trace ID": tr.id,
                    "Station": tr.stats.station,
                    "Channel": tr.stats.channel,
                    "SNR (dB)": qc.get('snr_db', 0.0),
                    "Spike Ratio": qc.get('spike_ratio', 0.0),
                    "Status": qc.get('status', 'UNKNOWN'),
                    "Diagnosis": qc.get('reason', '')
                })
            qc_df = pd.DataFrame(qc_records)

            st.markdown("##### 2. Automated Spectral QC Diagnostics")
            st.dataframe(qc_df, use_container_width=True, height=180)

            st.markdown("##### 3. Trace Selection & Culling Actions")
            bcol1, bcol2, bcol3, bcol4 = st.columns(4)

            if bcol1.button("🔘 Select All Traces", use_container_width=True, key="tab5_sel_all"):
                st.session_state.spec_qc_selected_ids = set(all_ids)
                st.rerun()

            if bcol2.button("🧹 Auto-Deselect Poor / Noisy Spectra", use_container_width=True, key="tab5_auto_desel"):
                good_ids = [
                    r['Trace ID'] for r in qc_records
                    if r['Status'] == 'HIGH_QUALITY'
                ]
                st.session_state.spec_qc_selected_ids = set(good_ids)
                st.success(f"Deselected {len(all_ids) - len(good_ids)} poor/noisy traces.")
                st.rerun()

            if bcol3.button("🔄 Invert Selection", use_container_width=True, key="tab5_inv_sel"):
                st.session_state.spec_qc_selected_ids = set(all_ids) - st.session_state.spec_qc_selected_ids
                st.rerun()

            if bcol4.button("✂️ Retain Selected Traces Only", type="primary", use_container_width=True, key="tab5_cull_btn"):
                culled_st = Stream([tr for tr in spec_stream if tr.id in st.session_state.spec_qc_selected_ids])
                st.session_state.spec_qc_stream = culled_st
                st.session_state.processed_stream = culled_st
                st.success(f"✅ Filtered dataset: {len(culled_st)} high-quality traces retained.")
                st.rerun()

            st.divider()
            st.markdown("##### 4. Multi-Trace Spectrum & Waveform Inspector Frame")

            with st.container(border=True):
                st.markdown(
                    f"**🔬 Spectral Quality Inspector Grid** &nbsp;•&nbsp; "
                    f"Selected: **{len(st.session_state.spec_qc_selected_ids)} / {len(spec_stream)}** traces"
                )

                # One page of spectra at a time: drawing every trace's spectrum
                # took ~13 s per click for ~800 traces.
                _per5 = 12
                _pages5 = max(1, -(-len(spec_stream) // _per5))
                if _pages5 > 1:
                    _pg5 = int(st.number_input(
                        f"Page of the spectrum grid (1–{_pages5}, {_per5} traces per page)",
                        min_value=1, max_value=_pages5, value=1, step=1, key="tab5_grid_page"))
                else:
                    _pg5 = 1
                _lo5 = (_pg5 - 1) * _per5
                _hi5 = min(len(spec_stream), _lo5 + _per5)
                for i in range(_lo5, _hi5, 2):
                    cols = st.columns(2)
                    for j in range(2):
                        idx = i + j
                        if idx < _hi5:
                            tr = spec_stream[idx]
                            qc_info = qc_records[idx]
                            is_sel = tr.id in st.session_state.spec_qc_selected_ids

                            with cols[j]:
                                st_badge = {
                                    "HIGH_QUALITY": "✅ High Quality",
                                    "LOW_SNR": "⚠️ Low SNR",
                                    "MONOCHROMATIC_SPIKE": "❌ Resonant Spike",
                                    "CLIPPED": "❌ Clipped",
                                    "POOR": "❌ Poor"
                                }.get(qc_info['Status'], qc_info['Status'])

                                checked = st.checkbox(
                                    f"**{tr.id}** — {st_badge} (SNR: {qc_info['SNR (dB)']} dB)",
                                    value=is_sel,
                                    key=f"tab5_qc_check_{tr.id}_{idx}"
                                )
                                if checked:
                                    st.session_state.spec_qc_selected_ids.add(tr.id)
                                else:
                                    st.session_state.spec_qc_selected_ids.discard(tr.id)

                                freqs, psd = preprocessing.compute_psd(tr)
                                fig_spec = go.Figure()
                                fig_spec.add_trace(go.Scatter(
                                    x=freqs,
                                    y=psd,
                                    mode='lines',
                                    name='PSD',
                                    line=dict(color='#1E88E5' if is_sel else '#B0BEC5', width=1.5)
                                ))
                                fig_spec.update_xaxes(type="log", title_text="Freq (Hz)")
                                fig_spec.update_yaxes(type="log", title_text="PSD")
                                fig_spec.update_layout(
                                    height=190,
                                    margin=dict(l=30, r=10, t=10, b=25),
                                    showlegend=False
                                )
                                st.plotly_chart(fig_spec, use_container_width=True,
                                                key=f"tab5_qc_psd_{tr.id}_{idx}")

            # Export culled dataset
            st.divider()
            st.markdown("##### 5. Save & Export Culled Dataset")
            culled_dest = render_folder_selector(
                "Select Destination Directory for Culled High-Quality Waveforms",
                default_path="./culled_quality_waveforms",
                key_prefix="tab5_save"
            )

            ecol1, ecol2 = st.columns(2)
            with ecol1:
                if st.button("💾 Save Selected Waveforms to Folder", type="primary", use_container_width=True, key="tab5_save_folder_btn"):
                    active_culled = Stream([tr for tr in spec_stream if tr.id in st.session_state.spec_qc_selected_ids])
                    converter.write_sac_files(active_culled, output_dir=culled_dest, inventory=st.session_state.current_inventory)
                    st.success(f"Saved {len(active_culled)} culled SAC files to `{culled_dest}`.")

            with ecol2:
                _spec5 = spec_stream
                _sel5 = set(st.session_state.spec_qc_selected_ids)
                _inv5 = st.session_state.current_inventory
                _lazy_download("⬇️ Download Culled Waveforms as ZIP",
                               lambda: _sac_zip_bytes(Stream([tr for tr in _spec5 if tr.id in _sel5]), _inv5),
                               "culled_quality_waveforms.zip", "application/zip",
                               key="tab5_zip_btn", use_container_width=True)
        else:
            st.info("Upload or select waveform files above to inspect spectra and perform QC culling.")

    # =========================================================================
    # TAB 6: SAC PPK (Multi-Waveform Phase Picker Studio - Dedicated I/O)
    # =========================================================================
    # The SAC PPK tab runs as a fragment: a pick, a page turn or a picker run
    # reruns this tab only, not the other six tabs of the page.
    def _ppk_tab_body():
        st.subheader("🎯 SAC PPK: Multi-Waveform Interactive Phase Picker Studio")
        st.markdown(
            "Interactively pick arrivals across multiple waveforms simultaneously. "
            "Click **P** or **S** (or select another phase), then **click directly on any waveform** to record the pick and **embed it into the binary SAC header (`A`, `KA`, `T0`, `KT0`)**."
        )

        st.markdown("##### 1. Waveform Data Source (Independent Input)")
        src_mode_tab6 = st.radio(
            "Waveform source",
            ["📁 Upload", "🌐 Use active stream"],
            horizontal=True,
            key="tab6_src_mode",
            **_src_default("tab6_src_mode")
        )

        ppk_stream = None

        if "📁" in src_mode_tab6:
            ppk_upload = st.file_uploader(
                "Upload Waveform File(s) to Pick (SAC / MiniSEED)",
                type=['mseed', 'sac', 'miniseed', 'seed', 'ms'],
                accept_multiple_files=True,
                key="tab6_ppk_upload"
            )
            ppk_path = st.text_input(
                "Or Local Folder / File Path to Pick",
                value="",
                placeholder="C:/data/sac_files or ./extracted_seismic_data",
                key="tab6_ppk_path"
            )

            if ppk_upload and len(ppk_upload) > 0:
                try:
                    st_comb = Stream()
                    for f in ppk_upload:
                        sub = loader.load_waveform(f)
                        for tr in sub:
                            st_comb.append(tr)
                    ppk_stream = st_comb
                    st.session_state.ppk_stream = ppk_stream
                except Exception as e:
                    st.error(f"Error loading files: {e}")
            elif ppk_path and (os.path.exists(ppk_path) or os.path.isdir(ppk_path)):
                try:
                    ppk_stream = loader.load_waveform(ppk_path)
                    st.session_state.ppk_stream = ppk_stream
                    # Another folder (the next event): start from its own header picks,
                    # not from the picks of the folder opened before.
                    if st.session_state.get('tab6_loaded_path') != ppk_path:
                        st.session_state.tab6_loaded_path = ppk_path
                        st.session_state.ppk_seeded_for = None
                        st.session_state.ppk_accepted = set()
                except Exception as e:
                    st.error(f"Error loading path: {e}")
            elif st.session_state.ppk_stream:
                ppk_stream = st.session_state.ppk_stream
        else:
            ppk_stream = st.session_state.processed_stream or st.session_state.current_stream

        if ppk_stream and len(ppk_stream) > 0:
            # Auto extract any existing SAC header picks
            existing = sac_ppk.extract_sac_picks(ppk_stream)
            folder_mode = "📁" in src_mode_tab6 and not ppk_upload and bool(ppk_path)
            if folder_mode:
                # A folder's header picks are read once; after that the pick list is the
                # state, so a removed or cleared pick does not come back from the files.
                if st.session_state.get('ppk_seeded_for') != ppk_path:
                    st.session_state.manual_picks = existing or []
                    st.session_state.ppk_seeded_for = ppk_path
            elif existing and not st.session_state.manual_picks:
                st.session_state.manual_picks = existing

            st.divider()

            total_traces = len(ppk_stream)

            # Main Workspace Layout: Controls on Left Column, Framed Waveform Plot on Right Area
            ctrl_col, plot_area = st.columns([1.1, 3.9])

            with ctrl_col:
                st.markdown("#### ⚙️ Picking Controls")

                # Trace Per Page selector (Up to 9 at once)
                st.markdown("**Traces per page (Max 9)**")
                traces_per_page = st.selectbox(
                    "Traces Count",
                    options=list(range(1, 10)),
                    index=min(8, total_traces - 1),
                    key="ppk_trace_count",
                    label_visibility="collapsed"
                )

                total_pages = int(np.ceil(total_traces / traces_per_page))
                if st.session_state.ppk_page_num > total_pages:
                    st.session_state.ppk_page_num = max(1, total_pages)

                # Traces of the current page
                start_idx = (st.session_state.ppk_page_num - 1) * traces_per_page
                end_idx = min(start_idx + traces_per_page, total_traces)

                # Pagination Buttons
                p_c1, p_c2, p_c3 = st.columns([1, 1.8, 1])
                if p_c1.button("◀", disabled=(st.session_state.ppk_page_num <= 1), key="ppk_p_prev"):
                    st.session_state.ppk_page_num = max(1, st.session_state.ppk_page_num - 1)
                    st.session_state.ppk_last_click_sig = None
                    st.session_state.ppk_plot_nonce = st.session_state.get('ppk_plot_nonce', 0) + 1
                    _ppk_rerun()
                p_c2.markdown(f"<p style='text-align:center; font-weight:600; margin-top:6px;'>Page {st.session_state.ppk_page_num}/{total_pages}</p>", unsafe_allow_html=True)
                if p_c3.button("▶", disabled=(st.session_state.ppk_page_num >= total_pages), key="ppk_p_next"):
                    st.session_state.ppk_page_num = min(total_pages, st.session_state.ppk_page_num + 1)
                    st.session_state.ppk_last_click_sig = None
                    st.session_state.ppk_plot_nonce = st.session_state.get('ppk_plot_nonce', 0) + 1
                    _ppk_rerun()

                st.markdown("---")

                # Phase Picking Mode Toggle Buttons (like Earthquake Location module)
                st.markdown("**Phase Picking Mode**")
                
                # Fast P & S Toggle Buttons
                p_btn_col, s_btn_col = st.columns(2)
                
                is_p_active = (st.session_state.ppk_picking_mode == 'P')
                is_s_active = (st.session_state.ppk_picking_mode == 'S')
                
                if p_btn_col.button("P", type="primary" if is_p_active else "secondary", use_container_width=True, key="ppk_toggle_p"):
                    st.session_state.ppk_picking_mode = 'P' if not is_p_active else None
                    _ppk_rerun()
                    
                if s_btn_col.button("S", type="primary" if is_s_active else "secondary", use_container_width=True, key="ppk_toggle_s"):
                    st.session_state.ppk_picking_mode = 'S' if not is_s_active else None
                    _ppk_rerun()

                # Additional Phases Dropdown
                other_phases = ["Pg", "Pn", "Sg", "Sn", "T1", "T2", "Finis"]
                selected_other = st.selectbox(
                    "Or Other Phase",
                    ["-- Choose --"] + other_phases,
                    key="ppk_other_phase_sel"
                )
                if selected_other != "-- Choose --":
                    st.session_state.ppk_picking_mode = selected_other

                # MARKALL — one click marks every component of that station
                st.markdown("---")
                st.markdown("**Pick Propagation**")
                st.session_state.ppk_mark_all_components = st.toggle(
                    "MARKALL — mark across all components",
                    value=st.session_state.ppk_mark_all_components,
                    key="ppk_markall_toggle",
                    help=(
                        "On: one click writes the arrival to all three components of that "
                        "station (Z, N, E) at the same absolute time, so the SAC headers of "
                        "the whole sensor are filled in one action — what the source-parameter "
                        "and moment-tensor modules expect.  Off: the pick is written only to "
                        "the trace clicked, for a phase that is visible on one "
                        "component only."
                    ),
                )
                st.caption(
                    "🔗 Marking across all components"
                    if st.session_state.ppk_mark_all_components
                    else "📍 Marking the clicked trace only"
                )

                # Polarity & Weight
                st.markdown("---")
                st.markdown("**Polarity & Uncertainty**")
                pol_choice = st.selectbox("Polarity", ["+ (Up / Comp)", "- (Down / Dil)", "? (Undet)"], key="ppk_pol_choice")
                pol_code = "+" if "+" in pol_choice else ("-" if "-" in pol_choice else "?")
                st.session_state.ppk_active_pol_code = pol_code

                wt_choice = st.selectbox("Weight", [0, 1, 2, 3, 4], format_func=lambda w: {
                    0: "0 (±0.02s - 100%)",
                    1: "1 (±0.05s - 75%)",
                    2: "2 (±0.10s - 50%)",
                    3: "3 (±0.20s - 25%)",
                    4: "4 (Rejected)"
                }.get(w, str(w)), key="ppk_wt_choice")
                st.session_state.ppk_active_weight = wt_choice

                # Cut Waveform / Zoom
                st.markdown("---")
                st.markdown("**Cut Waveform (Zoom)**")
                is_cut = st.checkbox("Enable Cut", value=st.session_state.ppk_is_cut_active, key="ppk_chk_cut")
                st.session_state.ppk_is_cut_active = is_cut
                if is_cut:
                    st.session_state.ppk_cut_start = st.number_input("Start (s)", value=float(st.session_state.ppk_cut_start), step=1.0, key="ppk_cut_s")
                    st.session_state.ppk_cut_end = st.number_input("End (s)", value=float(st.session_state.ppk_cut_end), step=1.0, key="ppk_cut_e")

                # Display Filter (Bandpass / Raw / Highpass)
                st.markdown("---")
                st.markdown("**Waveform Filter (Display)**")
                ppk_filter_choice = st.selectbox(
                    "Display Filter",
                    ["Bandpass (1.0 - 20.0 Hz)", "Raw (No Filter)", "Highpass (1.0 Hz)"],
                    index=0,
                    help="Removes low-frequency microseisms & drift so P/S arrivals and fine coda tails stand out clearly. Applied for display only.",
                    key="ppk_wf_filter"
                )

                # Automatic phase picking section (same names as the Location page)
                st.markdown("---")
                st.markdown("##### 🤖 Automatic phase picking")
                _picker_labels = {
                    "PhaseNet (Deep Learning)": "PhaseNet (deep learning)",
                    "EQTransformer (Attention DL)": "EQTransformer (deep learning)",
                    "GPD (Generalized Phase Detector)": "GPD (deep learning)",
                    "EQTP (picks + P polarity)": "EQTP, picks and P polarity (deep learning)",
                    "Ensemble (PhaseNet + EQTransformer)":
                        "Ensemble of PhaseNet and EQTransformer (deep learning)",
                    "STA/LTA Energy Detector": "STA/LTA + AIC, P, S and first motions (classical)",
                }
                ai_model_sel = st.selectbox(
                    "Picker",
                    [
                        "PhaseNet (Deep Learning)",
                        "EQTransformer (Attention DL)",
                        "GPD (Generalized Phase Detector)",
                        "EQTP (picks + P polarity)",
                        "Ensemble (PhaseNet + EQTransformer)",
                        "STA/LTA Energy Detector"
                    ],
                    index=3,                  # EQTP: picks and P polarity
                    format_func=lambda o: _picker_labels.get(o, o),
                    key="ppk_ai_model_sel"
                )
                
                model_code_map = {
                    "PhaseNet (Deep Learning)": "phasenet",
                    "EQTransformer (Attention DL)": "eqtransformer",
                    "GPD (Generalized Phase Detector)": "gpd",
                    "Ensemble (PhaseNet + EQTransformer)": "ensemble",
                    "EQTP (picks + P polarity)": "eqtp",
                    "STA/LTA Energy Detector": "stalta"
                }
                chosen_ai_code = model_code_map.get(ai_model_sel, "phasenet")

                ai_conf_thresh = st.slider(
                    "Detection threshold",
                    min_value=0.10,
                    max_value=0.90,
                    value=0.30,
                    step=0.05,
                    key="ppk_ai_thresh"
                )

                st.caption("Every trace in the stream is picked, not only the page on display.")

                if st.button("🚀 Run automatic phase picking", type="primary", use_container_width=True, key="ppk_ai_run_btn"):
                    with st.spinner(f"Running {_picker_labels.get(ai_model_sel, ai_model_sel)}..."):
                        target_ai_stream = ppk_stream
                        
                        ai_picks, engine_msg = sac_ppk.run_ai_phase_picker(
                            stream=target_ai_stream,
                            model_name=chosen_ai_code,
                            threshold=ai_conf_thresh
                        )
                        
                        if ai_picks:
                            st.session_state.manual_picks = ai_picks

                            # MARKALL applies here too: the detectors read the
                            # vertical, but the header has to be filled on every
                            # component for the later modules to use the file.
                            if st.session_state.get('ppk_mark_all_components', False):
                                for p in list(ai_picks):
                                    src = None
                                    for tr in ppk_stream:
                                        if (tr.stats.station == p.get('station')
                                                and (not p.get('channel')
                                                     or tr.stats.channel == p.get('channel'))):
                                            src = tr
                                            break
                                    if src is None or not p.get('time'):
                                        continue
                                    p_abs = UTCDateTime(p['time'])
                                    for tgt in ppk_sibling_traces(ppk_stream, src):
                                        ppk_record_pick(
                                            ppk_stream, tgt, p.get('phase', 'P'), p_abs,
                                            p.get('weight', 1), p.get('polarity', '?'))

                            # Sync directly into binary SAC headers
                            sac_ppk.apply_picks_to_sac_headers(ppk_stream, st.session_state.manual_picks)
                            n_p = sum(1 for p in ai_picks if str(p.get('phase', '')).startswith('P'))
                            n_s = sum(1 for p in ai_picks if str(p.get('phase', '')).startswith('S'))
                            st.success(f"✅ {engine_msg}: Detected {len(ai_picks)} arrivals ({n_p} P, {n_s} S) & updated SAC headers.")
                            _ppk_rerun()
                        else:
                            st.warning("No phases detected above the chosen confidence threshold. Lower the threshold or check the display filter.")

                st.markdown("---")
                if st.button("🗑️ Clear All Picks", use_container_width=True, key="ppk_clear_all_btn"):
                    st.session_state.manual_picks = []
                    for tr in ppk_stream:
                        if hasattr(tr.stats, 'sac') and tr.stats.sac:
                            for k in ['a', 'ka', 't0', 'kt0', 't1', 't2', 'kt1', 'kt2', 'f', 'kf']:
                                tr.stats.sac.pop(k, None)
                    st.info("Cleared all picks.")
                    _ppk_rerun()

            with plot_area:
                # Top Toolbar: Mode & Interaction
                active_mode = st.session_state.ppk_picking_mode
                tb_col1, tb_col2, tb_col3 = st.columns([2.8, 1.2, 1.0])
                with tb_col1:
                    if active_mode:
                        st.markdown(f"🎯 **Phase Mode: `{active_mode}` active** &nbsp;•&nbsp; Click anywhere on a waveform to pick.")
                    else:
                        st.markdown("💡 **Phase Mode:** Select **P** or **S** on the left to start picking.")
                with tb_col2:
                    tool_choice = st.radio(
                        "Mouse Tool",
                        ["🔍 Zoom", "✋ Pan"],
                        horizontal=True,
                        label_visibility="collapsed",
                        key="ppk_tool_choice"
                    )
                with tb_col3:
                    if st.button("🔄 Reset View", use_container_width=True, key="ppk_reset_zoom_btn", help="Reset zoom and autoscale all visible traces"):
                        st.session_state.ppk_uirevision_token = str(np.random.randint(100000))
                        _ppk_rerun()

                # Native Streamlit Box Container for all Multi-Waveform Plots
                with st.container(border=True):
                    t_start_val = st.session_state.ppk_cut_start if st.session_state.ppk_is_cut_active else None
                    t_end_val = st.session_state.ppk_cut_end if st.session_state.ppk_is_cut_active else None

                    # Initialize persistent uirevision token & nonce
                    if 'ppk_uirevision_token' not in st.session_state:
                        st.session_state.ppk_uirevision_token = "ppk_viewport_token"
                    if 'ppk_plot_nonce' not in st.session_state:
                        st.session_state.ppk_plot_nonce = 0

                    # Determine filter parameters for display
                    f_mode = "bandpass" if "Bandpass" in ppk_filter_choice else ("highpass" if "Highpass" in ppk_filter_choice else None)
                    do_detrend = bool(f_mode is not None)

                    # Render Plotly multi-trace figure on paginated stream
                    fig = plot_waveforms_plotly(
                        stream=ppk_stream,
                        picks=st.session_state.manual_picks,
                        page=st.session_state.ppk_page_num,
                        traces_per_page=traces_per_page,
                        start_time=t_start_val,
                        end_time=t_end_val,
                        height_per_trace=140,
                        filter_display=f_mode,
                        freqmin=1.0,
                        freqmax=20.0,
                        detrend=do_detrend
                    )

                    # Apply active mouse tool & viewport lock
                    dragmode_code = "zoom" if "Zoom" in tool_choice else "pan"
                    fig.update_layout(
                        dragmode=dragmode_code,
                        uirevision=f"{st.session_state.ppk_uirevision_token}_{st.session_state.ppk_page_num}"
                    )

                    # Interactive click selection with dynamic nonce key
                    plot_key = f"ppk_plot_p_{st.session_state.ppk_page_num}_{traces_per_page}_{st.session_state.ppk_plot_nonce}"
                    try:
                        event = st.plotly_chart(
                            fig,
                            use_container_width=True,
                            on_select="rerun",
                            selection_mode="points",
                            config={
                                "scrollZoom": True,
                                "displaylogo": False,
                                "modeBarButtonsToAdd": ["drawline", "eraseshape"]
                            },
                            key=plot_key
                        )
                    except TypeError:
                        event = st.plotly_chart(fig, use_container_width=True)

                    # Process click selection event
                    if event and "selection" in event and event["selection"].get("points"):
                        if active_mode:
                            pt = event["selection"]["points"][0]
                            click_sig = f"{st.session_state.ppk_page_num}_{pt.get('curve_number')}_{pt.get('point_number')}_{pt.get('x')}_{pt.get('y')}"
                            
                            # Deduplicate selection event to avoid re-running on stale state
                            if click_sig != st.session_state.get('ppk_last_click_sig'):
                                st.session_state.ppk_last_click_sig = click_sig
                                st.session_state.ppk_plot_nonce = st.session_state.get('ppk_plot_nonce', 0) + 1

                                sta = None
                                chan = None
                                net = ""
                                loc = ""
                                st_iso = ""
                                tr_idx_str = None
                                tr_id = None
                                clock_shift = 0.0
                                
                                if "customdata" in pt:
                                    cd = pt["customdata"]
                                    if isinstance(cd, list) and len(cd) >= 2:
                                        sta = cd[0]
                                        chan = cd[1]
                                        net = cd[2] if len(cd) > 2 else ""
                                        loc = cd[3] if len(cd) > 3 else ""
                                        st_iso = cd[4] if len(cd) > 4 else ""
                                        tr_idx_str = cd[5] if len(cd) > 5 else None
                                        tr_id = cd[6] if len(cd) > 6 else None
                                        try:
                                            clock_shift = float(cd[7]) if len(cd) > 7 else 0.0
                                        except (TypeError, ValueError):
                                            clock_shift = 0.0

                                click_time = pt.get("x")

                                if sta and click_time is not None:
                                    offset = t_start_val if t_start_val is not None else 0.0
                                    # x is on the plot's common clock; the trace's own
                                    # start lies clock_shift seconds after its zero.
                                    true_rel_time = float(click_time + offset - clock_shift)

                                    # Find matching trace in ppk_stream
                                    matched_tr = None
                                    if tr_idx_str is not None:
                                        try:
                                            t_idx = int(tr_idx_str)
                                            if 0 <= t_idx < len(ppk_stream):
                                                matched_tr = ppk_stream[t_idx]
                                        except Exception:
                                            pass

                                    if matched_tr is None and st_iso:
                                        for tr in ppk_stream:
                                            if tr.stats.station == sta and (tr.stats.channel == chan or not chan) and (tr.stats.starttime.isoformat() == st_iso or str(tr.stats.starttime) == st_iso):
                                                matched_tr = tr
                                                break

                                    if matched_tr is None:
                                        for tr in ppk_stream:
                                            if tr.stats.station == sta and (tr.stats.channel == chan or not chan):
                                                matched_tr = tr
                                                break

                                    if matched_tr:
                                        abs_time = matched_tr.stats.starttime + true_rel_time
                                        net = matched_tr.stats.network
                                        loc = matched_tr.stats.location
                                        tr_id = matched_tr.id
                                        trace_st_str = str(matched_tr.stats.starttime.isoformat())
                                    else:
                                        abs_time = UTCDateTime.now()
                                        trace_st_str = st_iso

                                    wt = st.session_state.get('ppk_active_weight', 0)
                                    pol = st.session_state.get('ppk_active_pol_code', '+')
                                    mark_all = bool(st.session_state.get('ppk_mark_all_components', False))

                                    if matched_tr is not None:
                                        # One arrival, one absolute time.  Each trace keeps
                                        # its own relative time, measured from its own start.
                                        targets = [matched_tr]
                                        if mark_all:
                                            targets += ppk_sibling_traces(ppk_stream, matched_tr)
                                        for tgt in targets:
                                            ppk_record_pick(ppk_stream, tgt, active_mode,
                                                            abs_time, wt, pol)
                                        marked = ", ".join(t.stats.channel for t in targets)
                                    else:
                                        # No trace matched (stale plot state): keep the old
                                        # best-effort behaviour rather than dropping the pick.
                                        st.session_state.manual_picks = [
                                            p for p in st.session_state.manual_picks
                                            if not (
                                                p.get('station') == sta
                                                and p.get('phase') == active_mode
                                                and (p.get('channel') == chan or not chan or not p.get('channel'))
                                                and (not p.get('trace_starttime') or not trace_st_str or p.get('trace_starttime') == trace_st_str)
                                            )
                                        ]
                                        st.session_state.manual_picks.append({
                                            "network": net,
                                            "station": sta,
                                            "location": loc,
                                            "channel": chan,
                                            "trace_id": tr_id or sta,
                                            "trace_starttime": trace_st_str,
                                            "phase": active_mode,
                                            "rel_time_s": round(true_rel_time, 4),
                                            "time": abs_time,
                                            "time_str": abs_time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] if hasattr(abs_time, 'strftime') else str(abs_time),
                                            "weight": wt,
                                            "polarity": pol,
                                        })
                                        marked = chan or "?"

                                    # Automatically synchronize and write to SAC headers
                                    sac_ppk.apply_picks_to_sac_headers(ppk_stream, st.session_state.manual_picks)
                                    st.toast(
                                        f"🎯 {active_mode} on {sta} [{marked}] at "
                                        f"{true_rel_time:.2f}s — SAC headers updated"
                                    )
                                    _ppk_rerun()

            # SAC Header Live Inspector Table
            st.divider()
            with st.expander("📋 Verified SAC Header Inspection Table (Live Synchronized Headers)", expanded=False):
                sac_hdr_df = sac_ppk.get_sac_header_summary_df(ppk_stream)
                st.dataframe(sac_hdr_df, use_container_width=True)

            # Picks Table and Export
            with st.expander("📝 Formatted Arrival Picks Observation Table", expanded=True):
                picks_df = sac_ppk.export_picks_to_dataframe(st.session_state.manual_picks)
                if not picks_df.empty:
                    st.dataframe(picks_df, use_container_width=True)
                else:
                    st.info("No picks created yet. Click P or S on the left, then click on the waveforms above to place arrivals.")

                # Review of machine picks: Method ML-chkP / ML-chkS / ML-chkPS marks a pick
                # to check. A pick moved by clicking is done; one that is right as it is can
                # be accepted, and a wrong one with no visible arrival removed.
                if st.session_state.manual_picks:
                    if 'ppk_accepted' not in st.session_state:
                        st.session_state.ppk_accepted = set()
                    pcls = sac_ppk.pick_phase_class
                    pairs = sorted({(p.get('station', ''), pcls(p))
                                    for p in st.session_state.manual_picks if pcls(p)})
                    to_check = [f"{sta} {ph}" for sta, ph in pairs
                                if any(p.get('station') == sta and pcls(p) == ph
                                       and 'chk' in str(p.get('method', ''))
                                       and ph in str(p.get('method', '')).split('chk', 1)[1]
                                       for p in st.session_state.manual_picks)
                                and (sta, ph) not in st.session_state.ppk_accepted]
                    if to_check:
                        st.caption("To check (machine picks): " + ", ".join(to_check))
                    rv1, rv2, rv3 = st.columns([3, 1, 1])
                    with rv1:
                        chosen = st.multiselect("Station and phase", [f"{a} {b}" for a, b in pairs],
                                                key="ppk_review_sel")
                    with rv2:
                        st.write("")
                        if st.button("✅ Accept as is", use_container_width=True, key="ppk_accept_btn",
                                     disabled=not chosen):
                            for c in chosen:
                                sta, ph = c.rsplit(" ", 1)
                                st.session_state.ppk_accepted.add((sta, ph))
                            _ppk_rerun()
                    with rv3:
                        st.write("")
                        if st.button("🗑️ Remove pick", use_container_width=True, key="ppk_remove_btn",
                                     disabled=not chosen):
                            drop = {tuple(c.rsplit(" ", 1)) for c in chosen}
                            st.session_state.manual_picks = [
                                p for p in st.session_state.manual_picks
                                if (p.get('station'), sac_ppk.pick_phase_class(p)) not in drop]
                            for tr in ppk_stream:
                                for sta, ph in drop:
                                    if tr.stats.station == sta and hasattr(tr.stats, 'sac'):
                                        for k in (('a', 'ka', 'user5', 'user7', 'kuser1') if ph == 'P'
                                                  else ('t0', 'kt0', 'user6', 'kuser2')):
                                            tr.stats.sac.pop(k, None)
                            _ppk_rerun()

            st.divider()
            st.markdown("##### 4. Save SAC Files with Embedded Picks & Cross-Module Transfer")

            # Folder selector for picked waveforms
            picked_out_dir = render_folder_selector(
                "Select Destination Directory to Save Picked SAC Files",
                default_path="./data/sac_picked_waveforms",
                key_prefix="tab6_save"
            )

            # Write the picks into the files that were opened (same folder, same names).
            # Only the pick headers change; samples and other headers stay as on disk.
            src_dir = (ppk_path if ("📁" in src_mode_tab6 and not ppk_upload and ppk_path) else None)
            if src_dir and os.path.isdir(src_dir):
                if st.button(f"💾 Write picks into the opened files ({os.path.basename(os.path.normpath(src_dir))})",
                             type="primary", use_container_width=True, key="tab6_write_back"):
                    try:
                        n_ch, n_all = sac_ppk.write_picks_to_source_files(
                            src_dir, st.session_state.manual_picks,
                            st.session_state.get('ppk_accepted', set()))
                        st.session_state.ppk_seeded_for = None   # re-read from the files
                        st.session_state.ppk_accepted = set()
                        st.success(f"Picks written: {n_ch} of {n_all} SAC files changed in `{src_dir}`.")
                        _ppk_rerun()
                    except Exception as e:
                        st.error(f"Could not write the picks: {e}")
                st.caption("Writes P → A/KA and S → T0/KT0 into the files of this folder. A phase removed "
                           "here is cleared from the file; Method becomes man-chk… or manual for edited "
                           "or accepted picks.")

            p_tr1, p_tr2, p_tr3, p_tr4 = st.columns(4)

            with p_tr1:
                if st.button("📁 Save Picked SAC Files to Folder", type="primary", use_container_width=True, key="tab6_save_folder"):
                    sac_ppk.apply_picks_to_sac_headers(ppk_stream, st.session_state.manual_picks)
                    converter.write_sac_files(ppk_stream, output_dir=picked_out_dir, inventory=st.session_state.current_inventory)
                    st.success(f"Saved {len(ppk_stream)} picked SAC files with embedded arrival headers to `{picked_out_dir}`.")

            with p_tr2:
                if st.button("📍 Send to Earthquake Location", use_container_width=True, key="tab6_send_loc"):
                    # The picks travel in the SAC headers (A/KA, T0/KT0); the Earthquake
                    # Location page reads them from there when it receives the stream.
                    import time as _time
                    sac_ppk.apply_picks_to_sac_headers(ppk_stream, st.session_state.manual_picks)
                    st.session_state["dp_to_location"] = {
                        "token": _time.time(),
                        "stream": ppk_stream.copy(),
                        "inventory": st.session_state.get('current_inventory'),
                        "n_picks": len(st.session_state.manual_picks),
                    }
                    st.success(f"✅ Sent {len(ppk_stream)} waveforms and {len(st.session_state.manual_picks)} "
                               "arrival picks to Earthquake Location; they are loaded there automatically.")
                    try:
                        st.page_link("pages/1_📍_Earthquake_Location.py", label="Open Earthquake Location", icon="📍")
                    except Exception:
                        st.info("👉 Open Earthquake Location in the sidebar.")

            with p_tr3:
                if st.button("📊 Send to Source Parameters", use_container_width=True, key="tab6_send_src"):
                    sac_ppk.apply_picks_to_sac_headers(ppk_stream, st.session_state.manual_picks)
                    st.session_state.source_params_stream = ppk_stream.copy()
                    st.session_state.source_params_picks = list(st.session_state.manual_picks)
                    # Clear stale trace cache in Source Parameters to trigger fresh loading
                    for k in ['traces', 'raw_traces', 'all_full_specs', 'all_p_specs', 'all_s_specs']:
                        st.session_state.pop(k, None)
                    import time as _time
                    st.session_state["dp_to_sp_token"] = _time.time()
                    st.session_state["dp_to_sp_inventory"] = st.session_state.get('current_inventory')
                    st.success(f"✅ Sent {len(ppk_stream)} waveforms to Source Parameters; they are loaded there automatically.")
                    try:
                        st.page_link("pages/2_📊_Source_Parameters.py", label="Open Source Parameters", icon="📊")
                    except Exception:
                        st.info("👉 Open Source Parameters in the sidebar.")

            with p_tr4:
                if st.session_state.manual_picks:
                    nlloc_text = sac_ppk.export_picks_to_nlloc(st.session_state.manual_picks)
                    st.download_button(
                        label="⬇️ Download NLLoc (.obs)",
                        data=nlloc_text,
                        file_name="picks_observation.obs",
                        mime="text/plain",
                        use_container_width=True,
                        key="tab6_nlloc_btn"
                    )
        else:
            st.info("Upload or select waveform files above to begin interactive SAC PPK phase picking.")

    _ppk_run = st.fragment(_ppk_tab_body) if hasattr(st, "fragment") else _ppk_tab_body
    with tab6:
        _ppk_run()

if __name__ == "__main__":
    main()
