"""Data Processing: load waveforms and station metadata for the whole page.

One place to bring waveforms and their StationXML into the Data Processing
session.  The stream becomes the *active stream* that the Signal Conditioning,
Spectrum Inspection and SAC PPK tabs use when "Use Active Stream" is selected,
and the inventory becomes the session StationXML used for response removal and
sent on to Earthquake Location and Source Parameters.

The units of the loaded waveforms are reported (raw counts, or ground motion
when the instrument response has already been removed), because the later
modules remove the response only from counts.
"""
from __future__ import annotations

import os
from typing import Optional

import streamlit as st
from obspy import Stream


def _units(stream):
    from modules.mechanism.components import guess_units
    return guess_units(stream)


def _response_coverage(stream, inventory) -> str:
    """How many traces of the stream have a response in the inventory."""
    if inventory is None or not stream:
        return ""
    n_ok = 0
    for tr in stream:
        try:
            inventory.get_response(tr.id, tr.stats.starttime)
            n_ok += 1
        except Exception:                                       # noqa: BLE001
            pass
    return f"{n_ok} of {len(stream)} traces have an instrument response in the StationXML."


#: Labels of the waveform-source choice in the other Data Processing tabs.
SRC_UPLOAD = "📁 Upload"
SRC_ACTIVE = "🌐 Use active stream"
#: Session keys of those choices (SAC header inspector, Spectrum QC, SAC PPK).
SRC_KEYS = ("tab2_insp_src_mode", "tab5_src_mode", "tab6_src_mode")


def prefer_active_stream() -> None:
    """Select 'Use active stream' in the other tabs once data are loaded here.
    The user can still switch any of them back to 'Upload'."""
    for k in SRC_KEYS:
        st.session_state[k] = SRC_ACTIVE


def _remove_response_panel(stream, inventory) -> None:
    """Remove the instrument response only: no detrending beyond the mean,
    no band filter.  The result becomes the processed stream that the later
    tabs use; the raw stream is kept."""
    from modules.data_processing import preprocessing

    with st.container(border=True):
        st.markdown("##### 3. Remove the instrument response (optional)")
        st.caption("Only the response is removed: the mean is subtracted and the "
                   "trace ends are tapered, as the deconvolution requires, with a "
                   "pre-filter that is flat between its inner corners. No band "
                   "filter, detrending or resampling is applied; those remain in "
                   "Signal Conditioning.")
        c1, c2, c3, c4 = st.columns(4)
        out = c1.selectbox("Output", ["Velocity (m/s)", "Displacement (m)",
                                      "Acceleration (m/s²)"], key="load_tab_rr_out")
        f1 = c2.number_input("Pre-filter f1 (Hz)", 0.0005, 1.0, 0.005, 0.001,
                             format="%.4f", key="load_tab_rr_f1")
        f2 = c3.number_input("Pre-filter f2 (Hz)", 0.001, 2.0, 0.01, 0.001,
                             format="%.4f", key="load_tab_rr_f2",
                             help="The response is removed without attenuation "
                                  "above f2 and up to 80 % of each trace's Nyquist "
                                  "frequency; the pre-filter tapers to zero at f1 "
                                  "and at 90 % of Nyquist.")
        wl = c4.number_input("Water level (dB)", 0.0, 200.0, 60.0, 10.0,
                             key="load_tab_rr_wl")
        if f2 <= f1:
            st.warning("f2 must exceed f1.")
            return
        code = {"V": "VEL", "D": "DISP", "A": "ACC"}[out[0]]
        if st.button("📡 Remove instrument response", type="primary",
                     use_container_width=True, key="load_tab_rr_go"):
            corrected, failed = Stream(), []
            with st.spinner("Removing the instrument response..."):
                for tr in stream:
                    nyq = 0.5 * float(tr.stats.sampling_rate)
                    try:
                        corrected += preprocessing.remove_response(
                            tr.copy(), inventory=inventory, output=code,
                            pre_filt=(float(f1), float(f2), 0.8 * nyq, 0.9 * nyq),
                            water_level=float(wl))
                    except Exception as exc:                    # noqa: BLE001
                        failed.append(f"{tr.id} ({exc})")
            if len(corrected):
                st.session_state.processed_stream = corrected
                prefer_active_stream()
                st.success(f"Instrument response removed from {len(corrected)} of "
                           f"{len(stream)} traces (output: {out}). The corrected stream "
                           "is now the active stream for the later tabs; the raw "
                           "stream is kept.")
            if failed:
                st.warning(f"{len(failed)} trace(s) have no usable response and were "
                           "left out: " + "; ".join(failed[:8])
                           + (" …" if len(failed) > 8 else ""))


def _example_box() -> None:
    """The built-in example (Ridgecrest), loaded exactly like the user's data."""
    from utils import examples
    if not examples.available("ridgecrest"):
        return
    ref = examples.reference("ridgecrest").get("catalog", {})
    body = (
        "For practice without data of your own: 96 waveforms (raw counts) from "
        "32 broadband stations of the Southern California Seismic Network, with "
        "the StationXML that holds their instrument responses. The SAC headers "
        "already contain the analysts' P and S picks and P first motions; they "
        "can be kept or replaced in SAC PPK. After loading, remove the response "
        "below if required, pick or review the phases in **SAC PPK**, and send "
        "the event to Earthquake Location or Source Parameters.\n\n"
        f"Catalogue values for comparison (SCSN): {ref.get('latitude', 0):.4f} N, "
        f"{abs(ref.get('longitude', 0)):.4f} W, depth {ref.get('depth_km', 0):.1f} km, "
        f"{ref.get('mag_type', 'Mw')} {ref.get('magnitude', 0):.2f}. Velocity model: "
        "southern California (select it on the Earthquake Location page).")
    if examples.example_box("dp_load_example", examples.RIDGECREST_TITLE, body,
                            "📥 Load the example data"):
        stream = examples.ridgecrest_stream()
        st.session_state.current_stream = stream
        st.session_state.current_inventory = examples.ridgecrest_inventory()
        st.session_state.processed_stream = None
        prefer_active_stream()
        st.success(f"Example loaded: {len(stream)} traces and the StationXML.")


def render_load_tab(loader) -> None:
    st.subheader("📂 Load Waveforms and Station Metadata")
    st.markdown(
        "Load the waveforms and their StationXML here once. The stream becomes the "
        "active stream used by the **Signal Conditioning**, **Spectrum Inspection** and "
        "**SAC PPK** tabs (option *Use Active Stream*), and the StationXML becomes the "
        "session metadata used for response removal and sent to Earthquake Location "
        "and Source Parameters.")

    _example_box()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 1. Waveforms")
        wf_files = st.file_uploader(
            "Waveform files (MiniSEED, SAC or SEED)",
            type=["mseed", "miniseed", "sac", "seed", "ms"],
            accept_multiple_files=True, key="load_tab_wf")
        wf_dir = st.text_input(
            "or a folder on this computer", value="", key="load_tab_wf_dir",
            placeholder="C:/data/events/38472279")
    with c2:
        st.markdown("##### 2. Station metadata")
        xml_file = st.file_uploader(
            "StationXML, dataless SEED or RESP file",
            type=["xml", "stationxml", "seed", "dataless", "resp"],
            key="load_tab_xml")
        st.caption("Required for response removal and for Mw and ML. Not needed when "
                   "the waveforms are already in ground motion and only picking is "
                   "intended.")

    if st.button("📂 Load into Data Processing", type="primary",
                 use_container_width=True, key="load_tab_go"):
        stream: Optional[Stream] = None
        try:
            if wf_files:
                stream = Stream()
                for f in wf_files:
                    stream += loader.load_waveform(f)
            elif wf_dir.strip():
                if not os.path.isdir(wf_dir.strip()):
                    st.error(f"The folder `{wf_dir.strip()}` does not exist.")
                else:
                    stream = loader.load_waveforms_from_directory(wf_dir.strip())
        except Exception as exc:                                # noqa: BLE001
            st.error(f"The waveforms could not be read: {exc}")
            stream = None
        inventory = None
        if xml_file is not None:
            try:
                inventory = loader.load_inventory(xml_file)
            except Exception as exc:                            # noqa: BLE001
                st.error(f"The station metadata could not be read: {exc}")
        if stream is not None and len(stream):
            stream.sort(keys=["network", "station", "location", "channel"])
            st.session_state.current_stream = stream
            # a new data set replaces any earlier processing result
            st.session_state.processed_stream = None
            st.session_state["load_tab_summary"] = True
            prefer_active_stream()
        elif stream is not None:
            st.warning("No traces were found in the selected files.")
        if inventory is not None:
            st.session_state.current_inventory = inventory

    stream = st.session_state.get("current_stream")
    inventory = st.session_state.get("current_inventory")
    if stream:
        with st.container(border=True):
            st.markdown("##### Active data")
            n_sta = len({(tr.stats.network, tr.stats.station) for tr in stream})
            t0 = min(tr.stats.starttime for tr in stream)
            t1 = max(tr.stats.endtime for tr in stream)
            st.markdown(f"**{len(stream)} traces** from **{n_sta} stations**, "
                        f"{str(t0)[:19]} to {str(t1)[:19]} UTC.")
            units, why = _units(stream)
            if units == "counts":
                st.markdown("Units: **raw counts**. The instrument response has not been "
                            "removed; it is removed in Signal Conditioning or by the "
                            "later modules.")
            elif units:
                st.markdown(f"Units: **{units}** ({why}). The instrument response has "
                            "already been removed, so it is not removed again.")
            else:
                st.markdown(f"Units: **not determined** ({why}).")
            if inventory is not None:
                try:
                    n_inv = len(inventory.get_contents().get("stations", []))
                except Exception:                               # noqa: BLE001
                    n_inv = 0
                st.markdown(f"StationXML: **{n_inv} stations**. "
                            + _response_coverage(stream, inventory))
            else:
                st.markdown("StationXML: **none loaded**.")
            proc = st.session_state.get("processed_stream")
            if proc is not None:
                p_units, _ = _units(proc)
                st.markdown(f"Active stream for the later tabs: **processed copy** "
                            f"({len(proc)} traces, units: {p_units or 'not determined'}). "
                            "The raw stream is kept.")
                if st.button("↩️ Use the raw stream again", key="load_tab_use_raw"):
                    st.session_state.processed_stream = None
                    st.rerun()
        if units == "counts" and inventory is not None:
            _remove_response_panel(stream, inventory)
        elif units == "counts":
            st.info("Load the StationXML above to remove the instrument response here.")
    else:
        st.info("No waveforms loaded yet.")
