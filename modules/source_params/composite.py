"""
Event/station identification and multi-component spectral compositing.

Pure computation: no Streamlit, no global state.

The composite is the VECTOR SUM of the component amplitude spectra, because the
radiation-pattern factor F is defined for the total vector ground motion
(Boore & Boatwright 1984). See _vector_sum_spectrum for the history.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .util import print_with_callback
from .waveform_io import parse_filename_intelligent

__all__ = ["extract_event_id_and_station", "compute_station_composites"]

def extract_event_id_and_station(tr, fname: str) -> Tuple[str, str, str, float]:
    """
    Extract station name and robust event identifier from trace metadata and filename.
    Matches formats like:
    - IS.DSI.--.SHN.2020.168.142824.sac -> sta='DSI', event_tag='2020.168.142820'
    - DSI_2015.178.153157 -> sta='DSI', event_tag='2015.178.153157'
    - tr.stats.starttime -> fallback to UTC year.julday.hhmmss
    """
    sta = getattr(tr.stats, 'station', None)
    if not sta or sta == 'STA' or sta == 'UNKNOWN':
        if hasattr(tr.stats, 'sac') and tr.stats.sac:
            sta = getattr(tr.stats.sac, 'kstnm', None)
    if not sta:
        p_net, p_sta, p_chan = parse_filename_intelligent(fname)
        sta = p_sta or 'STA'
    sta = sta.strip().upper()

    base_name = os.path.basename(fname)
    # Search for YYYY.JJJ.HHMMSS pattern in filename (e.g. 2020.168.142824 or 2015.178.153157)
    m = re.search(r"(\d{4})[\._](\d{1,3})[\._](\d{4,6})", base_name)
    if m:
        yr, jd, hms = m.groups()
        hms_tag = hms[:6].ljust(6, '0')
        event_tag = f"{yr}.{int(jd):03d}.{hms_tag}"
        cluster_key = f"{yr}.{int(jd):03d}.{hms[:4]}"
    else:
        st_time = tr.stats.starttime
        event_tag = f"{st_time.year}.{st_time.julday:03d}.{st_time.strftime('%H%M%S')}"
        cluster_key = f"{st_time.year}.{st_time.julday:03d}.{st_time.strftime('%H%M')}"

    try:
        epoch_sec = float(tr.stats.starttime.timestamp)
    except Exception:
        epoch_sec = 0.0

    return sta, event_tag, cluster_key, epoch_sec


def _vector_sum_spectrum(s_stack: np.ndarray) -> np.ndarray:
    """
    Combine component amplitude spectra into the total ground-motion spectrum.

        |U_total(f)| = sqrt( sum_i |U_i(f)|^2 )

    The vector sum, not the per-component root mean square, is used because the
    radiation-pattern factor F (0.63 for S) is defined for the total vector
    displacement over the focal sphere (Boore & Boatwright 1984). The mean would
    underestimate Omega0 by sqrt(N_components).
    """
    return np.sqrt(np.sum(np.asarray(s_stack, dtype=float) ** 2, axis=0))


def compute_station_composites(
    all_specs: List[np.ndarray],
    all_freqs: List[np.ndarray],
    traces: List[Tuple[Any, str, float]],
    phase: str = 'P',
    snr_threshold: float = 2.0,
    noise_specs: Optional[List[Optional[np.ndarray]]] = None,
    f_min: float = 0.4,
    f_max: float = 40.0,
    log_callback=None
) -> List[Dict[str, Any]]:
    """
    Synthesize station RMS composite spectra per event across components.
    
    Robust Seismic Logic:
    1. Clusters traces by Station + Event (temporal / filename clustering within 120s window).
    2. Aligns frequency axes across components using interpolation to resolve any axis mismatch.
    3. Evaluates quality of components (Z, N, E):
       - If 3 components pass quality/SNR criteria: compute 3-component RMS composite.
       - If 2 components pass: compute 2-component RMS composite.
       - If only 1 component passes: select that single component.
    4. Formats event ID as '{STA}_{EVENT_TAG}_COMPOSITE' for seamless IB-SPE ingestion.
    """
    if not all_specs or not traces:
        return []

    # Step 1: Package metadata and group by station
    packaged_traces = []
    for i, (tr, fname, dist) in enumerate(traces):
        sta, event_tag, cluster_key, epoch_sec = extract_event_id_and_station(tr, fname)
        spec = all_specs[i]
        freq = all_freqs[i] if i < len(all_freqs) else all_freqs[0]
        noise_s = noise_specs[i] if noise_specs and i < len(noise_specs) else None
        chan = getattr(tr.stats, 'channel', 'UNK').upper()
        
        packaged_traces.append({
            'sta': sta,
            'event_tag': event_tag,
            'cluster_key': cluster_key,
            'epoch_sec': epoch_sec,
            'spec': spec,
            'freq': freq,
            'noise_spec': noise_s,
            'chan': chan,
            'fname': fname,
            'dist': dist,
            'starttime': tr.stats.starttime,
            'trace': tr
        })

    # Group by station first
    by_station = defaultdict(list)
    for pt in packaged_traces:
        by_station[pt['sta']].append(pt)

    # Cluster each station's traces into distinct events (within 120 seconds or matching date tag)
    event_clusters = []
    for sta, sta_list in by_station.items():
        sta_list_sorted = sorted(sta_list, key=lambda x: x['epoch_sec'])
        current_cluster = []
        for tr_item in sta_list_sorted:
            if not current_cluster:
                current_cluster.append(tr_item)
            else:
                same_tag = (tr_item['cluster_key'] == current_cluster[0]['cluster_key'])
                close_time = abs(tr_item['epoch_sec'] - current_cluster[0]['epoch_sec']) <= 120.0
                if same_tag or close_time:
                    current_cluster.append(tr_item)
                else:
                    event_clusters.append(current_cluster)
                    current_cluster = [tr_item]
        if current_cluster:
            event_clusters.append(current_cluster)

    results = []

    # Process each event cluster
    for comps in event_clusters:
        if not comps:
            continue
        sta = comps[0]['sta']

        # Determine representative event tag: prioritize vertical component ('Z') or earliest time
        z_comp = next((c for c in comps if c['chan'].endswith('Z')), None)
        rep_comp = z_comp if z_comp else min(comps, key=lambda c: c['starttime'])
        event_tag = rep_comp['event_tag']
        event_id = f"{sta}_{event_tag}_COMPOSITE"

        # Step 2: Establish Master Common Frequency Grid
        ref_f = rep_comp['freq']
        valid_band = (ref_f >= f_min) & (ref_f <= f_max)
        if np.sum(valid_band) >= 8:
            f_common = ref_f[valid_band]
        else:
            f_common = np.logspace(np.log10(max(f_min, 0.1)), np.log10(min(f_max, 100.0)), 150)

        # Step 3: Evaluate each component & interpolate onto f_common (resolves axis mismatch)
        evaluated_comps = []
        for c in comps:
            f_orig = c['freq']
            s_orig = c['spec']

            # Interpolate onto f_common
            s_interp = np.interp(f_common, f_orig, s_orig)

            # Quality assessment
            is_valid = bool(np.all(np.isfinite(s_interp)) and np.all(s_interp > 0))
            avg_snr = 10.0
            n_interp = None
            if c['noise_spec'] is not None and len(c['noise_spec']) == len(f_orig):
                n_interp = np.interp(f_common, f_orig, c['noise_spec'])
                snr_arr = np.divide(s_interp, np.maximum(n_interp, 1e-30))
                valid_snr = snr_arr[np.isfinite(snr_arr)]
                avg_snr = float(np.median(valid_snr)) if len(valid_snr) > 0 else 0.0
                passes_snr = avg_snr >= snr_threshold
            else:
                passes_snr = True

            is_good = is_valid and passes_snr
            evaluated_comps.append({
                'chan': c['chan'],
                'spec_interp': s_interp,
                'dist': c['dist'],
                'is_good': is_good,
                'avg_snr': avg_snr,
                'noise_interp': n_interp
            })

        good_comps = [ec for ec in evaluated_comps if ec['is_good']]

        # Step 4: Component Selection Logic
        # - When 3 components are good: RMS of all 3
        # - When 2 components are good: RMS of the 2
        # - When only 1 component is good: select that single component
        if len(good_comps) >= 3:
            used_comps = good_comps[:3]
            s_stack = np.array([c['spec_interp'] for c in used_comps])
            rms_spec = _vector_sum_spectrum(s_stack)
            comp_names = ", ".join([c['chan'] for c in used_comps])
            msg = f"🌀 Event {event_id}: All 3 components ({comp_names}) are good (SNR ≥ {snr_threshold}). Synthesized 3-component RMS composite."
        elif len(good_comps) == 2:
            used_comps = good_comps
            s_stack = np.array([c['spec_interp'] for c in used_comps])
            rms_spec = _vector_sum_spectrum(s_stack)
            comp_names = ", ".join([c['chan'] for c in used_comps])
            msg = f"🌀 Event {event_id}: 2 components ({comp_names}) are good (SNR ≥ {snr_threshold}). Synthesized 2-component RMS composite."
        elif len(good_comps) == 1:
            used_comps = good_comps
            rms_spec = used_comps[0]['spec_interp']
            msg = f"🌀 Event {event_id}: Only 1 component ({used_comps[0]['chan']}) is good. Selected single component."
        else:
            # Fallback if none passed strict SNR: use all available components
            used_comps = evaluated_comps
            s_stack = np.array([c['spec_interp'] for c in used_comps])
            rms_spec = _vector_sum_spectrum(s_stack)
            comp_names = ", ".join([c['chan'] for c in used_comps])
            msg = f"⚠️ Event {event_id}: No components strictly passed SNR. Used fallback average of ({comp_names})."

        print_with_callback(msg, log_callback)
        mean_dist = float(np.mean([c['dist'] for c in used_comps]))

        # Noise of the composite: the same vector sum over the same components as the
        # signal, so S/N of the composite is consistent. None when any used component
        # has no noise spectrum (the IB-SPE likelihood then has no noise term).
        n_list = [c['noise_interp'] for c in used_comps]
        comp_noise = (_vector_sum_spectrum(np.array(n_list))
                      if n_list and all(n is not None for n in n_list) else None)

        results.append({
            "station": sta,
            "event_id": event_id,
            "composite_spectrum": rms_spec,
            "frequency_axis": f_common,
            "dist": mean_dist,
            "n_components": len(used_comps),
            "components_used": [c['chan'] for c in used_comps],
            "phase": phase,
            "composite_noise": comp_noise
        })

    return results
