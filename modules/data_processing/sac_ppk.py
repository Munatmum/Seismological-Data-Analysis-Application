"""
SAC PPK (Phase Picking) & Header Management Module
Provides interactive pick management, SAC header synchronization (a, ka, t0-t9, kt0-kt9, f),
and export to standard seismological pick formats (CSV, NonLinLoc, HYPOINVERSE, SEISAN).
"""
import os
import io
from typing import List, Dict, Any, Optional, Tuple, Union
import pandas as pd
import numpy as np
import obspy
from obspy import Stream, Trace, UTCDateTime


# Polarity letters that may be carried on the tail of a `ka` / `kt0` label.
# The application's Earthquake Location export writes e.g. "PgU" / "PnD";
# FOCMEC and SAC's own PPK use the same letters, so one reader serves both.
_POL_TAIL = {"u": "+", "c": "+", "+": "+", "d": "-", "r": "-", "-": "-"}


def _split_phase_polarity(label: str, default_phase: str) -> Tuple[str, str]:
    """Separate ``"PgU"`` into ``("Pg", "+")``.

    Returns the phase name and the first motion as ``'+'``, ``'-'`` or ``'?'``.
    A bare label such as ``"P"`` or ``"Sg"`` keeps its name and reports an
    unknown polarity; a lone ``"D"`` or ``"U"`` is treated as a polarity on the
    default phase rather than as a phase called D.
    """
    text = str(label or "").strip()
    if not text:
        return default_phase, "?"
    tail = _POL_TAIL.get(text[-1:].lower(), "")
    if tail and len(text) > 1:
        return text[:-1], tail
    if tail and len(text) == 1:
        return default_phase, tail
    return text, "?"


def _num(sac, key):
    """A numeric SAC header, or None when it is absent or SAC's null."""
    v = sac.get(key) if hasattr(sac, "get") else getattr(sac, key, None)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f) or abs(f + 12345.0) < 1e-3:
        return None
    return f


def _onset(sac, key) -> str:
    v = str(sac.get(key, "") if hasattr(sac, "get") else "").strip().lower()[:1]
    return v if v in ("i", "e", "q") else ""


def extract_sac_picks(stream: Stream) -> List[Dict[str, Any]]:
    """
    Extract existing arrival picks stored in SAC headers of an ObsPy Stream.
    Reads:
      - 'a' / 'ka': P arrival
      - 't0' / 'kt0': S arrival
      - 't1'-'t9' / 'kt1'-'kt9': User defined arrivals
      - 'f' / 'kf': Finis / Coda end
    
    Returns list of pick dictionaries:
      [{'station': ..., 'channel': ..., 'phase': ..., 'time': UTCDateTime, 'rel_time_s': float, ...}]
    """
    picks = []
    
    for tr in stream:
        if not hasattr(tr.stats, 'sac') or not tr.stats.sac:
            continue
            
        sac = tr.stats.sac
        # SAC times are measured from the reference time `nz*`, and `b` is the
        # trace start relative to it.  `nzmsec` has only millisecond
        # resolution, so a trace that starts at, say, .8299 s gets a reference
        # at .830 and `b` becomes -100 microseconds -- small, but it is the
        # difference between a pick time that is exactly right and one that is
        # nearly right.  Absolute times below therefore subtract `b`;
        # `rel_time_s` keeps the header value verbatim so that writing it back
        # reproduces the file unchanged.
        _b = sac.get('b', 0.0)
        try:
            _b = float(_b)
            if not np.isfinite(_b) or abs(_b + 12345.0) < 1e-3:
                _b = 0.0
        except (TypeError, ValueError):
            _b = 0.0
        net = tr.stats.network or ""
        sta = tr.stats.station or ""
        loc = tr.stats.location or ""
        cha = tr.stats.channel or ""
        st_time = tr.stats.starttime
        
        # 1. P Arrival ('a' header)
        if 'a' in sac and sac['a'] is not None and not np.isnan(sac['a']) and sac['a'] != -12345.0:
            rel_t = float(sac['a'])
            abs_t = st_time + (rel_t - _b)
            phase_name, polarity = _split_phase_polarity(sac.get('ka', ''), 'P')
            if polarity == "?":
                u7 = _num(sac, 'user7')
                if u7 is not None and u7 != 0:
                    polarity = "+" if u7 > 0 else "-"
            sigma = _num(sac, 'user5')
            picks.append({
                "network": net,
                "station": sta,
                "location": loc,
                "channel": cha,
                "trace_id": tr.id,
                "phase": phase_name,
                "rel_time_s": round(rel_t, 4),
                "time": abs_t,
                "time_str": abs_t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "weight": 0,
                "polarity": polarity,
                "onset": _onset(sac, 'kuser1'),
                "uncertainty_s": sigma,
                "method": str(sac.get('kuser0', '')).strip(),
                "header_key": "a"
            })
            
        # 2. S Arrival ('t0' header)
        if 't0' in sac and sac['t0'] is not None and not np.isnan(sac['t0']) and sac['t0'] != -12345.0:
            rel_t = float(sac['t0'])
            abs_t = st_time + (rel_t - _b)
            phase_name, polarity = _split_phase_polarity(sac.get('kt0', ''), 'S')
            sigma = _num(sac, 'user6')
            picks.append({
                "network": net,
                "station": sta,
                "location": loc,
                "channel": cha,
                "trace_id": tr.id,
                "phase": phase_name,
                "rel_time_s": round(rel_t, 4),
                "time": abs_t,
                "time_str": abs_t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "weight": 0,
                "polarity": polarity,
                "onset": _onset(sac, 'kuser2'),
                "uncertainty_s": sigma,
                "method": str(sac.get('kuser0', '')).strip(),
                "header_key": "t0"
            })
            
        # 3. Markers t1 to t9
        for i in range(1, 10):
            t_key = f"t{i}"
            kt_key = f"kt{i}"
            if t_key in sac and sac[t_key] is not None and not np.isnan(sac[t_key]) and sac[t_key] != -12345.0:
                rel_t = float(sac[t_key])
                abs_t = st_time + (rel_t - _b)
                phase_name = str(sac.get(kt_key, f"T{i}")).strip() or f"T{i}"
                picks.append({
                    "network": net,
                    "station": sta,
                    "location": loc,
                    "channel": cha,
                    "trace_id": tr.id,
                    "phase": phase_name,
                    "rel_time_s": round(rel_t, 4),
                    "time": abs_t,
                    "time_str": abs_t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                    "weight": 0,
                    "polarity": "?",
                    "header_key": t_key
                })
                
        # 4. Finis ('f' header)
        if 'f' in sac and sac['f'] is not None and not np.isnan(sac['f']) and sac['f'] != -12345.0:
            rel_t = float(sac['f'])
            abs_t = st_time + (rel_t - _b)
            phase_name = str(sac.get('kf', 'F')).strip() or 'F'
            picks.append({
                "network": net,
                "station": sta,
                "location": loc,
                "channel": cha,
                "trace_id": tr.id,
                "phase": phase_name,
                "rel_time_s": round(rel_t, 4),
                "time": abs_t,
                "time_str": abs_t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "weight": 0,
                "polarity": "?",
                "header_key": "f"
            })
            
    return picks

def apply_picks_to_sac_headers(stream: Stream, picks: List[Dict[str, Any]]) -> Stream:
    """
    Embed a list of arrival picks into the SAC headers of an ObsPy Stream.
    Assigns:
      - 'P' / 'Pg' / 'Pn' -> sac['a'] and sac['ka']
      - 'S' / 'Sg' / 'Sn' -> sac['t0'] and sac['kt0']
      - Custom or additional -> sac['t1']..sac['t9'] and sac['kt1']..sac['kt9']
      - 'F' / 'Coda' -> sac['f'] and sac['kf']
    """
    # Group picks by station / trace
    for tr in stream:
        if not hasattr(tr.stats, 'sac') or tr.stats.sac is None:
            tr.stats.sac = {}
            
        sta = tr.stats.station
        cha = tr.stats.channel
        st_time = tr.stats.starttime
        
        # Find matching picks for this trace
        sta_picks = []
        for p in picks:
            if p.get('station') != sta:
                continue
            if p.get('channel') and p.get('channel') != cha:
                continue
            p_st = p.get('trace_starttime')
            if p_st:
                if p_st != str(st_time.isoformat()) and p_st != str(st_time):
                    continue
            elif 'time' in p and p['time']:
                try:
                    p_utc = UTCDateTime(p['time'])
                    if not ((st_time - 1.0) <= p_utc <= (tr.stats.endtime + 1.0)):
                        continue
                except Exception:
                    pass
            sta_picks.append(p)
        
        custom_t_idx = 1
        for p in sta_picks:
            phase = str(p.get('phase', 'P')).strip().upper()
            
            # Calculate relative time in seconds from starttime
            if 'rel_time_s' in p and p['rel_time_s'] is not None:
                rel_t = float(p['rel_time_s'])
            elif 'time' in p and p['time']:
                t_val = UTCDateTime(p['time'])
                rel_t = float(t_val - st_time)
            else:
                continue
                
            # A first motion is only meaningful on a vertical component; on a
            # horizontal the sign of the first swing depends on the back
            # azimuth and is not a P polarity at all.
            pol = str(p.get('polarity', '') or '').strip().lower()
            letter = {'+': 'U', 'u': 'U', 'c': 'U',
                      '-': 'D', 'd': 'D', 'r': 'D'}.get(pol, '')
            vertical = (not cha) or cha[-1].upper() in ('Z', '3')
            label = str(p.get('phase', '') or phase).strip()

            if phase in ['P', 'PG', 'PN', 'P1', 'IP0', 'EP0']:
                tr.stats.sac['a'] = rel_t
                if letter and vertical:
                    tr.stats.sac['ka'] = (label[:7] + letter)
                    tr.stats.sac['user7'] = 1.0 if letter == 'U' else -1.0
                else:
                    tr.stats.sac['ka'] = label[:8]
                sig = p.get('uncertainty_s')
                if sig is not None and np.isfinite(float(sig)) and float(sig) > 0:
                    tr.stats.sac['user5'] = float(sig)
                on = str(p.get('onset', '') or '').strip().lower()[:1]
                if on in ('i', 'e', 'q'):
                    tr.stats.sac['kuser1'] = on
            elif phase in ['S', 'SG', 'SN', 'S1', 'IS0', 'ES0']:
                tr.stats.sac['t0'] = rel_t
                tr.stats.sac['kt0'] = label[:8]
                sig = p.get('uncertainty_s')
                if sig is not None and np.isfinite(float(sig)) and float(sig) > 0:
                    tr.stats.sac['user6'] = float(sig)
                on = str(p.get('onset', '') or '').strip().lower()[:1]
                if on in ('i', 'e', 'q'):
                    tr.stats.sac['kuser2'] = on
            elif phase in ['F', 'FINIS', 'CODA', 'END']:
                tr.stats.sac['f'] = rel_t
                tr.stats.sac['kf'] = phase[:8]
            else:
                if custom_t_idx <= 9:
                    tr.stats.sac[f't{custom_t_idx}'] = rel_t
                    tr.stats.sac[f'kt{custom_t_idx}'] = phase[:8]
                    custom_t_idx += 1

    return stream

# Phase names that apply_picks_to_sac_headers writes to `a` (P) and `t0` (S).
P_PHASES = ('P', 'PG', 'PN', 'P1', 'IP0', 'EP0')
S_PHASES = ('S', 'SG', 'SN', 'S1', 'IS0', 'ES0')


def pick_phase_class(pick: Dict[str, Any]) -> Optional[str]:
    """'P' or 'S' for a pick stored in `a` / `t0`; None for any other marker (e.g. Ptheo in t8)."""
    ph = str(pick.get('phase', '')).strip().upper()
    return 'P' if ph in P_PHASES else ('S' if ph in S_PHASES else None)


# Pick headers rewritten by write_picks_to_source_files; everything else in a file is kept.
_PICK_KEYS = ("a", "ka", "t0", "kt0", "user5", "user6", "user7", "kuser1", "kuser2")


def _next_method_tag(old_tag: str, p_done: bool, s_done: bool) -> str:
    """The kuser0 label after phases were edited or accepted by hand.

    Machine picks to check carry ``ML-chkP`` / ``ML-chkS`` / ``ML-chkPS``
    (tools/pick_aqaba.py). A phase moved, removed or accepted in the picker
    leaves the list; ``man-chkS`` means S still waits, ``manual`` that nothing does.
    """
    tag = str(old_tag or "").strip()
    if not (p_done or s_done):
        return tag
    pend = tag.split("chk", 1)[1] if "chk" in tag else ""
    if p_done:
        pend = pend.replace("P", "")
    if s_done:
        pend = pend.replace("S", "")
    return f"man-chk{pend}" if pend else "manual"


def write_picks_to_source_files(folder: str, picks: List[Dict[str, Any]],
                                accepted: Optional[set] = None) -> Tuple[int, int]:
    """Write the picker's picks back into the SAC files of ``folder``, in place.

    The pick list is the complete state of the picks: a phase that is not in it is
    cleared from the file. Only the pick headers (``a``/``ka``, ``t0``/``kt0``, their
    uncertainties, polarity and onsets) and the label ``kuser0`` change; the samples
    and all other headers are kept as on disk, so a filter applied in the picker
    never reaches the files. ``accepted`` holds (station, 'P'|'S') pairs confirmed
    unchanged by eye. Returns (files changed, files read).
    """
    import glob as _glob
    accepted = accepted or set()
    files = sorted(set(_glob.glob(os.path.join(folder, "*.sac")) + _glob.glob(os.path.join(folder, "*.SAC"))))
    # Only P and S picks: other markers (t1-t9, f) stay exactly as they are in the files.
    ps_picks = [p for p in picks if pick_phase_class(p)]
    n_changed = 0
    for f in files:
        tr = obspy.read(f, format="SAC")[0]
        sac = tr.stats.sac
        old = {k: sac.get(k) for k in _PICK_KEYS}
        old_a, old_t0 = _num(sac, 'a'), _num(sac, 't0')
        for k in _PICK_KEYS:
            sac.pop(k, None)
        apply_picks_to_sac_headers(Stream([tr]), ps_picks)
        new_a, new_t0 = _num(sac, 'a'), _num(sac, 't0')

        def _moved(o, n):
            return (o is None) != (n is None) or (o is not None and abs(o - n) > 0.005)

        sta = tr.stats.station
        p_done = _moved(old_a, new_a) or (sta, 'P') in accepted
        s_done = _moved(old_t0, new_t0) or (sta, 'S') in accepted
        other = any(str(old[k]) != str(sac.get(k)) for k in _PICK_KEYS if k not in ("a", "t0"))
        if not (p_done or s_done or other):
            for k, v in old.items():          # nothing to do: leave the file untouched
                if v is not None:
                    sac[k] = v
            continue
        tag = _next_method_tag(sac.get('kuser0', ''), p_done, s_done)
        if tag:
            sac['kuser0'] = tag[:8]
        tr.write(f, format="SAC")
        n_changed += 1
    return n_changed, len(files)


def export_picks_to_dataframe(picks: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert pick list to a formatted pandas DataFrame."""
    if not picks:
        return pd.DataFrame(columns=["Station", "Channel", "Phase", "RelTime_s", "UTCTime", "Weight", "Polarity", "Method"])
        
    records = []
    for p in picks:
        t_str = p.get('time_str')
        if not t_str and 'time' in p and p['time']:
            try:
                t_str = UTCDateTime(p['time']).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            except Exception:
                t_str = str(p['time'])
                
        records.append({
            "Station": p.get('station', ''),
            "Channel": p.get('channel', ''),
            "Phase": p.get('phase', 'P'),
            "RelTime_s": round(float(p.get('rel_time_s', 0.0)), 4),
            "UTCTime": t_str or "",
            "Weight": p.get('weight', 0),
            "Polarity": p.get('polarity', '+'),
            "Method": p.get('method', '')
        })
    return pd.DataFrame(records)

def export_picks_to_nlloc(picks: List[Dict[str, Any]]) -> str:
    """
    Format picks in NonLinLoc (NLLoc) phase observation format.
    Format:
      STA  INST  COMP  ONSET  PHASE  POLARITY  DATE(YYYYMMDD)  TIME(HHMM)  SS.SSS  ERR_TYPE  ERR_MAG ...
    """
    lines = []
    lines.append("# NonLinLoc Observation File generated by Seismology Workbench")
    lines.append("# STA INST COMP ONSET PHASE POL DATE TIME SS.SSS ERR")
    
    for p in picks:
        sta = p.get('station', 'STA')[:6].ljust(6)
        cha = p.get('channel', 'HHZ')[:3].ljust(4)
        phase = p.get('phase', 'P')[:6].ljust(6)
        pol = p.get('polarity', '?')[:1]
        weight = p.get('weight', 0)
        
        # Calculate time parts
        if 'time' in p and p['time']:
            t = UTCDateTime(p['time'])
            date_str = t.strftime("%Y%m%d")
            time_str = t.strftime("%H%M")
            sec_str = f"{t.second + t.microsecond * 1e-6:06.3f}"
        else:
            date_str = "20260101"
            time_str = "0000"
            sec_str = f"{float(p.get('rel_time_s', 0.0)):06.3f}"
            
        err = "GAU"
        err_mag = {0: "0.020", 1: "0.050", 2: "0.100", 3: "0.200", 4: "0.500"}.get(weight, "0.050")
        
        line = f"{sta} ?    {cha} ?     {phase} {pol}   {date_str} {time_str} {sec_str} {err} {err_mag} 0.0 0.0 0.0"
        lines.append(line)
        
    return "\n".join(lines)

def compute_spectrum_qc_metrics(trace: Trace, fmin: float = 0.5, fmax: float = 25.0) -> Dict[str, Any]:
    """
    Compute spectral quality control (QC) metrics for a single trace:
      - Signal-to-Noise Ratio (SNR) in band
      - Spectral smoothness / flatness
      - Monochromatic spike detection (sharp resonant frequency spikes)
      - Recommended QC flag: 'GOOD', 'NOISY', 'SPIKE', 'CLIPPED'
    """
    data = trace.data.astype(np.float64)
    fs = float(trace.stats.sampling_rate)
    n = len(data)
    
    if n < 32:
        return {
            "snr_db": 0.0,
            "flatness": 0.0,
            "spike_ratio": 0.0,
            "has_spike": False,
            "is_clipped": False,
            "status": "POOR",
            "reason": "Trace too short"
        }
        
    # Check clipping
    max_val = np.max(np.abs(data))
    is_clipped = bool(np.sum(np.abs(data) >= 0.999 * max_val) > max(5, int(0.01 * n)))
    
    # FFT spectrum
    fft_vals = np.abs(np.fft.rfft(data))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    
    # In-band indices
    in_band = (freqs >= fmin) & (freqs <= min(fmax, fs / 2.0))
    if not np.any(in_band):
        in_band = (freqs > 0)
        
    band_amps = fft_vals[in_band]
    if len(band_amps) == 0 or np.all(band_amps == 0):
        return {
            "snr_db": 0.0,
            "flatness": 0.0,
            "spike_ratio": 0.0,
            "has_spike": False,
            "is_clipped": False,
            "status": "POOR",
            "reason": "Flatline / Zero data"
        }
        
    # Peak-to-median ratio to detect resonant spikes
    median_amp = np.median(band_amps) + 1e-12
    max_amp = np.max(band_amps)
    spike_ratio = float(max_amp / median_amp)
    has_spike = bool(spike_ratio > 18.0)
    
    # Geometric mean / Arithmetic mean for Spectral Flatness
    geo_mean = np.exp(np.mean(np.log(band_amps + 1e-12)))
    arith_mean = np.mean(band_amps) + 1e-12
    flatness = float(geo_mean / arith_mean)
    
    # Estimated SNR
    noise_est = np.percentile(band_amps, 15) + 1e-12
    signal_est = np.percentile(band_amps, 90) + 1e-12
    snr_db = float(20.0 * np.log10(signal_est / noise_est))
    
    # Determination
    if is_clipped:
        status = "CLIPPED"
        reason = "Signal is clipped / saturated"
    elif has_spike:
        status = "MONOCHROMATIC_SPIKE"
        reason = f"Resonant noise spike detected (Peak/Median = {spike_ratio:.1f})"
    elif snr_db < 6.0:
        status = "LOW_SNR"
        reason = f"Low signal-to-noise ratio ({snr_db:.1f} dB)"
    else:
        status = "HIGH_QUALITY"
        reason = "Clean spectrum & clear signal"
        
    return {
        "snr_db": round(snr_db, 2),
        "flatness": round(flatness, 4),
        "spike_ratio": round(spike_ratio, 2),
        "has_spike": has_spike,
        "is_clipped": is_clipped,
        "status": status,
        "reason": reason
    }

def get_sac_header_summary_df(stream: Stream) -> pd.DataFrame:
    """
    Extract key SAC header variables from all traces into a summary DataFrame.
    """
    records = []
    for tr in stream:
        sac = getattr(tr.stats, 'sac', {}) or {}
        records.append({
            "Trace ID": tr.id,
            "Station": tr.stats.station,
            "Channel": tr.stats.channel,
            "A (P-Arrival s)": round(float(sac.get('a')), 4) if 'a' in sac and sac['a'] is not None and not np.isnan(sac['a']) else None,
            "KA (P-Phase)": sac.get('ka', '').strip() if 'ka' in sac else "",
            "T0 (S-Arrival s)": round(float(sac.get('t0')), 4) if 't0' in sac and sac['t0'] is not None and not np.isnan(sac['t0']) else None,
            "KT0 (S-Phase)": sac.get('kt0', '').strip() if 'kt0' in sac else "",
            "STLA": round(float(sac.get('stla')), 4) if 'stla' in sac and sac['stla'] is not None and not np.isnan(sac['stla']) else None,
            "STLO": round(float(sac.get('stlo')), 4) if 'stlo' in sac and sac['stlo'] is not None and not np.isnan(sac['stlo']) else None,
            "STEL": round(float(sac.get('stel')), 1) if 'stel' in sac and sac['stel'] is not None and not np.isnan(sac['stel']) else None,
            "Delta (s)": round(float(tr.stats.delta), 4),
            "NPTS": int(tr.stats.npts)
        })
    return pd.DataFrame(records)

def auto_pick_stream_stalta(
    stream: Stream,
    sta_sec: float = 0.3,
    lta_sec: float = 3.0,
    threshold_on: float = 3.2,
    threshold_off: float = 1.2
) -> List[Dict[str, Any]]:
    """
    Classical P and S picks, one of each per station.

    Uses the STA/LTA + AIC picker of the Earthquake Location module
    (:func:`modules.location.autopick.pick_stream`):

    * P: STA/LTA detection on the vertical component, onset refined by AIC
      after a causal band-pass, and the first-motion polarity.
    * S: AIC change point of the two horizontal components between P and the
      largest horizontal amplitude.
    * S picks inconsistent with the Wadati line of the event are removed.

    ``sta_sec``, ``lta_sec``, ``threshold_on`` and ``threshold_off`` are
    accepted for compatibility; the picker uses its own calibrated settings.
    """
    from modules.location import autopick

    picks = autopick.pick_stream(stream)
    picks, _report = autopick.screen_with_wadati(picks)

    new_picks: List[Dict[str, Any]] = []
    for p in picks:
        if not p.is_usable():
            continue
        phase = "P" if p.phase_type == "P" else "S"
        tr = next((t for t in stream if t.id == p.trace_id), None)
        if tr is None:
            tr = next((t for t in stream if t.stats.station == p.station), None)
        if tr is None:
            continue
        rel_s = float(p.time - tr.stats.starttime)
        new_picks.append({
            "network": tr.stats.network,
            "station": tr.stats.station,
            "location": tr.stats.location,
            "channel": tr.stats.channel,
            "trace_id": tr.id,
            "phase": phase,
            "rel_time_s": round(rel_s, 4),
            "time": p.time,
            "time_str": p.time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "weight": int(p.weight_code),
            "uncertainty_s": float(p.uncertainty_s),
            # first motion is read for P only; S carries no polarity
            "polarity": (p.polarity or "?") if phase == "P" else "?",
            "header_key": "a" if phase == "P" else "t0",
            "model": "STA/LTA + AIC",
        })
    return new_picks

def run_ai_phase_picker(
    stream: Stream,
    model_name: str = "phasenet",
    threshold: float = 0.35,
    sta_sec: float = 0.3,
    lta_sec: float = 3.0
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Run automated AI / ML phase picking on an ObsPy Stream.
    Supports:
      - 'phasenet' (Deep Learning PhaseNet)
      - 'eqtransformer' (Attention Deep Learning EQTransformer)
      - 'gpd' (Generalized Phase Detector)
      - 'ensemble' (PhaseNet + EQTransformer multi-model ensemble)
      - 'stalta' (STA/LTA Energy Picker)

    Returns:
      (picks_list, engine_used_message)
    """
    engine_used = model_name
    picks = []
    
    if model_name.lower() == "stalta":
        picks = auto_pick_stream_stalta(stream, sta_sec=sta_sec, lta_sec=lta_sec)
        return picks, "STA/LTA + AIC (classical)"

    # SeisBench deep-learning pickers (no invented picks: an unavailable model
    # reports why, and the STA/LTA fallback below is labelled as such)
    ml_note = ""
    try:
        from modules.ml.phase_picker.model import PhasePicker, pick_phases_ensemble

        raw_picks = []
        if model_name.lower() == "ensemble":
            raw_picks = pick_phases_ensemble(stream, models=["phasenet", "eqtransformer"],
                                             threshold=threshold)
            engine_used = "PhaseNet + EQTransformer ensemble"
        else:
            picker = PhasePicker(model_name=model_name.lower())
            if picker.is_available():
                raw_picks = picker.pick_phases(stream, threshold=threshold)
                engine_used = f"Deep learning {model_name} (SeisBench)"
            else:
                ml_note = picker.error

        # one P and one S per station (the most confident; S after P), so a
        # later false pick cannot overwrite the real arrival in the header
        from modules.ml.phase_picker.model import select_event_picks, event_window_s
        _coords = []
        for _tr in stream:
            _sac = getattr(_tr.stats, 'sac', None)
            if _sac is not None and _sac.get('stla') is not None and _sac.get('stlo') is not None \
                    and abs(float(_sac.get('stla'))) <= 90:
                _coords.append((float(_sac.get('stla')), float(_sac.get('stlo'))))
        raw_picks = select_event_picks(
            raw_picks, station=lambda q: (q.get('network', ''), q.get('station', '')),
            phase=lambda q: q.get('phase', 'P'), time=lambda q: q.get('time'),
            confidence=lambda q: float(q.get('confidence', 0.0)),
            window_s=event_window_s(_coords))

        for rp in raw_picks:
            sta = rp.get('station', '')
            ph = rp.get('phase', 'P').upper()
            conf = float(rp.get('confidence', 0.0))

            # Matching trace: same station (and network when known); P goes on
            # the vertical, S on a horizontal.
            net_req = rp.get('network', '')
            cands = [tr for tr in stream
                     if tr.stats.station == sta
                     and (not net_req or tr.stats.network == net_req)]
            pref = ('Z',) if ph.startswith('P') else ('N', 'E', '1', '2')
            matched_tr = next((tr for tr in cands if tr.stats.channel[-1:] in pref),
                              cands[0] if cands else None)
            if matched_tr is None:
                # no time base for this pick: drop it
                continue

            t0 = matched_tr.stats.starttime
            if isinstance(rp.get('time'), UTCDateTime):
                abs_t = rp.get('time')
            else:
                abs_t = t0 + float(rp.get('time', 0.0))
            rel_t = float(abs_t - t0)

            h_key = 'a' if ph.startswith('P') else ('t0' if ph.startswith('S') else 't1')
            wt = 0 if conf > 0.8 else (1 if conf > 0.6 else (2 if conf > 0.4 else 3))
            picks.append({
                "network": matched_tr.stats.network,
                "station": sta,
                "location": matched_tr.stats.location,
                "channel": matched_tr.stats.channel,
                "trace_id": matched_tr.id,
                "phase": ph,
                "rel_time_s": round(rel_t, 4),
                "time": abs_t,
                "time_str": abs_t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "confidence": round(conf, 3),
                "uncertainty_s": float(rp.get('uncertainty_s', float('nan'))),
                "weight": wt,
                # ML pickers do not determine first motion; a default "+" would
                # bias every focal mechanism built from these picks
                "polarity": rp.get('polarity', '?'),
                "header_key": h_key,
                "model": engine_used,
            })
    except Exception as e:                                   # noqa: BLE001
        picks = []
        ml_note = f"{type(e).__name__}: {e}"

    # If the ML model returned nothing (or is unavailable), fall back to STA/LTA
    # and say so
    if not picks:
        picks = auto_pick_stream_stalta(stream, sta_sec=sta_sec, lta_sec=lta_sec)
        engine_used = (f"STA/LTA fallback — ML '{model_name}' gave no picks"
                       + (f" ({ml_note})" if ml_note else ""))

    return picks, engine_used


