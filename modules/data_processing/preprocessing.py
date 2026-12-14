"""
Waveform Preprocessing & Signal Conditioning Module
Provides filtering, detrending, tapering, instrument response deconvolution,
component rotation, integration/differentiation, and spectral analysis.
"""
from typing import Optional, Union, Tuple, Dict, Any, List
import numpy as np
from scipy import signal
import obspy
from obspy import Stream, Trace, Inventory, UTCDateTime

def preprocess_stream(
    stream: Union[Stream, Trace],
    detrend: bool = True,
    taper: bool = True,
    filter_type: Optional[str] = None,
    freq_min: Optional[float] = None,
    freq_max: Optional[float] = None,
    taper_type: str = "hann",
    taper_max_percentage: float = 0.05,
    sampling_rate: Optional[float] = None,
    corners: int = 4,
    zerophase: bool = True
) -> Union[Stream, Trace]:
    """
    Apply standard seismic preprocessing steps to an ObsPy Stream or Trace.
    """
    st = stream.copy()
    
    # 1. Resample if requested
    if sampling_rate is not None and sampling_rate > 0:
        st.resample(sampling_rate=float(sampling_rate))
        
    # 2. Detrend (demean and linear)
    if detrend:
        st.detrend(type="demean")
        st.detrend(type="linear")
        
    # 3. Taper
    if taper:
        st.taper(max_percentage=float(taper_max_percentage), type=taper_type)
        
    # 4. Filter
    if filter_type:
        ft = str(filter_type).strip().lower()
        if ft == "bandpass":
            if freq_min is not None and freq_max is not None and freq_min > 0 and freq_max > freq_min:
                st.filter(
                    type="bandpass",
                    freqmin=float(freq_min),
                    freqmax=float(freq_max),
                    corners=corners,
                    zerophase=zerophase
                )
        elif ft == "lowpass":
            if freq_max is not None and freq_max > 0:
                st.filter(
                    type="lowpass",
                    freq=float(freq_max),
                    corners=corners,
                    zerophase=zerophase
                )
        elif ft == "highpass":
            if freq_min is not None and freq_min > 0:
                st.filter(
                    type="highpass",
                    freq=float(freq_min),
                    corners=corners,
                    zerophase=zerophase
                )
        elif ft == "bandstop":
            if freq_min is not None and freq_max is not None and freq_min > 0 and freq_max > freq_min:
                st.filter(
                    type="bandstop",
                    freqmin=float(freq_min),
                    freqmax=float(freq_max),
                    corners=corners,
                    zerophase=zerophase
                )
                
    return st

def remove_response(
    stream: Union[Stream, Trace],
    inventory: Inventory,
    output: str = "VEL",
    pre_filt: Optional[Tuple[float, float, float, float]] = None,
    water_level: float = 60.0,
    zero_mean: bool = True,
    taper: bool = True
) -> Union[Stream, Trace]:
    """
    Remove instrument response from waveform data using station metadata.
    Output units: 'DISP' (displacement in m), 'VEL' (velocity in m/s), 'ACC' (acceleration in m/s^2).
    """
    st = stream.copy()
    st.remove_response(
        inventory=inventory,
        output=output,
        pre_filt=pre_filt,
        water_level=water_level,
        zero_mean=zero_mean,
        taper=taper
    )
    set_sac_units(st, {"DISP": "displacement", "VEL": "velocity",
                       "ACC": "acceleration"}.get(str(output).upper()))
    return st


#: SAC IDEP codes as ObsPy stores them (6 idisp, 7 ivel, 8 iacc).
_IDEP_CODE = {"displacement": 6, "velocity": 7, "acceleration": 8}
_ORDER = ("displacement", "velocity", "acceleration")


def set_sac_units(stream, units):
    """Record the physical units in the SAC IDEP header of every trace, so
    that the units survive writing the traces to SAC files and reading them
    back (ObsPy's processing history does not).  The other modules read IDEP
    to decide whether the instrument response has already been removed."""
    code = _IDEP_CODE.get(units)
    if code is None:
        return stream
    traces = [stream] if isinstance(stream, Trace) else list(stream)
    for tr in traces:
        try:
            if not hasattr(tr.stats, "sac") or tr.stats.sac is None:
                from obspy.core.util import AttribDict
                tr.stats.sac = AttribDict()
            tr.stats.sac["idep"] = code
        except Exception:                                       # noqa: BLE001
            pass
    return stream


def _sac_units(stream):
    """Units recorded in IDEP when all traces agree, else None."""
    names = {v: k for k, v in _IDEP_CODE.items()}
    traces = [stream] if isinstance(stream, Trace) else list(stream)
    seen = set()
    for tr in traces:
        sac = getattr(tr.stats, "sac", None)
        v = None if sac is None else sac.get("idep")
        seen.add(names.get(v))
    return seen.pop() if len(seen) == 1 else None

def rotate_stream_to_rt(
    stream: Stream,
    back_azimuth: float
) -> Stream:
    """
    Rotate horizontal components (N, E or 1, 2) to Radial and Transverse (R, T).
    """
    st = stream.copy()
    st.rotate(method="NE->RT", back_azimuth=float(back_azimuth))
    return st

def integrate_or_differentiate(
    stream: Union[Stream, Trace],
    operation: str = "integrate"
) -> Union[Stream, Trace]:
    """
    Integrate (e.g. Acc -> Vel, Vel -> Disp) or differentiate (e.g. Disp -> Vel, Vel -> Acc).
    """
    st = stream.copy()
    before = _sac_units(st)
    if operation.lower() == "integrate":
        st.integrate(method="cumtrapz")
        step = -1
    elif operation.lower() == "differentiate":
        st.differentiate(method="gradient")
        step = 1
    else:
        return st
    if before in _ORDER and 0 <= _ORDER.index(before) + step < len(_ORDER):
        set_sac_units(st, _ORDER[_ORDER.index(before) + step])
    return st

def compute_psd(
    trace: Trace,
    nperseg: int = 1024,
    scaling: str = 'density'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Power Spectral Density (PSD) of a seismic trace using Welch's method.
    Returns (frequencies, psd_values).
    """
    data = trace.data.astype(np.float64)
    fs = float(trace.stats.sampling_rate)
    
    if len(data) < nperseg:
        nperseg = max(64, len(data) // 2)
        
    freqs, psd = signal.welch(
        data,
        fs=fs,
        nperseg=nperseg,
        scaling=scaling
    )
    return freqs, psd

def compute_fft_spectrum(
    trace: Trace
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Amplitude Spectrum via Fast Fourier Transform (FFT).
    Returns (frequencies, amplitude_spectrum).
    """
    data = trace.data.astype(np.float64)
    n = len(data)
    dt = float(trace.stats.delta)
    
    fft_vals = np.fft.rfft(data)
    freqs = np.fft.rfftfreq(n, d=dt)
    amps = np.abs(fft_vals) * dt
    return freqs, amps

def merge_and_clean_gaps(
    stream: Stream,
    method: int = 1,
    fill_value: Optional[Union[float, str]] = None,
    max_gap_s: float = 60.0,
) -> Stream:
    """
    Merge traces of identical station/channel IDs, handling gaps and overlaps safely.
    Gaps larger than max_gap_s are kept as separate traces to prevent memory exhaustion (OOM).
    """
    if stream is None or len(stream) <= 1:
        return stream
    st = stream.copy()
    try:
        st.merge(method=-1)
    except Exception:
        pass
    if len(st) <= 1:
        return st

    by_id: Dict[str, List[Any]] = {}
    for tr in st:
        by_id.setdefault(tr.id, []).append(tr)

    merged_stream = Stream()
    for tid, traces in by_id.items():
        if len(traces) == 1:
            merged_stream.append(traces[0])
            continue
        traces.sort(key=lambda t: t.stats.starttime)
        clusters = [[traces[0]]]
        for tr in traces[1:]:
            prev = clusters[-1][-1]
            same_sr = abs(tr.stats.sampling_rate - prev.stats.sampling_rate) < 1e-4
            gap = float(tr.stats.starttime - prev.stats.endtime)
            if same_sr and gap <= max_gap_s:
                clusters[-1].append(tr)
            else:
                clusters.append([tr])

        for cluster in clusters:
            if len(cluster) == 1:
                merged_stream.append(cluster[0])
            else:
                sub_st = Stream(cluster)
                try:
                    if fill_value == "interpolate":
                        sub_st.merge(method=method, fill_value="interpolate")
                    elif fill_value is not None:
                        try:
                            sub_st.merge(method=method, fill_value=float(fill_value))
                        except Exception:
                            sub_st.merge(method=method, fill_value=fill_value)
                    else:
                        sub_st.merge(method=method)
                    for tr in sub_st:
                        merged_stream.append(tr)
                except Exception:
                    for tr in cluster:
                        merged_stream.append(tr)
    return merged_stream
