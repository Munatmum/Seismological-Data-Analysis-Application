"""
Streamlit-optimized plotting utilities
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from obspy import Stream, UTCDateTime
from typing import List, Dict, Optional, Tuple


def decimate_minmax(t: np.ndarray, y: np.ndarray, max_points: int = 4000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reduce a trace for display while preserving its peak-to-peak envelope and onsets.
    Prevents strobe aliasing, artificial wig-wag sinewave distortions, and skipped first breaks.
    """
    n = t.size
    if n <= max_points or max_points < 4:
        return t, y
    n_blocks = max(2, max_points // 2)
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    out_t = np.empty(2 * n_blocks, dtype=float)
    out_y = np.empty(2 * n_blocks, dtype=float)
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


def plot_waveforms_plotly(
    stream: Stream,
    picks: Optional[List[Dict]] = None,
    title: Optional[str] = None,
    height_per_trace: int = 150,
    page: int = 1,
    traces_per_page: int = 9,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    filter_display: Optional[str] = None,
    freqmin: float = 1.0,
    freqmax: float = 20.0,
    detrend: bool = False
) -> go.Figure:
    """
    Plot waveforms with optional phase picks using Plotly.
    
    Args:
        stream: ObsPy Stream
        picks: Optional list of picks with 'station', 'channel', 'phase', 'time', 'confidence'
        title: Plot title
        height_per_trace: Height in pixels per trace
        page: Current page number (1-based)
        traces_per_page: Number of traces to show per page
        start_time: Start time in seconds relative to trace start
        end_time: End time in seconds relative to trace start
        filter_display: Optional display filter ('bandpass', 'highpass', or None)
        freqmin: Lower corner frequency in Hz (default 1.0)
        freqmax: Upper corner frequency in Hz (default 20.0)
        detrend: Whether to demean and linearly detrend before plotting
        
    Returns:
        Plotly Figure
    """
    if len(stream) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No waveforms to display", showarrow=False)
        return fig

    # Pagination logic
    start_idx = (page - 1) * traces_per_page
    end_idx = min(start_idx + traces_per_page, len(stream))
    
    if start_idx >= len(stream):
        start_idx = 0
        end_idx = min(traces_per_page, len(stream))
        
    visible_stream = stream[start_idx:end_idx]
    n_traces = len(visible_stream)
    
    if n_traces == 0:
        fig = go.Figure()
        fig.add_annotation(text="No traces on this page", showarrow=False)
        return fig
    
    fig = make_subplots(
        rows=n_traces, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.015 if n_traces > 1 else 0.0,
        subplot_titles=None  # We use inside badges (Figure 2/3 style)
    )
    
    # Scientific dark trace color with high contrast
    trace_color = '#111827'

    # One clock for all panels: x = seconds after the earliest start among the visible
    # traces, so components (and stations) that start at different times line up.
    # Traces more than an hour apart (unrelated records) keep their own start as zero.
    starts = [tr.stats.starttime for tr in visible_stream]
    ref_t = min(starts) if starts else None
    common_clock = bool(starts) and (max(starts) - min(starts)) < 3600.0
    
    for i, tr in enumerate(visible_stream):
        # Time slicing using ObsPy trim (on a copy to avoid modifying original)
        tr_plot = tr.copy()

        # Display-only preprocessing (detrend & zero-phase bandpass)
        if detrend:
            try:
                tr_plot.detrend("demean")
                tr_plot.detrend("linear")
            except Exception:
                pass

        if filter_display == "bandpass":
            try:
                tr_plot.taper(max_percentage=0.02, type="cosine")
                nyq = 0.5 * tr_plot.stats.sampling_rate
                fmax = min(freqmax, 0.95 * nyq)
                if freqmin < fmax:
                    tr_plot.filter("bandpass", freqmin=freqmin, freqmax=fmax, corners=4, zerophase=True)
            except Exception:
                pass
        elif filter_display == "highpass":
            try:
                tr_plot.taper(max_percentage=0.02, type="cosine")
                tr_plot.filter("highpass", freq=freqmin, corners=4, zerophase=True)
            except Exception:
                pass
        
        # Calculate relative start/end if provided
        t0 = tr.stats.starttime
        shift = float(t0 - ref_t) if common_clock else 0.0   # this trace's start on the common clock
        clock0 = ref_t if common_clock else t0

        if start_time is not None and end_time is not None:
            t_start = clock0 + start_time
            t_end = clock0 + end_time
            tr_plot.trim(t_start, t_end)

        cut0 = start_time if (start_time is not None and end_time is not None) else 0.0
        times = tr_plot.times() + float(tr_plot.stats.starttime - (clock0 + cut0))
        data = np.asarray(tr_plot.data, dtype=float)
        station = tr_plot.stats.station
        channel = tr_plot.stats.channel
        network = tr_plot.stats.network or ""
        location = tr_plot.stats.location or "--"
        
        # Envelope-preserving decimation to eliminate aliasing and wig-wag distortions
        times, data = decimate_minmax(times, data, max_points=4000)
        
        n_pts_dec = len(times)
        customdata = np.stack((
            np.full(n_pts_dec, station),
            np.full(n_pts_dec, channel),
            np.full(n_pts_dec, network),
            np.full(n_pts_dec, location),
            np.full(n_pts_dec, str(t0.isoformat())),
            np.full(n_pts_dec, str(start_idx + i)),
            np.full(n_pts_dec, tr_plot.id),
            np.full(n_pts_dec, f"{shift:.6f}")
        ), axis=-1)

        # Plot waveform using Scattergl
        fig.add_trace(
            go.Scattergl(
                x=times,
                y=data,
                mode='lines+markers', 
                marker=dict(size=4, opacity=0), # Invisible markers for click hit-testing
                name=f'{station}.{channel}',
                customdata=customdata,
                line=dict(color=trace_color, width=1.0),
                showlegend=False,
                hovertemplate='<b>%{customdata[0]}.%{customdata[1]}</b><br>Time: %{x:.3f} s<br>Amp: %{y:.2e}<extra></extra>'
            ),
            row=i+1, col=1
        )

        # Station & Channel Identification Badge (Figure 2 / ObsPy scientific standard)
        tag_text = f"<b>{network}.{station}.{location}.{channel}</b>" if network else f"<b>{station}.{channel}</b>"
        fig.add_annotation(
            xref=f"x{i+1 if i > 0 else ''} domain",
            yref=f"y{i+1 if i > 0 else ''} domain",
            x=0.012,
            y=0.90,
            text=tag_text,
            showarrow=False,
            font=dict(size=9.5, color="#111827", family="monospace, sans-serif"),
            bgcolor="rgba(255, 255, 255, 0.88)",
            bordercolor="#4B5563",
            borderwidth=1,
            borderpad=2.5,
            align="left"
        )
        
        # Add picks for this specific trace
        if picks:
            trace_picks = []
            for p in picks:
                # 1. Station code must match
                if p.get('station') != station:
                    continue
                # 2. Channel code must match if specified in pick
                p_chan = p.get('channel')
                if p_chan and p_chan != channel:
                    continue

                # 3. Check specific trace starttime or time window
                p_st = p.get('trace_starttime')
                if p_st:
                    if p_st != str(t0.isoformat()) and p_st != str(t0):
                        continue
                elif 'time' in p and p['time']:
                    try:
                        p_utc = UTCDateTime(p['time'])
                        # Verify pick falls within this trace duration (with 1s tolerance)
                        if not ((tr.stats.starttime - 1.0) <= p_utc <= (tr.stats.endtime + 1.0)):
                            continue
                    except Exception:
                        pass

                trace_picks.append(p)

            for pick in trace_picks:
                phase = str(pick.get('phase', 'P')).strip().upper()
                raw_time = pick.get('time', 0)
                
                # Compute display time in seconds from trace start
                if 'rel_time_s' in pick and pick['rel_time_s'] is not None:
                    pt_val = float(pick['rel_time_s'])
                elif hasattr(raw_time, 'timestamp') or hasattr(raw_time, 'year'):  # UTCDateTime or datetime
                    pt_val = float(raw_time - t0)
                else:
                    try:
                        pt_val = float(raw_time)
                    except Exception:
                        pt_val = 0.0
                
                pt_val += shift                      # onto the common clock
                # Check if pick is within cut view
                if start_time is not None and end_time is not None:
                    if not (start_time <= pt_val <= end_time):
                        continue
                    display_time = pt_val - start_time
                else:
                    display_time = pt_val

                # Phase color map
                if phase in ['P', 'PG', 'PN', 'P1', 'IP0', 'EP0']:
                    color = '#DC2626'  # Red
                elif phase in ['S', 'SG', 'SN', 'S1', 'IS0', 'ES0']:
                    color = '#2563EB'  # Blue
                elif phase in ['F', 'FINIS', 'CODA', 'END']:
                    color = '#16A34A'  # Green
                elif phase == 'T1':
                    color = '#9333EA'  # Purple
                elif phase == 'T2':
                    color = '#EA580C'  # Orange
                else:
                    color = '#D97706'  # Amber
                
                pol = pick.get('polarity', '')
                ann_txt = f"{phase}({pol})" if pol and pol != '?' else f"{phase}"

                # Vertical pick line constrained strictly to this subplot row
                fig.add_shape(
                    type="line",
                    xref=f"x{i+1 if i > 0 else ''}",
                    yref=f"y{i+1 if i > 0 else ''} domain",
                    x0=display_time,
                    x1=display_time,
                    y0=0.0,
                    y1=1.0,
                    line=dict(
                        color=color,
                        width=1.2,
                        dash="dash"
                    ),
                    opacity=0.75
                )

                # Pick annotation constrained strictly to this subplot row
                fig.add_annotation(
                    xref=f"x{i+1 if i > 0 else ''}",
                    yref=f"y{i+1 if i > 0 else ''} domain",
                    x=display_time,
                    y=0.98,
                    text=f"<b>{ann_txt}</b>",
                    showarrow=False,
                    xanchor="left",
                    yanchor="top",
                    font=dict(color=color, size=9.5, family="sans-serif"),
                    bgcolor="rgba(255, 255, 255, 0.75)",
                    bordercolor=color,
                    borderwidth=0.5,
                    borderpad=1.5
                )
      
        # Scientific sub-panel frame styling (Figures 2 & 3)
        fig.update_xaxes(
            showline=True,
            linewidth=1.0,
            linecolor="#374151",
            mirror=True,
            showgrid=True,
            gridcolor="#F3F4F6",
            gridwidth=0.8,
            ticks="inside",
            ticklen=3.5,
            tickcolor="#374151",
            zeroline=False,
            row=i+1, col=1
        )
        fig.update_yaxes(
            showline=True,
            linewidth=1.0,
            linecolor="#374151",
            mirror=True,
            showgrid=True,
            gridcolor="#F3F4F6",
            gridwidth=0.8,
            ticks="inside",
            ticklen=3.5,
            tickcolor="#374151",
            zeroline=True,
            zerolinecolor="rgba(156, 163, 175, 0.4)",
            zerolinewidth=0.8,
            exponentformat="SI",
            row=i+1, col=1
        )
    
    # Bottom x-axis label (Figure 3 style)
    fig.update_xaxes(
        title_text="<b>time [s]</b>",
        title_font=dict(size=11, color="#111827", family="sans-serif"),
        row=n_traces, col=1
    )
    
    # Update layout properties
    total_height = max(240, height_per_trace * n_traces)
    fig.update_layout(
        title=None,
        height=total_height,
        hovermode='closest',
        dragmode='zoom',
        hoverlabel=dict(
            bgcolor="rgba(255, 255, 255, 0.9)",
            font_size=11,
            font_family="sans-serif"
        ),
        template='plotly_white',
        uirevision='ppk_persistent_viewport',  # Preserves user's zoom/pan state across multiple picks
        margin=dict(l=45, r=15, t=15, b=35),
        showlegend=False
    )
    
    return fig


def plot_station_map_plotly(
    stations: List[Dict],
    event_location: Optional[Dict] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Plot station map with event location using Plotly.
    
    Args:
        stations: List of station dicts with 'lat', 'lon', optionally 'code'
        event_location: Optional dict with 'latitude', 'longitude', 'depth'
        title: Plot title
        
    Returns:
        Plotly Figure
    """
    fig = go.Figure()
    
    # Extract coordinates
    station_lats = [s['lat'] for s in stations]
    station_lons = [s['lon'] for s in stations]
    station_codes = [s.get('code', f"STA{i}") for i, s in enumerate(stations)]
    
    # Plot stations
    fig.add_trace(go.Scatter(
        x=station_lons,
        y=station_lats,
        mode='markers+text',
        marker=dict(
            size=12,
            color='red',
            symbol='triangle-up'
        ),
        text=station_codes,
        textposition="top center",
        name='Stations',
        hovertemplate='<b>%{text}</b><br>Lat: %{y:.4f}°<br>Lon: %{x:.4f}°<extra></extra>'
    ))
    
    # Plot event location if provided
    if event_location:
        fig.add_trace(go.Scatter(
            x=[event_location['longitude']],
            y=[event_location['latitude']],
            mode='markers',
            marker=dict(
                size=20,
                color='yellow',
                symbol='star',
                line=dict(color='black', width=2)
            ),
            name='Event',
            hovertemplate=f"<b>Event</b><br>Lat: {event_location['latitude']:.4f}°<br>Lon: {event_location['longitude']:.4f}°<br>Depth: {event_location.get('depth', 'N/A')} km<extra></extra>"
        ))
        
        # Add uncertainty ellipse if available
        if 'uncertainty' in event_location and event_location['uncertainty']:
            unc = event_location['uncertainty']
            if 'latitude' in unc and 'longitude' in unc:
                # Simple circular uncertainty
                fig.add_shape(
                    type="circle",
                    xref="x", yref="y",
                    x0=event_location['longitude'] - unc['longitude']/111.0,
                    y0=event_location['latitude'] - unc['latitude']/111.0,
                    x1=event_location['longitude'] + unc['longitude']/111.0,
                    y1=event_location['latitude'] + unc['latitude']/111.0,
                    line_color="yellow",
                    fillcolor="yellow",
                    opacity=0.2
                )
    
    fig.update_layout(
        title=title or "Station Map",
        xaxis_title="Longitude (°)",
        yaxis_title="Latitude (°)",
        template='plotly_white',
        height=500,
        showlegend=True
    )
    
    # Set equal aspect ratio
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    
    return fig


def plot_location_uncertainty_plotly(
    location_result: Dict,
    stations: List[Dict]
) -> go.Figure:
    """
    Plot location result with uncertainty using Plotly.
    
    Args:
        location_result: Dict with location and uncertainty
        stations: List of station dicts
        
    Returns:
        Plotly Figure with subplots
    """
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Map View", "Depth View"),
        specs=[[{"type": "scatter"}, {"type": "scatter"}]]
    )
    
    # Map view
    station_lons = [s['lon'] for s in stations]
    station_lats = [s['lat'] for s in stations]
    
    fig.add_trace(
        go.Scatter(
            x=station_lons,
            y=station_lats,
            mode='markers+text',
            marker=dict(size=10, color='red', symbol='triangle-up'),
            text=[s.get('code', f"STA{i}") for i, s in enumerate(stations)],
            textposition="top center",
            name='Stations',
            showlegend=False
        ),
        row=1, col=1
    )
    
    lat = location_result['latitude']
    lon = location_result['longitude']
    
    fig.add_trace(
        go.Scatter(
            x=[lon],
            y=[lat],
            mode='markers',
            marker=dict(size=20, color='yellow', symbol='star', line=dict(color='black', width=2)),
            name='Event',
            showlegend=False
        ),
        row=1, col=1
    )
    
    # Depth view
    fig.add_trace(
        go.Scatter(
            x=[s['lat'] for s in stations],
            y=[s.get('elev', 0) for s in stations],
            mode='markers',
            marker=dict(size=10, color='red', symbol='triangle-up'),
            name='Stations',
            showlegend=False
        ),
        row=1, col=2
    )
    
    depth = location_result['depth']
    fig.add_trace(
        go.Scatter(
            x=[lat],
            y=[depth],
            mode='markers',
            marker=dict(size=20, color='yellow', symbol='star', line=dict(color='black', width=2)),
            name='Event',
            showlegend=False
        ),
        row=1, col=2
    )
    
    # Add uncertainty error bars
    if 'uncertainty' in location_result and location_result['uncertainty']:
        unc = location_result['uncertainty']
        if 'depth' in unc:
            fig.add_trace(
                go.Scatter(
                    x=[lat],
                    y=[depth - unc['depth'], depth + unc['depth']],
                    mode='lines',
                    line=dict(color='yellow', width=2, dash='dash'),
                    showlegend=False
                ),
                row=1, col=2
            )
    
    fig.update_xaxes(title_text="Longitude (°)", row=1, col=1)
    fig.update_yaxes(title_text="Latitude (°)", row=1, col=1)
    fig.update_xaxes(title_text="Latitude (°)", row=1, col=2)
    fig.update_yaxes(title_text="Depth (km)", row=1, col=2)
    
    fig.update_layout(
        title="Location Results",
        height=400,
        template='plotly_white'
    )
    
    # Invert depth axis
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    
    return fig


def plot_spectrum_plotly(
    frequencies: np.ndarray,
    amplitudes: np.ndarray,
    fit_result: Optional[Dict] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Plot spectrum with optional Brune model fit.
    
    Args:
        frequencies: Frequency array
        amplitudes: Amplitude array
        fit_result: Optional fit result
        title: Plot title
        
    Returns:
        Plotly Figure
    """
    fig = go.Figure()
    
    # Plot observed spectrum
    fig.add_trace(go.Scatter(
        x=frequencies,
        y=amplitudes,
        mode='lines',
        name='Observed',
        line=dict(color='blue', width=2)
    ))
    
    # Plot fit if provided
    if fit_result:
        try:
            from modules.source_params.spectral import brune_spectrum
            omega0 = fit_result.get('omega0', {}).get('val', 1.0)
            fc = fit_result.get('fc', {}).get('val', 10.0)
            fit_amp = brune_spectrum(frequencies, omega0, fc)
        except:
            fit_amp = None
        
        if fit_amp is not None:
            fig.add_trace(go.Scatter(
                x=frequencies,
                y=fit_amp,
                mode='lines',
                name='Brune Fit',
                line=dict(color='red', width=2, dash='dash')
            ))
    
    fig.update_layout(
        title=title or 'Source Spectrum',
        xaxis_title='Frequency (Hz)',
        yaxis_title='Amplitude',
        xaxis_type='log',
        yaxis_type='log',
        template='plotly_white',
        height=500
    )
    
    return fig

