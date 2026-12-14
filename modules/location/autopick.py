"""
================================================================================
 autopick.py  --  Automatic P and S arrivals, with first motions
================================================================================

An automatic picker for batch processing of event directories.

The chain for each station is the standard one and each link is there for a
reason:

1. **Detection** -- a recursive STA/LTA on the band where local earthquake P
   energy actually lives.  Detection only has to land *near* the arrival; it
   sets the window for the next step and nothing more.
2. **Refinement** -- Maeda's (2010) AIC picker inside that window.  The AIC
   minimum is the sample that best divides the window into two sequences of
   different variance, which is what an onset *is*.  This is where the
   accuracy comes from; the STA/LTA trigger on its own is routinely a few
   tenths of a second late because it fires once energy has accumulated.
3. **S on the horizontals** -- the same treatment applied to the combined
   horizontal energy after P, because S is a horizontally polarised arrival
   and looking for it on the vertical is the commonest way to pick a P coda
   maximum and call it S.
4. **First motion** -- measured on a *causally* filtered vertical.  This
   matters more than it looks: a zero-phase filter is acausal and spreads
   energy backwards in time, so the first half cycle of a sharp arrival can
   acquire a precursory swing of the opposite sign.  A polarity read off a
   zero-phase filtered trace is therefore sometimes exactly wrong, and a
   focal mechanism built on such readings is wrong with it.

Everything returns :class:`~modules.location.datamodel.Pick` objects marked
``automatic``, with uncertainties that reflect how well constrained each onset
actually was, so nothing here can masquerade as an analyst's reading.

Scripted use::

    from modules.location.autopick import pick_stream, screen_with_wadati
    picks = pick_stream(stream)
    picks, report = screen_with_wadati(picks)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .datamodel import Origin, Pick, sigma_from_weight
from .geodesy import geodetic_distance_az

__all__ = [
    "aic_onset",
    "two_pass_pick",
    "predict_times",
    "associate_p_picks",
    "measure_snr",
    "measure_polarity",
    "pick_p",
    "pick_s",
    "pick_stream",
    "screen_with_wadati",
    "wadati_fit",
    "wadati_residual",
]

# --------------------------------------------------------------------------
#  Numerical pieces
# --------------------------------------------------------------------------
def aic_onset(data: np.ndarray, dt: float = 1.0) -> Tuple[int, float]:
    """Maeda's AIC onset within ``data``: the index that best splits it in two.

    ``AIC(k) = k log var(x[:k]) + (n-k-1) log var(x[k+1:])``, minimised over k.
    No model of the waveform is assumed -- only that the arrival separates a
    quieter sequence from a louder one, which is the one thing every first
    arrival has in common.

    Returns the index of the minimum and a *sharpness* in [0, 1]: how deep the
    minimum is relative to the spread of the curve.  A shallow minimum means
    the window contains no clear transition, and the caller should widen the
    uncertainty or reject the pick rather than trust the index.
    """
    x = np.asarray(data, dtype=float)
    n = x.size
    if n < 8:
        return 0, 0.0
    x = x - x.mean()

    # Running variances from both ends, in O(n): var = E[x^2] - E[x]^2.
    c1 = np.cumsum(x)
    c2 = np.cumsum(x * x)
    k = np.arange(1, n)
    mean_f = c1[:-1] / k
    var_f = np.maximum(c2[:-1] / k - mean_f ** 2, 0.0)

    tot1, tot2 = c1[-1], c2[-1]
    m = n - k
    mean_b = (tot1 - c1[:-1]) / m
    var_b = np.maximum((tot2 - c2[:-1]) / m - mean_b ** 2, 0.0)

    tiny = max(float(np.var(x)) * 1e-12, 1e-300)
    aic = k * np.log(var_f + tiny) + (m - 1) * np.log(var_b + tiny)

    # The first and last few samples are meaningless -- a one-sample "sequence"
    # has zero variance and drives the AIC to -inf.
    edge = max(3, n // 50)
    aic[:edge] = np.inf
    aic[-edge:] = np.inf
    if not np.any(np.isfinite(aic)):
        return 0, 0.0

    i = int(np.nanargmin(aic))
    finite = aic[np.isfinite(aic)]
    spread = float(np.percentile(finite, 90) - np.min(finite))
    depth = float(np.percentile(finite, 90) - aic[i])
    sharpness = float(np.clip(depth / spread, 0.0, 1.0)) if spread > 0 else 0.0
    return i + 1, sharpness


def measure_snr(data: np.ndarray, i_pick: int, dt: float,
                noise_s: float = 3.0, signal_s: float = 1.5) -> float:
    """RMS of the window after the onset over the RMS of the window before it."""
    x = np.asarray(data, dtype=float)
    n_noise = max(int(noise_s / dt), 10)
    n_sig = max(int(signal_s / dt), 10)
    a0 = max(0, i_pick - n_noise)
    if i_pick - a0 < 10 or i_pick + n_sig > x.size:
        return float("nan")
    noise = x[a0:i_pick]
    sig = x[i_pick:i_pick + n_sig]
    rn = float(np.sqrt(np.mean(noise ** 2)))
    rs = float(np.sqrt(np.mean(sig ** 2)))
    if not np.isfinite(rn) or rn <= 0:
        return float("nan")
    return rs / rn


def measure_polarity(trace, t_pick, noise_s: float = 2.0,
                     search_s: float = 0.6, min_snr: float = 3.0,
                     highpass_hz: float = 1.0) -> Tuple[str, float]:
    """The first motion on a vertical component: ``'+'`` (up), ``'-'`` or ``'?'``.

    The trace is high-passed **causally** -- a one-pass, not a zero-phase,
    filter.  A zero-phase filter is acausal: it spreads energy backwards across
    the onset and can invert the first half cycle, which is the one thing a
    polarity reading cannot survive.  Only the drift is removed, so the first
    swing is otherwise untouched.

    The reading itself is taken by finding the first sample that genuinely
    clears the pre-arrival noise, then walking *back* to the zero crossing that
    began that excursion.  Taking the sign at the onset sample instead -- which
    is the obvious implementation -- reads the sign of a noise sample, because
    at the onset the signal is by definition still at noise level; the answer
    is then a coin toss dressed up as a measurement.

    A polarity is reported only when the half cycle clears the noise by
    ``min_snr``.  Returns the symbol and the amplitude ratio behind it.
    """
    tr = trace.copy()
    try:
        tr.detrend("demean")
        if highpass_hz and highpass_hz > 0:
            # Causal filter: a zero-phase filter moves energy ahead of the onset.
            tr.filter("highpass", freq=float(highpass_hz), corners=2, zerophase=False)
    except Exception:
        pass

    dt = float(tr.stats.delta)
    i0 = int(round((t_pick - tr.stats.starttime) / dt))
    n_noise = max(int(noise_s / dt), 20)
    n_search = max(int(search_s / dt), 5)
    if i0 - n_noise < 0 or i0 + n_search >= tr.stats.npts:
        return "?", float("nan")

    x = np.asarray(tr.data, dtype=float)
    noise_rms = float(np.sqrt(np.mean(x[i0 - n_noise:i0] ** 2)))
    if not np.isfinite(noise_rms) or noise_rms <= 0:
        return "?", float("nan")

    # A small backward allowance: the AIC onset can sit a sample or two inside
    # the first swing, and starting the search after it would then miss the
    # half cycle that is being measured.
    back = max(int(0.05 / dt), 2)
    a = max(0, i0 - back)
    seg = x[a:i0 + n_search]
    if seg.size < 5:
        return "?", float("nan")

    thresh = min_snr * noise_rms
    # Look for the first real excursion at or after the onset only.  The few
    # samples of backward allowance exist so the walk to the zero crossing can
    # step behind the onset; searching *for the excursion* there as well lets a
    # pre-arrival noise spike be read as the first motion, which is how a
    # polarity comes out confidently reversed.
    offset = i0 - a
    rel = np.nonzero(np.abs(seg[offset:]) >= thresh)[0]
    if rel.size == 0:
        peak = float(np.max(np.abs(seg[offset:]))) if seg.size > offset else 0.0
        return "?", float(peak / noise_rms)
    j = int(rel[0]) + offset

    # Walk back to where this excursion left zero; the sign there is the first
    # motion, and the peak within the half cycle is what justifies it.
    sgn = float(np.sign(seg[j]))
    k = j
    while k > 0 and np.sign(seg[k - 1]) == sgn:
        k -= 1
    m = j
    while m + 1 < seg.size and np.sign(seg[m + 1]) == sgn:
        m += 1
    peak = float(np.max(np.abs(seg[k:m + 1])))
    ratio = peak / noise_rms
    if not np.isfinite(ratio) or ratio < min_snr or sgn == 0:
        return "?", float(ratio)
    return ("+" if sgn > 0 else "-"), float(ratio)


# --------------------------------------------------------------------------
#  Phase picking
# --------------------------------------------------------------------------
def _weight_from(sharpness: float, snr: float, phase: str) -> Tuple[int, float]:
    """A HYPO71-style weight code and an uncertainty, from how clear the onset was.

    The uncertainty an automatic pick is given decides how much the location
    believes it.  Tying it to the measured sharpness and signal-to-noise -- not
    to a constant -- is what lets a clean near-station P outvote a marginal
    long-distance S, which is exactly the behaviour wanted.
    """
    s = 0.0 if not np.isfinite(sharpness) else float(sharpness)
    r = 0.0 if not np.isfinite(snr) else float(snr)
    score = 0.6 * s + 0.4 * float(np.clip(np.log10(max(r, 1.0)) / 1.5, 0, 1))
    if phase == "S":
        score *= 0.8                     # an S onset is never as sharp as a P
    if score > 0.75:
        code = 0
    elif score > 0.55:
        code = 1
    elif score > 0.35:
        code = 2
    else:
        code = 3
    sigma = sigma_from_weight(code)
    if phase == "S":
        sigma = max(sigma * 2.0, 0.15)   # S is intrinsically the poorer reading
    return code, float(sigma)


def pick_p(stream, station: str, t_hint=None, search_half_s: float = 4.0,
           freqmin: float = 2.0, freqmax: float = 20.0,
           sta_s: float = 0.4, lta_s: float = 8.0, on: float = 3.5,
           window_s: float = 3.0, min_snr: float = 3.0,
           min_snr_guided: float = 1.8) -> Optional[Dict[str, Any]]:
    """Detect and refine the P arrival on a station's vertical component.

    ``t_hint`` supplies a P time predicted from a preliminary hypocentre.  It
    matters for the same reason the S hint does: a station whose arrival never
    clears the detector threshold -- a quieter instrument, a nodal direction, a
    noisier site -- contributes nothing at all to a blind pass, and losing one
    station of five costs far more in azimuthal coverage than the slightly
    poorer reading costs in accuracy.  With a hint the search is confined to a
    window where the arrival must be, so a lower threshold is safe there.
    """
    from obspy.signal.trigger import recursive_sta_lta, trigger_onset

    z = stream.select(station=station, component="Z") or \
        stream.select(station=station, component="3")
    if not len(z):
        return None
    raw = z[0]
    tr = raw.copy()
    try:
        tr.detrend("demean")
        tr.taper(0.02, type="hann")
        # Causal filter: a zero-phase filter moves energy ahead of the onset.
        tr.filter("bandpass", freqmin=freqmin, freqmax=min(freqmax, 0.45 / tr.stats.delta),
                  corners=4, zerophase=False)
    except Exception:
        return None

    dt = float(tr.stats.delta)
    x = np.asarray(tr.data, dtype=float)
    i_hint = (int(round((t_hint - tr.stats.starttime) / dt))
              if t_hint is not None else None)
    try:
        cft = recursive_sta_lta(x, int(sta_s / dt), int(lta_s / dt))
        trig = trigger_onset(cft, on, on * 0.4)
    except Exception:
        cft, trig = None, []

    if i_hint is not None:
        lo = max(0, i_hint - int(search_half_s / dt))
        hi = min(x.size, i_hint + int(search_half_s / dt))
        inside = [t for t in trig if lo <= t[0] < hi]
        if inside and cft is not None:
            i_trig = int(max(inside, key=lambda t: float(
                np.max(cft[t[0]:max(t[1], t[0] + 1)])))[0])
        else:
            i_trig = int(np.clip(i_hint, 1, x.size - 2))
    else:
        if not len(trig):
            return None
        # The strongest trigger, not the first: a spike in the pre-event noise
        # would otherwise win simply by arriving earlier.
        best = max(trig, key=lambda t: float(np.max(cft[t[0]:max(t[1], t[0] + 1)])))
        i_trig = int(best[0])

    i_pick, sharp, win_spread = aic_consensus(x, i_trig, dt)
    if i_pick is None:
        return None
    if i_hint is not None and abs(i_pick - i_hint) * dt > search_half_s:
        return None

    snr = measure_snr(x, i_pick, dt)
    floor = min_snr_guided if i_hint is not None else min_snr
    if np.isfinite(snr) and snr < floor:
        return None

    t_pick = tr.stats.starttime + i_pick * dt
    pol, pol_ratio = measure_polarity(raw, t_pick)
    code, sigma = _weight_from(sharp, snr, "P")
    if np.isfinite(win_spread) and win_spread > 0:
        sigma = max(sigma, 0.5 * win_spread)
        if win_spread > 0.3:
            code = min(max(code, 1) + 1, 3)
    return {"time": t_pick, "sharpness": sharp, "snr": snr, "weight_code": code,
            "uncertainty_s": sigma, "polarity": pol, "polarity_snr": pol_ratio,
            "window_spread_s": win_spread, "guided": t_hint is not None,
            "channel": raw.stats.channel, "network": raw.stats.network,
            "location": raw.stats.location or "", "trace_id": raw.id,
            "onset": "i" if sharp > 0.6 else "e"}


def _band(tr, freqmin, freqmax):
    c = tr.copy()
    try:
        c.detrend("demean")
        c.taper(0.02, type="hann")
        c.filter("bandpass", freqmin=freqmin,
                 freqmax=min(freqmax, 0.45 / c.stats.delta),
                 corners=4, zerophase=False)
    except Exception:
        return None
    return c


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    n = max(int(n), 1)
    if n <= 1:
        return x
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


#: Window pairs (seconds before, seconds after the anchor) used for the AIC
#: consensus.  Several deliberately different windows are tried because the AIC
#: minimum is a property of the window as much as of the waveform: where a
#: window holds two candidate onsets, which one wins depends on how much of
#: each the window contains.
AIC_WINDOWS: Tuple[Tuple[float, float], ...] = (
    (2.0, 1.5), (2.5, 2.0), (3.0, 2.0), (3.0, 2.5), (3.5, 3.0),
)


def aic_consensus(signal: np.ndarray, i_centre: int, dt: float,
                  windows: Sequence[Tuple[float, float]] = AIC_WINDOWS,
                  ) -> Tuple[Optional[int], float, float]:
    """The AIC onset agreed on across several windows, and how much they differ.

    Returns ``(index, sharpness, spread_s)``.  The spread is the 16th-to-84th
    percentile range of the individual answers, and it is the useful part: a
    pick whose value depends on which window was analysed is genuinely
    uncertain, and saying so -- by handing that spread to the locator as the
    reading's uncertainty -- is better than either discarding a real arrival or
    presenting an ambiguous one as if it were sharp.
    """
    n = signal.size
    idx: List[int] = []
    sharps: List[float] = []
    for pre, post in windows:
        a = max(0, i_centre - int(pre / dt))
        b = min(n, i_centre + int(post / dt))
        if b - a < 30:
            continue
        j, sh = aic_onset(signal[a:b], dt)
        idx.append(a + j)
        sharps.append(sh)
    if not idx:
        return None, 0.0, float("nan")
    arr = np.asarray(idx, dtype=float)
    spread = float((np.percentile(arr, 84) - np.percentile(arr, 16)) * dt)
    return int(np.median(arr)), float(np.median(sharps)), spread


def _aic_curve(x: np.ndarray) -> np.ndarray:
    """Maeda (1985) AIC of a segment; its minimum marks the change point."""
    x = np.asarray(x, dtype=float)
    n = x.size
    out = np.full(n, np.inf)
    if n < 10:
        return out
    c1 = np.cumsum(x)
    c2 = np.cumsum(x * x)
    k = np.arange(1, n - 1)
    v1 = c2[k - 1] / k - (c1[k - 1] / k) ** 2
    nk = n - k
    v2 = (c2[-1] - c2[k - 1]) / nk - ((c1[-1] - c1[k - 1]) / nk) ** 2
    out[1:n - 1] = (k * np.log(np.maximum(v1, 1e-30))
                    + (nk - 1) * np.log(np.maximum(v2, 1e-30)))
    return out


def s_onset_window_aic(h1: np.ndarray, h2: np.ndarray, dt: float, i_p: int,
                       min_sp_s: float = 0.4, max_sp_s: float = 60.0,
                       margin_s: float = 0.6, smooth_s: float = 0.25) -> Optional[int]:
    """S onset sample from the AIC of both horizontal components.

    The search window runs from ``min_sp_s`` after P to ``margin_s`` beyond the
    largest smoothed horizontal amplitude after P.  At local and regional
    distances S is the largest arrival on the horizontals, so its onset lies
    inside this window, and the AIC change point of the two components
    (summed) is the onset.  Unlike a trigger, this does not require the
    detector to fall back below its threshold between P and S, which it does
    not do when the S-P interval is short.
    """
    n = min(h1.size, h2.size)
    if n < 10:
        return None
    env = np.sqrt(h1[:n] ** 2 + h2[:n] ** 2)
    w = max(int(smooth_s / dt), 1)
    sm = np.convolve(env, np.ones(w) / w, mode="same")
    a = i_p + max(int(min_sp_s / dt), 2)
    b = min(n, i_p + int(max_sp_s / dt))
    if b - a < int(1.0 / dt):
        return None
    i_peak = a + int(np.argmax(sm[a:b]))
    we = min(n, i_peak + int(margin_s / dt))
    ws = max(i_p + 1, a - int(0.3 / dt))
    if we - ws < int(0.8 / dt):
        return None
    aic = _aic_curve(h1[ws:we]) + _aic_curve(h2[ws:we])
    lo = a - ws
    if lo >= aic.size - 2:
        return None
    return ws + lo + int(np.argmin(aic[lo:-1]))


def pick_s(stream, station: str, t_p, t_s_hint=None,
           search_half_s: float = 6.0,
           freqmin: float = 1.0, freqmax: float = 12.0,
           sta_s: float = 1.0, lta_s: float = 10.0, on: float = 2.6,
           min_sp_s: float = 1.0, max_sp_s: float = 90.0,
           window_s: float = 4.0, min_snr: float = 1.8,
           min_snr_guided: float = 1.10, min_noise_snr: float = 3.0,
           min_hv_ratio: float = 1.4) -> Optional[Dict[str, Any]]:
    """Detect and refine the S arrival on a station's horizontal components.

    Two difficulties specific to S are handled explicitly.

    **P arrives on the horizontals too.**  An STA/LTA run on horizontal energy
    fires on the P, not on the S, and at 200 km that produces an "S" a second
    after the P and an S-P interval twenty seconds too short -- which is not a
    slightly worse pick but a catastrophic one, since S-P is what carries the
    distance.  A candidate is therefore required to show a genuine excess of
    horizontal over vertical energy: S is a horizontally polarised arrival and
    P is not, so the ratio is what distinguishes them.

    **S is emergent, and it arrives on top of the P coda.**  Its amplitude
    relative to the three seconds before it is therefore *small* -- at 200 km
    a perfectly good S measures barely 1.5 times the coda it rises out of,
    where the same arrival stands 8 times above the true pre-event noise.  A
    signal-to-noise gate set at what looks reasonable for a P arrival will
    quietly discard real S readings at exactly the distant stations whose S-P
    intervals the depth depends on most.  Two thresholds are used instead: a
    permissive one against the local background, and a firm one against the
    pre-P noise, which is what actually distinguishes an arrival from a dead
    trace.  When ``t_s_hint`` is supplied -- a time predicted from a
    preliminary location -- the local threshold is relaxed further still,
    because the prior is then doing the work of rejecting the coda.
    """
    from obspy.signal.trigger import recursive_sta_lta, trigger_onset

    sel = stream.select(station=station)
    hor = [tr for tr in sel if str(tr.stats.channel)[-1].upper() in ("N", "E", "1", "2")]
    ver = [tr for tr in sel if str(tr.stats.channel)[-1].upper() in ("Z", "3")]
    if not hor:
        return None

    prepared = [c for c in (_band(tr, freqmin, freqmax) for tr in hor) if c is not None]
    if not prepared:
        return None
    ref = prepared[0]
    dt = float(ref.stats.delta)
    n = min(c.stats.npts for c in prepared)
    energy = np.zeros(n, dtype=float)
    for c in prepared:
        d = np.asarray(c.data[:n], dtype=float)
        energy += d * d
    env = np.sqrt(energy)

    envz = None
    if ver:
        cz = _band(ver[0], freqmin, freqmax)
        if cz is not None:
            nz = min(n, cz.stats.npts)
            envz = np.zeros(n, dtype=float)
            envz[:nz] = np.abs(np.asarray(cz.data[:nz], dtype=float))

    win = max(int(1.0 / dt), 3)
    sm_h = _smooth(env, win)
    sm_v = _smooth(envz, win) if envz is not None else None

    i_p = int(round((t_p - ref.stats.starttime) / dt))
    if t_s_hint is not None:
        centre = int(round((t_s_hint - ref.stats.starttime) / dt))
        i_lo = max(i_p + int(min_sp_s / dt), centre - int(search_half_s / dt), 0)
        i_hi = min(n, centre + int(search_half_s / dt))
    else:
        i_lo = i_p + int(min_sp_s / dt)
        i_hi = min(n, i_p + int(max_sp_s / dt))
    if i_hi - i_lo < int(1.0 / dt):
        return None

    def hv(i: int) -> float:
        """Horizontal-to-vertical energy ratio just after sample ``i``."""
        if sm_v is None:
            return float("inf")
        w = max(int(1.5 / dt), 5)
        a, b = i, min(n, i + w)
        if b - a < 3:
            return 0.0
        v = float(np.mean(sm_v[a:b]))
        h = float(np.mean(sm_h[a:b]))
        if not np.isfinite(v) or v <= 0:
            return float("inf")
        return h / v

    i_trig = None
    i_window = None
    if t_s_hint is None and len(prepared) >= 2:
        i_window = s_onset_window_aic(
            np.asarray(prepared[0].data[:n], dtype=float),
            np.asarray(prepared[1].data[:n], dtype=float),
            dt, int(round((t_p - ref.stats.starttime) / dt)),
            min_sp_s=min_sp_s, max_sp_s=max_sp_s)
    try:
        cft = recursive_sta_lta(env, int(sta_s / dt), int(lta_s / dt))
        trig = [t for t in trigger_onset(cft, on, on * 0.4) if i_lo <= t[0] < i_hi]
    except Exception:
        cft, trig = None, []

    survivors = [t for t in trig if hv(int(t[0])) >= min_hv_ratio]
    if i_window is not None:
        i_trig = i_window
    elif survivors and cft is not None:
        i_trig = int(max(survivors,
                         key=lambda t: float(np.max(cft[t[0]:max(t[1], t[0] + 1)])))[0])
    elif t_s_hint is not None:
        # The prediction is the prior; inside its window the strongest rise in
        # horizontal energy that is not vertically dominated is the candidate.
        seg = sm_h[i_lo:i_hi]
        if seg.size > 3:
            rise = np.diff(seg)
            order = np.argsort(rise)[::-1]
            for o in order[:20]:
                cand = i_lo + int(o)
                if hv(cand) >= min_hv_ratio:
                    i_trig = cand
                    break
            if i_trig is None:
                i_trig = i_lo + int(np.argmax(rise))
    if i_trig is None:
        return None

    # Anchor the refinement on the prediction when there is one, not on the
    # detector's trigger.  The trigger fires wherever horizontal energy first
    # rises above a threshold, which on a distant station is often a later,
    # stronger phase in the S coda; the predicted time is the better prior by
    # a wide margin, and letting the trigger override it was throwing an
    # otherwise good arrival two seconds late.
    anchor = int(round((t_s_hint - ref.stats.starttime) / dt)) \
        if t_s_hint is not None else i_trig
    anchor = int(np.clip(anchor, i_p + int(0.3 / dt), n - 2))
    i_pick, sharp, win_spread = aic_consensus(env, anchor, dt)
    if i_window is not None:
        # The window onset is the pick; the multi-window AIC supplies the
        # sharpness and the spread used for the uncertainty.
        i_pick = i_window
    if i_pick is None:
        return None
    if i_pick <= i_p + int(min_sp_s / dt) * 0.5:
        return None

    snr = measure_snr(env, i_pick, dt)
    floor = min_snr_guided if t_s_hint is not None else min_snr
    if np.isfinite(snr) and snr < floor:
        return None

    # ...but it must still stand clear of the true pre-event noise, or the
    # "arrival" is a fluctuation of the coda and nothing more.
    noise_snr = float("nan")
    n_pre = max(int(3.0 / dt), 30)
    a_pre = max(0, i_p - n_pre)
    if i_p - a_pre > 20 and i_pick + int(1.5 / dt) < n:
        base = float(np.sqrt(np.mean(env[a_pre:i_p] ** 2)))
        sigv = float(np.sqrt(np.mean(env[i_pick:i_pick + int(1.5 / dt)] ** 2)))
        if np.isfinite(base) and base > 0:
            noise_snr = sigv / base
    if np.isfinite(noise_snr) and noise_snr < min_noise_snr:
        return None

    ratio = hv(i_pick)
    code, sigma = _weight_from(sharp, snr, "S")
    if np.isfinite(ratio) and ratio < min_hv_ratio:
        code = min(code + 1, 3)
        sigma = max(sigma, 0.5)
    # Where the analysis windows disagreed, that disagreement *is* the
    # uncertainty, and it is usually larger than anything the sharpness and
    # signal-to-noise would have suggested on their own.
    if np.isfinite(win_spread) and win_spread > 0:
        sigma = max(sigma, 0.5 * win_spread)
        if win_spread > 0.5:
            code = min(max(code, 2) + 1, 3)
        elif win_spread > 0.2:
            code = min(max(code, 1) + 1, 3)
    return {"time": ref.stats.starttime + i_pick * dt, "sharpness": sharp,
            "snr": snr, "noise_snr": noise_snr, "window_spread_s": win_spread,
            "weight_code": code, "uncertainty_s": sigma,
            "hv_ratio": float(ratio), "guided": t_s_hint is not None,
            "channel": hor[0].stats.channel, "network": hor[0].stats.network,
            "location": hor[0].stats.location or "", "trace_id": hor[0].id,
            "onset": "i" if sharp > 0.6 else "e"}


def pick_stream(stream, stations: Optional[Sequence[str]] = None,
                author: str = "autopick", method: str = "staaic",
                s_hints: Optional[Dict[str, Any]] = None,
                p_hints: Optional[Dict[str, Any]] = None,
                **kwargs) -> List[Pick]:
    """P and S for every station in the stream, as :class:`Pick` objects.

    ``s_hints`` maps a station code to a predicted S time.  Supplying it turns
    the S search from a blind hunt through the P coda into a refinement inside
    a window, which is what makes the second pass of a two-pass run worth
    making: the first pass locates on P alone, and the location then says where
    the S arrivals must be.
    """
    codes = list(stations) if stations else sorted({tr.stats.station for tr in stream})
    p_kw = {k[2:]: v for k, v in kwargs.items() if k.startswith("p_")}
    s_kw = {k[2:]: v for k, v in kwargs.items() if k.startswith("s_")}
    hints = dict(s_hints or {})
    phints = dict(p_hints or {})

    out: List[Pick] = []
    for code in codes:
        p = pick_p(stream, code, t_hint=phints.get(code), **p_kw)
        if p is None:
            continue
        out.append(Pick(
            station=code, network=p["network"], location=p["location"],
            channel=p["channel"], phase="P", time=p["time"],
            uncertainty_s=p["uncertainty_s"], weight_code=p["weight_code"],
            polarity=p["polarity"], onset=p["onset"],
            confidence=float(np.clip(p["sharpness"], 0.0, 1.0)),
            author=author, method=method, evaluation_mode="automatic",
            snr=p["snr"], trace_id=p["trace_id"],
            meta={"sharpness": p["sharpness"], "polarity_snr": p["polarity_snr"],
                  "window_spread_s": p.get("window_spread_s"),
                  "guided": bool(p.get("guided"))},
        ))
        s = pick_s(stream, code, p["time"], t_s_hint=hints.get(code), **s_kw)
        if s is None:
            continue
        out.append(Pick(
            station=code, network=s["network"], location=s["location"],
            channel=s["channel"], phase="S", time=s["time"],
            uncertainty_s=s["uncertainty_s"], weight_code=s["weight_code"],
            polarity="?", onset=s["onset"],
            confidence=float(np.clip(s["sharpness"], 0.0, 1.0)),
            author=author, method=method, evaluation_mode="automatic",
            snr=s["snr"], trace_id=s["trace_id"],
            meta={"sharpness": s["sharpness"], "hv_ratio": s.get("hv_ratio"),
                  "noise_snr": s.get("noise_snr"),
                  "window_spread_s": s.get("window_spread_s"),
                  "guided": bool(s.get("guided"))},
        ))
    return out



# --------------------------------------------------------------------------
#  Association
# --------------------------------------------------------------------------
def associate_p_picks(picks: Sequence[Pick], stations: Dict[str, Any],
                      v_min_km_s: float = 4.5,
                      slack_s: float = 3.0) -> Tuple[List[Pick], Dict[str, Any]]:
    """Discard P picks that no single source could have produced.

    A 600-second record usually contains more than the event of interest, and
    a detector run station by station has no way of knowing that the arrival
    it found at one station belongs to a different earthquake, a teleseism, or
    a calibration pulse than the one it found at the next.  Handing such a set
    to a locator does not produce a slightly worse hypocentre; it produces an
    arbitrary one, with a residual of tens or hundreds of seconds and -- worse
    -- sometimes a small formal error, because a degenerate geometry can be
    fitted very confidently indeed.

    The test needs no hypocentre.  For two stations separated by ``d``, no
    single source can make their P arrivals differ by more than ``d / v_min``:
    the fastest the P front can sweep between them is the medium's own
    velocity, and any real source makes it sweep more slowly than that.  Picks
    that violate this against most of their neighbours are removed, largest
    offender first, until every surviving pair is consistent.

    ``v_min_km_s`` should be a little below the slowest direct P in the model
    (4.5 km/s suits continental crust); ``slack_s`` absorbs pick error and the
    fact that real stations are not at the same elevation.

    Rejected picks are returned marked ``use = False`` with the reason
    recorded, never silently dropped.
    """
    p_picks = [p for p in picks if p.phase_type == "P" and p.time is not None]
    others = [p for p in picks if p not in p_picks]
    if len(p_picks) < 3:
        return list(picks), {"applied": False, "reason": "fewer than three P picks",
                             "rejected": []}

    usable = [p for p in p_picks
              if p.station in stations and stations[p.station].has_coordinates()]
    if len(usable) < 3:
        return list(picks), {"applied": False, "reason": "no station coordinates",
                             "rejected": []}

    n = len(usable)
    limit = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = stations[usable[i].station], stations[usable[j].station]
            d, _az, _baz = geodetic_distance_az(a.latitude, a.longitude,
                                                b.latitude, b.longitude)
            limit[i, j] = float(d) / max(float(v_min_km_s), 0.1) + float(slack_s)

    consistent = np.zeros((n, n), dtype=bool)
    for i in range(n):
        consistent[i, i] = True
        for j in range(n):
            if i == j:
                continue
            dt = abs(float(usable[i].time - usable[j].time))
            consistent[i, j] = dt <= limit[i, j]

    def quality(i: int) -> float:
        """How much this reading is worth keeping, if a choice has to be made."""
        p = usable[i]
        snr = float(getattr(p, "snr", float("nan")) or float("nan"))
        s = np.log10(snr) if np.isfinite(snr) and snr > 1 else 0.0
        return float(s + float(getattr(p, "confidence", 0.0) or 0.0)
                     + (4 - int(getattr(p, "weight_code", 4))) * 0.25)

    # Take the largest mutually consistent set outright rather than removing
    # the worst offender one at a time.  Removing offenders greedily fails in
    # exactly the case that matters: when a spurious arrival and a real one
    # disagree, they disagree by the *same* margin and with the same number of
    # neighbours, so the tie-break decides, and a tie-break has no way of
    # knowing which of the two is real.  Searching for the largest consistent
    # subset asks the right question -- which readings agree with each other --
    # and a tie on size is settled on pick quality, where signal-to-noise
    # genuinely is evidence.
    from itertools import combinations

    best_set: Tuple[int, ...] = ()
    best_score = (-1, -1.0)
    for size in range(n, 1, -1):
        if size < best_score[0]:
            break
        for combo in combinations(range(n), size):
            if all(consistent[i, j] for i, j in combinations(combo, 2)):
                score = (size, sum(quality(i) for i in combo))
                if score > best_score:
                    best_score, best_set = score, combo
        if best_set:
            break

    keep = set(best_set)
    rejected: List[str] = []
    for i in range(n):
        if i in keep:
            continue
        n_bad = int(np.sum(~consistent[i, list(keep)])) if keep else 0
        usable[i].use = False
        usable[i].exclude_reason = (
            f"not associable: P time incompatible with {n_bad} of the "
            f"{len(keep)} mutually consistent arrival(s)")
        rejected.append(f"{usable[i].station} P")

    out = list(others) + list(usable)
    # An S reading whose P was rejected is rejected with it.
    dead = {usable[i].station for i in range(n) if not usable[i].use}
    for p in out:
        if p.phase_type == "S" and p.station in dead and p.use:
            p.use = False
            p.exclude_reason = "P pick at this station was not associable"
            rejected.append(f"{p.station} S")
    return out, {"applied": True, "rejected": rejected,
                 "n_p_kept": sum(1 for p in out if p.phase_type == "P" and p.use)}


# --------------------------------------------------------------------------
#  Screening
# --------------------------------------------------------------------------
def wadati_fit(picks: Sequence[Pick]) -> Dict[str, Any]:
    """Fit ``S-P`` against ``P`` across the network: slope, Vp/Vs and residuals.

    The Wadati line is the one consistency check on a pick set that needs no
    velocity model, no locations and no assumptions beyond a common origin
    time: for a single event, ``S-P`` must be linear in ``P`` with slope
    ``Vp/Vs - 1``.  A station off the line has a misread or mis-associated
    arrival, and it says so before any inversion has been attempted.
    """
    by_station: Dict[str, Dict[str, Pick]] = {}
    for p in picks:
        if p.time is None:
            continue
        by_station.setdefault(p.station, {})[p.phase_type] = p

    pairs = [(s, d["P"], d["S"]) for s, d in by_station.items()
             if "P" in d and "S" in d]
    if len(pairs) < 3:
        return {"ok": False, "n": len(pairs),
                "reason": "fewer than three stations have both P and S"}

    t0 = min(p.time for _s, p, _q in pairs)
    tp = np.array([float(p.time - t0) for _s, p, _q in pairs])
    sp = np.array([float(q.time - p.time) for _s, p, q in pairs])

    # Theil-Sen, not least squares.  The whole purpose of this fit is to expose
    # a bad arrival, and least squares is dragged by exactly the point it is
    # meant to expose: one mis-picked S tilts the line until the *good*
    # stations become the apparent outliers, and a screen built on it then
    # discards the sound readings and keeps the bad one.  The median of the
    # pairwise slopes cannot be moved that way by a minority of bad points.
    slopes = []
    for i in range(len(tp)):
        for j in range(i + 1, len(tp)):
            dx = tp[j] - tp[i]
            if abs(dx) > 1e-6:
                slopes.append((sp[j] - sp[i]) / dx)
    if slopes:
        slope = float(np.median(slopes))
        intercept = float(np.median(sp - slope * tp))
    else:
        slope, intercept = np.polyfit(tp, sp, 1)

    resid = sp - (slope * tp + intercept)
    # A robust scale too: the standard deviation of residuals that include an
    # outlier is inflated by that outlier, which would widen the tolerance
    # until the outlier passed the test it was supposed to fail.
    mad = float(np.median(np.abs(resid - np.median(resid))))
    scatter = float(1.4826 * mad) if len(resid) > 2 else float("nan")
    return {
        "ok": True, "n": len(pairs), "t0": t0,
        "slope": float(slope), "intercept": float(intercept),
        "vp_vs": float(slope + 1.0), "scatter_s": scatter,
        "scatter_std_s": float(np.std(resid, ddof=1)) if len(resid) > 2 else float("nan"),
        "stations": [s for s, _p, _q in pairs],
        "residuals": {s: float(r) for (s, _p, _q), r in zip(pairs, resid)},
    }


def wadati_residual(fit: Dict[str, Any], p_pick: Pick, s_pick: Pick) -> float:
    """How far a P/S pair sits from an existing Wadati line, in seconds.

    Used to vet a candidate arrival against readings already trusted, rather
    than re-fitting with it included, which would move the line towards it.
    """
    if not fit.get("ok") or fit.get("t0") is None:
        return float("nan")
    tp = float(p_pick.time - fit["t0"])
    observed = float(s_pick.time - p_pick.time)
    predicted = float(fit["slope"]) * tp + float(fit["intercept"])
    return observed - predicted


def screen_with_wadati(picks: Sequence[Pick], max_residual_s: float = 1.0,
                       n_sigma: float = 3.0,
                       vp_vs_bounds: Tuple[float, float] = (1.55, 1.95),
                       ) -> Tuple[List[Pick], Dict[str, Any]]:
    """Flag S picks that the Wadati line says cannot be right.

    Offending picks are marked ``use = False`` with a reason recorded rather
    than deleted: an automatic screen that silently removes data leaves the
    analyst unable to see what it decided, and a pick that appears to be an
    outlier against three stations may prove consistent once a fourth is
    added.
    """
    out = [p for p in picks]
    fit = wadati_fit(out)
    if not fit.get("ok"):
        return out, {"applied": False, "fit": fit, "rejected": []}

    # With only three or four stations the robust scale is estimated from one
    # or two residuals and collapses towards zero, which would make the
    # tolerance tighter the less evidence there is -- precisely backwards.  The
    # floor therefore widens as the fit gets thinner, and an S reading is only
    # called an outlier when it misses by more than an S pick's own
    # uncertainty.
    scatter = fit.get("scatter_s", float("nan"))
    n_pairs = int(fit.get("n", 0))
    tol = max_residual_s
    if n_pairs >= 4 and np.isfinite(scatter):
        # Three pairs fit a two-parameter line with one residual left over, so
        # the scale estimated from them is not a measurement of anything; at
        # that point only a gross disagreement is evidence, and ``tol`` stays
        # at the absolute ceiling.
        floor = 0.60 if n_pairs == 4 else 0.35
        tol = min(max_residual_s, max(n_sigma * scatter, floor))

    rejected = []
    for station, r in fit["residuals"].items():
        if abs(r) <= tol:
            continue
        for p in out:
            if p.station == station and p.phase_type == "S":
                p.use = False
                p.exclude_reason = (f"Wadati residual {r:+.2f} s "
                                    f"(tolerance {tol:.2f} s)")
                rejected.append(f"{station} S ({r:+.2f} s)")

    vp_vs = fit.get("vp_vs", float("nan"))
    warn = ""
    if np.isfinite(vp_vs) and not (vp_vs_bounds[0] <= vp_vs <= vp_vs_bounds[1]):
        warn = (f"Wadati Vp/Vs = {vp_vs:.3f}, outside the plausible "
                f"{vp_vs_bounds[0]:.2f}-{vp_vs_bounds[1]:.2f}. The S picks as a "
                "set are suspect, not only the outliers.")
    return out, {"applied": True, "fit": fit, "tolerance_s": tol,
                 "rejected": rejected, "warning": warn}


# --------------------------------------------------------------------------
#  Two-pass pipeline: blind pass, preliminary location, guided pass, merge
# --------------------------------------------------------------------------
def predict_times(origin: Origin, stations, engine,
                  phase: str = "S") -> Dict[str, Any]:
    """Predicted arrival of ``phase`` at every station, for the guided pass."""
    hints: Dict[str, Any] = {}
    for code, s in stations.items():
        if not s.has_coordinates():
            continue
        try:
            a = engine.compute(phase, origin.latitude, origin.longitude,
                               origin.depth_km, s.latitude, s.longitude,
                               s.elevation_m, station_code=code)
            t = float(np.asarray(a.time).ravel()[0])
            if np.isfinite(t):
                hints[code] = origin.time + t
        except Exception:
            continue
    return hints


def predict_s_times(origin: Origin, stations, engine) -> Dict[str, Any]:
    return predict_times(origin, stations, engine, "S")


def _p_only(picks: Sequence[Pick]) -> List[Pick]:
    return [p for p in picks if p.phase_type == "P"]


def _quality_of(picks: Sequence[Pick]) -> Dict[str, Any]:
    fit = wadati_fit(picks)
    return {"n_p": sum(1 for p in picks if p.phase_type == "P" and p.use),
            "n_s": sum(1 for p in picks if p.phase_type == "S" and p.use),
            "vp_vs": fit.get("vp_vs"), "scatter_s": fit.get("scatter_s"),
            "n_pairs": fit.get("n", 0)}


def two_pass_pick(stream, stations, model, cfg=None,
                  log: Optional[List[str]] = None) -> List[Pick]:
    """Pick P and S, screen them, then re-pick guided by a preliminary fix.

    This is the whole automatic pipeline, in one call, and it is deliberately
    the same code the batch driver runs over a whole year -- a picker that
    behaves differently in the interface than it does in a batch produces a
    catalogue that cannot be compared with itself.

    Pass 1 picks blind and throws out arrivals that no single source could have
    produced.  Those survivors locate the event roughly, which says where every
    S must be and where a P should be at the stations that produced none, and
    pass 2 re-picks inside those windows.  The two are then merged reading by
    reading, each guided candidate vetted against the Wadati line the trusted
    readings already define.

    ``log`` collects a human-readable account of what happened; pass a list to
    see it, or leave it out.
    """
    from .locator import LocatorConfig, locate_event
    from .traveltime import Layered1DEngine

    cfg = cfg or LocatorConfig()
    log = [] if log is None else log
    first = pick_stream(stream)
    first, assoc = associate_p_picks(first, stations)
    if assoc.get("rejected"):
        log.append(f"    association dropped {', '.join(assoc['rejected'])}")
    first, rep1 = screen_with_wadati(first)
    q1 = _quality_of(first)
    log.append(f"    pass 1: {q1['n_p']} P, {q1['n_s']} S"
               + (f", Vp/Vs {q1['vp_vs']:.3f}, scatter {q1['scatter_s']:.3f} s"
                  if q1.get("vp_vs") else "")
               + (f"; screened out {', '.join(rep1['rejected'])}"
                  if rep1.get("rejected") else ""))

    # Guide the second pass with everything the first pass found, not with P
    # alone.  P times on their own constrain the epicentre only weakly and the
    # depth barely at all, so a P-only fix lands at the depth floor and its
    # predicted S times inherit that error; the blind pass's own S readings,
    # already screened against the Wadati line, are what make the guide worth
    # following.
    p_picks = [p for p in _p_only(first) if p.is_usable()]
    guide_picks = [p for p in first if p.is_usable()]
    if len(guide_picks) < cfg.min_picks:
        log.append(f"    only {len(guide_picks)} usable pick(s) "
                   f"({len(p_picks)} P) -- no guided pass")
        return first
    engine = Layered1DEngine(model, depth_min_km=-5.0, depth_max_km=80.0)
    prelim_cfg = LocatorConfig(**{**cfg.to_dict(),
                                  "init_cells": tuple(cfg.init_cells),
                                  "likelihood": "EDT",
                                  "compute_depth_profile": False})
    try:
        prelim = locate_event(guide_picks, stations, engine, prelim_cfg)
    except Exception as exc:
        log.append(f"    preliminary fix failed ({exc}); keeping pass 1")
        return first

    n_gs = sum(1 for p in guide_picks if p.phase_type == "S")
    log.append(f"    guide fix ({len(guide_picks) - n_gs} P + {n_gs} S): "
               f"{prelim.latitude:.3f}, {prelim.longitude:.3f}, "
               f"{prelim.depth_km:.1f} km, rms {prelim.rms_s:.3f} s")

    hints = predict_times(prelim, stations, engine, "S")
    if not hints:
        return first

    # Stations that produced no P at all in the blind pass are the expensive
    # loss: one missing station of five widens the azimuthal gap far more than
    # a slightly noisier reading degrades the fit.  Predict P for those, and
    # only those -- a station that already has a P keeps the blind reading,
    # which was not steered by a preliminary hypocentre.
    have_p = {p.station for p in first if p.phase_type == "P" and p.use}
    all_stations = sorted({tr.stats.station for tr in stream})
    p_hints = {c: t for c, t in
               predict_times(prelim, stations, engine, "P").items()
               if c in all_stations and c not in have_p}
    if p_hints:
        log.append(f"    predicting P for {', '.join(sorted(p_hints))} "
                   f"(no blind detection there)")

    second = pick_stream(stream, s_hints=hints, p_hints=p_hints or None)

    # Merge rather than choose.  The blind pass and the guided pass are good at
    # different things: where the blind pass found a clear S it is the better
    # reading, because it was not steered by a preliminary hypocentre that may
    # itself be wrong; where it found nothing, the guided pass is the only
    # reading there is.  Taking one pass wholesale would either discard good
    # arrivals or import the preliminary fix's errors into the data it is
    # about to be tested against.
    blind_s = {p.station: p for p in first if p.phase_type == "S"}
    guided_s = {p.station: p for p in second if p.phase_type == "S"}
    # Vet each candidate against the Wadati line the trusted readings already
    # define, one at a time; re-fitting with all of them would move the line
    # towards a bad arrival.
    base_fit = wadati_fit([p for p in first if p.is_usable()])
    tol = float("nan")
    if base_fit.get("ok"):
        sc = float(base_fit.get("scatter_s", float("nan")))
        tol = max(3.0 * sc, 0.4) if np.isfinite(sc) else 0.8

    merged: List[Pick] = [p for p in first if p.phase_type == "P"]
    new_p = []
    for p in second:
        if p.phase_type == "P" and p.station not in have_p and p.station in p_hints:
            p.meta = dict(p.meta or {})
            p.meta["source_pass"] = "guided"
            merged.append(p)
            new_p.append(p.station)
    if new_p:
        log.append(f"    guided P recovered at {', '.join(sorted(new_p))}")
    p_by_station = {p.station: p for p in merged if p.phase_type == "P"}
    added, refused, kept = [], [], []
    for sta in sorted(set(blind_s) | set(guided_s)):
        b, g = blind_s.get(sta), guided_s.get(sta)
        if b is not None and bool(b.use):
            merged.append(b)
            kept.append(sta)
            continue
        if g is not None:
            r = float("nan")
            if base_fit.get("ok") and sta in p_by_station:
                r = wadati_residual(base_fit, p_by_station[sta], g)
            if np.isfinite(r) and np.isfinite(tol) and abs(r) > tol:
                refused.append(f"{sta} ({r:+.1f} s off the Wadati line)")
                if b is not None:
                    merged.append(b)
                continue
            g.meta = dict(g.meta or {})
            g.meta["source_pass"] = "guided"
            merged.append(g)
            added.append(sta)
        elif b is not None:
            merged.append(b)
    if refused:
        log.append(f"    guided S refused for {', '.join(refused)}")

    merged, assoc2 = associate_p_picks(merged, stations)
    if assoc2.get("rejected"):
        log.append(f"    association (merged) dropped {', '.join(assoc2['rejected'])}")
    merged, rep2 = screen_with_wadati(merged)
    q2 = _quality_of(merged)
    log.append(f"    merged:  {q2['n_p']} P, {q2['n_s']} S"
               + (f", Vp/Vs {q2['vp_vs']:.3f}, scatter {q2['scatter_s']:.3f} s"
                  if q2.get("vp_vs") else "")
               + (f"; guided S added for {', '.join(added)}" if added else "")
               + (f"; screened out {', '.join(rep2['rejected'])}"
                  if rep2.get("rejected") else ""))

    # If the merge made the Wadati line materially worse, the arrivals the
    # guided pass contributed are not consistent with the ones already there,
    # and a larger but internally inconsistent pick set is worth less than a
    # smaller coherent one.
    sc1, sc2 = q1.get("scatter_s"), q2.get("scatter_s")
    if (added and sc1 is not None and sc2 is not None
            and np.isfinite(sc1) and np.isfinite(sc2)
            and sc2 > max(3.0 * sc1, 0.30)):
        log.append(f"    merge rejected: Wadati scatter {sc1:.3f} -> {sc2:.3f} s; "
                   f"keeping the blind pass")
        return first
    return merged
