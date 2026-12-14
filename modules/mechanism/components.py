"""
================================================================================
 components.py  --  One sensor, three components, true north and east
================================================================================

Both mechanism modules need, at every station, three traces that belong to the
same sensor and point vertically up, north and east.  Real data often break
both assumptions:

* **Several sensors at one site.**  A GSN or national-network station commonly
  delivers a broadband (location ``00``), a second broadband or strong-motion
  sensor (``10``) and sometimes ``HH`` and ``BH`` streams of the same sensor.
  Taking "the first Z, the first N, the first E" can join the vertical of one
  instrument to the horizontals of another.
* **Horizontals that are not north and east.**  Channels coded ``1``/``2``
  (``BH1``, ``BH2``) are by definition *not* aligned with north and east; their
  azimuths are in the StationXML (or the SAC ``cmpaz`` header).  Reading
  ``1`` as north rotates the whole radiation pattern by the sensor's azimuth.
  On II.RAYN this exact assumption produced negative receiver functions; for a
  moment tensor it rotates the mechanism, and for an S/P ratio it leaks SH into
  SV.

:func:`zne_stream` fixes both: it picks one complete sensor per station
(location priority, then band priority), finds each component's true azimuth
and dip (StationXML first, then SAC ``cmpaz``/``cmpinc``, then the SEED code),
and rotates to Z (up), N, E when the sensor is not already aligned.  Every
decision is written to ``notes`` so the page can show what was done.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["LOCATION_PRIORITY", "BAND_PRIORITY", "select_sensor",
           "component_orientation", "zne_stream", "guess_units"]

LOCATION_PRIORITY: Tuple[str, ...] = ("00", "10", "", "20")
#: Broadband first (BH is what regional moment tensors are normally run on and
#: is already decimated); short-period and strong-motion last.
BAND_PRIORITY: Tuple[str, ...] = ("BH", "HH", "EH", "SH", "MH", "LH", "HN", "BN", "EN")

_NOMINAL = {"Z": (0.0, -90.0), "N": (0.0, 0.0), "E": (90.0, 0.0),
            "1": (0.0, 0.0), "2": (90.0, 0.0), "3": (0.0, -90.0)}
_ROLE = {"Z": "Z", "3": "Z", "N": "N", "1": "N", "E": "E", "2": "E"}


def _rank(value: str, priority: Sequence[str]) -> int:
    try:
        return list(priority).index(value)
    except ValueError:
        return len(priority)


def select_sensor(traces: Sequence[Any],
                  location_priority: Sequence[str] = LOCATION_PRIORITY,
                  band_priority: Sequence[str] = BAND_PRIORITY,
                  ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Choose one complete three-component sensor among ``traces``.

    Returns ``({'Z': tr, 'N': tr, 'E': tr}, note)`` -- the keys are roles, the
    traces may still be coded 1/2/3 -- or ``(None, reason)``.
    """
    groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for tr in traces:
        ch = str(tr.stats.channel)
        role = _ROLE.get(ch[-1:].upper())
        if role is None:
            continue
        key = (str(getattr(tr.stats, "location", "") or ""), ch[:2].upper())
        g = groups.setdefault(key, {})
        # Keep the longest trace if a component appears twice (gappy data).
        if role not in g or tr.stats.npts > g[role].stats.npts:
            g[role] = tr
    complete = {k: g for k, g in groups.items() if {"Z", "N", "E"} <= set(g)}
    if not complete:
        have = ", ".join(f"{(loc or '--')}.{band}[{''.join(sorted(g))}]"
                         for (loc, band), g in sorted(groups.items()))
        return None, f"no complete three-component sensor ({have or 'no channels'})"
    best = min(complete, key=lambda k: (_rank(k[0], location_priority),
                                        _rank(k[1], band_priority)))
    note = ""
    if len(complete) > 1:
        others = ", ".join(f"{(l or '--')}.{b}" for l, b in sorted(complete) if (l, b) != best)
        note = f"used {(best[0] or '--')}.{best[1]}; ignored {others}"
    return complete[best], note


def component_orientation(tr, inventory=None) -> Tuple[float, float, str]:
    """``(azimuth, dip, source)`` of one channel, SEED convention.

    Dip is measured down from the horizontal, so an up-pointing vertical has
    dip -90.  ``source`` is ``'stationxml'``, ``'sac'`` or ``'assumed'``.
    """
    code = str(tr.stats.channel)[-1:].upper()
    if inventory is not None:
        try:
            o = inventory.get_orientation(tr.id, tr.stats.starttime)
            az, dip = float(o["azimuth"]), float(o["dip"])
            if np.isfinite(az) and np.isfinite(dip):
                return az % 360.0, dip, "stationxml"
        except Exception:
            pass
    sac = getattr(tr.stats, "sac", None)
    if sac is not None:
        try:
            az = float(sac.get("cmpaz"))
            inc = float(sac.get("cmpinc"))
            ok = (np.isfinite(az) and np.isfinite(inc) and az > -12000 and inc > -12000)
            # Guard against writers that leave cmpinc = 0 on every channel: a
            # vertical code must be near-vertical, a horizontal near-horizontal.
            if ok and ((_ROLE.get(code) == "Z") == (abs(inc - 90.0) > 45.0)):
                return az % 360.0, inc - 90.0, "sac"
        except Exception:
            pass
    az, dip = _NOMINAL.get(code, (0.0, 0.0))
    return az, dip, "assumed"


def zne_stream(traces: Sequence[Any], inventory=None,
               location_priority: Sequence[str] = LOCATION_PRIORITY,
               band_priority: Sequence[str] = BAND_PRIORITY):
    """Return ``(Stream[Z, N, E] or None, notes)`` for one station.

    The returned traces are copies, trimmed to their common span, with channel
    codes ending in Z, N and E; Z is positive up.
    """
    from obspy import Stream

    notes: List[str] = []
    sensor, note = select_sensor(traces, location_priority, band_priority)
    if sensor is None:
        return None, [note]
    if note:
        notes.append(note)
    trs = [sensor[r].copy() for r in ("Z", "N", "E")]
    rates = {round(float(t.stats.sampling_rate), 6) for t in trs}
    if len(rates) != 1:
        return None, notes + [f"components have different sampling rates {sorted(rates)}"]
    start = max(t.stats.starttime for t in trs)
    end = min(t.stats.endtime for t in trs)
    if end - start <= 0:
        return None, notes + ["the three components do not overlap in time"]
    for t in trs:
        t.trim(start, end, nearest_sample=True)
    n = min(t.stats.npts for t in trs)
    for t in trs:
        t.data = np.asarray(t.data[:n], dtype=float)

    orient = [component_orientation(t, inventory) for t in trs]
    codes = "".join(str(t.stats.channel)[-1:].upper() for t in trs)
    if any(o[2] == "assumed" for o in orient) and any(c in "123" for c in codes):
        notes.append(
            f"channels {codes} are not coded Z/N/E and no orientation was found "
            "(StationXML or SAC cmpaz) -- 1 and 2 were taken as north and east, "
            "which is only right if the sensor happens to be aligned")
    aligned = all(abs(((o[0] - nom[0] + 180.0) % 360.0) - 180.0) < 0.5 and abs(o[1] - nom[1]) < 0.5
                  for o, nom in zip(orient, (_NOMINAL["Z"], _NOMINAL["N"], _NOMINAL["E"])))
    if not aligned:
        from obspy.signal.rotate import rotate2zne
        z, nn, e = rotate2zne(trs[0].data, orient[0][0], orient[0][1],
                              trs[1].data, orient[1][0], orient[1][1],
                              trs[2].data, orient[2][0], orient[2][1])
        trs[0].data, trs[1].data, trs[2].data = (np.asarray(z, float),
                                                 np.asarray(nn, float),
                                                 np.asarray(e, float))
        src = sorted({o[2] for o in orient})
        notes.append("rotated to Z/N/E from " + ", ".join(
            f"{str(t.stats.channel)} az {o[0]:.1f} dip {o[1]:.1f}"
            for t, o in zip(trs, orient))
            + f" ({'/'.join(src)})")
    for t, c in zip(trs, "ZNE"):
        t.stats.channel = str(t.stats.channel)[:2] + c
    return Stream(trs), notes


def guess_units(stream) -> Tuple[Optional[str], str]:
    """Best guess of the physical units of a stream, with the evidence.

    Reads ObsPy's processing history (``remove_response(... output='VEL')``);
    falls back to the amplitude: ground motion of a local or regional event is
    far below 1 m or 1 m/s, so a peak above 1 can only be counts.
    Returns ``(units or None, reason)`` with units one of ``displacement``,
    ``velocity``, ``acceleration``, ``counts``.
    """
    order = ("displacement", "velocity", "acceleration")
    outs = set()
    for tr in stream or []:
        current = None
        for line in getattr(tr.stats, "processing", []) or []:
            if "remove_response" in line or "simulate" in line:
                found = None
                for code, name in (("DISP", "displacement"), ("VEL", "velocity"),
                                   ("ACC", "acceleration")):
                    if f"output='{code}'" in line or f'output="{code}"' in line:
                        found = name
                if found is None and "remove_response" in line:
                    found = "velocity"            # ObsPy's default output
                if found is not None:
                    current = found
            elif current is not None and ("integrate(" in line or "differentiate(" in line):
                # a later integration or differentiation changes the units
                i = order.index(current) + (-1 if "integrate(" in line else 1)
                current = order[i] if 0 <= i < len(order) else None
        if current is not None:
            outs.add(current)
    if not outs:
        # SAC files written by the download tab (and by SAC itself after
        # transfer) say their units in IDEP.
        idep = {"ivel": "velocity", "idisp": "displacement", "iacc": "acceleration"}
        seen = set()
        for tr in stream or []:
            sac = getattr(tr.stats, "sac", None)
            v = None if sac is None else sac.get("idep")
            # ObsPy keeps the enumerated header as its integer code
            v = {7: "ivel", 6: "idisp", 8: "iacc"}.get(v, v)
            if isinstance(v, str) and v.strip().lower() in idep:
                seen.add(idep[v.strip().lower()])
        if len(seen) == 1:
            return seen.pop(), "SAC header IDEP"
    if len(outs) == 1:
        return outs.pop(), "processing history (remove_response)"
    if len(outs) > 1:
        return None, f"traces were corrected to different outputs: {sorted(outs)}"
    peaks = [float(np.nanmax(np.abs(tr.data))) for tr in stream or [] if tr.stats.npts]
    if peaks and np.nanmedian(peaks) > 1.0:
        return "counts", (f"no response removal in the history and a median peak of "
                          f"{np.nanmedian(peaks):.3g} -- these are counts")
    return None, "no processing history; units cannot be confirmed"


def remove_response_copy(stream, inventory, output: str = "VEL",
                         water_level: float = 60.0):
    """Instrument-corrected **copy** of ``stream``; the original is untouched.

    The Earthquake Location module deliberately keeps the raw counts (picking
    and the magnitude code work on their own corrected copies), so the
    mechanism pages correct here.  Each trace gets a pre-filter that opens at
    5-10 mHz -- below any regional moment-tensor band -- and closes below its
    own Nyquist frequency.  Returns ``(corrected_stream, failed)`` where
    ``failed`` maps trace id to the reason (usually: no response for that
    channel in the StationXML).
    """
    from obspy import Stream

    out, failed = Stream(), {}
    for tr in stream or []:
        w = tr.copy()
        nyq = 0.5 * float(w.stats.sampling_rate)
        pre = (0.005, 0.01, min(8.0, 0.6 * nyq), min(10.0, 0.8 * nyq))
        try:
            w.detrend("demean")
            w.detrend("linear")
            w.taper(0.05, type="hann")
            w.remove_response(inventory=inventory, output=output, pre_filt=pre,
                              water_level=water_level)
            out.append(w)
        except Exception as exc:
            failed[tr.id] = str(exc).splitlines()[0][:120]
    return out, failed


#: Full scale of a 24-bit digitiser, counts.
FULL_SCALE_24BIT = 2 ** 23


def screen_stations(raw_stream, traces, clip_fraction: float = 0.95,
                    outlier_factor: float = 30.0) -> Dict[str, str]:
    """Stations whose records should not enter a waveform inversion.

    Two tests, both on things a least-squares fit cannot survive:

    * **Clipping** -- a raw record reaching ``clip_fraction`` of a 24-bit
      digitiser's full scale.  Near-field broadbands saturate on M3-4 events;
      a clipped or non-linear record turns into a huge long-period artefact
      once the response is removed.
    * **Amplitude outliers** -- after preparation, the station's peak
      displacement times distance (a crude spreading correction) exceeds the
      network median by ``outlier_factor``.  One such station dominates the
      least-squares fit; every other station then shows a hugely negative
      variance reduction.

    Returns ``{station: reason}``.
    """
    bad: Dict[str, str] = {}
    for tr in raw_stream or []:
        x = np.abs(np.asarray(tr.data, dtype=float))
        if x.size == 0 or not np.isfinite(x).all():
            continue
        peak = float(x.max())
        # A clipped record sits on the rail: several samples at the same
        # extreme value.  (The digitiser's full scale is not known -- CI
        # stations record beyond 2^23 counts on 26-bit loggers -- so the test
        # is the flat top, not a fixed count.)
        n_rail = int(np.sum(x >= 0.9995 * peak)) if peak > 0 else 0
        if peak > 0 and n_rail > 0.5 * x.size:
            bad.setdefault(str(tr.stats.station),
                           f"raw {tr.stats.channel} is constant -- dead channel")
        elif peak > 0 and n_rail >= 3:
            bad.setdefault(str(tr.stats.station),
                           f"raw {tr.stats.channel} sits on its peak value for {n_rail} "
                           f"samples -- clipped")
    scores = {}
    for t in traces or []:
        d = np.asarray(t.data, dtype=float)
        if d.size and np.isfinite(d).all():
            scores[t.station] = float(np.max(np.abs(d))) * max(float(t.distance_km), 1.0)
    if len(scores) >= 5:
        med = float(np.median(list(scores.values())))
        for sta, sc in scores.items():
            if med > 0 and sc > outlier_factor * med:
                bad.setdefault(sta, f"amplitude x distance is {sc / med:.0f} times the "
                                    f"network median -- gain, clipping or response error")
    return bad


# ==========================================================================
#  Record-level screening beyond clipping and gross amplitude
# ==========================================================================
def _isolated_spike(x: np.ndarray, factor: float = 20.0) -> bool:
    """A one- or two-sample glitch: a jump far larger than anything else.

    An earthquake arrival is impulsive but it is followed by a coda of jumps of
    similar size; a telemetry glitch is a single excursion out and straight
    back.  Flag when the largest first difference is ``factor`` times the
    largest difference found away from it (outside +-5 samples).
    """
    x = np.asarray(x, dtype=float)
    if x.size < 50 or not np.isfinite(x).all():
        return False
    d = np.abs(np.diff(x))
    i = int(np.argmax(d))
    rest = np.concatenate([d[:max(i - 5, 0)], d[i + 6:]])
    if rest.size == 0 or rest.max() <= 0:
        return False
    return bool(d[i] > factor * rest.max())


def _flat_fraction(x: np.ndarray) -> float:
    """Fraction of samples that do not change from the previous one.

    Zero-filled gaps, a dead channel and a telemetry drop-out all show up as
    long runs of identical values -- which a real broadband never produces.
    """
    x = np.asarray(x)
    if x.size < 2:
        return 1.0
    return float(np.mean(np.diff(x) == 0))


def screen_records(raw_stream, traces, p_times: Dict[str, float],
                   windows: Dict[str, Tuple[float, float]],
                   band: Tuple[float, float],
                   min_snr: float = 3.0,
                   max_flat: float = 0.05, inventory=None) -> Tuple[Dict[str, str], Dict[str, Tuple[bool, bool, bool]]]:
    """Problems a least-squares waveform fit cannot survive, record by record.

    Parameters
    ----------
    raw_stream
        The stream before any correction (for gaps, glitches, mislabels).
    traces
        Prepared :class:`~modules.mtinv.inversion.TraceData` (displacement, NED).
    p_times
        Predicted P travel time per station, seconds after the origin.
    windows
        The fitting window per station, ``(t0, t1)`` seconds after the origin.
    band
        The inversion band; the signal-to-noise ratio is measured in it.

    Returns ``(stations_off, components_off)``:
    ``stations_off`` maps station -> reason for dropping the whole station;
    ``components_off`` maps station -> (N, E, Z) flags to keep, for problems
    confined to one component.
    """
    from modules.mtinv.inversion import bandpass

    off: Dict[str, str] = {}
    comp_keep: Dict[str, Tuple[bool, bool, bool]] = {}
    role = {"N": 0, "1": 0, "E": 1, "2": 1, "Z": 2, "3": 2}

    # ---- raw-stream tests -------------------------------------------------
    spikes: Dict[str, List[str]] = {}
    by_sta: Dict[str, List[Any]] = {}
    for tr in raw_stream or []:
        by_sta.setdefault(str(tr.stats.station), []).append(tr)
    for sta, trs in by_sta.items():
        ids = [t.id for t in trs]
        if len(ids) != len(set(ids)):
            off.setdefault(sta, "the record is split into pieces (gaps or overlaps)")
        # the same samples under two different component codes = mislabelled
        seen = {}
        for t in trs:
            try:
                key = (len(t.data), float(np.asarray(t.data[: min(200, len(t.data))], float).sum()),
                       float(np.max(np.abs(t.data))))
            except ValueError:
                continue
            c = str(t.stats.channel)[-1:]
            if _isolated_spike(t.data) and c.upper() in role:
                k = comp_keep.get(sta, (True, True, True))
                k = list(k); k[role[c.upper()]] = False
                comp_keep[sta] = tuple(k)
                spikes.setdefault(sta, []).append(f"{t.stats.channel} has an isolated spike (glitch)")
            if key in seen and seen[key] != c and inventory is None:
                off.setdefault(sta, f"identical samples labelled {seen[key]} and {c} "
                                    f"-- components are mislabelled in one sensor set "
                                    f"and no StationXML gives their true orientation")
            seen.setdefault(key, c)

    # ---- prepared-trace tests ---------------------------------------------
    for t in traces or []:
        sta = t.station
        data = np.asarray(t.data, dtype=float)
        keep = list(getattr(t, "use_components", (True, True, True)))
        bad_comp = []
        for c in range(3):
            x = data[:, c]
            if not np.isfinite(x).all() or np.std(x) == 0:
                keep[c] = False
                bad_comp.append(f"{'NEZ'[c]} dead")
                continue
            if _flat_fraction(x) > max_flat:
                keep[c] = False
                bad_comp.append(f"{'NEZ'[c]} has {100 * _flat_fraction(x):.0f} % flat samples (gaps/dropouts)")
        for c, k in enumerate(comp_keep.get(sta, (True, True, True))):
            if not k:
                keep[c] = False
        bad_comp += spikes.get(sta, [])
        if not any(keep):
            off.setdefault(sta, "; ".join(bad_comp) or "no usable component")
        elif bad_comp:
            comp_keep[sta] = tuple(keep)

        # record must cover the fitting window
        win = windows.get(sta)
        if win:
            t_first = float(t.start_offset_s)
            t_last = t_first + (data.shape[0] - 1) * float(t.dt)
            covered = max(0.0, min(t_last, win[1]) - max(t_first, win[0]))
            if covered < 0.8 * (win[1] - win[0]):
                off.setdefault(sta, f"the record covers only {covered:.0f} s of the "
                                    f"{win[1] - win[0]:.0f} s fitting window")

        # long-period signal-to-noise in the inversion band
        tp = p_times.get(sta)
        if tp is not None and np.isfinite(tp) and win:
            try:
                f = bandpass(data, float(t.dt), band, 3, True)
            except Exception:
                continue
            tt = float(t.start_offset_s) + np.arange(f.shape[0]) * float(t.dt)
            pre = (tt < tp - 5.0)
            sig = (tt >= win[0]) & (tt <= win[1])
            # the filter's own edge transient is not noise: skip the first 1/band_low/2
            pre &= tt > float(t.start_offset_s) + 0.5 / max(float(band[0]), 1e-3)
            if pre.sum() > 20 and sig.sum() > 20:
                noise = float(np.sqrt(np.mean(f[pre] ** 2)))
                signal = float(np.max(np.abs(f[sig])))
                if noise > 0 and signal / noise < min_snr:
                    off.setdefault(sta, f"signal-to-noise {signal / noise:.1f} in "
                                        f"{band[0]:g}-{band[1]:g} Hz (needs >= {min_snr:g}) "
                                        f"-- noise, coda of another event, or no signal")
    return off, comp_keep
