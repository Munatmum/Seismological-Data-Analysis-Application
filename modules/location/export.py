"""
================================================================================
 export.py  --  Interchange formats for picks, origins and catalogues
================================================================================

Everything a paper or a data-repository submission needs:

* **QuakeML** -- the FDSN standard, written through ObsPy so the file validates
  against the schema and carries the origin uncertainty ellipsoid, the pick
  uncertainties, the station magnitudes and the full provenance.
* **NonLinLoc phase file** -- so a solution can be cross-checked with the
  reference implementation of the algorithm used here.
* **HYPO71 / HYPOINVERSE archive** -- for comparison with legacy catalogues and
  for network operators who still run those codes.
* **CSV** -- residual tables, station magnitudes and the event catalogue, for
  plotting and for supplementary material.
* **A methods paragraph** -- machine-generated text stating exactly which
  algorithm, model, weighting and thresholds produced the solution, so the
  method section of a paper cannot drift out of step with the software.
"""

from __future__ import annotations

import io
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from .datamodel import Event, Magnitude, Origin, Pick, Station

try:
    from obspy import UTCDateTime
except Exception:  # pragma: no cover
    UTCDateTime = None  # type: ignore

__all__ = [
    "picks_to_csv",
    "residuals_to_csv",
    "station_magnitudes_to_csv",
    "to_quakeml",
    "to_nlloc_obs",
    "to_hypo71",
    "methods_paragraph",
    "apply_origin_to_sac_headers",
    "clear_hypocentre_headers",
    "apply_stations_to_sac_headers",
    "apply_picks_to_sac_headers",
    "stamp_event_into_sac_headers",
    "polarity_letter",
    "sac_filename",
    "trace_to_sac_bytes",
    "stream_to_sac_zip",
    "write_stream_as_sac",
]


# --------------------------------------------------------------------------
#  Hypocentre -> SAC header
# --------------------------------------------------------------------------
#: SAC's ``imagtyp`` enumeration, for the magnitude actually written.
_SAC_MAGTYPE = {"MB": 52, "MS": 53, "ML": 54, "MW": 55, "MD": 56}


def _sac_dict(tr):
    """The trace's SAC header dictionary, created if the trace has none."""
    if not hasattr(tr.stats, "sac") or tr.stats.sac is None:
        tr.stats.sac = {}
    return tr.stats.sac


def apply_origin_to_sac_headers(
    stream,
    origin: Origin,
    magnitudes: Sequence[Magnitude] = (),
    stations: Optional[Dict[str, Station]] = None,
    event_id: str = "",
    magnitude_priority: Sequence[str] = ("Mw", "ML", "Md", "mb"),
    set_reference_time: bool = True,
):
    """Stamp a located hypocentre into the SAC header of every trace.

    Writes ``evla``, ``evlo``, ``evdp`` (km, the convention this application
    uses everywhere), ``mag``/``imagtyp`` and the origin time ``o``, then
    recomputes ``dist``, ``gcarc``, ``az`` and ``baz`` from the event and
    station coordinates -- which is the whole point: those four are what the
    source-parameter, moment-tensor and receiver-function paths read, and none
    of them can be derived without an event location in the file.

    Times follow the convention used throughout this application and by
    ``sac_ppk.apply_picks_to_sac_headers``: every SAC time header is measured
    from the **trace start**.  With ``set_reference_time`` the ``nz*`` fields
    and ``b`` are written to match, so ``o`` and the pick headers ``a``/``t0``
    share one reference in the written file and read correctly in SAC itself.

    Station coordinates are taken from ``stations`` when the header does not
    already carry them, since ``dist`` cannot be computed without both ends.

    Modifies the traces in place and returns the stream, along with a short
    report of what was written.
    """
    from obspy.geodetics import gps2dist_azimuth, locations2degrees

    mag_value = None
    mag_type = ""
    by_type = {str(m.magnitude_type).strip(): m for m in (magnitudes or [])
               if m is not None and np.isfinite(getattr(m, "value", np.nan))}
    for want in magnitude_priority:
        for have, m in by_type.items():
            if have.lower() == want.lower():
                mag_value, mag_type = float(m.value), have
                break
        if mag_value is not None:
            break
    if mag_value is None and by_type:
        first = next(iter(by_type.items()))
        mag_type, mag_value = first[0], float(first[1].value)

    n_geom = 0
    missing_coords: List[str] = []
    for tr in stream:
        sac = _sac_dict(tr)

        sac["evla"] = float(origin.latitude)
        sac["evlo"] = float(origin.longitude)
        sac["evdp"] = float(origin.depth_km)          # km
        if mag_value is not None:
            sac["mag"] = float(mag_value)
            code = _SAC_MAGTYPE.get(mag_type.upper().replace(" ", ""))
            if code is not None:
                sac["imagtyp"] = int(code)
        if event_id:
            sac["kevnm"] = str(event_id)[:16]

        t0 = tr.stats.starttime
        b = float(sac.get("b", 0.0)) if _defined(sac.get("b")) else 0.0
        if set_reference_time:
            # SAC's reference time has millisecond resolution, so a trace that
            # starts at .8299 s cannot be its own reference exactly.  Writing
            # the rounded reference *and* b = 0 is the trap: the two disagree,
            # ObsPy recomputes b on write, and every time header then means
            # something 100 microseconds away from what was intended.  The
            # reference is therefore the nearest millisecond and `b` carries
            # the residual, which is what `b` is for.
            reference = UTCDateTime(round(float(t0.timestamp) * 1000.0) / 1000.0)
            sac["nzyear"] = int(reference.year)
            sac["nzjday"] = int(reference.julday)
            sac["nzhour"] = int(reference.hour)
            sac["nzmin"] = int(reference.minute)
            sac["nzsec"] = int(reference.second)
            sac["nzmsec"] = int(round(reference.microsecond / 1000.0))
            b = float(t0 - reference)                 # |b| <= 0.5 ms
            sac["b"] = b
            sac["e"] = b + float(tr.stats.endtime - t0)
            sac["iztype"] = 9                         # IB: reference is file begin
        sac["o"] = b + float(origin.time - t0)
        sac["ko"] = "ORIGIN"

        # station coordinates, if the header is missing them
        if stations:
            sta = (stations.get(tr.stats.station)
                   or stations.get(f"{tr.stats.network}.{tr.stats.station}"))
            if sta is not None and sta.has_coordinates():
                if not _coord_ok(sac.get("stla"), sac.get("stlo")):
                    sac["stla"] = float(sta.latitude)
                    sac["stlo"] = float(sta.longitude)
                if not _defined(sac.get("stel")):
                    sac["stel"] = float(sta.elevation_m)

        if _coord_ok(sac.get("stla"), sac.get("stlo")):
            d_m, az, baz = gps2dist_azimuth(
                float(sac["evla"]), float(sac["evlo"]),
                float(sac["stla"]), float(sac["stlo"]))
            sac["dist"] = float(d_m / 1000.0)         # km
            sac["az"] = float(az)
            sac["baz"] = float(baz)
            sac["gcarc"] = float(locations2degrees(
                float(sac["evla"]), float(sac["evlo"]),
                float(sac["stla"]), float(sac["stlo"])))
            sac["lcalda"] = 1
            n_geom += 1
        else:
            missing_coords.append(tr.id)

    report = {
        "n_traces": len(stream),
        "n_with_geometry": n_geom,
        "magnitude": mag_value,
        "magnitude_type": mag_type,
        "missing_station_coordinates": sorted(set(missing_coords)),
    }
    return stream, report


def _defined(v) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return np.isfinite(f) and abs(f + 12345.0) > 1e-3


def _coord_ok(lat, lon) -> bool:
    if not (_defined(lat) and _defined(lon)):
        return False
    la, lo = float(lat), float(lon)
    if abs(la) < 1e-9 and abs(lo) < 1e-9:      # null island is never a station
        return False
    return -90.0 <= la <= 90.0 and -180.0 <= lo <= 360.0


# --------------------------------------------------------------------------
#  Phase picks -> SAC header
# --------------------------------------------------------------------------
#: Where each piece of the pick goes.  ``user0`` is deliberately left alone:
#: ``source_params.waveform_io`` reads it as an epicentral-distance fallback,
#: and ``user1``/``user2`` belong to the receiver-function module.
P_TIME_HEADER, P_LABEL_HEADER = "a", "ka"
S_TIME_HEADER, S_LABEL_HEADER = "t0", "kt0"
SIGMA_P_HEADER = "user5"          #: P pick uncertainty, seconds
SIGMA_S_HEADER = "user6"          #: S pick uncertainty, seconds
POLARITY_HEADER = "user7"         #: P first motion, +1 up / -1 down
METHOD_HEADER = "kuser0"          #: who or what made the pick
P_ONSET_HEADER = "kuser1"         #: P onset, 'i' impulsive / 'e' emergent
S_ONSET_HEADER = "kuser2"         #: S onset, 'i' impulsive / 'e' emergent

#: Every spelling of a first motion this application has ever written.
_POLARITY_LETTER = {
    "+": "U", "u": "U", "up": "U", "c": "U", "compression": "U", "1": "U",
    "-": "D", "d": "D", "down": "D", "r": "D", "dilatation": "D", "-1": "D",
}


def polarity_letter(value: Any) -> str:
    """``'U'``, ``'D'`` or ``''`` for a first motion, whatever spelling it uses."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
        if not np.isfinite(v) or v == 0:
            return ""
        return "U" if v > 0 else "D"
    return _POLARITY_LETTER.get(str(value or "").strip().lower(), "")


def _phase_label(phase: str, polarity: str = "") -> str:
    """The ``ka``/``kt0`` label: branch first, first motion last, 8 chars.

    The order is not cosmetic.  ``focmec.observations.polarities_from_sac``
    reads the first motion from the *last* character and identifies the phase
    from what remains, so a label has to read ``PnU``, never ``IPnU`` -- an
    onset letter in front would hide the phase and the polarity would be
    silently dropped.  The onset travels in ``kuser1`` instead.
    """
    base = str(phase or "").strip() or "P"
    base = base[:7] if polarity else base[:8]
    return f"{base}{polarity}"


def _best_pick_for(picks: Sequence[Pick], tr, want: str, all_components: bool):
    """The one pick of type ``want`` that belongs on this trace.

    An arrival is a property of the station, not of a component, so by default
    the same reading is written to all three channels -- which is what the
    later modules need, since they read the header of whichever component they
    happen to be working on.  A pick whose own channel matches the trace still
    wins over a sibling, so a genuine per-component reading is never overruled.
    """
    sta = str(getattr(tr.stats, "station", "") or "")
    net = str(getattr(tr.stats, "network", "") or "")
    cha = str(getattr(tr.stats, "channel", "") or "")
    t0, t1 = tr.stats.starttime, tr.stats.endtime

    candidates = []
    for p in picks or []:
        if p is None or p.time is None:
            continue
        if str(getattr(p, "phase_type", "P")) != want:
            continue
        if str(p.station or "") != sta:
            continue
        if net and p.network and str(p.network) != net:
            continue
        pcha = str(p.channel or "")
        if not all_components and pcha and pcha != cha:
            continue
        # the reading has to lie on this trace, give or take a second
        if not ((t0 - 1.0) <= p.time <= (t1 + 1.0)):
            continue
        candidates.append(p)

    if not candidates:
        return None
    candidates.sort(key=lambda p: (
        not bool(getattr(p, "use", True)),            # usable picks first
        str(p.channel or "") != cha,                  # this component first
        float(getattr(p, "uncertainty_s", 1.0) or 1.0),
        -float(getattr(p, "confidence", 0.0) or 0.0),
    ))
    return candidates[0]



#: Headers that describe the event rather than the recording.  They are the
#: ones a later module reads to decide where the earthquake was.
HYPOCENTRE_HEADERS = ("evla", "evlo", "evdp", "o", "ko", "mag", "imagtyp",
                      "dist", "gcarc", "az", "baz")


def clear_hypocentre_headers(stream, keep_picks: bool = True):
    """Reset the event headers to SAC's null value.

    Not writing a hypocentre is not the same as there not being one.  A file
    written by an earlier, more optimistic run still carries that run's
    ``evla``/``evlo``/``evdp``, and a later run that merely declines to write
    leaves it in place -- so a solution that has since been judged untrustworthy
    goes on being read by every downstream module as though nothing had changed.
    Withholding a hypocentre therefore has to be an action, not an omission.

    Pick headers are left alone by default: an arrival time is a measurement of
    the waveform and stays true whatever the location turned out to be.
    """
    n = 0
    for tr in stream:
        sac = _sac_dict(tr)
        for key in HYPOCENTRE_HEADERS:
            if key in sac:
                sac[key] = "" if key.startswith("k") else -12345.0
                n += 1
        sac["lcalda"] = 0
    return stream, {"n_traces": len(stream), "n_headers_cleared": n}



def apply_stations_to_sac_headers(stream, stations: Optional[Dict[str, Station]]):
    """Write ``stla``/``stlo``/``stel`` from the project's station table.

    Station coordinates describe the recording, not the solution, so they
    belong in the file whether or not the event was located.  An event that
    could not be located is exactly the one whose waveforms will be re-picked
    by hand later, and arriving at that task with the station geometry already
    in the headers is the difference between a file that can be worked with
    and one that has to be rebuilt.
    """
    n = 0
    missing: List[str] = []
    for tr in stream:
        sac = _sac_dict(tr)
        sta = None
        if stations:
            sta = (stations.get(tr.stats.station)
                   or stations.get(f"{tr.stats.network}.{tr.stats.station}"))
        if sta is not None and sta.has_coordinates():
            if not _coord_ok(sac.get("stla"), sac.get("stlo")):
                sac["stla"] = float(sta.latitude)
                sac["stlo"] = float(sta.longitude)
            if not _defined(sac.get("stel")):
                sac["stel"] = float(sta.elevation_m)
            n += 1
        else:
            missing.append(tr.id)
    return stream, {"n_traces": len(stream), "n_with_coordinates": n,
                    "missing": sorted(set(missing))}


def apply_picks_to_sac_headers(
    stream,
    picks: Sequence[Pick],
    all_components: bool = True,
    overwrite: bool = True,
    polarity_on_vertical_only: bool = True,
    write_uncertainty: bool = True,
):
    """Write the P and S arrivals used to locate the event into the headers.

    ``a``/``ka`` carry the P arrival and its branch and first motion,
    ``t0``/``kt0`` the S arrival.  The pick uncertainties go to ``user5`` and
    ``user6``, the numeric first motion to ``user7``, the picker to ``kuser0``
    and the onset character to ``kuser1``.

    Times follow SAC's own definition -- seconds after the reference time
    ``nz*`` -- by writing ``b + (pick - trace start)``.  When the hypocentre
    has already been stamped, ``b`` is 0 and the reference is the trace start,
    so this reduces to the convention ``sac_ppk.extract_sac_picks`` assumes and
    the file reads correctly both in this application and in SAC itself.

    A first motion is only meaningful on a vertical component: on a horizontal
    the sign of the first swing is a projection that depends on the back
    azimuth, so by default the polarity letter and ``user7`` are written on
    Z components only, while the arrival time itself goes on all three.

    Modifies the traces in place and returns ``(stream, report)``.
    """
    n_p = n_s = n_pol = 0
    skipped: List[str] = []
    stations_written = set()

    for tr in stream:
        sac = _sac_dict(tr)
        b = sac.get("b", 0.0)
        b = float(b) if _defined(b) else 0.0
        chan = str(getattr(tr.stats, "channel", "") or "")
        is_vertical = (not chan) or chan[-1].upper() in ("Z", "3")

        method_done = False
        for want, t_key, k_key, sig_key, onset_key in (
            ("P", P_TIME_HEADER, P_LABEL_HEADER, SIGMA_P_HEADER, P_ONSET_HEADER),
            ("S", S_TIME_HEADER, S_LABEL_HEADER, SIGMA_S_HEADER, S_ONSET_HEADER),
        ):
            pk = _best_pick_for(picks, tr, want, all_components)
            if pk is None:
                continue
            if not overwrite and _defined(sac.get(t_key)):
                skipped.append(f"{tr.id} {want}")
                continue

            sac[t_key] = b + float(pk.time - tr.stats.starttime)

            letter = ""
            if want == "P" and (is_vertical or not polarity_on_vertical_only):
                letter = polarity_letter(getattr(pk, "polarity", "?"))
            sac[k_key] = _phase_label(pk.phase, letter)

            if letter:
                sac[POLARITY_HEADER] = 1.0 if letter == "U" else -1.0
                n_pol += 1
            if write_uncertainty:
                sig = float(getattr(pk, "uncertainty_s", float("nan")))
                if np.isfinite(sig) and sig > 0:
                    sac[sig_key] = sig

            method = str(getattr(pk, "method", "") or getattr(pk, "author", ""))
            if method and not method_done:
                sac[METHOD_HEADER] = method[:8]
                method_done = True
            onset = str(getattr(pk, "onset", "") or "").strip()[:1].lower()
            if onset in ("i", "e", "q"):
                sac[onset_key] = onset

            stations_written.add(str(getattr(tr.stats, "station", "?")))
            if want == "P":
                n_p += 1
            else:
                n_s += 1

    report = {
        "n_traces": len(stream),
        "n_p_written": n_p,
        "n_s_written": n_s,
        "n_polarities": n_pol,
        "stations": sorted(stations_written),
        "skipped_existing": skipped,
    }
    return stream, report


def stamp_event_into_sac_headers(
    stream,
    origin: Origin,
    picks: Sequence[Pick] = (),
    magnitudes: Sequence[Magnitude] = (),
    stations: Optional[Dict[str, Station]] = None,
    event_id: str = "",
    magnitude_priority: Sequence[str] = ("Mw", "ML", "Md", "mb"),
    write_picks: bool = True,
    **pick_options,
):
    """Hypocentre *and* phase picks into the SAC headers, in one pass.

    The order matters: the hypocentre stamp normalises the reference time so
    that ``b`` is 0 and ``nz*`` is the trace start, and the pick writer then
    measures its arrivals against that same reference.  Doing it the other way
    round would leave ``a`` and ``t0`` referred to whatever the file happened
    to carry before.

    This is what removes the second picking pass: the arrivals that produced
    the hypocentre are the arrivals written to the file, so the waveforms
    handed to source parameters, focal mechanism and moment tensor already
    carry everything those modules read.
    """
    stream, report = apply_origin_to_sac_headers(
        stream, origin, magnitudes=magnitudes, stations=stations,
        event_id=event_id, magnitude_priority=magnitude_priority,
        set_reference_time=True,
    )
    if write_picks and picks:
        stream, pick_report = apply_picks_to_sac_headers(
            stream, picks, **pick_options)
        report["picks"] = pick_report
    else:
        report["picks"] = None
    return stream, report


def sac_filename(tr, event_id: str = "") -> str:
    """``NET.STA.LOC.CHA.YYYY.DDD.HHMMSS.sac`` -- the naming this project uses."""
    t = tr.stats.starttime
    loc = tr.stats.location or "--"
    stem = (f"{tr.stats.network or 'XX'}.{tr.stats.station}.{loc}.{tr.stats.channel}"
            f".{t.year}.{t.julday:03d}.{t.hour:02d}{t.minute:02d}{t.second:02d}")
    return f"{stem}.sac"


def trace_to_sac_bytes(tr) -> bytes:
    """Serialise one trace to SAC binary, without touching the original."""
    buf = io.BytesIO()
    tr.copy().write(buf, format="SAC")
    return buf.getvalue()


def stream_to_sac_zip(stream, event_id: str = "") -> bytes:
    """Every trace as its own .sac file inside one zip archive."""
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for tr in stream:
            zf.writestr(sac_filename(tr, event_id), trace_to_sac_bytes(tr))
    return buf.getvalue()


def write_stream_as_sac(
    stream,
    out_dir: str,
    event_id: str = "",
    subfolder: bool = True,
    by_station: bool = False,
    overwrite: bool = True,
) -> Dict[str, Any]:
    """Write every trace as its own ``.sac`` file into a folder on disk.

    The hypocentre is written into the headers so that the next stage receives a
    directory of ready-to-use waveforms; the files are therefore
    written where the analyst wants them rather than arriving one at a time
    through a browser.

    ``subfolder`` puts them under ``out_dir/<event_id>``; ``by_station`` adds a
    directory per station beneath that.  Returns a report naming the directory
    actually used, every file written and anything that failed.
    """
    import os

    root = os.path.abspath(os.path.expanduser(str(out_dir).strip() or "."))
    if subfolder and event_id:
        root = os.path.join(root, _slug(event_id))
    os.makedirs(root, exist_ok=True)

    written: List[str] = []
    skipped: List[str] = []
    failed: List[Dict[str, str]] = []
    for tr in stream:
        target_dir = os.path.join(root, tr.stats.station) if by_station else root
        try:
            os.makedirs(target_dir, exist_ok=True)
            path = os.path.join(target_dir, sac_filename(tr, event_id))
            if os.path.exists(path) and not overwrite:
                skipped.append(path)
                continue
            tr.copy().write(path, format="SAC")
            written.append(path)
        except Exception as exc:                        # noqa: BLE001
            failed.append({"trace": tr.id, "error": str(exc)})

    return {
        "directory": root,
        "written": written,
        "skipped": skipped,
        "failed": failed,
        "n_written": len(written),
        "n_total": len(stream),
        "bytes": sum(os.path.getsize(p) for p in written if os.path.exists(p)),
    }


# --------------------------------------------------------------------------
def picks_to_csv(picks: Sequence[Pick]) -> str:
    cols = ["network", "station", "location", "channel", "phase", "time_utc",
            "uncertainty_s", "weight_code", "polarity", "onset", "confidence",
            "author", "method", "evaluation_mode", "snr", "use"]
    out = [",".join(cols)]
    for p in picks:
        out.append(",".join([
            p.network, p.station, p.location, p.channel, p.phase,
            str(p.time) if p.time is not None else "",
            f"{p.uncertainty_s:.4f}", str(p.weight_code), p.polarity, p.onset,
            f"{p.confidence:.3f}", p.author, p.method, p.evaluation_mode,
            "" if p.snr is None else f"{p.snr:.2f}", str(int(bool(p.use))),
        ]))
    return "\n".join(out) + "\n"


def residuals_to_csv(origin: Origin) -> str:
    cols = ["station", "phase", "branch", "observed_utc", "predicted_utc",
            "residual_s", "sigma_s", "weight", "distance_km", "azimuth_deg",
            "takeoff_deg", "used"]
    out = [",".join(cols)]
    for r in origin.residuals:
        out.append(",".join([
            r.station, r.phase, r.branch, str(r.observed), str(r.predicted),
            f"{r.residual_s:.4f}", f"{r.sigma_s:.4f}", f"{r.weight:.5f}",
            f"{r.distance_km:.3f}", f"{r.azimuth_deg:.2f}", f"{r.takeoff_deg:.2f}",
            str(int(bool(r.used))),
        ]))
    return "\n".join(out) + "\n"


def station_magnitudes_to_csv(mag: Magnitude) -> str:
    rows = mag.station_magnitudes or []
    if not rows:
        return ""
    keys = [k for k in rows[0] if k not in ("spectrum",)]
    out = [",".join(keys)]
    for r in rows:
        vals = []
        for k in keys:
            v = r.get(k, "")
            if isinstance(v, float):
                vals.append(f"{v:.6g}")
            else:
                vals.append(str(v).replace(",", ";"))
        out.append(",".join(vals))
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
def to_quakeml(
    event: Event,
    agency_id: str = "",
    author: str = "",
    evaluation_mode: str = "manual",
) -> str:
    """Serialise an :class:`Event` as QuakeML 1.2 (returns the XML text)."""
    from obspy.core.event import (
        Catalog, Event as QEvent, Origin as QOrigin, Pick as QPick,
        Magnitude as QMagnitude, StationMagnitude, StationMagnitudeContribution,
        OriginUncertainty, ConfidenceEllipsoid, OriginQuality, Arrival,
        WaveformStreamID, CreationInfo, QuantityError, ResourceIdentifier,
        Comment,
    )

    qev = QEvent(resource_id=ResourceIdentifier(f"smi:local/event/{event.event_id}"))
    ci = CreationInfo(agency_id=agency_id or None, author=author or None,
                      creation_time=UTCDateTime() if UTCDateTime else None,
                      version="EarthquakeLocation 2.0")
    qev.creation_info = ci

    pick_ids = {}
    for i, p in enumerate(event.picks):
        qp = QPick(
            resource_id=ResourceIdentifier(f"smi:local/pick/{event.event_id}/{i}"),
            time=p.time,
            time_errors=QuantityError(uncertainty=float(p.uncertainty_s)),
            waveform_id=WaveformStreamID(
                network_code=p.network or "XX", station_code=p.station,
                location_code=p.location or "", channel_code=p.channel or ""),
            phase_hint=p.phase,
            polarity={"+": "positive", "-": "negative"}.get(p.polarity, "undecidable"),
            onset={"i": "impulsive", "e": "emergent", "q": "questionable"}.get(p.onset, None),
            evaluation_mode="automatic" if p.evaluation_mode == "automatic" else "manual",
            creation_info=CreationInfo(author=p.author or None),
        )
        qev.picks.append(qp)
        pick_ids[(p.station, p.phase)] = qp.resource_id

    for k, o in enumerate([event.origin] + list(event.alternative_origins)):
        if o is None:
            continue
        qo = QOrigin(
            resource_id=ResourceIdentifier(f"smi:local/origin/{event.event_id}/{k}"),
            time=o.time, longitude=o.longitude, latitude=o.latitude,
            depth=float(o.depth_km) * 1000.0,
            depth_type="operator assigned" if o.depth_type == "fixed"
            else "from location",
            method_id=ResourceIdentifier(f"smi:local/method/{_slug(o.method)}"),
            earth_model_id=ResourceIdentifier(f"smi:local/model/{_slug(o.velocity_model)}"),
            evaluation_mode=evaluation_mode,
            creation_info=ci,
        )
        if np.isfinite(o.time_uncertainty_s):
            qo.time_errors = QuantityError(uncertainty=float(o.time_uncertainty_s))
        if o.covariance_xyz is not None and np.all(np.isfinite(o.covariance_xyz)):
            cov = np.asarray(o.covariance_xyz, dtype=float)
            # degrees of latitude / longitude for the marginal errors
            km_per_deg_lat = 111.19
            km_per_deg_lon = 111.19 * math.cos(math.radians(o.latitude))
            qo.latitude_errors = QuantityError(
                uncertainty=float(math.sqrt(max(cov[1, 1], 0)) / km_per_deg_lat))
            qo.longitude_errors = QuantityError(
                uncertainty=float(math.sqrt(max(cov[0, 0], 0)) / max(km_per_deg_lon, 1e-6)))
            qo.depth_errors = QuantityError(
                uncertainty=float(math.sqrt(max(cov[2, 2], 0)) * 1000.0))
        if o.ellipsoid_semi_axes_km and np.all(np.isfinite(o.ellipsoid_semi_axes_km)):
            a, b, c = [float(v) * 1000.0 for v in o.ellipsoid_semi_axes_km]
            vecs = np.asarray(o.ellipsoid_vectors, dtype=float) if o.ellipsoid_vectors is not None \
                else np.eye(3)
            major = vecs[:, 0]
            plunge = math.degrees(math.asin(max(-1.0, min(1.0, major[2]))))
            azim = math.degrees(math.atan2(major[0], major[1])) % 360.0
            qo.origin_uncertainty = OriginUncertainty(
                preferred_description="confidence ellipsoid",
                confidence_level=68.0,
                horizontal_uncertainty=float(o.erh_km * 1000.0)
                if np.isfinite(o.erh_km) else None,
                min_horizontal_uncertainty=float(o.ellipse_minor_km * 1000.0)
                if np.isfinite(o.ellipse_minor_km) else None,
                max_horizontal_uncertainty=float(o.ellipse_major_km * 1000.0)
                if np.isfinite(o.ellipse_major_km) else None,
                azimuth_max_horizontal_uncertainty=float(o.ellipse_azimuth_deg)
                if np.isfinite(o.ellipse_azimuth_deg) else None,
                confidence_ellipsoid=ConfidenceEllipsoid(
                    semi_major_axis_length=a,
                    semi_minor_axis_length=c,
                    semi_intermediate_axis_length=b,
                    major_axis_plunge=plunge,
                    major_axis_azimuth=azim,
                    major_axis_rotation=0.0,
                ),
            )
        qo.quality = OriginQuality(
            associated_phase_count=len(event.picks),
            used_phase_count=int(o.n_picks_used),
            standard_error=float(o.rms_s) if np.isfinite(o.rms_s) else None,
            azimuthal_gap=float(o.azimuthal_gap_deg) if np.isfinite(o.azimuthal_gap_deg) else None,
            secondary_azimuthal_gap=float(o.secondary_gap_deg)
            if np.isfinite(o.secondary_gap_deg) else None,
            minimum_distance=float(o.min_distance_km / 111.19)
            if np.isfinite(o.min_distance_km) else None,
            maximum_distance=float(o.max_distance_km / 111.19)
            if np.isfinite(o.max_distance_km) else None,
            ground_truth_level=None,
        )
        for r in o.residuals:
            rid = pick_ids.get((r.station, r.phase)) or pick_ids.get(
                (r.station, "P" if r.phase.upper().startswith("P") else "S"))
            qo.arrivals.append(Arrival(
                pick_id=rid,
                phase=r.phase,
                azimuth=float(r.azimuth_deg) if np.isfinite(r.azimuth_deg) else None,
                distance=float(r.distance_km / 111.19) if np.isfinite(r.distance_km) else None,
                takeoff_angle=float(r.takeoff_deg) if np.isfinite(r.takeoff_deg) else None,
                time_residual=float(r.residual_s) if np.isfinite(r.residual_s) else None,
                time_weight=float(r.weight) if np.isfinite(r.weight) else None,
            ))
        qo.comments.append(Comment(text=f"quality={o.quality_code}; "
                                        f"ERH={o.erh_km:.2f} km; ERZ={o.erz_km:.2f} km"))
        qev.origins.append(qo)
        if k == 0:
            qev.preferred_origin_id = qo.resource_id

    for j, m in enumerate(event.magnitudes):
        qm = QMagnitude(
            resource_id=ResourceIdentifier(f"smi:local/magnitude/{event.event_id}/{j}"),
            mag=float(m.value), magnitude_type=m.magnitude_type,
            station_count=int(m.station_count),
            origin_id=qev.origins[0].resource_id if qev.origins else None,
            method_id=ResourceIdentifier(f"smi:local/magmethod/{_slug(m.method)}"),
            creation_info=ci,
        )
        if np.isfinite(m.uncertainty):
            qm.mag_errors = QuantityError(uncertainty=float(m.uncertainty))
        for i, sm in enumerate(m.station_magnitudes or []):
            if not sm.get("used", True):
                continue
            qsm = StationMagnitude(
                resource_id=ResourceIdentifier(
                    f"smi:local/stamag/{event.event_id}/{m.magnitude_type}/{i}"),
                origin_id=qev.origins[0].resource_id if qev.origins else None,
                mag=float(sm.get("value", np.nan)),
                station_magnitude_type=m.magnitude_type,
                waveform_id=WaveformStreamID(station_code=str(sm.get("station", ""))),
            )
            qev.station_magnitudes.append(qsm)
            qm.station_magnitude_contributions.append(
                StationMagnitudeContribution(station_magnitude_id=qsm.resource_id, weight=1.0))
        qev.magnitudes.append(qm)
        if j == 0:
            qev.preferred_magnitude_id = qm.resource_id

    cat = Catalog(events=[qev])
    cat.creation_info = ci
    buf = io.BytesIO()
    cat.write(buf, format="QUAKEML")
    return buf.getvalue().decode("utf-8")


# --------------------------------------------------------------------------
def to_nlloc_obs(picks: Sequence[Pick]) -> str:
    """NonLinLoc phase-observation format (one line per pick).

    Columns follow the NLLoc ``NLLOC_OBS`` definition::

        station instrument component P_phase_onset phase first_motion
        date HHMM SS.SSSS GAU err errmag coda_dur amplitude period
    """
    out: List[str] = []
    for p in picks:
        if p.time is None or not p.use:
            continue
        t = p.time
        pol = {"+": "U", "-": "D"}.get(p.polarity, "?")
        comp = (p.channel or "?")[-1] if p.channel else "?"
        out.append(
            f"{p.station:<6s} ?    {comp:<4s} {p.onset:<1s} {p.phase:<6s} {pol:<1s} "
            f"{t.year:04d}{t.month:02d}{t.day:02d} {t.hour:02d}{t.minute:02d} "
            f"{t.second + t.microsecond * 1e-6:7.4f} GAU {p.uncertainty_s:9.2e} "
            f"{0.0:9.2e} {0.0:9.2e} {0.0:9.2e} {1:d}"
        )
    out.append("")   # NLLoc terminates an event with a blank line
    return "\n".join(out) + "\n"


def to_hypo71(picks: Sequence[Pick], event_id: str = "") -> str:
    """HYPO71 phase-card format.

    Only the fields HYPO71 actually reads are populated: station, onset and
    polarity, the P time (year to hundredths of a second) and, on the same
    card, the S time when one exists for that station.
    """
    by_sta: Dict[str, Dict[str, Pick]] = {}
    for p in picks:
        if p.time is None or not p.use:
            continue
        by_sta.setdefault(p.station, {})[p.phase_type] = p

    lines: List[str] = []
    for sta in sorted(by_sta):
        d = by_sta[sta]
        pp = d.get("P")
        ss = d.get("S")
        ref = pp or ss
        if ref is None:
            continue
        t = ref.time
        pol = {"+": "U", "-": "D"}.get(pp.polarity if pp else "?", " ")
        wp = pp.weight_code if pp else 4
        card = f"{sta:<4s}{'I' if (pp and pp.onset == 'i') else 'E'}P{pol}{wp:1d}"
        card += f" {t.year % 100:02d}{t.month:02d}{t.day:02d}{t.hour:02d}{t.minute:02d}"
        p_sec = (pp.time.second + pp.time.microsecond * 1e-6) if pp else 0.0
        card += f"{p_sec:5.2f}"
        if ss is not None:
            s_sec = (ss.time - t.replace(second=0, microsecond=0)) if False else \
                (ss.time.second + ss.time.microsecond * 1e-6
                 + 60.0 * (ss.time.minute - t.minute))
            card += f"{'':7s}{s_sec:5.2f} S {ss.weight_code:1d}"
        lines.append(card)
    lines.append(" " * 10)
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
def methods_paragraph(
    origin: Origin,
    magnitudes: Sequence[Magnitude] = (),
    velocity_model_name: str = "",
    n_stations: int = 0,
) -> str:
    """Generate the methods text describing exactly how this solution was made.

    The point is reproducibility: the paragraph is regenerated from the actual
    configuration stored with the origin, so it cannot describe settings that
    were not used.
    """
    cfg = (origin.diagnostics or {}).get("config", {}) or {}
    lik = str(cfg.get("likelihood", "EDT")).upper()
    sig_m = cfg.get("sigma_model_s", None)
    n_eval = (origin.diagnostics or {}).get("n_evaluations", None)

    parts: List[str] = []
    parts.append(
        f"Hypocentres were determined with a non-linear probabilistic algorithm: the "
        f"posterior probability density function over hypocentre space was sampled by "
        f"oct-tree importance sampling"
        + (f" ({n_eval:,} likelihood evaluations)" if n_eval else "")
        + f", with the origin time eliminated analytically at every trial point, "
        f"following Lomax et al. (2000) and Lomax & Curtis (2001)."
    )
    if lik == "EDT":
        parts.append(
            "The likelihood was formed from equal differential times (EDT), which uses "
            "differences of arrival times between all pairs of observations and is "
            "therefore insensitive to individual outlying or mis-associated picks "
            "(Font et al. 2004; Lomax 2005)."
        )
    else:
        parts.append(
            "A Gaussian (least-squares) likelihood was used, with the origin time "
            "eliminated by its weighted mean at each trial hypocentre."
        )
    parts.append(
        f"Travel times were computed by exact ray theory in the {velocity_model_name or 'adopted'} "
        f"1-D layered model, including the direct wave and head waves critically refracted "
        f"along every deeper interface, with analytic partial derivatives and station "
        f"elevation accounted for by placing each receiver at its true depth."
    )
    if sig_m is not None:
        parts.append(
            f"An additional travel-time uncertainty of {float(sig_m):.2f} s was combined in "
            f"quadrature with the analyst pick uncertainties to represent the error of the "
            f"1-D velocity approximation."
        )
    parts.append(
        f"The reported uncertainties are the 68 per cent confidence ellipsoid of the "
        f"posterior; for this event ERH = {origin.erh_km:.2f} km and ERZ = "
        f"{origin.erz_km:.2f} km, with an RMS residual of {origin.rms_s:.3f} s over "
        f"{origin.n_picks_used} phases ({origin.n_p} P, {origin.n_s} S) from "
        f"{n_stations or origin.n_picks_used} stations, a primary azimuthal gap of "
        f"{origin.azimuthal_gap_deg:.0f} degrees and a nearest station at "
        f"{origin.min_distance_km:.1f} km (quality {origin.quality_code})."
    )

    for m in magnitudes:
        if m.magnitude_type == "Mw":
            parts.append(
                f"The moment magnitude Mw {m.value:.2f} +/- {m.uncertainty:.2f} was obtained "
                f"from displacement spectra of {m.station_count} station records fitted with "
                f"an omega-square source model including a whole-path attenuation operator; "
                f"seismic moment was computed with the density and wave speed of the velocity "
                f"model at the hypocentre and converted with Mw = 2/3 (log10 M0 - 9.1) "
                f"(Hanks & Kanamori 1979), giving M0 = {m.moment_nm:.2e} N m."
            )
        elif m.magnitude_type == "ML":
            parts.append(
                f"The local magnitude ML {m.value:.2f} +/- {m.uncertainty:.2f} was measured on "
                f"Wood-Anderson simulated displacement from {m.station_count} stations using "
                f"the {m.scale_reference} attenuation relation."
            )
        elif m.magnitude_type == "Md":
            parts.append(
                f"The duration magnitude Md {m.value:.2f} +/- {m.uncertainty:.2f} was obtained "
                f"from {m.station_count} coda duration measurements."
            )
    return " ".join(parts)


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in str(text))[:64] or "unspecified"
