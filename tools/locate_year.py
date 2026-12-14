#!/usr/bin/env python3
"""
================================================================================
 locate_year.py  --  Locate a folder of events and write ready-to-use SAC
================================================================================

One year of full-SEED event files in, one location project and one directory of
SAC waveforms per event out, with the hypocentre, the geometry, the P and S
arrivals and the first motions all in the headers -- everything the source
parameter, focal mechanism and moment tensor modules read.

The point of doing it this way rather than by hand is not speed.  It is that
every event in the year is then treated identically: the same picker, the same
screening, the same four location runs, the same criterion for choosing between
them, and a record of all of it saved beside the answer.  A catalogue assembled
by hand over several sittings is not comparable with itself, and systematic
differences between events that were really differences in the analyst's mood
are indistinguishable from seismology.

What happens to each event
--------------------------
1. **Pick** P on the vertical and S on the horizontals (``autopick``).
2. **Screen** the pick set against its own Wadati line -- a check that needs no
   velocity model and no location, and that catches a mis-associated arrival
   before it can bias anything.
3. **Locate once on the P picks** to get a preliminary hypocentre, predict
   where S must arrive at every station, and **re-pick S inside those windows**.
   A blind S search has to distinguish an emergent S from the P coda with no
   information but the waveform; a predicted window turns that into a much
   easier problem, and it is the single biggest improvement to S quality here.
4. **Locate four ways** -- EDT and L2, each on the exact 1-D and the TauP
   back-end -- and adopt one, keeping the other three as alternatives so the
   spread between them is saved with the event.
5. **Magnitudes**, where the instrument response allows.
6. **Save** the event into the project and **write the SAC folder**.

Resuming
--------
Each finished event is recorded in ``state.json`` inside the project, so a run
interrupted at any point picks up where it stopped.  ``--max-seconds`` stops
cleanly between events, which is what makes this usable from a shell with a
short timeout.

Usage::

    python tools/locate_year.py --waveform-dir Waveform/2010 \\
        --project Waveform/Projects/2010_events.eqproj \\
        --sac-out Waveform/2010/SAC --model arabian_shield --resume
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from typing import Any, Dict, List, Optional, Sequence

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np                                                  # noqa: E402
import obspy                                                        # noqa: E402

from modules.location import export as export_mod                   # noqa: E402
from modules.location.autopick import (                             # noqa: E402
    associate_p_picks, pick_stream, predict_times, screen_with_wadati,
    two_pass_pick, wadati_fit, wadati_residual,
)
from modules.location.compare import (                              # noqa: E402
    SWEEP_COMBINATIONS, engine_sweep, pick_best, sweep_rows, sweep_spread,
)
from modules.location.datamodel import Origin, Pick                 # noqa: E402
from modules.location.locator import LocatorConfig, locate_event    # noqa: E402
from modules.location.project import (                              # noqa: E402
    LocationProject, inventory_from_seed, safe_merge_stream,
    stations_from_inventory,
)
from modules.location.traveltime import Layered1DEngine             # noqa: E402
from modules.location.velocity import reference_model               # noqa: E402


# ==========================================================================
#  Input
# ==========================================================================
def event_id_from_path(path: str) -> str:
    """``FullSeed_20100215110018.seed`` -> ``20100215_110018``."""
    stem = os.path.splitext(os.path.basename(path))[0]
    digits = "".join(ch for ch in stem if ch.isdigit())
    if len(digits) >= 14:
        return f"{digits[:8]}_{digits[8:14]}"
    return stem


def find_events(directory: str) -> List[str]:
    out = []
    for name in sorted(os.listdir(directory)):
        if name.lower().endswith((".seed", ".mseed", ".msd")):
            out.append(os.path.join(directory, name))
    return out


def load_inventory(directory: str, seed_path: str, networks: Sequence[str] = ()):
    """Station metadata for this event, from the right file.

    A folder may hold more than one StationXML for the same instruments under
    different network codes -- the same six stations as ``SA`` and as ``SG``,
    say.  Picking the wrong one is not a harmless mismatch: station
    coordinates still resolve by station code, so locations come out looking
    fine, while every response lookup fails silently and the event ends up
    with no magnitude at all.  The file whose network code matches the
    waveforms is therefore chosen deliberately rather than alphabetically.

    A full SEED volume carries its own station and response blockettes, so a
    year that arrived without a StationXML is not a year without metadata --
    it just needs reading out of the volume.
    """
    want = {str(n).upper() for n in networks if n}
    candidates = []
    for name in sorted(os.listdir(directory)):
        if not name.lower().endswith(".xml"):
            continue
        path = os.path.join(directory, name)
        try:
            inv = obspy.read_inventory(path)
        except Exception:
            continue
        codes = {str(n.code).upper() for n in inv}
        n_chan = len(inv.get_contents().get("channels", []))
        if not n_chan:
            continue
        candidates.append((bool(want & codes), n_chan, path, inv))

    if candidates:
        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        matched, _n, path, inv = candidates[0]
        if want and not matched:
            avail = sorted({str(n.code).upper() for _m, _c, _p, i in candidates
                            for n in i})
            note = (f"{os.path.basename(path)} (WARNING: network "
                    f"{'/'.join(sorted(want))} not in metadata; file has "
                    f"{'/'.join(avail)} -- responses will not resolve)")
        else:
            note = os.path.basename(path)

        # A folder's StationXML can be older than the network it describes.
        # In 2011 it lists six stations while some events also recorded a
        # seventh, and a station with no coordinates contributes nothing to the
        # location and gets no dist/az/baz in its header -- silently, because
        # everything else about the event looks fine. The event's own SEED
        # volume knows about its own stations, so anything the StationXML is
        # missing is taken from there.
        try:
            have = {str(sta.code).upper() for net in inv for sta in net}
            extra, extra_note = inventory_from_seed(seed_path)
            added = []
            for net in extra:
                for sta in net:
                    if str(sta.code).upper() in have:
                        continue
                    inv += extra.select(station=sta.code)
                    have.add(str(sta.code).upper())
                    added.append(sta.code)
            if added:
                note += (f" + {', '.join(sorted(added))} from "
                         f"{os.path.basename(seed_path)}")
        except Exception:
            pass                       # the StationXML alone is still usable
        return inv, note

    try:
        inv, note = inventory_from_seed(seed_path)
        return inv, f"{os.path.basename(seed_path)} ({note})"
    except Exception as exc:
        raise RuntimeError(f"no station metadata for {seed_path}: {exc}")


# ==========================================================================
#  Per-event pipeline
# ==========================================================================
def build_picks(stream, stations, model, cfg: LocatorConfig,
                log: List[str]) -> List[Pick]:
    """The two-pass automatic pick set for one event.

    The implementation lives in :func:`modules.location.autopick.two_pass_pick`
    so that this driver and the Pick tab run exactly the same picker.  A
    catalogue assembled by a batch that picks differently from the interface
    cannot be compared with events picked by hand in that interface, and the
    difference would be invisible in the results.
    """
    return two_pass_pick(stream, stations, model, cfg, log)


def merge_alt_picks(picks: Sequence[Pick], alt: Sequence[Pick]) -> List[Pick]:
    """Alternative picks, keyed so a comparison run replaces like with like."""
    return list(alt)


def locate_with_sweep(picks, stations, model, cfg, prefer, log, strategy="rms"):
    records = engine_sweep(picks, stations, model, cfg,
                           combinations=SWEEP_COMBINATIONS)
    for row in sweep_rows(records):
        if row.get("status") == "ok":
            log.append(f"      {row['likelihood']:3s}/{row['engine']:4s}  "
                       f"{row['lat']:.4f} {row['lon']:.4f} {row['depth_km']:6.2f} km  "
                       f"rms {row['rms_s']:.3f}  ERH {row['erh_km']}  "
                       f"ERZ {row['erz_km']}  gap {row['gap_deg']}  Q{row['quality']}")
        else:
            log.append(f"      {row['likelihood']:3s}/{row['engine']:4s}  "
                       f"FAILED: {row['status']}")
    best = pick_best(records, prefer=prefer, strategy=strategy)
    if best is not None and best.get("selection"):
        log.append(f"      selection: {best['selection']}")
    return records, best


# --------------------------------------------------------------------------
#  Quality
# --------------------------------------------------------------------------
#: An rms above this many seconds is not a location for a local event -- it
#: means the phases are not all from the same source, or are on the wrong
#: branch.  Local P and S residuals are tenths of a second; a whole second is
#: already a bad pick, and several are a broken pick set.
MAX_TRUSTED_RMS_S = 1.00
#: When the four engine/likelihood runs disagree by more than this, the answer
#: depends on the method rather than on the data, and no single run should be
#: quoted as the hypocentre.
MAX_TRUSTED_SPREAD_KM = 15.0
#: Four unknowns are solved for, so four phases leave nothing over to check
#: them with.
MIN_TRUSTED_PHASES = 6
#: The fewest phases that still determine a hypocentre at all.  Outlier
#: rejection may reduce a set to this, because a set of six with one arrival
#: seventeen seconds out is worth less than a set of five that agree -- but it
#: may not go below it, or it would be free to "improve" any event into an
#: unconstrained one.
MIN_SOLVABLE_PHASES = 5


def assess(origin: Origin, spread: Dict[str, float]) -> Dict[str, Any]:
    """Is this solution fit to be written into a waveform header?

    The question matters more than it looks.  Everything downstream -- source
    parameters, focal mechanism, moment tensor -- reads the hypocentre out of
    the SAC header and has no way to know how good it was.  A hypocentre with
    a 200-second residual stamped into a file is not a caveat, it is a trap:
    it will be used, silently, and the results will look like seismology.  So
    a solution that fails these tests is saved in the project, with all its
    diagnostics, and deliberately *not* written into the waveform headers.
    """
    reasons: List[str] = []
    rms = float(getattr(origin, "rms_s", float("nan")))
    if not np.isfinite(rms):
        reasons.append("rms is not finite")
    elif rms > MAX_TRUSTED_RMS_S:
        reasons.append(f"rms {rms:.2f} s exceeds {MAX_TRUSTED_RMS_S:.2f} s")

    n = int(getattr(origin, "n_picks_used", 0))
    if n < MIN_TRUSTED_PHASES:
        reasons.append(f"only {n} phase(s) used, fewer than {MIN_TRUSTED_PHASES}")

    h = float(spread.get("horizontal_km", float("nan"))) if spread else float("nan")
    if np.isfinite(h) and h > MAX_TRUSTED_SPREAD_KM:
        reasons.append(f"engines disagree by {h:.0f} km")

    if int(getattr(origin, "n_s", 0)) < 1:
        reasons.append("no S phase, so the distance is unconstrained")

    warn: List[str] = []
    gap = float(getattr(origin, "azimuthal_gap_deg", float("nan")))
    if np.isfinite(gap) and gap > 180:
        warn.append(f"azimuthal gap {gap:.0f} deg")
    if str(getattr(origin, "depth_type", "")) == "fixed" or (
            np.isfinite(float(origin.depth_km)) and float(origin.depth_km) <= 1.11):
        warn.append("depth at or near the search floor, so it is not resolved")
    z = float(spread.get("depth_km", float("nan"))) if spread else float("nan")
    if np.isfinite(z) and z > 10.0:
        warn.append(f"engines disagree on depth by {z:.0f} km")

    return {"trusted": not reasons, "reasons": reasons, "warnings": warn}


def reject_worst_and_relocate(picks, stations, model, cfg, prefer, log,
                              strategy: str, max_drops: int = 2):
    """Locate, and if one arrival is wrecking the fit, drop it and try again.

    Association catches arrivals that cannot belong to the same source at all.
    It does not catch an arrival that is merely on the wrong branch, or half a
    second out on an emergent onset -- those are consistent with *some* source,
    just not with this one.  The location residuals are what expose them, so
    the worst offender is removed and the whole four-engine comparison is run
    again, at most ``max_drops`` times and never below the minimum phase count.
    A dropped pick is marked and kept on record, not deleted.
    """
    work = list(picks)
    records, best = locate_with_sweep(work, stations, model, cfg, prefer, log,
                                      strategy=strategy)
    for _ in range(max_drops):
        if best is None:
            break
        o = best["origin"]
        used = [r for r in o.residuals if getattr(r, "used", True)]
        if len(used) <= MIN_SOLVABLE_PHASES:
            break
        rms = float(o.rms_s)
        if np.isfinite(rms) and rms <= MAX_TRUSTED_RMS_S:
            break
        worst = max(used, key=lambda r: abs(float(r.residual_s)))
        med = float(np.median([abs(float(r.residual_s)) for r in used]))
        if med > 0 and abs(float(worst.residual_s)) < 3.0 * med:
            # No single arrival stands out: the whole set is inconsistent, and
            # removing the largest residual would just be trimming noise until
            # something looked good.
            log.append("    no single arrival dominates the misfit -- "
                       "not dropping any")
            break
        dropped = False
        for p in work:
            if (p.station == worst.station and p.phase == worst.phase
                    and p.use):
                p.use = False
                p.exclude_reason = (f"residual {float(worst.residual_s):+.2f} s "
                                    f"against a median of {med:.2f} s")
                dropped = True
                break
        if not dropped:
            break
        log.append(f"    dropping {worst.station} {worst.phase} "
                   f"(residual {float(worst.residual_s):+.2f} s) and relocating")
        records, best = locate_with_sweep(work, stations, model, cfg, prefer, log,
                                          strategy=strategy)
    return work, records, best


def compute_magnitudes_safe(stream, inventory, origin, picks, stations,
                            model, log) -> List[Any]:
    try:
        from modules.location.magnitude import MagnitudeConfig, compute_magnitudes
        engine = Layered1DEngine(model, depth_min_km=-5.0, depth_max_km=80.0)
        mags = compute_magnitudes(stream, inventory, origin, picks, stations,
                                  engine, MagnitudeConfig())
        mags = [m for m in (mags or []) if m is not None
                and np.isfinite(getattr(m, "value", np.nan))]
        if mags:
            log.append("    magnitudes: " + ", ".join(
                f"{m.magnitude_type} {m.value:.2f}"
                + (f" +/- {m.uncertainty:.2f}" if np.isfinite(m.uncertainty) else "")
                + f" ({m.station_count} sta)" for m in mags))
        else:
            log.append("    magnitudes: none computed")
        return mags
    except Exception as exc:
        log.append(f"    magnitudes failed: {type(exc).__name__}: {exc}")
        return []


def process_event(path: str, proj: LocationProject, model, cfg: LocatorConfig,
                  sac_root: str, prefer: Sequence[str],
                  alt_picks: Optional[Dict[str, List[Pick]]] = None,
                  strategy: str = "rms",
                  ) -> Dict[str, Any]:
    eid = event_id_from_path(path)
    log: List[str] = [f"  {eid}  <- {os.path.basename(path)}"]
    t_start = time.time()

    stream = safe_merge_stream(obspy.read(path))
    nets = sorted({str(tr.stats.network) for tr in stream if tr.stats.network})
    inv, inv_src = load_inventory(os.path.dirname(path), path, nets)
    stations = stations_from_inventory(inv)
    proj.merge_stations(stations)
    proj.inventory = inv
    no_coords = [c for c, s in stations.items() if not s.has_coordinates()]
    log.append(f"    {len(stream)} trace(s), "
               f"{len({tr.stats.station for tr in stream})} station(s); "
               f"metadata from {inv_src}")
    if no_coords:
        log.append(f"    WARNING no coordinates for {', '.join(sorted(no_coords))} "
                   f"-- those stations cannot contribute to the location")

    picks = build_picks(stream, proj.stations, model, cfg, log)

    candidates = {"auto (STA/LTA+AIC)": picks}
    if alt_picks and eid in alt_picks and alt_picks[eid]:
        candidates["phasenet"] = alt_picks[eid]
        log.append(f"    phasenet pick set: "
                   f"{sum(1 for p in alt_picks[eid] if p.phase_type == 'P')} P, "
                   f"{sum(1 for p in alt_picks[eid] if p.phase_type == 'S')} S")

    results = {}
    for name, pk in candidates.items():
        usable = [p for p in pk if p.is_usable()]
        if len(usable) < cfg.min_picks:
            log.append(f"    [{name}] only {len(usable)} usable pick(s) -- skipped")
            continue
        log.append(f"    [{name}] engine sweep:")
        pk, records, best = reject_worst_and_relocate(
            pk, proj.stations, model, cfg, prefer, log, strategy)
        if best is None:
            log.append(f"    [{name}] no engine produced a solution")
            continue
        results[name] = {"picks": pk, "records": records, "best": best}

    if not results:
        log.append("    NO SOLUTION from any pick set")
        # Overwrite any event record a previous, more optimistic run left
        # behind.  Failing to locate an event must not leave the project
        # asserting a hypocentre for it -- the catalogue would then disagree
        # with both the waveforms and the run log.
        try:
            proj.stream = stream
            proj.picks = list(picks)
            proj.origins = []
            proj.magnitudes = []
            proj.current_event_id = eid
            proj.save_event(eid, save_waveforms=True, update_catalog=False,
                            notes="NOT LOCATED by tools/locate_year.py\n\n"
                                  + "\n".join(log))
            log.append("    saved picks only; any earlier solution for this "
                       "event has been removed from the project")
        except Exception as exc:                                    # noqa: BLE001
            log.append(f"    could not update the project record: {exc}")
        # Write the picks anyway, with the event headers cleared.  An earlier
        # run may have left a hypocentre in this folder, and leaving it there
        # would mean the one event we are least sure about is the one the later
        # modules read most confidently.
        try:
            stamped, pick_report = export_mod.apply_picks_to_sac_headers(
                stream, picks, all_components=True, overwrite=True,
                polarity_on_vertical_only=True)
            stamped, geo = export_mod.apply_stations_to_sac_headers(
                stamped, proj.stations)
            stamped, cleared = export_mod.clear_hypocentre_headers(stamped)
            log.append(f"    station coordinates written for "
                       f"{geo['n_with_coordinates']}/{geo['n_traces']} trace(s)")
            for tr in stamped:
                sac = tr.stats.sac if getattr(tr.stats, "sac", None) else {}
                sac["kevnm"] = str(eid)[:16]
                tr.stats.sac = sac
            res = export_mod.write_stream_as_sac(stamped, sac_root, event_id=eid,
                                                 subfolder=True, by_station=False)
            log.append(f"    SAC: {res['n_written']} file(s) with picks only, "
                       f"{cleared['n_headers_cleared']} stale event header(s) "
                       f"cleared -> {res['directory']}")
            with open(os.path.join(res["directory"], "README.txt"), "w",
                      encoding="utf-8") as fh:
                fh.write(f"Event {eid}\nNOT LOCATED\n\n" + "\n".join(log) + "\n")
        except Exception as exc:                                    # noqa: BLE001
            log.append(f"    could not write picks-only SAC: {exc}")
        return {"event_id": eid, "ok": False, "log": log,
                "error": "no engine/pick-set combination produced a solution"}

    # Between pick sets, the lower rms wins -- but only after both have been
    # located the same four ways, so the comparison is of the readings and not
    # of the method used to invert them.
    chosen_name = min(results, key=lambda k: float(results[k]["best"]["origin"].rms_s))
    chosen = results[chosen_name]
    origin = chosen["best"]["origin"]
    picks = chosen["picks"]
    if len(results) > 1:
        log.append("    pick sets compared: " + ", ".join(
            f"{k} rms {float(v['best']['origin'].rms_s):.3f} s" for k, v in results.items())
            + f"  ->  kept {chosen_name}")

    alternatives = [r["origin"] for r in chosen["records"]
                    if r.get("origin") is not None and r["origin"] is not origin]

    # The oct-tree posterior is a cloud of sample points: 2.6 MB per origin,
    # and with four engines saved per event that is 10 MB of JSON before the
    # waveforms, most of it describing runs that were not adopted.  It is kept
    # on the preferred origin, where the depth-marginal PDF and the posterior
    # error ellipse are computed from it, and dropped from the alternatives,
    # whose value is their hypocentre and its uncertainty -- both of which are
    # summarised in keys that stay.
    for alt in alternatives:
        if isinstance(getattr(alt, "diagnostics", None), dict):
            alt.diagnostics = {k: v for k, v in alt.diagnostics.items()
                               if k != "posterior"}
    spread = sweep_spread(chosen["records"])
    log.append(f"    ADOPTED {chosen['best']['label']} ({chosen_name}): "
               f"{origin.latitude:.4f}, {origin.longitude:.4f}, "
               f"{origin.depth_km:.2f} km, rms {origin.rms_s:.3f} s, "
               f"gap {origin.azimuthal_gap_deg:.0f} deg, Q{origin.quality_code}")
    if spread:
        log.append(f"    engine spread: {spread['horizontal_km']:.1f} km horizontal, "
                   f"{spread['depth_km']:.1f} km depth, {spread['time_s']:.2f} s time")

    tail = (chosen["best"].get("residual_tail") or {})
    tv = float(tail.get("max_over_robust", float("nan")))
    if np.isfinite(tv) and tv > 8.0:
        other = "L2" if str(chosen["best"]["likelihood"]).upper() == "EDT" else "EDT"
        log.append(f"    note: one arrival is {tv:.0f}x the scatter of the others "
                   f"({tail.get('max_abs', float('nan')):.2f} s) -- check that pick, "
                   f"and compare with the {other} solution saved alongside")

    verdict = assess(origin, spread)
    for w in verdict["warnings"]:
        log.append(f"    note: {w}")
    if not verdict["trusted"]:
        log.append("    NOT TRUSTED: " + "; ".join(verdict["reasons"]))

    mags = compute_magnitudes_safe(stream, inv, origin, picks, proj.stations, model, log)

    # ---- save into the project -------------------------------------------
    proj.stream = stream
    proj.picks = list(picks)
    proj.origins = [origin] + alternatives
    proj.magnitudes = list(mags)
    proj.current_event_id = eid
    edir = proj.save_event(eid, save_waveforms=True, update_catalog=False,
                           notes=f"Located by tools/locate_year.py\n\n"
                                 + "\n".join(log))
    log.append(f"    saved event -> {edir}")

    # ---- SAC with everything in the header --------------------------------
    # A hypocentre that failed the assessment is not written into the headers.
    # The picks and the first motions still are: they are measurements, they
    # are correct whatever the location did, and the focal-mechanism and
    # source-parameter modules can use them once a trustworthy hypocentre
    # exists.  What must not happen is a bad hypocentre reaching those modules
    # through a file that gives no hint that it is bad.
    if verdict["trusted"]:
        stamped, report = export_mod.stamp_event_into_sac_headers(
            stream, origin, picks=picks, magnitudes=mags, stations=proj.stations,
            event_id=eid, write_picks=True, all_components=True, overwrite=True,
            polarity_on_vertical_only=True)
    else:
        # Stamp everything, then take the hypocentre back out.  Station
        # coordinates are a property of the recording, not of the solution, so
        # `stla`/`stlo`/`stel` stay -- which is what lets the analyst recompute
        # the geometry themselves the moment they fix the location.  Clearing
        # is an action rather than an omission because a hypocentre left by an
        # earlier, more optimistic run would otherwise survive the judgement
        # that it should not be used.
        stamped, full_report = export_mod.stamp_event_into_sac_headers(
            stream, origin, picks=picks, magnitudes=mags, stations=proj.stations,
            event_id=eid, write_picks=True, all_components=True, overwrite=True,
            polarity_on_vertical_only=True)
        pick_report = full_report.get("picks") or {}
        stamped, cleared = export_mod.clear_hypocentre_headers(stamped)
        for tr in stamped:
            sac = tr.stats.sac if getattr(tr.stats, "sac", None) else {}
            sac["kevnm"] = str(eid)[:16]
            tr.stats.sac = sac
        log.append(f"    cleared {cleared['n_headers_cleared']} stale event "
                   f"header(s) so no earlier hypocentre survives")
        report = {"n_traces": len(stamped), "n_with_geometry": 0,
                  "missing_station_coordinates": [], "picks": pick_report}

    res = export_mod.write_stream_as_sac(stamped, sac_root, event_id=eid,
                                         subfolder=True, by_station=False)
    pr = report.get("picks") or {}
    log.append(f"    SAC: {res['n_written']} file(s) -> {res['directory']}  "
               f"({pr.get('n_p_written', 0)} P, {pr.get('n_s_written', 0)} S, "
               f"{pr.get('n_polarities', 0)} first motion(s), "
               + (f"geometry on {report['n_with_geometry']}/{report['n_traces']})"
                  if verdict["trusted"]
                  else "hypocentre NOT written - see the assessment above)"))
    try:
        with open(os.path.join(res["directory"], "README.txt"), "w",
                  encoding="utf-8") as fh:
            fh.write(f"Event {eid}\n")
            fh.write("Written by tools/locate_year.py\n\n")
            fh.write("\n".join(log) + "\n")
    except Exception:
        pass
    if report.get("missing_station_coordinates"):
        log.append("    WARNING no station coordinates for "
                   + ", ".join(report["missing_station_coordinates"]))

    log.append(f"    done in {time.time() - t_start:.0f} s")
    return {
        "event_id": eid, "ok": True, "log": log,
        "pick_set": chosen_name, "engine": chosen["best"]["label"],
        "latitude": float(origin.latitude), "longitude": float(origin.longitude),
        "depth_km": float(origin.depth_km), "origin_time": str(origin.time),
        "rms_s": float(origin.rms_s),
        "erh_km": float(origin.erh_km), "erz_km": float(origin.erz_km),
        "gap_deg": float(origin.azimuthal_gap_deg),
        "quality": origin.quality_code,
        "trusted": bool(verdict["trusted"]),
        "not_trusted_because": verdict["reasons"],
        "notes": verdict["warnings"],
        "selection": chosen["best"].get("selection", ""),
        "n_p": int(origin.n_p), "n_s": int(origin.n_s),
        "n_polarities": int(pr.get("n_polarities", 0)),
        "magnitudes": {m.magnitude_type: round(float(m.value), 2) for m in mags},
        "engine_spread": spread,
        "sac_directory": res["directory"], "n_sac": int(res["n_written"]),
        "sweep": sweep_rows(chosen["records"]),
        "seconds": round(time.time() - t_start, 1),
    }


# ==========================================================================
#  Driver
# ==========================================================================
def load_alt_picks(path: str) -> Dict[str, List[Pick]]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    out: Dict[str, List[Pick]] = {}
    for eid, items in raw.items():
        out[eid] = [Pick.from_dict(d) for d in items]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--waveform-dir", required=True)
    ap.add_argument("--project", required=True,
                    help="path to the .eqproj directory (created if absent)")
    ap.add_argument("--sac-out", required=True)
    ap.add_argument("--model", default="arabian_shield")
    ap.add_argument("--author", default="")
    ap.add_argument("--prefer", default="",
                    help="engine label preferred when rms values tie, e.g. "
                         "'L2 / TauP'. Left empty the choice is made by the "
                         "strategy below, which is the recommended setting.")
    ap.add_argument("--strategy", default="rms", choices=("auto", "rms"),
                    help="'auto' chooses the likelihood on whether the residuals "
                         "have a tail and only then uses rms to choose the "
                         "travel-time engine; 'rms' takes the lowest rms outright, "
                         "which systematically favours L2 because rms is what L2 "
                         "minimises.")
    ap.add_argument("--alt-picks", default="",
                    help="JSON of {event_id: [pick dicts]} to compare against")
    ap.add_argument("--depth-min", type=float, default=1.0)
    ap.add_argument("--depth-max", type=float, default=50.0)
    ap.add_argument("--sigma-model", type=float, default=0.15)
    ap.add_argument("--only", default="", help="comma-separated event ids")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="stop cleanly between events after this long")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--redo", action="store_true",
                    help="process the selected events again even if the saved "
                         "state says they are done (other events' records are "
                         "kept)")
    args = ap.parse_args(argv)

    t_run = time.time()
    wdir = os.path.abspath(args.waveform_dir)
    files = find_events(wdir)
    if not files:
        print(f"no event files in {wdir}", file=sys.stderr)
        return 2

    model = reference_model(args.model)
    proj_path = os.path.abspath(args.project)
    if os.path.exists(os.path.join(proj_path, "project.json")):
        proj = LocationProject.open(proj_path)
        proj.velocity_model = proj.velocity_model or model
        print(f"opened project {proj.name} ({len(proj.list_events())} event(s))")
    else:
        parent = os.path.dirname(proj_path) or "."
        os.makedirs(parent, exist_ok=True)
        name = os.path.splitext(os.path.basename(proj_path))[0]
        proj = LocationProject.create(proj_path, name, author=args.author,
                                      description=f"Events from {wdir}",
                                      velocity_model=model)
        print(f"created project {proj.path}")
    model = proj.velocity_model or model

    # The run record is always loaded.  ``--redo`` decides which events are
    # processed again; it must not discard what is known about the ones that
    # are not, or re-running a single event would silently erase the rest of
    # the year's results from the record.
    state_path = os.path.join(proj.path, "state.json")
    state: Dict[str, Any] = {"done": {}, "failed": {}}
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as fh:
                state = json.load(fh)
        except Exception:
            pass
    state.setdefault("done", {})
    state.setdefault("failed", {})

    alt = load_alt_picks(args.alt_picks) if args.alt_picks else None
    if alt:
        print(f"comparison pick sets loaded for {len(alt)} event(s)")

    cfg = LocatorConfig(depth_min_km=args.depth_min, depth_max_km=args.depth_max,
                        sigma_model_s=args.sigma_model)
    prefer = tuple(s.strip() for s in args.prefer.split(",") if s.strip())

    wanted = {s.strip() for s in args.only.split(",") if s.strip()}
    selected = [f for f in files
                if not wanted or event_id_from_path(f) in wanted]

    # --redo forgets the selected events' previous results up front, so the
    # normal --resume rule then carries the run forward across several
    # invocations.
    if args.redo:
        forgotten = 0
        for f in selected:
            eid = event_id_from_path(f)
            forgotten += int(state["done"].pop(eid, None) is not None)
            state["failed"].pop(eid, None)
        if forgotten:
            print(f"--redo: forgetting {forgotten} previous result(s)")
        with open(state_path, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, default=str)

    todo = []
    skipped_failed = 0
    for f in selected:
        eid = event_id_from_path(f)
        if (args.resume or args.redo) and eid in state["done"]:
            continue
        # A resumed run skips events that already failed, as well as those that
        # succeeded.  An event fails because its data cannot support a
        # solution, and nothing about resuming changes that -- retrying it on
        # every pass of a long year costs half a minute each time and produces
        # the same answer.  --redo is how a failure is reconsidered after the
        # code has changed.
        if args.resume and not args.redo and eid in state["failed"]:
            skipped_failed += 1
            continue
        todo.append(f)
    if skipped_failed:
        print(f"skipping {skipped_failed} event(s) that failed before "
              f"(use --redo to try them again)")
    if args.limit:
        todo = todo[:args.limit]

    print(f"{len(todo)} event(s) to process "
          f"({len(state['done'])} already done)\n")

    for i, f in enumerate(todo, 1):
        eid = event_id_from_path(f)
        print(f"[{i}/{len(todo)}] {eid}", flush=True)
        try:
            res = process_event(f, proj, model, cfg, args.sac_out, prefer, alt,
                                strategy=args.strategy)
        except Exception as exc:                                    # noqa: BLE001
            res = {"event_id": eid, "ok": False,
                   "error": f"{type(exc).__name__}: {exc}",
                   "log": [traceback.format_exc()]}
        for line in res.get("log", []):
            print(line, flush=True)
        if res.get("ok"):
            state["done"][eid] = {k: v for k, v in res.items() if k != "log"}
            state["failed"].pop(eid, None)
        else:
            state["failed"][eid] = res.get("error", "unknown")
        with open(state_path, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, default=str)
        print(flush=True)

        if args.max_seconds and (time.time() - t_run) > args.max_seconds:
            print(f"stopping after {time.time() - t_run:.0f} s "
                  f"({len(todo) - i} event(s) left); rerun with --resume")
            break

    proj.write_catalog()
    known = {event_id_from_path(f) for f in files}
    trusted = [e for e, r in state["done"].items()
               if r.get("trusted") and e in known]
    review = [e for e, r in state["done"].items()
              if not r.get("trusted") and e in known]
    print(f"\n{len(state['done'])} event(s) located, "
          f"{len(state['failed'])} failed")
    print(f"  {len(trusted)} trustworthy (hypocentre written into the SAC headers)")
    if review:
        print(f"  {len(review)} need review (picks written, hypocentre withheld):")
        for e in sorted(review):
            print(f"    {e}: " + "; ".join(state['done'][e].get('not_trusted_because', [])))
    print(f"catalogue: {os.path.join(proj.path, 'catalog.csv')}")
    if state["failed"]:
        for eid, err in state["failed"].items():
            print(f"  FAILED {eid}: {err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
