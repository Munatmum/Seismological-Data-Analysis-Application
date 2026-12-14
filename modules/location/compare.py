"""
================================================================================
 compare.py  --  Locating one event several ways, and comparing the answers
================================================================================

The formal covariance of a single run underestimates the uncertainty when the
station geometry is poorly conditioned.  This module locates the same picks
with each likelihood and travel-time back-end and reports the spread of the
solutions.

* **Likelihood.**  EDT forms the misfit from differences of arrival times
  between station pairs, so a single erroneous arrival has limited influence.
  Huber is least squares for residuals within 1.5 sigma and linear beyond.
* **Travel-time back-end.**  The exact 1-D layered engine assumes a flat
  Earth; TauP includes Earth curvature.  The difference is systematic and
  grows with distance.

Each run uses its own engine and a copy of the configuration, so the results
do not depend on the order of execution.

Scripted use::

    from modules.location.compare import engine_sweep, sweep_spread
    records = engine_sweep(picks, stations, model, LocatorConfig())
    best    = pick_best(records)
    spread  = sweep_spread(records)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .datamodel import Origin, Pick, Station
from .geodesy import geodetic_distance_az
from .locator import LocatorConfig, locate_event
from .traveltime import Layered1DEngine, TauPEngine
from .velocity import LayeredVelocityModel

__all__ = [
    "SWEEP_COMBINATIONS",
    "build_sweep_engine",
    "engine_sweep",
    "sweep_rows",
    "sweep_spread",
    "pick_best",
    "residual_tail",
]

#: The runs worth making before quoting a hypocentre.
SWEEP_COMBINATIONS: Tuple[Tuple[str, str], ...] = (
    ("EDT", "1d"), ("EDT", "taup"), ("Huber", "1d"), ("Huber", "taup"),
)

_ENGINE_LABEL = {"1d": "1-D", "taup": "TauP", "eikonal": "eikonal"}


def build_sweep_engine(model: LayeredVelocityModel, cfg: LocatorConfig, kind: str):
    """One travel-time engine, sized from the configured search volume."""
    if kind == "taup":
        return TauPEngine(model, depth_max_km=max(cfg.depth_max_km + 20.0, 100.0))
    if kind == "1d":
        return Layered1DEngine(model,
                               depth_min_km=min(-5.0, cfg.depth_min_km - 1.0),
                               depth_max_km=max(cfg.depth_max_km + 10.0, 60.0))
    raise ValueError(f"unknown engine kind {kind!r}")


def engine_sweep(
    picks: Sequence[Pick],
    stations: Dict[str, Station],
    model: LayeredVelocityModel,
    config: Optional[LocatorConfig] = None,
    combinations: Sequence[Tuple[str, str]] = SWEEP_COMBINATIONS,
    progress=None,
) -> List[Dict[str, Any]]:
    """Locate the same picks once per likelihood/engine pair.

    Returns one record per run in the order requested, *including the failures*:
    a combination that could not produce a solution is information, and hiding
    it would make the remaining runs look more unanimous than they are.  Each
    record carries ``likelihood``, ``engine_kind``, ``label``, ``origin`` (or
    ``None``), ``error`` and ``seconds``.
    """
    cfg = config or LocatorConfig()
    engines: Dict[str, Any] = {}
    out: List[Dict[str, Any]] = []
    combos = list(combinations)

    for i, (likelihood, kind) in enumerate(combos):
        label = f"{likelihood} / {_ENGINE_LABEL.get(kind, kind)}"
        if progress:
            progress(i / max(len(combos), 1), f"Locating with {label}...")
        rec: Dict[str, Any] = {
            "likelihood": likelihood, "engine_kind": kind, "label": label,
            "origin": None, "error": "", "seconds": float("nan"),
        }
        try:
            if kind not in engines:
                engines[kind] = build_sweep_engine(model, cfg, kind)
            run_cfg = LocatorConfig(**{**cfg.to_dict(),
                                       "init_cells": tuple(cfg.init_cells),
                                       "likelihood": likelihood})
            t0 = time.time()
            origin = locate_event(picks, stations, engines[kind], run_cfg)
            rec["seconds"] = time.time() - t0
            if origin is None or not np.isfinite(float(origin.rms_s)):
                # TauP returns NaN travel times above its shallowest table
                # depth; a run with a non-finite rms is reported as failed.
                rec["error"] = ("non-finite rms: the search volume reaches above "
                                "this engine's shallowest table depth")
            else:
                rec["origin"] = origin
        except Exception as exc:                                   # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
        out.append(rec)

    if progress:
        progress(1.0, "Comparing...")
    return out


def sweep_rows(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The comparison as plain dictionaries, ready for a table."""
    rows: List[Dict[str, Any]] = []
    for r in records:
        o = r.get("origin")
        base = {"likelihood": r["likelihood"],
                "engine": _ENGINE_LABEL.get(r["engine_kind"], r["engine_kind"])}
        if o is None:
            rows.append({**base, "status": (r.get("error") or "failed")[:70]})
            continue
        rows.append({
            **base, "status": "ok",
            "lat": round(float(o.latitude), 4),
            "lon": round(float(o.longitude), 4),
            "depth_km": round(float(o.depth_km), 2),
            "origin_time": str(o.time)[:23],
            "rms_s": round(float(o.rms_s), 4),
            "erh_km": round(float(o.erh_km), 2) if np.isfinite(o.erh_km) else None,
            "erz_km": round(float(o.erz_km), 2) if np.isfinite(o.erz_km) else None,
            "gap_deg": (round(float(o.azimuthal_gap_deg), 0)
                        if np.isfinite(o.azimuthal_gap_deg) else None),
            "sec_gap_deg": (round(float(o.secondary_gap_deg), 0)
                            if np.isfinite(o.secondary_gap_deg) else None),
            "cond": (round(float(o.condition_number), 0)
                     if np.isfinite(o.condition_number) else None),
            "quality": o.quality_code,
            "n_used": int(o.n_picks_used),
            "seconds": round(float(r.get("seconds", float("nan"))), 1),
        })
    return rows


def sweep_spread(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """How far apart the successful runs landed.

    The horizontal figure is the largest distance from the mean epicentre to
    any single run, not the mean scatter: what matters when quoting an error is
    the worst disagreement the method admits, not the typical one.
    """
    ok = [r["origin"] for r in records if r.get("origin") is not None]
    if len(ok) < 2:
        return {}
    lat = np.array([float(o.latitude) for o in ok])
    lon = np.array([float(o.longitude) for o in ok])
    dep = np.array([float(o.depth_km) for o in ok])
    tim = np.array([float(o.time.timestamp) for o in ok])
    la0, lo0 = float(lat.mean()), float(lon.mean())
    horiz = max(float(geodetic_distance_az(la0, lo0, float(a), float(b))[0])
                for a, b in zip(lat, lon))
    return {
        "n": float(len(ok)),
        "horizontal_km": horiz,
        "depth_km": float(dep.max() - dep.min()),
        "time_s": float(tim.max() - tim.min()),
        "mean_latitude": la0,
        "mean_longitude": lo0,
        "mean_depth_km": float(dep.mean()),
    }


def residual_tail(origin: Origin) -> Dict[str, float]:
    """Largest absolute residual relative to the scatter of the residuals.

    The scale is 1.4826 times the median absolute deviation, which a single
    outlier cannot inflate; the ratio to the rms is bounded by sqrt(n) and is
    returned for reference only.  ``max_over_robust`` above about 5 indicates
    one reading inconsistent with the others.
    """
    used = [float(r.residual_s) for r in getattr(origin, "residuals", [])
            if getattr(r, "used", True) and np.isfinite(float(r.residual_s))]
    if len(used) < 4:
        return {"n": float(len(used)), "max_abs": float("nan"),
                "max_over_robust": float("nan"), "max_over_rms": float("nan")}
    arr = np.asarray(used)
    a = np.abs(arr)
    rms = float(np.sqrt(np.mean(np.square(arr))))
    mad = float(np.median(np.abs(arr - np.median(arr))))
    scale = 1.4826 * mad
    if scale <= 1e-6:
        # Residuals essentially identical: fall back to the rms, which in that
        # case is not being inflated by anything.
        scale = rms
    return {
        "n": float(len(used)),
        "max_abs": float(a.max()),
        "max_over_robust": float(a.max() / scale) if scale > 0 else float("nan"),
        "max_over_rms": float(a.max() / rms) if rms > 0 else float("nan"),
    }


def pick_best(records: Sequence[Dict[str, Any]],
              prefer: Sequence[str] = (),
              rms_tolerance: float = 0.10,
              strategy: str = "rms",
              tail_threshold: float = 5.0) -> Optional[Dict[str, Any]]:
    """Select the run to adopt and record the reason.

    rms is not comparable across likelihoods: a least-squares run minimises the
    sum of squared residuals from which rms is computed, so it reports a lower
    rms than EDT on the same picks regardless of which hypocentre is more
    accurate.

    ``strategy="rms"`` (default) adopts the lowest rms among runs that are not
    degenerate.  ``strategy="auto"`` adopts EDT when any run has a residual
    more than ``tail_threshold`` times the robust scale of its residuals (see
    :func:`residual_tail`), and least squares otherwise; on the 2010 Gulf of
    Aqaba events it selected EDT for nearly every event and increased the rms,
    so it is not the default.

    Runs with a fixed depth or a condition number above 1e5 are set aside
    first.  ``prefer`` breaks ties among runs within ``rms_tolerance`` (a
    fraction) of the best rms.  The spread across all runs, from
    :func:`sweep_spread`, should be reported with the adopted solution.  The
    chosen record gains a ``selection`` key with the reason.
    """
    ok = [r for r in records if r.get("origin") is not None]
    if not ok:
        return None

    def degenerate(r) -> bool:
        o = r["origin"]
        cond = float(getattr(o, "condition_number", float("nan")))
        return (str(o.depth_type) == "fixed"
                or (np.isfinite(cond) and cond > 1e5))

    healthy = [r for r in ok if not degenerate(r)] or ok

    reason = ""
    pool = healthy
    worst = 0.0
    for r in healthy:
        t = residual_tail(r["origin"])
        r["residual_tail"] = t
        v = float(t.get("max_over_robust", float("nan")))
        if np.isfinite(v):
            worst = max(worst, v)

    if strategy == "auto":
        want = "EDT" if worst > tail_threshold else "least squares"
        subset = [r for r in healthy
                  if (r["likelihood"].upper() == "EDT") == (want == "EDT")]
        if subset:
            pool = subset
            reason = (f"the worst residual is {worst:.1f}x the scatter of the "
                      f"others, so the set has a tail and EDT was adopted"
                      if want == "EDT" else
                      f"the worst residual is only {worst:.1f}x the scatter of "
                      f"the others, so the residuals are well behaved and "
                      f"least squares was adopted")
        else:
            reason = f"no {want} run succeeded; choosing on rms alone"

    best_rms = min(float(r["origin"].rms_s) for r in pool)
    window = best_rms * (1.0 + max(float(rms_tolerance), 0.0)) + 1e-4
    tied = [r for r in pool if float(r["origin"].rms_s) <= window]
    chosen = None
    for want in prefer:
        for r in tied:
            if want.lower() in r["label"].lower():
                chosen = r
                reason += f"; '{want}' preferred among runs within "
                reason += f"{rms_tolerance:.0%} of the best rms"
                break
        if chosen is not None:
            break
    if chosen is None:
        chosen = min(tied, key=lambda r: float(r["origin"].rms_s))
        if not reason:
            reason = "lowest rms"
        elif len(tied) > 1:
            reason += "; lowest rms within it"
    chosen["selection"] = reason
    return chosen
