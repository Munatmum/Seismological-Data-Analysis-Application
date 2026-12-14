"""
Deep-learning P/S phase picking through SeisBench (PhaseNet, EQTransformer, GPD).

One implementation for the whole application.  Rules it keeps:

* No fake output.  If SeisBench is missing or the pretrained weights cannot be
  loaded (no network, unknown weight set), the picker reports itself
  unavailable with the reason; it never invents picks.
* Picks are keyed by SeisBench's ``trace_id`` (NET.STA.LOC), so each pick
  belongs to the station it was made on.
* The pick time is the probability PEAK (``peak_time``); ``peak_value`` is the
  confidence; the width of the above-threshold window gives a pick
  uncertainty that the locator can use as sigma.
* Polarity: PhaseNet, EQTransformer and GPD do not estimate first motion, so
  their picks carry "?" (a default "+" would bias every focal mechanism).
  EQTP (Peng, Li & Zeng 2025; weights "ncedc") adds a P-polarity head: its
  U/D becomes "+"/"-" with the probability in ``polarity_prob``.

Weight sets (``weights=``): "original" (the published model), "stead",
"instance", "ethz", "geofon", "scedc" ... -- see SeisBench's
``Model.list_pretrained()``.  Which set suits Saudi network data best is an
empirical question; compare them against analyst picks.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

try:
    import seisbench.models as sbm
    SEISBENCH_AVAILABLE = True
except Exception:                                            # noqa: BLE001
    sbm = None
    SEISBENCH_AVAILABLE = False

_MODEL_CLASSES = {"phasenet": "PhaseNet", "eqtransformer": "EQTransformer", "gpd": "GPD",
                  # EQTransformer + P first-motion head (Peng, Li & Zeng 2025)
                  "eqtp": "EQTP"}
_DEFAULT_WEIGHTS = {"eqtp": "ncedc"}
_CACHE: Dict[tuple, object] = {}

#: Windows sent through the network at once. SeisBench's default (256) keeps
#: several GB of activations in memory for EQTransformer/EQTP (measured: EQTP
#: 5.1 GB at 256, 1.4 GB at 16 on a 12-station, 15-minute stream), which is
#: enough for the Linux/WSL out-of-memory killer to end the app ("Killed").
#: 16 costs a little speed and nothing in the picks.
DEFAULT_BATCH_SIZE = 16


def limit_torch_threads(max_threads: int = 4) -> None:
    """Keep PyTorch from claiming every core (and its memory) on a laptop."""
    try:
        import os
        import torch
        torch.set_num_threads(max(1, min(max_threads, os.cpu_count() or 1)))
    except Exception:                                         # noqa: BLE001
        pass


def one_pick_per_station(items, station, phase, time, confidence):
    """Keep one P and one S per station from a picker's full output.

    A 10-minute record usually holds more than the event of interest (other
    earthquakes, noise bursts), and a deep-learning picker reports every one.
    Stored one per station, the LAST of them would win and a late false pick
    would replace the real one. Kept here: the most confident P, and the most
    confident S that comes after that P (any S if the station has no P).
    ``station``/``phase``/``time``/``confidence`` are functions that read those
    values from one item, so this works on SeisBench picks and on dicts alike.
    """
    best_p, s_cands = {}, {}
    for it in items:
        ph = str(phase(it)).upper()[:1]
        key = station(it)
        if ph == "P":
            if key not in best_p or confidence(it) > confidence(best_p[key]):
                best_p[key] = it
        elif ph == "S":
            s_cands.setdefault(key, []).append(it)
    out = list(best_p.values())
    for key, cands in s_cands.items():
        if key in best_p:
            t_p = time(best_p[key])
            cands = [c for c in cands if time(c) > t_p]
        if cands:
            out.append(max(cands, key=confidence))
    return out


def event_window_s(coords, v_kms: float = 8.0, slack_s: float = 5.0,
                   lo: float = 15.0, hi: float = 120.0, default: float = 30.0) -> float:
    """Longest plausible spread of one event's P arrivals across the network.

    ``coords`` is a list of (lat, lon). The P front cannot take longer than
    (largest station separation) / v to cross the network; 8 km/s (between Pg
    and Pn) plus a few seconds of slack keeps the window tight enough to
    exclude the next aftershock. On the Ridgecrest benchmark a window of
    20-30 s found the right arrival at 87-92 % of stations, against 64-82 %
    for "most confident pick in the record".
    """
    pts = [(float(a), float(b)) for a, b in coords
           if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    if len(pts) < 2:
        return default
    lat = np.radians([p[0] for p in pts])
    lon = np.radians([p[1] for p in pts])
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    h = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    dmax = float(np.max(2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))))
    return float(np.clip(dmax / v_kms + slack_s, lo, hi))


def select_event_picks(items, station, phase, time, confidence,
                       window_s: float = 30.0, s_slack_s: float = 15.0):
    """One P and one S per station, all belonging to the SAME event.

    A record of several minutes holds more than the event of interest, and a
    deep-learning picker reports every arrival in it. Taking each station's
    most confident pick mixes events (on the Ridgecrest benchmark 18-36 % of
    the chosen P picks belonged to another aftershock). Instead:

    1. find the ``window_s`` window in which the P picks of the most stations
       (weighted by probability) fall - the event that the network as a whole
       saw;
    2. at each station keep the most confident P inside that window;
    3. keep the most confident S after that P and no later than
       P + (P - first P in the network) + ``s_slack_s`` (S-P grows with
       distance roughly as fast as P itself is delayed).

    ``station``/``phase``/``time``/``confidence`` read those values from one
    item, so this works on SeisBench picks and on dicts alike.
    """
    items = list(items)
    ps = [it for it in items if str(phase(it)).upper()[:1] == "P"]
    ss = [it for it in items if str(phase(it)).upper()[:1] == "S"]
    if not ps:
        # no P anywhere: fall back to the most confident S per station
        best = {}
        for it in ss:
            k = station(it)
            if k not in best or confidence(it) > confidence(best[k]):
                best[k] = it
        return list(best.values())
    tp = [float(time(it)) for it in ps]
    best_sup, t0 = -1.0, tp[0]
    for t_start in tp:
        sup = {}
        for it, t in zip(ps, tp):
            if t_start <= t <= t_start + window_s:
                k = station(it)
                sup[k] = max(sup.get(k, 0.0), float(confidence(it)))
        total = sum(sup.values())
        if total > best_sup:
            best_sup, t0 = total, t_start
    chosen = {}
    for it, t in zip(ps, tp):
        if t0 <= t <= t0 + window_s:
            k = station(it)
            if k not in chosen or confidence(it) > confidence(chosen[k]):
                chosen[k] = it
    out = list(chosen.values())
    if not chosen:
        return out
    t_first = min(float(time(it)) for it in chosen.values())
    for k, p_it in chosen.items():
        t_p = float(time(p_it))
        hi = t_p + (t_p - t_first) + s_slack_s
        cands = [it for it in ss if station(it) == k and t_p < float(time(it)) <= hi]
        if cands:
            out.append(max(cands, key=confidence))
    return out


class PhasePicker:
    """Wrapper for one SeisBench picking model."""

    def __init__(self, model_name: str = "phasenet", weights: Optional[str] = None):
        self.model_name = model_name.lower()
        self.weights = weights or _DEFAULT_WEIGHTS.get(self.model_name, "original")
        self.model = None
        self.error = ""
        self._load_model()

    def _load_model(self):
        if not SEISBENCH_AVAILABLE:
            self.error = "SeisBench is not installed (pip install -r requirements.txt)."
            return
        cls_name = _MODEL_CLASSES.get(self.model_name)
        if cls_name is None:
            self.error = f"Unknown model '{self.model_name}'."
            return
        key = (self.model_name, self.weights)
        if key in _CACHE:
            self.model = _CACHE[key]
            return
        try:
            model = getattr(sbm, cls_name).from_pretrained(self.weights)
            model.eval()
            _CACHE[key] = model
            self.model = model
        except Exception as exc:                              # noqa: BLE001
            self.error = (f"Could not load {cls_name} weights '{self.weights}': {exc}. "
                          "The weights download on first use; check the network "
                          "connection or the SeisBench cache folder.")

    def is_available(self) -> bool:
        return self.model is not None

    def pick_phases(self, stream, threshold: float = 0.3,
                    batch_size: int = DEFAULT_BATCH_SIZE) -> List[Dict]:
        """
        Pick P and S on an ObsPy Stream (all stations at once).

        Returns dicts with network, station, location, trace_id, phase, time
        (UTCDateTime of the probability peak), confidence, uncertainty_s,
        polarity "?", method.
        """
        if self.model is None:
            return []
        limit_torch_threads()
        # every SeisBench picker (GPD included) reads P_threshold / S_threshold
        kwargs = {"P_threshold": threshold, "S_threshold": threshold,
                  "batch_size": int(batch_size)}
        out = self.model.classify(stream, **kwargs)
        picks = []
        for p in getattr(out, "picks", []) or []:
            phase = str(p.phase).upper()
            if phase not in ("P", "S") or float(p.peak_value) < threshold:
                continue
            parts = str(p.trace_id).split(".")
            net, sta, loc = (parts + ["", "", ""])[:3]
            width = (float(p.end_time - p.start_time)
                     if p.start_time is not None and p.end_time is not None else np.nan)
            # half the above-threshold window, floored at one sample-scale value
            unc = float(np.clip(0.5 * width, 0.02, 1.0)) if np.isfinite(width) else (
                0.1 if phase == "P" else 0.2)
            pol, pol_p = "?", float("nan")
            if phase == "P" and getattr(p, "polarity", None) in ("U", "D"):
                pol = "+" if p.polarity == "U" else "-"
                pol_p = float(getattr(p, "polarity_value", float("nan")))
            picks.append({
                "network": net, "station": sta, "location": loc,
                "trace_id": str(p.trace_id), "phase": phase,
                "time": p.peak_time, "confidence": float(p.peak_value),
                "uncertainty_s": unc, "polarity": pol, "polarity_prob": pol_p,
                "method": f"{self.model_name}:{self.weights}",
            })
        return picks


def load_phase_picker_model(model_name: str = "phasenet", weights: Optional[str] = None):
    return PhasePicker(model_name, weights)


def pick_phases_ensemble(stream, models: Optional[List[str]] = None,
                         threshold: float = 0.3, tolerance_s: float = 0.5,
                         weights: Optional[str] = None) -> List[Dict]:
    """
    Combine several pickers.  Picks of the same phase at the same station within
    ``tolerance_s`` are merged into one: confidence-weighted mean time, the
    spread between models added to the uncertainty, and the list of models that
    agreed.  Only models that actually loaded contribute; if none did, the
    result is empty (no fallback picks are invented).
    """
    models = models or ["phasenet", "eqtransformer"]
    all_picks = []
    for name in models:
        picker = PhasePicker(name, weights)
        if picker.is_available():
            all_picks.extend(picker.pick_phases(stream, threshold))

    groups: List[List[Dict]] = []
    for pk in sorted(all_picks, key=lambda d: (d["trace_id"], d["phase"], float(d["time"].timestamp))):
        g = groups[-1] if groups else None
        if (g and g[0]["trace_id"] == pk["trace_id"] and g[0]["phase"] == pk["phase"]
                and abs(float(pk["time"] - g[-1]["time"])) <= tolerance_s):
            g.append(pk)
        else:
            groups.append([pk])

    merged = []
    for g in groups:
        w = np.array([p["confidence"] for p in g])
        t0 = g[0]["time"]
        dt = np.array([float(p["time"] - t0) for p in g])
        tm = float(np.sum(w * dt) / np.sum(w))
        spread = float(np.std(dt)) if len(g) > 1 else 0.0
        base = dict(g[int(np.argmax(w))])
        base.update({
            "time": t0 + tm,
            "confidence": float(np.mean(w)),
            "uncertainty_s": float(np.hypot(np.mean([p["uncertainty_s"] for p in g]), spread)),
            "n_models": len(g),
            "method": "ensemble(" + ",".join(sorted({p["method"] for p in g})) + ")",
        })
        merged.append(base)
    return merged
