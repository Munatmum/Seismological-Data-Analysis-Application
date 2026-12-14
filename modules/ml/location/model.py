"""
ML starting location for the Earthquake Location module.

A gradient-boosted regressor is trained, per network, on SYNTHETIC events:
sources are scattered through a box around the stations, P and S arrival
times are computed with the project's own travel-time engine and velocity
model, pick noise and missing picks are added, and the model learns to map
the pattern of relative arrival times to the hypocentre.

Inputs (per station, fixed order):
    P time minus the earliest P time on the event   (NaN if no P pick)
    S - P time                                      (NaN if no S pick)
Relative times remove the unknown origin time.  Missing picks are handled
natively by HistGradientBoostingRegressor.

Outputs: epicentre east/north offset (km) from the network centroid, and
depth (km).  Point values come from median (quantile 0.5) regression; the
68 % intervals are split-conformal: the 16th-84th percentiles of the held-out
synthetic residuals, computed separately for events with few and with many
P picks, so they are calibrated by construction and never cross the median.  The result is meant as the STARTING POINT and search centre of
the physics-based locator (``locate_event(initial=...)``) and as an
independent check on it; the locator's posterior remains the location of
record.  Training takes tens of seconds and is cached per network.
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np

KM_PER_DEG = 111.195

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    SKLEARN_AVAILABLE = True
except Exception:                                            # noqa: BLE001
    SKLEARN_AVAILABLE = False


class NetworkLocationML:
    """Simulation-trained location regressor for one station network."""

    #: P-pick count bins for the conformal intervals: [3-4], [5-7], [8+]
    NP_BINS = (3, 5, 8)

    def __init__(self, stations: Dict[str, Any], engine, depth_max_km: float = 40.0,
                 half_width_km: Optional[float] = None, n_train: int = 30000,
                 sigma_p: float = 0.10, sigma_s: float = 0.20,
                 p_missing: float = 0.15, s_missing: float = 0.35, seed: int = 0):
        self.codes = sorted(c for c, s in stations.items() if s.has_coordinates())
        if len(self.codes) < 3:
            raise ValueError("at least three stations with coordinates are needed")
        self.sta = {c: stations[c] for c in self.codes}
        self.engine = engine
        lat = np.array([self.sta[c].latitude for c in self.codes])
        lon = np.array([self.sta[c].longitude for c in self.codes])
        self.lat0, self.lon0 = float(lat.mean()), float(lon.mean())
        self.coslat = math.cos(math.radians(self.lat0))
        sx, sy = self._xy(lat, lon)
        aperture = float(np.max(np.hypot(sx, sy)))
        self.half_width_km = float(half_width_km or min(max(2.5 * aperture, 60.0), 300.0))
        self.depth_max_km = float(depth_max_km)
        self.n_train = int(n_train)
        self.sigma_p, self.sigma_s = sigma_p, sigma_s
        self.p_missing, self.s_missing = p_missing, s_missing
        self.seed = seed
        self.models: Dict[str, Any] = {}
        self.intervals: Dict[Any, Any] = {}
        self.metrics: Dict[str, Any] = {}

    # ------------------------------------------------------------ geometry
    def _xy(self, lat, lon):
        return ((np.asarray(lon) - self.lon0) * KM_PER_DEG * self.coslat,
                (np.asarray(lat) - self.lat0) * KM_PER_DEG)

    def _latlon(self, x, y):
        return (self.lat0 + np.asarray(y) / KM_PER_DEG,
                self.lon0 + np.asarray(x) / (KM_PER_DEG * self.coslat))

    def fingerprint(self) -> str:
        key = repr([(c, round(self.sta[c].latitude, 4), round(self.sta[c].longitude, 4))
                    for c in self.codes]) + repr(getattr(self.engine, "describe", lambda: {})())
        return hashlib.md5(key.encode()).hexdigest()[:12]

    # ------------------------------------------------------------ features
    def _features(self, tp: np.ndarray, ts: np.ndarray) -> np.ndarray:
        """tp, ts: (n, n_sta) absolute-ish times with NaN for missing picks."""
        t0 = np.nanmin(tp, axis=1, keepdims=True)
        return np.hstack([tp - t0, ts - tp]).astype(np.float32)

    def _travel_times(self, lat, lon, dep):
        n = len(lat)
        tp = np.full((n, len(self.codes)), np.nan)
        ts = np.full((n, len(self.codes)), np.nan)
        for j, c in enumerate(self.codes):
            s = self.sta[c]
            for ph, out in (("P", tp), ("S", ts)):
                a = self.engine.compute(ph, lat, lon, dep, s.latitude, s.longitude,
                                        float(getattr(s, "elevation_m", 0.0) or 0.0))
                out[:, j] = np.asarray(a.time, dtype=float).ravel()
        return tp, ts

    def _simulate(self, n: int, rng):
        x = rng.uniform(-self.half_width_km, self.half_width_km, n)
        y = rng.uniform(-self.half_width_km, self.half_width_km, n)
        z = rng.uniform(0.0, self.depth_max_km, n)
        lat, lon = self._latlon(x, y)
        tp, ts = self._travel_times(lat, lon, z)
        tp = tp + rng.normal(0, self.sigma_p, tp.shape)
        ts = ts + rng.normal(0, self.sigma_s, ts.shape)
        tp[rng.random(tp.shape) < self.p_missing] = np.nan
        ts[rng.random(ts.shape) < self.s_missing] = np.nan
        ok = np.sum(np.isfinite(tp), axis=1) >= 3
        return self._features(tp[ok], ts[ok]), np.column_stack([x, y, z])[ok]

    # ------------------------------------------------------------ training
    def fit(self, progress=None) -> Dict[str, Any]:
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn is required for the ML location (pip install scikit-learn)")
        t0 = time.time()
        rng = np.random.default_rng(self.seed)
        if progress:
            progress(0.05, "computing synthetic travel times")
        X, Y = self._simulate(self.n_train, rng)
        Xt, Yt = self._simulate(max(2000, self.n_train // 10), rng)
        names = ("x", "y", "z")
        for i, nm in enumerate(names):
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=0.5, max_iter=400, learning_rate=0.1,
                max_leaf_nodes=63, l2_regularization=1e-3, random_state=self.seed)
            m.fit(X, Y[:, i])
            self.models[nm] = m
            if progress:
                progress(0.1 + 0.6 * (i + 1) / 3, f"trained {nm}")
        # split-conformal intervals from a held-out synthetic set
        Xc, Yc = self._simulate(max(4000, self.n_train // 5), rng)
        npc = np.sum(np.isfinite(Xc[:, :len(self.codes)]), axis=1)
        self.intervals = {}
        for i, nm in enumerate(names):
            res = Yc[:, i] - self.models[nm].predict(Xc)
            for b_lo, b_hi in zip(self.NP_BINS, self.NP_BINS[1:] + (10 ** 6,)):
                sel = (npc >= b_lo) & (npc < b_hi)
                r = res[sel] if sel.sum() >= 50 else res
                self.intervals[(nm, b_lo)] = (float(np.percentile(r, 16)),
                                              float(np.percentile(r, 84)))
        if progress:
            progress(0.9, "checking on held-out events")
        pred = {nm: self.models[nm].predict(Xt) for nm in names}
        npt = np.sum(np.isfinite(Xt[:, :len(self.codes)]), axis=1)
        epi = np.hypot(pred["x"] - Yt[:, 0], pred["y"] - Yt[:, 1])
        dz = pred["z"] - Yt[:, 2]
        cover = {}
        for i, nm in enumerate(names):
            lo = np.array([self._interval(nm, n)[0] for n in npt])
            hi = np.array([self._interval(nm, n)[1] for n in npt])
            r = Yt[:, i] - pred[nm]
            cover[nm] = float(np.mean((r >= lo) & (r <= hi)))
        self.metrics = {
            "n_train": int(len(X)), "n_test": int(len(Xt)),
            "half_width_km": self.half_width_km, "depth_max_km": self.depth_max_km,
            "epicentre_error_median_km": float(np.median(epi)),
            "epicentre_error_p90_km": float(np.percentile(epi, 90)),
            "depth_error_median_abs_km": float(np.median(np.abs(dz))),
            "interval_coverage_68": cover,
            "train_seconds": round(time.time() - t0, 1),
        }
        return self.metrics

    def _interval(self, nm, n_p):
        b = max([x for x in self.NP_BINS if x <= max(n_p, self.NP_BINS[0])])
        return self.intervals[(nm, b)]

    # ------------------------------------------------------------ inference
    def predict(self, picks: Sequence[Any]) -> Dict[str, Any]:
        if not self.models:
            raise RuntimeError("call fit() first")
        tp = np.full((1, len(self.codes)), np.nan)
        ts = np.full((1, len(self.codes)), np.nan)
        idx = {c: j for j, c in enumerate(self.codes)}
        ref = None
        for p in picks:
            if not getattr(p, "is_usable", lambda: True)() or p.station not in idx:
                continue
            ref = ref or p.time
            t = float(p.time - ref)
            arr = ts if p.phase_type == "S" else tp
            j = idx[p.station]
            if not np.isfinite(arr[0, j]) or t < arr[0, j]:
                arr[0, j] = t
        n_p = int(np.isfinite(tp).sum())
        if n_p < 3:
            return {"ok": False, "reason": f"{n_p} P picks at trained stations (need 3)"}
        X = self._features(tp, ts)
        med = {nm: float(self.models[nm].predict(X)[0]) for nm in ("x", "y", "z")}
        rng_ = {nm: (med[nm] + self._interval(nm, n_p)[0], med[nm] + self._interval(nm, n_p)[1])
                for nm in ("x", "y", "z")}
        lat, lon = self._latlon(med["x"], med["y"])
        edge = max(abs(med["x"]), abs(med["y"])) > 0.9 * self.half_width_km
        return {
            "ok": True, "latitude": float(lat), "longitude": float(lon),
            "depth_km": float(np.clip(med["z"], 0.0, self.depth_max_km)),
            "x_km": med["x"], "y_km": med["y"],
            "x_range_km": rng_["x"], "y_range_km": rng_["y"],
            "depth_range_km": (max(rng_["z"][0], 0.0), rng_["z"][1]),
            "n_p": n_p, "n_s": int(np.isfinite(ts).sum()),
            "near_box_edge": bool(edge),
            "method": "gradient-boosted regression on synthetic travel times (conformal 68% intervals)",
        }


# backward-compatible names --------------------------------------------------
LocationEstimator = NetworkLocationML


def estimate_initial_location_ml(picks, stations, engine, **kw) -> Dict[str, Any]:
    """Train (uncached) and predict in one call; prefer NetworkLocationML in apps."""
    m = NetworkLocationML(stations, engine, **kw)
    m.fit()
    return m.predict(picks)
