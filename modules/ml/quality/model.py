"""
Waveform quality control: interpretable features + unsupervised anomaly scoring.

Two layers, deliberately kept apart so a student can see why a trace was flagged:

1. Physical checks, each with a stated threshold (``TraceQC.flags``):
   SNR from windows around the P pick (noise before, signal after) when a pick
   exists; clipping as flat-topped runs at the extreme amplitude (not "many
   samples near the maximum", which every large smooth arrival has); dead or
   zero-filled stretches; spikes (single-sample jumps many MADs from the
   rest); mains hum (50/60 Hz line power); long-period drift.

2. An IsolationForest over the standardised feature vectors of all traces
   loaded together.  Its score is reported as a robust z-score (median/MAD of
   the scores in this set) and a trace is called unusual only above 3.5, so
   no fixed share of outliers is forced.  It is reported beside the physical
   flags, never instead of them.

Optionally, a classifier can be trained on the user's own accept/reject
decisions (``fit_from_labels``) and then predicts the probability that a new
trace would be accepted.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    SKLEARN_AVAILABLE = True
except Exception:                                            # noqa: BLE001
    SKLEARN_AVAILABLE = False

FEATURES = ["snr_db", "clip_frac", "dead_frac", "spike_ratio", "kurtosis_log",
            "hum_ratio_db", "drift_sigma", "band_low", "band_mid", "band_high", "f_dom_log"]

THRESHOLDS = {
    "snr_db_low": 6.0,          # < 6 dB (amplitude ratio 2) -> low SNR
    "clip_frac": 0.001,         # > 0.1 % of samples in flat runs at the extreme
    "dead_frac": 0.02,          # > 2 % of samples in constant (dead) stretches
    "spike_ratio": 2.0,         # one sample > 2 x everything else within +-1 s
    "hum_ratio_db": 15.0,       # line frequency 15 dB above its neighbourhood
    "drift_sigma": 3.0,         # end-to-end offset > 3 sd
}


def _p_pick_offset(tr) -> Optional[float]:
    """P pick from SAC header 'a' (seconds after the trace start, b = 0 convention)."""
    sac = getattr(tr.stats, "sac", None)
    if sac is None:
        return None
    a, b = sac.get("a", None), sac.get("b", 0.0) or 0.0
    if a is None or abs(float(a) + 12345.0) < 1e-3:
        return None
    return float(a) - float(b)


def _runs(mask: np.ndarray, min_len: int) -> int:
    """Number of samples in runs of True at least min_len long."""
    if not mask.any():
        return 0
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    lens = ends - starts
    return int(lens[lens >= min_len].sum())


def trace_features(tr, p_offset_s: Optional[float] = None,
                   noise_s: float = 5.0, signal_s: float = 10.0) -> Dict[str, Any]:
    x = np.asarray(tr.data, dtype=float)
    fs = float(tr.stats.sampling_rate)
    n = x.size
    out: Dict[str, Any] = {"id": tr.id, "npts": n, "sampling_rate": fs}
    if n < 50 or not np.all(np.isfinite(x)):
        out["error"] = "too short or non-finite samples"
        return out
    xd = x - np.median(x)

    # SNR around the P pick if there is one, else a fixed early/late split
    p = p_offset_s if p_offset_s is not None else _p_pick_offset(tr)
    if p is not None and noise_s < p < n / fs - 1.0:
        i = int(p * fs)
        noise = xd[max(0, i - int(noise_s * fs)): i - int(0.2 * fs)]
        sig = xd[i: i + int(signal_s * fs)]
        out["snr_basis"] = "P pick"
    else:
        noise, sig = xd[: max(int(0.1 * n), 10)], xd[int(0.2 * n): int(0.6 * n)]
        out["snr_basis"] = "fixed fractions (no pick)"
    rn = np.sqrt(np.mean(noise ** 2)) if noise.size else np.nan
    rs = np.sqrt(np.mean(sig ** 2)) if sig.size else np.nan
    out["snr_db"] = float(20 * np.log10(rs / rn)) if rn > 0 and rs > 0 else 60.0

    # clipping: flat runs (>= 3 identical samples) at the extreme amplitude
    amax = np.max(np.abs(xd))
    near = np.abs(xd) >= 0.995 * amax
    flat = np.concatenate([[False], np.diff(x) == 0])
    out["clip_frac"] = _runs(near & flat, 3) / n
    # dead stretches: >= 1 s of identical samples anywhere
    out["dead_frac"] = _runs(flat, max(int(fs), 5)) / n
    # spikes: a single-sample outlier stands far above EVERYTHING around it.
    # Residual from a 5-point running median, compared with the largest
    # amplitude within +-1 s excluding the sample's own neighbours -- a big
    # impulsive arrival has large neighbours and is not a spike.
    from scipy.signal import medfilt
    r = np.abs(xd - medfilt(xd, 5))
    cand = np.argsort(r)[-5:]
    half = max(int(fs), 10)
    ratio = 0.0
    for i in cand:
        lo, hi = max(0, i - half), min(n, i + half + 1)
        win = np.abs(xd[lo:hi]).copy()
        win[max(0, i - 2 - lo): i + 3 - lo] = 0.0
        ratio = max(ratio, float(r[i] / (win.max() + 1e-12)))
    out["spike_ratio"] = ratio
    # kurtosis (log, since it spans decades)
    m2 = np.mean(xd ** 2)
    out["kurtosis_log"] = float(np.log10(max(np.mean(xd ** 4) / max(m2 ** 2, 1e-30), 1e-3)))
    # spectrum
    w = np.hanning(n)
    spec = np.abs(np.fft.rfft(xd * w)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / fs)
    tot = spec[f > 0.05].sum() + 1e-30

    def band(lo, hi):
        sel = (f >= lo) & (f < hi)
        return float(np.log10(spec[sel].sum() / tot + 1e-12)) if sel.any() else -12.0
    nyq = fs / 2
    out["band_low"] = band(0.05, 1.0)
    out["band_mid"] = band(1.0, min(5.0, nyq))
    out["band_high"] = band(5.0, nyq) if nyq > 5 else -12.0
    sel = f > 0.2
    out["f_dom_log"] = float(np.log10(f[sel][np.argmax(spec[sel])])) if sel.any() else 0.0
    hum = []
    for f0 in (50.0, 60.0):
        if f0 < nyq - 1:
            on = spec[np.abs(f - f0) < 0.3].mean()
            off = spec[(np.abs(f - f0) > 1.0) & (np.abs(f - f0) < 4.0)].mean()
            hum.append(10 * np.log10(on / max(off, 1e-30)))
    out["hum_ratio_db"] = float(max(hum)) if hum else 0.0
    k = max(int(0.05 * n), 5)
    out["drift_sigma"] = float(abs(xd[-k:].mean() - xd[:k].mean()) / (xd.std() + 1e-12))
    return out


def physical_flags(feat: Dict[str, Any]) -> List[str]:
    T, fl = THRESHOLDS, []
    if "error" in feat:
        return [feat["error"]]
    if feat["snr_db"] < T["snr_db_low"]:
        fl.append(f"low SNR {feat['snr_db']:.1f} dB ({feat['snr_basis']})")
    if feat["clip_frac"] > T["clip_frac"]:
        fl.append(f"clipped ({100 * feat['clip_frac']:.2f} % flat-topped samples)")
    if feat["dead_frac"] > T["dead_frac"]:
        fl.append(f"dead/zero-filled stretches ({100 * feat['dead_frac']:.1f} %)")
    if feat["spike_ratio"] > T["spike_ratio"]:
        fl.append(f"spike (one sample {feat['spike_ratio']:.1f} x its surroundings)")
    if feat["hum_ratio_db"] > T["hum_ratio_db"]:
        fl.append(f"mains hum (+{feat['hum_ratio_db']:.0f} dB at 50/60 Hz)")
    if feat["drift_sigma"] > T["drift_sigma"]:
        fl.append(f"baseline drift ({feat['drift_sigma']:.1f} sd)")
    return fl


class TraceQC:
    """Run the QC over a set of traces; optional user-label classifier."""

    def __init__(self):
        self.classifier = None

    def assess(self, traces: Sequence[Any], names: Optional[Sequence[str]] = None,
               p_offsets: Optional[Sequence[Optional[float]]] = None) -> List[Dict[str, Any]]:
        names = list(names) if names is not None else [tr.id for tr in traces]
        p_offsets = list(p_offsets) if p_offsets is not None else [None] * len(traces)
        rows = []
        for tr, nm, p in zip(traces, names, p_offsets):
            feat = trace_features(tr, p)
            flags = physical_flags(feat)
            rows.append({"trace_name": nm, **feat, "flags": flags})
        X, idx = self._matrix(rows)
        if SKLEARN_AVAILABLE and len(idx) >= 8:
            Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
            iso = IsolationForest(random_state=0, n_estimators=300)
            iso.fit(Z)
            score = -iso.score_samples(Z)            # higher = more unusual
            # A trace is "unusual in this set" only when its score is a robust
            # outlier among the scores (median + 3.5 MAD).  Neither a fixed
            # contamination (always flags that share) nor sklearn's "auto"
            # offset (flags ~25 % of 20 identical traces) is used.
            med = np.median(score)
            mad = 1.4826 * np.median(np.abs(score - med)) + 1e-9
            for k, i in enumerate(idx):
                rows[i]["anomaly_score"] = float((score[k] - med) / mad)
                rows[i]["unusual_in_set"] = bool((score[k] - med) / mad > 3.5)
        if self.classifier is not None and len(idx):
            proba = self.classifier.predict_proba(X)[:, 1]
            for k, i in enumerate(idx):
                rows[i]["p_accept"] = float(proba[k])
        for r in rows:
            r["passed"] = not r["flags"]
            # 100 minus 20 per physical flag, minus 10 if unusual in the set
            r["quality_score"] = int(max(0, 100 - 20 * len(r["flags"])
                                         - (10 if r.get("unusual_in_set") else 0)))
        return rows

    @staticmethod
    def _matrix(rows):
        idx = [i for i, r in enumerate(rows) if "error" not in r]
        X = np.array([[rows[i][k] for k in FEATURES] for i in idx], dtype=float)
        return X, idx

    def fit_from_labels(self, rows: List[Dict[str, Any]], accepted: Sequence[bool]) -> Dict[str, Any]:
        """Learn the user's own accept/reject decisions (needs both classes)."""
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn is required")
        X, idx = self._matrix(rows)
        y = np.asarray(accepted, dtype=int)[idx]
        if len(set(y)) < 2 or len(y) < 10:
            raise ValueError("need at least 10 labelled traces including both accepted and rejected")
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                     class_weight="balanced", random_state=0, oob_score=True)
        clf.fit(X, y)
        self.classifier = clf
        imp = sorted(zip(FEATURES, clf.feature_importances_), key=lambda t: -t[1])
        return {"oob_accuracy": float(clf.oob_score_), "n": int(len(y)),
                "importance": [(k, round(float(v), 3)) for k, v in imp]}
