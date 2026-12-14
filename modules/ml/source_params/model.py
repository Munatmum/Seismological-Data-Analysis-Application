"""
ML source-parameter estimation: a 1-D CNN deep ensemble trained on synthetic
Brune spectra (see train_cnn.py, synth.py, features.py).

What the network does and does not do
-------------------------------------
The CNN replaces the *spectral fitting* step only.  From one station spectrum
it predicts the three spectral-shape parameters, each with an uncertainty:

    log10 Omega0   (displacement plateau, m s)
    log10 fc       (corner frequency, Hz)
    t*             (whole-path attenuation, s)

The physical source parameters are then computed from those exactly as the
rest of the application computes them (modules/ibspe/models.py,
``compute_source_physics``): M0 from Omega0 with the radiation pattern, free
surface, density, velocity and hypocentral distance; Mw from Hanks & Kanamori;
radius from fc; stress drop from Eshelby.  Uncertainties are propagated by
Monte Carlo through those formulas.  So the ML part is checkable: its Omega0,
fc and t* can be compared directly with the least-squares fit and with the
IB-SPE MCMC posterior on the same spectrum.

Inference uses NumPy only; PyTorch is needed only to retrain.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from .features import featurize, MIN_VALID_BINS, FREQ_GRID
from .cnn_numpy import load_ensemble, predict_ensemble

HERE = os.path.dirname(os.path.abspath(__file__))
# Version 2 of the ensemble, trained with low-frequency noise and site resonances
# in the training set (see train_cnn.py).
DEFAULT_WEIGHTS = os.path.join(HERE, "weights", "spectral_cnn_v2")

#: Phase-dependent physical constants (Boore & Boatwright 1984; Madariaga 1976).
PHASE_DEFAULTS = {
    "S": {"F": 0.63, "kc": 0.37},
    "P": {"F": 0.52, "kc": 0.32},
}


def _source_physics(omega0, fc, dist_km, rho, c_source, beta, F, kc, free_surface):
    """Delegate to the application's own physics so ML and MCMC share one formula."""
    from modules.ibspe.models import compute_source_physics
    return compute_source_physics(omega0, fc, dist_km, rho=rho, beta=c_source, F=F,
                                  kc=kc, free_surface=free_surface, beta_radius=beta)


class SourceParamsMLModel:
    """Load the CNN ensemble once; predict per station spectrum."""

    def __init__(self, weights_path: Optional[str] = None):
        base = weights_path or DEFAULT_WEIGHTS
        base = base[:-4] if base.endswith(".npz") else base
        self.weights_path = base + ".npz"
        self.meta: Dict[str, Any] = {}
        self.members = []
        self.available = False
        self.error = ""
        try:
            self.members = load_ensemble(self.weights_path)
            z = np.load(self.weights_path)
            self.y_mean, self.y_std = z["y_mean"], z["y_std"]
            if os.path.exists(base + ".json"):
                with open(base + ".json", encoding="utf-8") as fh:
                    self.meta = json.load(fh)
            self.available = len(self.members) > 0
        except Exception as exc:                              # noqa: BLE001
            self.error = (f"CNN weights could not be loaded from {self.weights_path}: {exc}. "
                          "Run `python -m modules.ml.source_params.train_cnn` to create them.")

    # ------------------------------------------------------------------
    @property
    def method(self) -> str:
        n = len(self.members)
        return f"1-D CNN ensemble ({n} networks, trained on synthetic Brune spectra)"

    def is_available(self) -> bool:
        return self.available

    def predict_spectral(self, freqs, spectrum, motion: str = "Velocity",
                         noise_spectrum=None, fmin=None, fmax=None,
                         snr_min: float = 2.0) -> Dict[str, Any]:
        """Omega0, fc, t* (with 1-sigma) from one spectrum."""
        if not self.available:
            return {"ok": False, "reason": self.error or "model not loaded"}
        x, ref, n_valid = featurize(freqs, spectrum, motion, noise_spectrum,
                                    fmin, fmax, snr_min)
        if n_valid < MIN_VALID_BINS or not np.isfinite(ref):
            return {"ok": False, "n_valid_bins": n_valid,
                    "reason": f"only {n_valid} usable frequency points on the "
                              f"{FREQ_GRID[0]:.1f}-{FREQ_GRID[-1]:.0f} Hz grid "
                              f"(need {MIN_VALID_BINS})"}
        mu, sd = predict_ensemble(self.members, x[None], self.y_mean, self.y_std)
        mu, sd = mu[0], sd[0]
        usable = FREQ_GRID[x[1] > 0]
        out = {
            "ok": True,
            "log10_omega0": float(mu[0] + ref), "sd_log10_omega0": float(sd[0]),
            "omega0": float(10 ** (mu[0] + ref)),
            "log10_fc": float(mu[1]), "sd_log10_fc": float(sd[1]),
            "fc_hz": float(10 ** mu[1]),
            "tstar_s": float(mu[2]), "sd_tstar_s": float(sd[2]),
            "n_valid_bins": n_valid,
            "band_hz": (float(usable[0]), float(usable[-1])),
        }
        # fc outside the usable band is extrapolation: say so
        out["fc_outside_band"] = bool(out["fc_hz"] > usable[-1] or out["fc_hz"] < usable[0])
        return out

    def predict(self, freqs, spectrum, distance_km: float, motion: str = "Velocity",
                phase: str = "S", noise_spectrum=None, fmin=None, fmax=None,
                rho: float = 2700.0, beta: float = 3500.0, alpha: float = 6000.0,
                F: Optional[float] = None, kc: Optional[float] = None,
                free_surface: float = 2.0, n_mc: int = 4000,
                seed: int = 0) -> Dict[str, Any]:
        """
        Physical source parameters from one station spectrum.

        Units: rho kg/m3, beta and alpha m/s, distance km (hypocentral).
        Returns medians and 16th-84th percentiles from Monte Carlo propagation.
        """
        sp = self.predict_spectral(freqs, spectrum, motion, noise_spectrum, fmin, fmax)
        if not sp.get("ok"):
            return sp
        ph = "P" if str(phase).upper().startswith("P") else "S"
        F = PHASE_DEFAULTS[ph]["F"] if F is None else F
        kc = PHASE_DEFAULTS[ph]["kc"] if kc is None else kc
        c_src = alpha if ph == "P" else beta

        rng = np.random.default_rng(seed)
        lo = rng.normal(sp["log10_omega0"], sp["sd_log10_omega0"], n_mc)
        lf = rng.normal(sp["log10_fc"], sp["sd_log10_fc"], n_mc)
        phys = _source_physics(10 ** lo, 10 ** lf, float(distance_km), rho, c_src,
                               beta, F, kc, free_surface)
        q = lambda a: tuple(float(v) for v in np.percentile(a, [50, 16, 84]))
        mw50, mw16, mw84 = q(phys["Mw"])
        sd50, sd16, sd84 = q(phys["stress_drop_mpa"])
        r50, r16, r84 = q(phys["radius_m"])
        m0 = q(phys["M0"])
        sp.update({
            "phase": ph, "distance_km": float(distance_km),
            "Mw": mw50, "Mw_p16": mw16, "Mw_p84": mw84,
            "M0": m0[0], "M0_p16": m0[1], "M0_p84": m0[2],
            "stress_drop_mpa": sd50, "stress_drop_p16": sd16, "stress_drop_p84": sd84,
            "radius_m": r50, "radius_p16": r16, "radius_p84": r84,
            "constants": {"rho": rho, "c_source": c_src, "beta_radius": beta, "F": F,
                          "kc": kc, "free_surface": free_surface},
            "method": self.method,
        })
        return sp

    def predict_composites(self, composites: List[Dict[str, Any]], motion: str = "Velocity",
                           fmin=None, fmax=None, **physics) -> List[Dict[str, Any]]:
        """Run on the station composites built in the Analysis tab."""
        rows = []
        for c in composites:
            r = self.predict(c["frequency_axis"], c["composite_spectrum"],
                             c.get("dist", np.nan), motion=motion,
                             phase=c.get("phase", "S"), fmin=fmin, fmax=fmax, **physics)
            r["station"] = c.get("station", "")
            r["event_id"] = c.get("event_id", "")
            rows.append(r)
        return rows


def network_average(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Event-level values: mean log M0 (-> Mw), median fc and stress drop."""
    good = [r for r in rows if r.get("ok") and np.isfinite(r.get("M0", np.nan))]
    if not good:
        return {"ok": False}
    lm = np.log10([r["M0"] for r in good])
    m0 = 10 ** lm.mean()
    return {
        "ok": True, "n_stations": len(good),
        "M0": float(m0), "Mw": float((2 / 3) * (np.log10(m0) - 9.1)),
        "Mw_sd": float((2 / 3) * lm.std(ddof=1)) if len(good) > 1 else float("nan"),
        "fc_hz": float(np.median([r["fc_hz"] for r in good])),
        "stress_drop_mpa": float(np.median([r["stress_drop_mpa"] for r in good])),
        "tstar_s": float(np.median([r["tstar_s"] for r in good])),
    }


_CACHE: Dict[str, SourceParamsMLModel] = {}


def load_source_params_model(model_type: str = "cnn",
                             model_path: Optional[str] = None) -> SourceParamsMLModel:
    """Cached loader (``model_type`` kept for backward compatibility)."""
    key = model_path or DEFAULT_WEIGHTS
    if key not in _CACHE:
        _CACHE[key] = SourceParamsMLModel(model_path)
    return _CACHE[key]
