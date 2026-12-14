"""
One-dimensional velocity models and the time-depth mapping they define.

Both moveout correction and common-conversion-point migration need the same thing: for a
given ray parameter, the relation between the delay of a Ps conversion and the depth it
came from,

    t_ps(p, z) = integral_0^z [ sqrt(1/Vs^2 - p^2) - sqrt(1/Vp^2 - p^2) ] dz'      (1)

This module owns that relation so the two never disagree. Models can come from ObsPy's
TauP tables (iasp91, ak135, ...), from a user-supplied CSV, or from the built-in
fallback table, which makes the module usable with no network access and no ObsPy.

Piercing points
---------------
:meth:`VelocityModel1D.piercing_offsets` returns the horizontal distance travelled by
the converted phase between the surface and each depth,

    x(p, z) = integral_0^z  p / sqrt(1/Vs^2 - p^2) dz'                             (2)

which is what places a conversion at the right map position in a CCP volume rather than
under the station.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = [
    "VelocityModel1D",
    "BUILTIN_MODELS",
    "load_model",
    "EARTH_RADIUS_KM",
]

EARTH_RADIUS_KM: float = 6371.0

#: Layered approximations of the standard models, depth (km), Vp, Vs (km/s).
#: Used when ObsPy is unavailable; adequate for crustal work to ~100 km.
BUILTIN_MODELS: Dict[str, np.ndarray] = {
    "iasp91": np.array([
        [0.0, 5.800, 3.360], [20.0, 5.800, 3.360],
        [20.0, 6.500, 3.750], [35.0, 6.500, 3.750],
        [35.0, 8.040, 4.470], [77.5, 8.045, 4.485],
        [120.0, 8.050, 4.500], [165.0, 8.175, 4.509],
        [210.0, 8.300, 4.518], [260.0, 8.483, 4.609],
        [310.0, 8.665, 4.696], [360.0, 8.847, 4.783],
        [410.0, 9.030, 4.870],
    ]),
    "ak135": np.array([
        [0.0, 5.800, 3.460], [20.0, 5.800, 3.460],
        [20.0, 6.500, 3.850], [35.0, 6.500, 3.850],
        [35.0, 8.040, 4.480], [77.5, 8.045, 4.490],
        [120.0, 8.050, 4.500], [165.0, 8.175, 4.509],
        [210.0, 8.300, 4.518], [260.0, 8.483, 4.609],
        [310.0, 8.665, 4.696], [360.0, 8.847, 4.783],
        [410.0, 9.030, 4.870],
    ]),
}


@dataclass
class VelocityModel1D:
    """
    Depth-sampled Vp and Vs, with the integrals receiver-function work needs.

    Attributes:
        name: label carried into provenance.
        depth: monotonically increasing depths in km.
        vp, vs: velocities in km/s at those depths.
    """

    name: str
    depth: np.ndarray
    vp: np.ndarray
    vs: np.ndarray

    def __post_init__(self) -> None:
        self.depth = np.asarray(self.depth, dtype=float)
        self.vp = np.asarray(self.vp, dtype=float)
        self.vs = np.asarray(self.vs, dtype=float)
        if not (self.depth.size == self.vp.size == self.vs.size):
            raise ValueError("depth, vp and vs must have the same length")
        if self.depth.size < 2:
            raise ValueError("a velocity model needs at least two depth samples")
        if np.any(np.diff(self.depth) < 0):
            raise ValueError("depths must be non-decreasing")
        if np.any(self.vp <= 0) or np.any(self.vs <= 0):
            raise ValueError("velocities must be positive")
        if np.any(self.vs >= self.vp):
            raise ValueError("Vs must be smaller than Vp at every depth")

    # -- construction -----------------------------------------------------

    @classmethod
    def from_builtin(cls, name: str = "iasp91") -> "VelocityModel1D":
        key = str(name).strip().lower()
        if key not in BUILTIN_MODELS:
            raise ValueError(f"unknown built-in model {name!r}; "
                             f"available: {sorted(BUILTIN_MODELS)}")
        table = BUILTIN_MODELS[key]
        return cls(name=key, depth=table[:, 0], vp=table[:, 1], vs=table[:, 2])

    @classmethod
    def from_taup(cls, name: str = "iasp91", max_depth: float = 800.0,
                  step: float = 1.0) -> "VelocityModel1D":
        """
        Sample an ObsPy TauP model.

        Falls back to :meth:`from_builtin` if ObsPy is unavailable, so the module keeps
        working offline; the returned ``name`` records which source was used.
        """
        try:
            from obspy.taup import TauPyModel

            taup = TauPyModel(model=name)
            layers = taup.model.s_mod.v_mod.layers
            # Use the model's own layer boundaries.  Velocities are linear within a
            # TauP layer, so the two end nodes of each layer represent it exactly, and a
            # first-order discontinuity (20 and 35 km in iasp91) stays a true step:
            # the node below an interface is placed 1e-6 km deeper than the one above.
            # Resampling every ``step`` km instead turned each jump into a 1 km ramp,
            # biasing Ps delays and piercing offsets by ~0.5 % (40 m at the Moho).
            dz, vp_l, vs_l = [], [], []
            for lay in layers:
                top, bot = float(lay["top_depth"]), float(lay["bot_depth"])
                if top >= float(max_depth):
                    break
                frac = 1.0 if bot <= max_depth else (max_depth - top) / (bot - top)
                b_vp = lay["top_p_velocity"] + frac * (lay["bot_p_velocity"] - lay["top_p_velocity"])
                b_vs = lay["top_s_velocity"] + frac * (lay["bot_s_velocity"] - lay["top_s_velocity"])
                t_depth = top + (1e-6 if dz and abs(dz[-1] - top) < 1e-9 else 0.0)
                dz += [t_depth, min(bot, float(max_depth))]
                vp_l += [float(lay["top_p_velocity"]), float(b_vp)]
                vs_l += [float(lay["top_s_velocity"]), float(b_vs)]
            depths, vp, vs = np.array(dz), np.array(vp_l), np.array(vs_l)
            good = (vp > 0) & (vs > 0)
            if good.sum() < 2:
                raise ValueError("TauP model has no usable crust/mantle layers")
            return cls(name=f"{name}", depth=depths[good], vp=vp[good], vs=vs[good])
        except Exception:                                       # noqa: BLE001
            model = cls.from_builtin(name)
            model.name = f"{name} (built-in table)"
            return model

    @classmethod
    def from_csv(cls, path: str | Path, name: Optional[str] = None) -> "VelocityModel1D":
        """
        Load a user model from CSV with columns ``depth_km, vp, vs`` (header optional).

        Raises:
            ValueError: if the file cannot be parsed into three numeric columns, rather
                than silently loading a truncated model.
        """
        p = Path(path)
        try:
            table = np.genfromtxt(p, delimiter=",", names=None, dtype=float,
                                  comments="#", skip_header=0)
            if table.ndim == 1:
                table = table.reshape(1, -1)
            if np.isnan(table).all(axis=1)[0]:                  # a header row
                table = np.genfromtxt(p, delimiter=",", dtype=float, comments="#",
                                      skip_header=1)
        except Exception as exc:                                # noqa: BLE001
            raise ValueError(f"could not read velocity model {p}: {exc}") from exc

        table = np.atleast_2d(table)
        if table.shape[1] < 3 or np.isnan(table[:, :3]).any():
            raise ValueError(
                f"{p} must have three numeric columns: depth_km, vp, vs")
        return cls(name=name or p.stem, depth=table[:, 0], vp=table[:, 1], vs=table[:, 2])

    # -- the integrals ----------------------------------------------------

    def _slowness_terms(self, rayp: float, depths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        vp = np.interp(depths, self.depth, self.vp)
        vs = np.interp(depths, self.depth, self.vs)
        p2 = float(rayp) ** 2
        with np.errstate(invalid="ignore"):
            eta_p = np.sqrt(np.maximum(1.0 / vp ** 2 - p2, 0.0))
            eta_s = np.sqrt(np.maximum(1.0 / vs ** 2 - p2, 0.0))
        return eta_p, eta_s

    def ps_delay(self, rayp: float, depths: np.ndarray) -> np.ndarray:
        """
        Ps conversion delay behind the direct P for each depth, Eq. 1.

        Args:
            rayp: ray parameter, s/km.
            depths: depths in km, increasing from 0.

        Returns:
            Delays in seconds, same shape as ``depths``, starting at 0.
        """
        z = np.asarray(depths, dtype=float)
        eta_p, eta_s = self._slowness_terms(rayp, z)
        integrand = eta_s - eta_p
        return np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1])
                                                * np.diff(z))])

    def piercing_offsets(self, rayp: float, depths: np.ndarray) -> np.ndarray:
        """
        Horizontal distance (km) travelled by the converted S leg down to each depth, Eq. 2.

        This is what moves a conversion from beneath the station to where it actually
        happened; ignoring it smears a dipping interface and biases CCP depths.
        """
        z = np.asarray(depths, dtype=float)
        _eta_p, eta_s = self._slowness_terms(rayp, z)
        with np.errstate(divide="ignore", invalid="ignore"):
            integrand = np.where(eta_s > 0, float(rayp) / np.maximum(eta_s, 1e-12), 0.0)
        return np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1])
                                                * np.diff(z))])

    def depth_for_delay(self, rayp: float, delays: np.ndarray,
                        max_depth: float = 300.0, step: float = 0.5) -> np.ndarray:
        """
        Invert Eq. 1: the conversion depth implied by each Ps delay.

        Delays beyond the model's range return NaN rather than the deepest depth, so a
        late arrival is dropped instead of piling up at the bottom of a migrated section.
        """
        z = np.arange(0.0, float(max_depth) + step, float(step))
        t = self.ps_delay(rayp, z)
        d = np.asarray(delays, dtype=float)
        out = np.interp(d, t, z, left=np.nan, right=np.nan)
        return np.where(d < 0, np.nan, out)

    def time_axis_for_depths(self, rayp: float, depths: np.ndarray) -> np.ndarray:
        """Alias of :meth:`ps_delay`, named for use as a migration lookup."""
        return self.ps_delay(rayp, depths)

    def as_dict(self) -> Dict[str, object]:
        return {"name": self.name, "n_layers": int(self.depth.size),
                "max_depth_km": float(self.depth[-1])}


@lru_cache(maxsize=8)
def load_model(name: str = "iasp91", max_depth: float = 800.0) -> VelocityModel1D:
    """
    Cached model loader. ``name`` may be a built-in/TauP name or a path to a CSV.

    Models are immutable, so caching them is safe and avoids re-sampling TauP on every
    Streamlit rerun.
    """
    text = str(name)
    if text.lower().endswith(".csv") or Path(text).exists():
        return VelocityModel1D.from_csv(text)
    return VelocityModel1D.from_taup(text, max_depth=max_depth)
