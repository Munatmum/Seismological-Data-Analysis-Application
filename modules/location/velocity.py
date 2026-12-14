"""
================================================================================
 velocity.py  --  Velocity model representation for earthquake location
================================================================================

Provides a rigorously defined 1-D layered velocity model object used by the
travel-time engines, together with helpers to

  * ingest the loose ``{'name':..., 'layers':[{'depth_km','vp_kms','vs_kms'}]}``
    dictionaries produced by ``utils.velocity_model_loader``,
  * derive densities with the Brocher (2005) empirical relation when the model
    does not supply them,
  * emit ``.nd`` (named-discontinuity) files so that a local crustal model can
    be spliced on top of a global reference model (ak135 / iasp91) and compiled
    by ``obspy.taup`` for regional and teleseismic phases,
  * sample the model onto a regular grid for 3-D eikonal solvers.

Sign / unit conventions used consistently throughout the location package
--------------------------------------------------------------------------
  depth      : kilometres, positive **downward**, measured from the model
               datum (mean sea level unless the project states otherwise).
               A station 1.2 km above sea level therefore has depth = -1.2 km.
  velocity   : km/s
  density    : g/cm^3
  slowness / ray parameter p : s/km  (horizontal slowness)
  travel time: seconds

References
----------
Brocher, T.M. (2005). Empirical relations between elastic wavespeeds and
    density in the Earth's crust. BSSA 95(6), 2081-2092.
Kennett, B.L.N., Engdahl, E.R., Buland, R. (1995). Constraints on seismic
    velocities in the Earth from traveltimes. GJI 122, 108-124.  (ak135)
Kennett, B.L.N. & Engdahl, E.R. (1991). Traveltimes for global earthquake
    location and phase identification. GJI 105, 429-465.  (iasp91)
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "LayeredVelocityModel",
    "brocher_density",
    "model_from_dict",
    "model_to_dict",
    "REFERENCE_MODELS",
    "DEFAULT_MODEL_KEY",
    "reference_model",
    "default_model",
]


# --------------------------------------------------------------------------
# Density from Vp -- Brocher (2005) "Nafe-Drake curve" polynomial
# --------------------------------------------------------------------------
def brocher_density(vp_kms: np.ndarray | float) -> np.ndarray | float:
    """Density (g/cm^3) from Vp (km/s), Brocher (2005) eq. 1.

    Valid for 1.5 <= Vp <= 8.5 km/s.  Outside that range the polynomial is
    clipped to the end-member values so it never returns unphysical numbers.
    """
    vp = np.asarray(vp_kms, dtype=float)
    v = np.clip(vp, 1.5, 8.5)
    rho = (
        1.6612 * v
        - 0.4721 * v ** 2
        + 0.0671 * v ** 3
        - 0.0043 * v ** 4
        + 0.000106 * v ** 5
    )
    return float(rho) if np.isscalar(vp_kms) else rho


# --------------------------------------------------------------------------
# The model object
# --------------------------------------------------------------------------
@dataclass
class LayeredVelocityModel:
    """A stack of homogeneous, horizontal layers over a half-space.

    Parameters
    ----------
    top_km
        Depth of the **top** of each layer, strictly increasing, first element
        normally 0.0 (the datum).  The last entry is the top of the half-space.
    vp_kms, vs_kms
        P and S velocity, constant inside each layer.
    rho_gcm3
        Density; filled from :func:`brocher_density` when not supplied.
    name
        Free-form label carried through to plots and exports.
    datum_km
        Depth of the model datum relative to mean sea level.  Non-zero only for
        projects that reference depths to a local elevation datum.

    Notes
    -----
    The medium is treated as extending **upwards** indefinitely with the
    velocity of the first layer so that stations with positive elevation
    (negative depth) are handled without a special case.  This is the standard
    assumption in HYPOINVERSE / NonLinLoc style local location.
    """

    top_km: np.ndarray
    vp_kms: np.ndarray
    vs_kms: np.ndarray
    rho_gcm3: Optional[np.ndarray] = None
    name: str = "unnamed"
    datum_km: float = 0.0
    # Optional per-model constant Vp/Vs override used when a model supplies
    # only Vp (set by ``model_from_dict`` when vs is absent).
    vpvs_nominal: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    # ---------------------------------------------------------------- init
    def __post_init__(self) -> None:
        self.top_km = np.asarray(self.top_km, dtype=float).ravel()
        self.vp_kms = np.asarray(self.vp_kms, dtype=float).ravel()
        self.vs_kms = np.asarray(self.vs_kms, dtype=float).ravel()

        n = self.top_km.size
        if n < 1:
            raise ValueError("velocity model must contain at least one layer")
        if self.vp_kms.size != n or self.vs_kms.size != n:
            raise ValueError("top_km, vp_kms and vs_kms must have equal length")
        if np.any(np.diff(self.top_km) <= 0):
            raise ValueError("layer tops must be strictly increasing in depth")
        if np.any(self.vp_kms <= 0) or np.any(self.vs_kms <= 0):
            raise ValueError("velocities must be positive")
        if np.any(self.vp_kms / self.vs_kms < 1.05):
            raise ValueError("Vp/Vs below 1.05 is unphysical -- check the model")

        if self.rho_gcm3 is None:
            self.rho_gcm3 = brocher_density(self.vp_kms)
        else:
            self.rho_gcm3 = np.asarray(self.rho_gcm3, dtype=float).ravel()
            if self.rho_gcm3.size != n:
                raise ValueError("rho_gcm3 must have the same length as the layers")

    # ------------------------------------------------------------- basics
    @property
    def n_layers(self) -> int:
        return int(self.top_km.size)

    @property
    def bottom_km(self) -> np.ndarray:
        """Depth of the bottom of each layer; the half-space bottom is +inf."""
        bot = np.empty_like(self.top_km)
        bot[:-1] = self.top_km[1:]
        bot[-1] = np.inf
        return bot

    @property
    def thickness_km(self) -> np.ndarray:
        return self.bottom_km - self.top_km

    def velocity_column(self, phase: str) -> np.ndarray:
        """Return the Vp or Vs column for ``phase`` ('P'/'S', case-insensitive)."""
        ph = (phase or "P").strip().upper()
        if ph.startswith("S"):
            return self.vs_kms
        return self.vp_kms

    def layer_index(self, depth_km: np.ndarray | float) -> np.ndarray | int:
        """Index of the layer containing ``depth_km`` (clamped at both ends)."""
        d = np.asarray(depth_km, dtype=float)
        idx = np.searchsorted(self.top_km, d, side="right") - 1
        idx = np.clip(idx, 0, self.n_layers - 1)
        return int(idx) if np.isscalar(depth_km) or d.ndim == 0 else idx

    def velocity_at(self, depth_km: np.ndarray | float, phase: str = "P"):
        """Velocity (km/s) at the given depth(s) for the given phase."""
        col = self.velocity_column(phase)
        return col[self.layer_index(depth_km)]

    def density_at(self, depth_km: np.ndarray | float):
        return np.asarray(self.rho_gcm3)[self.layer_index(depth_km)]

    # ------------------------------------------------- derived quantities
    def moho_depth_km(self) -> Optional[float]:
        """Best guess at the crust-mantle boundary: the shallowest interface
        below 15 km across which Vp jumps to >= 7.6 km/s."""
        for i in range(1, self.n_layers):
            if self.top_km[i] >= 15.0 and self.vp_kms[i] >= 7.6:
                return float(self.top_km[i])
        return None

    def vpvs(self) -> np.ndarray:
        return self.vp_kms / self.vs_kms

    def max_useful_depth_km(self) -> float:
        """A sensible bottom for search grids: 1.5x the deepest interface."""
        return float(max(60.0, 1.5 * self.top_km[-1]))

    # ------------------------------------------------------------ hashing
    def fingerprint(self) -> str:
        """Stable hash of the numerical content -- used as a cache key."""
        h = hashlib.sha1()
        for arr in (self.top_km, self.vp_kms, self.vs_kms, np.asarray(self.rho_gcm3)):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        h.update(f"{self.datum_km:.6f}".encode())
        return h.hexdigest()[:16]

    # ------------------------------------------------------------ scaling
    def scaled(
        self,
        vp_factors: Optional[np.ndarray] = None,
        vs_factors: Optional[np.ndarray] = None,
        interface_shifts_km: Optional[np.ndarray] = None,
    ) -> "LayeredVelocityModel":
        """Return a copy with per-layer multiplicative velocity perturbations.

        Used by the Bayesian MCMC locator, which treats the velocity model as
        uncertain and samples multiplicative layer factors.  ``interface_shifts_km``
        perturbs the depth of every interface **except** the surface; the result
        is re-sorted and collapsed if two interfaces cross.
        """
        vp = self.vp_kms.copy()
        vs = self.vs_kms.copy()
        top = self.top_km.copy()

        if vp_factors is not None:
            vp = vp * np.asarray(vp_factors, dtype=float).ravel()
        if vs_factors is not None:
            vs = vs * np.asarray(vs_factors, dtype=float).ravel()
        if interface_shifts_km is not None:
            sh = np.asarray(interface_shifts_km, dtype=float).ravel()
            if sh.size == top.size - 1:
                top[1:] = top[1:] + sh
            elif sh.size == top.size:
                top = top + sh
                top[0] = self.top_km[0]
            # enforce monotonicity with a 0.1 km minimum layer thickness
            for i in range(1, top.size):
                top[i] = max(top[i], top[i - 1] + 0.1)

        return LayeredVelocityModel(
            top_km=top,
            vp_kms=vp,
            vs_kms=vs,
            rho_gcm3=np.asarray(self.rho_gcm3).copy(),
            name=self.name + " (perturbed)",
            datum_km=self.datum_km,
            meta=dict(self.meta),
        )

    # -------------------------------------------------------------- export
    def to_dict(self) -> Dict[str, Any]:
        return model_to_dict(self)

    def as_layer_records(self) -> List[Dict[str, float]]:
        out = []
        bot = self.bottom_km
        for i in range(self.n_layers):
            out.append(
                {
                    "layer": i + 1,
                    "top_km": float(self.top_km[i]),
                    "bottom_km": (None if not np.isfinite(bot[i]) else float(bot[i])),
                    "thickness_km": (
                        None if not np.isfinite(bot[i]) else float(bot[i] - self.top_km[i])
                    ),
                    "vp_kms": float(self.vp_kms[i]),
                    "vs_kms": float(self.vs_kms[i]),
                    "vp_vs": float(self.vp_kms[i] / self.vs_kms[i]),
                    "rho_gcm3": float(np.asarray(self.rho_gcm3)[i]),
                }
            )
        return out

    def to_nd_text(
        self,
        merge_with: str = "ak135",
        moho_km: Optional[float] = None,
    ) -> str:
        """Emit a TauP ``.nd`` model: this crustal model spliced on top of a
        global reference model.

        The named discontinuities ``mantle``, ``outer-core`` and ``inner-core``
        are inherited from the reference model, which is what ``taup_create``
        needs in order to build a usable ``.npz``.

        Parameters
        ----------
        merge_with : {'ak135', 'iasp91'}
            Global model supplying everything below this model's deepest
            interface.
        moho_km
            Depth to label as ``mantle``.  Defaults to :meth:`moho_depth_km`,
            falling back to the deepest interface.
        """
        ref = _reference_model_table(merge_with)
        splice_km = float(self.top_km[-1])
        moho = moho_km if moho_km is not None else (self.moho_depth_km() or splice_km)

        lines: List[str] = []
        rho = np.asarray(self.rho_gcm3)

        def emit(d: float, vp: float, vs: float, r: float) -> None:
            lines.append(f"{d:9.4f} {vp:8.4f} {vs:8.4f} {r:8.4f}")

        bot = self.bottom_km
        mantle_written = False
        for i in range(self.n_layers):
            top = float(self.top_km[i])
            if (not mantle_written) and i > 0 and abs(moho - top) < 1e-6:
                lines.append("mantle")
                mantle_written = True
            emit(top, float(self.vp_kms[i]), float(self.vs_kms[i]), float(rho[i]))
            if i < self.n_layers - 1:
                emit(float(bot[i]), float(self.vp_kms[i]), float(self.vs_kms[i]), float(rho[i]))

        # ---- tail from the reference model -------------------------------
        # The half-space velocity is held constant down to the first reference
        # node deeper than the splice depth, then the reference model takes
        # over; every named discontinuity below that point is preserved so
        # taup_create can identify the mantle, outer core and inner core.
        tail = [row for row in ref if row[0] > splice_km + 1e-6]
        if tail:
            first_depth = tail[0][0]
            emit(first_depth, float(self.vp_kms[-1]), float(self.vs_kms[-1]), float(rho[-1]))
            for depth, vp, vs, r, label in tail:
                if label and label == "mantle" and mantle_written:
                    label = ""
                if label:
                    lines.append(label)
                    if label == "mantle":
                        mantle_written = True
                emit(depth, vp, vs, r)

        if not mantle_written:
            # TauP requires a 'mantle' discontinuity: fall back to the splice
            lines.insert(0, "# no Moho identified; model spliced at %.2f km" % splice_km)

        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------ gridding
    def sample_grid(
        self,
        depths_km: np.ndarray,
        phase: str = "P",
    ) -> np.ndarray:
        """Velocity sampled at arbitrary depths -- convenience for eikonal grids."""
        return np.asarray(self.velocity_at(np.asarray(depths_km, dtype=float), phase))

    def __repr__(self) -> str:  # pragma: no cover -- cosmetic
        return (
            f"<LayeredVelocityModel '{self.name}' n={self.n_layers} "
            f"tops={np.round(self.top_km, 2).tolist()} "
            f"vp={np.round(self.vp_kms, 2).tolist()}>"
        )


# --------------------------------------------------------------------------
# Conversion helpers for the dictionary format used elsewhere in the app
# --------------------------------------------------------------------------
def model_from_dict(
    d: Dict[str, Any] | "LayeredVelocityModel" | None,
    default_vpvs: float = 1.73,
) -> LayeredVelocityModel:
    """Build a :class:`LayeredVelocityModel` from the dictionary produced by
    ``utils.velocity_model_loader`` (``{'name':.., 'layers':[{...}]}``).

    Missing Vs is filled from ``default_vpvs`` (sqrt(3) by default, the Poisson
    solid value); missing density from Brocher (2005).
    """
    if isinstance(d, LayeredVelocityModel):
        return d
    # An instance of an EARLIER copy of this class. Streamlit re-imports a module
    # when its file changes while the app is running; objects kept in
    # st.session_state (the open project's model) still belong to the old class,
    # so isinstance() fails although the object is a perfectly good model.
    # Rebuild it from its own dictionary instead of rejecting it.
    if (not isinstance(d, dict) and type(d).__name__ == "LayeredVelocityModel"
            and callable(getattr(d, "to_dict", None))):
        d = d.to_dict()
    if not d:
        raise ValueError("no velocity model supplied")

    layers = d.get("layers") if isinstance(d, dict) else None
    if not layers:
        raise ValueError("velocity model dictionary has no 'layers'")

    tops, vps, vss, rhos = [], [], [], []
    used_default_vs = False
    for lyr in layers:
        top = float(lyr.get("depth_km", lyr.get("top_km", lyr.get("depth", 0.0))))
        vp = float(lyr.get("vp_kms", lyr.get("vp", 0.0)))
        vs_raw = lyr.get("vs_kms", lyr.get("vs", None))
        if vs_raw in (None, "", 0, 0.0):
            vs = vp / float(default_vpvs)
            used_default_vs = True
        else:
            vs = float(vs_raw)
        rho_raw = lyr.get("rho_gcm3", lyr.get("rho", lyr.get("density", None)))
        rho = float(rho_raw) if rho_raw not in (None, "", 0, 0.0) else float(brocher_density(vp))
        tops.append(top)
        vps.append(vp)
        vss.append(vs)
        rhos.append(rho)

    order = np.argsort(tops)
    tops = np.asarray(tops)[order]
    vps = np.asarray(vps)[order]
    vss = np.asarray(vss)[order]
    rhos = np.asarray(rhos)[order]

    # collapse duplicated interface depths, keeping the deeper (later) entry
    keep = np.concatenate([np.diff(tops) > 1e-9, [True]])
    tops, vps, vss, rhos = tops[keep], vps[keep], vss[keep], rhos[keep]

    model = LayeredVelocityModel(
        top_km=tops,
        vp_kms=vps,
        vs_kms=vss,
        rho_gcm3=rhos,
        name=str(d.get("name", "unnamed")) if isinstance(d, dict) else "unnamed",
        datum_km=float(d.get("datum_km", 0.0)) if isinstance(d, dict) else 0.0,
    )
    if used_default_vs:
        model.vpvs_nominal = float(default_vpvs)
        model.meta["vs_from_default_vpvs"] = float(default_vpvs)
    return model


def model_to_dict(model: LayeredVelocityModel) -> Dict[str, Any]:
    """Inverse of :func:`model_from_dict` -- keeps the app's legacy format."""
    return {
        "name": model.name,
        "datum_km": model.datum_km,
        "layers": [
            {
                "depth_km": float(model.top_km[i]),
                "vp_kms": float(model.vp_kms[i]),
                "vs_kms": float(model.vs_kms[i]),
                "rho_gcm3": float(np.asarray(model.rho_gcm3)[i]),
            }
            for i in range(model.n_layers)
        ],
    }


# --------------------------------------------------------------------------
# Coarse tails of the global reference models used for .nd splicing.
# (depth_km, vp, vs, rho, label_before_this_row)
# Values are the standard ak135 / iasp91 tabulations, decimated to the nodes
# that matter for splicing a crustal model on top.
# --------------------------------------------------------------------------
_AK135_TAIL: List[Tuple[float, float, float, float, str]] = [
    (20.0, 6.8000, 3.9000, 2.9200, ""),
    (35.0, 8.0400, 4.4800, 3.3198, "mantle"),
    (77.5, 8.0450, 4.4900, 3.3455, ""),
    (120.0, 8.0505, 4.5000, 3.3713, ""),
    (165.0, 8.1750, 4.5090, 3.3985, ""),
    (210.0, 8.3007, 4.5184, 3.4258, ""),
    (260.0, 8.4822, 4.6094, 3.4561, ""),
    (310.0, 8.6650, 4.6964, 3.4864, ""),
    (360.0, 8.8476, 4.7832, 3.5167, ""),
    (410.0, 9.0302, 4.8702, 3.5470, ""),
    (410.0, 9.3601, 5.0806, 3.7557, ""),
    (460.0, 9.5280, 5.1864, 3.8175, ""),
    (510.0, 9.6962, 5.2922, 3.8793, ""),
    (560.0, 9.8640, 5.3989, 3.9410, ""),
    (610.0, 10.0320, 5.5047, 4.0028, ""),
    (660.0, 10.2000, 5.6104, 4.0646, ""),
    (660.0, 10.7909, 5.9607, 4.3714, ""),
    (760.0, 11.0656, 6.2100, 4.4443, ""),
    (860.0, 11.2449, 6.3113, 4.5017, ""),
    (960.0, 11.4155, 6.3813, 4.5563, ""),
    (1160.0, 11.7369, 6.5000, 4.6586, ""),
    (1360.0, 12.0399, 6.6090, 4.7548, ""),
    (1560.0, 12.3223, 6.7113, 4.8455, ""),
    (1760.0, 12.5876, 6.8078, 4.9314, ""),
    (1960.0, 12.8365, 6.8998, 5.0132, ""),
    (2160.0, 13.0714, 6.9887, 5.0916, ""),
    (2360.0, 13.2953, 7.0757, 5.1670, ""),
    (2560.0, 13.5124, 7.1620, 5.2400, ""),
    (2740.0, 13.6805, 7.2490, 5.3011, ""),
    (2891.5, 13.6602, 7.2817, 5.5515, ""),
    (2891.5, 8.0000, 0.0000, 9.9145, "outer-core"),
    (3400.0, 8.7621, 0.0000, 10.4144, ""),
    (3900.0, 9.3163, 0.0000, 10.8556, ""),
    (4400.0, 9.7973, 0.0000, 11.2409, ""),
    (4900.0, 10.1578, 0.0000, 11.5683, ""),
    (5153.5, 10.2890, 0.0000, 12.1391, ""),
    (5153.5, 11.0427, 3.5043, 12.7037, "inner-core"),
    (5600.0, 11.1355, 3.5645, 12.8654, ""),
    (6000.0, 11.2094, 3.6100, 12.9727, ""),
    (6371.0, 11.2622, 3.6678, 13.0122, ""),
]

_IASP91_TAIL: List[Tuple[float, float, float, float, str]] = [
    (20.0, 6.5000, 3.7500, 2.9200, ""),
    (35.0, 8.0400, 4.4700, 3.3198, "mantle"),
    (120.0, 8.0500, 4.5000, 3.3711, ""),
    (210.0, 8.3000, 4.5180, 3.4258, ""),
    (410.0, 9.0300, 4.8700, 3.5471, ""),
    (410.0, 9.3600, 5.0700, 3.7557, ""),
    (660.0, 10.2000, 5.6100, 4.0646, ""),
    (660.0, 10.7900, 5.9600, 4.3714, ""),
    (760.0, 11.0560, 6.2100, 4.4443, ""),
    (2740.0, 13.6800, 7.2500, 5.3011, ""),
    (2889.0, 13.6910, 7.2650, 5.5515, ""),
    (2889.0, 8.0090, 0.0000, 9.9145, "outer-core"),
    (5153.9, 10.2570, 0.0000, 12.1391, ""),
    (5153.9, 11.0910, 3.4380, 12.7037, "inner-core"),
    (6371.0, 11.2400, 3.5600, 13.0122, ""),
]


def _reference_model_table(name: str) -> List[Tuple[float, float, float, float, str]]:
    key = (name or "ak135").strip().lower()
    if key.startswith("iasp"):
        return _IASP91_TAIL
    return _AK135_TAIL

# ==========================================================================
#  Reference velocity models
# ==========================================================================
#: Published 1-D models that ship with the application.
#:
#: Each entry carries its provenance, because the choice of velocity model is
#: a scientific decision that has to be defensible in a paper -- not a
#: convenience default.  ``kind`` is one of:
#:
#:   ``global``    an internationally adopted reference model
#:   ``regional``  a published model calibrated for a specific region
#:   ``generic``   a plausible starting stack, NOT a published model; use it
#:                 only until you have something calibrated
#:
#: For a locally recorded event a minimum 1-D model derived from your own
#: network (Kissling et al. 1994) will always outperform any of these; the
#: global models are the right *default*, not the right *answer*.
REFERENCE_MODELS: Dict[str, Dict[str, Any]] = {
    "iasp91": {
        "name": "IASP91",
        "kind": "global",
        "citation": (
            "Kennett, B.L.N. & Engdahl, E.R. (1991). Traveltimes for global "
            "earthquake location and phase identification. Geophys. J. Int. "
            "105, 429-465."
        ),
        "applicability": (
            "Global default. Constructed specifically for earthquake location "
            "and phase identification, which is exactly this use case."
        ),
        "layers": [
            {"depth_km": 0.0, "vp_kms": 5.80, "vs_kms": 3.36},
            {"depth_km": 20.0, "vp_kms": 6.50, "vs_kms": 3.75},
            {"depth_km": 35.0, "vp_kms": 8.04, "vs_kms": 4.47},
        ],
    },
    "ak135": {
        "name": "AK135",
        "kind": "global",
        "citation": (
            "Kennett, B.L.N., Engdahl, E.R. & Buland, R. (1995). Constraints "
            "on seismic velocities in the Earth from traveltimes. Geophys. J. "
            "Int. 122, 108-124."
        ),
        "applicability": (
            "Global reference refined from IASP91 against a larger traveltime "
            "set; slightly faster crustal S than IASP91."
        ),
        "layers": [
            {"depth_km": 0.0, "vp_kms": 5.80, "vs_kms": 3.46},
            {"depth_km": 20.0, "vp_kms": 6.50, "vs_kms": 3.85},
            {"depth_km": 35.0, "vp_kms": 8.04, "vs_kms": 4.48},
        ],
    },
    "prem_continental": {
        "name": "PREM (continental adaptation)",
        "kind": "global",
        "citation": (
            "Dziewonski, A.M. & Anderson, D.L. (1981). Preliminary reference "
            "Earth model. Phys. Earth Planet. Inter. 25, 297-356."
        ),
        "applicability": (
            "PREM with the 3 km ocean layer removed so it can be used on land. "
            "Shallow Moho (24.4 km) -- check that against your region before "
            "using it for depth."
        ),
        "layers": [
            {"depth_km": 0.0, "vp_kms": 5.80, "vs_kms": 3.20},
            {"depth_km": 15.0, "vp_kms": 6.80, "vs_kms": 3.90},
            {"depth_km": 24.4, "vp_kms": 8.11, "vs_kms": 4.49},
        ],
    },
    "socal": {
        "name": "Southern California (Hadley & Kanamori)",
        "kind": "regional",
        "citation": (
            "Hadley, D. & Kanamori, H. (1977). Seismic structure of the "
            "Transverse Ranges, California. Geol. Soc. Am. Bull. 88, 1469-1478."
        ),
        "applicability": (
            "The long-standing southern California network model; a reasonable "
            "template for other transpressional continental settings."
        ),
        "layers": [
            {"depth_km": 0.0, "vp_kms": 5.50, "vs_kms": 3.18},
            {"depth_km": 5.5, "vp_kms": 6.30, "vs_kms": 3.64},
            {"depth_km": 16.0, "vp_kms": 6.70, "vs_kms": 3.87},
            {"depth_km": 32.0, "vp_kms": 7.80, "vs_kms": 4.50},
        ],
    },
    "arabian_shield_rodgers1999": {
        "name": "Arabian Shield (Rodgers et al., 1999)",
        "kind": "regional",
        "citation": (
            "Rodgers, A.J., Walter, W.R., Mellors, R.J., Al-Amri, A.M.S. & "
            "Zhang, Y.-S. (1999). Lithospheric structure of the Arabian Shield "
            "and Platform from complete regional waveform modelling and surface "
            "wave group velocities. Geophys. J. Int. 138, 871-878. Layer values "
            "as tabulated by Al-Amri, A.M., Crustal and upper mantle structures "
            "beneath the Arabian Shield and Red Sea (King Saud University), and "
            "used for location by Al-Amri, Rodgers & Al-Khalifah (2008), Arabian "
            "J. Geosci. 1, 1-15, doi:10.1007/s12517-008-0001-5."
        ),
        "applicability": (
            "Precambrian Arabian Shield (western Saudi Arabia): 36 km crust with "
            "a velocity increase at 16 km, Pn 7.9 km/s, Sn 4.30 km/s. Derived "
            "from regional waveforms and surface-wave group velocities."
        ),
        "layers": [
            {"depth_km": 0.0, "vp_kms": 4.00, "vs_kms": 2.31},
            {"depth_km": 1.0, "vp_kms": 6.20, "vs_kms": 3.58},
            {"depth_km": 16.0, "vp_kms": 6.80, "vs_kms": 3.93},
            {"depth_km": 36.0, "vp_kms": 7.90, "vs_kms": 4.30},
        ],
    },
    "arabian_platform_rodgers1999": {
        "name": "Arabian Platform (Rodgers et al., 1999)",
        "kind": "regional",
        "citation": (
            "Rodgers, A.J., Walter, W.R., Mellors, R.J., Al-Amri, A.M.S. & "
            "Zhang, Y.-S. (1999). Geophys. J. Int. 138, 871-878. Layer values "
            "as tabulated by Al-Amri, A.M., Crustal and upper mantle structures "
            "beneath the Arabian Shield and Red Sea (King Saud University), and "
            "used for location by Al-Amri, Rodgers & Al-Khalifah (2008), Arabian "
            "J. Geosci. 1, 1-15, doi:10.1007/s12517-008-0001-5."
        ),
        "applicability": (
            "Phanerozoic Arabian Platform (central and eastern Saudi Arabia): "
            "4 km of sediments, 40 km crust with low velocities and no strong "
            "gradient, Pn 8.1 km/s, Sn 4.55 km/s."
        ),
        "layers": [
            {"depth_km": 0.0, "vp_kms": 4.00, "vs_kms": 2.31},
            {"depth_km": 4.0, "vp_kms": 6.20, "vs_kms": 3.64},
            {"depth_km": 20.0, "vp_kms": 6.40, "vs_kms": 3.70},
            {"depth_km": 40.0, "vp_kms": 8.10, "vs_kms": 4.55},
        ],
    },
    "gulf_of_aqaba_alamri": {
        "name": "Gulf of Aqaba - Dead Sea (Al-Amri et al.)",
        "kind": "regional",
        "citation": (
            "Al-Amri, A.M., Rodgers, A.J. & Al-Khalifah, T.A. (2008). Improving "
            "the level of seismic hazard parameters in Saudi Arabia using "
            "earthquake location. Arabian J. Geosci. 1, 1-15, "
            "doi:10.1007/s12517-008-0001-5; first presented by Al-Amri, Rodgers "
            "& Alkhalifah (2004), Third Symposium on Scientific Research and "
            "Technological Development Outlook in the Arab World, Riyadh. Layer "
            "values as tabulated by Al-Amri, A.M., Crustal and upper mantle "
            "structures beneath the Arabian Shield and Red Sea (King Saud "
            "University)."
        ),
        "applicability": (
            "Gulf of Aqaba and Dead Sea transform: 28 km crust from a grid search "
            "on Pn, Pg and Sg travel times, consistent with the refraction results "
            "of El-Isa (1990). Pn 7.8 km/s."
        ),
        "layers": [
            {"depth_km": 0.0, "vp_kms": 4.50, "vs_kms": 2.60},
            {"depth_km": 2.0, "vp_kms": 5.50, "vs_kms": 3.18},
            {"depth_km": 7.0, "vp_kms": 6.10, "vs_kms": 3.52},
            {"depth_km": 17.0, "vp_kms": 6.20, "vs_kms": 3.60},
            {"depth_km": 28.0, "vp_kms": 7.80, "vs_kms": 4.37},
        ],
    },
    "arabian_shield": {
        "name": "Arabian Shield (application default, uncalibrated)",
        "kind": "generic",
        "citation": (
            "Not a published model; provenance not recorded. Kept so that "
            "catalogues located with it can be reproduced. For new work use "
            "Arabian Shield (Rodgers et al., 1999)."
        ),
        "applicability": (
            "Arabian Shield crust with a 35 km Moho, of unknown origin."
        ),
        "layers": [
            {"depth_km": 0.0, "vp_kms": 5.80, "vs_kms": 3.36},
            {"depth_km": 5.6, "vp_kms": 6.50, "vs_kms": 3.75},
            {"depth_km": 16.0, "vp_kms": 6.70, "vs_kms": 3.85},
            {"depth_km": 20.0, "vp_kms": 7.19, "vs_kms": 4.15},
            {"depth_km": 35.0, "vp_kms": 8.05, "vs_kms": 4.48},
        ],
    },
    "continental_generic": {
        "name": "Generic continental crust",
        "kind": "generic",
        "citation": "Not a published model -- a plausible average continental stack.",
        "applicability": "Placeholder for a stable continental interior, 35 km Moho.",
        "layers": [
            {"depth_km": 0.0, "vp_kms": 5.90, "vs_kms": 3.40},
            {"depth_km": 10.0, "vp_kms": 6.30, "vs_kms": 3.60},
            {"depth_km": 20.0, "vp_kms": 6.70, "vs_kms": 3.85},
            {"depth_km": 35.0, "vp_kms": 8.00, "vs_kms": 4.45},
        ],
    },
    "oceanic_generic": {
        "name": "Generic oceanic crust",
        "kind": "generic",
        "citation": "Not a published model -- a plausible normal-oceanic stack.",
        "applicability": "Thin crust, ~7 km Moho; ocean-bottom and ridge settings.",
        "layers": [
            {"depth_km": 0.0, "vp_kms": 5.00, "vs_kms": 2.90},
            {"depth_km": 2.0, "vp_kms": 6.50, "vs_kms": 3.70},
            {"depth_km": 7.0, "vp_kms": 7.90, "vs_kms": 4.40},
            {"depth_km": 20.0, "vp_kms": 8.10, "vs_kms": 4.50},
        ],
    },
    "rift_generic": {
        "name": "Generic rift / extended crust",
        "kind": "generic",
        "citation": "Not a published model -- a plausible extended-crust stack.",
        "applicability": (
            "Thick low-velocity sediment over thinned crust; continental rifts "
            "and pull-apart basins."
        ),
        "layers": [
            {"depth_km": 0.0, "vp_kms": 4.20, "vs_kms": 2.42},
            {"depth_km": 1.5, "vp_kms": 5.40, "vs_kms": 3.12},
            {"depth_km": 6.0, "vp_kms": 6.10, "vs_kms": 3.52},
            {"depth_km": 15.0, "vp_kms": 6.80, "vs_kms": 3.93},
            {"depth_km": 26.0, "vp_kms": 7.90, "vs_kms": 4.42},
        ],
    },
}

#: The model used when a project does not specify one.  A global reference
#: model is the only defensible default for software deployed internationally.
DEFAULT_MODEL_KEY = "iasp91"


def reference_model(key: str = DEFAULT_MODEL_KEY) -> LayeredVelocityModel:
    """Build a :class:`LayeredVelocityModel` from the reference registry."""
    entry = REFERENCE_MODELS.get(key)
    if entry is None:
        raise KeyError(f"unknown reference model {key!r}; "
                       f"choose from {sorted(REFERENCE_MODELS)}")
    model = model_from_dict({"name": entry["name"], "layers": entry["layers"]})
    model.meta.update({
        "reference_key": key,
        "kind": entry["kind"],
        "citation": entry["citation"],
        "applicability": entry["applicability"],
    })
    return model


def default_model() -> LayeredVelocityModel:
    return reference_model(DEFAULT_MODEL_KEY)
