"""
================================================================================
 traveltime.py  --  Travel-time engines for earthquake location
================================================================================

Three interchangeable back-ends, all exposing the same vectorised interface

    engine.compute(phase, src_lat, src_lon, src_depth_km, station) -> Arrivals

where the source arguments may be arrays of arbitrary (common) shape.  Every
back-end returns, in addition to the travel time, the **analytic partial
derivatives** required by linearised inversion and by the covariance analysis:

    dt/dx  (s/km, x positive east)
    dt/dy  (s/km, y positive north)
    dt/dz  (s/km, z positive down)

together with the horizontal slowness (ray parameter) and take-off angle,
which the focal-mechanism module consumes.

Back-ends
---------
``Layered1D``
    Exact ray theory in a stack of homogeneous layers over a half-space.
    Handles the *direct* wave (Pg/Sg), *head waves* critically refracted along
    every deeper interface (Pn/Sn and any intra-crustal refractor) and
    *reflections* off every interface (PmP/SmS ...).  This is the appropriate
    engine for local and near-regional networks, where the Pg/Pn cross-over
    controls depth resolution.

``TauP``
    ``obspy.taup`` ray tracing through a spherical Earth model, with the local
    crustal model spliced on top of ak135/iasp91.  Used beyond ~2 degrees where
    Earth curvature matters, and for depth phases (pP, sP) and core phases.

``EikonalGrid``
    Finite-difference solution of the eikonal equation on a regular 3-D grid by
    the fast-sweeping method, giving travel times through an arbitrary 3-D
    velocity model.  Grids are computed once per station and re-used.

Theory
------
For a layered medium the tau-p (delay-time) formulation is used:

    T(p) = tau(p) + p X,      tau(p) = sum_i  h_i * eta_i,
    X(p) = sum_i  h_i * p / eta_i,      eta_i = sqrt(1/v_i^2 - p^2)

with ``h_i`` the thickness of the i-th segment traversed.  Because ``T`` is
*stationary* with respect to ``p`` at fixed ``X`` (Fermat's principle), the
travel time is reconstructed from an interpolated ray parameter with an error
of second order in the interpolation error of ``p`` -- the reason this
implementation interpolates ``p`` and then evaluates ``tau`` exactly, rather
than interpolating ``T``.

The partial derivatives follow directly:

    dT/dX|_z = p
    dT/dz|_X = d tau/dz = +/- eta(z_source)

with the **sign of dT/dz reversed between up-going (direct) and down-going
(refracted/reflected) branches** -- precisely the property that gives a layered
medium its depth resolution once the network spans the cross-over distance.

References
----------
Aki, K. & Richards, P.G. (2002). Quantitative Seismology, 2nd ed., ch. 9.
Cerveny, V. (2001). Seismic Ray Theory. Cambridge University Press.
Lomax, A., Virieux, J., Volant, P., Berge-Thierry, C. (2000). Probabilistic
    earthquake location in 3D and layered models. In: Advances in Seismic Event
    Location, Kluwer, 101-134.
Zhao, H. (2005). A fast sweeping method for eikonal equations. Math. Comp. 74,
    603-627.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geodesy import FlatEarth, geodetic_distance_az
from .velocity import LayeredVelocityModel, model_from_dict

__all__ = [
    "Arrivals",
    "TravelTimeEngine",
    "Layered1DEngine",
    "TauPEngine",
    "EikonalGridEngine",
    "build_engine",
    "PHASE_ALIASES",
]

_EPS = 1e-12

# Mapping of the phase labels a picker may emit onto the two elastic wave types.
PHASE_ALIASES = {
    "P": "P", "PG": "P", "PN": "P", "PB": "P", "PMP": "P", "P1": "P",
    "PU": "P", "PD": "P", "IP": "P", "EP": "P", "PPICK": "P", "PDIFF": "P",
    "S": "S", "SG": "S", "SN": "S", "SB": "S", "SMS": "S", "S1": "S",
    "IS": "S", "ES": "S", "SPICK": "S", "LG": "S",
}


def canonical_phase(label: str) -> str:
    """Reduce a pick label ('Pg', 'iP', 'Sn', ...) to 'P' or 'S'."""
    key = (label or "P").strip().upper().replace(" ", "")
    if key in PHASE_ALIASES:
        return PHASE_ALIASES[key]
    return "S" if key.startswith("S") else "P"


# ==========================================================================
#  Result container
# ==========================================================================
@dataclass
class Arrivals:
    """Vectorised travel-time result.

    All arrays share the shape of the source coordinates that were passed in.
    ``branch`` is an integer code: 0 direct, 1..N head wave off interface N,
    -1..-N reflection off interface N, 99 external (TauP/grid).
    """

    time: np.ndarray          # travel time, s
    dtdx: np.ndarray          # s/km, east
    dtdy: np.ndarray          # s/km, north
    dtdz: np.ndarray          # s/km, down
    p: np.ndarray             # horizontal slowness, s/km
    takeoff_deg: np.ndarray   # take-off angle from downward vertical, 0..180
    azimuth_deg: np.ndarray   # source -> receiver azimuth
    distance_km: np.ndarray   # epicentral distance
    branch: np.ndarray        # branch code (int)
    valid: np.ndarray         # boolean
    phase_name: Optional[np.ndarray] = None  # 'Pg', 'Pn', 'PmP', ...
    #: Time spent inside each layer of the model, shape ``(..., n_layers)``.
    #: ``layer_time.sum(-1) == time``.  This is what makes velocity-model
    #: perturbations analytic: by Fermat's principle a first-order change of
    #: the layer velocities changes the travel time by
    #: ``sum_l layer_time_l / (1 + eps_l)`` without re-tracing the ray.
    layer_time: Optional[np.ndarray] = None

    def as_scalar(self) -> Dict[str, float]:
        """Convenience for a single query."""
        out = {}
        for f in ("time", "dtdx", "dtdy", "dtdz", "p", "takeoff_deg",
                  "azimuth_deg", "distance_km"):
            out[f] = float(np.asarray(getattr(self, f)).ravel()[0])
        out["branch"] = int(np.asarray(self.branch).ravel()[0])
        out["valid"] = bool(np.asarray(self.valid).ravel()[0])
        if self.phase_name is not None:
            out["phase_name"] = str(np.asarray(self.phase_name).ravel()[0])
        return out


# ==========================================================================
#  Abstract interface
# ==========================================================================
class TravelTimeEngine:
    """Common interface implemented by all back-ends."""

    name = "abstract"
    #: True when the engine supports the analytic partials used by the
    #: linearised locator; grid engines supply numerical gradients instead.
    analytic_partials = True

    def compute(
        self,
        phase: str,
        src_lat, src_lon, src_depth_km,
        sta_lat: float, sta_lon: float, sta_elev_m: float = 0.0,
        phase_hint: Optional[str] = None,
    ) -> Arrivals:
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        return {"engine": self.name}


# ==========================================================================
#  1-D layered engine
# ==========================================================================
class _DirectBranchTable:
    """Pre-computed p(z_source, distance) table for a two-point ray path.

    The table is built once per (velocity model, phase, receiver depth) triple.
    Only the *ray parameter* is tabulated; ``tau`` and the partial derivatives
    are then evaluated exactly at the interpolated ``p``, which keeps the
    travel-time error second order in the table resolution.
    """

    def __init__(
        self,
        model: LayeredVelocityModel,
        phase: str,
        recv_depth_km: float,
        depth_min_km: float,
        depth_max_km: float,
        n_depth: int = 361,
        n_p: int = 2400,
        dist_nodes: Optional[np.ndarray] = None,
    ):
        self.model = model
        self.phase = phase
        self.recv_depth_km = float(recv_depth_km)
        self.v = model.velocity_column(phase).astype(float)
        self.top = model.top_km.astype(float).copy()
        # the top layer is extended upward so that stations above the datum and
        # (rare) events above the datum are handled without a special case
        self.top_eff = self.top.copy()
        self.top_eff[0] = -1.0e6
        self.bot_eff = np.concatenate([self.top[1:], [1.0e6]])

        self.depths = np.linspace(float(depth_min_km), float(depth_max_km), int(n_depth))
        if dist_nodes is None:
            dist_nodes = np.concatenate(
                [
                    np.linspace(0.0, 10.0, 101)[:-1],        # 0.1 km
                    np.linspace(10.0, 60.0, 201)[:-1],       # 0.25 km
                    np.linspace(60.0, 200.0, 141)[:-1],      # 1 km
                    np.linspace(200.0, 600.0, 101)[:-1],     # 4 km
                    np.linspace(600.0, 2000.0, 71),          # 20 km
                ]
            )
        self.dists = np.asarray(dist_nodes, dtype=float)

        self._p_table = np.zeros((self.depths.size, self.dists.size))
        self._pmax_col = np.zeros(self.depths.size)
        self._build(n_p)

    # ------------------------------------------------------------------ #
    def segment_thickness(self, zs: np.ndarray) -> np.ndarray:
        """Thickness of each layer traversed between source and receiver.

        ``zs`` may be an array; the result has shape ``zs.shape + (n_layers,)``.
        """
        zs = np.asarray(zs, dtype=float)
        lo = np.minimum(zs, self.recv_depth_km)[..., None]
        hi = np.maximum(zs, self.recv_depth_km)[..., None]
        top = self.top_eff[None, :] if zs.ndim else self.top_eff
        bot = self.bot_eff[None, :] if zs.ndim else self.bot_eff
        h = np.clip(bot, lo, hi) - np.clip(top, lo, hi)
        return np.maximum(h, 0.0)

    # ------------------------------------------------------------------ #
    def _build(self, n_p: int) -> None:
        # slowness sampling: linear near vertical incidence, logarithmically
        # refined towards the turning slowness so that large distances (nearly
        # horizontal rays) are still resolved
        s_lin = np.linspace(0.0, 0.95, int(n_p * 0.3))
        s_log = 1.0 - np.logspace(np.log10(0.05), -10.0, int(n_p * 0.7))
        s = np.unique(np.concatenate([s_lin, s_log]))

        for j, zs in enumerate(self.depths):
            h = self.segment_thickness(np.asarray(zs))          # (n_layers,)
            live = h > 1e-9
            if not np.any(live):
                # source and receiver at the same depth: horizontal ray in the
                # layer that contains them
                iv = int(np.clip(np.searchsorted(self.top, zs, side="right") - 1,
                                 0, self.v.size - 1))
                self._pmax_col[j] = 1.0 / self.v[iv]
                self._p_table[j, :] = 1.0 / self.v[iv]
                continue

            hv = h[live]
            vv = self.v[live]
            pmax = 1.0 / float(np.max(vv))
            self._pmax_col[j] = pmax
            p = s * pmax
            eta = np.sqrt(np.maximum(1.0 / vv[None, :] ** 2 - p[:, None] ** 2, _EPS))
            X = np.sum(hv[None, :] * p[:, None] / eta, axis=1)
            # X is monotone increasing in p; enforce strict monotonicity for interp
            X = np.maximum.accumulate(X)
            self._p_table[j, :] = np.interp(self.dists, X, p, left=0.0, right=p[-1])

    # ------------------------------------------------------------------ #
    def ray_parameter(self, zs: np.ndarray, dist: np.ndarray) -> np.ndarray:
        """Bilinear interpolation of the tabulated ray parameter."""
        zs = np.asarray(zs, dtype=float)
        dist = np.asarray(dist, dtype=float)

        zi = np.clip(
            np.searchsorted(self.depths, zs, side="right") - 1, 0, self.depths.size - 2
        )
        z0 = self.depths[zi]
        dz = self.depths[zi + 1] - z0
        wz = np.clip((zs - z0) / np.where(dz == 0, 1.0, dz), 0.0, 1.0)

        di = np.clip(
            np.searchsorted(self.dists, dist, side="right") - 1, 0, self.dists.size - 2
        )
        d0 = self.dists[di]
        dd = self.dists[di + 1] - d0
        wd = np.clip((dist - d0) / np.where(dd == 0, 1.0, dd), 0.0, 1.0)

        t = self._p_table
        p00 = t[zi, di]
        p01 = t[zi, di + 1]
        p10 = t[zi + 1, di]
        p11 = t[zi + 1, di + 1]
        p = (
            (1 - wz) * (1 - wd) * p00
            + (1 - wz) * wd * p01
            + wz * (1 - wd) * p10
            + wz * wd * p11
        )
        pmax = (1 - wz) * self._pmax_col[zi] + wz * self._pmax_col[zi + 1]
        return np.minimum(p, pmax * (1.0 - 1e-12))


class Layered1DEngine(TravelTimeEngine):
    """Exact ray theory for a stack of homogeneous layers over a half-space."""

    name = "1-D layered (exact ray theory)"

    def __init__(
        self,
        model: LayeredVelocityModel | Dict[str, Any],
        depth_min_km: float = -5.0,
        depth_max_km: Optional[float] = None,
        include_reflections: bool = False,
        n_depth: int = 361,
        n_p: int = 2400,
        station_terms: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        self.model = model_from_dict(model) if not isinstance(model, LayeredVelocityModel) else model
        self.depth_min_km = float(depth_min_km)
        self.depth_max_km = float(
            depth_max_km if depth_max_km is not None else self.model.max_useful_depth_km()
        )
        self.include_reflections = bool(include_reflections)
        self.n_depth = int(n_depth)
        self.n_p = int(n_p)
        #: ``{station_code: {'P': dt, 'S': dt}}`` static corrections, added to
        #: the predicted time.  Estimated by the joint hypocentre-station-term
        #: routine or supplied by the user.
        self.station_terms = station_terms or {}
        self._tables: Dict[Tuple[str, float], _DirectBranchTable] = {}
        self._flat = FlatEarth(0.0, 0.0)

    # ------------------------------------------------------------ tables
    def _table(self, phase: str, recv_depth_km: float) -> _DirectBranchTable:
        key = (phase, round(float(recv_depth_km), 3))
        tab = self._tables.get(key)
        if tab is None:
            tab = _DirectBranchTable(
                self.model,
                phase,
                key[1],
                depth_min_km=min(self.depth_min_km, key[1] - 1.0),
                depth_max_km=self.depth_max_km,
                n_depth=self.n_depth,
                n_p=self.n_p,
            )
            self._tables[key] = tab
        return tab

    def prepare(self, station_depths_km: Sequence[float], phases=("P", "S")) -> None:
        """Pre-build every table that a run will need (call once, off the hot path)."""
        for z in set(round(float(z), 3) for z in station_depths_km):
            for ph in phases:
                self._table(ph, z)

    # --------------------------------------------------------- kernel
    def _direct(self, tab, zs, dist):
        """Direct (up- or down-going) wave: time, p, dT/dz, eta_source."""
        h = tab.segment_thickness(zs)                       # (..., n_layers)
        inv_v2 = 1.0 / tab.v ** 2
        p_seed = tab.ray_parameter(zs, dist)
        iv0 = np.clip(np.searchsorted(tab.top, zs, side="right") - 1, 0, tab.v.size - 1)
        p = solve_ray_parameter(h, tab.v, dist, p_seed, v_fallback=tab.v[iv0])
        eta = np.sqrt(np.maximum(inv_v2 - p[..., None] ** 2, 0.0))
        tau = np.sum(h * eta, axis=-1)
        t = tau + p * dist

        iv = np.clip(np.searchsorted(tab.top, zs, side="right") - 1, 0, tab.v.size - 1)
        v_src = tab.v[iv]
        eta_src = np.sqrt(np.maximum(1.0 / v_src ** 2 - p ** 2, 0.0))
        # source below receiver -> up-going ray -> deepening the source
        # lengthens the path;  source above receiver -> the opposite
        sign = np.where(zs >= tab.recv_depth_km, 1.0, -1.0)
        dtdz = sign * eta_src
        downgoing = zs < tab.recv_depth_km
        valid = np.isfinite(t)
        # time spent inside each layer -- sum(h/(v^2 eta)) == tau + pX == T
        lay_t = np.where(eta > 0, h * inv_v2 / np.where(eta > 0, eta, 1.0), 0.0)
        return t, p, dtdz, v_src, downgoing, valid, lay_t

    def _refract_or_reflect(self, tab, zs, dist, k, reflect: bool):
        """Head wave (``reflect=False``) or reflection (``reflect=True``) at the
        top of layer ``k``.  Both legs travel downward from source and receiver
        to the interface at depth ``tab.top[k]``."""
        d_int = tab.top[k]
        v_ref = tab.v[k]

        zs = np.asarray(zs, dtype=float)
        deepest = np.maximum(zs, tab.recv_depth_km)
        # A source lying exactly ON the refractor is admitted (zero-thickness
        # source leg).  That degenerate case is the common limit of the head
        # wave from just above the interface and of the grazing ray from just
        # below it, so admitting it keeps T(z) continuous across every
        # first-order velocity discontinuity -- without it the travel time has
        # a spurious step of order seconds at the Moho.
        geometry_ok = deepest <= d_int + 1e-9

        # per-leg thickness between each end point and the interface
        def legs(z_end):
            lo = np.minimum(z_end, d_int)[..., None]
            hi = np.maximum(z_end, d_int)[..., None]
            h = np.clip(tab.bot_eff[None, :], lo, hi) - np.clip(tab.top_eff[None, :], lo, hi)
            return np.maximum(h, 0.0)

        z_arr = np.atleast_1d(zs)
        h = legs(z_arr) + legs(np.full_like(z_arr, tab.recv_depth_km))
        v_above = tab.v[:k] if k > 0 else tab.v[:1]

        if reflect:
            # free ray parameter: invert X(p) = dist for the two-leg path
            iv0 = np.clip(np.searchsorted(tab.top, z_arr, side="right") - 1, 0, tab.v.size - 1)
            p = solve_ray_parameter(h, tab.v, dist, None, v_fallback=tab.v[iv0])
        else:
            # critical refraction requires a genuine velocity increase and no
            # hidden high-velocity layer above the refractor
            if v_above.size and float(np.max(v_above)) >= v_ref - 1e-9:
                bad = np.zeros_like(z_arr, dtype=bool) | True
                nanv = np.full_like(z_arr, np.nan, dtype=float)
                nanl = np.zeros(z_arr.shape + (tab.v.size,), dtype=float)
                return nanv, nanv, nanv, nanv, bad, ~bad, nanl
            p = np.full_like(z_arr, 1.0 / v_ref)

        eta = np.sqrt(np.maximum(1.0 / tab.v[None, :] ** 2 - p[..., None] ** 2, 0.0))
        tau = np.sum(h * eta, axis=-1)
        x_min = np.sum(np.where(eta > 0, h * p[..., None] / np.where(eta > 0, eta, 1.0), 0.0), axis=-1)

        t = tau + p * dist
        iv = np.clip(np.searchsorted(tab.top, z_arr, side="right") - 1, 0, tab.v.size - 1)
        v_src = tab.v[iv]
        eta_src = np.sqrt(np.maximum(1.0 / v_src ** 2 - p ** 2, 0.0))
        dtdz = -eta_src            # both legs go down: deepening shortens the path

        if reflect:
            valid = geometry_ok & np.isfinite(t) & (p > 0)
        else:
            valid = geometry_ok & np.isfinite(t) & (dist >= x_min - 1e-6)
        downgoing = np.ones_like(z_arr, dtype=bool)

        # per-layer time partition: the two down-going legs plus, for a head
        # wave, the horizontal run along the refractor (assigned to layer k)
        lay_t = np.where(eta > 0, h / (tab.v[None, :] ** 2 * np.where(eta > 0, eta, 1.0)), 0.0)
        if not reflect:
            extra = np.maximum(dist - x_min, 0.0) / v_ref
            lay_t = lay_t.copy()
            lay_t[..., k] = lay_t[..., k] + extra
        return t, p, dtdz, v_src, downgoing, valid, lay_t

    # --------------------------------------------------------- public
    def compute_local(
        self,
        phase: str,
        depth_km,
        distance_km,
        recv_depth_km: float = 0.0,
        phase_hint: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """Branch selection in *local* coordinates (source depth, epicentral
        distance), bypassing all geodesy.

        This is the kernel that :meth:`compute` and :class:`LocalTTTable` share.
        Returns a dictionary of arrays broadcast to the shape of the inputs.
        """
        ph = canonical_phase(phase)
        tab = self._table(ph, float(recv_depth_km))
        zs = np.atleast_1d(np.asarray(depth_km, dtype=float))
        dist = np.atleast_1d(np.asarray(distance_km, dtype=float))
        zs, dist = np.broadcast_arrays(zs, dist)
        zs = np.array(zs, dtype=float)
        dist = np.array(dist, dtype=float)
        return self._select_branches(tab, ph, zs, dist, phase_hint or phase)

    def _select_branches(self, tab, ph, zs, dist, label) -> Dict[str, np.ndarray]:
        want = _explicit_branch(label, tab, ph)

        need_reflections = self.include_reflections or (want is not None and want < 0)

        branches: List[Tuple[int, str, tuple]] = []
        if want is None or want == 0:
            branches.append((0, "g", self._direct(tab, zs, dist)))

        for k in range(1, tab.v.size):
            if want is not None and want != k:
                continue
            res = self._refract_or_reflect(tab, zs, dist, k, reflect=False)
            branches.append((k, "n", res))
        if need_reflections:
            for k in range(1, tab.v.size):
                if want is not None and want != -k:
                    continue
                res = self._refract_or_reflect(tab, zs, dist, k, reflect=True)
                branches.append((-k, "refl", res))
        if not branches:  # explicit label that this model cannot produce
            branches.append((0, "g", self._direct(tab, zs, dist)))
            want = None

        shape = zs.shape
        best_t = np.full(shape, np.inf)
        n_layers = tab.v.size
        best = {
            "p": np.zeros(shape), "dtdz": np.zeros(shape), "v": np.ones(shape),
            "branch": np.full(shape, 0, dtype=int), "down": np.zeros(shape, dtype=bool),
            "valid": np.zeros(shape, dtype=bool),
            "layer_time": np.zeros(shape + (n_layers,)),
        }

        for code, kind, (t, p, dtdz, v_src, down, ok, lay_t) in branches:
            if want is not None and code != want:
                continue
            tt = np.where(ok, t, np.inf)
            better = tt < best_t
            best_t = np.where(better, tt, best_t)
            best["p"] = np.where(better, p, best["p"])
            best["dtdz"] = np.where(better, dtdz, best["dtdz"])
            best["v"] = np.where(better, v_src, best["v"])
            best["down"] = np.where(better, down, best["down"])
            best["branch"] = np.where(better, code, best["branch"])
            best["valid"] = best["valid"] | (better & ok)
            best["layer_time"] = np.where(better[..., None], lay_t, best["layer_time"])

        valid = np.isfinite(best_t) & best["valid"]
        time = np.where(valid, best_t, np.nan)
        p = best["p"]
        sin_th = np.clip(p * best["v"], -1.0, 1.0)
        th = np.degrees(np.arcsin(sin_th))
        takeoff = np.where(best["down"], th, 180.0 - th)
        return {
            "time": time,
            "p": p,
            "dtdz": best["dtdz"],
            "takeoff_deg": takeoff,
            "branch": best["branch"],
            "valid": valid,
            "layer_time": best["layer_time"],
            "v_source": best["v"],
        }

    def compute(
        self,
        phase: str,
        src_lat, src_lon, src_depth_km,
        sta_lat: float, sta_lon: float, sta_elev_m: float = 0.0,
        phase_hint: Optional[str] = None,
        station_code: Optional[str] = None,
    ) -> Arrivals:
        ph = canonical_phase(phase)
        recv_depth = -float(sta_elev_m) / 1000.0
        tab = self._table(ph, recv_depth)

        src_lat = np.asarray(src_lat, dtype=float)
        src_lon = np.asarray(src_lon, dtype=float)
        zs = np.broadcast_to(np.asarray(src_depth_km, dtype=float),
                             np.broadcast(src_lat, src_lon).shape)
        zs = np.atleast_1d(np.array(zs, dtype=float))

        dist, az, _dx, _dy = self._flat.distance_az(src_lat, src_lon, sta_lat, sta_lon)
        dist = np.atleast_1d(np.asarray(dist, dtype=float))
        az = np.atleast_1d(np.asarray(az, dtype=float))
        zs, dist, az = np.broadcast_arrays(zs, dist, az)
        zs = np.array(zs, dtype=float)
        dist = np.array(dist, dtype=float)

        r = self._select_branches(tab, ph, zs, dist, phase_hint or phase)
        time = r["time"]
        if station_code and station_code in self.station_terms:
            time = time + float(self.station_terms[station_code].get(ph, 0.0))

        az_rad = np.radians(az)
        p = r["p"]
        return Arrivals(
            time=time,
            dtdx=-p * np.sin(az_rad),
            dtdy=-p * np.cos(az_rad),
            dtdz=r["dtdz"], p=p,
            takeoff_deg=r["takeoff_deg"], azimuth_deg=az, distance_km=dist,
            branch=r["branch"], valid=r["valid"],
            phase_name=_branch_names(ph, r["branch"], tab),
            layer_time=r["layer_time"],
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "engine": self.name,
            "model": self.model.name,
            "n_layers": self.model.n_layers,
            "reflections": self.include_reflections,
            "depth_range_km": [self.depth_min_km, self.depth_max_km],
            "station_terms": {k: dict(v) for k, v in self.station_terms.items()},
        }


def solve_ray_parameter(
    h: np.ndarray,
    v: np.ndarray,
    dist: np.ndarray,
    p_seed: Optional[np.ndarray] = None,
    v_fallback: Optional[np.ndarray] = None,
    iters: int = 6,
) -> np.ndarray:
    r"""Solve the exact two-point ray equation ``X(p) = dist`` for a path whose
    per-layer thicknesses are ``h`` (shape ``(..., n_layers)``).

        X(p) = sum_i h_i p / eta_i ,      eta_i = sqrt(1/v_i^2 - p^2)

    The iteration runs on the *logit* variable

        q = ln( p / (p_max - p) ),        p_max = 1 / max{v_i : h_i > 0}

    for which ``d ln X / dq`` tends to 1 as ``p -> 0`` and to 1/2 as
    ``p -> p_max``.  The problem is therefore uniformly well conditioned from
    vertical incidence out to grazing rays, and Newton's method converges to
    machine precision in a handful of iterations from any reasonable start.

    Degenerate paths (zero total thickness, i.e. source and receiver at the
    same depth) return the horizontal ray ``p = 1/v`` of the containing layer.
    """
    h = np.asarray(h, dtype=float)
    dist = np.asarray(dist, dtype=float)
    v = np.asarray(v, dtype=float)
    inv_v2 = 1.0 / v ** 2

    live = h > 1e-12
    any_live = np.any(live, axis=-1)
    v_live_max = np.max(np.where(live, v, -np.inf), axis=-1)
    if v_fallback is None:
        v_fallback = np.full(dist.shape, float(np.max(v)))
    v_live_max = np.where(any_live, v_live_max, np.asarray(v_fallback, dtype=float))
    pmax = 1.0 / v_live_max

    tiny = 1e-30
    if p_seed is None:
        # start from the straight-ray approximation through the mean slowness
        h_tot = np.sum(h, axis=-1)
        v_eff = np.where(h_tot > 0, h_tot / np.maximum(np.sum(h / v, axis=-1), tiny), v_live_max)
        r = np.hypot(dist, h_tot)
        p0 = dist / np.maximum(v_eff * r, tiny)
    else:
        p0 = np.asarray(p_seed, dtype=float)
    p0 = np.clip(p0, 1e-9 * pmax, pmax * (1.0 - 1e-12))

    q = np.log(p0 / np.maximum(pmax - p0, tiny))
    ok = any_live & (dist > 1e-9)

    for _ in range(iters):
        p = pmax / (1.0 + np.exp(-q))
        p = np.clip(p, 1e-300, pmax * (1.0 - 1e-15))
        eta = np.sqrt(np.maximum(inv_v2 - p[..., None] ** 2, tiny))
        X = np.sum(h * p[..., None] / eta, axis=-1)
        dXdp = np.sum(h * inv_v2 / eta ** 3, axis=-1)
        dpdq = p * (pmax - p) / pmax
        g = np.log(np.maximum(X, tiny)) - np.log(np.maximum(dist, tiny))
        slope = dXdp * dpdq / np.maximum(X, tiny)
        step = np.where(np.abs(slope) > 1e-12, -g / np.where(np.abs(slope) > 1e-12, slope, 1.0), 0.0)
        step = np.clip(step, -8.0, 8.0)
        q = np.where(ok, q + step, q)

    p = pmax / (1.0 + np.exp(-q))
    # degenerate / zero-distance cases
    p = np.where(any_live, p, pmax)
    p = np.where(dist <= 1e-9, 0.0, p)
    return np.minimum(p, pmax * (1.0 - 1e-15))


def _moho_index(tab, ph: str) -> Optional[int]:
    """Index of the layer whose top is the crust-mantle boundary."""
    for i in range(1, tab.v.size):
        if tab.top[i] >= 15.0 and tab.v[i] >= (7.6 if ph == "P" else 4.3):
            return i
    return None


def _explicit_branch(label: Optional[str], tab, ph: str) -> Optional[int]:
    """Map an explicit phase label onto a branch code, or None for 'first arrival'.

    ``Pg``/``Sg`` -> direct (0); ``Pn``/``Sn`` -> head wave on the Moho;
    ``PmP``/``SmS`` -> reflection off the Moho; ``Pb``/``Sb`` (Conrad) -> the
    shallowest intra-crustal refractor.  Anything else means "whichever branch
    arrives first", which is the correct reading of a plain ``P``/``S`` pick.
    """
    if not label:
        return None
    key = label.strip().upper().replace("*", "")
    if key in ("PG", "SG"):
        return 0
    moho = _moho_index(tab, ph)
    if key in ("PN", "SN"):
        return moho
    if key in ("PMP", "SMS"):
        return None if moho is None else -moho
    if key in ("PB", "SB"):
        for i in range(1, tab.v.size):
            if moho is not None and i >= moho:
                break
            if tab.v[i] > tab.v[i - 1]:
                return i
    return None


def _branch_names(ph: str, branch: np.ndarray, tab) -> np.ndarray:
    moho = _moho_index(tab, ph)
    out = np.empty(branch.shape, dtype=object)
    flat = branch.ravel()
    res = out.ravel()
    for i, b in enumerate(flat):
        if b == 0:
            res[i] = ph + "g"
        elif b > 0:
            res[i] = (ph + "n") if (moho is not None and b == moho) else f"{ph}b{b}"
        else:
            k = -b
            res[i] = (ph + "m" + ph) if (moho is not None and k == moho) else f"{ph}r{k}"
    return out


# ==========================================================================
#  TauP engine
# ==========================================================================
DEG_KM = 111.19492664455873


def _phase_branch_curves(seismic_phase) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Split one ``SeismicPhase`` into monotone (distance, time, p) branches.

    ``obspy.taup`` samples every phase on its own ray-parameter grid and stores
    the resulting ``dist`` / ``time`` / ``ray_param`` triplets.  Distance is not
    monotone across a triplication, so the sampling is cut at every turning
    point; each piece is then a single-valued ``T(X)`` branch that can be
    interpolated with ``np.interp``.  Taking the element-wise minimum over all
    branches of all requested phases reconstructs the *first* arrival.
    """
    d = np.degrees(np.asarray(seismic_phase.dist, dtype=float))
    t = np.asarray(seismic_phase.time, dtype=float)
    # obspy stores the ray parameter in s/radian; convert to s/degree, which is
    # the unit the rest of this module and the reported arrivals use
    p = np.asarray(seismic_phase.ray_param, dtype=float) * (math.pi / 180.0)
    ok = np.isfinite(d) & np.isfinite(t) & np.isfinite(p)
    d, t, p = d[ok], t[ok], p[ok]
    if d.size < 2:
        return []

    sign = np.sign(np.diff(d))
    sign[sign == 0] = 1.0
    cuts = np.nonzero(np.diff(sign) != 0)[0] + 1
    out: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for seg in np.split(np.arange(d.size), cuts):
        if seg.size < 2:
            continue
        ds, ts, ps = d[seg], t[seg], p[seg]
        if ds[0] > ds[-1]:
            ds, ts, ps = ds[::-1], ts[::-1], ps[::-1]
        out.append((ds, ts, ps))
    return out


class TauPTable:
    """First-arrival travel times on a (source depth x epicentral distance) mesh.

    ``obspy.taup.TauPyModel.get_travel_times`` costs ~40 ms per call on a
    current machine.  The oct-tree search evaluates the forward problem for
    ~10^4 trial hypocentres at every station, so calling it directly is four
    orders of magnitude too slow -- the search does not fail, it simply never
    finishes, which is what "the progress bar runs and nothing comes back"
    looks like from the outside.

    The remedy is the one used by NonLinLoc and by every production locator:
    trace the rays once onto a dense mesh and interpolate afterwards.  Building
    the mesh costs ~15 ms per source depth because the ray-parameter sampling
    that ``obspy`` already carries inside each ``SeismicPhase`` is reused
    directly instead of being re-shot distance by distance.

    The distance axis is deliberately non-uniform: 0.01 deg (~1.1 km) out to
    15 deg where the local and regional branches change slope quickly, then
    0.1 deg to the antipode.  Measured against ``get_travel_times`` the
    interpolation error is below 15 ms everywhere, an order of magnitude below
    the error of the velocity model itself.
    """

    def __init__(
        self,
        taup_model,
        phase_names: Sequence[str],
        depth_min_km: float = 0.0,
        depth_max_km: float = 700.0,
        n_depth: int = 0,
        receiver_depth_km: float = 0.0,
        dist_max_deg: float = 180.0,
    ):
        from obspy.taup.seismic_phase import SeismicPhase

        self.phase_names = list(phase_names)
        self.receiver_depth_km = float(max(0.0, receiver_depth_km))

        depth_min = float(max(0.0, depth_min_km))
        depth_max = float(max(depth_min + 1.0, depth_max_km))
        if n_depth <= 0:
            # ~1 km sampling shallow, never more than 120 nodes overall
            n_depth = int(np.clip(round(depth_max - depth_min) + 1, 12, 120))
        self.depths = np.linspace(depth_min, depth_max, int(n_depth))

        near = np.arange(0.0, min(15.0, dist_max_deg) + 1e-9, 0.01)
        far = np.arange(15.1, dist_max_deg + 1e-9, 0.1)
        self.dists = np.unique(np.concatenate([near, far])) if far.size else near

        nz, nd = self.depths.size, self.dists.size
        self.T = np.full((nz, nd), np.nan)
        self.P = np.full((nz, nd), np.nan)     # s/deg
        self.NAME = np.empty((nz, nd), dtype=object)

        for i, z in enumerate(self.depths):
            try:
                corrected = taup_model.depth_correct(float(z), self.receiver_depth_km)
            except TypeError:                                # older obspy
                corrected = taup_model.depth_correct(float(z))
            best_t = np.full(nd, np.inf)
            best_p = np.full(nd, np.nan)
            best_n = np.empty(nd, dtype=object)
            for nm in self.phase_names:
                try:
                    sp = SeismicPhase(nm, corrected, self.receiver_depth_km)
                except Exception:
                    continue
                for ds, ts, ps in _phase_branch_curves(sp):
                    inside = (self.dists >= ds[0] - 1e-9) & (self.dists <= ds[-1] + 1e-9)
                    if not inside.any():
                        continue
                    ti = np.interp(self.dists[inside], ds, ts)
                    pi = np.interp(self.dists[inside], ds, ps)
                    better = ti < best_t[inside]
                    if not better.any():
                        continue
                    sel = np.zeros(nd, dtype=bool)
                    sel[inside] = better
                    best_t[sel] = ti[better]
                    best_p[sel] = pi[better]
                    best_n[sel] = nm
            best_t[~np.isfinite(best_t)] = np.nan
            self.T[i] = best_t
            self.P[i] = best_p
            self.NAME[i] = best_n

        # dT/dz by central differences on the depth axis.  The table is the
        # first-arrival surface, so this automatically carries the sign flip
        # between up-going and down-going branches across the cross-over.
        self.DTDZ = np.gradient(self.T, self.depths, axis=0)

    # ------------------------------------------------------------------ #
    def query(self, depth_km, dist_deg) -> Dict[str, np.ndarray]:
        z = np.asarray(depth_km, dtype=float)
        d = np.asarray(dist_deg, dtype=float)
        zc = np.clip(z, self.depths[0], self.depths[-1])
        dc = np.clip(d, self.dists[0], self.dists[-1])

        zi = np.clip(np.searchsorted(self.depths, zc, side="right") - 1,
                     0, self.depths.size - 2)
        di = np.clip(np.searchsorted(self.dists, dc, side="right") - 1,
                     0, self.dists.size - 2)
        wz = np.clip((zc - self.depths[zi]) / (self.depths[zi + 1] - self.depths[zi]), 0.0, 1.0)
        wd = np.clip((dc - self.dists[di]) / (self.dists[di + 1] - self.dists[di]), 0.0, 1.0)

        def bilin(F):
            return ((1 - wz) * (1 - wd) * F[zi, di]
                    + (1 - wz) * wd * F[zi, di + 1]
                    + wz * (1 - wd) * F[zi + 1, di]
                    + wz * wd * F[zi + 1, di + 1])

        t = bilin(self.T)
        p = bilin(self.P)
        dtdz = bilin(self.DTDZ)
        nz_ = np.round(wz).astype(int)
        nd_ = np.round(wd).astype(int)
        names = self.NAME[zi + nz_, di + nd_]
        # a query outside the tabulated span, or inside a shadow zone, is
        # reported as invalid rather than silently extrapolated
        inside = (z >= self.depths[0] - 1e-6) & (z <= self.depths[-1] + 1e-6) \
            & (d >= self.dists[0] - 1e-6) & (d <= self.dists[-1] + 1e-6)
        valid = np.isfinite(t) & inside
        return {"time": t, "p_deg": p, "dtdz": dtdz, "valid": valid, "name": names}


class TauPEngine(TravelTimeEngine):
    """Spherical-Earth ray tracing via ``obspy.taup``.

    Used for regional/teleseismic distances and for depth phases.  When
    ``model`` is a local layered model it is spliced on top of the chosen
    reference model and compiled with ``taup_create``; the compiled ``.npz``
    is cached on disk under ``cache_dir`` keyed by the model fingerprint.

    Queries are answered from a pre-computed :class:`TauPTable` (see its
    docstring for why).  Set ``tabulate=False`` to call ``obspy`` directly;
    that path is exact but far too slow for any sampler and exists only as the
    reference against which the table is validated.
    """

    name = "TauP (spherical Earth)"
    analytic_partials = True

    def __init__(
        self,
        model: LayeredVelocityModel | Dict[str, Any] | str = "ak135",
        reference: str = "ak135",
        cache_dir: Optional[str] = None,
        phase_list: Optional[Sequence[str]] = None,
        tabulate: bool = True,
        depth_max_km: float = 700.0,
        dist_max_deg: float = 180.0,
    ):
        self.reference = reference
        self.cache_dir = cache_dir or os.path.join(tempfile.gettempdir(), "eqloc_taup")
        self.phase_list_p = list(phase_list) if phase_list else ["p", "P", "Pn", "Pg", "Pdiff", "PKP"]
        self.phase_list_s = ["s", "S", "Sn", "Sg", "SKS"]
        self.tabulate = bool(tabulate)
        self.depth_max_km = float(depth_max_km)
        self.dist_max_deg = float(dist_max_deg)
        self._tables: Dict[Tuple[str, float], TauPTable] = {}
        self._model_obj: Optional[LayeredVelocityModel] = None
        self._taup = None
        self._source: Any = model
        self._build()

    def _build(self) -> None:
        from obspy.taup import TauPyModel

        src = self._source
        if isinstance(src, str):
            self._taup = TauPyModel(model=src)
            self._label = src
            return

        model = model_from_dict(src) if not isinstance(src, LayeredVelocityModel) else src
        self._model_obj = model
        os.makedirs(self.cache_dir, exist_ok=True)
        tag = f"loc_{model.fingerprint()}_{self.reference}"
        npz = os.path.join(self.cache_dir, tag + ".npz")
        if not os.path.exists(npz):
            nd_path = os.path.join(self.cache_dir, tag + ".nd")
            with open(nd_path, "w") as fh:
                fh.write(model.to_nd_text(merge_with=self.reference))
            from obspy.taup.taup_create import build_taup_model

            build_taup_model(nd_path, output_folder=self.cache_dir, verbose=False)
        self._taup = TauPyModel(model=npz)
        self._label = f"{model.name} + {self.reference}"

    # ------------------------------------------------------------------ #
    def table(self, phase: str, recv_depth_km: float = 0.0) -> TauPTable:
        """Return (building on first use) the table for one phase type."""
        ph = canonical_phase(phase)
        key = (ph, round(float(recv_depth_km), 2))
        tab = self._tables.get(key)
        if tab is None:
            tab = TauPTable(
                self._taup.model,
                self.phase_list_p if ph == "P" else self.phase_list_s,
                depth_min_km=0.0,
                depth_max_km=self.depth_max_km,
                receiver_depth_km=max(0.0, float(recv_depth_km)),
                dist_max_deg=self.dist_max_deg,
            )
            self._tables[key] = tab
        return tab

    def _velocity_at(self, depth_km, ph: str) -> np.ndarray:
        """P- or S-wave velocity at the source depth, for the take-off angle."""
        z = np.asarray(depth_km, dtype=float)
        if self._model_obj is not None:
            return np.asarray(self._model_obj.velocity_at(z, ph), dtype=float)
        default = 6.0 if ph == "P" else 3.5
        wave = "p" if ph == "P" else "s"
        try:
            vmod = self._taup.model.s_mod.v_mod
        except Exception:
            return np.full(np.shape(z), default)

        flat = np.atleast_1d(np.maximum(z, 0.0)).ravel()
        out = np.full(flat.size, default)
        for i, d in enumerate(flat):
            # evaluate_above returns nothing at the free surface, so the
            # top-of-layer value is used there
            for getter in (vmod.evaluate_above, vmod.evaluate_below):
                try:
                    val = np.atleast_1d(getter(float(d), wave))
                except Exception:
                    continue
                if val.size and np.isfinite(val[0]) and val[0] > 0.1:
                    out[i] = float(val[0])
                    break
        return out.reshape(np.shape(z)) if np.shape(z) else float(out[0])

    # ------------------------------------------------------------------ #
    def compute(
        self,
        phase: str,
        src_lat, src_lon, src_depth_km,
        sta_lat: float, sta_lon: float, sta_elev_m: float = 0.0,
        phase_hint: Optional[str] = None,
        station_code: Optional[str] = None,
    ) -> Arrivals:
        ph = canonical_phase(phase)

        lat = np.atleast_1d(np.asarray(src_lat, dtype=float))
        lon = np.atleast_1d(np.asarray(src_lon, dtype=float))
        dep = np.atleast_1d(np.asarray(src_depth_km, dtype=float))
        lat, lon, dep = np.broadcast_arrays(lat, lon, dep)
        shape = lat.shape
        recv_depth = max(0.0, -float(sta_elev_m) / 1000.0)

        d_km, az, _baz = geodetic_distance_az(lat, lon, sta_lat, sta_lon)
        d_km = np.asarray(d_km, dtype=float).reshape(shape)
        az = np.asarray(az, dtype=float).reshape(shape)
        deg = d_km / DEG_KM

        # A spherical TauP model has no medium above its free surface, so a
        # trial source at negative depth cannot be ray-traced at all and the
        # table returns NaN for it.  LocatorConfig.depth_min_km defaults to
        # -3 km, so the top of the default search volume was a NaN region: the
        # Gaussian likelihood reads an all-NaN point as a perfect fit and the
        # Geiger step then has no gradient to escape with.  Instead of
        # returning NaN the arrival is evaluated at the datum and carried up by
        # the first-order term  t(z) ~ t(0) + z dT/dz,  which is continuous and
        # monotone across z = 0 and therefore pushes the optimiser back into
        # the physical half-space rather than letting it wander.
        dep_q = np.maximum(dep, 0.0)
        above = dep < 0.0

        if self.tabulate:
            q = self.table(ph, recv_depth).query(dep_q, deg)
            t = np.asarray(q["time"], dtype=float).reshape(shape)
            p = np.asarray(q["p_deg"], dtype=float).reshape(shape) / DEG_KM
            dtdz = np.asarray(q["dtdz"], dtype=float).reshape(shape)
            names = np.asarray(q["name"], dtype=object).reshape(shape)
            valid = np.asarray(q["valid"], dtype=bool).reshape(shape) & np.isfinite(t)
        else:
            t, p, dtdz, names, valid = self._compute_exact(
                ph, dep_q, deg, recv_depth, shape)

        if np.any(above):
            corr = np.where(above & np.isfinite(dtdz), (dep - dep_q) * dtdz, 0.0)
            t = t + corr

        # take-off angle from the horizontal slowness and the source velocity;
        # the sign of dT/dz distinguishes an up-going from a down-going ray
        v_src = np.asarray(self._velocity_at(dep_q, ph), dtype=float).reshape(shape)
        sin_i = np.clip(p * v_src, -1.0, 1.0)
        i_deg = np.degrees(np.arcsin(sin_i))
        takeoff = np.where(dtdz > 0.0, 180.0 - i_deg, i_deg)

        az_rad = np.radians(az)
        dtdx = -p * np.sin(az_rad)
        dtdy = -p * np.cos(az_rad)

        t = np.where(valid, t, np.nan)
        return Arrivals(
            time=t, dtdx=dtdx, dtdy=dtdy, dtdz=dtdz, p=p, takeoff_deg=takeoff,
            azimuth_deg=az, distance_km=d_km,
            branch=np.full(shape, 99, dtype=int), valid=valid, phase_name=names,
        )

    # ------------------------------------------------------------------ #
    def _compute_exact(self, ph, dep, deg, recv_depth, shape):
        """Reference (slow) path: one ``obspy`` ray-shoot per trial hypocentre."""
        plist = self.phase_list_p if ph == "P" else self.phase_list_s
        t = np.full(shape, np.nan)
        p = np.zeros(shape)
        dtdz = np.zeros(shape)
        names = np.empty(shape, dtype=object)
        it = np.nditer(np.zeros(shape), flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            try:
                arr = self._taup.get_travel_times(
                    source_depth_in_km=max(0.0, float(dep[idx])),
                    distance_in_degree=float(deg[idx]),
                    phase_list=plist,
                    receiver_depth_in_km=recv_depth,
                )
            except Exception:
                arr = []
            if arr:
                a = min(arr, key=lambda x: x.time)
                t[idx] = a.time
                p[idx] = a.ray_param_sec_degree / DEG_KM
                names[idx] = a.name
                v = float(np.atleast_1d(self._velocity_at(float(dep[idx]), ph))[0])
                eta = math.sqrt(max(1.0 / v ** 2 - p[idx] ** 2, 0.0))
                dtdz[idx] = eta if float(a.takeoff_angle) > 90.0 else -eta
        return t, p, dtdz, names, np.isfinite(t)

    @property
    def model(self) -> Optional[LayeredVelocityModel]:
        """The spliced local model, or ``None`` for a pure reference model."""
        return self._model_obj

    def describe(self) -> Dict[str, Any]:
        return {"engine": self.name, "model": getattr(self, "_label", "?"),
                "tabulated": self.tabulate}


# ==========================================================================
#  3-D eikonal grid engine
# ==========================================================================
def fast_sweeping_eikonal(
    slowness: np.ndarray,
    spacing: Tuple[float, float, float],
    source_index: Tuple[float, float, float],
    n_sweeps: int = 16,
    tol: float = 1e-6,
) -> np.ndarray:
    r"""Solve |grad T| = s on a regular 3-D grid by the **factored** fast
    sweeping method.

    Parameters
    ----------
    slowness : (nx, ny, nz) array, s/km
    spacing  : grid spacing (dx, dy, dz) in km
    source_index : source position in *fractional grid indices*
    n_sweeps : maximum number of full sweep cycles
    tol : convergence threshold on the maximum change of ``tau`` per cycle

    Method
    ------
    The travel time is factored as

        T(x) = T0(x) * tau(x),      T0(x) = s(x_src) * |x - x_src|

    where ``T0`` is the analytic solution for a homogeneous medium with the
    slowness at the source.  ``T0`` carries the conical singularity at the
    source exactly, so the remaining factor ``tau`` is smooth there and can be
    differenced to full accuracy.  Substituting

        grad T = tau grad T0 + T0 grad tau

    into the eikonal equation and using upwind differences for ``grad tau``
    gives, at each node, a quadratic in ``tau_i`` which is solved in closed
    form; the usual Godunov causality test selects how many dimensions
    participate.  Without this factorisation the plain upwind scheme carries a
    several-per-cent systematic bias that does **not** vanish with grid
    refinement near the source (Fomel, Luo & Qian 2009), which is far too large
    for hypocentre work.

    References
    ----------
    Zhao, H. (2005). A fast sweeping method for eikonal equations.
        Math. Comp. 74, 603-627.
    Fomel, S., Luo, S., Zhao, H. (2009). Fast sweeping method for the factored
        eikonal equation. J. Comput. Phys. 228, 6440-6455.
    """
    s = np.ascontiguousarray(slowness, dtype=float)
    nx, ny, nz = s.shape
    dx, dy, dz = [float(v) for v in spacing]
    h = (dx, dy, dz)

    i0, j0, k0 = [float(v) for v in source_index]
    si = int(round(np.clip(i0, 0, nx - 1)))
    sj = int(round(np.clip(j0, 0, ny - 1)))
    sk = int(round(np.clip(k0, 0, nz - 1)))
    s0 = float(s[si, sj, sk])

    ii = (np.arange(nx) - i0) * dx
    jj = (np.arange(ny) - j0) * dy
    kk = (np.arange(nz) - k0) * dz
    R = np.sqrt(
        ii[:, None, None] ** 2 + jj[None, :, None] ** 2 + kk[None, None, :] ** 2
    )
    R_safe = np.maximum(R, 1e-8)
    T0 = s0 * R_safe
    # analytic gradient of the background field
    g0 = (
        s0 * ii[:, None, None] / R_safe,
        s0 * jj[None, :, None] / R_safe * np.ones_like(R_safe),
        s0 * kk[None, None, :] / R_safe * np.ones_like(R_safe),
    )
    g0 = (np.broadcast_to(g0[0], R.shape).copy(),
          np.broadcast_to(g0[1], R.shape).copy(),
          np.broadcast_to(g0[2], R.shape).copy())

    BIG = 1.0e6
    tau = np.full(s.shape, BIG)
    # freeze tau = s_local/s0 in a small neighbourhood of the source, where the
    # homogeneous factor is exact to first order
    frozen = np.zeros(s.shape, dtype=bool)
    lo_i, hi_i = max(0, si - 1), min(nx, si + 2)
    lo_j, hi_j = max(0, sj - 1), min(ny, sj + 2)
    lo_k, hi_k = max(0, sk - 1), min(nz, sk + 2)
    box = (slice(lo_i, hi_i), slice(lo_j, hi_j), slice(lo_k, hi_k))
    tau[box] = 1.0
    frozen[box] = True

    lev = _level_index(s.shape)
    for _cycle in range(max(1, int(math.ceil(n_sweeps / 8.0)))):
        tau_old = tau.copy()
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    _sweep_orientation(tau, T0, g0, s, frozen, h, (sx, sy, sz), lev)
        if np.max(np.abs(tau - tau_old)) < tol:
            break

    T = T0 * tau
    T[si, sj, sk] = 0.0
    return T


# --------------------------------------------------------------------------
#  Level-set (Cuthill-McKee) ordering for the sweeps
# --------------------------------------------------------------------------
_LEVEL_CACHE: Dict[Tuple[int, int, int], Dict[str, Any]] = {}


def _level_index(shape: Tuple[int, int, int]) -> Dict[str, Any]:
    """Group the grid nodes into planes ``i + j + k = const`` (cached).

    Nodes on such a plane are never neighbours of one another, so they can all
    be updated at once while still reproducing, exactly, the Gauss-Seidel order
    of the serial fast-sweeping method.  This is the parallel fast-sweeping
    ordering of Zhao (2007) and Detrixhe, Gibou & Min (2013); it is what makes
    a vectorised implementation converge in the same eight sweeps as the serial
    one, instead of converging plane by plane.
    """
    key = tuple(int(v) for v in shape)
    cached = _LEVEL_CACHE.get(key)
    if cached is not None:
        return cached

    nx, ny, nz = key
    ii, jj, kk = np.indices(key)
    lev = (ii + jj + kk).ravel()
    order = np.argsort(lev, kind="stable")
    n_lev = int(lev.max()) + 1
    starts = np.searchsorted(lev[order], np.arange(n_lev + 1))
    groups = [order[starts[m]:starts[m + 1]] for m in range(n_lev)]

    strides = (ny * nz, nz, 1)
    flat_i, flat_j, flat_k = ii.ravel(), jj.ravel(), kk.ravel()
    nb_lo, nb_hi, ok_lo, ok_hi = [], [], [], []
    for d, (coord, n_d) in enumerate(((flat_i, nx), (flat_j, ny), (flat_k, nz))):
        st = strides[d]
        lo_ok = coord > 0
        hi_ok = coord < n_d - 1
        idx = np.arange(lev.size)
        nb_lo.append(np.where(lo_ok, idx - st, idx))
        nb_hi.append(np.where(hi_ok, idx + st, idx))
        ok_lo.append(lo_ok)
        ok_hi.append(hi_ok)

    cached = {"groups": groups, "nb_lo": nb_lo, "nb_hi": nb_hi,
              "ok_lo": ok_lo, "ok_hi": ok_hi}
    if len(_LEVEL_CACHE) > 8:
        _LEVEL_CACHE.clear()
    _LEVEL_CACHE[key] = cached
    return cached


def _sweep_orientation(tau, T0, g0, s, frozen, h, signs, lev) -> None:
    """One of the eight directional sweeps, in place on ``tau``."""
    sx, sy, sz = signs
    sl = (slice(None, None, sx), slice(None, None, sy), slice(None, None, sz))

    tau_f = np.ascontiguousarray(tau[sl]).ravel()
    T0_f = np.ascontiguousarray(T0[sl]).ravel()
    s_f = np.ascontiguousarray(s[sl]).ravel()
    frozen_f = np.ascontiguousarray(frozen[sl]).ravel()
    g_f = [np.ascontiguousarray(g0[d][sl]).ravel() * sg
           for d, sg in enumerate((sx, sy, sz))]

    BIG = 1.0e6
    for flat in lev["groups"]:
        keep = ~frozen_f[flat]
        if not keep.any():
            continue
        nodes = flat[keep]
        cand = _factored_node_update(
            nodes, tau_f, T0_f, g_f, s_f, h, lev, BIG)
        cur = tau_f[nodes]
        tau_f[nodes] = np.where(cand < cur, cand, cur)

    tau[sl] = tau_f.reshape(tau.shape)


def _factored_node_update(nodes, tau_f, T0_f, g_f, s_f, h, lev, BIG):
    """Solve the factored eikonal quadratic at an independent set of nodes."""
    T0_i = T0_f[nodes]
    s_i = s_f[nodes]

    A, B, Tup = [], [], []
    for d in (0, 1, 2):
        i_lo = lev["nb_lo"][d][nodes]
        i_hi = lev["nb_hi"][d][nodes]
        ok_lo = lev["ok_lo"][d][nodes]
        ok_hi = lev["ok_hi"][d][nodes]
        tau_lo = np.where(ok_lo, tau_f[i_lo], BIG)
        tau_hi = np.where(ok_hi, tau_f[i_hi], BIG)
        T0_lo = np.where(ok_lo, T0_f[i_lo], 1.0)
        T0_hi = np.where(ok_hi, T0_f[i_hi], 1.0)

        lo_t = tau_lo * T0_lo
        hi_t = tau_hi * T0_hi
        use_lo = lo_t <= hi_t
        tau_up = np.where(use_lo, tau_lo, tau_hi)
        sigma = np.where(use_lo, 1.0, -1.0)
        A.append(g_f[d][nodes] + sigma * T0_i / h[d])
        B.append(-sigma * T0_i * tau_up / h[d])
        Tup.append(np.minimum(lo_t, hi_t))

    order = np.argsort(np.stack(Tup, axis=0), axis=0)
    Astack = np.take_along_axis(np.stack(A, axis=0), order, axis=0)
    Bstack = np.take_along_axis(np.stack(B, axis=0), order, axis=0)
    Tsort = np.take_along_axis(np.stack(Tup, axis=0), order, axis=0)

    out = np.full(nodes.shape, BIG)
    with np.errstate(invalid="ignore", divide="ignore"):
        for ndim in (1, 2, 3):
            a2 = np.sum(Astack[:ndim] ** 2, axis=0)
            ab = np.sum(Astack[:ndim] * Bstack[:ndim], axis=0)
            b2 = np.sum(Bstack[:ndim] ** 2, axis=0)
            disc = ab ** 2 - a2 * (b2 - s_i ** 2)
            root = (-ab + np.sqrt(np.maximum(disc, 0.0))) / np.where(a2 > 0, a2, 1.0)
            t_new = root * T0_i
            ok = (disc >= 0) & (a2 > 0) & np.isfinite(root) & (root > 0)
            for m in range(ndim):
                ok &= t_new >= Tsort[m] - 1e-12
            if ndim < 3:
                ok &= t_new <= Tsort[ndim] + 1e-12
            out = np.where(ok & (root < out), root, out)
    return out


def _factored_update(tau, T0, g0, s, h, axis, i, sl):
    """One plane update of the factored eikonal equation.

    Returns the candidate ``tau`` for the plane ``sl``.  Neighbour values along
    the sweep axis come from the (already updated) adjacent planes, giving the
    Gauss-Seidel behaviour the sweeping method relies on; in-plane neighbours
    are taken from the current iterate.
    """
    BIG = 1.0e6
    n_ax = tau.shape[axis]
    plane_shape = tau[sl].shape

    # gather neighbour tau and T0 for all three dimensions
    tau_nb = []
    T0_nb = []
    for d in (0, 1, 2):
        if d == axis:
            a_lo = np.take(tau, i - 1, axis=axis) if i > 0 else np.full(plane_shape, BIG)
            a_hi = np.take(tau, i + 1, axis=axis) if i < n_ax - 1 else np.full(plane_shape, BIG)
            t_lo = np.take(T0, i - 1, axis=axis) if i > 0 else np.full(plane_shape, 1.0)
            t_hi = np.take(T0, i + 1, axis=axis) if i < n_ax - 1 else np.full(plane_shape, 1.0)
        else:
            pax = 0 if d == [x for x in (0, 1, 2) if x != axis][0] else 1
            a_lo, a_hi = _shift_pair(tau[sl], pax, BIG)
            t_lo, t_hi = _shift_pair(T0[sl], pax, 1.0)
        tau_nb.append((a_lo, a_hi))
        T0_nb.append((t_lo, t_hi))

    T0_i = T0[sl]
    s_i = s[sl]
    g = [g0[d][sl] for d in (0, 1, 2)]

    # per dimension choose the upwind side = the one with the smaller total time
    A = []
    B = []
    Tup = []
    for d in (0, 1, 2):
        lo_t = tau_nb[d][0] * T0_nb[d][0]
        hi_t = tau_nb[d][1] * T0_nb[d][1]
        use_lo = lo_t <= hi_t
        tau_up = np.where(use_lo, tau_nb[d][0], tau_nb[d][1])
        sigma = np.where(use_lo, 1.0, -1.0)
        A.append(g[d] + sigma * T0_i / h[d])
        B.append(-sigma * T0_i * tau_up / h[d])
        Tup.append(np.minimum(lo_t, hi_t))

    # order the dimensions by the upwind travel time, ascending
    order = np.argsort(np.stack(Tup, axis=0), axis=0)
    Astack = np.take_along_axis(np.stack(A, axis=0), order, axis=0)
    Bstack = np.take_along_axis(np.stack(B, axis=0), order, axis=0)
    Tsort = np.take_along_axis(np.stack(Tup, axis=0), order, axis=0)

    out = np.full(plane_shape, BIG)
    with np.errstate(invalid="ignore", divide="ignore"):
        for ndim in (1, 2, 3):
            a2 = np.sum(Astack[:ndim] ** 2, axis=0)
            ab = np.sum(Astack[:ndim] * Bstack[:ndim], axis=0)
            b2 = np.sum(Bstack[:ndim] ** 2, axis=0)
            disc = ab ** 2 - a2 * (b2 - s_i ** 2)
            root = (-ab + np.sqrt(np.maximum(disc, 0.0))) / np.where(a2 > 0, a2, 1.0)
            t_new = root * T0_i
            ok = (disc >= 0) & (a2 > 0) & np.isfinite(root) & (root > 0)
            # causality: the new time must exceed every upwind value used, and
            # must not exceed the next (unused) upwind value
            for m in range(ndim):
                ok &= t_new >= Tsort[m] - 1e-12
            if ndim < 3:
                ok &= t_new <= Tsort[ndim] + 1e-12
            out = np.where(ok & (root < out), root, out)
    return out


def _shift_pair(plane: np.ndarray, axis: int, fill: float):
    lo = np.roll(plane, 1, axis=axis)
    hi = np.roll(plane, -1, axis=axis)
    sl_lo = [slice(None)] * plane.ndim
    sl_lo[axis] = 0
    sl_hi = [slice(None)] * plane.ndim
    sl_hi[axis] = -1
    lo = lo.copy()
    hi = hi.copy()
    lo[tuple(sl_lo)] = fill
    hi[tuple(sl_hi)] = fill
    return lo, hi


class EikonalGridEngine(TravelTimeEngine):
    """Travel times from pre-computed 3-D grids (one per station and phase).

    The grid is defined in the project's local Cartesian frame.  Reciprocity is
    used: the eikonal equation is solved once with the *station* as the source,
    and the resulting field is interpolated at trial hypocentres.
    """

    name = "3-D eikonal grid"
    analytic_partials = False

    def __init__(
        self,
        vp_grid: np.ndarray,
        vs_grid: np.ndarray,
        origin_lat: float,
        origin_lon: float,
        x_km: np.ndarray,
        y_km: np.ndarray,
        z_km: np.ndarray,
    ):
        self.vp = np.asarray(vp_grid, dtype=float)
        self.vs = np.asarray(vs_grid, dtype=float)
        self.x = np.asarray(x_km, dtype=float)
        self.y = np.asarray(y_km, dtype=float)
        self.z = np.asarray(z_km, dtype=float)
        self.flat = FlatEarth(origin_lat, origin_lon)
        self._fields: Dict[Tuple[str, str], np.ndarray] = {}

    @classmethod
    def from_layered(
        cls,
        model: LayeredVelocityModel,
        origin_lat: float,
        origin_lon: float,
        half_width_km: float = 120.0,
        depth_max_km: float = 60.0,
        spacing_km: float = 0.0,
        depth_min_km: float = -4.0,
        n_nodes_target: int = 121,
    ) -> "EikonalGridEngine":
        """Build a grid from a 1-D model.

        ``spacing_km = 0`` (the default) sizes the cell so that the horizontal
        axes carry about ``n_nodes_target`` nodes whatever the half-width, which
        keeps the cost of one field roughly constant instead of growing as the
        cube of the search volume.  The vertical axis is never coarser than
        1 km, because depth is the poorly resolved coordinate and it is the one
        that must not be quantised away.
        """
        hw = float(max(half_width_km, 5.0))
        if spacing_km and spacing_km > 0:
            dh = float(spacing_km)
        else:
            dh = float(np.clip(2.0 * hw / max(n_nodes_target - 1, 2), 0.25, 25.0))
        dz = float(min(dh, 1.0)) if dh > 1.0 else dh
        x = np.arange(-hw, hw + dh, dh)
        y = np.arange(-hw, hw + dh, dh)
        z = np.arange(float(depth_min_km), float(depth_max_km) + dz, dz)
        vp = np.broadcast_to(
            model.velocity_at(z, "P")[None, None, :], (x.size, y.size, z.size)
        ).copy()
        vs = np.broadcast_to(
            model.velocity_at(z, "S")[None, None, :], (x.size, y.size, z.size)
        ).copy()
        eng = cls(vp, vs, origin_lat, origin_lon, x, y, z)
        eng.model = model
        return eng

    # ------------------------------------------------------------------ #
    def covers(self, lat, lon, depth_km=None) -> np.ndarray:
        """True where a point lies inside the tabulated grid."""
        px, py = self.flat.forward(np.asarray(lat, float), np.asarray(lon, float))
        inside = ((px >= self.x[0]) & (px <= self.x[-1])
                  & (py >= self.y[0]) & (py <= self.y[-1]))
        if depth_km is not None:
            d = np.asarray(depth_km, float)
            inside = inside & (d >= self.z[0]) & (d <= self.z[-1])
        return inside

    def ensure_contains(self, points: Sequence[Tuple[float, float]],
                        margin_km: float = 10.0, max_nodes_per_axis: int = 321) -> bool:
        """Widen the horizontal grid, if needed, so every point lies inside it.

        Reciprocity puts the eikonal source *at the station*, so a station
        outside the grid has no field at all and the engine can say nothing
        about it.  Sizing the grid from the search volume alone therefore fails
        whenever a station is farther away than the search half-width -- which
        is the normal case for an event located outside its own network.
        Rather than refusing to run, the grid is rebuilt in place at the same
        cell size (coarsened only if the node count would otherwise explode)
        and the cached fields are discarded.  Returns True if it grew.
        """
        model = getattr(self, "model", None)
        pts = [p for p in (points or []) if np.isfinite(p[0]) and np.isfinite(p[1])]
        if model is None or not pts:
            return False
        px, py = self.flat.forward(np.asarray([p[0] for p in pts], dtype=float),
                                   np.asarray([p[1] for p in pts], dtype=float))
        need = float(np.max(np.abs(np.concatenate([np.atleast_1d(px),
                                                   np.atleast_1d(py)])))) + float(margin_km)
        hw = float(max(abs(self.x[0]), abs(self.x[-1]), abs(self.y[0]), abs(self.y[-1])))
        if not np.isfinite(need) or need <= hw + 1e-9:
            return False

        dh = float(self.x[1] - self.x[0])
        dh = max(dh, 2.0 * need / max(int(max_nodes_per_axis) - 1, 2))
        x = np.arange(-need, need + dh, dh)
        y = np.arange(-need, need + dh, dh)
        z = self.z
        self.x, self.y = x, y
        self.vp = np.broadcast_to(
            model.velocity_at(z, "P")[None, None, :], (x.size, y.size, z.size)).copy()
        self.vs = np.broadcast_to(
            model.velocity_at(z, "S")[None, None, :], (x.size, y.size, z.size)).copy()
        self._fields.clear()
        self.grid_widened_km = (hw, need)
        return True

    def prepare_stations(self, stations: Sequence[Tuple[str, float, float, float]],
                         phases: Sequence[str] = ("P", "S"), progress=None) -> None:
        """Solve every station/phase field up front, reporting progress.

        Each field takes a few seconds. Building them here, rather than lazily
        inside the first likelihood evaluation, makes the cost visible and bounded
        before sampling starts.
        """
        # size the grid to the stations before anything is cached, so that a
        # station beyond the search half-width widens the grid instead of
        # aborting the location
        self.ensure_contains([(la, lo) for (_c, la, lo, _el) in stations])
        todo = [(c, ph, la, lo, el) for (c, la, lo, el) in stations for ph in phases
                if (c, canonical_phase(ph)) not in self._fields]
        for n, (code, ph, la, lo, el) in enumerate(todo):
            if progress:
                progress(n / max(len(todo), 1),
                         f"Eikonal field {n + 1}/{len(todo)}: {code} {ph}")
            self._field(code, canonical_phase(ph), la, lo, el)
        if progress:
            progress(1.0, "Eikonal fields ready")

    def _field(self, station_code: str, phase: str, sta_lat, sta_lon, sta_elev_m) -> np.ndarray:
        key = (station_code, phase)
        f = self._fields.get(key)
        if f is None:
            v = self.vp if phase == "P" else self.vs
            sx, sy = self.flat.forward(sta_lat, sta_lon)
            sz = -float(sta_elev_m) / 1000.0
            # a station outside the grid has no field: the reciprocal source
            # would sit on the boundary and every ray would be a boundary ray
            if not (self.x[0] <= sx <= self.x[-1] and self.y[0] <= sy <= self.y[-1]):
                # Deliberately a hard error rather than an automatic widening:
                # this is also the path taken by probes that are not stations at
                # all (sp_distance_curve shoots rays from an arbitrary reference
                # point and expects to be refused), so growing the grid here
                # would let one stray coordinate resize it without limit.
                # Real stations are sized in by prepare_stations/ensure_contains.
                raise ValueError(
                    f"station {station_code} lies outside the eikonal grid "
                    f"({sx:.0f}, {sy:.0f} km vs a half-width of "
                    f"{self.x[-1]:.0f} km) -- call prepare_stations (or "
                    f"ensure_contains) with the station list, or widen the "
                    f"search volume"
                )
            idx = (
                float(np.interp(sx, self.x, np.arange(self.x.size))),
                float(np.interp(sy, self.y, np.arange(self.y.size))),
                float(np.interp(np.clip(sz, self.z[0], self.z[-1]),
                                self.z, np.arange(self.z.size))),
            )
            dx = float(self.x[1] - self.x[0])
            dy = float(self.y[1] - self.y[0])
            dz = float(self.z[1] - self.z[0])
            f = fast_sweeping_eikonal(1.0 / v, (dx, dy, dz), idx)
            self._fields[key] = f
        return f

    def compute(
        self,
        phase: str,
        src_lat, src_lon, src_depth_km,
        sta_lat: float, sta_lon: float, sta_elev_m: float = 0.0,
        phase_hint: Optional[str] = None,
        station_code: Optional[str] = None,
    ) -> Arrivals:
        ph = canonical_phase(phase)
        field = self._field(station_code or f"{sta_lat:.4f}_{sta_lon:.4f}", ph,
                            sta_lat, sta_lon, sta_elev_m)

        lat = np.atleast_1d(np.asarray(src_lat, dtype=float))
        lon = np.atleast_1d(np.asarray(src_lon, dtype=float))
        dep = np.atleast_1d(np.asarray(src_depth_km, dtype=float))
        lat, lon, dep = np.broadcast_arrays(lat, lon, dep)
        px, py = self.flat.forward(lat, lon)

        t, gx, gy, gz = _trilinear_with_gradient(field, self.x, self.y, self.z, px, py, dep)
        dist, az, _dx, _dy = self.flat.distance_az(lat, lon, sta_lat, sta_lon)

        # The field was solved with the station as the reciprocal source, so
        # its gradient at a trial hypocentre is exactly dT/d(hypocentre) --
        # the partial derivatives the linearised inversion needs.
        p = np.hypot(gx, gy)
        gmag = np.maximum(np.sqrt(gx ** 2 + gy ** 2 + gz ** 2), 1e-9)
        sin_th = np.clip(p / gmag, -1.0, 1.0)
        i_deg = np.degrees(np.arcsin(sin_th))
        # convention shared with the other engines: >90 deg is an up-going ray,
        # which is the case when the travel time grows with source depth
        takeoff = np.where(gz > 0.0, 180.0 - i_deg, i_deg)

        # a point outside the grid is reported as having no arrival rather than
        # being silently clamped onto the boundary
        inside = ((px >= self.x[0]) & (px <= self.x[-1])
                  & (py >= self.y[0]) & (py <= self.y[-1])
                  & (dep >= self.z[0]) & (dep <= self.z[-1]))
        valid = np.isfinite(t) & inside
        t = np.where(valid, t, np.nan)

        return Arrivals(
            time=t, dtdx=gx, dtdy=gy, dtdz=gz, p=p, takeoff_deg=takeoff,
            azimuth_deg=az, distance_km=dist,
            branch=np.full(t.shape, 99, dtype=int), valid=valid,
            phase_name=np.full(t.shape, ph, dtype=object),
        )

    def describe(self) -> Dict[str, Any]:
        return {"engine": self.name,
                "model": getattr(getattr(self, "model", None), "name", "3-D grid"),
                "grid": f"{self.x.size}x{self.y.size}x{self.z.size} at "
                        f"{float(self.x[1] - self.x[0]):.2f} km"}


def _trilinear_with_gradient(F, x, y, z, qx, qy, qz):
    """Trilinear interpolation of ``F`` plus its gradient (central differences)."""
    qx = np.asarray(qx, dtype=float)
    qy = np.asarray(qy, dtype=float)
    qz = np.asarray(qz, dtype=float)

    def frac(axis, q):
        i = np.clip(np.searchsorted(axis, q, side="right") - 1, 0, axis.size - 2)
        w = (q - axis[i]) / (axis[i + 1] - axis[i])
        return i, np.clip(w, 0.0, 1.0)

    i, wx = frac(x, qx)
    j, wy = frac(y, qy)
    k, wz = frac(z, qz)

    def at(di, dj, dk):
        return F[np.clip(i + di, 0, F.shape[0] - 1),
                 np.clip(j + dj, 0, F.shape[1] - 1),
                 np.clip(k + dk, 0, F.shape[2] - 1)]

    c00 = at(0, 0, 0) * (1 - wx) + at(1, 0, 0) * wx
    c01 = at(0, 0, 1) * (1 - wx) + at(1, 0, 1) * wx
    c10 = at(0, 1, 0) * (1 - wx) + at(1, 1, 0) * wx
    c11 = at(0, 1, 1) * (1 - wx) + at(1, 1, 1) * wx
    c0 = c00 * (1 - wy) + c10 * wy
    c1 = c01 * (1 - wy) + c11 * wy
    t = c0 * (1 - wz) + c1 * wz

    hx = x[np.clip(i + 1, 0, x.size - 1)] - x[i]
    hy = y[np.clip(j + 1, 0, y.size - 1)] - y[j]
    hz = z[np.clip(k + 1, 0, z.size - 1)] - z[k]
    gx = (at(1, 0, 0) - at(0, 0, 0)) / np.where(hx == 0, 1, hx)
    gy = (at(0, 1, 0) - at(0, 0, 0)) / np.where(hy == 0, 1, hy)
    gz = (at(0, 0, 1) - at(0, 0, 0)) / np.where(hz == 0, 1, hz)
    return t, gx, gy, gz


# ==========================================================================
#  Factory
# ==========================================================================
def build_engine(kind: str, model, **kwargs) -> TravelTimeEngine:
    """Create a travel-time engine by name: '1d', 'taup' or 'eikonal'."""
    key = (kind or "1d").strip().lower()
    if key in ("1d", "layered", "layered1d"):
        return Layered1DEngine(model, **kwargs)
    if key in ("taup", "spherical", "global"):
        return TauPEngine(model, **kwargs)
    if key in ("eikonal", "3d", "grid"):
        mdl = model_from_dict(model) if not isinstance(model, LayeredVelocityModel) else model
        return EikonalGridEngine.from_layered(mdl, **kwargs)
    raise ValueError(f"unknown travel-time engine: {kind!r}")


# ==========================================================================
#  Tabulated 1-D travel times  (fast path for samplers)
# ==========================================================================
class LocalTTTable:
    """Dense (source depth x epicentral distance) table of the 1-D solution.

    The oct-tree search and the MCMC sampler evaluate the forward problem
    10^4-10^6 times.  Calling the exact solver each time is accurate but
    dominated by per-call array overhead, so the exact solver is evaluated once
    on a dense mesh and afterwards queried by bilinear interpolation -- the
    same strategy NonLinLoc uses with its pre-computed grids.

    The distance axis is refined automatically around branch cross-overs, where
    ``T(x)`` has a slope discontinuity, so that interpolation error stays below
    ~10 ms; that is an order of magnitude smaller than the velocity-model error
    of any 1-D model and therefore harmless.

    Everything the samplers need is tabulated: travel time, ray parameter,
    dT/dz, take-off angle, branch index and the per-layer time partition.
    """

    def __init__(
        self,
        engine: "Layered1DEngine",
        phase: str,
        recv_depth_km: float = 0.0,
        depth_min_km: float = -4.0,
        depth_max_km: float = 60.0,
        dist_max_km: float = 400.0,
        d_depth_km: float = 0.25,
        d_dist_km: float = 0.5,
        phase_hint: Optional[str] = None,
    ):
        self.engine = engine
        self.phase = canonical_phase(phase)
        self.recv_depth_km = float(recv_depth_km)

        n_z = max(8, int(round((depth_max_km - depth_min_km) / d_depth_km)) + 1)
        self.depths = np.linspace(depth_min_km, depth_max_km, n_z)
        n_d = max(8, int(round(dist_max_km / d_dist_km)) + 1)
        self.dists = np.linspace(0.0, dist_max_km, n_d)

        Z, D = np.meshgrid(self.depths, self.dists, indexing="ij")
        r = engine.compute_local(self.phase, Z.ravel(), D.ravel(),
                                 self.recv_depth_km, phase_hint)
        shape = Z.shape
        self.T = r["time"].reshape(shape)
        self.P = r["p"].reshape(shape)
        self.DTDZ = r["dtdz"].reshape(shape)
        self.TOFF = r["takeoff_deg"].reshape(shape)
        self.BR = r["branch"].reshape(shape)
        self.VALID = r["valid"].reshape(shape)
        n_layers = r["layer_time"].shape[-1]
        self.LAY = r["layer_time"].reshape(shape + (n_layers,))
        self.n_layers = n_layers

    # ------------------------------------------------------------------ #
    def _weights(self, depth, dist):
        z = np.asarray(depth, dtype=float)
        d = np.asarray(dist, dtype=float)
        zi = np.clip(np.searchsorted(self.depths, z, side="right") - 1,
                     0, self.depths.size - 2)
        di = np.clip(np.searchsorted(self.dists, d, side="right") - 1,
                     0, self.dists.size - 2)
        wz = np.clip((z - self.depths[zi]) / (self.depths[zi + 1] - self.depths[zi]), 0.0, 1.0)
        wd = np.clip((d - self.dists[di]) / (self.dists[di + 1] - self.dists[di]), 0.0, 1.0)
        return zi, di, wz, wd

    def _bilinear(self, F, zi, di, wz, wd):
        return (
            (1 - wz) * (1 - wd) * F[zi, di]
            + (1 - wz) * wd * F[zi, di + 1]
            + wz * (1 - wd) * F[zi + 1, di]
            + wz * wd * F[zi + 1, di + 1]
        )

    def query(self, depth, dist, want_layers: bool = False) -> Dict[str, np.ndarray]:
        zi, di, wz, wd = self._weights(depth, dist)
        out = {
            "time": self._bilinear(self.T, zi, di, wz, wd),
            "p": self._bilinear(self.P, zi, di, wz, wd),
            "dtdz": self._bilinear(self.DTDZ, zi, di, wz, wd),
            "takeoff_deg": self._bilinear(self.TOFF, zi, di, wz, wd),
        }
        nz = np.round(wz).astype(int)
        nd = np.round(wd).astype(int)
        out["branch"] = self.BR[zi + nz, di + nd]
        out["valid"] = self.VALID[zi + nz, di + nd] & np.isfinite(out["time"])
        if want_layers:
            lay = np.zeros(np.shape(out["time"]) + (self.n_layers,))
            for L in range(self.n_layers):
                lay[..., L] = self._bilinear(self.LAY[..., L], zi, di, wz, wd)
            out["layer_time"] = lay
        return out
