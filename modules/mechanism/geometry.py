"""
================================================================================
 geometry.py  --  Source-to-station ray geometry for mechanism work
================================================================================

The bridge between the location module and the two mechanism modules.  Given a
hypocentre, a station list and one of the travel-time engines already in the
application (:class:`~modules.location.traveltime.Layered1DEngine`,
:class:`~modules.location.traveltime.TauPEngine` or the 3-D eikonal grid), this
file produces, per station and phase:

  * take-off angle and azimuth at the source,
  * ray parameter, and the angle of incidence *at the station*,
  * the elastic properties at the source and under the station,
  * the exact 1-D geometrical-spreading distance of the ray tube,
  * the free-surface response for that incidence.

Everything a polarity, an amplitude ratio or a ray-theoretical synthetic needs.

Take-off angles are the weakest link in first-motion focal mechanisms: a 10 deg
error in take-off moves a station across a nodal plane and flips the sign the
inversion is trying to fit.  Hardebeck & Shearer (2002) made the standard
response to this explicit -- do not compute one set of take-off angles, compute
an *ensemble* over plausible velocity models and plausible hypocentres, and
carry the spread through the inversion.  :func:`takeoff_ensemble` builds that
ensemble here: the hypocentre is drawn from the posterior covariance the
locator already reports, and the velocity model from user-supplied
multiplicative perturbations.

References
----------
Hardebeck, J.L. & Shearer, P.M. (2002). A new method for determining first-
    motion focal mechanisms. *BSSA* 92, 2264-2276.
Aki, K. & Richards, P.G. (2002). *Quantitative Seismology*, 2nd ed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .radiation import FreeSurface, free_surface_psv, incidence_from_takeoff

__all__ = [
    "RayGeometry", "GeometrySet",
    "compute_ray_geometry", "takeoff_ensemble", "perturbed_models",
    "sample_hypocentres",
]

_EPS = 1.0e-12


# ==========================================================================
@dataclass
class RayGeometry:
    """Everything known about one source-station-phase ray."""

    station: str
    phase: str                      # 'P' or 'S'
    branch: str = ""                # 'Pg', 'Pn', 'PmP', ...
    valid: bool = True

    distance_km: float = float("nan")
    hypocentral_km: float = float("nan")
    azimuth_deg: float = float("nan")          # source -> receiver
    back_azimuth_deg: float = float("nan")     # receiver -> source
    takeoff_deg: float = float("nan")          # from the downward vertical
    incidence_deg: float = float("nan")        # at the station, from vertical
    ray_parameter_skm: float = float("nan")
    travel_time_s: float = float("nan")

    vp_source_kms: float = float("nan")
    vs_source_kms: float = float("nan")
    rho_source_gcm3: float = float("nan")
    vp_station_kms: float = float("nan")
    vs_station_kms: float = float("nan")
    rho_station_gcm3: float = float("nan")

    spreading_km: float = float("nan")
    spreading_mode: str = ""

    #: True when the arrival is a head wave (Pn, Sn) or another non-direct
    #: branch.  Its polarity is still governed by the radiation coefficient at
    #: the take-off angle and is safe to use, but its *amplitude* is not: a head
    #: wave is not a geometrical ray, its amplitude falls off far faster than
    #: 1/r and is frequency dependent (Cerveny & Ravindra 1971; Aki & Richards
    #: section 6.3), and the ray-tube formula degenerates because dp/dX = 0
    #: along the refracted branch.  :attr:`amplitude_reliable` is therefore
    #: False and the amplitude-ratio inversion excludes such arrivals unless
    #: the analyst overrides it.
    head_wave: bool = False
    amplitude_reliable: bool = True
    amplitude_note: str = ""

    free_surface: Optional[FreeSurface] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "free_surface"}
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = float(v)
        d["free_surface"] = self.free_surface.to_dict() if self.free_surface else None
        return d


@dataclass
class GeometrySet:
    """Ray geometry for a whole event, indexed by ``(station, phase)``."""

    rays: Dict[Tuple[str, str], RayGeometry] = field(default_factory=dict)
    origin_latitude: float = float("nan")
    origin_longitude: float = float("nan")
    origin_depth_km: float = float("nan")
    engine: str = ""
    velocity_model: str = ""
    warnings: List[str] = field(default_factory=list)

    def get(self, station: str, phase: str) -> Optional[RayGeometry]:
        return self.rays.get((str(station), _canon(phase)))

    def stations(self) -> List[str]:
        return sorted({k[0] for k in self.rays})

    def azimuths(self, phase: str = "P") -> List[float]:
        ph = _canon(phase)
        return [r.azimuth_deg for (s, p), r in self.rays.items()
                if p == ph and r.valid and np.isfinite(r.azimuth_deg)]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin": {"latitude": self.origin_latitude,
                       "longitude": self.origin_longitude,
                       "depth_km": self.origin_depth_km},
            "engine": self.engine,
            "velocity_model": self.velocity_model,
            "rays": {f"{k[0]}|{k[1]}": v.to_dict() for k, v in self.rays.items()},
            "warnings": list(self.warnings),
        }


def _canon(phase: str) -> str:
    return "S" if str(phase).strip().upper().startswith("S") else "P"


# ==========================================================================
def compute_ray_geometry(origin, stations, engine, model=None,
                         phases: Sequence[str] = ("P", "S"),
                         spreading_mode: str = "ray",
                         station_filter: Optional[Iterable[str]] = None,
                         ) -> GeometrySet:
    """Ray geometry for every requested station and phase.

    Parameters
    ----------
    origin
        Anything with ``latitude``, ``longitude`` and ``depth_km`` -- an
        :class:`~modules.location.datamodel.Origin`, or a simple namespace.
    stations
        Mapping of code -> :class:`~modules.location.datamodel.Station`, or an
        iterable of stations.
    engine
        A :class:`~modules.location.traveltime.TravelTimeEngine`.
    model
        The :class:`~modules.location.velocity.LayeredVelocityModel`.  Optional
        only when the engine carries one; the elastic properties at the source
        and under the station come from it.
    spreading_mode
        ``'ray'`` for the exact 1-D ray-tube spreading, ``'hypocentral'`` for
        the ``1/r`` approximation.  The exact form matters at regional distance
        where the first arrival is a head wave: its amplitude does not fall off
        like ``1/r`` at all.

    Notes
    -----
    The free-surface response is evaluated with the velocities **under the
    station**, not at the source, and with the ray parameter of that phase --
    which is the correct half-space approximation for a receiver in a layered
    medium as long as the topmost layer is thick compared with the wavelength.
    Where it is not, the layer is a site effect and belongs in the response
    correction, not here; the module says so rather than pretending otherwise.
    """
    if model is None:
        model = getattr(engine, "model", None)
        if callable(model):
            model = model()

    if isinstance(stations, dict):
        station_list = list(stations.values())
    else:
        station_list = list(stations)
    if station_filter is not None:
        keep = {str(s).upper() for s in station_filter}
        station_list = [s for s in station_list
                        if str(getattr(s, "code", "")).upper() in keep]

    out = GeometrySet(
        origin_latitude=float(origin.latitude),
        origin_longitude=float(origin.longitude),
        origin_depth_km=float(origin.depth_km),
        engine=str(getattr(engine, "name", type(engine).__name__)),
        velocity_model=str(getattr(model, "name", "")),
    )

    # Elastic properties at the hypocentre, from the model the location used.
    if model is not None:
        vp_s = float(np.atleast_1d(model.velocity_at(origin.depth_km, "P"))[0])
        vs_s = float(np.atleast_1d(model.velocity_at(origin.depth_km, "S"))[0])
        rho_s = float(np.atleast_1d(model.density_at(origin.depth_km))[0])
    else:
        vp_s = vs_s = rho_s = float("nan")
        out.warnings.append(
            "no velocity model supplied: source-side elastic properties are "
            "unknown, so absolute amplitudes cannot be predicted")

    try:
        from modules.location.magnitude import geometrical_spreading
    except Exception:                                      # pragma: no cover
        geometrical_spreading = None

    for sta in station_list:
        if not getattr(sta, "has_coordinates", lambda: True)():
            out.warnings.append(f"{getattr(sta, 'code', '?')}: no coordinates")
            continue
        code = str(sta.code)
        sta_depth_km = -float(sta.elevation_m) / 1000.0
        if model is not None:
            vp_r = float(np.atleast_1d(model.velocity_at(max(sta_depth_km, model.top_km[0]), "P"))[0])
            vs_r = float(np.atleast_1d(model.velocity_at(max(sta_depth_km, model.top_km[0]), "S"))[0])
            rho_r = float(np.atleast_1d(model.density_at(max(sta_depth_km, model.top_km[0])))[0])
        else:
            vp_r = vs_r = rho_r = float("nan")

        for ph in phases:
            p = _canon(ph)
            try:
                arr = engine.compute(p, origin.latitude, origin.longitude,
                                     origin.depth_km, sta.latitude, sta.longitude,
                                     sta.elevation_m)
                sc = arr.as_scalar()
            except Exception as exc:
                out.warnings.append(f"{code} {p}: travel-time engine failed ({exc})")
                out.rays[(code, p)] = RayGeometry(station=code, phase=p, valid=False)
                continue

            if not sc.get("valid", False) or not np.isfinite(sc.get("time", np.nan)):
                out.rays[(code, p)] = RayGeometry(station=code, phase=p, valid=False)
                continue

            dist = float(sc["distance_km"])
            az = float(sc["azimuth_deg"])
            takeoff = float(sc["takeoff_deg"])
            ray_p = abs(float(sc["p"]))

            # Angle of incidence at the receiver from Snell's law with the
            # velocity under the station: sin(i) = p * c.  This is the angle
            # the free-surface response needs, and it is *not* 180 - takeoff
            # unless the medium is homogeneous.
            c_recv = vp_r if p == "P" else vs_r
            if np.isfinite(c_recv) and c_recv > 0:
                inc = math.degrees(math.asin(min(1.0, max(0.0, ray_p * c_recv))))
            else:
                inc = incidence_from_takeoff(takeoff)

            spread = float("nan")
            mode = ""
            if geometrical_spreading is not None:
                try:
                    g = geometrical_spreading(engine, p, origin.latitude,
                                              origin.longitude, origin.depth_km,
                                              sta.latitude, sta.longitude,
                                              sta.elevation_m, mode=spreading_mode)
                    spread = float(g.get("spreading_km", np.nan))
                    mode = str(g.get("mode", spreading_mode))
                except Exception as exc:                   # pragma: no cover
                    out.warnings.append(f"{code} {p}: spreading failed ({exc})")
            if not np.isfinite(spread):
                spread = math.hypot(dist, float(origin.depth_km) + float(sta.elevation_m) / 1000.0)
                mode = "hypocentral"

            branch_name = str(sc.get("phase_name", "") or "")
            branch_code = int(sc.get("branch", 0) or 0)
            is_head = (branch_code > 0 and branch_code != 99) or \
                bool(branch_name) and branch_name[1:2].lower() == "n"
            amp_ok = not is_head
            note = ""
            if is_head:
                note = ("head wave: amplitude is frequency dependent and decays "
                        "faster than 1/r, so it is excluded from amplitude "
                        "ratios; the polarity remains usable")
            elif mode.startswith("hypocentral") and spreading_mode == "ray":
                note = ("the exact ray-tube spreading degenerated here; the "
                        "hypocentral approximation was used instead")

            fs = None
            if np.isfinite(vp_r) and np.isfinite(vs_r) and vp_r > 0 and vs_r > 0:
                try:
                    fs = free_surface_psv(ray_p, vp_r, vs_r, rho_r if np.isfinite(rho_r) else 2.7)
                except Exception:                          # pragma: no cover
                    fs = None

            out.rays[(code, p)] = RayGeometry(
                station=code, phase=p,
                branch=branch_name,
                valid=True,
                distance_km=dist,
                hypocentral_km=math.hypot(
                    dist, float(origin.depth_km) + float(sta.elevation_m) / 1000.0),
                azimuth_deg=az,
                back_azimuth_deg=(az + 180.0) % 360.0,
                takeoff_deg=takeoff,
                incidence_deg=inc,
                ray_parameter_skm=ray_p,
                travel_time_s=float(sc["time"]),
                vp_source_kms=vp_s, vs_source_kms=vs_s, rho_source_gcm3=rho_s,
                vp_station_kms=vp_r, vs_station_kms=vs_r, rho_station_gcm3=rho_r,
                spreading_km=spread, spreading_mode=mode,
                head_wave=bool(is_head), amplitude_reliable=bool(amp_ok),
                amplitude_note=note,
                free_surface=fs,
            )

    return out


# ==========================================================================
#  Ensembles -- take-off angle uncertainty
# ==========================================================================
def perturbed_models(model, n: int, vp_sigma: float = 0.05,
                     vpvs_sigma: float = 0.02, interface_sigma_km: float = 1.5,
                     rng: Optional[np.random.Generator] = None,
                     correlated: bool = True) -> List[Any]:
    """A family of velocity models spanning the analyst's uncertainty.

    ``vp_sigma`` is the fractional standard deviation of the layer P velocities
    and ``vpvs_sigma`` that of the Vp/Vs ratio; ``interface_sigma_km`` moves the
    interfaces.  With ``correlated=True`` (the default) one common factor is
    drawn per model and a smaller independent factor per layer, which is a
    better description of how a 1-D model is actually wrong -- it is usually
    too fast or too slow as a whole -- than treating every layer as independent.

    The first model returned is always the unperturbed one, so an ensemble of
    size 1 reduces to the deterministic calculation.
    """
    rng = rng or np.random.default_rng(12345)
    out = [model]
    nl = int(model.n_layers)
    for _ in range(max(0, int(n) - 1)):
        if correlated:
            common = rng.normal(0.0, vp_sigma * 0.75)
            per = rng.normal(0.0, vp_sigma * 0.5, nl)
            fvp = 1.0 + common + per
        else:
            fvp = 1.0 + rng.normal(0.0, vp_sigma, nl)
        fvp = np.clip(fvp, 0.75, 1.30)
        fratio = np.clip(1.0 + rng.normal(0.0, vpvs_sigma, nl), 0.9, 1.1)
        # vs factor = vp factor / (vp/vs factor), so that perturbing Vp alone
        # leaves Vp/Vs untouched -- the physically meaningful separation.
        fvs = fvp / fratio
        shifts = rng.normal(0.0, interface_sigma_km, max(nl - 1, 0))
        out.append(model.scaled(vp_factors=fvp, vs_factors=fvs,
                                interface_shifts_km=shifts if nl > 1 else None))
    return out


def sample_hypocentres(origin, n: int, rng: Optional[np.random.Generator] = None,
                       inflate: float = 1.0) -> List[Tuple[float, float, float]]:
    """Draw hypocentres from the location posterior.

    Uses ``Origin.covariance_xyz`` (km^2, in east/north/down) when the locator
    supplied one, falling back to the reported ERH/ERZ and finally to a
    1 km / 2 km default.  The first sample is always the reported hypocentre.
    """
    rng = rng or np.random.default_rng(987654321)
    lat0, lon0, dep0 = float(origin.latitude), float(origin.longitude), float(origin.depth_km)
    out = [(lat0, lon0, dep0)]
    if int(n) <= 1:
        return out

    cov = getattr(origin, "covariance_xyz", None)
    if cov is not None:
        C = np.asarray(cov, dtype=float)
        if C.shape != (3, 3) or not np.all(np.isfinite(C)):
            C = None
    else:
        C = None
    if C is None:
        erh = float(getattr(origin, "erh_km", np.nan))
        erz = float(getattr(origin, "erz_km", np.nan))
        erh = erh if np.isfinite(erh) and erh > 0 else 1.0
        erz = erz if np.isfinite(erz) and erz > 0 else 2.0
        C = np.diag([erh ** 2 / 2.0, erh ** 2 / 2.0, erz ** 2])

    C = C * float(inflate) ** 2
    # Nearest positive-definite: symmetrise and clip the eigenvalues.
    C = 0.5 * (C + C.T)
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 1e-6, None)
    L = V @ np.diag(np.sqrt(w))

    km_per_deg_lat = 111.19492664455873
    km_per_deg_lon = km_per_deg_lat * math.cos(math.radians(lat0))
    for _ in range(int(n) - 1):
        d = L @ rng.normal(size=3)              # (east, north, down) km
        lat = lat0 + d[1] / km_per_deg_lat
        lon = lon0 + d[0] / max(km_per_deg_lon, 1e-6)
        dep = dep0 + d[2]
        out.append((lat, lon, dep))
    return out


def takeoff_ensemble(origin, stations, model, n_models: int = 20,
                     engine_factory=None, phases: Sequence[str] = ("P", "S"),
                     vp_sigma: float = 0.05, vpvs_sigma: float = 0.02,
                     interface_sigma_km: float = 1.5,
                     hypocentre_inflate: float = 1.0,
                     spreading_mode: str = "ray",
                     seed: int = 20260920) -> List[GeometrySet]:
    """An ensemble of ray geometries spanning velocity and location uncertainty.

    This is the HASH (Hardebeck & Shearer 2002) construction: instead of one
    set of take-off angles, ``n_models`` sets are computed from perturbed
    velocity models and hypocentres drawn from the location posterior.  The
    focal-mechanism search then runs once per realisation and the spread of the
    resulting mechanisms *is* the uncertainty -- no linearisation, no assumed
    Gaussian on strike, dip and rake.

    ``engine_factory(model)`` builds the travel-time engine for a model; the
    default is the exact layered ray-theory engine, which is the right choice
    because it is the only one that returns a genuine take-off angle
    analytically and is fast enough to run 20 times.
    """
    rng = np.random.default_rng(seed)
    if engine_factory is None:
        from modules.location.traveltime import Layered1DEngine

        def engine_factory(m):
            return Layered1DEngine(m, depth_min_km=-5.0,
                                   depth_max_km=max(80.0, m.max_useful_depth_km()))

    models = perturbed_models(model, n_models, vp_sigma=vp_sigma,
                              vpvs_sigma=vpvs_sigma,
                              interface_sigma_km=interface_sigma_km, rng=rng)
    hypos = sample_hypocentres(origin, n_models, rng=rng, inflate=hypocentre_inflate)

    out: List[GeometrySet] = []
    for k, m in enumerate(models):
        lat, lon, dep = hypos[min(k, len(hypos) - 1)]
        o = _SimpleOrigin(lat, lon, max(dep, float(m.top_km[0]) + 0.01))
        try:
            eng = engine_factory(m)
        except Exception:                                  # pragma: no cover
            continue
        out.append(compute_ray_geometry(o, stations, eng, m, phases=phases,
                                        spreading_mode=spreading_mode))
    return out


@dataclass
class _SimpleOrigin:
    latitude: float
    longitude: float
    depth_km: float
