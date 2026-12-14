"""
================================================================================
 radiation.py  --  Far-field radiation patterns and free-surface response
================================================================================

What a source of given moment tensor sends along a given ray, and what a
seismometer sitting on the free surface actually records when that ray arrives.
Both the Focal Mechanism module (polarities, S/P amplitude ratios) and the
Moment Tensor module (ray-theoretical synthetics and the DC grid search) use
this file, so the two cannot disagree about a sign.

Ray geometry
------------
The ray leaving the source is described by the two angles the travel-time
engines already produce (``Arrivals.takeoff_deg``, ``Arrivals.azimuth_deg``):

    takeoff  i    measured from the **downward** vertical, 0..180 deg
                  (i < 90 the ray leaves downward, i > 90 upward)
    azimuth  phi  source -> receiver, clockwise from North

so the unit vector along the ray at the source, in NED, is

    gamma = (sin i cos phi,  sin i sin phi,  cos i)

The two transverse directions are

    SV  =  d gamma / d i  = ( cos i cos phi,  cos i sin phi, -sin i)
    SH  =                   (-sin phi,        cos phi,        0    )

which makes ``(gamma, SV, SH)`` a right-handed orthonormal triad.  The same
triad is used at the receiver end with ``i`` replaced by ``180 - i_incidence``,
so radial/transverse data rotated by the usual ObsPy ``->ZRT`` convention lines
up with these definitions: SH is positive in the direction of increasing
azimuth (i.e. the usual transverse component), and SV is positive *up-dip along
the ray*, which for an upgoing ray at a surface station is close to "up and
back towards the source".

Far-field amplitudes
--------------------
For a moment tensor ``M`` (Aki & Richards eq. 4.96),

    F^P   = gamma . M . gamma                       (scalar, along gamma)
    F^S   = M . gamma - (gamma . M . gamma) gamma   (vector, perpendicular)
    F^SV  = F^S . SV,      F^SH = F^S . SH

and the far-field displacement is

    u^P  = F^P  / (4 pi rho alpha^3 L) * Mdot(t - T)
    u^S  = F^S  / (4 pi rho beta^3  L) * Mdot(t - T)

with ``rho``, ``alpha``, ``beta`` taken **at the source** and ``L`` the
geometrical-spreading distance of the ray tube (``modules.location.magnitude.
geometrical_spreading`` computes the exact 1-D value; the hypocentral distance
is the homogeneous-medium limit of it).

Free surface
------------
A seismometer on the free surface records the incident wave plus everything the
surface reflects, which for P-SV is a strong, incidence-angle-dependent
distortion and for SH is a clean factor of two.  ``free_surface_psv`` solves the
boundary-value problem directly -- it builds the three plane waves (incident,
reflected P, reflected SV), writes the traction on the surface from the elastic
constitutive relation and solves the 2x2 system that makes it vanish -- rather
than transcribing published coefficients.  ``test_radiation.py`` then checks
that the traction really is zero, that normal incidence doubles the motion, and
that the resulting reflection coefficients satisfy energy conservation away
from the post-critical range.

References
----------
Aki, K. & Richards, P.G. (2002). *Quantitative Seismology*, 2nd ed.,
    eqs. (4.84)-(4.86), (4.96), and section 5.2.
Kennett, B.L.N. (1983). *Seismic Wave Propagation in Stratified Media*.
Hardebeck, J.L. & Shearer, P.M. (2003). Using S/P amplitude ratios to constrain
    the focal mechanisms of small earthquakes. *BSSA* 93, 2434-2444.
Kisslinger, C. (1980). Evaluation of S to P amplitude ratios for determining
    focal mechanisms from regional network observations. *BSSA* 70, 999-1014.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .tensor import RAD, DEG, mt_from_sdr

__all__ = [
    "ray_triad", "radiation_mt", "radiation_dc_explicit",
    "radiation_amplitudes", "free_surface_psv", "free_surface_sh",
    "FreeSurface", "plane_wave_traction", "incidence_from_takeoff",
]

_EPS = 1.0e-12


# ==========================================================================
#  Ray geometry
# ==========================================================================
def ray_triad(takeoff_deg, azimuth_deg):
    """Return ``(gamma, sv, sh)`` unit vectors in NED for one or many rays.

    Scalars in, ``(3,)`` arrays out; arrays in, ``(n, 3)`` arrays out.
    """
    i = np.asarray(takeoff_deg, dtype=float) * RAD
    a = np.asarray(azimuth_deg, dtype=float) * RAD
    si, ci = np.sin(i), np.cos(i)
    sa, ca = np.sin(a), np.cos(a)
    gamma = np.stack([si * ca, si * sa, ci], axis=-1)
    sv = np.stack([ci * ca, ci * sa, -si], axis=-1)
    sh = np.stack([-sa, ca, np.zeros_like(sa)], axis=-1)
    return gamma, sv, sh


def incidence_from_takeoff(takeoff_deg: float) -> float:
    """Angle of incidence at the receiver, 0..90 deg from the vertical.

    An upgoing ray has a take-off angle greater than 90 deg; the angle it makes
    with the vertical when it arrives is ``180 - takeoff``.  A ray that is still
    going downwards at the source (``takeoff < 90``, a head wave or a ray that
    turns) arrives from below as well, so the same formula applies once the
    travel-time engine has reported the take-off of the *arriving* branch --
    which is why the ray angle used for the free-surface correction is the one
    evaluated with the local velocity at the station, not at the source.
    """
    t = float(takeoff_deg) % 360.0
    if t > 180.0:
        t = 360.0 - t
    return 180.0 - t if t > 90.0 else t


# ==========================================================================
#  Radiation patterns
# ==========================================================================
def radiation_mt(M: np.ndarray, takeoff_deg, azimuth_deg
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Far-field P, SV and SH radiation coefficients of a moment tensor.

    Aki & Richards eq. (4.96).  ``M`` is a 3x3 tensor in NED; the coefficients
    are dimensionless if ``M`` is normalised, and carry the units of ``M``
    otherwise.  Works for a general (non double-couple) tensor, which is what
    the moment-tensor module needs.
    """
    M = np.asarray(M, dtype=float)
    gamma, sv, sh = ray_triad(takeoff_deg, azimuth_deg)
    Mg = gamma @ M.T                      # (..., 3)
    fp = np.einsum("...i,...i->...", gamma, Mg)
    fs = Mg - fp[..., None] * gamma
    fsv = np.einsum("...i,...i->...", fs, sv)
    fsh = np.einsum("...i,...i->...", fs, sh)
    return fp, fsv, fsh


def radiation_dc_explicit(strike: float, dip: float, rake: float,
                          takeoff_deg, azimuth_deg
                          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The classical double-couple radiation patterns, Aki & Richards (4.84)-(4.86).

    Written out in terms of the fault angles and the station azimuth measured
    *from the strike*.  This duplicates :func:`radiation_mt` for the special
    case of a double couple on purpose: the two derivations are completely
    independent, so agreeing to machine precision is a real check of the sign
    conventions in :mod:`modules.mechanism.tensor`.
    """
    d = float(dip) * RAD
    l = float(rake) * RAD
    i = np.asarray(takeoff_deg, dtype=float) * RAD
    phi = (np.asarray(azimuth_deg, dtype=float) - float(strike)) * RAD

    sd, cd = math.sin(d), math.cos(d)
    s2d, c2d = math.sin(2 * d), math.cos(2 * d)
    sl, cl = math.sin(l), math.cos(l)
    si, ci = np.sin(i), np.cos(i)
    s2i, c2i = np.sin(2 * i), np.cos(2 * i)
    sp, cp = np.sin(phi), np.cos(phi)
    s2p, c2p = np.sin(2 * phi), np.cos(2 * phi)

    fp = (cl * sd * si * si * s2p
          - cl * cd * s2i * cp
          + sl * s2d * (ci * ci - si * si * sp * sp)
          + sl * c2d * s2i * sp)

    fsv = (sl * c2d * c2i * sp
           - cl * cd * c2i * cp
           + 0.5 * cl * sd * s2i * s2p
           - 0.5 * sl * s2d * s2i * (1.0 + sp * sp))

    fsh = (cl * cd * ci * sp
           + cl * sd * si * c2p
           + sl * c2d * ci * cp
           - 0.5 * sl * s2d * si * s2p)

    return fp, fsv, fsh


@dataclass
class RadiationResult:
    """Everything the amplitude codes need for one ray."""

    fp: float
    fsv: float
    fsh: float
    #: far-field displacement amplitude factors, m per (N m / s) of moment rate
    up: float = float("nan")
    usv: float = float("nan")
    ush: float = float("nan")
    free_surface: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {k: (float(v) if isinstance(v, (int, float)) else v)
             for k, v in self.__dict__.items() if k != "free_surface"}
        d["free_surface"] = dict(self.free_surface or {})
        return d


def radiation_amplitudes(M: np.ndarray, takeoff_deg: float, azimuth_deg: float,
                         vp_src_kms: float, vs_src_kms: float,
                         rho_src_gcm3: float,
                         spreading_p_km: float, spreading_s_km: float,
                         q_p: Optional[float] = None, q_s: Optional[float] = None,
                         travel_time_p_s: Optional[float] = None,
                         travel_time_s_s: Optional[float] = None,
                         frequency_hz: Optional[float] = None,
                         ) -> RadiationResult:
    r"""Predicted far-field displacement amplitudes for one station.

    The far-field body-wave displacement of a point source is

        u^c(t) = F^c / (4 pi rho c^3 L) * dM/dt(t - T)

    (Aki & Richards eq. 4.29 in the far-field limit), with ``c`` the wave speed
    at the source, ``L`` the geometrical-spreading distance and ``F^c`` the
    radiation coefficient.  This function returns everything except the moment
    rate, so that a ratio such as S/P is independent of the source time
    function -- which is exactly why amplitude *ratios*, not amplitudes, are
    what a focal-mechanism inversion can trust.

    Units: ``rho`` in g/cm^3 and velocities in km/s are converted internally, so
    the returned factors multiply a moment rate in N m/s to give metres.

    Attenuation is applied as ``exp(-pi f T / Q)`` when a ``Q`` and a frequency
    are supplied; leaving them out returns the elastic amplitudes.
    """
    fp, fsv, fsh = (float(x) for x in radiation_mt(M, takeoff_deg, azimuth_deg))

    rho = float(rho_src_gcm3) * 1000.0          # kg/m^3
    a = float(vp_src_kms) * 1000.0              # m/s
    b = float(vs_src_kms) * 1000.0
    Lp = max(float(spreading_p_km), 1e-6) * 1000.0
    Ls = max(float(spreading_s_km), 1e-6) * 1000.0

    kp = 1.0 / (4.0 * math.pi * rho * a ** 3 * Lp)
    ks = 1.0 / (4.0 * math.pi * rho * b ** 3 * Ls)

    if q_p and frequency_hz and travel_time_p_s:
        kp *= math.exp(-math.pi * float(frequency_hz) * float(travel_time_p_s) / float(q_p))
    if q_s and frequency_hz and travel_time_s_s:
        ks *= math.exp(-math.pi * float(frequency_hz) * float(travel_time_s_s) / float(q_s))

    return RadiationResult(fp=fp, fsv=fsv, fsh=fsh,
                           up=kp * fp, usv=ks * fsv, ush=ks * fsh)


# ==========================================================================
#  Free surface
# ==========================================================================
def _psv_wave(kind: str, p: float, eta: float, downgoing: bool
              ) -> Tuple[np.ndarray, np.ndarray]:
    """Slowness vector and unit displacement polarisation of one plane wave.

    Coordinates are ``(radial, transverse, down)``; the wave has horizontal
    slowness ``p`` in the radial direction and vertical slowness ``+-eta``.
    ``kind`` is ``'P'`` or ``'SV'``.  For P the polarisation is along the
    propagation direction; for SV it is the propagation direction rotated by
    +90 deg about the transverse axis, which is the same sense as the ``SV``
    leg of :func:`ray_triad`.
    """
    sz = eta if downgoing else -eta
    s = np.array([p, 0.0, sz], dtype=float)
    if kind == "P":
        d = s / np.linalg.norm(s)
    else:
        d = np.array([sz, 0.0, -p], dtype=float)
        d /= np.linalg.norm(d)
        if not downgoing:
            # keep the (gamma, SV) handedness the same for both directions
            d = -d
    return s, d


def plane_wave_traction(s: np.ndarray, d: np.ndarray,
                        rho: float, alpha: float, beta: float) -> np.ndarray:
    """Traction on a horizontal plane produced by one plane wave, up to -i*omega*A.

    For ``u = A d exp[i omega (t - s.x)]`` the strain is
    ``eps_ij = -(i omega/2) A (d_i s_j + d_j s_i)`` and the stress follows from
    ``sigma = lambda tr(eps) I + 2 mu eps``.  The traction on the surface
    ``z = const`` is ``t_i = sigma_i3``.  The common factor ``-i omega A`` is
    dropped because the boundary condition is homogeneous.
    """
    mu = rho * beta ** 2
    lam = rho * alpha ** 2 - 2.0 * mu
    dds = float(np.dot(d, s))
    t = np.empty(3, dtype=float)
    for i in range(3):
        t[i] = mu * (d[i] * s[2] + d[2] * s[i])
        if i == 2:
            t[i] += lam * dds
    return t


@dataclass
class FreeSurface:
    """Free-surface response for one horizontal slowness.

    ``*_radial`` and ``*_vertical`` are the surface displacement components
    produced by an incident wave of unit displacement amplitude.  Radial is
    positive in the direction of horizontal propagation (away from the source);
    vertical is positive **up**.  ``sh`` is always 2.
    """

    p_skm: float
    incidence_p_deg: float
    incidence_s_deg: float
    p_radial: float
    p_vertical: float
    sv_radial: float
    sv_vertical: float
    sh: float = 2.0
    post_critical: bool = False
    reflection_pp: float = float("nan")
    reflection_ps: float = float("nan")

    def to_dict(self) -> Dict[str, float]:
        return {k: (bool(v) if isinstance(v, bool) else float(v))
                for k, v in self.__dict__.items()}


def free_surface_psv(p_skm: float, vp_kms: float, vs_kms: float,
                     rho_gcm3: float = 2.7) -> FreeSurface:
    """Exact free-surface response of a half-space for P-SV, by construction.

    The incident wave, the reflected P and the reflected SV are superposed and
    the two traction components on ``z = 0`` are forced to vanish; the 2x2
    system is solved for the reflection amplitudes and the surface displacement
    is the sum of the three polarisation vectors.  Nothing is transcribed, so
    there is no opportunity for a sign convention to be copied wrongly -- and
    the residual traction can be (and is) checked numerically afterwards.

    Beyond the critical slowness for S (``p > 1/vs``) the reflected SV is
    evanescent and the response becomes complex; the real part is returned and
    ``post_critical`` is set, because amplitude work at those incidences is not
    meaningful anyway.  For the geometry a focal-mechanism study actually uses
    (rays arriving from below at less than the S critical angle) this never
    triggers.
    """
    p = float(p_skm)
    a = float(vp_kms)
    b = float(vs_kms)
    rho = float(rho_gcm3)

    ea2 = 1.0 / (a * a) - p * p
    eb2 = 1.0 / (b * b) - p * p
    post = ea2 <= 0.0 or eb2 <= 0.0
    eta_a = math.sqrt(max(ea2, 0.0))
    eta_b = math.sqrt(max(eb2, 0.0))

    inc_p = math.degrees(math.asin(min(1.0, p * a)))
    inc_s = math.degrees(math.asin(min(1.0, p * b)))

    s_pu, d_pu = _psv_wave("P", p, eta_a, downgoing=False)    # incident / upgoing
    s_pd, d_pd = _psv_wave("P", p, eta_a, downgoing=True)     # reflected P
    s_sd, d_sd = _psv_wave("SV", p, eta_b, downgoing=True)    # reflected SV
    s_su, d_su = _psv_wave("SV", p, eta_b, downgoing=False)   # incident SV

    t_pd = plane_wave_traction(s_pd, d_pd, rho, a, b)
    t_sd = plane_wave_traction(s_sd, d_sd, rho, a, b)
    A = np.array([[t_pd[0], t_sd[0]],
                  [t_pd[2], t_sd[2]]], dtype=float)

    def solve(s_inc, d_inc):
        t_inc = plane_wave_traction(s_inc, d_inc, rho, a, b)
        rhs = -np.array([t_inc[0], t_inc[2]], dtype=float)
        try:
            coef = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:       # pragma: no cover -- degenerate
            coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
        u = d_inc + coef[0] * d_pd + coef[1] * d_sd
        return u, coef

    u_p, c_p = solve(s_pu, d_pu)
    u_s, _c_s = solve(s_su, d_su)

    return FreeSurface(
        p_skm=p,
        incidence_p_deg=inc_p,
        incidence_s_deg=inc_s,
        p_radial=float(u_p[0]),
        p_vertical=float(-u_p[2]),
        sv_radial=float(u_s[0]),
        sv_vertical=float(-u_s[2]),
        sh=2.0,
        post_critical=bool(post),
        reflection_pp=float(c_p[0]),
        reflection_ps=float(c_p[1]),
    )


def free_surface_sh(*_args, **_kw) -> float:
    """Free-surface factor for SH: exactly 2, at every angle of incidence.

    SH motion is parallel to the free surface, so the boundary condition
    ``sigma_zy = 0`` is met by a reflected SH of equal amplitude and the surface
    displacement is twice the incident one.  Provided as a function so callers
    can treat all three components uniformly.
    """
    return 2.0
