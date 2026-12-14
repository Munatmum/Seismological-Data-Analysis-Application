"""
================================================================================
 tensor.py  --  Moment-tensor algebra, source geometry and source-type measures
================================================================================

The single place in the application where a seismic moment tensor is defined,
converted, decomposed and compared.  Both the Focal Mechanism module (which
searches over double couples) and the Moment Tensor module (which inverts for
the full tensor) are built on top of this file, so the two never disagree about
what "strike 210, dip 70, rake -30" means.

Conventions
-----------
Everything here is Aki & Richards (2002).  Unless a function name says
otherwise a tensor is a symmetric 3x3 ``numpy`` array in the **NED** frame

    x1 = North,  x2 = East,  x3 = Down  (right handed)

and angles follow the seismological definitions

    strike  phi   0..360 deg clockwise from North, with the fault dipping to
                  the right of the strike direction (hanging wall on the right)
    dip     delta 0..90 deg from the horizontal
    rake    lambda -180..180 deg, the direction of motion of the hanging wall
                  relative to the foot wall, measured in the fault plane
                  anticlockwise from the strike direction

Moments are in **N m** and the moment magnitude follows the IASPEI standard

    Mw = (2/3) (log10 M0 - 9.1)                      (Hanks & Kanamori 1979,
                                                      with the SI constant)

The Global CMT / "Harvard" frame (r, theta, phi) = (Up, South, East) is
supported through :func:`ned_to_use` and :func:`use_to_ned`, because that is
what QuakeML, the GCMT catalogue and most beachball plotting code expect.

Why the dyadic definition is used
---------------------------------
``mt_from_sdr`` builds the tensor as

    M = M0 (s n^T + n s^T)

from the slip vector ``s`` and the fault normal ``n`` (Aki & Richards eq. 3.22
and Box 4.4) rather than from the six expanded trigonometric expressions of
eq. (4.83).  The two are algebraically identical -- ``test_tensor.py`` checks
that they agree to machine precision -- but the dyadic form has no sign
conventions buried inside it, so it cannot silently disagree with the radiation
patterns in :mod:`modules.mechanism.radiation`, which are also written in terms
of ``s`` and ``n``.

References
----------
Aki, K. & Richards, P.G. (2002). *Quantitative Seismology*, 2nd ed. Chapters
    3-4 and Box 4.4.
Jost, M.L. & Herrmann, R.B. (1989). A student's guide to and review of moment
    tensors. *Seismological Research Letters* 60, 37-57.
Vavrycuk, V. (2015). Moment tensor decompositions revisited. *Journal of
    Seismology* 19, 231-252.
Tape, W. & Tape, C. (2012). A geometric setting for moment tensors. *GJI* 190,
    476-498.
Hudson, J.A., Pearce, R.G. & Rogers, R.M. (1989). Source type plot for
    inversion of the moment tensor. *JGR* 94, 765-774.
Kagan, Y.Y. (1991). 3-D rotation of double-couple earthquake sources. *GJI*
    106, 709-716.
Silver, P.G. & Jordan, T.H. (1982). Optimal estimation of scalar seismic
    moment. *GJI* 70, 755-787.
Bowers, D. & Hudson, J.A. (1999). Defining the scalar moment of a seismic
    source with a general moment tensor. *BSSA* 89, 1390-1394.
Hanks, T.C. & Kanamori, H. (1979). A moment magnitude scale. *JGR* 84,
    2348-2350.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "DEG", "RAD",
    "NodalPlane", "PrincipalAxis", "Decomposition", "MomentTensor",
    "slip_and_normal", "mt_from_sdr", "mt_from_sdr_explicit",
    "sdr_from_slip_normal", "nodal_planes", "aux_plane",
    "ned_to_use", "use_to_ned", "voigt_from_matrix", "matrix_from_voigt",
    "principal_axes", "vector_to_azimuth_plunge", "azimuth_plunge_to_vector",
    "decompose", "lune_coordinates", "hudson_tk", "lune_to_eigenvalues",
    "mw_from_m0", "m0_from_mw",
    "rotation_matrix_from_sdr", "kagan_angle", "kagan_angle_mt",
    "normalise_strike_dip_rake", "mt_norm", "tape_tape_to_mt",
]

DEG = 180.0 / math.pi
RAD = math.pi / 180.0

_EPS = 1.0e-12


# ==========================================================================
#  Small containers
# ==========================================================================
@dataclass(frozen=True)
class NodalPlane:
    """One nodal plane of a double couple, in degrees."""

    strike: float
    dip: float
    rake: float

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.strike, self.dip, self.rake)

    def to_dict(self) -> Dict[str, float]:
        return {"strike": float(self.strike), "dip": float(self.dip),
                "rake": float(self.rake)}

    def __iter__(self):
        return iter((self.strike, self.dip, self.rake))


@dataclass(frozen=True)
class PrincipalAxis:
    """A principal (P, N/B or T) axis: eigenvalue plus orientation."""

    name: str
    value: float          # eigenvalue, N m
    azimuth: float        # deg clockwise from North
    plunge: float         # deg below horizontal, 0..90
    vector: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # unit vector, NED

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "value": float(self.value),
                "azimuth": float(self.azimuth), "plunge": float(self.plunge)}


# ==========================================================================
#  Fault geometry  (strike/dip/rake  <->  slip and normal vectors)
# ==========================================================================
def slip_and_normal(strike: float, dip: float, rake: float
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Unit slip vector and unit fault normal in NED, from strike/dip/rake.

    Aki & Richards (2002), Box 4.4::

        n = (-sin d sin f,  sin d cos f, -cos d)
        s = ( cos l cos f + cos d sin l sin f,
              cos l sin f - cos d sin l cos f,
             -sin l sin d )

    The normal is the *upward* normal of the fault plane (its down component is
    ``-cos(dip) <= 0``), which is the choice that makes the hanging wall lie on
    the positive-normal side and therefore the one the rake is defined against.

    Returns
    -------
    (s, n) : both ``(3,)`` unit vectors in the (North, East, Down) frame.
    """
    f = float(strike) * RAD
    d = float(dip) * RAD
    l = float(rake) * RAD

    n = np.array([-math.sin(d) * math.sin(f),
                  math.sin(d) * math.cos(f),
                  -math.cos(d)], dtype=float)
    s = np.array([math.cos(l) * math.cos(f) + math.cos(d) * math.sin(l) * math.sin(f),
                  math.cos(l) * math.sin(f) - math.cos(d) * math.sin(l) * math.cos(f),
                  -math.sin(l) * math.sin(d)], dtype=float)
    # Guard against accumulated rounding so downstream normalisations are exact.
    n /= np.linalg.norm(n)
    s /= np.linalg.norm(s)
    return s, n


def mt_from_sdr(strike: float, dip: float, rake: float,
                m0: float = 1.0) -> np.ndarray:
    """Moment tensor (NED, 3x3) of a pure double couple.

    ``M = m0 (s n^T + n s^T)`` with ``s``, ``n`` from :func:`slip_and_normal`.
    The eigenvalues of the result are ``(+m0, 0, -m0)``, so ``m0`` is the scalar
    seismic moment in the usual sense.
    """
    s, n = slip_and_normal(strike, dip, rake)
    M = np.outer(s, n) + np.outer(n, s)
    return float(m0) * M


def mt_from_sdr_explicit(strike: float, dip: float, rake: float,
                         m0: float = 1.0) -> np.ndarray:
    """The same tensor written out as Aki & Richards eq. (4.83).

    Kept because it is the form quoted in the literature and because comparing
    it with :func:`mt_from_sdr` is a genuine, independent check of the sign
    conventions rather than a tautology.  ``x = North, y = East, z = Down``.
    """
    f = float(strike) * RAD
    d = float(dip) * RAD
    l = float(rake) * RAD
    sd, cd = math.sin(d), math.cos(d)
    s2d, c2d = math.sin(2 * d), math.cos(2 * d)
    sl, cl = math.sin(l), math.cos(l)
    sf, cf = math.sin(f), math.cos(f)
    s2f, c2f = math.sin(2 * f), math.cos(2 * f)

    mxx = -(sd * cl * s2f + s2d * sl * sf * sf)
    mxy = (sd * cl * c2f + 0.5 * s2d * sl * s2f)
    mxz = -(cd * cl * cf + c2d * sl * sf)
    myy = (sd * cl * s2f - s2d * sl * cf * cf)
    myz = -(cd * cl * sf - c2d * sl * cf)
    mzz = s2d * sl

    M = np.array([[mxx, mxy, mxz],
                  [mxy, myy, myz],
                  [mxz, myz, mzz]], dtype=float)
    return float(m0) * M


def sdr_from_slip_normal(s: Sequence[float], n: Sequence[float]
                         ) -> Tuple[float, float, float]:
    """Invert :func:`slip_and_normal`: (slip, normal) in NED -> strike/dip/rake.

    The pair ``(s, n)`` and ``(-s, -n)`` describe the same dislocation; the
    normal is flipped (with the slip) so that it points upward, which is the
    convention :func:`slip_and_normal` produces.
    """
    s = np.asarray(s, dtype=float).copy()
    n = np.asarray(n, dtype=float).copy()
    s /= np.linalg.norm(s)
    n /= np.linalg.norm(n)

    if n[2] > 0.0:            # normal must point up (negative Down component)
        n = -n
        s = -s

    dip = math.acos(max(-1.0, min(1.0, -n[2])))

    if abs(math.sin(dip)) < 1.0e-9:
        # Horizontal fault: the strike is undefined, so fix it by the slip
        # direction and report a pure thrust or normal rake, which is the
        # convention used by FPFIT, HASH and ObsPy alike.
        strike = math.atan2(s[1], s[0])
        dip = 0.0
        rake = 0.0 if s[2] <= 0 else 180.0
        return (math.degrees(strike) % 360.0, 0.0,
                _wrap180(rake if isinstance(rake, float) else float(rake)))

    strike = math.atan2(-n[0], n[1])
    sd = math.sin(dip)
    along = np.array([math.cos(strike), math.sin(strike), 0.0])
    rake = math.atan2(-s[2] / sd, float(np.dot(s, along)))

    return (math.degrees(strike) % 360.0,
            math.degrees(dip),
            _wrap180(math.degrees(rake)))


def _wrap180(a: float) -> float:
    """Wrap an angle into (-180, 180]."""
    a = float(a)
    while a <= -180.0:
        a += 360.0
    while a > 180.0:
        a -= 360.0
    return a


def normalise_strike_dip_rake(strike: float, dip: float, rake: float
                              ) -> Tuple[float, float, float]:
    """Put an arbitrary (strike, dip, rake) into the canonical ranges.

    A dip outside 0..90 deg, or a negative dip, describes the same plane viewed
    from the other side; the function returns the equivalent description with
    ``0 <= dip <= 90``, ``0 <= strike < 360`` and ``-180 < rake <= 180``.
    """
    s, n = slip_and_normal(strike, dip, rake)
    return sdr_from_slip_normal(s, n)


def aux_plane(strike: float, dip: float, rake: float
              ) -> Tuple[float, float, float]:
    """The auxiliary plane of a double couple.

    Exchanging the slip vector and the fault normal leaves ``s n^T + n s^T``
    unchanged, so the two planes radiate identically: this is the classical
    fault-plane ambiguity, and it is an involution (applying it twice returns
    the original plane).
    """
    s, n = slip_and_normal(strike, dip, rake)
    return sdr_from_slip_normal(n, s)


# ==========================================================================
#  Frame conversions
# ==========================================================================
def ned_to_use(M: np.ndarray) -> np.ndarray:
    """(North, East, Down) -> (Up, South, East), the GCMT / QuakeML frame."""
    M = np.asarray(M, dtype=float)
    mxx, myy, mzz = M[0, 0], M[1, 1], M[2, 2]
    mxy, mxz, myz = M[0, 1], M[0, 2], M[1, 2]
    return np.array([[mzz, mxz, -myz],
                     [mxz, mxx, -mxy],
                     [-myz, -mxy, myy]], dtype=float)


def use_to_ned(M: np.ndarray) -> np.ndarray:
    """(Up, South, East) -> (North, East, Down).  Inverse of :func:`ned_to_use`."""
    M = np.asarray(M, dtype=float)
    mrr, mtt, mpp = M[0, 0], M[1, 1], M[2, 2]
    mrt, mrp, mtp = M[0, 1], M[0, 2], M[1, 2]
    return np.array([[mtt, -mtp, mrt],
                     [-mtp, mpp, -mrp],
                     [mrt, -mrp, mrr]], dtype=float)


def voigt_from_matrix(M: np.ndarray) -> np.ndarray:
    """Pack a symmetric tensor into the six independent components.

    Order is ``(m11, m22, m33, m12, m13, m23)`` in whatever frame ``M`` is in.
    This is the ordering the moment-tensor inversion uses for its model vector.
    """
    M = np.asarray(M, dtype=float)
    return np.array([M[0, 0], M[1, 1], M[2, 2], M[0, 1], M[0, 2], M[1, 2]],
                    dtype=float)


def matrix_from_voigt(m: Sequence[float]) -> np.ndarray:
    """Inverse of :func:`voigt_from_matrix`."""
    m = np.asarray(m, dtype=float).ravel()
    return np.array([[m[0], m[3], m[4]],
                     [m[3], m[1], m[5]],
                     [m[4], m[5], m[2]]], dtype=float)


# ==========================================================================
#  Principal axes
# ==========================================================================
def vector_to_azimuth_plunge(v: Sequence[float]) -> Tuple[float, float]:
    """Azimuth (deg from North) and plunge (deg below horizontal) of an NED vector.

    The sign is chosen so the returned plunge is non-negative -- an axis has no
    direction, only an orientation.
    """
    v = np.asarray(v, dtype=float)
    nv = np.linalg.norm(v)
    if nv < _EPS:
        return 0.0, 0.0
    v = v / nv
    if v[2] < 0.0:
        v = -v
    plunge = math.degrees(math.asin(max(-1.0, min(1.0, v[2]))))
    azimuth = math.degrees(math.atan2(v[1], v[0])) % 360.0
    return azimuth, plunge


def azimuth_plunge_to_vector(azimuth: float, plunge: float) -> np.ndarray:
    """Unit NED vector from azimuth and plunge in degrees."""
    a = float(azimuth) * RAD
    p = float(plunge) * RAD
    return np.array([math.cos(p) * math.cos(a),
                     math.cos(p) * math.sin(a),
                     math.sin(p)], dtype=float)


def principal_axes(M: np.ndarray) -> Dict[str, PrincipalAxis]:
    """Eigen-decomposition of a moment tensor into T (max), N/B and P (min).

    ``numpy.linalg.eigh`` is used because the tensor is symmetric: it returns
    real eigenvalues and an orthonormal eigenbasis, which the general ``eig``
    does not guarantee numerically.
    """
    M = np.asarray(M, dtype=float)
    vals, vecs = np.linalg.eigh(0.5 * (M + M.T))
    order = np.argsort(vals)[::-1]          # descending: T, N, P
    names = ("T", "N", "P")
    out: Dict[str, PrincipalAxis] = {}
    for name, idx in zip(names, order):
        vec = vecs[:, idx]
        if vec[2] < 0.0:
            vec = -vec
        az, pl = vector_to_azimuth_plunge(vec)
        out[name] = PrincipalAxis(name=name, value=float(vals[idx]),
                                  azimuth=az, plunge=pl,
                                  vector=(float(vec[0]), float(vec[1]), float(vec[2])))
    return out


def nodal_planes(M: np.ndarray) -> Tuple[NodalPlane, NodalPlane]:
    """The two nodal planes of the best double couple of ``M``.

    The deviatoric part is eigen-decomposed; the fault normal and slip vector of
    the major double couple are the bisectors of the P and T axes

        n = (t + p)/sqrt(2),   s = (t - p)/sqrt(2)

    and exchanging them gives the auxiliary plane.  For a tensor that is not a
    pure double couple this returns the planes of the *best-fitting* double
    couple, which is what a beachball drawn from a general tensor shows.
    """
    M = np.asarray(M, dtype=float)
    dev = M - np.eye(3) * (np.trace(M) / 3.0)
    ax = principal_axes(dev)
    t = np.asarray(ax["T"].vector, dtype=float)
    p = np.asarray(ax["P"].vector, dtype=float)
    n1 = (t + p) / math.sqrt(2.0)
    s1 = (t - p) / math.sqrt(2.0)
    pl1 = NodalPlane(*sdr_from_slip_normal(s1, n1))
    pl2 = NodalPlane(*sdr_from_slip_normal(n1, s1))
    return pl1, pl2


# ==========================================================================
#  Scalar moment and magnitude
# ==========================================================================
def mt_norm(M: np.ndarray) -> float:
    """Frobenius norm ``sqrt(sum M_ij^2)`` of a tensor."""
    return float(np.sqrt(np.sum(np.asarray(M, dtype=float) ** 2)))


def mw_from_m0(m0_nm: float) -> float:
    """Moment magnitude from the scalar moment in N m (IASPEI standard)."""
    m0 = float(m0_nm)
    if not np.isfinite(m0) or m0 <= 0.0:
        return float("nan")
    return (2.0 / 3.0) * (math.log10(m0) - 9.1)


def m0_from_mw(mw: float) -> float:
    """Scalar moment in N m from the moment magnitude."""
    return 10.0 ** (1.5 * float(mw) + 9.1)


# ==========================================================================
#  Decomposition
# ==========================================================================
@dataclass
class Decomposition:
    """Isotropic / double-couple / CLVD decomposition of a moment tensor.

    The standard decomposition of Jost & Herrmann (1989): the isotropic part is
    removed first, the remaining deviatoric tensor is written as a major double
    couple plus a compensated linear vector dipole sharing its principal axes.
    Vavrycuk (2015) is followed for the percentages, which are defined against
    the *total* scalar moment so that ``iso + dc + clvd = 100`` always holds and
    the sign of the CLVD term is retained (it is physically meaningful).
    """

    m_iso: float                      # isotropic eigenvalue, N m (tr/3)
    eig_total: Tuple[float, float, float]      # descending
    eig_dev: Tuple[float, float, float]        # descending, sums to zero
    epsilon: float                    # -m2' / max(|m1'|, |m3'|); 0 = DC
    iso_percent: float
    dc_percent: float
    clvd_percent: float
    m0_dc: float                      # (|m1'| + |m3'|)/2 of the deviatoric part
    m0_silver_jordan: float           # sqrt(0.5 sum M_ij^2), Silver & Jordan
    m0_bowers_hudson: float           # |m_iso| + max|deviatoric eigenvalue|
    mw: float                         # from m0_silver_jordan
    lune_gamma: float                 # deg, -30..30
    lune_delta: float                 # deg, -90..90
    hudson_t: float                   # -1..1
    hudson_k: float                   # -1..1

    def to_dict(self) -> Dict[str, Any]:
        d = {k: (list(v) if isinstance(v, tuple) else float(v))
             for k, v in self.__dict__.items()}
        return d


def decompose(M: np.ndarray) -> Decomposition:
    """Full source-type description of a moment tensor.

    Notes
    -----
    * ``epsilon = -m2' / max(|m1'|, |m3'|)`` with the deviatoric eigenvalues in
      descending order.  ``epsilon = 0`` is a pure double couple and
      ``|epsilon| = 0.5`` a pure CLVD (Dziewonski et al. 1981).
    * The percentages use the Bowers & Hudson (1999) total moment as the
      denominator, so an event that is half explosion and half double couple
      reports 50 / 50 rather than two numbers that do not add up.
    * ``m0_silver_jordan`` is the moment estimate that minimises the variance
      for a general tensor and is the one used for ``Mw``; for a pure double
      couple all three moment definitions coincide, which the tests check.
    """
    M = np.asarray(M, dtype=float)
    M = 0.5 * (M + M.T)
    tr = float(np.trace(M))
    m_iso = tr / 3.0
    dev = M - np.eye(3) * m_iso

    ev_tot = np.sort(np.linalg.eigvalsh(M))[::-1]
    ev_dev = np.sort(np.linalg.eigvalsh(dev))[::-1]
    m1, m2, m3 = (float(x) for x in ev_dev)

    dev_max = max(abs(m1), abs(m3))
    epsilon = 0.0 if dev_max < _EPS else -m2 / dev_max

    # Deviatoric moment: half the peak-to-peak of the deviatoric eigenvalues.
    # For a pure double couple this equals the scalar moment exactly.
    m0_dev = 0.5 * (abs(m1) + abs(m3))
    m0_sj = mt_norm(M) / math.sqrt(2.0)
    m0_bh = abs(m_iso) + dev_max

    total = abs(m_iso) + dev_max
    if total < _EPS:
        iso_pct = dc_pct = clvd_pct = 0.0
    else:
        iso_pct = 100.0 * m_iso / total
        dc_pct = 100.0 * (1.0 - 2.0 * abs(epsilon)) * dev_max / total
        clvd_pct = 100.0 * 2.0 * epsilon * dev_max / total

    gamma, delta = lune_coordinates(M)
    hud_t, hud_k = hudson_tk(M)

    return Decomposition(
        m_iso=m_iso,
        eig_total=(float(ev_tot[0]), float(ev_tot[1]), float(ev_tot[2])),
        eig_dev=(m1, m2, m3),
        epsilon=float(epsilon),
        iso_percent=float(iso_pct),
        dc_percent=float(dc_pct),
        clvd_percent=float(clvd_pct),
        m0_dc=float(m0_dev),
        m0_silver_jordan=float(m0_sj),
        m0_bowers_hudson=float(m0_bh),
        mw=mw_from_m0(m0_sj),
        lune_gamma=float(gamma),
        lune_delta=float(delta),
        hudson_t=float(hud_t),
        hudson_k=float(hud_k),
    )


def lune_coordinates(M: np.ndarray) -> Tuple[float, float]:
    """Lune longitude ``gamma`` and latitude ``delta`` in degrees.

    Tape & Tape (2012).  With the eigenvalues in descending order
    ``lam1 >= lam2 >= lam3``,

        gamma = atan2( -lam1 + 2 lam2 - lam3 ,  sqrt(3) (lam1 - lam3) )
        beta  = acos( (lam1 + lam2 + lam3) / (sqrt(3) |lam|) )
        delta = 90 - beta

    ``gamma`` runs from -30 deg (pure negative CLVD) through 0 (double couple)
    to +30 deg (pure positive CLVD); ``delta`` from -90 deg (implosion) through
    0 (deviatoric) to +90 deg (explosion).  The lune is the natural, area-true
    space of source types and is what the Moment Tensor module plots.
    """
    lam = np.sort(np.linalg.eigvalsh(np.asarray(M, dtype=float)))[::-1]
    norm = float(np.linalg.norm(lam))
    if norm < _EPS:
        return 0.0, 0.0
    l1, l2, l3 = (float(x) for x in lam)
    num = -l1 + 2.0 * l2 - l3
    den = math.sqrt(3.0) * (l1 - l3)
    gamma = 0.0 if (abs(num) < _EPS and abs(den) < _EPS) else math.atan2(num, den)
    cos_beta = (l1 + l2 + l3) / (math.sqrt(3.0) * norm)
    beta = math.acos(max(-1.0, min(1.0, cos_beta)))
    return math.degrees(gamma), 90.0 - math.degrees(beta)


def lune_to_eigenvalues(gamma_deg: float, delta_deg: float) -> np.ndarray:
    """Unit-norm eigenvalue triple (descending) for a point on the lune.

    The inverse of :func:`lune_coordinates` up to the overall moment; used to
    lay out the source-type grid that the moment-tensor inversion searches when
    it is asked for a constrained (fixed source type) solution.
    """
    g = float(gamma_deg) * RAD
    b = (90.0 - float(delta_deg)) * RAD
    # Tape & Tape (2012) eq. (20): the unit vector on the lune in the
    # eigenvalue frame, expressed through the orthonormal basis (e1, e2, e3).
    vec = np.array([
        math.cos(g) * math.sin(b) / math.sqrt(2.0) - math.sin(g) * math.sin(b) / math.sqrt(6.0) + math.cos(b) / math.sqrt(3.0),
        2.0 * math.sin(g) * math.sin(b) / math.sqrt(6.0) + math.cos(b) / math.sqrt(3.0),
        -math.cos(g) * math.sin(b) / math.sqrt(2.0) - math.sin(g) * math.sin(b) / math.sqrt(6.0) + math.cos(b) / math.sqrt(3.0),
    ], dtype=float)
    return np.sort(vec)[::-1]


def tape_tape_to_mt(gamma_deg: float, delta_deg: float,
                    strike: float, dip: float, rake: float,
                    m0: float = 1.0) -> np.ndarray:
    """Build a general moment tensor from the Tape & Tape (2012) parameters.

    ``(gamma, delta)`` fix the source type (the eigenvalue triple) and
    ``(strike, dip, rake)`` fix the orientation, through the eigenvectors of the
    double couple with those fault angles.  This is the parameterisation the
    moment-tensor grid search walks, because it separates "what kind of source"
    from "which way it points".
    """
    lam = lune_to_eigenvalues(gamma_deg, delta_deg)
    ax = principal_axes(mt_from_sdr(strike, dip, rake, 1.0))
    V = np.column_stack([np.asarray(ax["T"].vector),
                         np.asarray(ax["N"].vector),
                         np.asarray(ax["P"].vector)])
    M = V @ np.diag(lam) @ V.T
    # Normalise so that the Silver & Jordan moment equals m0.
    sj = mt_norm(M) / math.sqrt(2.0)
    if sj > _EPS:
        M = M * (float(m0) / sj)
    return 0.5 * (M + M.T)


def hudson_tk(M: np.ndarray) -> Tuple[float, float]:
    """Hudson source-type parameters ``(T, k)``.

    Hudson, Pearce & Rogers (1989).  With the deviatoric eigenvalues written so
    that ``m_max`` is the one of largest magnitude and ``m_min`` the one of
    smallest magnitude,

        T = -2 m_min / |m_max|        T = 0 double couple, T = +-1 pure CLVD
        k = M_iso / (|M_iso| + |m_max|)   k = 0 deviatoric, k = +-1 (im)plosion

    The companion ``u = T (1 - |k|)``, ``v = k`` gives the familiar skewed
    diamond; the Moment Tensor module plots the lune instead (Tape & Tape 2012
    show the Hudson plot is not area-true), and reports ``(T, k)`` as numbers.
    """
    M = np.asarray(M, dtype=float)
    m_iso = float(np.trace(M)) / 3.0
    dev = M - np.eye(3) * m_iso
    ev = np.linalg.eigvalsh(dev)
    order = np.argsort(np.abs(ev))
    m_min = float(ev[order[0]])
    m_max = float(ev[order[2]])
    if abs(m_max) < _EPS:
        return 0.0, (1.0 if m_iso > 0 else (-1.0 if m_iso < 0 else 0.0))
    T = -2.0 * m_min / abs(m_max)
    k = m_iso / (abs(m_iso) + abs(m_max))
    return float(np.clip(T, -1.0, 1.0)), float(np.clip(k, -1.0, 1.0))


# ==========================================================================
#  Comparing two mechanisms -- the Kagan angle
# ==========================================================================
def rotation_matrix_from_sdr(strike: float, dip: float, rake: float) -> np.ndarray:
    """Rotation matrix whose columns are the (T, N, P) axes of the double couple.

    Right-handedness is enforced, so the result is a proper rotation and can be
    turned into a quaternion.
    """
    ax = principal_axes(mt_from_sdr(strike, dip, rake, 1.0))
    R = np.column_stack([np.asarray(ax["T"].vector, dtype=float),
                         np.asarray(ax["N"].vector, dtype=float),
                         np.asarray(ax["P"].vector, dtype=float)])
    if np.linalg.det(R) < 0:
        R[:, 1] = -R[:, 1]
    return R


def _rotation_angle(R: np.ndarray) -> float:
    """Rotation angle in degrees of a proper rotation matrix.

    ``acos((tr R - 1)/2)`` loses half the available precision near 0 and near
    180 degrees, where the cosine is stationary -- and 0 degrees is exactly the
    case a Kagan angle between two nearly identical mechanisms lands on.  The
    two-argument form below pairs the antisymmetric part (which is ``sin``,
    linear in the angle near zero) with the trace and is accurate everywhere.
    """
    R = np.asarray(R, dtype=float)
    v = 0.5 * np.array([R[2, 1] - R[1, 2],
                        R[0, 2] - R[2, 0],
                        R[1, 0] - R[0, 1]], dtype=float)
    s = float(np.linalg.norm(v))
    c = (float(np.trace(R)) - 1.0) / 2.0
    return math.degrees(math.atan2(s, c))


#: The four rotations that map a double couple onto itself: the identity and
#: 180 deg turns about each principal axis (Kagan 1991).  A double couple has
#: orthorhombic symmetry, so the "rotation between two mechanisms" is only
#: defined up to this group, and the Kagan angle is the smallest of the four.
_DC_SYMMETRY = (
    np.diag([1.0, 1.0, 1.0]),
    np.diag([1.0, -1.0, -1.0]),
    np.diag([-1.0, 1.0, -1.0]),
    np.diag([-1.0, -1.0, 1.0]),
)


def kagan_angle(sdr1: Sequence[float], sdr2: Sequence[float]) -> float:
    """Minimum rotation angle (deg) between two double couples.

    Kagan (1991).  The answer lies in ``[0, 120]`` degrees: 120 deg is the
    largest possible separation between two double couples, not 180, because of
    the symmetry group above.  This is the standard scalar measure of how
    different two focal mechanisms are, and it is what the Focal Mechanism
    module reports for the spread of its solution ensemble and for the
    agreement between the first-motion mechanism and the moment tensor.
    """
    R1 = rotation_matrix_from_sdr(*sdr1)
    R2 = rotation_matrix_from_sdr(*sdr2)
    best = 180.0
    for S in _DC_SYMMETRY:
        R = R2 @ S @ R1.T
        if np.linalg.det(R) < 0:
            continue
        best = min(best, _rotation_angle(R))
    return float(best)


def kagan_angle_mt(M1: np.ndarray, M2: np.ndarray) -> float:
    """Kagan angle between the best double couples of two moment tensors."""
    p1 = nodal_planes(M1)[0]
    p2 = nodal_planes(M2)[0]
    return kagan_angle(p1.as_tuple(), p2.as_tuple())


# ==========================================================================
#  The public object
# ==========================================================================
@dataclass
class MomentTensor:
    """A moment tensor with everything derived from it, computed once.

    ``m`` is stored in NED and in N m.  The class is deliberately immutable in
    spirit: build a new one rather than mutating ``m``, because every derived
    quantity is cached on construction.
    """

    m: np.ndarray
    source: str = ""                          # provenance label
    meta: Dict[str, Any] = field(default_factory=dict)

    # --- derived, filled in __post_init__ --------------------------------
    axes: Dict[str, PrincipalAxis] = field(init=False, default_factory=dict)
    planes: Tuple[NodalPlane, NodalPlane] = field(init=False, default=None)  # type: ignore
    decomposition: Decomposition = field(init=False, default=None)           # type: ignore

    def __post_init__(self) -> None:
        M = np.asarray(self.m, dtype=float)
        if M.shape == (6,):
            M = matrix_from_voigt(M)
        if M.shape != (3, 3):
            raise ValueError("moment tensor must be 3x3 or a 6-vector")
        self.m = 0.5 * (M + M.T)
        self.axes = principal_axes(self.m)
        self.planes = nodal_planes(self.m)
        self.decomposition = decompose(self.m)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_sdr(cls, strike: float, dip: float, rake: float,
                 m0: float = 1.0, **kw) -> "MomentTensor":
        return cls(mt_from_sdr(strike, dip, rake, m0), **kw)

    @classmethod
    def from_use(cls, M_use: np.ndarray, **kw) -> "MomentTensor":
        return cls(use_to_ned(M_use), **kw)

    @classmethod
    def from_voigt(cls, m6: Sequence[float], **kw) -> "MomentTensor":
        return cls(matrix_from_voigt(m6), **kw)

    # ------------------------------------------------------------------ #
    @property
    def use(self) -> np.ndarray:
        """The tensor in the GCMT (Up, South, East) frame."""
        return ned_to_use(self.m)

    @property
    def voigt(self) -> np.ndarray:
        return voigt_from_matrix(self.m)

    @property
    def m0(self) -> float:
        """Scalar moment, N m (Silver & Jordan 1982)."""
        return self.decomposition.m0_silver_jordan

    @property
    def mw(self) -> float:
        return self.decomposition.mw

    @property
    def is_double_couple(self) -> bool:
        d = self.decomposition
        return abs(d.iso_percent) < 1e-6 and abs(d.clvd_percent) < 1e-6

    def scaled_to_m0(self, m0: float) -> "MomentTensor":
        cur = self.m0
        if cur <= 0:
            return self
        return MomentTensor(self.m * (float(m0) / cur), source=self.source,
                            meta=dict(self.meta))

    def deviatoric(self) -> "MomentTensor":
        return MomentTensor(self.m - np.eye(3) * (np.trace(self.m) / 3.0),
                            source=self.source + "|deviatoric",
                            meta=dict(self.meta))

    def best_double_couple(self) -> "MomentTensor":
        p = self.planes[0]
        return MomentTensor(
            mt_from_sdr(p.strike, p.dip, p.rake, self.decomposition.m0_dc),
            source=self.source + "|bestDC", meta=dict(self.meta))

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return {
            "m_ned": np.asarray(self.m).tolist(),
            "m_use": np.asarray(self.use).tolist(),
            "source": self.source,
            "m0_nm": float(self.m0),
            "mw": float(self.mw),
            "nodal_planes": [self.planes[0].to_dict(), self.planes[1].to_dict()],
            "axes": {k: v.to_dict() for k, v in self.axes.items()},
            "decomposition": self.decomposition.to_dict(),
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MomentTensor":
        return cls(np.asarray(d["m_ned"], dtype=float),
                   source=str(d.get("source", "")),
                   meta=dict(d.get("meta", {})))

    def __repr__(self) -> str:      # pragma: no cover -- cosmetic
        p = self.planes[0]
        d = self.decomposition
        return (f"<MomentTensor Mw {self.mw:.2f}  "
                f"NP1 {p.strike:.0f}/{p.dip:.0f}/{p.rake:.0f}  "
                f"DC {d.dc_percent:.0f}% CLVD {d.clvd_percent:+.0f}% "
                f"ISO {d.iso_percent:+.0f}%>")
