"""
================================================================================
 propagator.py  --  Plane-wave propagation in a layered half-space
================================================================================

The wave-propagation kernel of the moment-tensor module: for one frequency and
one horizontal slowness, what a stack of homogeneous layers over a half-space
does to up- and down-going P, SV and SH waves.

How the coefficients are obtained
---------------------------------
**Not** by transcribing the Zoeppritz equations.  Every scattering matrix in
this file is built by writing down the three or four plane waves involved,
computing their displacement and traction from the elastic constitutive
relation, and solving the small linear system that makes displacement and
traction continuous across the interface (or the traction vanish at the free
surface).  The physics is in the boundary condition, which is one line, rather
than in a page of algebra that cannot be checked by eye.  ``test_propagator.py``
then verifies the results against the properties the true coefficients must
have: vanishing residual traction, energy-flux conservation, the normal- and
grazing-incidence limits, and reciprocity.

Conventions
-----------
* Local frame ``(radial, transverse, down)``, right handed, with the
  horizontal slowness ``p`` along the radial direction.
* Time dependence ``exp(-i omega t)`` -- the physics convention.  An outgoing
  wave is ``exp(+i omega (p x + eta z))``.  The whole module works this way
  and conjugates once, at the very end, for ``numpy.fft.irfft``.
* Vertical slowness ``eta_c = sqrt(1/c^2 - p^2)`` on the principal branch, so
  ``Im(eta) >= 0`` and an evanescent wave decays away from the interface.
* Displacement-amplitude normalisation (not energy-flux normalisation), so a
  reflection coefficient is the ratio of displacement amplitudes.
* Polarisations: P along the propagation direction; SH along the transverse
  axis; SV = ``t_hat x n_hat``, applied identically to up- and down-going
  waves so that no sign convention has to be remembered.

References
----------
Kennett, B.L.N. (1983). *Seismic Wave Propagation in Stratified Media*,
    chapters 5-6 (the reflection-matrix addition rules).
Aki, K. & Richards, P.G. (2002). *Quantitative Seismology*, 2nd ed., ch. 5.
Bouchon, M. (1981). A simple method to calculate Green's functions for elastic
    layered media. *BSSA* 71, 959-971.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "LayerStack", "vertical_slowness", "plane_wave", "traction_of",
    "interface_psv", "interface_sh", "free_surface_psv_operators",
    "free_surface_sh_operators", "reflection_below", "response_above",
    "SourceLevelResponse", "solve_stack",
]

_EPS = 1.0e-30


# ==========================================================================
#  Layer stack
# ==========================================================================
@dataclass
class LayerStack:
    """A stack of homogeneous layers over a half-space.

    ``top_km[i]`` is the depth of the top of layer ``i``; the last layer is the
    half-space and has no thickness.  Velocities in km/s, density in g/cm^3 --
    the same units as
    :class:`~modules.location.velocity.LayeredVelocityModel`, from which
    :meth:`from_model` builds one directly, so the moment tensor is always
    computed in the model the event was located with.
    """

    top_km: np.ndarray
    vp_kms: np.ndarray
    vs_kms: np.ndarray
    rho_gcm3: np.ndarray
    q_p: Optional[np.ndarray] = None
    q_s: Optional[np.ndarray] = None
    name: str = ""

    def __post_init__(self):
        self.top_km = np.atleast_1d(np.asarray(self.top_km, dtype=float))
        self.vp_kms = np.atleast_1d(np.asarray(self.vp_kms, dtype=float))
        self.vs_kms = np.atleast_1d(np.asarray(self.vs_kms, dtype=float))
        self.rho_gcm3 = np.atleast_1d(np.asarray(self.rho_gcm3, dtype=float))
        n = self.top_km.size
        if not (self.vp_kms.size == self.vs_kms.size == self.rho_gcm3.size == n):
            raise ValueError("layer arrays must have the same length")
        if self.q_p is None:
            self.q_p = np.full(n, np.inf)
        if self.q_s is None:
            self.q_s = np.full(n, np.inf)
        self.q_p = np.atleast_1d(np.asarray(self.q_p, dtype=float))
        self.q_s = np.atleast_1d(np.asarray(self.q_s, dtype=float))

    # ------------------------------------------------------------------ #
    @classmethod
    def from_model(cls, model, q_p=None, q_s=None) -> "LayerStack":
        return cls(top_km=np.asarray(model.top_km, dtype=float),
                   vp_kms=np.asarray(model.vp_kms, dtype=float),
                   vs_kms=np.asarray(model.vs_kms, dtype=float),
                   rho_gcm3=np.asarray(model.rho_gcm3, dtype=float),
                   q_p=q_p, q_s=q_s, name=getattr(model, "name", ""))

    @property
    def n_layers(self) -> int:
        return int(self.top_km.size)

    @property
    def thickness_km(self) -> np.ndarray:
        t = np.diff(self.top_km)
        return np.concatenate([t, [np.inf]])

    def layer_of(self, depth_km: float) -> int:
        return int(np.searchsorted(self.top_km, float(depth_km), side="right") - 1)

    def split_at(self, depth_km: float) -> "LayerStack":
        """Insert an interface at ``depth_km`` with no property contrast.

        The source and the receiver have to sit at layer boundaries for the
        reflection-matrix bookkeeping to be simple.  Splitting a layer in two
        with identical properties changes nothing physically -- the added
        interface has zero reflection coefficient, which the test suite
        checks -- and makes the algebra uniform.
        """
        d = float(depth_km)
        if np.any(np.isclose(self.top_km, d, atol=1e-9)):
            return self
        i = self.layer_of(d)
        if i < 0:
            raise ValueError("depth is above the top of the model")
        top = np.insert(self.top_km, i + 1, d)
        return LayerStack(top_km=top,
                          vp_kms=np.insert(self.vp_kms, i + 1, self.vp_kms[i]),
                          vs_kms=np.insert(self.vs_kms, i + 1, self.vs_kms[i]),
                          rho_gcm3=np.insert(self.rho_gcm3, i + 1, self.rho_gcm3[i]),
                          q_p=np.insert(self.q_p, i + 1, self.q_p[i]),
                          q_s=np.insert(self.q_s, i + 1, self.q_s[i]),
                          name=self.name)

    def complex_velocities(self, omega: float, reference_hz: float = 1.0
                           ) -> Tuple[np.ndarray, np.ndarray]:
        """Velocities with causal attenuation, in km/s.

        Kjartansson / Futterman logarithmic dispersion with the imaginary part
        that produces the decay, so a synthetic is attenuated *and* dispersed
        and remains causal.

        Sign.  This module propagates with ``exp(+i omega eta z)``, so a wave
        decays with distance only when ``Im(eta) > 0``, which needs
        ``c = c_r (1 - i/2Q)``.  The opposite sign runs perfectly happily and
        makes the synthetics *grow* with distance; the test suite checks the
        amplitude actually falls.  (:mod:`modules.mtinv.wholespace` uses the
        other sign because it carries a negated wavenumber -- the two are the
        same physics written in mirror-image conventions.)
        """
        w = abs(complex(omega).real)
        w_ref = 2.0 * math.pi * float(reference_hz)
        vp = self.vp_kms.astype(complex)
        vs = self.vs_kms.astype(complex)
        if w > 1e-12:
            for arr, q in ((vp, self.q_p), (vs, self.q_s)):
                ok = np.isfinite(q) & (q > 0)
                if np.any(ok):
                    disp = 1.0 + np.log(w / max(w_ref, 1e-12)) / (math.pi * q[ok])
                    arr[ok] = arr[ok].real * disp * (1.0 - 0.5j / q[ok])
        return vp, vs


# ==========================================================================
#  Plane waves
# ==========================================================================
def vertical_slowness(c: complex, p: complex) -> complex:
    """``eta = sqrt(1/c^2 - p^2)`` on the physically admissible branch.

    Which root is admissible depends on the wave, and getting it wrong is the
    classic way a reflectivity code goes silently wrong -- the other root is
    a perfectly good solution of the algebra and a completely unphysical
    solution of the problem.

    * A **propagating** wave needs ``Re(eta) > 0``, so that ``exp(i omega eta
      z)`` is a delay as the wave goes down rather than an advance.
    * An **evanescent** wave needs ``Im(eta) > 0``, so that it decays away
      from the interface instead of growing.

    The principal square root already satisfies ``Re >= 0``, which is the
    first rule, and gives ``+i|eta|`` for a negative real argument, which is
    the second.  The one case it gets wrong is an evanescent wave when the
    frequency carries the small negative imaginary part that the wavenumber
    integration adds to move the poles (Bouchon's device): the argument then
    sits just *below* the negative real axis and the principal root lands at
    ``-i|eta|``.  That is exactly the combination selected below.

    The test is ``Re(eta) + Im(eta) < 0``, i.e. an argument past -45 degrees,
    which the propagating root never reaches (it would need ``Q`` below about
    0.5) and the mis-branched evanescent root always does.
    """
    v = np.sqrt(np.asarray(1.0 / np.asarray(c) ** 2 - np.asarray(p) ** 2,
                           dtype=complex))
    return np.where(np.real(v) + np.imag(v) < 0.0, -v, v)


def plane_wave(kind: str, p, eta, downgoing: bool):
    """Slowness vector and unit displacement polarisation in ``(r, t, d)``.

    ``kind`` is ``'P'``, ``'SV'`` or ``'SH'``.  The polarisations follow one
    rule, applied identically up and down: P along the propagation direction,
    SH along ``+t``, and SV ``= t_hat x n_hat``.  Because the rule never
    changes, no interface matrix in this file can be out by a sign that has to
    be remembered rather than derived.
    """
    p = np.asarray(p, dtype=complex)
    eta = np.asarray(eta, dtype=complex)
    sz = eta if downgoing else -eta
    zero = np.zeros_like(p)
    s = np.stack([p, zero, sz], axis=-1)
    if kind == "P":
        n = np.sqrt(p ** 2 + sz ** 2)
        d = s / n[..., None]
    elif kind == "SV":
        # t_hat x n_hat with n_hat = s / |s|
        n = np.sqrt(p ** 2 + sz ** 2)
        d = np.stack([sz, zero, -p], axis=-1) / n[..., None]
    elif kind == "SH":
        d = np.stack([zero, np.ones_like(p), zero], axis=-1)
    else:
        raise ValueError(f"unknown wave type {kind!r}")
    return s, d


def traction_of(s, d, rho, vp, vs):
    """Traction on a horizontal plane, per unit ``-i omega A``.

    ``t_i = lambda delta_i3 (d.s) + mu (d_i s_3 + d_3 s_i)``, exactly the
    expression used for the free surface in
    :mod:`modules.mechanism.radiation`, extended to complex slowness so that
    evanescent waves and attenuation work.
    """
    s = np.asarray(s, dtype=complex)
    d = np.asarray(d, dtype=complex)
    mu = rho * vs ** 2
    lam = rho * vp ** 2 - 2.0 * mu
    dds = np.sum(d * s, axis=-1)
    t = mu[..., None] * (d * s[..., 2:3] + d[..., 2:3] * s)
    t = t + np.stack([np.zeros_like(dds), np.zeros_like(dds), lam * dds], axis=-1)
    return t


def _psv_state(kind: str, p, eta, downgoing: bool, rho, vp, vs):
    """``[u_r, u_z, t_r, t_z]`` of one P-SV plane wave at the interface."""
    s, d = plane_wave(kind, p, eta, downgoing)
    t = traction_of(s, d, rho, vp, vs)
    return np.stack([d[..., 0], d[..., 2], t[..., 0], t[..., 2]], axis=-1)


def _sh_state(p, eta, downgoing: bool, rho, vs):
    s, d = plane_wave("SH", p, eta, downgoing)
    mu = rho * vs ** 2
    # t_t = mu (d_t s_3 + d_3 s_t) = mu d_t s_3
    t = mu * d[..., 1] * s[..., 2]
    return np.stack([d[..., 1], t], axis=-1)


# ==========================================================================
#  Interface scattering
# ==========================================================================
def interface_psv(p, upper: Tuple[Any, Any, Any], lower: Tuple[Any, Any, Any]):
    """P-SV scattering matrices of one welded interface.

    Returns ``(RD, TD, RU, TU)``, each ``(..., 2, 2)`` with the wave order
    ``(P, SV)``.  ``RD`` and ``TD`` are for incidence from above (downgoing),
    ``RU`` and ``TU`` for incidence from below (upgoing).

    The 4x4 system solved is continuity of ``(u_r, u_z, t_r, t_z)``; the
    exponential factors are all unity at the interface, so the plane waves add
    as vectors and the boundary condition is literally a matrix equation.

    Sign convention.  An up-going wave is polarised along *its own* direction
    of propagation, like a down-going one.  With that choice the
    normal-incidence P reflection coefficient is ``(Z2 - Z1)/(Z1 + Z2)`` and
    the transmission ``2 Z1/(Z1 + Z2)``, and the SH reflection is
    ``(Zs1 - Zs2)/(Zs1 + Zs2)`` -- the P sign is the opposite of the one
    tabulated by authors who point the up-going polarisation the other way.
    Nothing here depends on which convention is chosen as long as it is used
    everywhere, which is why every polarisation in this module comes from the
    single rule in :func:`plane_wave`.
    """
    vp1, vs1, rho1 = upper
    vp2, vs2, rho2 = lower
    p = np.asarray(p, dtype=complex)
    shape = p.shape

    ea1 = vertical_slowness(vp1, p)
    eb1 = vertical_slowness(vs1, p)
    ea2 = vertical_slowness(vp2, p)
    eb2 = vertical_slowness(vs2, p)

    def st(kind, eta, down, medium):
        vp, vs, rho = medium
        return _psv_state(kind, p, eta, down,
                          np.broadcast_to(np.asarray(rho, dtype=complex), shape),
                          np.broadcast_to(np.asarray(vp, dtype=complex), shape),
                          np.broadcast_to(np.asarray(vs, dtype=complex), shape))

    up1_P = st("P", ea1, False, upper)
    up1_S = st("SV", eb1, False, upper)
    dn1_P = st("P", ea1, True, upper)
    dn1_S = st("SV", eb1, True, upper)
    up2_P = st("P", ea2, False, lower)
    up2_S = st("SV", eb2, False, lower)
    dn2_P = st("P", ea2, True, lower)
    dn2_S = st("SV", eb2, True, lower)

    # Downgoing incidence: unknowns (T_P, T_SV in 2, R_P, R_SV in 1)
    # T_P dn2_P + T_SV dn2_S - R_P up1_P - R_SV up1_S = incident
    A_down = np.stack([dn2_P, dn2_S, -up1_P, -up1_S], axis=-1)      # (..., 4, 4)
    b_down = np.stack([dn1_P, dn1_S], axis=-1)                       # (..., 4, 2)
    x = np.linalg.solve(A_down, b_down)
    TD = x[..., 0:2, :]
    RD = x[..., 2:4, :]

    # Upgoing incidence from below: unknowns (T_P, T_SV in 1, R_P, R_SV in 2)
    A_up = np.stack([up1_P, up1_S, -dn2_P, -dn2_S], axis=-1)
    b_up = np.stack([up2_P, up2_S], axis=-1)
    y = np.linalg.solve(A_up, b_up)
    TU = y[..., 0:2, :]
    RU = y[..., 2:4, :]

    return RD, TD, RU, TU


def interface_sh(p, upper: Tuple[Any, Any, Any], lower: Tuple[Any, Any, Any]):
    """SH scattering coefficients of one welded interface: ``(rd, td, ru, tu)``."""
    vp1, vs1, rho1 = upper
    vp2, vs2, rho2 = lower
    p = np.asarray(p, dtype=complex)
    shape = p.shape
    eb1 = vertical_slowness(vs1, p)
    eb2 = vertical_slowness(vs2, p)

    def st(eta, down, rho, vs):
        return _sh_state(p, eta, down,
                         np.broadcast_to(np.asarray(rho, dtype=complex), shape),
                         np.broadcast_to(np.asarray(vs, dtype=complex), shape))

    up1 = st(eb1, False, rho1, vs1)
    dn1 = st(eb1, True, rho1, vs1)
    up2 = st(eb2, False, rho2, vs2)
    dn2 = st(eb2, True, rho2, vs2)

    A = np.stack([dn2, -up1], axis=-1)                    # (..., 2, 2)
    x = np.linalg.solve(A, dn1[..., None])[..., 0]
    td, rd = x[..., 0], x[..., 1]

    A2 = np.stack([up1, -dn2], axis=-1)
    y = np.linalg.solve(A2, up2[..., None])[..., 0]
    tu, ru = y[..., 0], y[..., 1]
    return rd, td, ru, tu


# ==========================================================================
#  Free surface
# ==========================================================================
def free_surface_psv_operators(p, medium: Tuple[Any, Any, Any]):
    """``(R_free, W)`` for P-SV at the free surface.

    ``R_free`` is the 2x2 matrix that reflects an upgoing ``(P, SV)`` pair
    into a downgoing one; ``W`` maps the upgoing pair onto the surface
    displacement ``(u_radial, u_down)``.  Both follow from the single
    condition that the traction vanishes at ``z = 0``.
    """
    vp, vs, rho = medium
    p = np.asarray(p, dtype=complex)
    shape = p.shape
    ea = vertical_slowness(vp, p)
    eb = vertical_slowness(vs, p)

    def st(kind, eta, down):
        return _psv_state(kind, p, eta, down,
                          np.broadcast_to(np.asarray(rho, dtype=complex), shape),
                          np.broadcast_to(np.asarray(vp, dtype=complex), shape),
                          np.broadcast_to(np.asarray(vs, dtype=complex), shape))

    up_P, up_S = st("P", ea, False), st("SV", eb, False)
    dn_P, dn_S = st("P", ea, True), st("SV", eb, True)

    # traction of (incident up + reflected down) must vanish
    A = np.stack([dn_P[..., 2:4], dn_S[..., 2:4]], axis=-1)          # (..., 2, 2)
    b = np.stack([up_P[..., 2:4], up_S[..., 2:4]], axis=-1)          # (..., 2, 2)
    R_free = np.linalg.solve(A, -b)

    # surface displacement = up + R_free . down, in (u_r, u_z)
    up_disp = np.stack([up_P[..., 0:2], up_S[..., 0:2]], axis=-1)    # (..., 2, 2)
    dn_disp = np.stack([dn_P[..., 0:2], dn_S[..., 0:2]], axis=-1)
    W = up_disp + dn_disp @ R_free
    return R_free, W


def free_surface_sh_operators(p, medium):
    """SH free surface: reflection ``+1`` and a surface displacement of 2."""
    p = np.asarray(p, dtype=complex)
    one = np.ones_like(p)
    return one, 2.0 * one


# ==========================================================================
#  Stacking
# ==========================================================================
def _phase(eta, thickness_km, omega):
    """``exp(i omega eta h)`` for one traverse of a layer.

    ``omega`` may be complex: the wavenumber integration damps the
    integrand's poles by giving the frequency a small negative imaginary part
    (Bouchon 1981), and every phase in the recursion has to carry it.
    """
    return np.exp(1j * complex(omega) * np.asarray(eta) * float(thickness_km))


def _inv2(A):
    """Inverse of a stack of 2x2 matrices, without a LAPACK call per element."""
    a, b = A[..., 0, 0], A[..., 0, 1]
    c, d = A[..., 1, 0], A[..., 1, 1]
    det = a * d - b * c
    out = np.empty_like(A)
    out[..., 0, 0] = d / det
    out[..., 0, 1] = -b / det
    out[..., 1, 0] = -c / det
    out[..., 1, 1] = a / det
    return out


def reflection_below(stack: LayerStack, level: int, p, omega: float,
                     vp: np.ndarray, vs: np.ndarray, mode: str = "psv"):
    """Reflection response of everything below interface ``level``.

    ``level`` is the index of the layer whose top the downgoing wave is
    incident on, counted so that ``level = k`` means "the stack from the top
    of layer ``k`` downwards".  Returns a ``(..., 2, 2)`` matrix (P-SV) or a
    ``(...)`` scalar array (SH).

    Kennett's addition rule, applied from the half-space upwards::

        R_D(j) = E [ R_D^int + T_U^int R_D(j+1) (I - R_U^int R_D(j+1))^-1 T_D^int ] E

    with ``E`` the phase across layer ``j``.  Written this way the
    exponentials that grow are never formed: every term contains a product of
    a decaying phase with a bounded reflection, which is what makes the
    recursion stable at high frequency where a propagator-matrix formulation
    loses all its precision.
    """
    p = np.asarray(p, dtype=complex)
    n = stack.n_layers
    if mode == "psv":
        R = np.zeros(p.shape + (2, 2), dtype=complex)
        I2 = np.broadcast_to(np.eye(2, dtype=complex), p.shape + (2, 2))
    else:
        R = np.zeros(p.shape, dtype=complex)

    h = stack.thickness_km
    for j in range(n - 2, level - 1, -1):
        upper = (vp[j], vs[j], stack.rho_gcm3[j])
        lower = (vp[j + 1], vs[j + 1], stack.rho_gcm3[j + 1])
        if mode == "psv":
            RD, TD, RU, TU = interface_psv(p, upper, lower)
            M = I2 - RU @ R
            R = RD + TU @ R @ _inv2(M) @ TD
            ea = vertical_slowness(vp[j], p)
            eb = vertical_slowness(vs[j], p)
            E = np.zeros(p.shape + (2, 2), dtype=complex)
            E[..., 0, 0] = _phase(ea, h[j], omega)
            E[..., 1, 1] = _phase(eb, h[j], omega)
            R = E @ R @ E
        else:
            rd, td, ru, tu = interface_sh(p, upper, lower)
            R = rd + tu * R * td / (1.0 - ru * R)
            eb = vertical_slowness(vs[j], p)
            R = R * _phase(eb, h[j], omega) ** 2
    return R


def response_above(stack: LayerStack, level: int, p, omega: float,
                   vp: np.ndarray, vs: np.ndarray, mode: str = "psv"):
    """Reflection from above and transmission to the free surface.

    Returns ``(R_U, T_U, W)``: the matrix that reflects an upgoing wave at the
    top of layer ``level`` back down, the matrix that transmits it to just
    below the free surface, and the free-surface displacement operator there.

    Built from the surface downwards with the companion addition rule::

        R_U(AC) = R_U(BC) + T_D(BC) R_U(AB) (I - R_D(BC) R_U(AB))^-1 T_U(BC)
        T_U(AC) = T_U(AB) (I - R_D(BC) R_U(AB))^-1 T_U(BC)

    where ``AB`` is everything already accumulated above and ``BC`` is the
    next interface down.
    """
    p = np.asarray(p, dtype=complex)
    top_medium = (vp[0], vs[0], stack.rho_gcm3[0])
    h = stack.thickness_km

    if mode == "psv":
        I2 = np.broadcast_to(np.eye(2, dtype=complex), p.shape + (2, 2)).copy()
        R_free, W = free_surface_psv_operators(p, top_medium)
        RU = R_free
        TU = I2.copy()
        for j in range(0, level):
            ea = vertical_slowness(vp[j], p)
            eb = vertical_slowness(vs[j], p)
            E = np.zeros(p.shape + (2, 2), dtype=complex)
            E[..., 0, 0] = _phase(ea, h[j], omega)
            E[..., 1, 1] = _phase(eb, h[j], omega)
            # travel up through layer j
            RU = E @ RU @ E
            TU = TU @ E
            upper = (vp[j], vs[j], stack.rho_gcm3[j])
            lower = (vp[j + 1], vs[j + 1], stack.rho_gcm3[j + 1])
            RD_i, TD_i, RU_i, TU_i = interface_psv(p, upper, lower)
            M = _inv2(I2 - RD_i @ RU)
            TU_new = TU @ M @ TU_i
            RU_new = RU_i + TD_i @ RU @ M @ TU_i
            RU, TU = RU_new, TU_new
        return RU, TU, W

    r_free, w = free_surface_sh_operators(p, top_medium)
    RU = r_free
    TU = np.ones_like(p)
    for j in range(0, level):
        eb = vertical_slowness(vs[j], p)
        e = _phase(eb, h[j], omega)
        RU = RU * e ** 2
        TU = TU * e
        upper = (vp[j], vs[j], stack.rho_gcm3[j])
        lower = (vp[j + 1], vs[j + 1], stack.rho_gcm3[j + 1])
        rd_i, td_i, ru_i, tu_i = interface_sh(p, upper, lower)
        m = 1.0 / (1.0 - rd_i * RU)
        TU_new = TU * m * tu_i
        RU_new = ru_i + td_i * RU * m * tu_i
        RU, TU = RU_new, TU_new
    return RU, TU, w


# ==========================================================================
@dataclass
class SourceLevelResponse:
    """Everything needed to turn a source's radiation into surface motion."""

    RD: Any            # reflection of the stack below the source
    RU: Any            # reflection of the stack above (free surface included)
    TU: Any            # transmission from the source level to the surface
    W: Any             # free-surface displacement operator
    source_layer: int


def solve_stack(stack: LayerStack, source_depth_km: float, p, omega: float,
                reference_hz: float = 1.0, mode: str = "psv"
                ) -> SourceLevelResponse:
    """Assemble the reflection and transmission operators around the source.

    The stack is split at the source depth so that the source sits exactly on
    an interface; the inserted interface has no contrast and therefore no
    effect, which is checked in the test suite.
    """
    s = stack.split_at(float(source_depth_km))
    level = int(np.argmin(np.abs(s.top_km - float(source_depth_km))))
    vp, vs = s.complex_velocities(omega, reference_hz)
    RD = reflection_below(s, level, p, omega, vp, vs, mode)
    RU, TU, W = response_above(s, level, p, omega, vp, vs, mode)
    return SourceLevelResponse(RD=RD, RU=RU, TU=TU, W=W, source_layer=level)
