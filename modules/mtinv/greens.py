"""
================================================================================
 greens.py  --  Green's functions for a layered half-space by wavenumber
                integration
================================================================================

The forward problem of the Moment Tensor module: given the velocity model the
event was located in, what does a point moment tensor at depth look like on a
three-component seismometer at the free surface, at all frequencies, complete
with the surface waves and the near-field terms that a ray-theoretical
calculation cannot produce?

The method
----------
Discrete wavenumber integration (Bouchon 1981) with Kennett's reflection
matrices (:mod:`modules.mtinv.propagator`) for the layer response.  Written in
Cartesian horizontal wavenumber, which makes the source terms trivial, and
then reduced to Bessel functions exactly.

*The source.*  Starting from the Weyl plane-wave expansion of
``exp(i k R)/R``, every spatial derivative in the whole-space Green's tensor
becomes a multiplication, and the whole-space displacement of a moment tensor
collapses to

    u_i = 1/(8 pi^2 rho) INT d2k [ (w/a^3) F^P(n_a) n_a,i E_a / nu_a
                                 + (w/b^3) F^S_i(n_b)       E_b / nu_b ]

with ``n_c = (kx, ky, sigma nu_c) c / w`` the (generally complex) propagation
direction, ``F^P = n.M.n`` and ``F^S = M n - F^P n`` the *same* radiation
coefficients as :mod:`modules.mechanism.radiation`, and ``sigma = +-1`` for
the down- and up-going halves.  So the source is nothing more than the
far-field radiation pattern evaluated at complex angles -- which is both a
pleasant simplification and a strong check, because the identical expression
appears in the focal-mechanism module.

*The propagation.*  The up-going radiation ``S_U`` and down-going ``S_D`` are
combined with the reflection response of the stack below the source
(``R_D``), the reflection from everything above including the free surface
(``R_U``) and the transmission to the surface (``T_U``):

    U = (I - R_D R_U)^-1 (S_U + R_D S_D)
    u_surface = W T_U U

which sums every reverberation exactly, without ever forming a growing
exponential.

*The azimuthal integral.*  The integrand's dependence on the azimuth of the
wavenumber vector is a trigonometric polynomial of degree three (two from
rotating the moment tensor into the wavenumber's own frame, one from rotating
the displacement back).  It is therefore reduced **exactly** rather than
approximately: the integrand is evaluated at 16 equally spaced azimuths, an
FFT gives its Fourier coefficients to machine precision, and each
``exp(i m psi)`` is mapped to ``i^m J_m(k r) exp(i m phi)``.  No derivation of
azimuthal source coefficients is needed, and none can therefore be wrong.

*Poles.*  The Rayleigh pole sits on the real wavenumber axis for a perfectly
elastic medium.  The frequency is given a small negative imaginary part
(Bouchon's device), which moves every pole off the path; the resulting time
series is multiplied by ``exp(+eps t)`` to undo it.  The same device
suppresses the time-domain wrap-around of the periodic wavenumber sum.

Validation
----------
With one layer and the free surface switched off, this code must reproduce
:mod:`modules.mtinv.wholespace` -- the exact closed-form solution -- to many
digits.  That single test exercises the source terms, the plane-wave
bookkeeping, the azimuthal reduction and the wavenumber integration at once.
``test_greens.py`` runs it, and then adds the layered checks: an interface
with no contrast must change nothing, the first arrival must match the
ray-theoretical travel time from the location engine, and reciprocity must
hold.

References
----------
Bouchon, M. (1981). *BSSA* 71, 959-971; Bouchon, M. (2003). *Pure appl.
    geophys.* 160, 445-465.
Kennett, B.L.N. (1983). *Seismic Wave Propagation in Stratified Media*.
Mueller, G. (1985). The reflectivity method: a tutorial. *J. Geophys.* 58,
    153-174.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .propagator import (
    LayerStack, free_surface_psv_operators, free_surface_sh_operators,
    plane_wave, reflection_below, response_above, vertical_slowness,
)

__all__ = [
    "GreensConfig", "GreensResult", "basis_tensors", "greens_spectrum",
    "greens_time", "voigt_index", "UNIT_SCALE",
]

_EPS = 1.0e-30

#: Multiplier that turns the km / (g cm^-3) result into metres for a moment
#: given in N m.  See the note in :func:`greens_spectrum`.
UNIT_SCALE = 1.0e-15

#: Order of the six independent moment-tensor components used everywhere in
#: this module and in the inversion: ``(M11, M22, M33, M12, M13, M23)`` in NED.
VOIGT_LABELS = ("Mnn", "Mee", "Mdd", "Mne", "Mnd", "Med")


def voigt_index() -> Tuple[str, ...]:
    return VOIGT_LABELS


def basis_tensors() -> np.ndarray:
    """The six unit moment tensors, shape ``(6, 3, 3)``, in NED."""
    B = np.zeros((6, 3, 3))
    for n, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        B[n, i, j] = 1.0
        B[n, j, i] = 1.0
    return B


# ==========================================================================
@dataclass
class GreensConfig:
    """Numerical parameters of the wavenumber integration.

    The defaults are set for regional moment-tensor work: a 204.8 s record at
    5 samples per second, usable to about 1 Hz, which covers the 0.02-0.1 Hz
    band a regional full-waveform inversion is normally run in with a wide
    margin.
    """

    nt: int = 1024
    dt: float = 0.2
    f_max_hz: float = 1.0
    #: Spatial periodicity of the discrete wavenumber sum, km.  Must exceed
    #: the largest source-receiver distance by enough that the periodic images
    #: arrive after the end of the record; ``None`` sets it from the
    #: geometry and the record length.
    length_km: Optional[float] = None
    #: Multiplier on the propagating wavenumber limit ``omega / vs_min``.  The
    #: evanescent tail beyond it carries the near-field and static terms.
    kmax_factor: float = 2.0
    #: Extra wavenumber range for the evanescent terms, as a multiple of
    #: ``1 / source depth``.
    kmax_evanescent: float = 14.0
    n_azimuth: int = 16
    #: Imaginary part of the frequency, in units of ``1 / record length``.
    damping: float = 2.0
    free_surface: bool = True
    reference_hz: float = 1.0
    q_p: Optional[Sequence[float]] = None
    q_s: Optional[Sequence[float]] = None
    #: Shift the source up by this much when it would land exactly on a
    #: physical interface, where the radiation is ambiguous.
    interface_nudge_km: float = 0.01

    def to_dict(self) -> Dict[str, Any]:
        return {k: (list(v) if isinstance(v, (list, tuple, np.ndarray)) else v)
                for k, v in self.__dict__.items()}


@dataclass
class GreensResult:
    """Green's functions for one source depth and a set of receivers."""

    #: shape ``(n_receiver, 6, n_freq, 3)`` -- displacement spectrum in NED per
    #: unit moment spectrum, in the numpy FFT sign convention.
    spectra: np.ndarray
    frequencies: np.ndarray
    distances_km: np.ndarray
    azimuths_deg: np.ndarray
    source_depth_km: float
    config: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_receiver(self) -> int:
        return int(self.spectra.shape[0])

    def to_time(self, moment_history=None) -> np.ndarray:
        """Time series, shape ``(n_receiver, 6, nt, 3)``.

        ``moment_history`` is the source's **moment** ``M(t)`` (not the moment
        rate) sampled at ``dt``, normally rising from 0 to 1 so that the
        result is per unit moment.  ``None`` gives the response to a unit
        impulse in moment, which is rarely meaningful physically but is the
        cleanest thing to look at.

        The source is deliberately taken in the *time* domain rather than as a
        spectrum, because the wavenumber integration evaluated the Green's
        functions at a complex frequency ``omega - i eps`` (Bouchon's device
        for moving the poles off the integration path).  A convolution is only
        consistent if the source is evaluated at the same complex frequency,
        which means transforming ``M(t) exp(-eps t)`` and not ``M(t)``.
        Multiplying by an ordinary spectrum instead leaves an
        ``exp(eps t_arrival)`` error that looks exactly like a mis-scaled
        Green's function -- it is the one mistake in this method that does not
        announce itself -- so the damping is applied here where the caller
        cannot forget it.
        """
        nt = int(self.config.get("nt", 2 * (self.frequencies.size - 1)))
        dt = float(self.config.get("dt", 1.0))
        eps = float(self.config.get("eps", 0.0))
        t = np.arange(nt) * dt
        S = self.spectra
        if moment_history is not None:
            m = np.asarray(moment_history, dtype=float).ravel()
            if m.size != nt:
                raise ValueError(f"moment history must have {nt} samples")
            Mw = np.fft.rfft(m * np.exp(-eps * t))
            S = S * Mw[None, None, :, None]
        out = np.fft.irfft(S, n=nt, axis=2)
        if eps:
            out = out * np.exp(eps * t)[None, None, :, None]
        return out


# ==========================================================================
def _rotation(psi: float) -> np.ndarray:
    """NED -> (radial, transverse, down) for a wavenumber azimuth ``psi``."""
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _source_amplitudes(Mloc: np.ndarray, p: np.ndarray, vp_s: complex,
                       vs_s: complex, rho_s: float):
    """Up- and down-going P, SV and SH radiation of the source.

    ``Mloc`` has shape ``(n_basis, 3, 3)`` in the local ``(r, t, d)`` frame;
    ``p`` is the horizontal slowness grid.  Returns four arrays of shape
    ``(n_basis, n_k)``: ``(A_P_up, A_SV_up, A_SH_up)`` and the same going
    down, packaged as ``(S_U_psv, S_U_sh, S_D_psv, S_D_sh)`` with the P-SV
    parts stacked on a trailing axis of length 2.
    """
    eta_a = _nonzero(vertical_slowness(vp_s, p))
    eta_b = _nonzero(vertical_slowness(vs_s, p))

    out = {}
    for name, down in (("up", False), ("down", True)):
        _sa, dP = plane_wave("P", p, eta_a, down)            # (n_k, 3) unit
        _sb, dSV = plane_wave("SV", p, eta_b, down)
        _sc, dSH = plane_wave("SH", p, eta_b, down)
        nP = dP                                              # P polarisation = direction
        nS = plane_wave("P", p, eta_b, down)[1]              # S propagation direction
        # F^P = n . M . n ;  F^S = M n - F^P n
        FP = np.einsum("ki,bij,kj->bk", nP, Mloc, nP)
        Mn = np.einsum("bij,kj->bki", Mloc, nS)
        FPs = np.einsum("bki,ki->bk", Mn, nS)
        FS = Mn - FPs[..., None] * nS[None, :, :]
        A_P = FP / (8.0 * math.pi ** 2 * rho_s * vp_s ** 3 * eta_a)[None, :]
        pref_s = 1.0 / (8.0 * math.pi ** 2 * rho_s * vs_s ** 3 * eta_b)
        A_SV = np.einsum("bki,ki->bk", FS, dSV) * pref_s[None, :]
        A_SH = np.einsum("bki,ki->bk", FS, dSH) * pref_s[None, :]
        out[name] = (np.stack([A_P, A_SV], axis=-1), A_SH)
    return out["up"][0], out["up"][1], out["down"][0], out["down"][1]


def _nonzero(eta, floor: float = 1e-12):
    """Keep the vertical slowness away from exactly zero.

    ``eta`` vanishes at the grazing wavenumber ``k = omega / c``.  The
    integrand has an integrable square-root singularity there, but the
    quadrature must not evaluate ``1/0``; nudging it into the upper half
    plane by a number far below the sampling interval leaves the integral
    unchanged and removes the division by zero.  With the damped frequency
    the case never arises in the first place -- this is a guard for the
    undamped configuration used in testing.
    """
    eta = np.asarray(eta)
    small = np.abs(eta) < floor
    return np.where(small, eta + 1j * floor, eta)


def _inv2(A):
    a, b = A[..., 0, 0], A[..., 0, 1]
    c, d = A[..., 1, 0], A[..., 1, 1]
    det = a * d - b * c
    out = np.empty_like(A)
    out[..., 0, 0] = d / det
    out[..., 0, 1] = -b / det
    out[..., 1, 0] = -c / det
    out[..., 1, 1] = a / det
    return out


# ==========================================================================
def greens_spectrum(stack: LayerStack, source_depth_km: float,
                    distances_km: Sequence[float],
                    azimuths_deg: Sequence[float],
                    config: Optional[GreensConfig] = None,
                    progress=None) -> GreensResult:
    """Green's functions at the free surface for one source depth.

    Parameters
    ----------
    stack
        The layered model; build it with
        :meth:`~modules.mtinv.propagator.LayerStack.from_model` from the
        velocity model the event was located in.
    source_depth_km, distances_km, azimuths_deg
        The source depth and, per receiver, the epicentral distance and the
        azimuth from the source to the receiver (degrees clockwise from
        North) -- exactly what
        :func:`modules.mechanism.geometry.compute_ray_geometry` reports.

    Returns
    -------
    :class:`GreensResult` whose ``spectra`` are in the ``numpy.fft`` sign
    convention, ready to be multiplied by a source spectrum and inverse
    transformed.
    """
    cfg = config or GreensConfig()
    r = np.atleast_1d(np.asarray(distances_km, dtype=float))
    phi = np.radians(np.atleast_1d(np.asarray(azimuths_deg, dtype=float)))
    n_rec = r.size

    if cfg.q_p is not None:
        stack = LayerStack(stack.top_km, stack.vp_kms, stack.vs_kms,
                           stack.rho_gcm3, np.asarray(cfg.q_p, dtype=float),
                           np.asarray(cfg.q_s if cfg.q_s is not None else cfg.q_p,
                                      dtype=float), stack.name)

    # ---- the source must sit on an interface, but not on a real one -------
    zs = float(source_depth_km)
    real_interfaces = stack.top_km[1:]
    if real_interfaces.size and np.any(np.abs(real_interfaces - zs) < 1e-6):
        zs = zs - abs(cfg.interface_nudge_km)
    work = stack.split_at(zs)
    level = int(np.argmin(np.abs(work.top_km - zs)))

    # ---- frequency and wavenumber grids -----------------------------------
    nt, dt = int(cfg.nt), float(cfg.dt)
    freqs = np.fft.rfftfreq(nt, dt)
    n_f = freqs.size
    f_max = min(float(cfg.f_max_hz), freqs[-1])
    eps = float(cfg.damping) / (nt * dt)

    vs_min = float(np.min(stack.vs_kms))
    length = cfg.length_km
    if length is None:
        # Periodic images must arrive after the record ends.
        length = max(2.0 * float(np.max(r)) + vs_min * nt * dt, 4.0 * float(np.max(r)) + 50.0)
    dk = 2.0 * math.pi / float(length)
    k_max = max(cfg.kmax_factor * 2.0 * math.pi * f_max / vs_min,
                cfg.kmax_evanescent / max(abs(zs), 0.5))
    n_k = int(math.ceil(k_max / dk))
    k = (np.arange(n_k) + 0.5) * dk            # offset avoids k = 0 exactly

    # ---- Bessel tables, computed once for every frequency -----------------
    from scipy.special import jv
    orders = np.arange(-3, 4)
    J = np.empty((n_rec, orders.size, n_k))
    for a in range(n_rec):
        for m_i, m in enumerate(orders):
            J[a, m_i, :] = jv(int(m), k * r[a])
    phase_m = np.exp(1j * orders[None, :] * phi[:, None])          # (n_rec, 7)
    i_pow = (1j) ** orders                                          # (7,)

    # ---- azimuth sampling --------------------------------------------------
    n_psi = int(cfg.n_azimuth)
    psis = 2.0 * math.pi * np.arange(n_psi) / n_psi
    B = basis_tensors()
    Mloc = np.empty((n_psi, 6, 3, 3))
    Rot = np.empty((n_psi, 3, 3))
    for a, psi in enumerate(psis):
        Rm = _rotation(psi)
        Rot[a] = Rm
        Mloc[a] = np.einsum("ip,bpq,jq->bij", Rm, B, Rm)

    spectra = np.zeros((n_rec, 6, n_f, 3), dtype=complex)
    rho_s = float(work.rho_gcm3[level])

    n_done = 0
    for fi, f in enumerate(freqs):
        if f <= 0.0 or f > f_max:
            continue
        # Sign of the damping.  In the physics convention used throughout
        # this module, U(omega_r + i eps) is the transform of u(t) exp(-eps t)
        # -- so a *positive* imaginary part is the one that damps the time
        # series, suppresses the periodic images of the discrete wavenumber
        # sum, and moves the Rayleigh pole off the integration path.  With
        # the opposite sign everything still runs and the answer is wrong by
        # exp(2 eps t), which is why ``to_time`` and this line are written
        # together and tested against the analytic whole space.
        omega = 2.0 * math.pi * f + 1j * eps
        vp_c, vs_c = work.complex_velocities(omega, cfg.reference_hz)
        p = k / omega                                   # complex slowness grid

        RD = reflection_below(work, level, p, omega, vp_c, vs_c, "psv")
        rd_sh = reflection_below(work, level, p, omega, vp_c, vs_c, "sh")
        if cfg.free_surface:
            RU, TU, W = response_above(work, level, p, omega, vp_c, vs_c, "psv")
            ru_sh, tu_sh, w_sh = response_above(work, level, p, omega,
                                                vp_c, vs_c, "sh")
        else:
            # No free surface: nothing above reflects, the wave simply
            # propagates up through the layers, and the "receiver operator"
            # is the polarisation of the up-going waves themselves.  This is
            # the configuration that must reproduce the whole space exactly.
            RU = np.zeros(p.shape + (2, 2), dtype=complex)
            TU = np.broadcast_to(np.eye(2, dtype=complex), p.shape + (2, 2)).copy()
            h = work.thickness_km
            for j in range(0, level):
                ea = vertical_slowness(vp_c[j], p)
                eb = vertical_slowness(vs_c[j], p)
                TU[..., 0, 0] *= np.exp(1j * omega * ea * h[j])
                TU[..., 1, 1] *= np.exp(1j * omega * eb * h[j])
            ea0 = vertical_slowness(vp_c[0], p)
            eb0 = vertical_slowness(vs_c[0], p)
            _s, dP = plane_wave("P", p, ea0, False)
            _s, dSV = plane_wave("SV", p, eb0, False)
            W = np.stack([np.stack([dP[..., 0], dP[..., 2]], axis=-1),
                          np.stack([dSV[..., 0], dSV[..., 2]], axis=-1)], axis=-1)
            ru_sh = np.zeros(p.shape, dtype=complex)
            tu_sh = np.ones(p.shape, dtype=complex)
            for j in range(0, level):
                eb = vertical_slowness(vs_c[j], p)
                tu_sh = tu_sh * np.exp(1j * omega * eb * h[j])
            w_sh = np.ones(p.shape, dtype=complex)

        I2 = np.broadcast_to(np.eye(2, dtype=complex), p.shape + (2, 2))
        Minv = _inv2(I2 - RD @ RU)
        denom_sh = 1.0 / (1.0 - rd_sh * ru_sh)

        # integrand sampled at the azimuths: (n_psi, 6, n_k, 3) in NED
        g = np.empty((n_psi, 6, n_k, 3), dtype=complex)
        for a in range(n_psi):
            S_U, S_U_sh, S_D, S_D_sh = _source_amplitudes(
                Mloc[a], p, vp_c[level], vs_c[level], rho_s)
            rhs = S_U + np.einsum("kij,bkj->bki", RD, S_D)
            U = np.einsum("kij,bkj->bki", Minv, rhs)
            at_surface = np.einsum("kij,bkj->bki", TU, U)
            u_rz = np.einsum("kij,bkj->bki", W, at_surface)      # (6, n_k, 2)
            u_sh = (S_U_sh + rd_sh[None, :] * S_D_sh) * denom_sh[None, :]
            u_t = u_sh * tu_sh[None, :] * w_sh[None, :]
            ur, uz = u_rz[..., 0], u_rz[..., 1]
            c, s = math.cos(psis[a]), math.sin(psis[a])
            g[a, ..., 0] = ur * c - u_t * s          # North
            g[a, ..., 1] = ur * s + u_t * c          # East
            g[a, ..., 2] = uz                         # Down

        # exact azimuthal reduction: Fourier coefficients of a trigonometric
        # polynomial, obtained by FFT over the sampled azimuths
        C = np.fft.fft(g, axis=0) / n_psi                    # (n_psi, 6, n_k, 3)
        c_m = np.stack([C[m % n_psi] for m in orders], axis=0)   # (7, 6, n_k, 3)

        # INT dpsi f(psi) exp(i k r cos(psi - phi)) = 2 pi SUM_m c_m i^m
        # J_m(k r) exp(i m phi); the 2 pi is folded into `weight` together
        # with the k dk of the polar area element.
        weight = k * dk
        for a in range(n_rec):
            coef = i_pow * phase_m[a]                       # (7,)
            spectra[a, :, fi, :] = 2.0 * math.pi * np.einsum(
                "m,mbkc,mk,k->bc", coef, c_m, J[a], weight)

        n_done += 1
        if progress and n_done % 10 == 0:
            progress(fi, n_f, f"wavenumber integration, {f:.3f} Hz")

    # Units.  Everything above is in the application's usual km, km/s and
    # g/cm^3, with the moment dimensionless (the basis tensors) so that the
    # caller multiplies by a moment spectrum in N m s.  Converting that
    # combination to metres costs one fixed factor:
    #     rho -> 1e3 kg/m^3, c -> 1e3 m/s, r -> 1e3 m
    # and  u ~ 1/(rho c^3 r)  therefore picks up 1e-3 * 1e-9 * 1e-3 = 1e-15.
    spectra = spectra * UNIT_SCALE

    # physics convention -> numpy.fft convention
    spectra = np.conj(spectra)

    return GreensResult(
        spectra=spectra, frequencies=freqs, distances_km=r,
        azimuths_deg=np.degrees(phi), source_depth_km=float(source_depth_km),
        config={**cfg.to_dict(), "length_km": float(length), "dk": float(dk),
                "n_k": int(n_k), "k_max": float(k[-1]), "eps": float(eps),
                "source_level": int(level), "source_depth_used_km": float(zs)},
        diagnostics={"n_frequencies": int(n_done), "n_layers": int(work.n_layers),
                     "vs_min_kms": vs_min},
    )


def greens_time(result: GreensResult, moment_history=None) -> np.ndarray:
    """Convenience wrapper for :meth:`GreensResult.to_time`."""
    return result.to_time(moment_history)
