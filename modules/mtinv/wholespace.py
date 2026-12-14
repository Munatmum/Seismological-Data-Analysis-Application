"""
================================================================================
 wholespace.py  --  Exact elastodynamic Green's functions for a whole space
================================================================================

The reference solution against which everything else in this module is
checked.  A homogeneous unbounded elastic medium is the one case where the
displacement from a point moment tensor is known in closed form, near field
and all, so it is the definitive check for a layered-medium code: if the
wavenumber-integration engine in :mod:`modules.mtinv.greens` is given a model
with one layer and does not reproduce these formulas to many digits, it is
wrong, and no amount of agreement with another approximate code would reveal
it.

Two independent derivations are implemented on purpose.

**Frequency domain.**  From the Green's tensor

    G_ij = 1/(4 pi rho omega^2) [ k_b^2 delta_ij g_b - d_i d_j (g_a - g_b) ]
    g_c  = exp(i k_c R) / R,      k_c = omega / c

with the displacement of a moment-tensor source ``u_i = M_jk dG_ij/dxi_k
= -M_jk d_k G_ij``.  The spatial derivatives are written out analytically to
third order; ``test_wholespace.py`` checks them against finite differences.

**Time domain.**  Aki & Richards (2002) eq. (4.29), generalised from the
double couple to an arbitrary moment tensor:

    u_n = 1/(4 pi rho)     (15 g_n g_p g_q - 3 g_n d_pq - 3 g_p d_nq - 3 g_q d_np)
          r^-4 INT_{r/a}^{r/b} tau M_pq(t - tau) dtau            near field
        + 1/(4 pi rho a^2) (6 g_n g_p g_q - g_n d_pq - g_p d_nq - g_q d_np)
          r^-2 M_pq(t - r/a)                                     intermediate P
        - 1/(4 pi rho b^2) (6 g_n g_p g_q - g_n d_pq - g_p d_nq - 2 g_q d_np)
          r^-2 M_pq(t - r/b)                                     intermediate S
        + 1/(4 pi rho a^3) g_n g_p g_q  r^-1 Mdot_pq(t - r/a)     far P
        - 1/(4 pi rho b^3) (g_n g_p - d_np) g_q r^-1 Mdot_pq(t - r/b)  far S

(``g`` here is the direction cosine, ``d`` the Kronecker delta).  The two
implementations share no code, and the test suite requires them to agree.

Units: SI throughout inside this file -- metres, seconds, kg/m^3, N m.  The
public helpers accept the application's usual km and g/cm^3 and convert.

References
----------
Aki, K. & Richards, P.G. (2002). *Quantitative Seismology*, 2nd ed.,
    eqs. (4.23), (4.29), (4.32).
Jost, M.L. & Herrmann, R.B. (1989). *SRL* 60, 37-57.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "green_derivatives", "wholespace_spectrum", "wholespace_time",
    "aki_richards_double_couple", "ricker", "brune_moment_rate",
    "triangle_moment_rate", "cumulative_moment",
]

_EPS = 1.0e-30


# ==========================================================================
#  Derivatives of  g = exp(i k R) / R
# ==========================================================================
def green_derivatives(gamma: np.ndarray, R: float, k: complex
                      ) -> Tuple[complex, np.ndarray, np.ndarray, np.ndarray]:
    """``g`` and its first three spatial derivatives at one point.

    Parameters
    ----------
    gamma
        Unit vector from the source to the receiver, ``(x - xi)/R``.
    R
        Distance, metres.
    k
        Complex wavenumber ``omega / c`` (complex when attenuation is applied).

    Returns
    -------
    ``(g, dg_i, dg_ij, dg_ijk)`` with shapes ``()``, ``(3,)``, ``(3, 3)`` and
    ``(3, 3, 3)``.

    The expressions are obtained by repeated application of
    ``d_i R = gamma_i`` and ``d_i gamma_j = (delta_ij - gamma_i gamma_j) / R``;
    nothing is transcribed from a reference, and the finite-difference test is
    what proves them.
    """
    g0 = np.exp(1j * k * R) / R
    gam = np.asarray(gamma, dtype=float)
    I3 = np.eye(3)

    A = 1j * k / R - 1.0 / R ** 2
    B = -k ** 2 - 3j * k / R + 3.0 / R ** 2
    dA = -1j * k / R ** 2 + 2.0 / R ** 3
    dB = 3j * k / R ** 2 - 6.0 / R ** 3
    c1 = 1j * k - 1.0 / R

    d1 = g0 * c1 * gam
    d2 = g0 * (I3 * A + np.outer(gam, gam) * B)

    # third derivative, index order (i, j, k)
    gg = np.outer(gam, gam)
    d3 = np.zeros((3, 3, 3), dtype=complex)
    term_a = np.einsum("k,ij->ijk", gam, I3 * A + gg * B) * c1
    term_b = np.einsum("ij,k->ijk", I3, gam) * dA
    term_c = np.einsum("ij,k->ijk", gg, gam) * dB
    # B/R * [ (delta_ik - gamma_i gamma_k) gamma_j + gamma_i (delta_jk - gamma_j gamma_k) ]
    t1 = np.einsum("ik,j->ijk", I3, gam) - np.einsum("i,k,j->ijk", gam, gam, gam)
    t2 = np.einsum("i,jk->ijk", gam, I3) - np.einsum("i,j,k->ijk", gam, gam, gam)
    term_d = (B / R) * (t1 + t2)
    d3 = g0 * (term_a + term_b + term_c + term_d)

    return g0, d1, d2, d3


# ==========================================================================
#  Frequency domain
# ==========================================================================
def wholespace_spectrum(M: np.ndarray, receiver: Sequence[float],
                        source: Sequence[float], omega: np.ndarray,
                        vp: float, vs: float, rho: float,
                        q_p: Optional[float] = None,
                        q_s: Optional[float] = None,
                        reference_frequency_hz: float = 1.0) -> np.ndarray:
    """Displacement spectrum of a point moment tensor in a whole space.

    All coordinates in metres (NED), velocities in m/s, density in kg/m^3,
    ``M`` in N m.  The returned array has shape ``(len(omega), 3)`` and is the
    displacement per unit moment-rate spectrum -- that is, the source time
    function is *not* applied; multiply by ``M(omega)`` (the moment spectrum)
    to get displacement, because ``M`` here carries the tensor's shape and
    amplitude but not its time history.

    Attenuation, when ``q_p``/``q_s`` are given, enters as a complex velocity
    with the causal Futterman/Kjartansson logarithmic dispersion

        c(omega) = c(omega_ref) [1 + ln(omega/omega_ref) / (pi Q)] (1 + i/(2Q))

    so the pulse is both attenuated and dispersed; using a real velocity with
    an ``exp(-pi f t / Q)`` factor instead would be non-causal and would put
    energy before the arrival.
    """
    M = np.asarray(M, dtype=float)
    r = np.asarray(receiver, dtype=float) - np.asarray(source, dtype=float)
    R = float(np.linalg.norm(r))
    if R < 1e-6:
        raise ValueError("receiver and source coincide")
    gam = r / R

    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    out = np.zeros((omega.size, 3), dtype=complex)
    w_ref = 2.0 * math.pi * float(reference_frequency_hz)

    for n, w in enumerate(omega):
        if abs(w) < 1e-12:
            continue
        a = _complex_velocity(vp, w, q_p, w_ref)
        b = _complex_velocity(vs, w, q_s, w_ref)
        # Sign convention.  The derivations above are written for
        # ``g = exp(+ikR)/R``, which is the outgoing wave under the physics
        # convention ``u(t) = INT U(w) exp(-iwt) dw``.  ``numpy.fft.irfft``
        # uses the opposite sign, so the wavenumber is negated here: the wave
        # then leaves the source rather than arriving at it, and a synthetic
        # built by irfft has its P arrival at +R/alpha instead of -R/alpha.
        # Getting this backwards produces a series that looks perfectly
        # reasonable and is time reversed, which is why the test suite checks
        # that nothing arrives before the P time.
        ka = -w / a
        kb = -w / b

        _ga, _d1a, _d2a, d3a = green_derivatives(gam, R, ka)
        gb, d1b, _d2b, d3b = green_derivatives(gam, R, kb)

        # u_i = -M_jk d_k G_ij ,  G_ij = 1/(4 pi rho w^2) [kb^2 dij gb
        #                                                  - d_i d_j (ga - gb)]
        # so   d_k G_ij = 1/(4 pi rho w^2) [kb^2 dij d_k gb
        #                                   - d_i d_j d_k (ga - gb)]
        pref = 1.0 / (4.0 * math.pi * rho * w ** 2)
        dG = (kb ** 2 * np.einsum("ij,k->ijk", np.eye(3), d1b)
              - (d3a - d3b)) * pref
        out[n, :] = -np.einsum("jk,ijk->i", M, dG)

    return out


def _complex_velocity(c: float, omega: float, q: Optional[float],
                      omega_ref: float) -> complex:
    if not q or not np.isfinite(q) or q <= 0:
        return complex(c, 0.0)
    w = abs(float(omega))
    if w < 1e-12:
        return complex(c, 0.0)
    # Kjartansson / Futterman logarithmic dispersion plus the imaginary part
    # that produces the decay.  With the negated wavenumber above, a positive
    # imaginary part of the velocity gives exp(-|k| R) attenuation.
    disp = 1.0 + math.log(w / max(omega_ref, 1e-12)) / (math.pi * float(q))
    return complex(c * disp, 0.0) * (1.0 + 0.5j / float(q))


# ==========================================================================
#  Time domain -- Aki & Richards (4.29)
# ==========================================================================
def wholespace_time(M: np.ndarray, receiver: Sequence[float],
                    source: Sequence[float], moment_rate: np.ndarray,
                    dt: float, vp: float, vs: float, rho: float,
                    terms: str = "all") -> Dict[str, np.ndarray]:
    """Displacement time series from Aki & Richards eq. (4.29).

    ``moment_rate`` is ``dM/dt`` sampled at ``dt``, normalised so that its
    integral is 1; the tensor ``M`` carries the moment.  Coordinates in metres,
    velocities in m/s, density in kg/m^3.

    ``terms`` selects which of the five contributions to include -- ``'all'``,
    ``'far'``, ``'near'``, ``'intermediate'`` -- which is what makes it
    possible to show an analyst *why* a near-source synthetic does not look
    like a far-field one.

    Returns a dictionary with the total and each separate term, all of shape
    ``(n_samples, 3)`` in the same NED frame as ``M``.
    """
    M = np.asarray(M, dtype=float)
    r = np.asarray(receiver, dtype=float) - np.asarray(source, dtype=float)
    R = float(np.linalg.norm(r))
    gam = r / R
    n = int(np.asarray(moment_rate).size)
    mdot = np.asarray(moment_rate, dtype=float).ravel()
    mom = cumulative_moment(mdot, dt)          # the moment history M(t)

    I3 = np.eye(3)
    ggg = np.einsum("n,p,q->npq", gam, gam, gam)
    gd_pq = np.einsum("n,pq->npq", gam, I3)
    gd_nq = np.einsum("p,nq->npq", gam, I3)
    gd_np = np.einsum("q,np->npq", gam, I3)

    A_near = 15.0 * ggg - 3.0 * gd_pq - 3.0 * gd_nq - 3.0 * gd_np
    A_ip = 6.0 * ggg - gd_pq - gd_nq - gd_np
    A_is = -(6.0 * ggg - gd_pq - gd_nq - 2.0 * gd_np)
    A_fp = ggg
    A_fs = -(ggg - gd_np)

    cn = np.einsum("pq,npq->n", M, A_near)
    cip = np.einsum("pq,npq->n", M, A_ip)
    cis = np.einsum("pq,npq->n", M, A_is)
    cfp = np.einsum("pq,npq->n", M, A_fp)
    cfs = np.einsum("pq,npq->n", M, A_fs)

    ta, tb = R / vp, R / vs
    ia, ib = ta / dt, tb / dt

    near = np.zeros((n, 3))
    if terms in ("all", "near"):
        # INT_{R/a}^{R/b} tau M(t - tau) dtau, evaluated by direct quadrature
        # on the sample grid.  The integrand is smooth, so the trapezium rule
        # at the data sampling is enough; the test suite checks convergence.
        n_tau = max(8, int(math.ceil((tb - ta) / dt)) + 1)
        taus = np.linspace(ta, tb, n_tau)
        w = np.gradient(taus)
        acc = np.zeros(n)
        for tau, wt in zip(taus, w):
            acc += wt * tau * _shift(mom, tau / dt)
        near = np.outer(acc, np.zeros(3))
        near = (cn[None, :] * acc[:, None]) / (4.0 * math.pi * rho * R ** 4)

    ip = np.zeros((n, 3))
    if terms in ("all", "intermediate"):
        ip = (cip[None, :] * _shift(mom, ia)[:, None]) \
            / (4.0 * math.pi * rho * vp ** 2 * R ** 2)
    is_ = np.zeros((n, 3))
    if terms in ("all", "intermediate"):
        is_ = (cis[None, :] * _shift(mom, ib)[:, None]) \
            / (4.0 * math.pi * rho * vs ** 2 * R ** 2)

    fp = np.zeros((n, 3))
    fs = np.zeros((n, 3))
    if terms in ("all", "far"):
        fp = (cfp[None, :] * _shift(mdot, ia)[:, None]) \
            / (4.0 * math.pi * rho * vp ** 3 * R)
        fs = (cfs[None, :] * _shift(mdot, ib)[:, None]) \
            / (4.0 * math.pi * rho * vs ** 3 * R)

    return {"total": near + ip + is_ + fp + fs, "near": near,
            "intermediate_p": ip, "intermediate_s": is_,
            "far_p": fp, "far_s": fs}



def cumulative_moment(y: np.ndarray, dt: float) -> np.ndarray:
    """Trapezoidal running integral.

    A plain ``cumsum * dt`` is a left Riemann sum: it is half a sample late
    and only first-order accurate, which shows up immediately when the result
    is compared with a frequency-domain integration (division by ``i omega``),
    where it appears as an ``O(dt)`` discrepancy that looks like a physics
    error and is not one.
    """
    y = np.asarray(y, dtype=float)
    out = np.cumsum(y) * dt
    return out - 0.5 * dt * (y + y[0])

def _shift(x: np.ndarray, samples: float) -> np.ndarray:
    """Delay a series by a (generally fractional) number of samples.

    Fractional delay matters here: at 50 sps a half-sample rounding is 10 ms,
    which at 4 Hz is 14 degrees of phase, and a comparison meant to be exact
    would fail on the interpolation rather than on the physics.

    Catmull-Rom cubic interpolation is used rather than linear (error
    ``O(h^4)`` instead of ``O(h^2)``) and rather than an FFT phase ramp: the
    moment history of an earthquake is a *step*, and a circular FFT shift
    would ring across the whole record and wrap the permanent offset back to
    the beginning.  Cubic interpolation is local, so it does neither.
    """
    n = x.size
    i = np.arange(n, dtype=float) - float(samples)
    lo = np.floor(i).astype(int)
    frac = (i - lo)[:, None] if False else (i - lo)

    def at(j):
        return x[np.clip(j, 0, n - 1)]

    p0, p1, p2, p3 = at(lo - 1), at(lo), at(lo + 1), at(lo + 2)
    tt = frac
    out = 0.5 * ((2.0 * p1)
                 + (-p0 + p2) * tt
                 + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * tt ** 2
                 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * tt ** 3)
    out = np.where(i < 0.0, 0.0, out)
    return out


# ==========================================================================
#  The textbook double couple, for validation
# ==========================================================================
def aki_richards_double_couple(theta: float, phi: float, R: float,
                               moment_rate: np.ndarray, dt: float,
                               vp: float, vs: float, rho: float
                               ) -> Dict[str, np.ndarray]:
    """Aki & Richards eq. (4.29) verbatim, in spherical components.

    The source is their example: a double couple in the ``(x, z)`` plane,
    ``M_xz = M_zx = M0``.  Angles in radians, ``theta`` from ``+z`` and
    ``phi`` from ``+x``.  Returns the ``(r, theta, phi)`` components.

    This function exists only so that :func:`wholespace_time`, which is
    written for a general tensor in Cartesian components, can be checked
    against the published special case without either being adjusted to fit
    the other.
    """
    mdot = np.asarray(moment_rate, dtype=float).ravel()
    mom = cumulative_moment(mdot, dt)
    n = mdot.size

    s2t, c2t, ct = math.sin(2 * theta), math.cos(2 * theta), math.cos(theta)
    cp, sp = math.cos(phi), math.sin(phi)

    A_N = np.array([9.0 * s2t * cp, -6.0 * c2t * cp, 6.0 * ct * sp])
    A_IP = np.array([4.0 * s2t * cp, -2.0 * c2t * cp, 2.0 * ct * sp])
    A_IS = np.array([-3.0 * s2t * cp, 3.0 * c2t * cp, -3.0 * ct * sp])
    A_FP = np.array([s2t * cp, 0.0, 0.0])
    A_FS = np.array([0.0, c2t * cp, -ct * sp])

    ta, tb = R / vp, R / vs
    n_tau = max(8, int(math.ceil((tb - ta) / dt)) + 1)
    taus = np.linspace(ta, tb, n_tau)
    w = np.gradient(taus)
    acc = np.zeros(n)
    for tau, wt in zip(taus, w):
        acc += wt * tau * _shift(mom, tau / dt)

    near = np.outer(acc, A_N) / (4.0 * math.pi * rho * R ** 4)
    ip = np.outer(_shift(mom, ta / dt), A_IP) / (4.0 * math.pi * rho * vp ** 2 * R ** 2)
    is_ = np.outer(_shift(mom, tb / dt), A_IS) / (4.0 * math.pi * rho * vs ** 2 * R ** 2)
    fp = np.outer(_shift(mdot, ta / dt), A_FP) / (4.0 * math.pi * rho * vp ** 3 * R)
    fs = np.outer(_shift(mdot, tb / dt), A_FS) / (4.0 * math.pi * rho * vs ** 3 * R)
    return {"total": near + ip + is_ + fp + fs, "near": near,
            "intermediate_p": ip, "intermediate_s": is_, "far_p": fp, "far_s": fs}


# ==========================================================================
#  Source time functions
# ==========================================================================
def triangle_moment_rate(duration_s: float, dt: float, n: int,
                         onset_s: float = 0.0) -> np.ndarray:
    """Unit-area symmetric triangle -- the usual simple source time function."""
    t = np.arange(n) * dt - onset_s
    h = float(duration_s) / 2.0
    y = np.clip(1.0 - np.abs(t - h) / h, 0.0, None)
    area = np.trapezoid(y, dx=dt) if hasattr(np, "trapezoid") else np.trapz(y, dx=dt)
    return y / max(area, 1e-30)


def brune_moment_rate(corner_hz: float, dt: float, n: int,
                      onset_s: float = 0.0) -> np.ndarray:
    """Brune (1970) moment rate ``Mdot ~ t exp(-t/tau)``, unit area.

    Its spectrum is the omega-square model with corner frequency
    ``corner_hz``, which ties this module to the Source Parameters module:
    the corner frequency fitted there is the right source duration to use
    here.
    """
    tau = 1.0 / (2.0 * math.pi * float(corner_hz))
    t = np.arange(n) * dt - onset_s
    y = np.where(t >= 0, t / tau ** 2 * np.exp(-t / tau), 0.0)
    area = np.trapezoid(y, dx=dt) if hasattr(np, "trapezoid") else np.trapz(y, dx=dt)
    return y / max(area, 1e-30)


def ricker(peak_hz: float, dt: float, n: int, onset_s: Optional[float] = None
           ) -> np.ndarray:
    """Zero-phase Ricker wavelet, used for band-limited tests."""
    if onset_s is None:
        onset_s = n * dt / 2.0
    t = np.arange(n) * dt - onset_s
    a = (math.pi * float(peak_hz) * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)
