"""
Joint inversion of receiver functions and Rayleigh-wave phase velocities for a layered
shear-velocity profile.

Why jointly
-----------
A receiver function constrains the DEPTH-TIME of impedance contrasts but is almost blind
to absolute velocity: a fast thick crust and a slow thin one predict the same conversion
delay. Surface-wave dispersion constrains the depth-averaged velocity but resolves
interfaces poorly. Inverted together the two are complementary and the depth/velocity
trade-off that defeats either alone is broken (Julia et al. 2000, GJI 143, 99-112).

Forward operators
-----------------
1. **Receiver function** -- the same ray-theoretical phase table that
   :mod:`modules.receiver_function.core.hk` inverts, so the inversion and the H-kappa search can never
   disagree about what a model predicts.

2. **Rayleigh phase velocity** -- a propagator-matrix solution of the exact
   elastodynamic boundary-value problem, not an approximation. The displacement-stress
   vector ``y = (U, W, sigma_zx, sigma_zz)`` satisfies ``dy/dz = A(k, omega) y``; each
   layer contributes ``expm(A h)``, the half space contributes its two downward-decaying
   solutions analytically, and a mode exists where the free-surface tractions vanish:

       det [ P(:,1)  P(:,2)  -v_P  -v_S ] = 0                                    (1)

   The half-space basis vectors are derived in closed form rather than from a numerical
   eigen-decomposition, because eigenvector sign and ordering are arbitrary and make the
   determinant flip sign spuriously, producing dozens of false roots.

   Validation: with no layers, Eq. 1 reduces algebraically to the classical Rayleigh
   equation ``(2 - c^2/beta^2)^2 = 4 sqrt(1 - c^2/alpha^2) sqrt(1 - c^2/beta^2)`` and
   reproduces its root to five decimals; for a crust over a mantle half space the
   fundamental mode rises monotonically with period between the two half-space Rayleigh
   velocities. Both are asserted in ``tests/receiver_function/test_inversion.py``.

Sampling
--------
Metropolis-Hastings (or ``emcee`` when available) over layer shear velocities with
optional layer thicknesses, returning the full posterior so that the reported profile
carries a credible band rather than a single best-fitting line.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

from .synthetics import Layer, LayeredModel, synthetic_rf

__all__ = [
    "VsProfile",
    "InversionSetup",
    "InversionResult",
    "brocher_density",
    "system_matrix",
    "halfspace_basis",
    "rayleigh_secular",
    "rayleigh_phase_velocity",
    "rayleigh_dispersion",
    "rayleigh_homogeneous",
    "predict_receiver_function",
    "joint_misfit",
    "run_inversion",
]


# ---------------------------------------------------------------------------
# Model parameterisation
# ---------------------------------------------------------------------------


def brocher_density(vp: np.ndarray | float) -> np.ndarray:
    """
    Density from P velocity, Brocher (2005), BSSA 95, 2081-2092, Eq. 1 ("Nafe-Drake").

    Valid for Vp between about 1.5 and 8.5 km/s. Density is the weakest-constrained
    elastic parameter in a surface-wave inversion, so fixing it by an empirical relation
    rather than inverting for it removes a nuisance parameter that the data cannot
    resolve anyway.
    """
    v = np.asarray(vp, dtype=float)
    return (1.6612 * v - 0.4721 * v ** 2 + 0.0671 * v ** 3
            - 0.0043 * v ** 4 + 0.000106 * v ** 5)


@dataclass
class VsProfile:
    """
    A layered shear-velocity profile over a half space.

    Attributes:
        thickness: layer thicknesses in km (the half space is implicit below).
        vs: shear velocity per layer, km/s.
        kappa: Vp/Vs per layer; scalar values are broadcast.
        vs_halfspace, kappa_halfspace: the underlying half space.
    """

    thickness: np.ndarray
    vs: np.ndarray
    kappa: np.ndarray = field(default_factory=lambda: np.array([1.75]))
    vs_halfspace: float = 4.47
    kappa_halfspace: float = 1.80

    def __post_init__(self) -> None:
        self.thickness = np.atleast_1d(np.asarray(self.thickness, dtype=float))
        self.vs = np.atleast_1d(np.asarray(self.vs, dtype=float))
        kappa = np.atleast_1d(np.asarray(self.kappa, dtype=float))
        if kappa.size == 1:
            kappa = np.full(self.vs.size, float(kappa[0]))
        self.kappa = kappa
        if not (self.thickness.size == self.vs.size == self.kappa.size):
            raise ValueError(
                f"thickness ({self.thickness.size}), vs ({self.vs.size}) and kappa "
                f"({self.kappa.size}) must describe the same number of layers")
        if np.any(self.thickness <= 0):
            raise ValueError("layer thicknesses must be positive")
        if np.any(self.vs <= 0) or self.vs_halfspace <= 0:
            raise ValueError("shear velocities must be positive")
        if np.any(self.kappa <= 1.0) or self.kappa_halfspace <= 1.0:
            raise ValueError("Vp/Vs must exceed 1")

    @property
    def vp(self) -> np.ndarray:
        return self.vs * self.kappa

    @property
    def rho(self) -> np.ndarray:
        return brocher_density(self.vp)

    @property
    def depths(self) -> np.ndarray:
        """Cumulative interface depths, km."""
        return np.cumsum(self.thickness)

    def layer_tuples(self) -> List[Tuple[float, float, float, float]]:
        """``(h, vp, vs, rho)`` per layer, for the propagator."""
        return [(float(h), float(vp), float(vs), float(rho))
                for h, vp, vs, rho in zip(self.thickness, self.vp, self.vs, self.rho)]

    def halfspace_tuple(self) -> Tuple[float, float, float]:
        vp = self.vs_halfspace * self.kappa_halfspace
        return float(vp), float(self.vs_halfspace), float(brocher_density(vp))

    def to_layered_model(self) -> LayeredModel:
        """Convert to the :class:`LayeredModel` the RF forward uses."""
        vp_h, vs_h, rho_h = self.halfspace_tuple()
        return LayeredModel(
            layers=[Layer(float(h), float(vp), float(vs), float(rho))
                    for h, vp, vs, rho in zip(self.thickness, self.vp, self.vs, self.rho)],
            half_space=Layer(0.0, vp_h, vs_h, rho_h),
        )

    def step_profile(self, max_depth: Optional[float] = None
                     ) -> Tuple[np.ndarray, np.ndarray]:
        """Depth/Vs arrays drawn as a staircase, for plotting."""
        depth_pts: List[float] = [0.0]
        vs_pts: List[float] = [float(self.vs[0])]
        z = 0.0
        for h, v in zip(self.thickness, self.vs):
            z += float(h)
            depth_pts.extend([z, z])
            vs_pts.extend([float(v), float(v)])
        bottom = float(max_depth if max_depth else z + 20.0)
        depth_pts.append(bottom)
        vs_pts[-1] = float(self.vs_halfspace)
        vs_pts.append(float(self.vs_halfspace))
        return np.array(depth_pts), np.array(vs_pts[:len(depth_pts)])


# ---------------------------------------------------------------------------
# Rayleigh-wave forward
# ---------------------------------------------------------------------------


def system_matrix(vp: float, vs: float, rho: float, k: float, omega: float) -> np.ndarray:
    """
    The P-SV displacement-stress system matrix ``A`` in ``dy/dz = A y``.

    With ``y = (U, W, sigma_zx, sigma_zz)`` and the substitution that makes the system
    real (vertical displacement and normal traction carry a factor i), the eigenvalues
    of ``A`` are exactly ``+/- sqrt(k^2 - omega^2/v^2)`` for ``v = vp, vs`` -- which is
    the cheapest available check that the matrix is right, and is asserted in the tests.
    """
    mu = rho * vs * vs
    lam = rho * vp * vp - 2.0 * mu
    lp2m = lam + 2.0 * mu
    return np.array([
        [0.0, k, 1.0 / mu, 0.0],
        [-k * lam / lp2m, 0.0, 0.0, 1.0 / lp2m],
        [-rho * omega ** 2 + 4.0 * k * k * mu * (lam + mu) / lp2m, 0.0, 0.0,
         k * lam / lp2m],
        [0.0, -rho * omega ** 2, -k, 0.0],
    ])


def halfspace_basis(vp: float, vs: float, rho: float, k: float,
                    omega: float) -> Optional[np.ndarray]:
    """
    The two downward-decaying solutions in the half space, in closed form.

    Derived from the evanescent P and SV potentials:

        v_P = [1, nu_p/k, -2 mu nu_p, rho omega^2/k - 2 mu k]
        v_S = [1, k/nu_s, -mu (nu_s^2 + k^2)/nu_s, -2 mu k]

    Returns None when either vertical slowness is not real, i.e. when the phase velocity
    exceeds a half-space body-wave velocity and no trapped mode exists there.

    Using these instead of a numerical eigen-decomposition is not an optimisation: the
    sign and ordering that ``eig`` returns are arbitrary and vary with ``c``, which makes
    the secular determinant flip sign at random and manufactures dozens of false roots.
    """
    mu = rho * vs * vs
    nu_p_sq = k * k - omega * omega / (vp * vp)
    nu_s_sq = k * k - omega * omega / (vs * vs)
    if nu_p_sq <= 0.0 or nu_s_sq <= 0.0:
        return None
    nu_p = float(np.sqrt(nu_p_sq))
    nu_s = float(np.sqrt(nu_s_sq))

    v_p = np.array([1.0, nu_p / k, -2.0 * mu * nu_p,
                    rho * omega ** 2 / k - 2.0 * mu * k])
    v_s = np.array([1.0, k / nu_s, -mu * (nu_s * nu_s + k * k) / nu_s,
                    -2.0 * mu * k])
    return np.column_stack([v_p, v_s])


def rayleigh_secular(profile: VsProfile, period: float, phase_velocity: float) -> float:
    """
    Eq. 1: the determinant whose zeros are Rayleigh modes.

    The accumulated propagator and the final matrix are each rescaled by their largest
    element. That changes the determinant's magnitude but not the location of its zeros,
    and it is what keeps ``expm`` from overflowing for high frequency times thickness.

    Returns NaN when no trapped mode can exist at this phase velocity.
    """
    omega = 2.0 * np.pi / float(period)
    k = omega / float(phase_velocity)

    vp_h, vs_h, rho_h = profile.halfspace_tuple()
    basis = halfspace_basis(vp_h, vs_h, rho_h, k, omega)
    if basis is None:
        return float("nan")

    propagator = np.eye(4)
    for h, vp, vs, rho in profile.layer_tuples():
        propagator = expm(system_matrix(vp, vs, rho, k, omega) * h) @ propagator
        scale = float(np.max(np.abs(propagator)))
        if scale > 0:
            propagator = propagator / scale

    matrix = np.column_stack([propagator[:, 0], propagator[:, 1],
                              -basis[:, 0], -basis[:, 1]])
    scale = float(np.max(np.abs(matrix)))
    if scale > 0:
        matrix = matrix / scale
    return float(np.linalg.det(matrix))


def rayleigh_homogeneous(vp: float, vs: float) -> float:
    """
    Exact Rayleigh velocity of a homogeneous half space, from the classical equation

        (2 - c^2/beta^2)^2 = 4 sqrt(1 - c^2/alpha^2) sqrt(1 - c^2/beta^2)

    Used as the reference the layered solver is validated against, and as the initial
    bracket for the layered root search.
    """
    def f(c: float) -> float:
        return ((2.0 - c ** 2 / vs ** 2) ** 2
                - 4.0 * np.sqrt(max(1.0 - c ** 2 / vp ** 2, 1e-300))
                * np.sqrt(max(1.0 - c ** 2 / vs ** 2, 1e-300)))

    return float(brentq(f, 0.5 * vs, 0.999999 * vs, xtol=1e-10))


def rayleigh_phase_velocity(profile: VsProfile, period: float,
                            n_scan: int = 300) -> float:
    """
    Fundamental-mode Rayleigh phase velocity at one period.

    The secular function is scanned from below the slowest shear velocity up to just
    under the half-space shear velocity, and the FIRST sign change is bracketed -- the
    lowest root is the fundamental mode. Returns NaN if no root is found, which the
    misfit treats as an infinitely bad model rather than substituting a default.
    """
    vs_values = list(profile.vs) + [profile.vs_halfspace]
    c_lo = 0.70 * float(min(vs_values))
    c_hi = 0.9995 * float(profile.vs_halfspace)
    if c_hi <= c_lo:
        return float("nan")

    grid = np.linspace(c_lo, c_hi, int(n_scan))
    values = np.array([rayleigh_secular(profile, period, c) for c in grid])
    finite = np.isfinite(values)
    grid, values = grid[finite], values[finite]
    if grid.size < 2:
        return float("nan")

    for i in range(grid.size - 1):
        if values[i] == 0.0:
            return float(grid[i])
        if np.sign(values[i]) != np.sign(values[i + 1]):
            try:
                return float(brentq(
                    lambda c: rayleigh_secular(profile, period, c),
                    grid[i], grid[i + 1], xtol=1e-7, maxiter=80))
            except (ValueError, RuntimeError):
                return float(0.5 * (grid[i] + grid[i + 1]))
    return float("nan")


def rayleigh_dispersion(profile: VsProfile, periods: Sequence[float],
                        n_scan: int = 300) -> np.ndarray:
    """Fundamental-mode phase velocity at each period; NaN where no mode was found."""
    return np.array([rayleigh_phase_velocity(profile, float(t), n_scan=n_scan)
                     for t in periods], dtype=float)


# ---------------------------------------------------------------------------
# Receiver-function forward
# ---------------------------------------------------------------------------


def predict_receiver_function(
    profile: VsProfile,
    rayp: float,
    dt: float,
    npts: int,
    tshift: float,
    gauss_a: float,
) -> np.ndarray:
    """
    Predicted receiver function for a profile, using the same ray theory as H-kappa.

    Sharing the forward with :mod:`modules.receiver_function.core.hk` and
    :mod:`modules.receiver_function.core.synthetics` means an inverted model and an H-kappa solution are
    interpreted under identical assumptions.
    """
    rf, _time, _truth = synthetic_rf(
        profile.to_layered_model(), rayp=float(rayp), dt=float(dt), npts=int(npts),
        tshift=float(tshift), gauss_a=float(gauss_a), noise=0.0,
    )
    return rf


# ---------------------------------------------------------------------------
# Inversion
# ---------------------------------------------------------------------------


@dataclass
class InversionSetup:
    """Observations, parameterisation, priors and sampler settings."""

    # Observations -- either or both may be supplied.
    rf_observed: Optional[np.ndarray] = None
    rf_time: Optional[np.ndarray] = None
    rf_rayp: float = 0.06
    rf_sigma: float = 0.02                     # amplitude uncertainty
    rf_gauss_a: float = 2.5
    rf_window: Tuple[float, float] = (-2.0, 30.0)

    periods: Optional[np.ndarray] = None
    phase_velocity: Optional[np.ndarray] = None
    dispersion_sigma: float = 0.05             # km/s

    # Parameterisation
    n_layers: int = 4
    thickness_init: Optional[np.ndarray] = None
    vs_init: Optional[np.ndarray] = None
    kappa: float = 1.75
    vs_halfspace: float = 4.47
    invert_thickness: bool = True

    # Priors (uniform)
    vs_bounds: Tuple[float, float] = (2.0, 4.6)
    thickness_bounds: Tuple[float, float] = (2.0, 40.0)

    # Relative weight of the two data sets in the joint misfit.
    rf_weight: float = 1.0
    dispersion_weight: float = 1.0

    # Sampler
    n_steps: int = 4000
    n_walkers: int = 24
    burn_fraction: float = 0.4
    random_seed: Optional[int] = 20260913
    dispersion_scan: int = 200

    def validate(self) -> "InversionSetup":
        has_rf = self.rf_observed is not None and self.rf_time is not None
        has_disp = self.periods is not None and self.phase_velocity is not None
        if not has_rf and not has_disp:
            raise ValueError(
                "the inversion needs at least one data set: a receiver function, "
                "a dispersion curve, or both")
        if has_rf and np.asarray(self.rf_observed).size != np.asarray(self.rf_time).size:
            raise ValueError("rf_observed and rf_time must have the same length")
        if has_disp and (np.asarray(self.periods).size
                         != np.asarray(self.phase_velocity).size):
            raise ValueError("periods and phase_velocity must have the same length")
        if self.n_layers < 1:
            raise ValueError("n_layers must be at least 1")
        if not (0.0 <= self.burn_fraction < 1.0):
            raise ValueError("burn_fraction must lie in [0, 1)")
        if self.vs_bounds[0] >= self.vs_bounds[1]:
            raise ValueError("invalid vs_bounds")
        if self.thickness_bounds[0] >= self.thickness_bounds[1]:
            raise ValueError("invalid thickness_bounds")
        return self

    # -- parameter vector packing ----------------------------------------

    @property
    def n_parameters(self) -> int:
        return self.n_layers * (2 if self.invert_thickness else 1)

    def initial_vector(self) -> np.ndarray:
        vs = (np.asarray(self.vs_init, dtype=float) if self.vs_init is not None
              else np.linspace(3.2, 3.9, self.n_layers))
        thickness = (np.asarray(self.thickness_init, dtype=float)
                     if self.thickness_init is not None
                     else np.full(self.n_layers, 35.0 / self.n_layers))
        if vs.size != self.n_layers or thickness.size != self.n_layers:
            raise ValueError("initial vs/thickness do not match n_layers")
        return np.concatenate([vs, thickness]) if self.invert_thickness else vs

    def unpack(self, vector: np.ndarray) -> VsProfile:
        v = np.asarray(vector, dtype=float)
        vs = v[:self.n_layers]
        if self.invert_thickness:
            thickness = v[self.n_layers:2 * self.n_layers]
        else:
            thickness = (np.asarray(self.thickness_init, dtype=float)
                         if self.thickness_init is not None
                         else np.full(self.n_layers, 35.0 / self.n_layers))
        return VsProfile(thickness=thickness, vs=vs, kappa=np.full(self.n_layers, self.kappa),
                         vs_halfspace=self.vs_halfspace)

    def log_prior(self, vector: np.ndarray) -> float:
        v = np.asarray(vector, dtype=float)
        vs = v[:self.n_layers]
        if np.any(vs < self.vs_bounds[0]) or np.any(vs > self.vs_bounds[1]):
            return -np.inf
        if self.invert_thickness:
            thickness = v[self.n_layers:2 * self.n_layers]
            if (np.any(thickness < self.thickness_bounds[0])
                    or np.any(thickness > self.thickness_bounds[1])):
                return -np.inf
        return 0.0


@dataclass
class InversionResult:
    """Posterior samples and the summaries a reader needs."""

    setup: InversionSetup
    samples: np.ndarray                        # (n_samples, n_parameters)
    log_prob: np.ndarray
    best_vector: np.ndarray
    best_profile: VsProfile
    median_profile: VsProfile
    depth_grid: np.ndarray
    vs_median: np.ndarray
    vs_p16: np.ndarray
    vs_p84: np.ndarray
    rf_predicted: Optional[np.ndarray] = None
    dispersion_predicted: Optional[np.ndarray] = None
    rf_misfit: float = float("nan")
    dispersion_misfit: float = float("nan")
    acceptance_fraction: float = float("nan")
    sampler: str = "metropolis"
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "sampler": self.sampler,
            "n_samples": int(self.samples.shape[0]),
            "acceptance_fraction": float(self.acceptance_fraction),
            "rf_misfit": float(self.rf_misfit),
            "dispersion_misfit": float(self.dispersion_misfit),
            "layer_vs_median": [round(float(v), 3) for v in self.median_profile.vs],
            "layer_thickness_median": [round(float(t), 2)
                                       for t in self.median_profile.thickness],
            "interface_depths_km": [round(float(d), 2)
                                    for d in self.median_profile.depths],
            "warnings": list(self.warnings),
        }


def joint_misfit(profile: VsProfile, setup: InversionSetup
                 ) -> Tuple[float, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Chi-squared misfit of each data set for one profile.

    Returns:
        ``(rf_chi2, dispersion_chi2, rf_predicted, dispersion_predicted)``. A data set
        that was not supplied contributes 0.0 and None. A model for which the dispersion
        forward finds no mode contributes ``inf``, so the sampler rejects it instead of
        treating a failed forward as a good fit.
    """
    rf_chi2 = 0.0
    disp_chi2 = 0.0
    rf_pred = None
    disp_pred = None

    if setup.rf_observed is not None and setup.rf_time is not None:
        time = np.asarray(setup.rf_time, dtype=float)
        observed = np.asarray(setup.rf_observed, dtype=float)
        dt = float(np.mean(np.diff(time)))
        rf_pred = predict_receiver_function(
            profile, setup.rf_rayp, dt, time.size, -float(time[0]), setup.rf_gauss_a)
        lo, hi = setup.rf_window
        window = (time >= lo) & (time <= hi)
        residual = (observed[window] - rf_pred[window]) / max(setup.rf_sigma, 1e-12)
        rf_chi2 = float(np.sum(residual ** 2) / max(int(np.count_nonzero(window)), 1))

    if setup.periods is not None and setup.phase_velocity is not None:
        disp_pred = rayleigh_dispersion(profile, np.asarray(setup.periods, dtype=float),
                                        n_scan=setup.dispersion_scan)
        observed = np.asarray(setup.phase_velocity, dtype=float)
        if not np.all(np.isfinite(disp_pred)):
            return rf_chi2, float("inf"), rf_pred, disp_pred
        residual = (observed - disp_pred) / max(setup.dispersion_sigma, 1e-12)
        disp_chi2 = float(np.sum(residual ** 2) / observed.size)

    return rf_chi2, disp_chi2, rf_pred, disp_pred


def _log_posterior(vector: np.ndarray, setup: InversionSetup) -> float:
    prior = setup.log_prior(vector)
    if not np.isfinite(prior):
        return -np.inf
    try:
        profile = setup.unpack(vector)
    except ValueError:
        return -np.inf

    rf_chi2, disp_chi2, _rf, _disp = joint_misfit(profile, setup)
    total = setup.rf_weight * rf_chi2 + setup.dispersion_weight * disp_chi2
    if not np.isfinite(total):
        return -np.inf
    return prior - 0.5 * total


def run_inversion(
    setup: InversionSetup,
    progress: Optional[Callable[[float, str], None]] = None,
) -> InversionResult:
    """
    Sample the posterior over layered Vs profiles.

    Uses ``emcee`` when it is installed (better mixing for correlated parameters) and a
    plain adaptive Metropolis-Hastings chain otherwise, so the module has no hard
    dependency on it.

    Args:
        setup: observations, parameterisation and sampler settings.
        progress: optional callback ``(fraction, message)`` for the UI.

    Returns:
        An :class:`InversionResult` with the posterior samples, the median and
        best-fitting profiles, credible bands on Vs against depth, and the predicted
        data for overlay on the observations.
    """
    setup = setup.validate()
    rng = np.random.default_rng(setup.random_seed)
    x0 = setup.initial_vector()
    ndim = x0.size
    warnings: List[str] = []

    if not np.isfinite(_log_posterior(x0, setup)):
        raise ValueError(
            "the starting model has zero posterior probability: check that vs_init and "
            "thickness_init lie inside the prior bounds")

    sampler_name = "metropolis"
    try:
        import emcee                                            # noqa: PLC0415

        sampler_name = "emcee"
        n_walkers = max(int(setup.n_walkers), 2 * ndim + 2)
        scatter = np.concatenate([
            np.full(setup.n_layers, 0.05),
            np.full(setup.n_layers, 1.0)]) if setup.invert_thickness \
            else np.full(setup.n_layers, 0.05)
        start = x0[None, :] + scatter[None, :] * rng.normal(size=(n_walkers, ndim))
        # Any walker outside the prior would stall the whole ensemble.
        for w in range(n_walkers):
            attempts = 0
            while not np.isfinite(setup.log_prior(start[w])) and attempts < 100:
                start[w] = x0 + 0.5 * scatter * rng.normal(size=ndim)
                attempts += 1
            if attempts >= 100:
                start[w] = x0

        n_steps = max(int(setup.n_steps) // n_walkers, 50)
        ens = emcee.EnsembleSampler(n_walkers, ndim, _log_posterior, args=(setup,))
        ens.run_mcmc(start, n_steps, progress=False)
        if progress:
            progress(0.9, f"emcee: {n_walkers} walkers x {n_steps} steps")

        burn = int(setup.burn_fraction * n_steps)
        chain = ens.get_chain(discard=burn, flat=True)
        log_prob = ens.get_log_prob(discard=burn, flat=True)
        acceptance = float(np.mean(ens.acceptance_fraction))
    except ImportError:
        chain_list: List[np.ndarray] = []
        prob_list: List[float] = []
        current = x0.copy()
        current_lp = _log_posterior(current, setup)
        step = (np.concatenate([np.full(setup.n_layers, 0.03),
                                np.full(setup.n_layers, 0.8)])
                if setup.invert_thickness else np.full(setup.n_layers, 0.03))
        accepted = 0
        total = int(setup.n_steps)
        for i in range(total):
            proposal = current + step * rng.normal(size=ndim)
            lp = _log_posterior(proposal, setup)
            if np.log(rng.uniform()) < lp - current_lp:
                current, current_lp = proposal, lp
                accepted += 1
            chain_list.append(current.copy())
            prob_list.append(current_lp)
            # Adapt towards the 0.234 optimal acceptance rate of Roberts et al. (1997)
            # during burn-in only, so the sampled portion has a fixed proposal.
            if i < setup.burn_fraction * total and (i + 1) % 100 == 0:
                rate = accepted / (i + 1)
                step *= 1.3 if rate > 0.30 else (0.77 if rate < 0.15 else 1.0)
            if progress and (i + 1) % max(total // 20, 1) == 0:
                progress(0.9 * (i + 1) / total, f"Metropolis step {i + 1}/{total}")

        burn = int(setup.burn_fraction * total)
        chain = np.array(chain_list[burn:])
        log_prob = np.array(prob_list[burn:])
        acceptance = accepted / max(total, 1)

    if chain.size == 0:
        raise RuntimeError("the sampler produced no usable samples")

    best_idx = int(np.argmax(log_prob))
    best_vector = chain[best_idx]
    best_profile = setup.unpack(best_vector)
    median_profile = setup.unpack(np.median(chain, axis=0))

    # Credible band: evaluate every posterior sample on a common depth grid, so the band
    # reflects the posterior on Vs(z) rather than on the layer parameters.
    max_depth = float(np.max([setup.unpack(v).depths[-1] for v in chain[:: max(
        1, chain.shape[0] // 200)]])) + 20.0
    depth_grid = np.linspace(0.0, max_depth, 300)
    subset = chain[:: max(1, chain.shape[0] // 400)]
    curves = np.empty((subset.shape[0], depth_grid.size))
    for i, vector in enumerate(subset):
        profile = setup.unpack(vector)
        edges = np.concatenate([[0.0], profile.depths])
        values = np.concatenate([profile.vs, [profile.vs_halfspace]])
        idx = np.clip(np.searchsorted(edges, depth_grid, side="right") - 1,
                      0, values.size - 1)
        curves[i] = values[idx]

    rf_chi2, disp_chi2, rf_pred, disp_pred = joint_misfit(best_profile, setup)

    if acceptance < 0.05:
        warnings.append(
            f"Acceptance fraction {acceptance:.1%} is very low: the proposal is too wide "
            "or the data uncertainties are too small, and the posterior is under-sampled.")
    if acceptance > 0.8:
        warnings.append(
            f"Acceptance fraction {acceptance:.0%} is very high: the chain is barely "
            "moving relative to the posterior width and the band may be too narrow.")
    if setup.rf_observed is not None and setup.periods is None:
        warnings.append(
            "Receiver function only: absolute velocity is poorly constrained without "
            "dispersion data, so the depth of every interface trades off against Vs.")
    if setup.periods is not None and setup.rf_observed is None:
        warnings.append(
            "Dispersion only: interface depths are poorly resolved without a receiver "
            "function.")

    return InversionResult(
        setup=setup, samples=chain, log_prob=log_prob,
        best_vector=best_vector, best_profile=best_profile,
        median_profile=median_profile,
        depth_grid=depth_grid,
        vs_median=np.median(curves, axis=0),
        vs_p16=np.percentile(curves, 16, axis=0),
        vs_p84=np.percentile(curves, 84, axis=0),
        rf_predicted=rf_pred, dispersion_predicted=disp_pred,
        rf_misfit=rf_chi2, dispersion_misfit=disp_chi2,
        acceptance_fraction=acceptance, sampler=sampler_name, warnings=warnings,
    )
