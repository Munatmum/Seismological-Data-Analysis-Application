"""
Forward Spectral Models and Physical Parameter Derivations for IB-SPE
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Union, Tuple, Optional

# Optional PyMC import for probabilistic graph definitions
try:
    import pymc as pm
    PYMC_AVAILABLE = True
except ImportError:
    pm = None
    PYMC_AVAILABLE = False


def brune_velocity_spectrum(
    f: np.ndarray,
    omega0: Union[float, np.ndarray],
    fc: Union[float, np.ndarray],
    n: Union[float, np.ndarray] = 2.0
) -> np.ndarray:
    """
    Generalized Brune Velocity Spectrum:
    V(f) = (2 * pi * f * Omega0) / (1 + (f / fc)^n)
    
    Parameters:
        f: Array of frequencies (Hz)
        omega0: Low-frequency displacement plateau (m*s)
        fc: Corner frequency (Hz)
        n: High-frequency fall-off exponent (default 2.0)
    """
    f = np.asarray(f, dtype=float)
    numerator = 2.0 * np.pi * f * omega0
    denominator = 1.0 + (f / fc) ** n
    return numerator / np.maximum(denominator, 1e-30)


def boatwright_velocity_spectrum(f: np.ndarray, omega0: Union[float, np.ndarray], fc: Union[float, np.ndarray]) -> np.ndarray:
    """
    Boatwright (1980) Velocity Spectrum with sharper corner:
    V(f) = (2 * pi * f * Omega0) / sqrt(1 + (f / fc)^4)
    """
    f = np.asarray(f, dtype=float)
    numerator = 2.0 * np.pi * f * omega0
    denominator = np.sqrt(1.0 + (f / fc) ** 4)
    return numerator / np.maximum(denominator, 1e-30)


def omegacube_velocity_spectrum(f: np.ndarray, omega0: Union[float, np.ndarray], fc: Union[float, np.ndarray]) -> np.ndarray:
    """
    Omega-Cube (n=3) Velocity Spectrum:
    V(f) = (2 * pi * f * Omega0) / (1 + (f / fc)^3)
    """
    f = np.asarray(f, dtype=float)
    numerator = 2.0 * np.pi * f * omega0
    denominator = 1.0 + (f / fc) ** 3
    return numerator / np.maximum(denominator, 1e-30)


def compute_source_spectrum(
    f: np.ndarray,
    omega0: Union[float, np.ndarray],
    fc: Union[float, np.ndarray],
    n: Union[float, np.ndarray] = 2.0,
    model_type: str = "brune"
) -> np.ndarray:
    """
    Compute source velocity spectrum for a given model type.
    """
    m_type = model_type.lower()
    if m_type in ("boatwright", "boat"):
        return boatwright_velocity_spectrum(f, omega0, fc)
    elif m_type in ("omegacube", "omega-3", "w3", "omega3", "cube"):
        return omegacube_velocity_spectrum(f, omega0, fc)
    else:
        # Brune (with generalized n)
        return brune_velocity_spectrum(f, omega0, fc, n=n)


def compute_attenuated_velocity_spectrum(
    f: np.ndarray,
    omega0: Union[float, np.ndarray],
    fc: Union[float, np.ndarray],
    n: Union[float, np.ndarray] = 2.0,
    t_star: Union[float, np.ndarray] = 0.0,
    model_type: str = "brune"
) -> np.ndarray:
    """
    Compute observed velocity spectrum with attenuation:
    V_obs(f) = S(f) * exp(-pi * f * t*)
    """
    v_src = compute_source_spectrum(f, omega0, fc, n=n, model_type=model_type)
    atten = np.exp(-np.pi * np.asarray(f, dtype=float) * t_star)
    return v_src * atten


# --- Named physical constants (were magic numbers scattered through the module) ---
MW_CONSTANT_NM = 9.1          # Hanks & Kanamori (1979) with M0 in N*m (16.1 for dyne*cm)
STRESS_DROP_COEFF = 7.0 / 16.0  # Eshelby (1957) circular crack
FREE_SURFACE_AMPLIFICATION = 2.0  # Aki & Richards (2002), Ch. 5: surface receiver
RADIATION_PATTERN_S = 0.63    # Boore & Boatwright (1984), RMS over the focal sphere
RADIATION_PATTERN_P = 0.52    # Boore & Boatwright (1984)
KC_BRUNE_S = 0.37             # Brune (1970/1971): r = 0.37*beta/fc  (2.34/2pi)
KC_MADARIAGA_S = 0.21         # Madariaga (1976), S waves
KC_MADARIAGA_P = 0.32         # Madariaga (1976), P waves


def compute_source_physics(
    omega0: Union[float, np.ndarray],
    fc: Union[float, np.ndarray],
    dist_km: float,
    rho: float = 2700.0,
    beta: float = 3500.0,
    F: float = 0.63,
    rp: float = 1.0,
    part: float = 1.0,
    kc: float = 0.37,
    free_surface: float = FREE_SURFACE_AMPLIFICATION,
    beta_radius: Optional[float] = None,
) -> Dict[str, Union[float, np.ndarray]]:
    """
    Derive physical earthquake source parameters from (Omega0, fc).

    1. Seismic moment M0 (N*m) -- far-field body-wave displacement plateau:

           M0 = 4 * pi * rho * c^3 * R * Omega0 / (F * S * rp * part)

       with c the phase velocity at the source (beta for S, alpha for P), R the
       HYPOCENTRAL distance in metres, F the radiation-pattern factor, and S the
       free-surface amplification.
       Refs: Brune (1970) JGR 75, 4997; Boatwright (1980) BSSA 70, 1; Aki & Richards
       (2002) Quantitative Seismology, Ch. 4-5.

       S defaults to 2.0: for a receiver at the free surface the recorded
       displacement is ~2x the whole-space value, so omitting S would overestimate M0
       by a factor 2 (+0.2 in Mw). Pass free_surface=1.0 for a borehole or
       whole-space sensor.

    2. Moment magnitude -- Hanks & Kanamori (1979):
           Mw = (2/3) * (log10(M0) - 9.1),  M0 in N*m.

    3. Source radius (m) -- Brune (1970/1971):
           r = kc * beta / fc,  kc = 0.37 (Brune), 0.21 (Madariaga S), 0.32 (Madariaga P).
       The radius is defined with the SHEAR velocity beta even when fc is measured on
       P waves, so pass beta_radius explicitly for P-phase inversions; it defaults to
       `beta` for backward compatibility.

    4. Static stress drop (Eshelby 1957; Brune 1970):
           delta_sigma = (7/16) * M0 / r^3.
    """
    R_m = max(dist_km * 1000.0, 1.0)
    # F * S * rp * part -- radiation pattern, free surface, and component partition
    denom = max(F * free_surface * rp * part, 1e-12)

    # 1. Seismic Moment M0
    M0 = (4.0 * np.pi * rho * (beta ** 3) * R_m * omega0) / denom
    M0 = np.maximum(M0, 1e-30)

    # 2. Moment Magnitude Mw -- Hanks & Kanamori (1979)
    log10_M0 = np.log10(M0)
    Mw = (2.0 / 3.0) * (log10_M0 - MW_CONSTANT_NM)

    # 3. Source Radius r (meters) -- Brune (1970/1971)
    beta_r = float(beta_radius) if beta_radius is not None else float(beta)
    r_m = (kc * beta_r) / np.maximum(fc, 1e-6)
    r_m = np.maximum(r_m, 1e-3)

    # 4. Static Stress Drop (Pa -> MPa) -- Eshelby (1957) circular crack
    stress_drop_pa = STRESS_DROP_COEFF * (M0 / (r_m ** 3))
    stress_drop_mpa = stress_drop_pa / 1.0e6

    return {
        "M0": M0,
        "log10_M0": log10_M0,
        "Mw": Mw,
        "radius_m": r_m,
        "stress_drop_pa": stress_drop_pa,
        "stress_drop_mpa": stress_drop_mpa,
        "dist_km": dist_km,
        "rho": rho,
        "beta": beta,
        "beta_radius": beta_r,
        "F": F,
        "free_surface": free_surface,
        "kc": kc
    }


# -------------------------------------------------------------------------
# PyMC Model Builders for environments where PyMC is enabled
# -------------------------------------------------------------------------
def build_brune_pymc_model(
    f: np.ndarray,
    U_obs: np.ndarray,
    noise_est: Optional[np.ndarray] = None,
    prior_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    rho: float = 2700.0,
    beta: float = 3500.0,
    dist_km: float = 10.0,
    F: float = 0.63
):
    """
    PyMC implementation of Brune Model with deterministic transforms.
    """
    if not PYMC_AVAILABLE:
        raise ImportError("PyMC is not installed. Use vectorized Bayesian MCMC engine.")

    if prior_bounds is None:
        prior_bounds = {
            'log_Omega0': (-10.0, -1.0),
            'log_fc': (-1.0, 2.3)
        }

    R_m = dist_km * 1000.0
    if noise_est is None:
        noise_est = np.zeros_like(f)

    with pm.Model() as model:
        log_Omega0 = pm.Uniform('log_Omega0', lower=prior_bounds['log_Omega0'][0], upper=prior_bounds['log_Omega0'][1])
        log_fc = pm.Uniform('log_fc', lower=prior_bounds['log_fc'][0], upper=prior_bounds['log_fc'][1])
        log_sigma = pm.HalfNormal('log_sigma', sigma=0.5)

        Omega0 = pm.Deterministic('Omega0', 10.0 ** log_Omega0)
        fc = pm.Deterministic('fc', 10.0 ** log_fc)
        sigma = pm.Deterministic('sigma', 10.0 ** log_sigma)

        V_model = (2.0 * np.pi * f * Omega0) / (1.0 + (f / fc) ** 2)
        pm.Normal('obs', mu=V_model, sigma=sigma + noise_est, observed=U_obs)

        M0 = pm.Deterministic('M0', 4.0 * np.pi * rho * (beta ** 3) * R_m * Omega0 / F)
        a = pm.Deterministic('a', 0.37 * beta / fc)
        pm.Deterministic('stress_drop_mpa', ((7.0 / 16.0) * M0 / (a ** 3)) / 1e6)

    return model
