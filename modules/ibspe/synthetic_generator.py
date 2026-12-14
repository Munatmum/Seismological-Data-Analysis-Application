"""
Synthetic Catalog and Multi-Event Spectrum Generator for Benchmark & Coverage Validation
"""

from __future__ import annotations
import numpy as np
from typing import Dict, List, Tuple, Optional, Union

from .models import (
    compute_source_physics,
    brune_velocity_spectrum,
    FREE_SURFACE_AMPLIFICATION,
)


class SyntheticCatalogGenerator:
    """
    Generates synthetic multi-event earthquake catalogs and velocity spectra
    with known ground truth source, attenuation, and site response parameters.
    """
    def __init__(
        self,
        n_events: int = 15,
        station_id: str = "SYN01",
        true_t_star: float = 0.045,      # 45 ms attenuation
        mw_range: Tuple[float, float] = (1.5, 3.8),
        stress_drop_range_mpa: Tuple[float, float] = (0.5, 15.0),
        dist_range_km: Tuple[float, float] = (5.0, 25.0),
        fmin: float = 0.2,
        fmax: float = 45.0,
        n_freqs: int = 120,
        snr_base: float = 12.0,
        noise_std_dex: float = 0.08,
        add_site_resonance: bool = True,
        site_f0: float = 4.5,
        site_amplification_max: float = 3.2,
        seed: Optional[int] = 42
    ):
        self.n_events = n_events
        self.station_id = station_id
        self.true_t_star = true_t_star
        self.mw_range = mw_range
        self.stress_drop_range_mpa = stress_drop_range_mpa
        self.dist_range_km = dist_range_km
        self.fmin = fmin
        self.fmax = fmax
        self.n_freqs = n_freqs
        self.snr_base = snr_base
        self.noise_std_dex = noise_std_dex
        self.add_site_resonance = add_site_resonance
        self.site_f0 = site_f0
        self.site_amplification_max = site_amplification_max
        self.seed = seed
        
    def generate(self) -> Tuple[List[Dict[str, Union[str, np.ndarray, float]]], Dict[str, Dict[str, float]], Dict[str, float]]:
        """
        Generate synthetic event payload, true parameters dictionary, and station truth.
        """
        if self.seed is not None:
            np.random.seed(self.seed)
            
        f = np.logspace(np.log10(self.fmin), np.log10(self.fmax), num=self.n_freqs)
        
        # Site Transfer Function K(f)
        if self.add_site_resonance:
            # 1DOF Oscillator transfer function shape
            gamma = 0.35
            site_K = 1.0 + (self.site_amplification_max - 1.0) / np.sqrt((1.0 - (f / self.site_f0) ** 2) ** 2 + 4.0 * (gamma ** 2) * ((f / self.site_f0) ** 2))
        else:
            site_K = np.ones_like(f)
            
        events_payload = []
        true_catalog: Dict[str, Dict[str, float]] = {}
        
        rho = 2700.0
        beta = 3500.0
        F = 0.63
        kc = 0.37
        
        for i in range(self.n_events):
            ev_id = f"SYN_EV_{i+1:02d}"
            
            # Draw realistic source parameters
            mw = float(np.random.uniform(self.mw_range[0], self.mw_range[1]))
            # M0 from Mw: Mw = 2/3*(log10(M0) - 9.1) => log10(M0) = 1.5*Mw + 9.1
            log10_M0 = 1.5 * mw + 9.1
            M0 = 10.0 ** log10_M0
            
            # Log-uniform stress drop
            log_sd = np.random.uniform(np.log10(self.stress_drop_range_mpa[0]), np.log10(self.stress_drop_range_mpa[1]))
            stress_drop_mpa = 10.0 ** log_sd
            stress_drop_pa = stress_drop_mpa * 1e6
            
            # Source radius r = (7/16 * M0 / stress_drop_pa)^(1/3)
            r_m = ( (7.0 / 16.0) * M0 / stress_drop_pa ) ** (1.0 / 3.0)
            
            # Corner frequency fc = (kc * beta) / r
            fc = float((kc * beta) / r_m)
            
            # Distance R
            dist_km = float(np.random.uniform(self.dist_range_km[0], self.dist_range_km[1]))
            R_m = dist_km * 1000.0
            
            # Displacement plateau at a FREE-SURFACE receiver:
            #     Omega0 = M0 * F * S / (4 * pi * rho * beta^3 * R),  S = 2
            # Must mirror compute_source_physics(), which divides by F*S, or the
            # built-in benchmark reports a spurious 0.2-magnitude-unit bias.
            omega0 = float((M0 * F * FREE_SURFACE_AMPLIFICATION) / (4.0 * np.pi * rho * (beta ** 3) * R_m))
            
            # Pure source velocity spectrum
            v_src = brune_velocity_spectrum(f, omega0, fc)
            
            # Path attenuation: exp(-pi * f * t*)
            atten = np.exp(-np.pi * f * self.true_t_star)
            
            # Combined clean spectrum: S(f) * exp(-pi*f*t*) * K(f)
            v_clean = v_src * atten * site_K
            
            # Add multiplicative log-normal noise
            noise_dex = np.random.normal(0.0, self.noise_std_dex, size=len(f))
            # Increase noise at high frequencies to simulate realistic low SNR
            hf_noise_boost = 1.0 + 1.2 * (f / self.fmax) ** 2
            v_obs = v_clean * (10.0 ** (noise_dex * hf_noise_boost))
            
            # Synthetic noise window spectrum
            noise_floor = np.median(v_obs) / self.snr_base
            noise_spec = noise_floor * np.ones_like(f) * (10.0 ** np.random.normal(0.0, 0.15, size=len(f)))
            
            events_payload.append({
                "name": ev_id,
                "freqs": f.copy(),
                "spec": v_obs.copy(),
                "noise_freqs": f.copy(),
                "noise_spec": noise_spec.copy(),
                "dist_km": dist_km
            })
            
            true_catalog[ev_id] = {
                "event_id": ev_id,
                "Mw": round(mw, 2),
                "M0": M0,
                "fc": round(fc, 3),
                "Omega0": omega0,
                "stress_drop_mpa": round(stress_drop_mpa, 3),
                "radius_m": round(r_m, 1),
                "dist_km": round(dist_km, 1)
            }
            
        station_truth = {
            "station_id": self.station_id,
            "true_t_star": self.true_t_star,
            "site_f0": self.site_f0 if self.add_site_resonance else None,
            "site_amplification_max": self.site_amplification_max if self.add_site_resonance else 1.0
        }
        
        return events_payload, true_catalog, station_truth


def generate_synthetic_benchmark(
    n_events: int = 15,
    true_t_star: float = 0.045,
    seed: int = 42
) -> Tuple[List[Dict[str, Union[str, np.ndarray, float]]], Dict[str, Dict[str, float]], Dict[str, float]]:
    """Helper shortcut function to generate synthetic benchmark dataset."""
    gen = SyntheticCatalogGenerator(n_events=n_events, true_t_star=true_t_star, seed=seed)
    return gen.generate()
