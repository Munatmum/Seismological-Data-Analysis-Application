"""
Synthetic ground-truth generator for source-parameter recovery testing.

Builds *waveforms* (not pre-made spectra) from an analytic Brune source so that the
entire measurement chain -- windowing, tapering, FFT normalisation, spectral domain
conversion, Bayesian inversion, and the M0/Mw/stress-drop physics -- is exercised
end to end against a known answer.

Analytic basis
--------------
The Brune (1970) far-field displacement pulse whose Fourier amplitude spectrum is
exactly the omega-squared model

    |Omega(f)| = Omega0 / (1 + (f/fc)^2)

is

    u(t) = Omega0 * (2*pi*fc)^2 * t * exp(-2*pi*fc*t) * H(t)

because  FT{ t * exp(-a t) H(t) } = 1 / (a + i*2*pi*f)^2  with a = 2*pi*fc, giving
|FT| = 1 / [ (2*pi*fc)^2 * (1 + (f/fc)^2) ].  Multiplying by Omega0*(2*pi*fc)^2
recovers the plateau Omega0 exactly.  This makes Omega0 an exact, analytically known
ground truth rather than a numerical approximation.

Reference: Brune, J. N. (1970), JGR 75(26), 4997-5009; correction (1971) JGR 76, 5002.
"""
from __future__ import annotations

import numpy as np
from typing import Dict, Optional, Tuple

# Physical convention used by modules.ibspe.models.compute_source_physics:
#     M0 = 4*pi*rho*beta^3*R*Omega0 / (F * rp * part)
# The generator uses the SAME convention so that any discrepancy found by the tests
# is a code defect, not a disagreement about the free-surface / partition convention.
DEFAULT_RHO = 2700.0      # kg/m^3
DEFAULT_BETA = 3500.0     # m/s  (S-wave)
DEFAULT_F = 0.63          # average S radiation pattern (Boore & Boatwright 1984)
DEFAULT_KC = 0.37         # Brune source-radius constant, r = 0.37*beta/fc
DEFAULT_S = 2.0           # free-surface amplification (Aki & Richards 2002, Ch. 5)


def omega0_from_m0(
    m0: float,
    dist_km: float,
    rho: float = DEFAULT_RHO,
    beta: float = DEFAULT_BETA,
    F: float = DEFAULT_F,
    rp: float = 1.0,
    part: float = 1.0,
    free_surface: float = DEFAULT_S,
) -> float:
    """
    Low-frequency displacement plateau Omega0 (m*s) recorded at a free-surface
    receiver for a given seismic moment:

        Omega0 = M0 * F * S * rp * part / (4*pi*rho*beta^3*R)

    This is the exact inverse of modules.ibspe.models.compute_source_physics, so a
    perfect pipeline recovers M0 exactly.
    """
    R_m = dist_km * 1000.0
    return (m0 * F * free_surface * rp * part) / (4.0 * np.pi * rho * (beta ** 3) * R_m)


def m0_from_mw(mw: float) -> float:
    """Hanks & Kanamori (1979): Mw = (2/3)(log10 M0 - 9.1), M0 in N*m."""
    return 10.0 ** (1.5 * mw + 9.1)


def mw_from_m0(m0: float) -> float:
    return (2.0 / 3.0) * (np.log10(m0) - 9.1)


def stress_drop_mpa(m0: float, fc: float, beta: float = DEFAULT_BETA, kc: float = DEFAULT_KC) -> float:
    """Brune (1970) static stress drop, d_sigma = (7/16) M0 / r^3, r = kc*beta/fc."""
    r = kc * beta / fc
    return (7.0 / 16.0) * m0 / (r ** 3) / 1.0e6


def fc_from_stress_drop(
    m0: float, ds_mpa: float, beta: float = DEFAULT_BETA, kc: float = DEFAULT_KC
) -> float:
    """Invert the stress-drop relation for the corner frequency."""
    r = ((7.0 / 16.0) * m0 / (ds_mpa * 1.0e6)) ** (1.0 / 3.0)
    return kc * beta / r


def brune_displacement_pulse(t: np.ndarray, omega0: float, fc: float) -> np.ndarray:
    """Analytic Brune far-field displacement pulse (m); FAS plateau is exactly omega0."""
    a = 2.0 * np.pi * fc
    u = np.zeros_like(t, dtype=float)
    pos = t >= 0.0
    u[pos] = omega0 * (a ** 2) * t[pos] * np.exp(-a * t[pos])
    return u


def apply_tstar(x: np.ndarray, fs: float, t_star: float) -> np.ndarray:
    """Apply the attenuation operator exp(-pi*f*t*) to a time series (zero-phase)."""
    if t_star <= 0.0:
        return x.copy()
    n = x.size
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    return np.fft.irfft(X * np.exp(-np.pi * f * t_star), n=n)


def make_synthetic_record(
    mw: float,
    fc: float,
    dist_km: float = 20.0,
    t_star: float = 0.0,
    fs: float = 100.0,
    pre_s: float = 10.0,
    post_s: float = 20.0,
    motion: str = "Velocity",
    snr: Optional[float] = None,
    rho: float = DEFAULT_RHO,
    beta: float = DEFAULT_BETA,
    F: float = DEFAULT_F,
    seed: Optional[int] = 1234,
) -> Dict[str, object]:
    """
    Build one synthetic record with fully known source parameters.

    Returns a dict with the time series, sampling rate, the index of the phase
    arrival, and the exact ground-truth parameter set.
    """
    rng = np.random.default_rng(seed)

    m0 = m0_from_mw(mw)
    omega0 = omega0_from_m0(m0, dist_km, rho=rho, beta=beta, F=F)

    n_pre = int(round(pre_s * fs))
    n_post = int(round(post_s * fs))
    n = n_pre + n_post
    t_rel = (np.arange(n) - n_pre) / fs          # 0 at the arrival

    # Band-limited Brune pulse built in the frequency domain.
    # The discrete pulse is the inverse DFT of the exact continuous spectrum
    # Omega0 a^2 / (a + i 2 pi f)^2, delayed to the arrival, so its amplitude spectrum
    # is the Brune spectrum at every DFT frequency up to Nyquist. Sampling the pulse
    # in the time domain would alias its high-frequency tail.
    a_c = 2.0 * np.pi * fc
    fk = np.fft.rfftfreq(n, d=1.0 / fs)
    U = omega0 * a_c ** 2 / (a_c + 1j * 2.0 * np.pi * fk) ** 2 * np.exp(-1j * 2.0 * np.pi * fk * pre_s)
    disp = np.fft.irfft(U * fs, n=n)
    if t_star > 0.0:
        disp = apply_tstar(disp, fs, t_star)

    # Differentiate in the frequency domain (exact for the sampled signal).
    # A central finite difference (np.gradient) would attenuate high frequencies by
    # sin(2 pi f dt) / (2 pi f dt).
    def _spectral_derivative(x):
        n = x.size
        X = np.fft.rfft(x)
        w = 2.0 * np.pi * np.fft.rfftfreq(n, d=1.0 / fs)
        return np.fft.irfft(1j * w * X, n=n)

    if motion.lower().startswith("disp"):
        data = disp
    elif motion.lower().startswith("acc"):
        data = _spectral_derivative(_spectral_derivative(disp))
    else:
        data = _spectral_derivative(disp)        # velocity (m/s)

    if snr is not None and snr > 0:
        sig_rms = float(np.sqrt(np.mean(data[n_pre:] ** 2)))
        noise = rng.normal(0.0, sig_rms / snr, size=n)
        data = data + noise

    truth = {
        "Mw": mw,
        "M0": m0,
        "fc": fc,
        "Omega0": omega0,
        "t_star": t_star,
        "dist_km": dist_km,
        "stress_drop_mpa": stress_drop_mpa(m0, fc, beta=beta),
        "radius_m": DEFAULT_KC * beta / fc,
        "rho": rho,
        "beta": beta,
        "F": F,
    }

    return {
        "data": data,
        "fs": fs,
        "arrival_index": n_pre,
        "arrival_time_s": pre_s,
        "motion": motion,
        "truth": truth,
    }


def make_obspy_trace(record: Dict[str, object], station: str = "SYN", channel: str = "HHZ"):
    """Wrap a synthetic record in an ObsPy Trace with the SAC headers the app expects."""
    from obspy import Trace, UTCDateTime
    from obspy.core.util import AttribDict

    tr = Trace(data=np.asarray(record["data"], dtype=float))
    tr.stats.sampling_rate = float(record["fs"])
    tr.stats.station = station
    tr.stats.channel = channel
    tr.stats.network = "XX"
    tr.stats.starttime = UTCDateTime(2020, 1, 1, 0, 0, 0)
    truth = record["truth"]
    tr.stats.sac = AttribDict({
        "b": 0.0,
        "a": float(record["arrival_time_s"]),                 # P pick
        "t0": float(record["arrival_time_s"]),                # S pick
        "dist": float(truth["dist_km"]),
        "evdp": 0.0,
    })
    tr.stats.motion_domain = str(record["motion"])
    return tr
