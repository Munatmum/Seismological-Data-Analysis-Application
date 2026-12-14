"""
Forward synthetics for testing and for the offline demo project.

Two levels, both deliberately simple and both exact in the quantity that matters for
validation -- the ARRIVAL TIMES:

* :func:`synthetic_rf` builds a receiver function directly, as Gaussian pulses at the
  ray-theoretical delays of the direct conversion and the crustal multiples for a
  layered model. Times come from the same equations the H-kappa search inverts
  (Zhu & Kanamori 2000), so a recovery test measures the search, not the synthetic.
* :func:`synthetic_zr` convolves a source wavelet with a known impulse response to make
  a Z/R pair, which is what the deconvolution tests invert. The "true" answer is then
  known exactly, independent of any deconvolution method.

Amplitudes
----------
Conversion amplitudes use the weak-contrast first-order form

    A_Ps = (p Vs_below / cos j) * (dVs / Vs_mean),      cos j = Vs_below * eta_s

which has the right behaviour -- proportional to the velocity contrast, vanishing at
normal incidence, growing with ray parameter -- and is adequate for exercising the
pipeline. It is NOT a substitute for a propagator-matrix or reflectivity computation
(Kennett 1983; Haskell 1953): do not read quantitative impedance contrasts off these
amplitudes. Multiple amplitudes are empirical scalings of the primary, with the
polarity of PsPs+PpSs reversed, as observed for a velocity increase at the Moho.

No Streamlit, ObsPy or database imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "Layer",
    "LayeredModel",
    "CRUST1_LIKE",
    "phase_table",
    "gaussian_pulse",
    "ricker",
    "synthetic_rf",
    "synthetic_zr",
    "synthetic_station_set",
]


# ---------------------------------------------------------------------------
# Model description
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Layer:
    """One homogeneous layer above the half space."""

    thickness_km: float
    vp: float          # km/s
    vs: float          # km/s
    rho: float = 2.7   # g/cm^3

    @property
    def kappa(self) -> float:
        return self.vp / self.vs


@dataclass
class LayeredModel:
    """A stack of layers over a half space, described from the surface down."""

    layers: List[Layer]
    half_space: Layer

    @property
    def total_thickness(self) -> float:
        return float(sum(layer.thickness_km for layer in self.layers))

    @property
    def moho_depth(self) -> float:
        """Depth of the deepest interface -- the one whose multiples are modelled."""
        return self.total_thickness

    @property
    def bulk_vp(self) -> float:
        """Thickness-weighted mean P velocity of the layered part."""
        if not self.layers:
            return self.half_space.vp
        t = np.array([l.thickness_km for l in self.layers], dtype=float)
        v = np.array([l.vp for l in self.layers], dtype=float)
        return float(np.sum(t) / np.sum(t / v))

    @property
    def bulk_kappa(self) -> float:
        """Thickness-weighted mean Vp/Vs of the layered part."""
        if not self.layers:
            return self.half_space.kappa
        t = np.array([l.thickness_km for l in self.layers], dtype=float)
        vp = np.array([l.vp for l in self.layers], dtype=float)
        vs = np.array([l.vs for l in self.layers], dtype=float)
        vp_bulk = float(np.sum(t) / np.sum(t / vp))
        vs_bulk = float(np.sum(t) / np.sum(t / vs))
        return vp_bulk / vs_bulk

    @classmethod
    def single_crust(cls, h_km: float = 35.0, vp: float = 6.3, kappa: float = 1.75,
                     rho: float = 2.8) -> "LayeredModel":
        """
        One crustal layer over a mantle half space -- the model H-kappa assumes.

        This is the reference model for the recovery test: H and kappa go in, and the
        H-kappa search must get them back.
        """
        return cls(
            layers=[Layer(h_km, vp, vp / kappa, rho)],
            half_space=Layer(0.0, 8.04, 4.47, 3.3),
        )


#: A two-layer crust with a sediment cover, for exercising multi-interface behaviour.
CRUST1_LIKE = LayeredModel(
    layers=[Layer(2.0, 4.2, 2.3, 2.4), Layer(33.0, 6.4, 3.66, 2.8)],
    half_space=Layer(0.0, 8.04, 4.47, 3.3),
)


# ---------------------------------------------------------------------------
# Wavelets
# ---------------------------------------------------------------------------


def gaussian_pulse(time: np.ndarray, centre: float, gauss_a: float, amplitude: float = 1.0) -> np.ndarray:
    """
    Unit-height Gaussian matching the deconvolution low-pass ``G(w)=exp(-w^2/4a^2)``.

    The inverse transform of that filter is ``(a/sqrt(pi)) exp(-a^2 t^2)``; normalising
    to unit height gives ``exp(-a^2 t^2)``, so a synthetic built from these pulses is
    directly comparable with a receiver function produced at the same ``gauss_a``.
    """
    t = np.asarray(time, dtype=float) - float(centre)
    return float(amplitude) * np.exp(-(float(gauss_a) ** 2) * t * t)


def ricker(dt: float, npts: int, f0: float = 2.0) -> np.ndarray:
    """
    Zero-phase Ricker wavelet of dominant frequency ``f0``, centred in the window.

    Used as the source wavelet for the deconvolution tests: it is broadband enough to
    make the deconvolution non-trivial and symmetric enough that any phase error in the
    estimator shows up immediately.
    """
    t = (np.arange(npts, dtype=float) - npts / 2.0) * dt
    arg = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * arg) * np.exp(-arg)


# ---------------------------------------------------------------------------
# Receiver function synthesis
# ---------------------------------------------------------------------------


def _conversion_amplitude(vs_above: float, vs_below: float, rayp: float) -> float:
    """Weak-contrast P-to-SV conversion strength; see module docstring."""
    eta_s_sq = 1.0 / (vs_below * vs_below) - rayp * rayp
    if eta_s_sq <= 0:
        return 0.0
    cos_j = vs_below * np.sqrt(eta_s_sq)
    vs_mean = 0.5 * (vs_above + vs_below)
    if cos_j <= 0 or vs_mean <= 0:
        return 0.0
    return float((rayp * vs_below / cos_j) * ((vs_below - vs_above) / vs_mean))


def phase_table(
    model: LayeredModel,
    rayp: float = 0.06,
    include_multiples: bool = True,
    multiple_scale: Tuple[float, float] = (0.45, 0.35),
    direct_p_amplitude: float = 1.0,
    conversion_gain: float = 1.0,
) -> Tuple[List[Tuple[str, float, float]], Dict[str, float]]:
    """
    The (name, delay, amplitude) list that defines the impulse response.

    This is the single place phase times are computed; :func:`synthetic_rf` renders it
    as Gaussian pulses and :func:`synthetic_zr` renders it as delta spikes, so the two
    can never drift apart.

    Args:
        model: layered model; the deepest interface is treated as the Moho.
        rayp: ray parameter, s/km.
        include_multiples: add PpPs and PsPs+PpSs for the deepest interface.
        multiple_scale: (PpPs, PsPs+PpSs) amplitudes as a fraction of the primary
            conversion; the second is applied with reversed polarity.
        direct_p_amplitude: amplitude of the t = 0 arrival.
        conversion_gain: multiplies every converted phase. Use it to make conversions
            easier to detect in a test without changing their timing.

    Returns:
        ``(phases, truth)``; delays are in seconds after the direct P.
    """
    phases: List[Tuple[str, float, float]] = [("P", 0.0, float(direct_p_amplitude))]
    truth: Dict[str, float] = {
        "H_km": model.moho_depth,
        "kappa": model.bulk_kappa,
        "vp": model.bulk_vp,
        "rayp": float(rayp),
    }

    t_ps_cumulative = 0.0
    depth = 0.0
    for i, layer in enumerate(model.layers):
        below = model.layers[i + 1] if i + 1 < len(model.layers) else model.half_space
        eta_p_sq = 1.0 / (layer.vp ** 2) - rayp ** 2
        eta_s_sq = 1.0 / (layer.vs ** 2) - rayp ** 2
        if eta_p_sq <= 0 or eta_s_sq <= 0:
            continue                                  # evanescent: no contribution

        t_ps_cumulative += layer.thickness_km * (np.sqrt(eta_s_sq) - np.sqrt(eta_p_sq))
        depth += layer.thickness_km

        amp = _conversion_amplitude(layer.vs, below.vs, rayp) * float(conversion_gain)
        if amp != 0.0:
            phases.append((f"Ps{i + 1}", float(t_ps_cumulative), float(amp)))
        truth[f"t_Ps_interface_{i + 1}"] = float(t_ps_cumulative)
        truth[f"depth_interface_{i + 1}"] = float(depth)

    truth["t_Ps"] = float(t_ps_cumulative)

    if include_multiples and model.layers:
        eta_p_tot = 0.0
        eta_s_tot = 0.0
        for layer in model.layers:
            ep = 1.0 / (layer.vp ** 2) - rayp ** 2
            es = 1.0 / (layer.vs ** 2) - rayp ** 2
            if ep <= 0 or es <= 0:
                continue
            eta_p_tot += layer.thickness_km * np.sqrt(ep)
            eta_s_tot += layer.thickness_km * np.sqrt(es)

        primary = abs(_conversion_amplitude(
            model.layers[-1].vs, model.half_space.vs, rayp)) * float(conversion_gain) or 0.05
        t_ppps = float(eta_s_tot + eta_p_tot)
        t_psps = float(2.0 * eta_s_tot)
        phases.append(("PpPs", t_ppps, float(multiple_scale[0] * primary)))
        phases.append(("PsPs+PpSs", t_psps, float(-multiple_scale[1] * primary)))
        truth["t_PpPs"] = t_ppps
        truth["t_PsPs_PpSs"] = t_psps

    return phases, truth


def synthetic_rf(
    model: LayeredModel,
    rayp: float = 0.06,
    dt: float = 0.05,
    npts: int = 1024,
    tshift: float = 10.0,
    gauss_a: float = 2.5,
    include_multiples: bool = True,
    multiple_scale: Tuple[float, float] = (0.45, 0.35),
    direct_p_amplitude: float = 1.0,
    conversion_gain: float = 1.0,
    noise: float = 0.0,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Receiver function for a layered model at one ray parameter.

    Each phase from :func:`phase_table` is rendered as a unit-height Gaussian of width
    ``gauss_a``, matching what a deconvolution at the same ``gauss_a`` produces from a
    delta-function response. That correspondence is what lets a test compare a recovered
    receiver function with this synthetic waveform-for-waveform.

    Returns:
        ``(rf, time, truth)``; ``time`` runs from ``-tshift``.
    """
    time = np.arange(npts, dtype=float) * dt - float(tshift)
    phases, truth = phase_table(
        model, rayp, include_multiples, multiple_scale, direct_p_amplitude, conversion_gain
    )

    rf = np.zeros(npts, dtype=float)
    for _name, delay, amp in phases:
        rf += gaussian_pulse(time, delay, gauss_a, amp)

    truth.update({"gauss_a": float(gauss_a), "dt": float(dt), "tshift": float(tshift)})

    if noise > 0:
        rng = np.random.default_rng(seed)
        rf = rf + rng.normal(0.0, float(noise) * abs(direct_p_amplitude), size=npts)

    return rf, time, truth


def synthetic_zr(
    model: LayeredModel,
    rayp: float = 0.06,
    dt: float = 0.05,
    npts: int = 1024,
    tshift: float = 10.0,
    wavelet_f0: float = 1.5,
    noise: float = 0.0,
    seed: Optional[int] = None,
    conversion_gain: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Vertical and radial waveforms whose exact impulse response is known.

    The impulse response is a train of DELTA SPIKES at the phase delays -- not a
    band-limited waveform. That matters: deconvolving R by Z at Gaussian width ``a``
    then returns, exactly, the sum of unit-height Gaussians of width ``a`` at those
    delays, i.e. ``synthetic_rf(model, gauss_a=a)``. A test can therefore compare the
    recovered receiver function against a closed-form expectation sample by sample,
    rather than only checking peak positions.

    The radial component is that spike train convolved with a source wavelet; the
    vertical is the same wavelet alone at t = 0. Any correct deconvolution must remove
    the wavelet whatever it was.

    Returns:
        ``(z, r, true_response, truth)`` -- all three arrays share a time base starting
        ``tshift`` seconds before the direct P. ``true_response`` is the spike train.
    """
    phases, truth = phase_table(model, rayp, conversion_gain=conversion_gain)
    truth.update({"dt": float(dt), "tshift": float(tshift)})

    # Delta spikes: a continuous-time delta of area `amp` is amp/dt in one sample.
    true_rf = np.zeros(npts, dtype=float)
    for _name, delay, amp in phases:
        idx = int(round((delay + tshift) / dt))
        if 0 <= idx < npts:
            true_rf[idx] += amp / dt

    # Zero-LAG kernel: the Ricker is built centred in its window, so it is rotated to
    # put its peak at index 0. Convolving with a zero-lag kernel preserves the timing of
    # whatever it is convolved with, instead of delaying everything by half a window.
    kernel = np.fft.ifftshift(ricker(dt, npts, f0=wavelet_f0))

    nfft = int(2 ** np.ceil(np.log2(2 * npts)))
    W = np.fft.rfft(kernel, n=nfft)
    radial = np.fft.irfft(np.fft.rfft(true_rf, n=nfft) * W * dt, n=nfft)[:npts]

    # The vertical carries the wavelet aligned with the direct P, i.e. at t = 0, which
    # in this time base is sample index round(tshift/dt).
    spike = np.zeros(npts)
    spike[int(round(tshift / dt))] = 1.0 / dt
    vertical = np.fft.irfft(np.fft.rfft(spike, n=nfft) * W * dt, n=nfft)[:npts]

    if noise > 0:
        rng = np.random.default_rng(seed)
        scale = float(np.max(np.abs(vertical))) * float(noise)
        vertical = vertical + rng.normal(0.0, scale, npts)
        radial = radial + rng.normal(0.0, scale, npts)

    truth["wavelet_f0"] = float(wavelet_f0)
    truth["conversion_gain"] = float(conversion_gain)
    return vertical, radial, true_rf, truth


def synthetic_station_set(
    model: Optional[LayeredModel] = None,
    n_events: int = 20,
    rayp_range: Tuple[float, float] = (0.045, 0.078),
    baz_range: Tuple[float, float] = (0.0, 360.0),
    dt: float = 0.05,
    npts: int = 1024,
    tshift: float = 10.0,
    gauss_a: float = 2.5,
    noise: float = 0.02,
    seed: int = 20260912,
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    """
    A station's worth of synthetic receiver functions spanning a range of ray parameters.

    The ray-parameter spread is what makes H and kappa separable, so the default range
    corresponds to roughly 30-95 degrees epicentral distance for teleseismic P.

    Returns:
        ``(records, truth)`` where each record has ``data``, ``time``, ``rayp``, ``baz``
        and ``label`` -- the shape :class:`modules.receiver_function.core.hk.RFTrace` expects.
    """
    model = model or LayeredModel.single_crust(35.0, 6.3, 1.75)
    rng = np.random.default_rng(seed)

    rayps = np.linspace(rayp_range[0], rayp_range[1], n_events)
    bazs = rng.uniform(baz_range[0], baz_range[1], n_events)

    records: List[Dict[str, object]] = []
    truth: Dict[str, float] = {}
    for i, (p, baz) in enumerate(zip(rayps, bazs)):
        rf, time, tr = synthetic_rf(
            model, rayp=float(p), dt=dt, npts=npts, tshift=tshift,
            gauss_a=gauss_a, noise=noise, seed=int(rng.integers(0, 2 ** 31)),
        )
        records.append({
            "label": f"SYN{i + 1:03d}",
            "data": rf,
            "time": time,
            "rayp": float(p),
            "baz": float(baz),
            "magnitude": float(rng.uniform(5.6, 7.2)),
        })
        truth = tr
    truth["n_events"] = float(n_events)
    return records, truth
