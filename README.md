# Seismological Data Analysis Application

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25178668.svg)](https://doi.org/10.5281/zenodo.25178668)

A modular graphical application, built with Streamlit, for the analysis of
earthquake waveform data. It brings the main steps of an earthquake study into
one interface: data preparation, phase picking and location, source parameters,
moment tensor inversion, focal mechanisms and receiver functions, with an
optional machine-learning layer.

## Modules

| Page | What it does |
|---|---|
| Data Processing | Reads SEED, miniSEED and SAC archives; downloads waveforms and metadata from FDSN services; removes the instrument response; filters, cuts and writes SAC files with event and pick headers; spectrum quality control. |
| Earthquake Location | Manual and automatic phase picking, 1-D and 3-D travel times, linearised and probabilistic (MCMC) location, magnitudes (M~L~, M~d~, mb), error ellipses and catalogue export. |
| Source Parameters | Spectral source parameters (Ω₀, f~c~, M~0~, M~W~, stress drop) by iterative Bayesian inversion with station attenuation (IB-SPE), plus a CNN estimator. |
| Moment Tensor | Full and deviatoric moment tensor inversion with layered-medium Green's functions, variance reduction, depth search and source-type plots. |
| Focal Mechanism | First-motion and amplitude-ratio focal mechanism grid search, nodal-plane uncertainty and stress inversion. |
| Receiver Function | Project-based receiver function workflow: deconvolution, quality control, stacking, H–κ analysis and CCP cross-sections; joint inversion with dispersion from scripts. |
| User Guide | The user guide inside the application. |

## Folder structure

```
streamlit_app/
├── main.py                 entry point (landing page and navigation)
├── pages/                  one Streamlit page per module
├── modules/                computational code, one package per module, each with a README.md
│   ├── data_processing/
│   ├── location/
│   ├── source_params/
│   ├── ibspe/              iterative Bayesian source-parameter estimation
│   ├── mtinv/              moment tensor inversion
│   ├── mechanism/          moment tensor algebra, beachballs, radiation patterns
│   ├── focmec/             focal mechanisms
│   ├── receiver_function/
│   └── ml/                 phase picker, quality control, location and source-parameter models
├── utils/                  shared helpers (theme, maps)
├── tools/                  command-line helpers (test runner, ML environment check, batch location)
├── tests/                  automated tests, one folder per module
├── sample_data/            open example data for every module (see sample_data/README.md)
├── static/                 map outlines used by the plots
├── docs/                   user guide and method notes
└── .streamlit/config.toml  Streamlit settings
```

Folders that the application creates while it is used (for example
`extracted_seismic_data/`, location projects and receiver-function projects) are
written where the user chooses, and are not part of the source tree.

## Installation

Python 3.10 or later is required; the application was tested with Python 3.12 and 3.13.

```bash
cd streamlit_app
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tools/check_ml_env.py       # confirms the deep-learning pickers are ready
```

`requirements.txt` installs everything, including PyTorch and SeisBench for the
deep-learning phase pickers (PhaseNet, EQTransformer, GPD, EQTP) and the CNN
source-parameter model. On Linux the default PyTorch build includes the NVIDIA
CUDA libraries (about 5 GB). For a CPU-only installation (about 1 GB), install
PyTorch first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The picker weights are downloaded the first time each picker is used, so that
first run needs network access.

`requirements-lock.txt` records the exact versions with which the application
was tested.

## Running

```bash
streamlit run main.py
```

The application opens in the browser at `http://localhost:8501`. Each module is
reached from the landing page or the sidebar. Results stay in the session while
moving between pages, and every module can export its results, figures and the
settings used.

## Example data

Every module has an **🧪 Example data** option, so the application can be tried
without downloading anything:

- a Mw 4.5 Ridgecrest aftershock (2019-07-07) recorded by 32 stations of the
  Southern California Seismic Network, with analyst picks, polarities and
  responses, for Data Processing, Earthquake Location, Source Parameters,
  Moment Tensor and Focal Mechanism;
- 275 teleseismic events at station XI.RAYN (Ar Rayn, Saudi Arabia, 1995–1997)
  for Receiver Function.

`sample_data/README.md` lists the files, the reference answers and the data
citations.

## Tests

```bash
python tools/run_all_tests.py
```

runs every test under `tests/` and writes a summary to `tests_summary.txt`.
Single modules can be run with `python -m pytest tests/<module>`.

## Documentation

- `docs/USER_GUIDE.md`: how to use each page (also shown inside the application).
- `docs/EARTHQUAKE_LOCATION.md`: location methods and their verification.
- `docs/FOCAL_MECHANISM.md`: focal mechanism and stress inversion methods.
- `docs/MOMENT_TENSOR.md`: moment tensor inversion methods.
- The section below documents the source-parameter method.
- `modules/<package>/README.md`: one for each package under `modules/`, with the
  same eight sections (page, files, inputs and outputs, method, scripted use,
  tests, known limitations, further documentation). The receiver-function
  README also holds that module's method notes.

## Adding a module

1. Put the computational code in a new package under `modules/`, without
   Streamlit calls, so that it can be tested on its own.
2. Add a page under `pages/` named `N_<icon>_<Name>.py` that builds the interface
   and calls the package.
3. Register the page in `main.py`.
4. Add tests under `tests/<module>/`.
5. Add a `README.md` to the package with the same eight sections as the
   other module READMEs.

## Source-Parameter Methodology and Assumptions

This section documents exactly what the Source Parameters module computes, which
conventions it uses, and where each constant comes from. Read it before publishing
numbers from this module.

### Processing chain

1. **Instrument response removal** — `load_corrected_traces()`. ObsPy
   `remove_response()` with `water_level=60` and a cosine `pre_filt` of
   `[0.25·f_min, f_min, f_max, 1.15·f_max]`, deconvolving directly to the selected
   motion domain (`DISP` / `VEL` / `ACC`). Velocity is the default and the
   recommended setting. No separate integration step is used when a response is
   available, so there is no risk of double integration; integration is applied only
   in the `already_deconvolved` branch.
2. **Windowing** — `extract_spectra()`. The phase window starts `pre_pad_s` (default
   0.1 s) before the pick and runs for the configured duration, or to the `f`/`t1`
   marker in pick mode. The noise window is the equal-length interval immediately
   preceding the signal window.
3. **Tapering** — a cosine ramp of **fixed duration** (`TAPER_SECONDS = 0.10 s` per
   end), not a fixed fraction of the window. The taper is applied inside
   `one_sided_amp_spectrum()`, which divides by the taper's coherent gain
   `mean(w)` (Harris 1978) so that the amplitude is restored.
4. **Spectrum** — `one_sided_amp_spectrum()` returns the Fourier amplitude spectrum
   of a transient on a one-sided frequency axis:

   ```
   |U(f)| = |rfft(x·w)| · dt / mean(w)
   ```

   "One-sided" refers to the frequency axis only. Amplitudes are **not** doubled,
   because the seismological plateau Ω₀ is defined as the plain Fourier transform
   magnitude. `nfft` is zero-padded to the next power of two.
5. **SNR masking** — `compute_snr_weights()` keeps only frequencies where
   signal/noise ≥ threshold (default 2).
6. **Station composite** — `compute_station_composites()` combines components as the
   **vector sum** `sqrt(Σ|Uᵢ(f)|²)`, which is the quantity the radiation-pattern
   factor F is defined for.
7. **Inversion** — `modules/ibspe`. See below.

### Forward model

The fitted model is a **velocity** spectrum. Spectra arriving in another motion
domain are converted to velocity on ingest by `IterativeBayesianInversion._prepare_event_data`;
payloads declare their domain with a `"domain"` key.

```
V(f) = 2π f · Ω₀ / (1 + (f/f_c)^n)          Brune (1970),  n = 2
V(f) = 2π f · Ω₀ / sqrt(1 + (f/f_c)^4)      Boatwright (1980)
V(f) = 2π f · Ω₀ / (1 + (f/f_c)^3)          omega-cube
```

Path attenuation is handled **iteratively**, not inside the per-event likelihood:
Pass 0 fits the uncorrected spectra; each subsequent iteration estimates a station
`t*` from the slope of the stacked log-residual above `hf_fit_min_freq` (default
6 Hz), corrects every spectrum by `exp(+π f t*)`, and re-inverts. `(Ω₀, f_c, t*)` are
therefore **not** jointly sampled per event — `t*` is a station-level parameter
estimated from the residual stack. This breaks the strong `f_c`–`t*` trade-off that
would otherwise make a single-station joint inversion poorly identified, at the cost
of assuming one `t*` per station across the whole event set.

### Inversion

`emcee` ensemble sampler on `θ = [ln Ω₀_norm, ln f_c, ln σ]`, with the spectrum
normalised by its maximum for numerical conditioning and rescaled afterwards.
Likelihood is Gaussian in the **natural log** of the spectrum with a `1/f` weighting
(`σ_eff = σ · f/median(f)`) that downweights high frequencies. Priors are uniform in
log space: `ln f_c ∈ [−3, 4.5]` (≈0.05–90 Hz), `ln Ω₀_norm ∈ [−10, 10]`. Walkers are
initialised in a tight ball around a `curve_fit` pre-optimum. Diagnostics reported
per event: Gelman–Rubin R̂, ESS, acceptance fraction, posterior correlation
`corr(f_c, Ω₀)`, and an identifiability flag that warns when the corner falls at the
edge of the analysis band.

### Station attenuation t*

`t*` is a **station-level** parameter estimated from the slope of the stacked
log-residual above `hf_fit_min_freq`, not sampled per event:

```
R(f) = a + b f,     b = −π t* / ln 10        (Anderson & Hough 1984)
```

Estimation is weighted least squares using the across-event scatter at each frequency
as the weight. Under the reference prior `p(a,b,s) ∝ 1/s` the marginal posterior of the
slope is Student-t (Gelman et al., *BDA3*, §14.2). Because stacked spectral residuals
are smooth in frequency, the lag-1 autocorrelation ρ of the weighted residuals is used
to form an effective sample size `n_eff = n(1−ρ)/(1+ρ)` (Bartlett 1935), which reduces
the degrees of freedom and inflates the slope variance accordingly.

Positivity and the upper bound `t* ≤ 0.25 s` are imposed as **prior support**, enforced
by rejection. They are never applied by clipping, which would place probability mass on
the boundary and collapse the reported σ exactly where the data are least informative.
If the posterior has no resolvable negative slope, the module reports `t* = 0` with
`status_code = 2` rather than manufacturing a value. Per-iteration diagnostics —
`slope`, `slope_se`, `r_squared`, `rho_lag1`, `n_eff`, `dof`, `truncated_fraction` — are
stored on each `IterationState`.

### Convergence diagnostics

`modules/ibspe/diagnostics.py` implements **rank-normalised split-R̂** and multi-chain
**ESS** via Geyer's initial positive sequence, following Vehtari et al. (2021),
*Bayesian Analysis* 16(2), 667–718. Reported thresholds are the published ones:
R̂ < 1.01 and ESS > 400. Walkers are initialised **over-dispersed** (σ = 0.5 in log
units) relative to the posterior scale, which is what makes R̂ meaningful.

Read these together with the integrated autocorrelation time, also reported: emcee's
walkers interact through the stretch move (Goodman & Weare 2010), so R̂ across walkers
diagnoses ensemble mixing rather than strict multi-chain convergence, and is optimistic
if the whole ensemble is trapped in one mode.

### Physics and constants

```
M₀ = 4π ρ c³ R Ω₀ / (F · S · rp · part)        [N·m]
Mw = (2/3)(log₁₀ M₀ − 9.1)                     M₀ in N·m
r  = k_c β / f_c                               [m]
Δσ = (7/16) M₀ / r³                            [Pa]
```

| Symbol | Default | Meaning and source |
|---|---|---|
| ρ | 2700 kg/m³ | Crustal density (configurable) |
| c | 3500 m/s (S), 6000 m/s (P) | Phase velocity **at the source** |
| R | hypocentral, metres | `sqrt(epicentral² + depth²)` from SAC `DIST`/`GCARC` and `EVDP` |
| F | 0.63 (S), 0.52 (P) | RMS radiation pattern, Boore & Boatwright (1984) |
| S | 2.0 | Free-surface amplification, Aki & Richards (2002) Ch. 5. Set to 1.0 for borehole sensors |
| rp, part | 1.0 | Component partition; 1.0 is correct for a total-vector composite |
| k_c | 0.37 (S), 0.32 (P) | Brune (1970/1971) S; Madariaga (1976) P. Madariaga S is 0.21 |
| β for r | 3500 m/s | The Brune radius uses the **shear** velocity even for P-wave f_c |
| 9.1 | — | Hanks & Kanamori (1979), N·m (16.1 for dyne·cm) |
| 7/16 | — | Eshelby (1957) circular crack |

### Known limitations

- **Single-station estimates**: spectral Mw from one station legitimately scatters
  ±0.2–0.4 magnitude units against a catalogue value. Systematic offsets across many
  events indicate a code or convention problem; scatter of this size does not.
- **Corner outside the band**: if `f_c` falls below `fmin` or above `fmax`, the
  posterior pins to the prior bound and Mw is biased high. The summary table's
  `status` column flags these — do not use flagged events.
- **One `t*` per station** for the whole event set; event-specific path differences
  are absorbed into the residual.
- **Site response `K(f)`** is estimated as the post-fit residual stack, so any
  unmodelled source-spectrum complexity leaks into it.
- **Stress drop is ∝ f_c³**, so a 20% error in `f_c` is a factor of 1.7 in Δσ.
  Treat Δσ as order-of-magnitude unless `f_c` is well inside the band.

### Validation

`tests/source_params/` builds waveforms from an analytic Brune pulse with known
M₀, f_c and t*, and drives them through the module's own code. Pass criteria:
noise-free |ΔMw| ≤ 0.05, f_c within 15%, Δσ within a factor 1.5, and no dependence
of Mw on window length or sampling rate.

```bash
python -m pytest tests/source_params/ -v
```

## Citation

If you use the application in published work, please cite the version you used:

Tijani, M. A., & Abdelfattah, A. K. (2026). *Seismological Data Analysis
Application* (Version 1.0.0) [Computer software]. Zenodo.
https://doi.org/10.5281/zenodo.25178669

The DOI 10.5281/zenodo.25178668 refers to all versions and resolves to the
latest release. `CITATION.cff` holds the same metadata, and the "Cite this
repository" button on GitHub formats it as APA or BibTeX.

## Licence

Copyright (c) 2026 Musa Ayinde Tijani and Ali Kamel Abdelfattah. The
application, including FMSAC Web (`modules/focmec/fmsac_web`,
<https://github.com/ali-kamel-attia/Web-Application-for-Focal-Mechanism-Analysis>),
is released under the MIT Licence; see `LICENSE`.
