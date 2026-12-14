# IB-SPE Module (Iterative Bayesian Source Parameter Estimation)

The inversion engine of the Source Parameters page: corner frequency, spectral
plateau, seismic moment and stress drop of each event, together with the
station attenuation and site response, estimated iteratively from the spectra
of many events recorded at one station. The engine is used from the
**🔬 Iterative Bayesian (IB-SPE)** tab of the **Source Parameters** page
(`pages/2_📊_Source_Parameters.py`); the spectra it inverts are prepared by
`modules/source_params`.

---

## 1. Page

The IB-SPE tab runs the inversion for one station and shows its diagnostics:

| Tab | Contents |
|---|---|
| 📉 Spectral Fits | pass-0 fits against the converged fits |
| 📡 Attenuation & Residuals | observed-to-synthetic ratios, the Q diagnostic, the stacked residual slope and the t* posterior |
| 🔄 Convergence Trajectory | the path of f~c~ and stress drop from pass 0 to convergence; t* and the parameter updates per iteration |
| 🎯 Final Posteriors & Scaling | the converged parameter table, station results (Q, κ₀, stress drop), the attenuation-leakage test, posteriors and scaling |
| 🌐 Site Response & κ₀ | the site term K(f) and κ₀ |
| ⚖️ Model Comparison (LOO) | Brune, Boatwright and ω-cube models compared by PSIS leave-one-out cross-validation |
| 🧪 Synthetic Coverage | empirical against nominal coverage of the credible intervals on synthetic events |
| 💾 Export Suite | tables, figures, posteriors and "Save all results" |

---

## 2. Files

```
modules/ibspe/
├── models.py                  Brune, Boatwright and ω-cube spectra; M0, Mw, radius, stress drop
├── bayesian.py                per-event MCMC (emcee) on Ω0, fc and the noise scale
├── iterative_engine.py        the iterative loop: pass 0, station t*, correction, re-inversion
├── band_attenuation.py        frequency-dependent Q(f) = Q0 f^η from one station
├── q_invariance.py            Q from the distance invariance of the corner frequency
├── distance_diagnostics.py    test for attenuation leaking into the corner frequency
├── moment_distance.py         test of the geometrical-spreading assumption
├── diagnostics.py             rank-normalised split-R̂ and ESS (Vehtari et al. 2021)
├── posterior_analysis.py      posterior summaries, LOO cross-validation, coverage
├── synthetic_generator.py     synthetic catalogues for coverage tests
├── station_compare.py         per-station results of one campaign side by side
├── summary_tables.py          one table of Q, κ0 and stress drop
├── plot_generator.py          publication figures
├── exporter.py                export and reproducibility files
├── bulk_export.py             "Save all results" into the project folder
└── ui.py                      the IB-SPE tab
```

---

## 3. Inputs and outputs

- **Reads:** for each event at one station, the frequencies and amplitude
  spectrum (with its motion domain), the hypocentral distance, and optionally
  the noise spectrum.
- **Writes:** per-event Ω₀, f~c~, M~0~, M~W~, source radius and stress drop with
  credible intervals; the station t* (or κ₀ and Q); the site term K(f);
  convergence and model-comparison diagnostics; figures and tables.

---

## 4. Method

- **Forward model.** A velocity spectrum, Brune (n = 2), Boatwright or
  ω-cube.
- **Per-event inversion.** An `emcee` ensemble sampler on ln Ω₀, ln f~c~ and
  ln σ, Gaussian in the logarithm of the spectrum with a 1/f weighting, priors
  uniform in log space.
- **Station attenuation.** Pass 0 fits the uncorrected spectra. Each
  iteration then estimates t* from the slope of the stacked log-residual
  above 6 Hz (a weighted Student-t fit with an effective sample size),
  corrects every spectrum by exp(+π f t*) and re-inverts. With five or more
  events spanning a factor of two in distance, t* is split into a site term
  κ₀ and a path term R/(Qβ). Positivity and the upper bound of t* are prior
  support, never clipping.
- **Uncertainty.** The uncertainty of t* is carried into f~c~, M~0~ and stress
  drop by refitting each event at three t* values (Gauss–Hermite nodes) and
  pooling the posteriors.
- **Convergence.** The loop stops when the station attenuation stops
  changing; the MCMC is checked with split-R̂ < 1.01 and ESS > 400.

The physics constants and the complete derivation are in the main
`README.md`, section "Source-Parameter Methodology and Assumptions".

---

## 5. Scripted use

```python
from modules.ibspe import IterativeBayesianInversion

events = [{"name": "ev1", "freqs": f1, "spec": v1, "dist_km": 32.0, "domain": "Velocity"},
          {"name": "ev2", "freqs": f2, "spec": v2, "dist_km": 58.0, "domain": "Velocity"}]
inv = IterativeBayesianInversion("CI.PASC", events, phase="S", fmin=0.4, fmax=40.0)
result = inv.run_full_inversion()
```

---

## 6. Tests

```bash
python -m pytest tests/ibspe tests/ibspe_bulk -q
```

| File | What it checks |
|---|---|
| `tests/ibspe/test_ibspe.py` | forward models, synthetic events and MCMC, the iterative engine and its figures |
| `tests/ibspe_bulk/test_bulk_export.py` | "Save all results" on a synthetic inversion |

The recovery of known source parameters from synthetic waveforms is tested in
`tests/source_params` (see `modules/source_params/README.md`).

---

## 7. Known limitations

- In the station model, one t* holds for the whole event set; event-specific
  path differences are absorbed into the residual.
- The site term K(f) is the post-fit residual stack, so unmodelled source
  complexity leaks into it. Without a reference station it is scaled to unity
  over a declared band and is not an absolute amplification.
- When f~c~ lies outside the analysis band, the posterior rests on the prior
  bound and the event is flagged.

---

## 8. Further documentation

- Main `README.md`, section "Source-Parameter Methodology and Assumptions".
- `modules/source_params/README.md`.
- `docs/USER_GUIDE.md`, section 4.3.
