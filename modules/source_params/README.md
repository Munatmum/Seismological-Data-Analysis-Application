# Source Parameters Module

Spectral source parameters of local earthquakes: seismic moment, moment
magnitude, corner frequency, source radius and stress drop, with station
attenuation and site response. The module is reached through the
**Source Parameters** page (`pages/2_📊_Source_Parameters.py`). This package
prepares the spectra and combines the results; the Bayesian inversion itself is
the `modules/ibspe` package, and the machine-learning estimator is in
`modules/ml/source_params`.

---

## 1. Page

| Tab | Contents |
|---|---|
| Analysis | waveforms (SAC files, the Data Processing stream or the Earthquake Location event), response removal, phase windows and spectra |
| Results | P-wave and S-wave spectra and windows: all spectra overlaid, signal against noise for each trace |
| 🔬 Iterative Bayesian (IB-SPE) | the iterative Bayesian inversion and its diagnostics (see `modules/ibspe/README.md`) |
| AI Dashboard | trace quality assessment, anomaly detection, CNN predictions, processing monitor and summary |
| Logs | the processing log of the session |
| About & Help | method summary and guidance |

---

## 2. Files

```
modules/source_params/
├── waveform_io.py            waveform reading and instrument-response removal
├── windowing.py              phase windows, tapering, SNR weights, spectrum extraction
├── spectral.py               amplitude spectra, motion domains, Brune spectra
├── composite.py              event and station identification; vector-sum station composites
├── from_location.py          reading the Earthquake Location event and its waveforms
├── event_combination.py      one value per earthquake from the station estimates
├── event_combination_ui.py   the page section that shows the event-level values
└── util.py                   small shared helpers
```

The page itself is `pages/2_📊_Source_Parameters.py`.

---

## 3. Inputs and outputs

- **Reads:** SAC waveforms with SAC_PZs or StationXML, waveforms already
  corrected on the Data Processing page, or the event of the Earthquake
  Location module with its picks and hypocentre.
- **Writes:** spectra, station and event tables of Ω₀, f~c~, M~0~, M~W~,
  source radius, stress drop and t*, figures, and the complete result folder
  of the IB-SPE Export Suite.
- **Passes on:** source parameters in the session for the other pages.

---

## 4. Method

1. **Response removal** with ObsPy, deconvolved directly to the chosen motion
   domain (velocity by default).
2. **Windowing.** The phase window starts shortly before the pick; the noise
   window is the equal-length interval before it. A cosine taper of fixed
   duration (0.10 s per end) is applied and its coherent gain restored.
3. **Spectrum.** The Fourier amplitude spectrum on a one-sided frequency
   axis, masked where the signal-to-noise ratio is below the threshold.
4. **Station composite.** The vector sum of the components, the quantity the
   radiation-pattern factor is defined for.
5. **Inversion** by IB-SPE (`modules/ibspe`).
6. **Event combination.** The station estimates of one earthquake are pooled
   with a random-effects model (REML), with bootstrap intervals, so each
   earthquake receives one value with an uncertainty that includes the
   scatter between stations.

The constants (density, velocities, radiation-pattern factor, free-surface
factor, k~c~) and their sources are tabulated in the main `README.md`, section
"Source-Parameter Methodology and Assumptions".

---

## 5. Scripted use

```python
from modules.source_params.waveform_io import load_corrected_traces
from modules.source_params.windowing import extract_spectra

traces, raw = load_corrected_traces("sac_dir", paz_dir="pz_dir",
                                    f_min=0.4, f_max=40.0, motion_type="Velocity")
tr, fname, dist_km = traces[0]
spectra = extract_spectra(tr, fname, phase="S", win_duration=2.0)
```

---

## 6. Tests

```bash
python -m pytest tests/source_params -q
```

| File | What it checks |
|---|---|
| `test_synthetic_recovery.py` | waveforms from an analytic Brune source driven through the whole chain; recovery of the known parameters |
| `test_single_station_attenuation.py` | single-station attenuation and waveform loading |
| `test_kappa_distance.py` | κ against distance across stations (Anderson & Hough 1984) |
| `test_event_combination.py` | coverage of the event-level intervals on synthetic data with a known truth |
| `test_from_location.py` | reading the Earthquake Location event |
| `test_convergence_criterion.py` | the convergence rule changes only the status label |
| `test_statistics_and_structure.py` | convergence diagnostics, the t* slope posterior, separation of computation from the page |

---

## 7. Known limitations

- Single-station M~W~ scatters by ±0.2–0.4 against a catalogue value; only a
  systematic offset across many events indicates a problem.
- When f~c~ lies outside the analysis band, the posterior rests on the prior
  bound and M~W~ is biased high; such events are flagged in the `status`
  column.
- One t* per station is assumed for the whole event set.
- Stress drop is proportional to f~c~³, so a 20 % error in f~c~ is a factor
  of 1.7 in stress drop.

---

## 8. Further documentation

- Main `README.md`, section "Source-Parameter Methodology and Assumptions".
- `modules/ibspe/README.md` for the Bayesian inversion.
- `docs/USER_GUIDE.md`, section 4.3.
