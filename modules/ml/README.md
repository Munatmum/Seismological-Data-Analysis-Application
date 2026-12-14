# Machine-Learning Module

The machine-learning layer used by several pages: deep-learning phase pickers,
a starting location, trace quality control and a source-parameter estimator.
Every model reports itself unavailable, with the reason, when its software or
weights are missing; none of them replaces a physical result without showing it
beside the conventional one.

---

## 1. Page

This package has no page of its own. It is used by:

| Page | Model |
|---|---|
| Earthquake Location (🎯 Pick, 📍 Locate) | deep-learning phase pickers; ML starting location |
| Data Processing (🎯 SAC PPK) | deep-learning phase pickers |
| Source Parameters (AI Dashboard) | trace quality control and anomaly detection; CNN source parameters |

---

## 2. Files

```
modules/ml/
├── phase_picker/
│   └── model.py         PhaseNet, EQTransformer, GPD and EQTP through SeisBench; ensemble picking
├── location/
│   └── model.py         starting hypocentre from relative arrival times (gradient boosting)
├── quality/
│   └── model.py         physical trace checks and an IsolationForest anomaly score
└── source_params/
    ├── model.py         CNN deep ensemble: log10 Ω0, log10 fc and t* with uncertainties
    ├── cnn_numpy.py     NumPy forward pass of the network (inference without PyTorch)
    ├── features.py      spectrum to fixed-length network input
    ├── synth.py         synthetic training spectra
    ├── train_cnn.py     training script (needs PyTorch)
    └── weights/         spectral_cnn_v2.npz and .json: trained weights and their record
```

`tools/check_ml_env.py` confirms that the deep-learning pickers can run.

---

## 3. Inputs and outputs

- **Phase pickers.** Input: a three-component stream. Output: P and S picks
  per station with the probability peak as the time, the peak value as the
  confidence and an uncertainty from the width of the peak; EQTP adds the P
  first motion with its probability.
- **Starting location.** Input: P times relative to the earliest P, and S−P
  times. Output: epicentre offset from the network centroid and depth, with
  68 % intervals.
- **Quality control.** Input: the traces loaded together. Output: physical
  flags (SNR, clipping, dead stretches, spikes, mains hum, drift) and an
  anomaly score.
- **Source parameters.** Input: one station spectrum. Output: log10 Ω₀,
  log10 f~c~ and t* with uncertainties, then M~0~, M~W~, radius and stress
  drop by the same formulas as `modules/ibspe`.

---

## 4. Method

- **Phase pickers.** Pretrained SeisBench models (PhaseNet, EQTransformer,
  GPD, EQTP), used alone or as an ensemble. Picks without a first-motion
  estimate carry "?" rather than a default sign.
- **Starting location.** A histogram gradient-boosting regressor trained per
  network on synthetic events computed with the project's own travel-time
  engine and velocity model, with pick noise and missing picks. Point values
  are median regressions; the intervals are split-conformal from held-out
  synthetic residuals.
- **Quality control.** Physical checks with stated thresholds, reported beside
  an IsolationForest score expressed as a robust z-score; a trace is called
  unusual only above 3.5.
- **Source parameters.** A 1-D convolutional deep ensemble trained on
  synthetic Brune spectra with nuisance variation (site effects, resonances,
  fall-off exponent, noise-limited bands). It replaces the spectral fitting
  step only, so its Ω₀, f~c~ and t* can be compared directly with the IB-SPE
  posterior on the same spectrum.

---

## 5. Scripted use

```python
from modules.ml.phase_picker.model import pick_phases_ensemble

picks = pick_phases_ensemble(stream, models=["phasenet", "eqtransformer"], threshold=0.3)
```

The source-parameter network is retrained with

```bash
python -m modules.ml.source_params.train_cnn --n-train 300000 --members 5
```

---

## 6. Tests

```bash
python -m pytest tests/ml -q
```

| File | What it checks |
|---|---|
| `test_ml_models.py` | the source-parameter CNN and the phase picker |
| `test_ml_location_qc.py` | the starting location and the trace quality model |
| `test_cnn_dashboard.py` | the ML Predictions view of the AI Dashboard |

---

## 7. Known limitations

- The picker weights are downloaded the first time each picker is used, so
  that first run needs network access.
- The starting location and the source-parameter network are trained on
  synthetic data; they are a starting point and a cross-check, not a
  replacement for the location and the Bayesian inversion.
- Training the source-parameter network needs PyTorch; inference does not.

---

## 8. Further documentation

- Main `README.md`, section "Installation" (PyTorch and SeisBench).
- `docs/USER_GUIDE.md`, sections 4.2 and 4.3.
