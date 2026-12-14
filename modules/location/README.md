# Earthquake Location Module

Phase picking, hypocentre determination, magnitudes and catalogue export for
local and regional earthquakes. The module is reached through the
**Earthquake Location** page (`pages/1_📍_Earthquake_Location.py`).

---

## 1. Page

| Tab | Contents |
|---|---|
| 📁 Project | create, open or browse to a location project; open the Ridgecrest example |
| 📥 Data | waveforms and station metadata; the velocity model (edit, preset, upload, paste, profile) |
| 🎯 Pick | interactive P and S picking with first motions; automatic picking (classical or deep-learning) |
| 📍 Locate | S−P pre-location diagnostics, oct-tree search, linearised refinement, Bayesian MCMC, comparison of engines; map, posterior, residuals and travel-time views |
| 📏 Magnitude | Mw, ML, mb and Md per station and for the network |
| 📤 Export | QuakeML, NonLinLoc, HYPO71, CSV, figures, a methods paragraph, and the hypocentre and picks written into the SAC headers |
| 🗂 Catalogue | all events of the project: hypocentres, picks, residuals and quality |

---

## 2. Files

```
modules/location/
├── velocity.py      layered velocity models, densities, TauP model construction
├── geodesy.py       vectorised local and geodetic distance and azimuth
├── traveltime.py    exact 1-D ray theory, TauP and 3-D eikonal travel times with analytic partials
├── datamodel.py     Station, Pick, Origin, Magnitude, Event: typed and serialisable
├── locator.py       oct-tree probabilistic location (EDT, Huber) and damped
│                    Levenberg-Marquardt refinement, confidence ellipsoids, quality
├── mcmc.py          Bayesian hypocentre inversion with velocity-model uncertainty
├── compare.py       one event located by several likelihoods and travel-time engines
├── autopick.py      automatic P and S arrivals with first motions; Wadati screening
├── picker.py        waveform display and interactive phase picking
├── magnitude.py     spectral Mw, ML, mb and Md with station corrections
├── project.py       directory-backed projects, waveform and metadata ingestion
├── export.py        QuakeML, NonLinLoc, HYPO71, CSV, SAC headers, methods paragraph
├── plots.py         interactive and publication figures
├── theme.py         page styling
└── ui.py            the Streamlit page
```

---

## 3. Inputs and outputs

- **Reads:** waveforms (miniSEED, SAC, SEED) with StationXML, or the stream
  passed on by Data Processing; picks from SAC headers; a layered velocity
  model or a 3-D grid.
- **Writes:** a location project (`.eqproj` directory) holding the events, picks,
  solutions, the velocity model and the settings used; QuakeML, NonLinLoc,
  HYPO71 and CSV files; SAC files whose headers carry the hypocentre, the
  picks, their uncertainties and the first motions.
- **Passes on:** the event context (hypocentre, stations, velocity model,
  waveforms and picks) to Source Parameters, Focal Mechanism and Moment
  Tensor through `modules/mechanism/exchange.py`.

---

## 4. Method

- **Travel times.** Three interchangeable engines share one vectorised
  interface: exact ray theory in a layered half-space (direct, head and
  reflected waves), TauP, and a 3-D eikonal grid.
- **Location.** A probabilistic oct-tree search over the hypocentre with the
  equal-differential-time (EDT) or Huber likelihood, followed by
  damped Levenberg-Marquardt refinement. Stations beyond a chosen distance can
  be excluded, and the depth is checked against the stations near the
  epicentre.
- **Uncertainty.** Confidence ellipsoids from the posterior and the
  linearised covariance; Bayesian MCMC that also samples the velocity-model
  uncertainty; comparison of solutions from different likelihoods and
  engines.
- **Picking.** Causal band-pass filtering, STA/LTA triggering and AIC onset
  refinement for P on the vertical and S on the horizontals, Wadati screening
  of the pick set, or the deep-learning pickers of `modules/ml`.
- **Magnitudes.** Spectral Mw (preferred), ML, mb and Md, combined into
  network values with station corrections.

The full derivations and the validation are in `docs/EARTHQUAKE_LOCATION.md`.

---

## 5. Scripted use

```python
from modules.location import (
    model_from_dict, Layered1DEngine, LocatorConfig, locate_event,
    MagnitudeConfig, compute_magnitudes,
)

model  = model_from_dict(velocity_dict)
engine = Layered1DEngine(model)
origin = locate_event(picks, stations, engine, LocatorConfig())
mags   = compute_magnitudes(stream, inventory, origin, picks, stations,
                            engine, MagnitudeConfig())
```

`tools/locate_year.py` applies the same chain to a whole directory of events.

---

## 6. Tests

```bash
python -m pytest tests/location -q
```

| File | What it checks |
|---|---|
| `test_traveltime.py` | travel times against analytic solutions |
| `test_locator.py` | synthetic recovery and calibration of the uncertainties |
| `test_mcmc.py` | recovery, convergence and identification of the velocity scale in the Bayesian locator |
| `test_undefined_hypocentres.py` | trial hypocentres where the forward problem is undefined are rejected, not settled on |
| `test_picker.py` | onset handling of the phase picker |
| `test_sac_headers_and_screening.py` | picks in the SAC headers, the engine comparison and the screening of automatic picks |
| `test_magnitude.py`, `test_magnitude_constants_and_ellipse.py`, `test_magnitude_units.py` | magnitudes on synthetic sources, their constants, the error ellipse, and independence from where the response was removed |
| `test_project.py` | waveform ingestion and merging in a project |
| `test_module_reload.py` | objects held in the session survive a reload of the module |

---

## 7. Known limitations

- The 1-D engine treats reflections as named phases only; they are never
  selected as first arrivals.
- The 3-D eikonal engine is first-order accurate away from the source; a grid
  spacing of 1 km or less is advisable for shallow work.
- Per-layer velocity perturbations in the MCMC are first-order; keep the
  per-layer priors to a few per cent.
- The built-in mb calibration table is approximate.
- Double-difference relocation is not implemented.

---

## 8. Further documentation

- `docs/EARTHQUAKE_LOCATION.md`: design, theory, validation and references.
- `docs/USER_GUIDE.md`, sections 4.2 and 4.6.
