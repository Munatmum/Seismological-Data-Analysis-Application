# Focal Mechanism Module

Focal mechanisms from P-wave first motions and amplitude ratios, with their
uncertainty, and stress inversion from a set of mechanisms. The module is
reached through the **Focal Mechanism** page
(`pages/5_📐_Focal_Mechanism.py`), which offers two methods.

---

## 1. Page

A selector at the top of the page chooses the method.

**FMSAC.** FMSAC Web by Prof. A. K. Attia, run inside the page. It receives
the current Earthquake Location event (vertical traces with the hypocentre and
P picks in their headers, the analyst's polarities and the velocity model) and
offers interactive polarity picking, a strike–dip–rake grid search scored on
polarity agreement, manual nodal planes on the stereonet, P and T axes, and
MCMC, bootstrap and Monte Carlo uncertainty with Frohlich classification. The
solution is returned to the application and saved with the event.

**Probabilistic polarities + amplitude ratios.** The application's own
solver, in six tabs:

| Tab | Contents |
|---|---|
| 📥 Data | the event context from Earthquake Location; what is missing and where it comes from |
| 🧭 Polarities | P first motions from the picks or the SAC headers, with their weights |
| 📈 Amplitude ratios | P, SV and SH amplitudes measured on three-component records and turned into ratios |
| 🎯 Solve | the ensemble grid search; preferred mechanism, acceptable set, quality A–D |
| 🧱 Stress | stress inversion from the mechanisms in the catalogue |
| 📤 Export | QuakeML, FOCMEC and HASH input files, CSV, figures, a methods paragraph and "Save all results" |

---

## 2. Files

```
modules/focmec/
├── observations.py   polarity and amplitude-ratio data types; readers from picks and SAC headers
├── amplitude.py      P, SV and SH amplitudes and their radiation-corrected ratios
├── search.py         ensemble grid search, probabilistic polarity likelihood, quality grade
├── stress.py         Michael's stress inversion with bootstrap and fault-plane selection
├── plots.py          focal spheres, ensembles, amplitude-ratio fit, stress axes
├── export.py         QuakeML, FOCMEC, HASH, CSV and a methods paragraph
├── fmsac.py          FMSAC Web inside the page: input from the Location event, solution back
├── bulk.py           items of the "Save all results" button
├── ui.py             the Streamlit page
└── fmsac_web/
    ├── original/     FMSAC Web as distributed by its author, with its example data
    └── component/    the copy served by the page: the original index.html plus
                      bridge.js (data exchange) and takeoff_fix.js (take-off angles)
```

The tensor algebra, ray geometry and beach balls are shared with the Moment
Tensor module in `modules/mechanism`.

---

## 3. Inputs and outputs

- **Reads:** through `modules/mechanism/exchange.py`, the hypocentre,
  stations, velocity model, waveforms and picks of the Earthquake Location
  event; the hypocentre can also be read from the SAC headers written by that
  module.
- **Writes:** `focal_mechanism.json` in the event folder of the location
  project; QuakeML (`FocalMechanism` with nodal planes, principal axes,
  polarity count, misfit and STDR); FOCMEC and HASH input files; CSV tables of
  the station fit and of the acceptable solutions; a PDF beach ball; a methods
  paragraph.
- **Passes on:** the solution (`focmec_solution`) to the Moment Tensor page,
  which overlays it on its beach ball, and the mechanism to the catalogue used
  by the stress inversion.

---

## 4. Method

- **FMSAC.** A grid search over strike, dip and rake scored on polarity
  agreement, with local refinement. The take-off angles are those of the first
  arrival (direct or head wave) in a flat-layered model built from FMSAC's own
  velocity model (`takeoff_fix.js`); on 2,282 Ridgecrest rays they agree with
  the application's 1-D engine to 0.07°.
- **Probabilistic method** (after Hardebeck & Shearer 2002, 2003, the
  algorithm of HASH). A uniform-in-orientation grid is searched over an
  ensemble of take-off angles drawn from velocity-model and hypocentre
  uncertainty. Polarities enter through a probabilistic likelihood and
  amplitude ratios through their misfit; the preferred mechanism is the
  posterior-weighted average of the acceptable set.
- **Quality.** A–D, the worst of three criteria: fault-plane RMS, the fraction
  of the posterior within 30° (Kagan angle) and the station distribution
  ratio. It is capped at C with fewer than 8 polarities and no ratios, or with
  an azimuthal gap above 180°.
- **Stress inversion.** Michael's linear inversion with a bootstrap and
  Vavryčuk's fault-plane selection.

The derivations, the departures from HASH and the validation are in
`docs/FOCAL_MECHANISM.md`.

---

## 5. Scripted use

```python
from modules.focmec import solve_focal_mechanism, SearchConfig
from modules.mechanism import takeoff_ensemble

ens = takeoff_ensemble(origin, stations, model, n_models=20)
solution = solve_focal_mechanism(observations, ens, SearchConfig())
print(solution.plane1, solution.quality)
```

---

## 6. Tests

```bash
python -m pytest tests/focmec -q
```

| File | What it checks |
|---|---|
| `test_search.py` | recovery of known mechanisms from synthetic polarities and ratios |
| `test_stress.py` | recovery of a known stress tensor from mechanisms generated by the Wallace–Bott hypothesis |
| `test_fmsac_bridge.py` | the served FMSAC copy differs from the original only by the two added scripts; the event sent to FMSAC and the solution returned |
| `test_ui_and_exchange.py` | the page and the contract between modules, driven headlessly |

`tests/bulk/test_fm_bulk.py` and `tests/bulk/test_fm_ui.py` check the "Save
all results" button.

---

## 7. Known limitations

- A mechanism that rests mainly on near-nodal stations is graded down by the
  station distribution ratio, whatever its formal fit.
- FMSAC uses P polarities only and does not use station elevation.
- Both methods need a hypocentre, from the Location project or from the SAC
  headers, because the take-off angles depend on it.

---

## 8. Further documentation

- `docs/FOCAL_MECHANISM.md`: methods, reported quantities, validation and
  references.
- `modules/focmec/fmsac_web/original/README.md`: FMSAC Web as distributed by
  its author.
- `docs/USER_GUIDE.md`, section 4.4.
