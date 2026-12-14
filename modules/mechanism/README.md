# Mechanism Core Module

The physics and geometry shared by the Focal Mechanism and Moment Tensor
modules, the contract by which the modules hand an event to one another, and
the common "Save all results" writer. Nothing in this package imports
Streamlit, so every function can be driven from a script, a notebook or a test.

---

## 1. Page

This package has no page of its own. It is used by:

| Page | What it uses |
|---|---|
| Focal Mechanism | tensor algebra, radiation patterns, take-off angles and their ensemble, beach balls, the event context, "Save all results" |
| Moment Tensor | tensor algebra and decomposition, the free-surface response, beach balls, the event context, "Save all results" |
| Receiver Function | "Save all results" |

---

## 2. Files

```
modules/mechanism/
├── tensor.py       moment-tensor algebra: strike/dip/rake to tensor and back (NED and GCMT
│                   frames), nodal planes, principal axes, isotropic/DC/CLVD decomposition,
│                   lune and Hudson source-type coordinates, Kagan angle
├── radiation.py    far-field P, SV and SH radiation of a general moment tensor; exact
│                   free-surface response of a half-space
├── geometry.py     take-off and incidence angles and geometrical spreading from the
│                   travel-time engines; velocity and hypocentre ensembles
├── components.py   one sensor per station, three components rotated to true north and east,
│                   and the fitting window
├── beachball.py    equal-area and stereographic projections, nodal-plane traces, figures
├── exchange.py     the contract by which Earthquake Location hands an event to Focal
│                   Mechanism and Moment Tensor
└── bulk_save.py    the "Save all results" writer of the mechanism and receiver-function pages
```

---

## 3. Inputs and outputs

- **Reads:** a moment tensor or strike, dip and rake; a hypocentre, stations
  and a velocity model with a travel-time engine of `modules/location`;
  three-component traces with their inventory.
- **Returns:** tensors, nodal planes, axes and decompositions; radiation
  coefficients; ray geometry; figures.
- **Exchange:** `exchange.py` reads the event that Earthquake Location leaves
  in the session (hypocentre, stations, model, waveforms, picks) and publishes
  the focal-mechanism and moment-tensor solutions. It is the single place that
  knows the session keys.
- **Writes:** with `bulk_save.py`, one folder per event or station holding
  every table and figure of a page.

---

## 4. Method

- **Conventions.** Tensors are held in north–east–down (NED) and converted to
  the GCMT (up–south–east) frame for exchange. Strike, dip and rake follow
  Aki & Richards.
- **Decomposition.** Isotropic, double-couple and CLVD parts (Jost & Herrmann
  1989; Vavryčuk 2015), with percentages that sum to 100; source type on the
  Tape & Tape (2012) lune and in Hudson coordinates.
- **Radiation.** Far-field P, SV and SH coefficients of a general moment tensor
  (Aki & Richards 4.84–4.86) and the exact free-surface response.
- **Take-off angles.** From the location module's travel-time engines, with an
  ensemble over velocity-model and hypocentre perturbations that measures how
  uncertain the angles are.
- **Components.** One sensor per station is used, never the vertical of one
  instrument with the horizontals of another, and the horizontals are rotated
  to true north and east with the azimuths of the inventory.

---

## 5. Scripted use

```python
from modules.mechanism import MomentTensor, compute_ray_geometry

mt = MomentTensor.from_sdr(210, 55, -80, m0=1.2e15)
print(mt.decomposition.dc_percent, mt.planes[1])
```

---

## 6. Tests

```bash
python -m pytest tests/mechanism -q
```

| File | What it checks |
|---|---|
| `test_tensor.py` | tensor algebra against closed forms, identities and published values |
| `test_radiation.py` | radiation patterns against Aki & Richards (4.84)–(4.86); the free-surface response |
| `test_geometry.py` | ray geometry and projections against the real travel-time engines |
| `test_components.py` | sensor selection, true orientation and the fitting window |

---

## 7. Known limitations

- Ray geometry is that of the 1-D or 3-D engines of `modules/location`; the
  take-off angles are no better than the velocity model behind them, which is
  why the ensemble is provided.

---

## 8. Further documentation

- `docs/FOCAL_MECHANISM.md`, sections 2 and 7.
- `docs/MOMENT_TENSOR.md`, sections 5 and 8.
