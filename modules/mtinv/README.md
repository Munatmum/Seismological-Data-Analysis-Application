# Moment Tensor Module

Full-waveform moment tensors for local and regional earthquakes, computed in
the velocity model the event was located in. The module is reached through the
**Moment Tensor** page (`pages/3_🌊_Moment_Tensor.py`).

---

## 1. Page

| Tab | Contents |
|---|---|
| 📥 Data | the event, stations and waveforms from Earthquake Location; units, response removal, components and the fitting window |
| 🌐 Green's functions | layered-medium Green's functions for the stations and the trial depth |
| 🎯 Invert | full, deviatoric or double-couple inversion; waveform fit, variance reduction, beach ball with the first-motion solution overlaid |
| 📉 Depth | inversion over a range of depths and the depth curve |
| 🎲 Uncertainty | jackknife and bootstrap; the source type on the lune |
| 📤 Export | QuakeML, CSV, figures, a methods paragraph and "Save all results" |

---

## 2. Files

```
modules/mtinv/
├── wholespace.py   exact closed-form Green's functions of a homogeneous whole space
├── propagator.py   plane-wave scattering in a layered half-space (Kennett's recursions)
├── greens.py       discrete-wavenumber Green's functions with an exact azimuthal reduction
├── waveforms.py    recorded traces turned into inversion input: sign, units, alignment
├── inversion.py    linear least-squares inversion, alignment, depth search, jackknife, bootstrap
├── plots.py        waveform fit, depth curve, source-type lune, beach ball
├── export.py       QuakeML, CSV and a methods paragraph
├── bulk.py         items of the "Save all results" button
└── ui.py           the Streamlit page
```

The tensor algebra, radiation patterns and beach balls are shared with the
Focal Mechanism module in `modules/mechanism`.

---

## 3. Inputs and outputs

- **Reads:** through `modules/mechanism/exchange.py`, the hypocentre,
  stations, velocity model and waveforms of the Earthquake Location event, and
  the first-motion solution of the Focal Mechanism page when it exists.
- **Writes:** `moment_tensor.json` in the event folder of the location project;
  QuakeML with a `MomentTensor` element in the GCMT (Up, South, East) frame;
  CSV tables; figures; a methods paragraph.
- **Passes on:** the solution (`mt_solution`) in the session.

---

## 4. Method

- **Green's functions.** Discrete-wavenumber integration in a layered
  half-space. With one layer and no free surface they reproduce the exact
  whole-space solution, which is the reference for the whole module.
- **Data preparation.** The vertical is converted from positive-up to the
  positive-down convention of the Green's functions; the data must be
  displacement in metres with the response removed, and integration from
  velocity is done in the frequency domain with a high-pass filter.
- **Inversion.** Linear least squares for the full, deviatoric or
  double-couple tensor, with per-station time shifts, a depth search, and
  jackknife and bootstrap uncertainty.
- **Reported quantities.** M~W~ and M~0~; both nodal planes; the P, T and N
  axes; the isotropic, double-couple and CLVD decomposition; the source type
  on the lune; total, per-station and per-component variance reduction; the
  condition number of the design matrix; the depth curve; and the Kagan angle
  to the first-motion solution.

The derivations and the validation chain are in `docs/MOMENT_TENSOR.md`.

---

## 5. Scripted use

```python
from modules.mtinv import (
    GreensConfig, InversionConfig, LayerStack, greens_spectrum,
    invert_moment_tensor,
)

stack = LayerStack.from_model(velocity_model)
g = greens_spectrum(stack, 12.0, distances_km, azimuths_deg, GreensConfig())
solution = invert_moment_tensor(g, traces, InversionConfig())
print(solution.moment_tensor, solution.variance_reduction)
```

---

## 6. Tests

```bash
python -m pytest tests/mtinv -q
```

| File | What it checks |
|---|---|
| `test_wholespace.py` | the whole-space solution by independent derivations |
| `test_propagator.py` | the scattering matrices against the boundary conditions that define them |
| `test_greens.py` | the wavenumber integration against the whole-space solution |
| `test_inversion.py` | recovery of known moment tensors through the same Green's functions |
| `test_units_guard.py` | M~W~ is not reported for data that are not ground displacement in metres |
| `test_ui_and_export.py` | the page, the waveform preparation and the export, driven headlessly |

`tests/bulk/test_mt_bulk.py` checks the "Save all results" button.

---

## 7. Known limitations

- The Green's functions are the expensive step: about 12 s for two receivers
  with the default settings, growing roughly linearly with the number of
  receivers and of frequencies. They are cached against the model, depth,
  geometry and settings.
- The medium is a 1-D layered half-space.
- Data in counts can be inspected for waveform shape only; no magnitude is
  reported for them.

---

## 8. Further documentation

- `docs/MOMENT_TENSOR.md`: validation chain, Green's functions, inversion,
  reported quantities and references.
- `docs/USER_GUIDE.md`, section 4.5.
