# Receiver Function Module

A self-contained receiver-function analysis module for the seismology platform: data
ingest or retrieval, preprocessing, three deconvolution estimators, review and selection,
H-κ stacking, linear/phase-weighted stacking, common-conversion-point migration, joint
inversion with surface-wave dispersion, and export. The module is reached through the
**Receiver Function** page (`pages/4_📡_Receiver_Function.py`).

Everything the module produces lives on disk in a project directory. Streamlit
`session_state` holds view state only — which project is open, which station is selected —
so a browser reload, a server restart or a move to another machine loses no work.

---

## 1. Page

The sidebar holds the project, the station and the settings shared by every step
(data source, deconvolution method, Gaussian width, response removal). The main area
has five tabs that follow the analysis:

| Tab | Contents |
|---|---|
| 1 · Event Selection & Coverage | data source (FDSN, upload of miniSEED and StationXML, synthetic demo, example data), coverage map, back-azimuth rose, event inclusion |
| 2 · Pre-processing & Rotation | Z/N/E and Z/R/T or Z/L/Q records, orientation check, SNR screen |
| 3 · Deconvolution & QC | gather by back-azimuth, transverse receiver functions, trace rejection |
| 4 · H-κ Stacking & Results | weight sliders, bootstrap intervals, CSV/PDF export, "Save all results" |
| 5 · CCP Cross-section | common-conversion-point section along a profile |

Tabs can be visited in any order. A tab that needs data not yet produced states what is
missing and which tab supplies it.

---

## 2. Files

```
modules/receiver_function/
├── core/                    science and I/O; no Streamlit import anywhere
│   ├── rf_db.py             project catalogue (SQLite), the single source of truth
│   ├── rf_import.py         the import contract other modules call
│   ├── download.py          FDSN station/event/waveform retrieval, resumable
│   ├── event_match.py       matching uploaded records to catalogue events
│   ├── preprocess.py        response removal, rotation (ZRT/LQT), TauP trim
│   ├── qc.py                pre- and post-computation checks with reason codes
│   ├── deconv.py            water-level, iterative and multitaper deconvolution
│   ├── hk.py                Zhu & Kanamori H-κ grid search with bootstrap CIs
│   ├── stacking.py          linear/phase-weighted stacks, moveout, binning
│   ├── ccp.py               depth migration and 3-D binning
│   ├── inversion.py         Rayleigh dispersion, RF forward model, joint sampling
│   ├── models1d.py          iasp91/ak135/user 1-D models, delays, piercing offsets
│   ├── synthetics.py        closed-form synthetics used by the tests and the demo
│   ├── plotting.py          all figures, one palette, light/dark safe
│   ├── provenance.py        parameter capture, input hashing, reproduction registry
│   ├── batch.py             orchestration: process, store, export, reproduce
│   └── demo_project.py      offline dataset generator with a known answer
├── ui/                      Streamlit only; draws, never computes
│   ├── studio.py            the Receiver Function page: sidebar and five tabs
│   ├── studio_common.py     settings mirrored to project.yaml, cached loaders, figures
│   ├── state.py             view state, cached readers, cache invalidation
│   ├── project_picker.py    project chooser for the RF_projects folder
│   ├── browse.py            server-side file and folder selection
│   └── bulk.py              "Save all results" export, one folder per station
├── pages/rf_studio.py       standalone entry page
├── config_defaults.yaml     shipped defaults, copied into each project
└── README.md
```

The tests are in `tests/receiver_function/` at the application root.

**The `core`/`ui` split is load-bearing.** Nothing in `core` imports Streamlit, so every
computation can be driven from a script, a notebook, a test or another module with no
browser involved — which is what lets Data Processing call `rf_import` directly, and what
makes the science testable against closed-form answers.

---

## 3. Inputs and outputs

### 3.1 Project layout

```
<project_root>/
├── project.yaml                              configuration snapshot actually in use
├── catalog.sqlite                            stations, events, traces, rfs, qc_flags,
│                                             decisions, results, provenance
├── waveforms/<net.sta>/<event_id>.mseed       three-component records
├── rf/<net.sta>/<event_id>_<method>_a<gauss>.pkl
├── cache/                                     StationXML, catalogue caches
└── exports/                                   SAC/miniSEED, CSV, figures, volumes
```

The database is opened in WAL mode with foreign keys enforced and a busy timeout, so
concurrent Streamlit reruns are safe. The schema version lives in `PRAGMA user_version`;
`connect()` migrates forward and **refuses to open a project written by a newer version**
of the module rather than silently misreading it.

### 3.2 Import interface — what another module calls

```python
from modules.receiver_function.core import rf_import

report = rf_import.validate_bundle(bundle_dir)
if report.ok:
    ingest = rf_import.ingest_trace_bundle(bundle_dir, project_root)
    print(ingest.summary())
```

A **bundle** is a directory holding waveform files and one `traces.json`:

```json
{"traces": [
  {"file": "XD.DEMO1.2016-03-02.mseed",
   "network": "XD", "station": "DEMO1",
   "event_id": "2016-03-02T12:49:48",
   "origin_time": "2016-03-02T12:49:48Z",
   "baz": 104.2, "rayp": 0.061, "magnitude": 7.8}
]}
```

| Field | Required | Notes |
|---|---|---|
| `file` | yes | relative to the bundle directory |
| `network`, `station` | yes | |
| `event_id` | yes | any stable string; used as the filename stem |
| `origin_time` | recommended | without it the P arrival cannot be predicted, so the record cannot be processed |
| `baz` | recommended | without it the record cannot be rotated |
| `rayp` | recommended | s/km; a value outside 0.03–0.09 is flagged as implausible |
| `magnitude` | optional | used by the population rules |

`validate_bundle` reports every problem with its entry index, field and severity, and
**ingest refuses to run on a manifest with errors** — a partial ingest that silently drops
half the traces is worse than none.

### 3.3 Export interface

- Receiver functions → SAC (headers populated: `B` = pre-arrival start so the direct P
  sits at t = 0, `BAZ`, `GCARC`, `USER0` = ray parameter, `USER1` = Gaussian width,
  `USER2` = variance reduction) or miniSEED.
- Tables → CSV. Figures → PDF/PNG/SVG. Migrated volume → netCDF, with an `.npz`
  fallback when no netCDF writer is installed (the returned path says which was written).
- `project.yaml` snapshot, plus a full parameter dump in the provenance row of every
  stored result.

---

## 4. Method

These are the choices where a defensible alternative exists, recorded so a reader does
not have to reverse-engineer them from the code.

### 4.1 Deconvolution

All three estimators are implemented natively; none wraps a black box.

| Method | Reference | Notes |
|---|---|---|
| Frequency-domain water-level | Clayton & Wiggins (1976); Ammon (1991) | `water_level` is a **fraction of the peak denominator power**, not an absolute value |
| Time-domain iterative | Ligorría & Ammon (1999); Kikuchi & Kanamori (1982) | pulse stripping; stops when a spike gains less than `min_improvement` percent variance |
| Multitaper spectral division | Thomson (1982); Park & Levin (2000) | DPSS tapers; reports its own resolution limit |

The Gaussian low-pass is Langston's (1979) `G(ω) = exp(−ω² / 4a²)`, with `a` in Hz; the
usable bandwidth is roughly `a/2` Hz.

**The multitaper default is NW = 2.0, not the conventional 4.0.** Taper averaging smooths
the spectral estimate over `W = NW / (N·dt)`, which attenuates any phase whose delay
exceeds `1/W`. At NW = 3 the PpPs multiple reverses sign — a fatal artefact for H-κ, which
reads that multiple's amplitude. The function reports `smoothing_bandwidth_hz`,
`delay_resolution_s` and a boolean `delay_ok` so the limit is visible rather than
implicit. Raise NW only if you do not need multiple amplitudes.

### 4.2 Quality control — the SNR metric

SNR is the **peak absolute amplitude in the signal window over the RMS of the noise
window**, and the default threshold (4.0) is on that scale.

The alternative, an RMS-to-RMS ratio, is available as `snr_metric: rms` but is not the
default, because a P arrival is a transient of one or two seconds: the RMS of a window of
length `T` containing a transient of duration `τ` is diluted by `√(τ/T)`, so an RMS-ratio
threshold is really a statement about the window length the analyst happened to pick. On
one clean synthetic record the RMS ratio falls from 13.9 (2 s window) to 3.7 (30 s) while
the peak ratio holds at 33.9 throughout. `test_qc.py` locks this in by showing that the
RMS *verdict* flips from accept to reject on the window length alone, at a fixed
threshold, for a record whose pulse is twelve times the noise RMS — while the peak verdict
does not move.

Every flag stores the measured value and names the metric that produced it, so thresholds
can be re-tuned later without recomputing, and a stored number is never ambiguous.

Other checks: component completeness, MAD-based amplitude outliers within a station
(median absolute deviation, not standard deviation — a handful of bad records would
inflate an SD threshold enough to hide themselves; Leys et al. 2013), variance reduction,
residual RMS ratio, direct-arrival position and dominance, and correlation with the
current stack. The peak-dominance threshold is the larger of an absolute floor and
`margin × √(2 ln 2N)`, because white noise alone scores about 4 on that ratio.

### 4.3 H-κ stacking

Zhu & Kanamori (2000):

```
t_Ps       = H (η_s − η_p)
t_PpPs     = H (η_s + η_p)
t_PsPs+PpSs = 2 H η_s          η = √(1/v² − p²)

s(H, κ) = w1·r(t_Ps) + w2·r(t_PpPs) − w3·r(t_PsPs+PpSs)
```

The third term is **subtracted** because that arrival is polarity-reversed. Weights are
normalised before use, so only their ratio matters.

Two failure modes are surfaced rather than hidden:

- **H and Vp trade off.** The data constrain travel time, which fixes `H/Vp` far better
  than either alone. The result always reports the Vp that produced it, and a Vp grid can
  be searched jointly so the interval widens honestly instead of the assumption being
  free.
- **A peak on the grid border is not a measurement.** The fraction of stack energy sitting
  on the border is computed, and exceeding `BORDER_ENERGY_FRACTION` (0.90) raises a
  warning: a truncated grid returns a confident-looking maximum that is an artefact of the
  bounds.

Uncertainties come from bootstrap resampling of the event population (≥ 200 resamples,
95% intervals), which propagates the scatter that actually exists between events. The
curvature of a single stack is also reported, but it measures the sharpness of one stack,
not the reliability of the measurement.

### 4.4 Stacking and moveout

Linear stacks and phase-weighted stacks (Schimmel & Paulssen 1997). **Phase weighting is
non-linear**: it suppresses incoherent arrivals beautifully and destroys the amplitude
scale doing it. It is a detection tool; the amplitudes fed to H-κ are always the linear
ones, and the UI says so beside every phase-weighted figure.

Crustal Ps moveout across the whole 30–95° window is only about 0.25 s, so correction
matters for deeper interfaces and for the multiples rather than for the Moho conversion —
`test_stacking.py` asserts this explicitly so nobody later "fixes" a correction that was
never wrong.

Back-azimuth bin centres start **at** north (`np.arange(0, 360, step)`). Starting half a
bin above it leaves no bin straddling 0°, so the wrap-around never fires and events either
side of north land in different bins — precisely the truncation `wrap_360` exists to
prevent.

### 4.5 CCP migration

Each accepted receiver function is walked down a 1-D model: the Ps delay for a trial depth
selects the sample, and `x(p, z) = ∫₀ᶻ p / √(1/Vs² − p²) dz′` places the conversion where
it happened — 7.6 km from the station at 35 km depth for `p = 0.06` under iasp91, which
`test_ccp.py` checks against the closed form rather than a guessed range.

**A cell nobody illuminated reads as "no data", never as zero amplitude.** Hit counts are
stored beside amplitudes and cells below `min_hits` are blanked, because a zero would draw
as a real, neutral-coloured measurement. Depths outside the record return NaN for the same
reason.

### 4.6 Joint inversion

Rayleigh phase velocities come from a propagator-matrix secular function (4×4 P-SV system,
closed-form decaying half-space basis), validated against the classical Rayleigh equation
for a homogeneous half-space to six significant figures. Densities follow Brocher (2005).
The receiver function is predicted forward from the layered model, and the two misfits are
combined with user weights (Julia et al. 2000) and sampled with `emcee` when available,
otherwise a Metropolis sampler.

The reason to invert them together: a receiver function is sensitive to sharp contrasts
and nearly blind to absolute velocity; dispersion measures absolute velocity over a depth
range and smooths straight through an interface. Sampling rather than minimising keeps the
trade-off visible as a distribution.

Dispersion curves are **imported**, not measured here — the module does not estimate
dispersion from the waveforms, because inverting a curve nobody inspected is how a
confident wrong profile gets published. The joint inversion is run from a script through
`modules.receiver_function.core.inversion`; the page does not expose it.

### 4.7 Provenance and reproduction

Every derived row carries a `provenance_id` pointing at a record of the module, the
function, the module version, the full parameter dictionary, and a **hash of the inputs**.
Parameters alone do not pin down an answer if the data underneath changed; the hash makes
a silent change visible as a reproduction mismatch instead of a number that quietly
drifted.

`modules.receiver_function.core.provenance.reproduce` recomputes any stored result from its recorded
parameters and compares field by field, reporting what moved and whether the module
version changed — "the code was revised" and "the data on disk changed" are different
problems, and the version distinguishes them.

Any module storing a result registers its reproducer:

```python
@register_reproducer("hk")
def _redo_hk(project, result):
    ...
    return payload_dict
```

> Anything that makes a result deterministic must be **in the stored parameters**.
> The H-κ bootstrap seed is stored for this reason, so that confidence intervals
> reproduce as well as the estimates.

---

## 5. Scripted use

### In the application

```bash
streamlit run main.py          # then open the Receiver Function page
```

### Standalone

```bash
streamlit run modules/receiver_function/pages/rf_studio.py
```

### From a script

```python
from modules.receiver_function.core.rf_db import RFProject
from modules.receiver_function.core.batch import DeconvolutionParameters, run_batch, compute_hk
from modules.receiver_function.core.preprocess import PreprocessParameters
from modules.receiver_function.core.qc import QCThresholds

project = RFProject("./my_project")

report = run_batch(
    project,
    preprocess_params=PreprocessParameters(rotation="ZRT", target_sampling_rate=20.0),
    deconv_params=DeconvolutionParameters(method="iterative", gauss_a=2.5),
    thresholds=QCThresholds(),
)
print(report.summary())

result, result_id = compute_hk(project, station="DEMO1")
print(f"H = {result.h:.1f} km, Vp/Vs = {result.kappa:.3f}")
```

### Offline demo

Tab 1 → data source *Synthetic demo* → *Generate the demo dataset*, or:

```python
from modules.receiver_function.core.demo_project import create_demo_project
create_demo_project("./demo_project")
```

Two synthetic stations with known crusts (32 km / κ 1.74 and 38 km / κ 1.78) plus a few
deliberately noisy records, so the whole workflow runs with no network and the
installation can be checked against a right answer.

---

## 6. Tests

```bash
python -m pytest tests/receiver_function -q -m "not slow"  # fast suite
python -m pytest tests/receiver_function -q -m slow        # end-to-end and inversion sampling
python -m pytest tests/receiver_function -q                # everything
```

The suite is built around **closed-form or known answers**, not regression snapshots:

| File | What it pins down |
|---|---|
| `test_deconv.py` | all three estimators recover a known spike train; multitaper resolution limit |
| `test_hk.py` | H = 35 km, κ = 1.75 recovered from synthetics within the bootstrap CI; border-energy detection |
| `test_qc.py` | metric behaviour, MAD robustness, manual decisions never overwritten |
| `test_ccp.py` | geodesy, piercing offsets against the closed-form integral, illumination masking |
| `test_stacking.py` | phase weighting, moveout magnitude, bin wrapping at north |
| `test_inversion.py` | Rayleigh velocity vs the analytic half-space solution; profile recovery |
| `test_rf_db_and_import.py` | schema migration, manifest validation, ingest refusal |
| `test_end_to_end.py` | demo project from generation to H-κ and export, restart-safe |
| `test_ccp_profile.py` | cross-section geometry along a great circle; recovery of known interfaces |
| `test_orientation.py` | rotation of channels 1/2 to N/E with the StationXML azimuths |
| `test_import_interactive.py` | header reading, browsing and upload without a hand-written manifest |
| `test_project_state.py` | quality thresholds on the demo data; the catalogue token behind the cached reads |
| `test_studio_core.py` | fast H-κ re-weighting and event matching |
| `test_studio_ui.py`, `test_ccp_tab.py`, `test_station_picker.py` | the real page driven headlessly through `streamlit.testing.v1`, offline |

---

## 7. Known limitations

- **Anisotropy is diagnosed, not inverted.** Harmonic decomposition shows 2θ/4θ energy;
  separating dip from anisotropy needs a modelling step this module does not do.
- **The inversion fixes Vp/Vs per layer** rather than inverting it; the H-κ bench is where
  that ratio is measured.
- **CCP uses 1-D ray geometry**, adequate for crustal work and for the lateral scales a
  single array resolves; it is not a 3-D migration.
- **Dispersion curves are imported**, never measured here.
- **Response removal needs station metadata in the project.** Synthetic and
  already-corrected records should have it switched off; the page says so instead of
  failing obscurely.
- The built-in 1-D models are layered approximations adequate to ~100 km depth when ObsPy's
  TauP models are unavailable.

---

## 8. Further documentation

- `docs/USER_GUIDE.md`, section 3 (the Receiver Function page, tab by tab).

### References

Ammon, C. J. (1991), *Bull. Seismol. Soc. Am.* **81**, 2504–2510.
Brocher, T. M. (2005), *Bull. Seismol. Soc. Am.* **95**, 2081–2092.
Clayton, R. W., & Wiggins, R. A. (1976), *Geophys. J. R. Astron. Soc.* **47**, 151–177.
Dueker, K. G., & Sheehan, A. F. (1997), *J. Geophys. Res.* **102**, 8313–8327.
Julia, J., Ammon, C. J., Herrmann, R. B., & Correig, A. M. (2000), *Geophys. J. Int.*
**143**, 99–112.
Kikuchi, M., & Kanamori, H. (1982), *Bull. Seismol. Soc. Am.* **72**, 491–506.
Langston, C. A. (1979), *J. Geophys. Res.* **84**, 4749–4762.
Leys, C., Ley, C., Klein, O., Bernard, P., & Licata, L. (2013), *J. Exp. Soc. Psychol.*
**49**, 764–766.
Ligorría, J. P., & Ammon, C. J. (1999), *Bull. Seismol. Soc. Am.* **89**, 1395–1400.
Park, J., & Levin, V. (2000), *Bull. Seismol. Soc. Am.* **90**, 1507–1520.
Schimmel, M., & Paulssen, H. (1997), *Geophys. J. Int.* **130**, 497–505.
Thomson, D. J. (1982), *Proc. IEEE* **70**, 1055–1096.
Zhu, L., & Kanamori, H. (2000), *J. Geophys. Res.* **105**, 2969–2980.
