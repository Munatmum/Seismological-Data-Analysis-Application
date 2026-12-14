# Moment Tensor — methods reference

`modules/mechanism/` + `modules/mtinv/` + `pages/3_🌊_Moment_Tensor.py`

Full-waveform moment tensors for local and regional earthquakes, computed in
the same velocity model the event was located in, with Green's functions that
are validated against a solution known exactly rather than against another
program.

---

## 1. The validation chain

This is the part of the module that matters most, so it comes first.

A layered-medium Green's-function code cannot be checked by inspection, and
checking it against another approximate code only proves that two programs
agree. There is exactly one configuration in which the answer is known in
closed form — a homogeneous unbounded medium — and the module is built so
that it can be run in that configuration.

```
modules/mtinv/wholespace.py
    the exact solution, in TWO independent derivations:
      • frequency domain, from G_ij = 1/(4πρω²)[k_β² δ_ij g_β − ∂_i∂_j(g_α − g_β)]
      • time domain, Aki & Richards eq. (4.29) generalised to a full tensor
    → the two must agree                             (checked: 2.8 × 10⁻³ at
                                                      dt = 0.02 s, second order)

modules/mtinv/propagator.py
    interface and free-surface scattering matrices, built by solving the
    boundary conditions numerically, never transcribed
    → traction continuity, energy conservation, normal-incidence limits
                                                     (checked: 4 × 10⁻¹⁶)

modules/mtinv/greens.py
    discrete wavenumber integration over the layered response
    → with ONE layer and the free surface switched off it must reproduce
      wholespace.py exactly                          (checked: ≤ 1.1 % at
                                                      dt = 0.125 s, halving
                                                      with dt — i.e. it is
                                                      the reference's own
                                                      discretisation)
```

That one comparison exercises the source terms, the plane-wave decomposition,
the branch cuts, the damped-frequency device, the azimuthal reduction and the
wavenumber quadrature simultaneously. There is nowhere for an error to hide.

Three errors were found by it during development, and each is now a named
test: a branch-cut selection that reversed propagating waves with a complex
frequency; the sign of the imaginary frequency, which had the synthetics
growing as `exp(2εt)`; and a source convolution performed at real frequency
against Green's functions evaluated at complex frequency.

---

## 2. Green's functions

### 2.1 The source, in one line

Starting from the Weyl plane-wave expansion of `exp(ikR)/R`, every spatial
derivative in the whole-space Green's tensor becomes a multiplication, and the
displacement of a point moment tensor collapses to

```
u_i = 1/(8π²ρ) ∫∫ d²k [ (ω/α³) F^P(n_α) n_α,i E_α / ν_α
                      + (ω/β³) F^S_i(n_β)        E_β / ν_β ]
```

with `n_c = c(k_x, k_y, σν_c)/ω` the (generally complex) propagation
direction, `σ = ±1` for the down- and up-going halves, and

```
F^P = n·M·n        F^S = M n − F^P n
```

— *the same radiation coefficients* as `modules/mechanism/radiation.py`, which
is both a simplification and a strong consistency check: the moment tensor
module and the focal mechanism module cannot drift apart in their conventions,
and the test suite verifies the two agree for a real (vertical) ray.

### 2.2 Propagation

Kennett's reflection-matrix recursion (`modules/mtinv/propagator.py`). The
up-going radiation `S_U` and down-going `S_D` are combined with the reflection
response of the stack below the source (`R_D`), the reflection from everything
above including the free surface (`R_U`) and the transmission to the surface
(`T_U`):

```
U         = (I − R_D R_U)⁻¹ (S_U + R_D S_D)
u_surface = W T_U U
```

Every reverberation is summed exactly and no growing exponential is ever
formed, which is what keeps the recursion stable at high frequency where a
propagator-matrix formulation loses all its precision.

Every scattering matrix is built by writing down the three or four plane
waves, computing their displacement and traction from the constitutive
relation, and solving the small linear system that makes displacement and
traction continuous. The physics is in the boundary condition, which is one
line; there is no page of algebra to copy wrongly.

### 2.3 The azimuthal integral — exact, not approximate

The integrand's dependence on the azimuth ψ of the wavenumber vector is a
trigonometric polynomial of degree three: two from rotating the moment tensor
into the wavenumber's own frame, one from rotating the displacement back. It
is therefore reduced exactly. The integrand is evaluated at 16 equally spaced
azimuths, an FFT gives its Fourier coefficients to machine precision, and each
`exp(imψ)` is mapped to `i^m J_m(kr) exp(imφ)` by the Jacobi–Anger expansion.

No azimuthal source coefficients have to be derived, so none can be wrong.
The test suite checks that 8, 16 and 64 azimuths give identical answers
(1 × 10⁻¹⁵), which is also a live check that no higher harmonic has crept in.

### 2.4 Poles and wrap-around

The Rayleigh pole sits on the real wavenumber axis for a perfectly elastic
medium. The frequency is given a small **positive** imaginary part (Bouchon's
device, in the `exp(−iωt)` convention used throughout the module), which moves
every pole off the path and suppresses the periodic images of the discrete
wavenumber sum; the time series is multiplied by `exp(+εt)` afterwards.

Because the Green's functions were evaluated at a complex frequency, the
source must be too. `GreensResult.to_time()` therefore takes the moment
history in the **time domain** and applies `exp(−εt)` internally — the caller
cannot forget, which matters because forgetting leaves an
`exp(ε t_arrival)` error that looks exactly like a mis-scaled Green's
function.

### 2.5 Attenuation

Kjartansson/Futterman logarithmic dispersion with the imaginary part that
produces the decay, so a synthetic is attenuated *and* dispersed and remains
causal. In this module's sign convention that is `c = c_r(1 − i/2Q)`; the
whole-space code carries a negated wavenumber and therefore the opposite
sign. Both are tested by requiring the amplitude to actually fall
(0.85 of the elastic peak at 120 km with Q_s = 150) and nothing to arrive
early.

---

## 3. The inversion

### 3.1 Design matrix

Six columns, one per independent tensor component in the Voigt order
`(Mnn, Mee, Mdd, Mne, Mnd, Med)` (NED). Each is the concatenation over
stations and components of the corresponding Green's function, convolved with
the source time function, **band-passed with the same filter as the data**,
and interpolated onto each station's own time base.

The data are filtered over the whole record and then windowed, never the
other way round: filtering a short window puts the filter's edge transient
inside the data being fitted, while the Green's functions are filtered over
their full length, and the two would no longer be treated identically. An automated test checks this.

### 3.2 Alignment

One time shift per station, found by cross-correlation against the current
synthetic, bounded by `max_shift_s`, iterated with the inversion. The sign
convention is fixed and tested: a positive shift means the observed arrival is
**later** than predicted — the model is too fast for that path.

A shift is a statement about the velocity model, not about the source, so it
is reported per station and one at the bound raises a warning rather than
counting as a success.

### 3.3 Constraints

| constraint | how |
|---|---|
| `full` | plain least squares on six parameters |
| `deviatoric` | `tr(M) = 0` imposed by eliminating one parameter exactly — a projection onto a five-dimensional basis, not a penalty term whose weight would leave a residual trace |
| `dc` | grid over orientations; for each, the tensor is `M₀ U` with `U` fixed, so the optimal `M₀` is a one-line projection and the whole grid costs a single matrix product. Local refinement at 2° |

### 3.4 Depth

The waveforms constrain the depth better than arrival times usually do,
because the surface-wave excitation is strongly depth dependent. The whole
inversion is repeated at each depth and **the entire variance-reduction curve
is returned**, not just its maximum. A flat curve is itself the answer: the
page says so, and reports the range of depths within 5 percentage points of
the best rather than a single number.

### 3.5 Uncertainty

* **Leave-one-station-out jackknife** — the Kagan angle and the change in
  Mw, DC, CLVD and ISO caused by dropping each station. A station that moves
  the mechanism by more than ~20° is carrying the solution.
* **Bootstrap over stations** — the spread of the resulting mechanisms and
  source types. This is what decides whether a non-double-couple component is
  required: if the bootstrap CLVD interval straddles zero, it is not, and the
  page says so explicitly rather than leaving the number to be over-read.

---

## 4. Getting the data right

Two mistakes silently ruin a moment tensor, and both are handled in
`modules/mtinv/waveforms.py`:

* **The vertical sign.** A seismometer's Z is positive *up*; the Green's
  functions are NED with the third component positive *down*. Getting this
  wrong flips the vertical and turns a thrust into a normal fault while
  fitting the horizontals perfectly. The conversion happens once, and is
  tested with a spike.
* **The units.** The Green's functions are displacement in metres per newton
  metre, so the data must be displacement in metres with the response
  removed. The module does not guess: the analyst states what the data are.
  Integration from velocity is done in the frequency domain with a high pass,
  so the constant of integration cannot walk away; `counts` is accepted for
  shape inspection with a loud warning that the moment will be meaningless.

---

## 5. What is reported

`Mw` and `M0`; both nodal planes; the P, T and N axes; the tensor in NED and,
for export, in the GCMT (Up, South, East) frame; the isotropic / DC / CLVD
decomposition (Jost & Herrmann 1989; Vavryčuk 2015) with percentages that sum
to 100; the source type on the Tape & Tape (2012) lune with the bootstrap
cloud; the total, per-station and per-component variance reduction; the time
shifts; the condition number of the design matrix; and the depth curve.

The beachball is drawn by `modules/mechanism/beachball.py` — the same one the
Focal Mechanism page draws — and the first-motion solution is overlaid on it
with the Kagan angle between the two, so the two independent determinations
are compared rather than merely coexisting.

---

## 6. Validation

`python tests/run_mechanism_suites.py mtinv`

### 6.1 Whole space, the reference (44 checks)

| check | result |
|---|---|
| Analytic first, second and third derivatives of `exp(ikR)/R` vs central differences | second order in h, error 3 × 10⁻⁵ at the tested step |
| General-tensor time-domain formula vs Aki & Richards' published spherical expressions for their double-couple example (3 geometries × 6 terms) | ≤ 1.2 × 10⁻¹⁴ relative |
| Frequency-domain Green's tensor vs the time-domain formula, dt = 0.02 / 0.01 / 0.005 s | 2.8 × 10⁻³ → 7.2 × 10⁻⁴ → 1.9 × 10⁻⁴, order 1.92 |
| Near and intermediate terms die away with distance | near/far 0.42 → 0.048 → 0.005 at 5 / 50 / 500 km |
| Far-field P amplitude = `F_P Ṁ / (4πρα³r)` | 1 × 10⁻⁹ relative |
| Far-field P polarised along the ray, S across it | 1 × 10⁻¹² |
| Attenuation reduces the amplitude, does not advance the arrival, no precursor | 0.025 of elastic; 5.8 × 10⁻⁴ precursor |
| Brune moment-rate spectrum vs `M0/(1 + (f/fc)²)` to 20 f_c | 0.9 % |

### 6.2 Layered propagation (30 checks)

| check | result |
|---|---|
| Interface with no contrast: `R = 0`, `T = I` | 1.1 × 10⁻¹⁶ |
| Displacement and traction continuity, both incidence directions, P-SV and SH | 4.1 × 10⁻¹⁶ |
| Energy-flux conservation, pre-critical | 6.2 × 10⁻¹⁶ |
| Normal-incidence `R_PP`, `T_PP`, `R_SH` against the impedance formulas | 10⁻⁹ |
| Free surface: `R_PP = −1`, vertical doubles, traction vanishes at every incidence | 1.3 × 10⁻¹⁵ |
| Uniform stack has zero downward reflection; one interface reproduces the interface coefficient with the layer phase | exact |
| Splitting a layer at the source depth is a no-op | exact |
| Evanescent branch decays away from the interface | 1.6 × 10⁻⁷ after 10 km |

### 6.3 Layered Green's functions (22 checks)

| check | result |
|---|---|
| **One layer, no free surface, vs the exact whole space, all six basis tensors** | **≤ 1.1 % at dt = 0.125 s, correlation ≥ 0.99999; residual halves with dt** |
| No precursor beyond the source's own, at three dampings | matched to the exact solution |
| A uniform model cut into four layers gives the same seismogram | 6.9 × 10⁻¹⁶ |
| The free surface doubles the vertical of a vertical P ray | 2.0015 |
| Real crustal model: first arrivals vs the location module's ray theory at 80 and 160 km | 0.55 s and 1.96 s |
| The largest arrival travels at a surface-wave speed | 3.14 and 3.52 km/s (shallow Vs 3.36) |
| The source's P radiation equals the focal-mechanism module's `F_P` | exact |
| 8, 16 and 64 azimuths give identical answers | 1.1 × 10⁻¹⁵ |

### 6.4 Inversion (35 checks)

| check | result |
|---|---|
| Design matrix exactly linear in the six components | 3.5 × 10⁻¹⁶ |
| Noise-free recovery, 6 stations, three mechanisms | Kagan 0.016–0.033°, Mw to 0.001, DC ≥ 99.9 %, VR ≥ 99.7 % |
| 5 / 15 / 30 % noise | Kagan 0.6° / 2.1° / 3.7°; Mw stable to 0.01 |
| Deviatoric solution exactly traceless; DC solution exactly a double couple | < 10⁻¹² |
| More freedom never fits worse (full ≥ deviatoric ≥ DC) | holds |
| Planted time shifts (±3.2 s) recovered | < 1.2 s; not realigning is 69 points worse in VR |
| Depth scan, true depth 14 km | best 14 km, curve range 81 points |
| Jackknife exposes a reversed station | 17° rotation, correct station named |
| Bootstrap does not claim a CLVD that is not there | interval straddles zero |
| Full inversion recovers an isotropic component; deviatoric reports none and fits worse | +70 % vs +71 % true; 37.5 % vs 97.4 % VR |

### 6.5 Page, preparation and export (23 checks)

Vertical sign, integration from velocity, counts flagged, QuakeML round trip
through ObsPy with the tensor intact in the GCMT frame, all figures build, the
page renders in every reachable state.

---

## 7. Cost

The Green's functions are the expensive step. With the defaults (512 samples
at 2.5 sps, 1 Hz maximum, a three-layer crust) a two-receiver calculation takes
about 12 s and scales roughly linearly in the number of receivers and in the
number of frequencies below `f_max`. They are cached on the session against
the model, depth, geometry and settings, so changing only the inversion band
costs nothing and a depth scan pays once per depth.

---

## 8. Data flow

Through `modules/mechanism/exchange.py`, the same contract the Focal Mechanism
page uses. The Moment Tensor page consumes the hypocentre, stations, velocity
model and waveforms, and also reads `focmec_solution` to overlay the
first-motion mechanism. It publishes `mt_solution` and writes
`moment_tensor.json` into the event folder of the `.eqproj` project.

---

## 9. References

* Aki, K. & Richards, P. G. (2002). *Quantitative Seismology*, 2nd ed.,
  eqs. (4.23), (4.29), (4.32), chapter 5.
* Bouchon, M. (1981). A simple method to calculate Green's functions for
  elastic layered media. *BSSA* **71**, 959–971; (2003) *Pure appl. geophys.*
  **160**, 445–465.
* Kennett, B. L. N. (1983). *Seismic Wave Propagation in Stratified Media*.
* Müller, G. (1985). The reflectivity method: a tutorial. *J. Geophys.* **58**,
  153–174.
* Dreger, D. S. (2003). TDMT_INV: Time domain seismic moment tensor inversion.
* Minson, S. E. & Dreger, D. S. (2008). Stable inversions for complete moment
  tensors. *GJI* **174**, 585–592.
* Vavryčuk, V. (2015). Moment tensor decompositions revisited. *J. Seismol.*
  **19**, 231–252.
* Tape, W. & Tape, C. (2012). A geometric setting for moment tensors. *GJI*
  **190**, 476–498.
* Jost, M. L. & Herrmann, R. B. (1989). *SRL* **60**, 37–57.
* Kjartansson, E. (1979). Constant Q wave propagation and attenuation. *JGR*
  **84**, 4737–4748.
* Silver, P. G. & Jordan, T. H. (1982). *GJI* **70**, 755–787.
* Bowers, D. & Hudson, J. A. (1999). *BSSA* **89**, 1390–1394.
