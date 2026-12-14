# Focal Mechanism — methods reference

`modules/mechanism/` + `modules/focmec/` + `pages/5_📐_Focal_Mechanism.py`

First-motion and amplitude-ratio focal mechanisms with an uncertainty that is
derived rather than assumed. The method is Hardebeck & Shearer (2002, 2003) —
the algorithm behind HASH — implemented from the papers, with two deliberate
departures that are documented and justified below.

---

## 1. What the module is fitted to

### 1.1 Polarities

A first motion is a single bit, and a very robust one: it does not depend on
the instrument gain, the source time function, attenuation or the geometrical
spreading. It depends on the **take-off angle**, which is the weak link.

Polarities are read from the `polarity` field of the `Pick` objects the Data
Processing and Earthquake Location pages produce, or from SAC headers (`ka`,
`user7`) written by the picker. Each gets a weight in [0, 1] built from the
analyst's HYPO71 weight code, the onset description (`i`/`e`/`q`), the
picker's confidence and the SNR (`modules/focmec/observations.py`,
`quality_weight`).

### 1.2 Amplitude ratios

S/P, SH/P and SV/P ratios are measured on the rotated ZRT record and corrected
into ratios of **radiation coefficients**, which is what a trial mechanism
predicts. Writing the far-field displacement as
`u = C F / (4 π ρ c³ L) · exp(−π f T / Q) · |Ṁ|`,

```
|F_S / F_P| = (A_S / A_P) (C_P / C_S) (β/α)³ (L_S / L_P) exp(+π f (T_S/Q_S − T_P/Q_P))
```

where

* `C` is the **exact** free-surface response at that station's own velocities
  and that phase's ray parameter, obtained by solving the boundary-value
  problem rather than by transcribing coefficients
  (`modules/mechanism/radiation.py`, `free_surface_psv`);
* `L` is the **exact 1-D ray-tube** geometrical spreading from the location
  module (`geometrical_spreading(mode='ray')`), not `1/r`;
* `α`, `β`, `ρ` are taken at the hypocentre from the velocity model the event
  was located in.

Every correction is recorded per measurement (`AmplitudeRatio.correction_log10`
and `.meta`), so it can be audited.

**Where this can still go wrong, stated in the module:** an instrument
response that is not flat across the band does not cancel in the ratio; a head
wave (Pn, Sn) is not a geometrical ray and its amplitude does not obey the
formula at all — such arrivals are flagged (`RayGeometry.head_wave`) and
excluded from ratios while their **polarity is still used**; and an unknown Q
leaves a bias of order `π f (T_S/Q_S − T_P/Q_P) / ln 10`, which is why the
default ratio uncertainty is 0.2 log units rather than the measurement
precision.

---

## 2. Take-off angles, and why there is an ensemble

A 10° error in take-off moves a station across a nodal plane and flips the
sign the inversion is trying to fit. Take-off angles come from the
application's own travel-time engines (exact layered ray theory by default,
TauP or the 3-D eikonal grid if selected), so they are consistent with the
hypocentre.

Following Hardebeck & Shearer (2002), the search is not run once. It is run
once per member of an ensemble of plausible (velocity model, hypocentre)
pairs:

* layer velocities perturbed by a fractional 1σ (default 5 %), with a common
  factor plus a smaller per-layer factor — because a 1-D model is usually too
  fast or too slow *as a whole*;
* the Vp/Vs ratio perturbed separately (default 2 %), so perturbing Vp alone
  does not move Vp/Vs;
* interface depths perturbed (default 1.5 km);
* the hypocentre drawn from the **location posterior covariance** the locator
  already reports (`Origin.covariance_xyz`), falling back to ERH/ERZ.

The first ensemble member is always the unperturbed calculation, so an
ensemble of size 1 reduces to a classical deterministic grid search.

---

## 3. The search

### 3.1 Grid

Orientations are sampled uniformly in `(strike, cos dip, rake)` — the uniform
measure on fault orientations. Sampling the dip uniformly *in angle* would
over-represent shallow-dipping planes and bias the average mechanism.

One consequence is worth knowing: because the solid angle of near-vertical
fault normals is small, the shallowest dip on the grid is
`acos(1 − 1/(2 n_dip))`, about 13.6° at the default 5° spacing. The local
refinement pass (1° steps around the preferred orientation) is what resolves
shallower dips; with refinement off and a coarse grid, dips are biased steep.

### 3.2 Likelihood — the first departure from HASH

HASH counts misfitting polarities. That treats a station sitting almost on a
nodal plane as exactly as binding as one in the middle of a compressional
quadrant, and near-nodal readings are both the least reliable and often the
most numerous constraint in a small network.

The default here is the probabilistic model of Walsh, Arnold & Townend (2009)
and Pugh et al. (2016):

```
P(y | F) = (1 − 2p) · ½ [1 + erf( y F / (√2 σ) )] + p
```

with `F` the predicted P radiation coefficient (a unit double couple has RMS
`√(4/15) = 0.516`), `σ` the amplitude noise in those units (default 0.15, so a
station within about 8° of a nodal plane carries almost no weight), and `p` a
small probability that the reading is simply wrong. Amplitude ratios enter
with a Laplace likelihood of scale `ratio_sigma_log10`, which is robust to the
occasional badly mis-measured amplitude in a way a Gaussian is not.

The counting misfit is retained (`polarity_model='counting'`) so that
published HASH solutions can be reproduced.

**Why it matters, measured.** On a clean 20-station synthetic with realistic
focal-sphere coverage, counting returned a mechanism 36° from the truth
because the acceptable set was dominated by orientations that misfit only a
near-nodal station; the probabilistic likelihood returned 12°.

### 3.3 Combination — the second departure

HASH keeps every orientation inside a fixed misfit threshold and weights them
equally. Here the acceptable set is weighted by its posterior probability
(`weighting='likelihood'`, the default), which with clean data gives the
zero-misfit region the weight it deserves instead of letting a much larger
one-misfit region outvote it. Each ensemble member contributes the same total
weight whatever the size of its acceptable set, so one badly constrained
realisation cannot swamp the rest.

When the acceptable set has to be thinned for memory, ties are broken at
random from a fixed seed — never by grid order, which runs from low strike to
high and would return a systematically biased sample.

### 3.4 Averaging

A double couple has a four-fold ambiguity, so the members cannot simply be
averaged. Each is mapped onto the representation closest to the running mean
(HASH's `mech_avg`), the mean is re-orthogonalised symmetrically after every
pass, and members more than 100° away are left out of the mean and reported
separately as a possible second solution.

---

## 4. What is reported

| quantity | meaning |
|---|---|
| `plane1`, `plane2` | the preferred mechanism and its auxiliary plane |
| `rms_plane1_deg`, `rms_plane2_deg` | posterior-weighted RMS angular deviation of each nodal plane over the acceptable set — the fault-plane uncertainty |
| `kagan_mean_deg`, `kagan_p90_deg` | Kagan-angle spread of the acceptable set about the preferred mechanism |
| `probability_within_30deg` | fraction of the posterior within 30° (Kagan) |
| `stdr` | station distribution ratio (Reasenberg & Oppenheimer 1985): low when the solution rests on near-nodal observations |
| `misfit_polarity`, `n_polarity_misfits` | weighted fraction and count of wrong polarities |
| `misfit_ratio` | mean absolute amplitude-ratio misfit, log10 units |
| `azimuthal_gap_deg` | largest azimuthal gap between usable observations |
| `quality` | A–D, the **worst** of the three criteria below |
| `secondary` | a second solution family, when more than 20 % of the posterior lies beyond 30° |

**Quality** is the worst of: fault-plane RMS (A ≤ 25°, B ≤ 35°, C ≤ 45°, else
D); posterior concentration within 30° (A ≥ 0.8, B ≥ 0.6, C ≥ 0.5, else D);
and STDR (A ≥ 0.5, B ≥ 0.4, else C). It is capped at C when there are fewer
than 8 polarities and no ratios, or when the azimuthal gap exceeds 180°. An
apparently tight mechanism resting entirely on near-nodal stations is not a
good mechanism, which is why the grade is the worst indicator rather than an
average.

---

## 5. Stress inversion

Michael (1984, 1987): slip is parallel to the resolved shear traction
(Wallace–Bott), which makes the problem linear in the five components of a
deviatoric stress tensor once `|τ| = 1` is assumed.

Three refinements over the textbook recipe, all tested:

1. **The linearisation is iterated.** `|τ| = 1` is not true, and using it
   tilts the answer by a few degrees — up to ten when the faults are
   heterogeneous. Solving, computing the implied `|τ_i|`, rescaling each
   mechanism's three equations by it and solving again converges in three or
   four passes. On noise-free Wallace–Bott data the mean slip misfit falls
   from 2–4° (single pass) to below 0.1°, and the principal directions from
   ~10° off to ~0.01°.
2. **Fault-plane selection** by Vavryčuk's (2014) instability criterion,
   iterated with the stress; `random` (Michael's original, the most
   conservative bootstrap) and `given` are also available. Note that the two
   nodal planes of an *optimally oriented* fault have identical instability —
   Coulomb theory has no preference between conjugates — so no criterion can
   pick the true plane reliably for a population sitting at the optimum, and
   the module does not claim to.
3. **Rank check.** A set of near-identical fault orientations makes the design
   matrix rank deficient, and the bootstrap cannot see it because every
   resample is the same data. The singular values can, and a warning is
   issued with the numerical rank and condition number.

Reported: the three principal **directions**, the shape ratio
`R = (σ1 − σ2)/(σ1 − σ3)`, the Anderson regime and A-φ (Simpson 1997), the
mean and median slip misfit, bootstrap 95 % cones for S1 and S3 and a 95 %
interval for R. **Not** reported: any stress magnitude — slip directions
contain no such information and the module refuses to invent one.

---

## 6. Validation

`python tests/run_mechanism_suites.py mechanism focmec`

### 6.1 Algebra and geometry (120 checks)

| check | result |
|---|---|
| Dyadic `M = M0(sn + ns)` vs Aki & Richards eq. (4.83), 500 random mechanisms | 1.8 × 10⁻¹⁵ |
| Double-couple eigenvalues `(+M0, 0, −M0)` | 1.3 × 10⁻¹⁵ |
| SDR → tensor → nodal planes round trip, 800 mechanisms | < 10⁻⁴ ° (arccos conditioning) |
| Auxiliary plane is an involution; planes perpendicular | 8.6 × 10⁻¹⁶ |
| NED ↔ GCMT (USE) round trip | exact |
| Explosion / CLVD / DC decompose to 100 % of themselves | < 10⁻⁹ % |
| \|iso\| + \|dc\| + \|clvd\| = 100 % for random tensors | 2.8 × 10⁻¹⁴ |
| Lune coordinates round trip; Tape & Tape parameterisation | 4.7 × 10⁻¹³ ° |
| Kagan angle: self 0, auxiliary plane 0, symmetric, ≤ 120° | exact |
| Kagan angle on analytic pairs (strike-slip separated by Δ strike; thrust vs normal = 90°) | 10⁻⁶ ° |
| `F_P`, `F_SV`, `F_SH` from `γ·M·γ` vs Aki & Richards (4.84)–(4.86) | 1.9 × 10⁻¹⁵ |
| ⟨F_P²⟩ = 4/15 and ⟨F_S²⟩ = 2/5 over the focal sphere (4 × 10⁵ samples) | 0.2663 / 0.4003 |
| P radiation vanishes on both nodal planes | 1.8 × 10⁻¹⁴ |
| Free surface: residual traction at every incidence | 1.1 × 10⁻¹⁶ |
| Free surface: energy conservation | 8.4 × 10⁻¹⁶ |
| Free surface: normal incidence doubles the vertical, `R_PP = −1` | exact |
| Equal-area projection is area preserving; inverts exactly | 2.2 × 10⁻¹⁶ |
| Take-off angle in a homogeneous half-space = `atan2(x, z)` | 2.8 × 10⁻¹⁴ ° |
| Exact ray-tube spreading reduces to the hypocentral distance | 3.5 × 10⁻⁶ |
| Plotted nodal traces have zero P radiation | 1.4 × 10⁻¹⁵ |

### 6.2 Focal mechanism (38 checks)

| check | result |
|---|---|
| Noise-free recovery, 20 stations, three mechanisms | Kagan 6.9°, 8.2°, 12.0°; zero misfits |
| Ensemble search (15 members) | Kagan 14.8°, reported RMS 15.5° |
| One flipped polarity in twenty | Kagan 13.9°, the station named |
| Amplitude ratios on a 6-station network | Kagan 15.2° → 0.8°; acceptable set 2000 → 54 |
| 0.2 log-unit ratio noise | Kagan 5.1° |
| Mechanism average: identical, ambiguous and jittered sets | exact / exact / 0.30° |
| One-annulus network (no depth resolution) | flagged; error 17° vs reported RMS 15° |
| **Uncertainty calibration, 30 random events, 5 % polarity errors** | **median error 18.6° vs median reported RMS 20.9° (ratio 0.89); correlation r = 0.39** |

The calibration line is the one that matters for a published solution: an
uncertainty that is systematically too small is worse than no uncertainty.

### 6.3 Stress inversion (37 checks)

| check | result |
|---|---|
| Design matrix == shear-traction operator | 8.9 × 10⁻¹⁶ |
| Exact recovery from noise-free Wallace–Bott data (3 regimes) | principal directions < 0.15°, R to 0.001, misfit < 0.07° |
| Iterated vs single-pass linearisation | 2.1–4.0° → 0.02–0.06° mean misfit |
| 15° slip noise, 40 mechanisms | S1 2.0°, S3 2.1°, R 0.62 vs 0.60 |
| Bootstrap 95 % cone contains the truth | 2.0° error vs 3.0° cone |
| Vavryčuk instability: maximum is exactly 1 at the Coulomb optimum | 1.0000, optimal strike to 0.1° |
| Three mechanisms refused; eight accepted with a warning | as specified |
| A single repeated fault detected as rank deficient | rank 2, condition 3.5 × 10¹⁶ |

---

## 7. Data flow

Everything the page needs comes through `modules/mechanism/exchange.py`, which
is the single place that knows the session keys:

```
Data Processing ──picks, polarities, SAC headers──┐
Earthquake Location ──origin, stations, model, stream──┤
                                                        ├──► Focal Mechanism
                                                        │       │
                                                        │       ├─► focmec_solution
                                                        │       ├─► focmec_observations
                                                        │       └─► mechanism_catalogue (stress)
                                                        └──► Moment Tensor (reads focmec_solution
                                                              and overlays it on the beachball)
```

`read_event_context()` is forgiving: the hypocentre can come from the
Location project or, failing that, from the `evla`/`evlo`/`evdp`/`o` SAC
headers the Location module's Export tab stamps. Whatever is missing is
listed in plain words with the page that produces it.

Outputs: `focal_mechanism.json` in the event folder of the `.eqproj` project,
QuakeML (`FocalMechanism` with nodal planes, principal axes, station polarity
count, misfit and STDR), FOCMEC and HASH input files, CSV tables of the
station fit and of the acceptable solutions with their weights, a
publication-quality PDF beachball, and a methods paragraph.

---

## 8. References

* Aki, K. & Richards, P. G. (2002). *Quantitative Seismology*, 2nd ed.
* Hardebeck, J. L. & Shearer, P. M. (2002). A new method for determining
  first-motion focal mechanisms. *BSSA* **92**, 2264–2276.
* Hardebeck, J. L. & Shearer, P. M. (2003). Using S/P amplitude ratios to
  constrain the focal mechanisms of small earthquakes. *BSSA* **93**,
  2434–2444.
* Reasenberg, P. & Oppenheimer, D. (1985). FPFIT, FPPLOT and FPPAGE. *USGS
  Open-File Report* 85-739.
* Walsh, D., Arnold, R. & Townend, J. (2009). A Bayesian approach to
  determining and parametrising earthquake focal mechanisms. *GJI* **176**,
  235–255.
* Pugh, D. J., White, R. S. & Christie, P. A. F. (2016). A Bayesian method for
  microseismic source inversion. *GJI* **206**, 1009–1038.
* Kagan, Y. Y. (1991). 3-D rotation of double-couple earthquake sources.
  *GJI* **106**, 709–716.
* Michael, A. J. (1984). *JGR* **89**, 11517–11526; (1987) *JGR* **92**,
  357–368.
* Vavryčuk, V. (2014). Iterative joint inversion for stress and fault
  orientations from focal mechanisms. *GJI* **199**, 69–77.
* Vavryčuk, V. (2015). Moment tensor decompositions revisited. *J. Seismol.*
  **19**, 231–252.
* Tape, W. & Tape, C. (2012). A geometric setting for moment tensors. *GJI*
  **190**, 476–498.
* Jost, M. L. & Herrmann, R. B. (1989). *SRL* **60**, 37–57.
* Snoke, J. A. (2003). FOCMEC: FOCal MEChanism determinations.
* Simpson, R. W. (1997). Quantifying Anderson's fault types. *JGR* **102**,
  17909–17919.
