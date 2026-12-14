# Earthquake Location Module — Design, Theory and Validation

Version 2.0 · `streamlit_app/modules/location/`

This document is the methods reference for the earthquake-location module: what
it computes, how, and what evidence there is that it computes it correctly.
The numbers quoted under **Validation** are produced by `tests/run_all.py` and
can be regenerated at any time.

---

## 1. Architecture

The module is a library first and a Streamlit page second. Nothing scientific
lives in the interface, so every result can be reproduced from a script, a
notebook, or a batch job over a whole catalogue.

| File | Responsibility |
|---|---|
| `velocity.py` | Layered velocity models, Brocher (2005) densities, TauP `.nd` construction |
| `geodesy.py` | Vectorised local flat-Earth and exact WGS84 geodesic distance/azimuth, azimuthal gap |
| `traveltime.py` | Exact 1-D ray theory, TauP, 3-D factored eikonal; analytic partials; per-layer time partition; tabulated fast path |
| `datamodel.py` | `Station`, `Pick`, `Origin`, `Magnitude`, `Event` — typed, unit-explicit, JSON round-trippable |
| `locator.py` | Oct-tree probabilistic location (EDT / Gaussian), Levenberg–Marquardt refinement, confidence ellipsoids, quality codes |
| `mcmc.py` | Bayesian inversion sampling hypocentre, origin time, velocity scale and data-error scale jointly |
| `magnitude.py` | Spectral Mw, Wood–Anderson ML, teleseismic mb, duration Md |
| `project.py` | Directory-backed projects; waveform, metadata and velocity-model ingestion |
| `export.py` | QuakeML, NonLinLoc, HYPO71, CSV, generated methods paragraph |
| `plots.py` | Interactive Plotly and publication matplotlib figures |
| `picker.py` | Waveform display, min–max decimation, interactive picking, record sections |
| `ui.py` | The Streamlit page: Project → Data → Pick → Locate → Magnitude → Export → Catalogue |

Conventions used everywhere: depth in kilometres **positive downward** from the
model datum (so a station 1.2 km above sea level sits at −1.2 km), velocity in
km/s, ray parameter in s/km, time in seconds, and **absolute** `UTCDateTime`
on every pick — never seconds relative to whichever trace happened to be first
in the stream.

---

## 2. Travel times

### 2.1 Exact ray theory in a layered half-space

The τ–p (delay-time) formulation is used throughout:

$$T(p) = \tau(p) + pX, \qquad \tau(p)=\sum_i h_i\eta_i, \qquad
X(p)=\sum_i \frac{h_i p}{\eta_i}, \qquad \eta_i=\sqrt{v_i^{-2}-p^{2}}$$

Three branch families are computed and the first arrival selected:

* **direct** (Pg/Sg) — two-point ray between source and receiver;
* **head waves** (Pn/Sn and every intra-crustal refractor) — critical refraction
  at each deeper interface, admitted only when the refractor is genuinely
  faster than every layer above it;
* **reflections** (PmP/SmS) — available on request for explicitly labelled
  phases; never used as a first arrival, where they cannot be one.

The two-point problem `X(p) = distance` is solved by Newton iteration on the
**logit variable** `q = ln(p /(p_max − p))`, for which `d ln X/dq → 1` as
`p → 0` and `→ ½` as `p → p_max`. The problem is therefore uniformly well
conditioned from vertical incidence to grazing rays, and converges to machine
precision in six iterations.

Partial derivatives are analytic:

$$\frac{\partial T}{\partial X}=p, \qquad
\frac{\partial T}{\partial z_s}= \pm\,\eta(z_s), \qquad
\frac{\partial T}{\partial x}=-p\sin(\mathrm{az}), \qquad
\frac{\partial T}{\partial y}=-p\cos(\mathrm{az})$$

with the **sign of ∂T/∂z reversed between up-going (direct) and down-going
(refracted) branches**. That sign flip is exactly what gives a layered medium
its depth resolution once the network spans the Pg/Pn cross-over.

A source lying exactly on a velocity discontinuity is admitted as a
zero-thickness head-wave leg. Without that case `T(z)` has a spurious step of
order seconds at the Moho, which would corrupt any depth search that crosses
it. An explicit continuity test checks this case.

Every arrival also returns the **time spent in each layer**, with
`layer_time.sum() == time` to machine precision. This is what allows the MCMC
to perturb the velocity model analytically by Fermat's principle instead of
re-tracing rays.

### 2.2 TauP

For regional and teleseismic distances the local crustal model is spliced on
top of ak135 or iasp91 and compiled with `obspy.taup.taup_create`; the compiled
model is cached on disk under the model fingerprint. Densities for the `.nd`
file come from Brocher (2005) when not supplied.

`obspy.taup.TauPyModel.get_travel_times` costs about 40 ms per call, so shooting
a ray per trial hypocentre is four orders of magnitude too slow for a search
that evaluates the forward problem 10⁴–10⁶ times: the run does not fail, it
never finishes. `TauPTable` therefore tabulates the first arrival on a
(source depth × epicentral distance) mesh and interpolates afterwards, exactly
as NonLinLoc does with its pre-computed grids.

The table is built from the ray-parameter sampling that `obspy` already carries
inside each `SeismicPhase`, rather than re-shooting distance by distance: each
phase's `(dist, time, ray_param)` triplets are cut at every turning point into
single-valued branches, interpolated onto the distance axis, and reduced by an
element-wise minimum over all branches of all requested phases. One source
depth costs ~15 ms. The distance axis is 0.01° out to 15°, where the local and
regional branches change slope quickly, then 0.1° to the antipode; `dT/dz`
comes from central differences along the depth axis, which reproduces the sign
flip across the cross-over automatically. Measured against `get_travel_times`
the interpolation error is 15 ms for P and 25 ms for S — an order of magnitude
below the error of the velocity model itself — and 20 000 hypocentres are
evaluated in 0.3 s (§7).

### 2.3 3-D eikonal grids

`|∇T| = s` is solved by the **factored** fast-sweeping method: `T = T₀·τ` with
`T₀ = s₀·r` the analytic homogeneous solution, so the conical source
singularity is carried exactly and the remaining factor is smooth. The
unfactored upwind scheme carries a several-per-cent bias that does *not* vanish
with grid refinement (Fomel, Luo & Qian 2009) — far too large for hypocentre
work.

The sweeps use the **level-set ordering** of Zhao (2007) and Detrixhe, Gibou &
Min (2013): nodes on a plane `i + j + k = const` are never neighbours of one
another, so a whole plane is updated at once while still reproducing, exactly,
the Gauss–Seidel order of the serial method. That is what lets a vectorised
implementation converge in the same eight sweeps as the serial one. A
plane-by-plane sweep along one axis at a time, which treats in-plane neighbours
from the previous iterate, does not: it leaves errors of several
seconds after twenty-four cycles, which is unusable. With the level-set
ordering the solver is exact to 10⁻¹³ s in a homogeneous medium and converges
in a single cycle in a layered one.

Fields are solved once per station and phase by reciprocity, and are built
**before** sampling begins (`prepare_stations`) so their cost is reported
rather than hidden inside the first likelihood evaluation. The grid must
contain the stations as well as the search volume — reciprocity puts the source
at the station — and its cell size is chosen so that the horizontal axes carry
a fixed number of nodes whatever the half-width, keeping the cost of one field
roughly constant. The consequence is a scientific limit, not a bug: covering a
500 km source–receiver geometry forces cells of several kilometres, and depth
cannot be resolved better than a cell. The 3-D grid earns its cost when the
event lies inside a local network and the model is genuinely
three-dimensional; for a regional event the exact 1-D or TauP engine is the
defensible choice, and the interface says so.

### 2.4 Tabulated fast path

`LocalTTTable` evaluates the exact solver once on a dense (depth × distance)
mesh and answers subsequent queries by bilinear interpolation, which is what
makes 10⁴–10⁶ forward evaluations affordable. Interpolation error is measured,
not assumed: see §7.

---

## 3. Location

### 3.1 Pre-location diagnostics — S−P circle intersection

Before anything is inverted, every station carrying both a P and an S reading
gives an independent estimate of its epicentral distance from the S−P interval,
read off the same engine and model the locator will use. The epicentre is then
the point minimising `Σ wᵢ(|x − xᵢ| − rᵢ)²` — the classical circle-intersection
construction — solved by a three-stage grid search so that it cannot be trapped
in a local minimum.

This matters for three reasons.

* It gives the oct-tree a **centre and a size**. Sizing the search box on the
  aperture of the network is the natural first guess and it is wrong: a 40 km
  network can record an event 3000 km away, and a box drawn around the network
  centroid then never samples the answer. This is the single commonest cause of
  a location that lands hundreds of kilometres from the catalogue with a
  residual of tens of seconds — the solver is not failing to converge, it is
  converging inside a volume that does not contain the event.
* The misfit of each circle **names the bad reading**. A phase that is
  inconsistent with the rest of the network by hundreds of kilometres is
  reported by station code before it can contaminate the inversion.
* It needs no origin time, so it is unaffected by a clock error common to all
  channels of one station.

With fewer than two S readings the construction degrades gracefully: one S−P
gives a circle and centres the box on that station; none falls back to the
first-arriving station with a box sized by `v_max × (t_last − t_first)`, and
says plainly that depth will be poorly resolved.

### 3.2 Probabilistic oct-tree search

The posterior over `(x, y, z)` is sampled by oct-tree importance sampling
(Lomax et al. 2000; Lomax & Curtis 2001). The origin time is eliminated
analytically at every trial point, so the search is genuinely three
dimensional. Cells are prioritised by `probability × volume`, the highest are
subdivided into eight, and the leaf cells tile the search volume exactly — so
the weighted leaves are an unbiased quadrature of the posterior.

Two likelihoods:

**EDT (default)** — built from *differences* of arrival times between every
pair of observations,

$$L(\mathbf{x}) = \left[\frac{1}{N_{\text{pair}}}\sum_{a<b}
\frac{1}{\sqrt{2\pi}\,s_{ab}}
\exp\left(-\frac{\big[(t_a-t_b)-(T_a-T_b)\big]^2}{2 s_{ab}^2}\right)\right]^{N}$$

with `s²_ab = σ²_a + σ²_b + σ²_model`. A single grossly mis-picked or
mis-associated arrival contributes to only a minority of pairs and cannot drag
the solution.

**Huber** — least squares for residuals within 1.5 σ and linear beyond, with the origin time as the Huber M-estimate. It equals the classical least-squares (L2) likelihood when all residuals are small, and limits the influence of late or misread arrivals.

### 3.3 Linearised refinement

The maximum-likelihood point is polished by damped Geiger inversion with
analytic partials, Levenberg–Marquardt damping, optional Huber or Tukey robust
re-weighting, and a step limiter that keeps the linearisation valid. It returns
the linearised covariance, the reduced χ², and the condition number of
`GᵀWG` — a direct measure of how ill-posed the geometry is.

### 3.3a Distant stations and depth

Beyond the crossover distance (about 100–150 km for a 30–35 km crust) the first
arrival is the weak head wave Pn/Sn. Automatic pickers often take the later
Pg/Sg instead. Those late readings at distant stations pull the depth upward,
while the epicentre hardly moves and the residuals stay small. That makes the
error easy to miss. Two safeguards handle it:

* **Use stations within (km)** (`LocatorConfig.max_distance_km`, default 0 =
  all). Only stations within this distance of the S−P trial epicentre (or the
  starting location) are used. The limit applies in Locate, Compare engines and
  MCMC. If fewer than `min_picks` usable picks would remain, it is not applied,
  and a note says so.
* **Near-station depth check.** When the limit is off and at least 5 readings
  lie beyond 110 km, the depth that fits only the readings within 110 km is
  found at the solved epicentre (L2, origin time solved). It is stored as
  `diagnostics["depth_near_stations_km"]`. If it differs from the solved depth
  by more than max(3 km, 2·ERZ), a note recommends a limit of about 100 km.

Synthetic check (southern California model, true depth 12.2 km, 200 stations at
5–190 km, Pg/Sg picked in place of Pn/Sn beyond 110 km). With all stations, the
depth comes out at 5.5 km, and the check reports 12.0 km from the near
stations. With a 100 km limit, the depth is 12.2 km. With clean picks, or with
15 % random pick blunders, no note is raised.

**EDT, L2 and Huber on late picks.** Automatic pickers tend to read emergent
onsets late, more often at larger distances. Under L2 those one-sided late
readings are absorbed by a shallower depth and a later origin time. The rms
falls while the depth moves away from the truth, so the lowest rms is not
evidence of the best depth when comparing likelihoods. The opt-in **Huber**
likelihood keeps the L2 penalty within `robust_k` (1.5) σ and grows only
linearly beyond it, with the origin time as the Huber M-estimate. In the
comparison panel, when EDT and L2 differ in depth by more than max(3 km, 3σ)
of their combined ERZ, EDT is pre-selected and the reason is shown. The
depth-agreement check now covers depth as well as the horizontal spread.
Synthetic check (true depth 12.2 km, 100 km limit, late picks with probability
rising with distance): L2 10.8 km, Huber 11.6 km, EDT 12.1 km. With clean
picks, all three give 12.2 km.

### 3.4 Uncertainty

The moments of the posterior are accumulated **inside the 99 % confidence
contour** `ln L ≥ ln L_max − χ²(dof, 0.99)/2`, not over the whole search box.
Integrating over the box makes the covariance inherit the width of the box:
cells far from the peak are never subdivided, so they keep an enormous volume,
and the EDT likelihood — deliberately heavy-tailed, so that one bad pick cannot
dominate — leaves them enough probability to matter. Doubling the box would
then double the reported error, which is an artefact of the search and not a
property of the data. The truncation is corrected exactly in the Gaussian
limit: for a multivariate normal in `p` dimensions,
`E[x xᵀ ; χ² ≤ c] = Σ · P(χ²_{p+2} ≤ c)/P(χ²_p ≤ c)`, so dividing by that ratio
recovers the untruncated covariance while remaining insensitive to the tails.
A nested second oct-tree pass resamples the posterior over a box a few
confidence lengths across once the peak is known, in the manner of NonLinLoc's
nested grids, so a wide first box costs resolution nowhere.

The 3 × 3 posterior covariance is eigen-decomposed into a confidence ellipsoid
scaled by the χ² quantile with three degrees of freedom. ERH uses the 2-D
horizontal marginal and ERZ the 1-D vertical marginal, following HYPOINVERSE
and NonLinLoc, so the numbers are directly comparable with published
catalogues. Origin-time uncertainty combines the weighted pick error with the
hypocentre covariance projected through the travel-time derivatives.

Quality codes follow HYPOINVERSE-2000 (Klein 2002): a statistical grade from
RMS, ERH and ERZ, a data grade from phase count, azimuthal gap and nearest
station, averaged towards the poorer grade.

**Velocity-model error.** `sigma_model_s` (default 0.15 s) is combined in
quadrature with every pick uncertainty. This is not decoration: it is what
stops a 0.02 s reading error from implying 200 m of depth resolution that a
1-D model cannot deliver.

### 3.5 Bayesian MCMC

`mcmc.py` samples

`x, y, z, t₀, ln α_P, ln α_S, ln s` (+ optional per-layer perturbations and
per-station static terms)

with adaptive Metropolis (Haario et al. 2001), the proposal covariance learned
during burn-in and then **frozen** so the sampling phase is exactly Markovian.
Several chains run from over-dispersed starts; convergence is reported as split
R̂ and effective sample size.

Rescaling all velocities of one wave type by α rescales every travel time of
that type by exactly `1/α` — the ray geometry, the cross-over distances and the
take-off angles are unchanged, because the eikonal equation is homogeneous in
slowness. The global velocity-scale parameters are therefore **exact, not
linearised**, which matters because that is the component of velocity-model
error that trades off most strongly with depth and origin time. Per-layer
perturbations use the first-order Fermat update `T = Σ t_l/(1+ε_l)` and are
labelled as such in the diagnostics.

---

## 4. Magnitudes

### 4.1 Mw (preferred)

Displacement spectra of the response-corrected arrival are fitted with

$$\Omega(f)=\frac{\Omega_0\,e^{-\pi f t^*}}
{\left[1+(f/f_c)^{\gamma n}\right]^{1/\gamma}}$$

(`n = 2`; `γ = 1` Brune 1970, `γ = 2` Boatwright 1980). Fitting is done on
`log₁₀` amplitude in logarithmic frequency bins so every decade carries equal
weight; `Ω₀` is eliminated analytically, leaving a two-dimensional grid search
followed by a Nelder–Mead polish, with a delete-one jackknife over frequency
bins for the parameter uncertainties.

$$M_0=\frac{4\pi\rho c^3 L\,\Omega_0}{R_{\theta\phi}F},\qquad
M_w=\tfrac23\left(\log_{10}M_0-9.1\right)$$

with ρ and c taken **from the velocity model at the hypocentre**, not from
hard-coded constants. Geometrical spreading may be the hypocentral distance or
the exact 1-D ray-tube result

$$L^2 = \frac{X\,(\mathrm{d}X/\mathrm{d}p)\cos i_s\cos i_r}{p\,c_s^2}$$

which reduces identically to the hypocentral distance in a homogeneous medium —
checked numerically. Head-wave (Pn/Sn) arrivals are excluded from the spectral
fit, because their amplitude decay does not follow body-wave spreading.

The network value is the robust mean of `log₁₀ M₀` after MAD outlier rejection;
corner frequency, source radius (Brune or Madariaga constant) and stress drop
are reported per station.

### 4.2 ML, mb, Md

* **ML** — Wood–Anderson simulation with the IASPEI (2013) static magnification
  of 1, amplitude in nanometres, and a selectable attenuation relation (IASPEI
  standard, Hutton & Boore 1987, or Richter's tabulated −log A₀). Station
  corrections are applied exactly and are unit-tested.
* **mb** — `log₁₀(A/T) + Q(Δ,h)` on short-period vertical P, restricted to
  20°–100°. **The built-in Q table is an approximate digitisation (±0.15 m.u.)
  and the code says so at run time**; replace it with an authoritative table
  before publishing mb values.
* **Md** — `a + b·log₁₀(τ) + c·Δ` with configurable coefficients (Lee et al.
  1972 defaults); the coda duration is measured automatically as the last time
  the band-passed envelope exceeds a configurable multiple of the pre-event RMS.

---

## 5. Picking and display

The waveform display is one Plotly figure with a shared time axis, so the mouse
wheel magnifies about the cursor on every trace at once, dragging pans or
box-zooms, and a click sets a pick at exactly the x coordinate returned — no
pixel-to-time conversion, no snapping to a plotted sample. The figure carries a
stable `uirevision`, so placing a pick does not throw the analyst back to the
full trace.

**Click capture.** Plotly hit-tests markers only — not lines, and not heatmaps
— and does so within a fixed few pixels that neither `marker.size` nor
`layout.hoverdistance` widens (all measured). Each waveform row therefore
carries a grid of fully transparent markers spanning the panel, and a click
snaps to the nearest node. The time resolution of a reading is consequently
`window / N_x`: a few milliseconds on a zoomed view, but several hundred on a
ten-minute one.

Two things follow from that, and the module does both. The quantisation is
written into the **pick uncertainty**, so a coarse reading is down-weighted in
the inversion instead of masquerading as a 0.05 s arrival. And the onset is
re-read inside exactly that interval with the **Akaike Information Criterion**,

`AIC(k) = k ln var(x[1..k]) + (n−k−1) ln var(x[k+1..n])`,

which is minimised where the signal's statistical character changes, i.e. at
the arrival (Maeda 1985; Zhang, Thurber & Rowe 2003). The analyst still chooses
*which* onset is being read; the AIC only decides where within the click window
it lies. The refinement is accepted only when the trailing window's RMS exceeds
the leading window's by a factor of two — otherwise the criterion would still
return its best change point in a window of pure noise and silently move the
pick. Measured on synthetic arrivals, a ±0.46 s click becomes a 10 ms reading
at a peak SNR of 8 or better, and windows without an onset are declined 59
times out of 60 (§7).

**Picks belong to the station, not the component.** A reading is drawn solid on
the trace it was made on and dotted on that station's other channels, so a P
onset can be confirmed against the vertical while S is read on the horizontals.
Only one pick per station and phase is recorded: three component copies of one
arrival are three copies of the same observation and would be weighted as three
independent data.

**Map symbols.** Stations are triangles and the epicentre is a star, as on a
printed station map. Neither can be a marker on a tiled basemap — MapLibre and
Mapbox render point symbols from the sprite sheet of the *basemap style*, not
from Plotly's symbol set, so `marker.symbol` is accepted by the schema and then
silently ignored — so both are drawn as closed polygons in geographic
coordinates, sized in kilometres from the span of the map.

Long traces are reduced with **min–max decimation**: for each screen column the
minimum *and* maximum sample are kept, so the envelope and the visible first
break are preserved exactly at any zoom while the plotted point count stays
bounded. Decimation is display-only.

Display processing (detrend, response removal, integration/differentiation,
band-pass) is applied to a copy; zero-phase filters are the default precisely
because a causal filter shifts the onset and would bias every pick. The filter
in force is recorded on each pick.

Supporting displays: theoretical arrivals overlaid once a solution exists, a
distance-ordered **record section** with the model travel-time curves (the
fastest way to spot a phase picked on the wrong branch), and a **Wadati
diagram** whose slope is an independent measurement of Vp/Vs.

---

## 6. Projects and reproducibility

A project is a directory, not a pickle:

```
<name>.eqproj/
    project.json          manifest, defaults, history
    velocity_model.json
    stations.csv          + station_extra.json for corrections and flags
    inventory.xml         StationXML when responses are loaded
    events/<event_id>/
        event.json        picks, origins, magnitudes, provenance
        waveforms.mseed   the exact data the solution came from
    catalog.csv           regenerated on every save
    exports/
```

A pickled Python object stops being readable the moment a class is renamed; a
research catalogue outlives that. Every saved origin records the software version, the
velocity-model fingerprint, the full locator configuration and the reference
epoch, so any catalogue row can be recomputed exactly. `export.methods_paragraph`
generates the methods text *from the configuration that actually ran*, so the
paper cannot drift out of step with the software.

---

## 7. Validation

All numbers from `python tests/run_all.py`.

### Travel times — against analytic solutions

| Test | Result |
|---|---|
| Homogeneous half-space vs straight-ray time | max error **1.9 × 10⁻¹³ s** |
| Two-layer head wave vs `t = x/v₂ + 2h cos θ_c/v₁` | **2.2 × 10⁻¹³ s** |
| Five-layer direct wave vs independent Brent shooting | **2.4 × 10⁻¹³ s** |
| Analytic ∂T/∂z vs centred finite differences | **6 × 10⁻⁸ s/km** |
| Analytic ∂T/∂x, ∂T/∂y vs finite differences | **< 5 × 10⁻⁴ s/km** |
| Pg → Pn cross-over branch selection | correct, single switch |
| T(z) continuity across the Moho | continuous |
| Table interpolation vs exact solver | mean **0.03 ms**, p99.9 **2.8 ms**, max **5.7 ms** |
| Throughput (1-D engine) | **5 × 10⁵** hypocentres/s/station |
| TauP table vs `obspy.get_travel_times`, P | max **15 ms**, max \|Δp\| 1.9 × 10⁻³ s/km |
| TauP table vs `obspy.get_travel_times`, S | max **25 ms**, max \|Δp\| 1.1 × 10⁻⁴ s/km |
| TauP throughput | 20 000 hypocentres in **0.22 s** (vs ≈ 14 min shooting ray by ray) |
| TauP ∂T/∂z sign flip across the cross-over | +0.154 → −0.120 s/km, correct |
| Factored eikonal, homogeneous medium | max error **5.6 × 10⁻¹³ s** |
| Eikonal vs exact ray theory, layered crust | **55 ms** at a 1 km cell, **30 ms** at 0.5 km (first order, as expected) |
| Vectorised WGS84 geodesic vs `gps2dist_azimuth` | **5 mm**, azimuth 3.7 × 10⁻⁸ ° |

### Location — synthetic recovery

12 stations, 24 phases, σ = 0.03–0.05 s:

| Test | Result |
|---|---|
| True (21.44, 40.28, 9.5 km) | recovered (21.4401, 40.2796, **9.60 km**) |
| Errors | **42 m horizontal, 98 m depth, 17 ms origin time** (3.7 s runtime) |
| Depths 1.5 / 5 / 18 / 30 km | recovered to better than **560 m** |
| 3 grossly mis-picked arrivals, EDT | **90 m** horizontal error |
| Same data, plain L2 | 1.96 km horizontal, **11 km** depth error |
| Fixed-depth mode | honoured exactly |

### Search volume and pre-location diagnostics

| Test | Result |
|---|---|
| S−P preliminary epicentre, event 430 km outside a 60 km network | **3.7 km** from truth; circles agreeing to **0.8 km** |
| Same event, full solver started from the default 120 km box | located to **18.9 km**, RMS **69 ms** (depth unresolved at that geometry, as it must be) |
| One S reading corrupted by +45 s | offending station **named before inversion** |
| ERH, ERZ when the box is widened four-fold | 0.43 → **0.43 km**, 2.04 → **2.04 km** — independent of the search volume |

### Phase picking

| Test | Result |
|---|---|
| AIC refinement of a ±0.46 s click, peak SNR 25 | 100 % accepted, median \|Δt\| **10 ms** |
| AIC refinement, peak SNR 8 | 95 % accepted, median \|Δt\| **10 ms** |
| AIC on pure noise | declined **59/60** — the analyst's reading stands |
| Pick uncertainty over a 600 s window | 333 ms raw, **20 ms** zoomed, 83 ms refined |

### Uncertainty calibration — Monte Carlo, 25–30 realisations

With the assumed pick error equal to the injected noise and no extra model
error:

| Likelihood | Reported sd (x, y, z) km | Empirical sd (x, y, z) km | Coverage of the 68 % ellipsoid |
|---|---|---|---|
| L2 | 0.068, 0.072, 0.391 | 0.085, 0.065, 0.404 | 48 % |
| EDT | 0.099, 0.110, 0.580 | 0.090, 0.065, 0.409 | 88 % |

The Gaussian posterior reproduces the empirical scatter — that *is* the
definition of a calibrated uncertainty — and EDT is conservative by about 35 %,
which is the expected behaviour of a differential-time likelihood and errs in
the safe direction. Adding `sigma_model_s` widens both proportionally, as it
should.

### Bayesian MCMC

| Test | Result |
|---|---|
| Recovery | 26 m horizontal, 100 m depth, 9 ms origin time (3.6 s) |
| Convergence | max R̂ **1.008**, min ESS **873**, acceptance 0.36 |
| Velocity model deliberately 4 % too fast | `ln α_P` recovered as **−0.0496** (expected −0.0392); depth still within **0.26 km** |
| Widening the velocity prior 0.001 → 0.05 | ERZ 0.31 → 0.51 km, origin-time sd 0.023 → 0.091 s |

The last row is the point of the whole exercise: velocity-model uncertainty is
propagated into the depth and origin-time errors instead of being ignored.

### Magnitudes

| Test | Result |
|---|---|
| Ray-theoretical spreading in a homogeneous medium vs hypocentral distance | **0.001 %** |
| Spectral fit with 12 % scatter: Ω₀ / f_c / t* | 1.3 % / 11 % / 0.003 s |
| End-to-end Mw from synthetic traces with a known M₀ | recovered **3.667** vs true **3.668**; M₀ 3.99 × 10¹⁴ vs 4.00 × 10¹⁴ N m (**0.3 %**) |
| Corner frequency | 3.49 Hz recovered vs 3.5 Hz |
| Head-wave arrivals | correctly excluded from the spectral fit |
| ML station correction | applied exactly |

---

## 8. Known limitations

* The 1-D engine treats reflections as named phases only; they are never
  selected as first arrivals, which is correct for a model with velocity
  increasing downward but would need revisiting for a strong low-velocity zone.
* The 3-D eikonal back-end is first-order accurate away from the source; use a
  grid spacing of ≤ 1 km for shallow work, and prefer the 1-D engine when the
  model really is 1-D.
* Per-layer velocity perturbations in the MCMC are first-order (Fermat); the
  global scale parameters are exact. Keep per-layer priors to a few per cent.
* The built-in mb calibration table is approximate — see §4.2.
* Double-difference relocation of clusters is not implemented yet; the data
  model (absolute times, station terms, per-layer partials) is arranged so that
  it can be added without disturbing anything above.

---

## 9. References

Aki & Richards (2002) *Quantitative Seismology*, 2nd ed.
Boatwright (1980) BSSA 70, 1–27.
Boore & Boatwright (1984) BSSA 74, 1615–1621.
Brocher (2005) BSSA 95, 2081–2092.
Brune (1970) JGR 75, 4997–5009.
Červený (2001) *Seismic Ray Theory*.
Fomel, Luo & Qian (2009) J. Comput. Phys. 228, 6440–6455.
Font et al. (2004) GJI 158, 655–675.
Geiger (1910) Nachr. Ges. Wiss. Göttingen 4, 331–349.
Haario, Saksman & Tamminen (2001) Bernoulli 7, 223–242.
Hanks & Kanamori (1979) JGR 84, 2348–2350.
Hutton & Boore (1987) BSSA 77, 2074–2094.
IASPEI (2013) Magnitude Working Group recommendations.
Kennett & Engdahl (1991) GJI 105, 429–465; Kennett et al. (1995) GJI 122, 108–124.
Klein (2002) USGS Open-File Report 02-171 (HYPOINVERSE-2000).
Lee et al. (1972) USGS Open-File Report.
Lomax et al. (2000) in *Advances in Seismic Event Location*, 101–134.
Lomax & Curtis (2001) EGS Geophys. Res. Abstr. 3, 955.
Madariaga (1976) BSSA 66, 639–666.
Myers, Johannesson & Hanley (2007) GJI 171, 1049–1063.
Vehtari et al. (2021) Bayesian Analysis 16, 667–718.
Zhao (2005) Math. Comp. 74, 603–627.
