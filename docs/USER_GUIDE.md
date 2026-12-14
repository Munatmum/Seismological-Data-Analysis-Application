# Seismology Analysis Platform — User Guide

A step-by-step guide to running the platform, from starting it for the first time to
exporting a figure.

If you have half an hour and no data yet, start with **§2, the five-minute tour**. It
runs the whole receiver-function workflow on a synthetic dataset whose answer is known,
so you learn the interface and verify your installation at the same time.

---

## 1. Before you start

### 1.1 Starting the application

From the folder that contains `main.py`:

```bash
streamlit run main.py
```

A browser tab opens at the landing page. If it does not, the terminal prints a local URL
— open that.

### 1.2 What you should see

The landing page lists the six modules, each with an *Open* button: Earthquake
Location, Source Parameters, Moment Tensor Inversion, Receiver Function, Focal Mechanism
and Data Processing.

The menu at the top of the sidebar is the same on every page: **Home** and **User
Guide**, then the analysis modules in the usual order of work (Data Processing,
Earthquake Location, Source Parameters, Moment Tensor, Focal Mechanism, Receiver
Function). You can move between modules at any time; each keeps its own state.

### 1.3 Where your work is stored

This matters more than it sounds.

| Module | Where results live | Survives a restart? |
|---|---|---|
| Receiver Function | a **project folder** you choose, on disk | yes, completely |
| Source Parameters | the session, plus files you export | export before you close |
| Data Processing | files you write in its own tabs | yes, they are files |
| Earthquake Location | the session, plus files you export | export before you close |

The Receiver Function module is the strictest: every computation is written to disk with
the parameters that produced it, so you can close the browser mid-analysis and pick up
exactly where you were. The others hold more in memory — export when you have something
you want to keep.

### 1.4 A note on "the machine running the application"

Streamlit runs on a server and shows you a browser page. Usually that server is your own
laptop, and the two are the same machine. If somebody has deployed the platform for your
group, they are not: folder browsers show **the server's** filesystem, and the way to get
*your* files in is to upload them. Every panel that browses folders says which it is
doing.

---

## 2. The five-minute tour

Do this once. It exercises the entire receiver-function pipeline offline and ends with a
number you can check.

1. On the landing page, click **Open 📡 Receiver Function**.
2. In the sidebar, click **📂 Open or create a project**. Browse to the folder where you
   keep work, type a name such as `rf_tour`, and click **Create & open**. The sidebar now
   shows the project path and a row of zero counts.
3. In the sidebar, set **Data source** to **Synthetic demo**. Tab **1 · Event Selection &
   Coverage** shows the **Synthetic demo dataset** box;
   click **Generate the demo dataset**. You now have two stations, `XD.DEMO1` and
   `XD.DEMO2`, with 14 records each, and `XD.DEMO1` is selected in the sidebar.
4. Open tab **3 · Deconvolution & QC** and click **Run deconvolution — XD.DEMO1
   (14 records)**. The **Trace review** below should show roughly eleven accepted receiver
   functions and three rejected ones: the demo deliberately includes noisy records, and
   the quality checks should have caught exactly those.
5. Open tab **4 · H-κ Stacking & Results**. The stack is drawn at once; click **Compute
   bootstrap uncertainty and save the result**.

**The check:** `XD.DEMO1` was generated with a crust 32 km thick and Vp/Vs of 1.74. The
recovered H should be within a kilometre or so of 32 km and κ within about 0.02 of 1.74,
with the true values inside the bootstrap interval. `XD.DEMO2` is 38 km and 1.78.

If those numbers come back right, your installation is working end to end.

---

## 2.1 Example data

Two real, open data sets ship with the application, so no download is needed. Each
comes with catalogue values to compare with. The files and their citations are described
in `sample_data/README.md`.

| Data set | Where | What it loads |
|---|---|---|
| Ridgecrest aftershock (earthquake modules) | Data Processing → **📂 Load Waveforms & StationXML** → **Example data** box → *Load the example data* | 96 SAC waveforms (raw counts) of 32 stations with the analysts' P and S picks and P first motions in the headers, and the StationXML with the instrument responses |
| Station XI.RAYN (Receiver Function) | Receiver Function sidebar → *Open the example project* | 275 teleseismic records with StationXML, in a project at `~/RF_projects/EXAMPLE_XI_RAYN` |

The earthquake example follows the same route as the user's own data: load it in Data
Processing, remove the instrument response there if required, review or replace the picks
in SAC PPK, and send the event to Earthquake Location (select the southern-California
velocity model there) and on to Source Parameters, Moment Tensor and Focal Mechanism. The
analysis pages show a pointer to Data Processing instead of an example box of their own.

**The Ridgecrest aftershock** of 2019-07-07 05:38 UTC (M~W~ 4.52, depth 10.5 km) was
recorded by 32 broadband stations of the Southern California Seismic Network at 6–111 km.
Answers to compare with:

- SCSN catalogue hypocentre: 35.7687 N, 117.5755 W, 10.5 km. The default locator gives
  35.7696 N, 117.5827 W, 10.9 km, 0.7 km from it.
- SCSN moment tensor: 230/81/−46, M~W~ 4.53, depth 11 km. With the example's settings
  (response removed, deviatoric, 0.05–0.12 Hz, depth 11 km) this application gives
  M~W~ 4.54, 233/87/−49, VR 83 %, 7° from SCSN.
- HASH first-motion mechanism: 327/42/−168. From the 29 polarities alone this
  application gives 224/77/−25 (quality A), 25° from HASH.

**Station XI.RAYN** (Ar Rayn, Saudi Arabia) recorded 275 teleseismic events at 31–90°
during the 1995–1997 broadband deployment on the Arabian Shield. With the settings stored
in the example project (iterative deconvolution, Gaussian a = 2.5, minimum SNR 4,
V~P~ 6.3 km/s), the H–κ stack gives **H = 38.7 km and κ = 1.764** from 106 accepted
receiver functions. Park and Levin (2000) place the Moho near 40 km beneath Ar Rayn.

---

## 3. The Receiver Function module

### 3.1 How the page is organised

The sidebar holds the project and the settings that apply everywhere: the **Data
source**, the **Station** being analysed, the **Deconvolution** method with its Gaussian
filter `a` and method parameter, and **Remove instrument response**. **Save settings to
project** writes them into the project's `project.yaml`; they are also saved whenever a
run starts.

The work itself is done in five tabs:

| Tab | What it is for |
|---|---|
| 1 · Event Selection & Coverage | bringing records in, and choosing which events to use |
| 2 · Pre-processing & Rotation | filter, window, rotation, and the signal-to-noise screen |
| 3 · Deconvolution & QC | computing the receiver functions, the gather, and trace review |
| 4 · H-κ Stacking & Results | crustal thickness and Vp/Vs, uncertainty, and saving results |
| 5 · CCP Cross-section | depth sections through several stations |

The tabs follow the order of the analysis, but any tab can be revisited at any time; a
change in an earlier tab is used the next time a later tab is run.

### 3.2 Projects

A project is one folder holding everything: the catalogue of stations, events and
records, the waveforms, the receiver functions, the results, and the configuration that
produced them. It is self-contained, so it can be copied to another machine or archived
with a paper.

- **📂 Open or create a project** lists recent projects and lets you browse to a folder.
  A folder that already contains a project is recognised and opened.
- To start a new project, browse to the **parent** folder, type a name and click
  **Create & open**. A project is never created on top of a non-empty folder that is not
  already one.
- **🧪 Open the example project** opens the example station described in Section 2.1.

### 3.3 Tab 1 — Event Selection & Coverage

The **Data source** in the sidebar chooses how new records arrive. Records already in the
project are analysed the same way whatever their source.

#### Fetch via FDSN

1. Search for stations and choose the **Waveform / metadata centre**. The map shows the
   stations found.
2. Choose the **Station to process**, set **Min magnitude**, **Min distance (°)** and
   **Max distance (°)**, and the **Catalogue**, then click **Search events for …**.
3. Select the events to use and click **Download waveforms for … selected event(s)**.

The distance defaults, 30° to 90°, are the usable window for teleseismic P: nearer than
about 30° the upper-mantle triplications contaminate the arrival, beyond about 95° it
diffracts into the core shadow. The station's StationXML is downloaded with the
waveforms; it is kept in the project's `cache` folder, where response removal reads it,
and a copy is written next to the waveforms in `waveforms/NET.STA/`, so the waveform
folder can be reused or shared on its own.

#### Upload miniSEED + StationXML

1. Drop the waveform files of every event (miniSEED or SAC; all components) into
   **Waveforms**, and the station's StationXML into **StationXML**. The StationXML gives
   the station position and the instrument response.
2. SAC files whose headers already carry the event are used as they are. For the other
   records, choose a **Catalogue** (USGS, ISC, EMSC or GFZ) and a **Min magnitude**, and
   click **Find the events and compute the geometry**. Each record is matched to the
   largest catalogue event whose predicted P arrival falls inside the record and whose
   distance is 25–100°; the back-azimuth, distance and ray parameter are computed. A
   record without a match states why, for example an event that is too close for a
   receiver function.
3. Events that are not in an online catalogue, such as those of a local bulletin, can be
   supplied as a QuakeML file in **Event file (QuakeML, optional)** and chosen as
   **Event file** in place of a catalogue.
4. Check the table. Back-azimuth, ray parameter (in **s/km**; teleseismic P lies between
   0.03 and 0.09), origin time and magnitude can be edited by hand.
5. Click **Ingest … record(s) into the project**. The ingested station is selected in the
   sidebar.

#### Synthetic demo and example data

**Synthetic demo** builds two synthetic stations with known crusts (Section 2).
**Example data (XI.RAYN, Saudi Arabia)** loads a real station with its StationXML
(Section 2.1). Each should be loaded into a project of its own.

#### Coverage

**Coverage of the records in the project** shows the events of the selected station by
back-azimuth and distance. Events can be excluded or re-included in the table and the
change applied with **Apply: exclude …, re-include …**. Excluded records are kept in the
project but are not deconvolved, and every change is logged with its reason.

### 3.4 Tab 2 — Pre-processing & Rotation

| Setting | What it does | When to change it |
|---|---|---|
| Bandpass low / high (Hz) | pre-deconvolution filter | the high corner must stay below the Nyquist frequency of the resampled data |
| Window start / end (s rel. P) | the record window around the predicted P | the default −10 to +120 s covers the crustal multiples |
| Rotation | ZRT (deconvolve R by Z) or LQT (Q by L, using the incidence angle) | LQT suppresses P energy leaking onto the daughter component |
| Resample (Hz) | target sampling rate | lower it to speed up a large run |

A record can be inspected before and after rotation. A good record shows a clear P pulse
at 0 s on Z and R, and little P energy on T. **Sensor orientation check** scans a
back-azimuth correction for stations whose horizontal components are misoriented.

**Signal-to-noise screen.** **Measure SNR on all … records** computes the peak of P over
the noise RMS for every record in use; **Exclude the … record(s) below SNR …** removes the
weak ones in one step and reports how many were excluded and how many remain. The same
minimum SNR is used by the automatic quality control in tab 3.

If response removal is switched on and the project holds no StationXML, the tabs say so
and offer **Turn response removal off**, which is correct for synthetic data and for
records already in physical units.

### 3.5 Tab 3 — Deconvolution & QC

The method and its parameters are set in the sidebar:

| Method | Character | Main parameter |
|---|---|---|
| Time-domain iterative (Ligorría & Ammon) | clean, sparse, good default | maximum iterations |
| Frequency-domain water-level | fast, stable, slightly broadened pulses | water level, as a fraction of the peak denominator power |
| Multitaper | robust on noisy data | time-bandwidth NW |

- **Gaussian filter `a`** (Hz) sets the resolution: the usable bandwidth is roughly
  `a/2` Hz. `a = 2.5` suits crustal work; a higher `a` sharpens the pulses and amplifies
  noise.
- **Multitaper NW** defaults to **2.0, not the conventional 4.0**. Taper averaging smooths
  over `W = NW/(N·dt)` and attenuates any phase delayed by more than `1/W`; at NW = 3 the
  PpPs multiple reverses sign, which corrupts H-κ.

**Run deconvolution** processes the selected station, or every station in the project
with the same settings (which a CCP section in tab 5 requires). Each receiver function
passes automatic quality control; a rejected one carries the reason.

The **gather** shows the receiver functions in back-azimuth bins, as individual traces
ordered by back-azimuth, distance or ray parameter, or as an image, with the stack of the
accepted traces on top. **Transverse receiver functions** are shown at their true size,
as a check for dipping layers and anisotropy.

**Trace review** shows each receiver function with a **Keep** or **Exclude** button. A
decision made by hand overrides the automatic one and is logged with its reason.

### 3.6 Tab 4 — H-κ Stacking & Results

Zhu & Kanamori (2000) stacking over trial thickness H and Vp/Vs κ, with the weights
**w1 · Ps**, **w2 · PpPs** and **w3 · PsPs+PpSs**. The search range (**H min/max**,
**κ min/max**) and the crustal **Vp** are set above the stack. The moveout plot beside it
shows the accepted receiver functions in ray-parameter bins with the Ps, PpPs and PsPs
times predicted by the best (H, κ); if the solution is right, the dashed curves follow the
arrivals.

Two cautions:

- **H and Vp trade off.** The data constrain travel time, which fixes `H/Vp` better than
  either separately. The Vp used is always shown with the result.
- **A peak on the edge of the grid is not a measurement.** If H or κ sits at the edge of
  the search range, a warning says so; widen the range and run again.

**Compute bootstrap uncertainty and save the result** resamples the receiver functions to
give 95 % intervals for H and κ and stores the result with its method, `a`, weights and
Vp. The heatmap downloads as a vector PDF, and the results as CSV.

**Save all results** writes the station's accepted receiver functions (SAC and NumPy),
their metadata, the gathers, the moveout-corrected stack, the coverage plot and the H-κ
result into a folder and a ZIP; **Every station in this project** does the same for all
stations and adds a table of every stored H-κ result.

### 3.7 Tab 5 — CCP Cross-section

Common-conversion-point stacking along a profile. Each conversion is placed where it
happened (about 8 km from the station at Moho depth, not beneath it) and binned along
the profile. Choose the **Profile line** (fitted through the selected stations, or given by
start and end coordinates), the **Swath half-width**, **Bin width**, **Bin spacing**,
**Max depth** and **Min RFs per cell**. Cells that no ray illuminates remain blank rather
than reading as zero. **Lateral smoothing**, **Fill gaps up to**, the colour scale and the
stacked traces control the display, and the piercing points can be shown on the map at a
chosen depth. All stations on the profile must be deconvolved with the same settings
(tab 3, all stations).

---

## 4. The other modules

### 4.1 Data Processing

Six tabs, in the order a dataset usually needs them:

1. **SEED / MiniSEED Extractor** — demultiplex SEED, miniSEED or ZIP archives into
   per-station, per-event files, with responses.
2. **Format Converter** — miniSEED ⟷ SAC, both directions.
3. **Instrument Response & PAZ Studio** — StationXML ⟷ SAC poles-and-zeros.
4. **Signal Conditioning & Preprocessing** — detrend, taper, filter, resample.
5. **Spectrum Inspection & QC Culling** — look at spectra and remove bad traces.
6. **SAC PPK** — interactive multi-waveform phase picking.

This is the natural place to prepare data before the Receiver Function or Source
Parameters modules.

### 4.2 Earthquake Location

Locate events from picked phases, either classically (least squares), probabilistically
(NonLinLoc-style), or with automatic phase picking and ML starting locations. Uncertainty
is shown rather than summarised away.

### 4.3 Source Parameters

Brune-model source parameters — seismic moment, corner frequency, moment magnitude,
stress drop — with six tabs:

1. **Analysis** — run the workflow on loaded events.
2. **Results** — P-wave and S-wave results side by side.
3. **Iterative Bayesian (IB-SPE)** — joint iterative inversion with station attenuation
   `t*` solved rather than assumed.
4. **AI Dashboard** — quality assessment, anomaly detection, ML predictions.
5. **Logs**.
6. **About & Help** — the methodology and its assumptions.

The module's methodology section in the main `README.md` documents the constants,
conventions and known limitations; read it before quoting a stress drop.

### 4.4 Focal Mechanism

First-motion focal mechanisms for local and regional events, with the uncertainty
treated as the result rather than as a footnote. Six tabs:

1. **Data** — pull the event, stations and picks from Earthquake Location (or from SAC
   headers when the location module has not been used), and compute take-off angles and
   azimuths through the same 1-D velocity model the location used.
2. **Polarities** — read, edit and weight first motions. Each observation carries a
   quality weight built from the pick weight code, the onset type (impulsive/emergent),
   the analyst confidence and the SNR.
3. **Amplitude ratios** — optional S/P amplitude ratios, corrected for free-surface
   response, geometrical spreading and attenuation before they are compared with the
   radiation pattern. Ratios resolve the polarity ambiguity when the azimuthal coverage
   is poor.
4. **Solve** — a grid search over strike, dip and rake (uniform in cos dip, so the
   sampling is uniform on the focal sphere). The polarity likelihood is probabilistic:
   a station near a nodal plane is allowed to be wrong, and an assumed rate of genuinely
   mispicked polarities keeps a single bad reading from excluding the truth. The result
   is an ensemble of acceptable mechanisms, not one solution: the reported strike, dip
   and rake are the ensemble average, and the uncertainty is the spread of the P and T
   axes across it.
5. **Stress** — Michael's linear inversion for the deviatoric stress tensor from a set
   of mechanisms, with bootstrap confidence regions, the Vavryčuk fault-instability
   criterion for choosing the fault plane of each pair, and the A-φ regime index.
6. **Export** — QuakeML, FOCMEC and HASH input files, station tables, the ensemble, and
   a methods paragraph with the numbers filled in.

Take-off angles for head waves are flagged: the polarity is kept, but the amplitude is
not used, because ray-tube spreading is undefined where `dp/dX = 0`.

### 4.5 Moment Tensor

Full waveform moment-tensor inversion using Green's functions computed inside the
application — there is no external Green's-function database to install or maintain.
Six tabs:

1. **Data** — take the waveforms and the event from Data Processing or Earthquake
   Location, remove the response, integrate to displacement, and rotate to a north/east/down
   frame.
2. **Green's functions** — discrete-wavenumber integration (Bouchon) through the
   project's own layered velocity model, with Kennett reflection-matrix addition rules
   for the layer stack and causal (Kjartansson) attenuation. The six elementary tensors
   are computed once per depth and cached on the model fingerprint, so changing a filter
   or a window does not recompute them.
3. **Invert** — linear least squares for the full tensor, the deviatoric tensor, or a
   constrained double couple; per-station weighting, and time shifts estimated by
   cross-correlation rather than assumed to be zero.
4. **Depth** — the inversion repeated over a depth range. The variance-reduction curve
   against depth is usually a sharper depth constraint than the location itself.
5. **Uncertainty** — station jackknife and bootstrap, reported as the scatter of the
   solution on the Tape & Tape lune and as the Kagan angle between resamples and the
   preferred solution.
6. **Export** — QuakeML in the GCMT (up/south/east) frame, the station table, the
   depth curve, the synthetics, and a methods paragraph.

Both modules publish their results into the shared session state, so a mechanism solved
here is available to the other module — and to the catalogue — without re-entering
anything. `modules/mechanism/exchange.py` is the single place where that contract is
defined.

---

## 4.6 One pass from waveform to reusable SAC

### The picks go into the header with the hypocentre

The Earthquake Location **Export** tab writes the arrivals that produced the
solution into the same files as the solution itself. Press *Write the
hypocentre and picks into the SAC headers* and each trace receives:

| header | contents |
|---|---|
| `evla` `evlo` `evdp` `mag` `o` | the hypocentre |
| `dist` `gcarc` `az` `baz` | recomputed from event and station coordinates |
| `a` / `ka` | P arrival; the label carries the branch and the first motion, e.g. `PgU` |
| `t0` / `kt0` | S arrival, e.g. `Sg` |
| `user5` / `user6` | P and S pick uncertainties, seconds |
| `user7` | P first motion, +1 up / −1 down |
| `kuser0` | which picker made the reading |
| `kuser1` / `kuser2` | P and S onset, `i` or `e` |

No second picking pass is needed. This is not only a saving of effort: picking
the same waveforms twice produces two slightly different sets of arrivals, and
the file would then disagree with the hypocentre it carries.

A first motion is written **on vertical components only**. On a horizontal the
sign of the first swing is a projection that depends on the back azimuth; it is
not a P polarity, and the focal-mechanism module is right to ignore it.

Every time is seconds after the trace start, which is also the SAC reference
time (`b` = 0, `iztype` = IB), so the files read correctly in SAC itself and not
only inside this application.

Data Processing tab 6 reads and writes the same convention, so an arrival
corrected there survives a round trip with its polarity, onset and uncertainty
intact.

### Opening a project without typing its path

**Project → Open Existing Project** has three tabs:

* **Recent** — every project opened or created here, newest first, with its
  event count and last-modified date. One click opens it. The list lives in
  `~/.eqlocation_recent_projects.json`, so it survives moving or reinstalling
  the application.
* **Browse folders** — click through the filesystem. Each folder shows its
  sub-folders, with any that are projects listed first and labelled with their
  event count and date; click a folder name to go into it, **Up** to go back,
  and there are one-click jumps to your home folder, the application folder and
  the folder your last project came from. Select a project and press **Open**.
  Point it *at* a project folder and it says so and offers to open it directly.
  A path can still be typed or pasted into the Folder box to jump straight
  there.
* **Search a folder tree** — point it at a folder and it looks for projects
  inside, up to four levels deep. A project is recognised by the `project.json`
  it contains rather than by an `.eqproj` suffix, so a folder you renamed is
  still found. The scan skips hidden directories and does not descend into
  projects it has already found, so pointing it at a whole waveform archive is
  safe.

Why not a file-picker dialog like the waveform uploader? Because the uploader
returns a file's *contents*, never the path it came from, and a project is a
directory rather than a file. A browser cannot hand the server a folder it
chose; so the navigation happens on the server instead, which is what **Browse
folders** is. After the first open a path rarely has to be typed again.

### Inspecting a saved event

The **Catalogue** tab lists every event in the project; click a row (or use the
selector) to open it. Five panels: the hypocentre with its full diagnostics; the
**picks**, with each one's residual, the branch the locator decided it travelled,
its uncertainty, weight, polarity and onset — all editable; the residual table;
**every engine that was tried**, with the option to promote a different one to
preferred; and the actions, including loading the event into the working session.

Opening an event does not disturb whatever is currently being worked on. Editing
its picks and pressing *Relocate from these picks* writes the new solution back
and keeps the one it replaced as an alternative, so a relocation never destroys
the result it was meant to improve.

### Automatic phase picking in the Pick tab

The **Picker** list uses the same names as the Data Processing page. The
deep-learning pickers are listed first, followed by the classical STA/LTA
pickers. **EQTP, picks and P polarity** is selected by default, as on the Data
Processing page; without SeisBench the two-pass STA/LTA picker is selected.
Every trace of the event is picked:

* **PhaseNet, EQTransformer and GPD (deep learning)**, installed with the
  application through `requirements.txt` (SeisBench on PyTorch). They download
  their trained weights on first use, so the computer requires network access
  to the SeisBench model repository the first time.
* **EQTP, picks and P polarity (deep learning)**: EQTransformer with a P
  first-motion head, which also returns an up or down polarity with its
  probability.
* **STA/LTA with AIC, two passes (classical)**: picks without prior
  constraints, discards arrivals that no single source could have produced,
  computes a preliminary location, then re-picks S, and P at any station
  without a P pick, inside the windows that this location predicts. It requires
  a velocity model and at least three stations with coordinates; when these are
  missing it uses the single pass and reports this. **This is the same code as
  the batch driver**, so an event picked here and events picked in a batch are
  treated identically.
* **STA/LTA with AIC, single pass (classical)**: a single unconstrained pass,
  with P on the vertical, S in the combined horizontal energy and first motions
  on a causally filtered vertical. It can be used before station coordinates
  are loaded.
* **STA/LTA, built in: P only (classical)**: the original detector without
  external dependencies. It reads vertical components only and produces no S
  arrivals.

After a run the panel reports how many P, how many S and how many first
motions were found, and gives the Wadati Vp/Vs and scatter across the network —
which is the quickest way to tell whether the S readings are sound as a set.
Arrivals the screens flagged are switched **off** in the pick table rather than
deleted, so you can see what was rejected and why.

If the Pick tab has no waveforms but the project has saved events, it now
offers to load one directly, rather than sending you to the Data tab.

### Comparing engines at once

**Locate → Compare 4 engines** runs EDT and Huber over both the exact 1-D and the
TauP back-end and tabulates the result. Two points should be noted:

* **A lower rms does not mean a better solution when the likelihood differs.**
  A least-squares run minimises the sum of squared residuals from which rms is
  computed, so it usually reports a lower rms than EDT on the same picks. When
  EDT and least squares disagree on depth far beyond their errors, EDT is
  pre-selected and the reason is shown.
* **The spread across the runs is the more realistic error estimate.** When
  it exceeds the ERH reported by any single run, the formal error underestimates
  the uncertainty and the spread should be reported.

### Locating a whole year at once

`tools/locate_year.py` does the above for a directory of event files:

```
python tools/locate_year.py --waveform-dir Waveform/2010 \
    --project Waveform/Projects/2010_events.eqproj \
    --sac-out Waveform/2010/SAC --model arabian_shield --resume
```

It picks P and S, screens them against their own Wadati line, discards arrivals
that no single source could have produced, locates the event four ways, adopts
one, computes magnitudes, saves the event and writes a folder of SAC files.
`--resume` continues an interrupted run; `--max-seconds` stops cleanly between
events.

`--model` takes any key of the reference registry. For Saudi Arabia the published
regional models are `arabian_shield_rodgers1999` (36 km crust) and
`arabian_platform_rodgers1999` (40 km), from Rodgers et al. (1999), and
`gulf_of_aqaba_alamri` (28 km), from Al-Amri, Rodgers and Al-Khalifah (2008).
`arabian_shield` is an uncited model kept only so that earlier catalogues can be
reproduced.

**A solution it does not trust is not written into the waveform headers.** An
rms above 1 s, fewer than six phases, no S phase, or engines disagreeing by more
than 15 km, and the event is saved in the project with all its diagnostics while
the SAC files receive the picks and first motions only, with the event headers
actively cleared. Everything downstream reads the hypocentre out of the header
and has no way to know how good it was, so a bad one stamped into a file is not
a caveat but a trap. Those events are listed at the end of the run; open them in
the Catalogue tab, correct the picks, and relocate.

## 5. Troubleshooting

| What you see | What it means | What to do |
|---|---|---|
| "No StationXML in this project, so response removal will fail" | Response removal needs StationXML | Click **Turn response removal off** (synthetic or pre-corrected data), or upload or download the StationXML |
| A record without back-azimuth in the upload table | No catalogue event was matched to it | Read the note in its row; try another catalogue or an event file, or type the values in |
| Every record rejected, reason `SNR_LOW` | The records are noisy, or the arrival is not where the model predicts | Check the window in tab 2; confirm the origin times are right |
| "H … sits at the edge of the search range; widen it" (H-κ) | The grid is too narrow; the peak is an artefact of the bounds | Widen the H and κ ranges and search again |
| No receiver functions in tab 3 or 4 that should be there | The method or `a` in the sidebar differ from those used | Set the sidebar to the values used, or run the deconvolution again |
| A ray parameter near 6 instead of 0.06 | s/deg was entered where s/km is expected | Divide by 111.19 |
| "No records for this station" | The sidebar shows another station of the project | Choose the station in the sidebar **Station** box |

---

## 6. Practical advice

- **Keep one project per study area or deployment.** It is a folder; copy it, back it up,
  archive it with the paper.
- **Check the table before you ingest.** The upload table shows the event matched to
  every record and why a record has none; correcting it there is cheaper than after a
  run.
- **Review the rejections.** Every decision, automatic or by hand, is logged with its
  reason, which is what makes a selection defensible to a reviewer.
- **Trust the warnings.** Border energy on an H-κ grid, an under-illuminated CCP volume,
  a multitaper NW too high for the multiples — each is a specific, known way to get a
  confident wrong answer.
- **Keep the configuration with the figures.** Every saved H-κ result stores its
  method, `a`, weights and Vp, and `project.yaml` holds the settings of the project.

---

## 7. Where to read more

- `docs/FOCAL_MECHANISM.md` — focal-mechanism methods: conventions, the probabilistic
  polarity likelihood, the amplitude-ratio corrections, the stress inversion, and the
  validation tables.
- `docs/MOMENT_TENSOR.md` — moment-tensor methods: the Green's-function engine, its
  staged validation against exact whole-space solutions, the inversion, and the
  decomposition and uncertainty measures.
- `docs/EARTHQUAKE_LOCATION.md` — location engines, uncertainty and the event store.
- `modules/receiver_function/README.md` — receiver-function architecture, data contracts, and the
  reasoning behind every non-obvious methodological choice, with references.
- `README.md` — source-parameter methodology, constants, and known limitations.
- Each panel carries its own explanation; the ⓘ tooltips on individual controls say what
  the parameter does and when to change it.
