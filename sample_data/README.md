# Example data

Open data sets for trying every module without downloading anything. Each
module has an **Example data** box or option that loads them in one click.
The results can be compared with the reference values stored in each
folder's `reference.json`.

## `ridgecrest_2019_38472279/`

Ridgecrest aftershock, 2019-07-07 05:38:15 UTC, M~W~ 4.52, depth 10.5 km
(SCSN), recorded by 32 broadband (HH) stations of the Southern California
Seismic Network (networks CI and NN) at 6–111 km.

| Path | Contents | Used by |
|---|---|---|
| `raw_mseed/` | Raw miniSEED in counts, 240 s, 100 Hz | Data Processing |
| `sac_picked/` | The same records as SAC, with the hypocentre, station coordinates, the SCEDC analyst P and S picks (`a`, `t0`), their uncertainties (`user5`, `user6`), and P first motions on the vertical (`ka` = PU/PD, `user7` = ±1) | Earthquake Location, Source Parameters, Moment Tensor, Focal Mechanism |
| `stations.xml` | StationXML with the full instrument responses | all of the above |
| `analyst_picks.csv` | The picks as a table | reference |
| `reference.json` | SCSN catalogue origin, SCSN moment tensor, HASH mechanism, and the results this application gives | reference |

Reference answers:
- SCSN moment tensor: 230/81/−46, M~W~ 4.53, depth 11 km, VR 86 %.
- HASH first-motion mechanism: 327/42/−168 (quality A).
- Earthquake Location with the default locator and the 46 analyst picks:
  35.7696 N, 117.5827 W, depth 10.9 km, 0.7 km from the SCSN epicentre.
- This application, with the settings the example loads (southern-California
  model, response removed to velocity, deviatoric, 0.05–0.12 Hz, depth 11 km,
  all 32 stations): moment tensor M~W~ 4.54, 326/41/−175 and 233/87/−49,
  VR 83 %, DC 92 %, 7.2° (Kagan) from SCSN; first-motion mechanism from 29
  polarities 224/77/−25 and 320/65/−166, quality A, 24.7° from HASH.

## `receiver_function_XI_RAYN/`

Station RAYN (Ar Rayn, 23.522 N, 45.501 E) of the 1995–1997 broadband
deployment on the Arabian Shield (network XI): 275 teleseismic P records at
31–90°, M ≥ 5.0, from P − 60 s to P + 150 s, raw counts at 40 Hz.

| Path | Contents |
|---|---|
| `bundle/` | miniSEED files and the `traces.json` manifest (event, back-azimuth, ray parameter), in the import format of the Receiver Function module |
| `stations_XI_RAYN.xml` | StationXML with the instrument response |
| `reference.json` | Settings and the H–κ result |

Reference answer: H = 38.7 km (68 %: 38.3–39.3), V~P~/V~S~ = 1.764 (1.750–1.775)
from 106 accepted receiver functions. Settings: iterative deconvolution,
Gaussian a = 2.5, ZRT, 20 Hz, −10 to 120 s, 0.05–2 Hz, minimum SNR 4, crustal
V~P~ 6.3 km/s. Park and Levin (2000) report a Moho near 40 km beneath Ar Rayn.

## `sac/`

Raw short-period SAC records (network IS) without headers for an event, for
trying the format converter and the SAC header tools in Data Processing.

## Data sources and citation

Please cite the data when results from these examples are published:

- California Institute of Technology and United States Geological Survey
  Pasadena (1926). Southern California Seismic Network. International
  Federation of Digital Seismograph Networks. doi:10.7914/SN/CI.
- SCEDC (2013). Southern California Earthquake Data Center. Caltech. Dataset.
  doi:10.7909/C3WD3xH1.
- IRIS/PASSCAL (1995). Broadband Seismic Characterization of the Arabian
  Shield, network XI (1995–1997). International Federation of Digital
  Seismograph Networks. doi:10.7914/SN/XI_1995.
- Park, J. and Levin, V. (2000). Multi-taper coherence receiver functions and
  P-wave scattering within the crust and lithosphere: the view from Arabia.
  *Proceedings of the 22nd Seismic Research Review: Planning for Verification
  of and Compliance with the Comprehensive Nuclear-Test-Ban Treaty*.

The Ridgecrest event is one of the 55 events of the Community Stress Drop
Validation Study (Abercrombie et al., 2025, *BSSA* 115(3), 734–759).
