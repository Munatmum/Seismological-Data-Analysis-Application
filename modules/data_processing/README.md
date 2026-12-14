# Data Processing Module

Preparation of waveform data for every other module: retrieval from FDSN data
centres, reading of SEED, miniSEED and SAC archives, instrument-response
removal, signal conditioning, SAC header management and phase picking. The
module is reached through the **Data Processing** page
(`pages/6_🔍_Data_Processing.py`).

---

## 1. Page

| Tab | Contents |
|---|---|
| 🌐 Download Data (FDSN) | event search in a public catalogue, station search around the event, waveform preview, download of waveforms and StationXML |
| 📂 Load Waveforms & StationXML | waveforms and station metadata for the whole page, from files, folders or ZIP archives |
| 🗂️ SEED / MiniSEED Extractor (rdseed) | container inspection, waveform demultiplexing, extraction of responses and metadata |
| 🔄 Format Converter & SAC Header Studio | conversion between miniSEED, SAC, GSE2 and ASCII; inspection and enrichment of SAC headers |
| 📡 Instrument Response & PAZ Studio | StationXML, RESP and SAC_PZs handling; response removal |
| ⚙️ Signal Conditioning & Preprocessing | detrending, tapering, filtering, resampling, rotation, integration and differentiation |
| 🔬 Spectrum Inspection & QC Culling | amplitude spectra and power spectral densities; rejection of unusable traces |
| 🎯 SAC PPK (Phase Picker Studio) | interactive picking and SAC pick headers (`a`, `ka`, `t0`–`t9`, `kt0`–`kt9`, `f`) |

---

## 2. Files

```
modules/data_processing/
├── fdsn_fetch.py      FDSN event, station and waveform services; source selection
├── fetch_ui.py        the Download Data (FDSN) tab
├── load_tab.py        the Load Waveforms & StationXML tab
├── loader.py          readers for miniSEED, SAC, full SEED, StationXML, RESP, ZIP and folders
├── extractor.py       SEED container inspection and extraction of waveforms and responses
├── converter.py       format conversion with standard SAC headers
├── metadata.py        StationXML, RESP, SAC_PZs and tabular metadata
├── preprocessing.py   filtering, detrending, tapering, response removal, rotation, spectra
├── sac_header.py      SAC header inspection, geodetic quantities, header enrichment
└── sac_ppk.py         pick management, SAC pick headers, automatic picking
```

The page itself is `pages/6_🔍_Data_Processing.py`.

---

## 3. Inputs and outputs

- **Reads:** full SEED, miniSEED, SAC, GSE2 and ASCII waveforms; StationXML,
  RESP and SAC_PZs metadata; FDSN event, station and dataselect services.
- **Writes:** miniSEED and SAC files, with event, station, distance and pick
  headers; StationXML, RESP and SAC_PZs files; tables of headers and picks.
- **Passes on:** the processed stream and its inventory stay in the session,
  so the Earthquake Location, Source Parameters, Moment Tensor and Focal
  Mechanism pages can use them without a second upload.

---

## 4. Method

- **Data retrieval.** Events come from the USGS, EMSC, ISC or GFZ catalogues.
  Stations and waveforms come from a single data centre, a routing service, or
  a group of centres queried in turn. Regional archives (SCEDC, NCEDC, EIDA) are
  queried before the IRIS federator, which omits many regional stations.
- **Response removal.** ObsPy `remove_response` with a water level of 60 and
  a cosine pre-filter, deconvolved to displacement, velocity or acceleration.
- **Signal conditioning.** Butterworth filters (zero-phase by default),
  Hann tapering, resampling, rotation to radial and transverse, and
  integration or differentiation in the frequency domain.
- **SAC headers.** Epicentral distance, azimuth, back azimuth and great-circle
  distance are recomputed from the event and station coordinates. Picks are
  written with their phase label, onset quality, first motion and uncertainty,
  in the convention the Earthquake Location module also writes.
- **Automatic picking.** The PPK studio uses the Earthquake Location picker
  (causal band-pass, STA/LTA and AIC onsets, Wadati screening) or the
  deep-learning pickers of `modules/ml`.

---

## 5. Scripted use

```python
from modules.data_processing.loader import load_waveform, load_inventory
from modules.data_processing.preprocessing import remove_response, preprocess_stream

st = load_waveform("event.mseed")
inv = load_inventory("stations.xml")
st = remove_response(st, inv, output="VEL", pre_filt=(0.05, 0.1, 20.0, 25.0))
st = preprocess_stream(st, filter_type="bandpass", freq_min=1.0, freq_max=10.0)
```

---

## 6. Tests

```bash
python -m pytest tests/data_processing -q
```

| File | What it checks |
|---|---|
| `test_data_processing.py` | archive inspection, PPK picks, SAC headers, spectrum QC and pick export |
| `test_fdsn_fetch.py` | event, station and waveform requests, with the network replaced by fakes |
| `test_fetch_ui.py` | the Download Data (FDSN) tab driven headlessly |
| `test_sac_header.py` | header inspection, geodetic quantities and enrichment |
| `test_seed_extractor.py` | station metadata, RESP and SAC poles and zeros extracted from full or dataless SEED |

---

## 7. Known limitations

- Response removal needs station metadata (StationXML, RESP or SAC_PZs);
  records without it can be filtered and picked but not converted to ground
  motion.
- The FDSN event service of IRIS (EarthScope) is not offered, because it was
  retired on 1 June 2026; USGS and ISC provide the same catalogues.

---

## 8. Further documentation

- `docs/USER_GUIDE.md`, section 4.1 (Data Processing) and section 4.6 (SAC
  headers shared with Earthquake Location).
