# FMSAC Web — original distribution

This folder holds FMSAC Web, a web application for focal mechanism analysis by
A. K. Attia, as published at
<https://github.com/ali-kamel-attia/Web-Application-for-Focal-Mechanism-Analysis>.

`index.html` is the author's file, unchanged. The copy served by the Focal
Mechanism page is `../component/index.html`, which differs only by two added
lines that load `bridge.js` and `takeoff_fix.js` (see `modules/focmec/fmsac.py`).
`Korea2007.zip`, `korea2007_stations.csv`, `quake.csv` and `vmodel.dat` are the
example data distributed with the original application.

FMSAC Web is part of this application and is covered by the application's MIT
Licence (`LICENSE` in the application folder).

## Purpose

FMSAC Web determines focal mechanism solutions for local earthquakes recorded
by a regional seismographic network, from P-wave first motions.

## Functions

1. **Data input**
   - SAC waveform files, little- or big-endian; several files of one station
     are merged.
   - A layered velocity model.
   - Event coordinates, entered or read from the SAC headers (`EVLA`, `EVLO`,
     `EVDP`).
2. **Station parameters**
   - Epicentral distance, azimuth and back azimuth.
   - Take-off angles by ray tracing through the velocity model (Jansky's
     method), with a geometric estimate where the ray tracing fails.
3. **Polarity picking**
   - An interactive waveform viewer for manual P arrival and polarity picks,
     with high-pass and low-pass filters.
   - Automatic polarity suggestions and bulk automatic picking.
4. **Focal mechanism solution**
   - A grid search over strike, dip and rake, each candidate scored by the
     agreement between predicted and observed polarities, followed by local
     refinement about the best solution.
   - Manual definition of the nodal planes by picking points on the stereonet:
     two points for the first plane and one for the second.
5. **Display**
   - A lower-hemisphere equal-area stereonet with the station polarities
     (compressions in red, dilatations in blue), the P and T axes and the
     beach ball. The beach ball is drawn from the sign of the radiation
     pattern evaluated on a grid.
6. **Output**
   - The solution and the station table, and the stereonet as a PNG image.

## Implementation

The application is a single self-contained HTML file with embedded CSS and
JavaScript (more than 1,500 lines), drawn with the Canvas API. It comprises
utility functions for numerical operations, file reading and coordinate
conversion; a velocity-model parser and interpolator; the take-off angle
calculation; a binary SAC reader; the station and event data model; the
focal-mechanism solver (`FocalMechanismSolver`); the stereonet and beach-ball
rendering; the polarity-picker dialog; and the event handlers of the page.

## Workflow

1. Load the velocity model and the SAC files.
2. Set the earthquake location.
3. Pick the P-wave polarities, manually or automatically.
4. Compute the take-off angles and station parameters.
5. Solve for the focal mechanism, automatically or manually.
6. Inspect the solution on the stereonet and beach ball.
7. Export the solution.
