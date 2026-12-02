# NumPy GPS vector receiver

GPS L1 C/A receiver implemented with NumPy. A short snapshot acquisition is
used only to obtain the initial position and clock fix; subsequent samples are
processed by a vector tracking receiver that predicts every channel from one
shared navigation state.

The implementation is organized by responsibility:

- `vector_receiver.acquisition`: packed FFT acquisition
- `vector_receiver.initialization`: snapshot-derived coarse PVT solution
- `vector_receiver.correlation`: channel code/Doppler measurements
- `vector_receiver.prediction`: satellite and bit-edge prediction
- `vector_receiver.kalman`: vector navigation state estimation
- `vector_receiver.tracking`: streaming multi-channel orchestration
- `vector_receiver.output` and `vector_receiver.plotting`: result exports

## Run

From the repository root:

```powershell
python\.venv\Scripts\python.exe python\run_receiver.py
```

The defaults use the supplied flight recording, broadcast ephemerides and
reference ECEF position for the initial snapshot fix. Use `--initial-ecef`
with `x,y,z` meters when processing another recording. Use `--offset` to
start reading the samples file at a given number of seconds (default `0`).

The command-line program is a thin entry point to `VectorReceiver` and the
functions exposed by the `vector_receiver` package. The former
`snapshot_receiver` import path remains as a compatibility shim for older
callers.

Save a self-contained interactive three-dimensional
frequency/code-phase/correlation surface for all 32 GPS PRNs, including
satellites that were not acquired:

```powershell
python\.venv\Scripts\python.exe python\run_receiver.py `
  --plot-acquisition python\acquisition_plots
```

The HTML files can be rotated, zoomed, and inspected directly in a browser.

## Continuous vector tracking

After the initial snapshot/PVT fix, the receiver continues with a 20 ms
coherent vector-tracking correlator:

```powershell
python\.venv\Scripts\python.exe python\run_receiver.py `
  --samples data\sxnsr_20120126-134628_Band0.stream `
  --duration 0.02 `
  --tracking-duration 100 `
  --update-interval 0.1 `
  --tracking-output python\tracking_solutions.csv `
  --tracking-geojson python\tracking_trajectory.geojson `
  --plot-tracking python\tracking_plots
```

At each navigation epoch, each PRN independently uses the 20 ms interval
which starts on the predicted navigation-bit/code edge at or preceding the
requested solution time. All code/noise taps correlate that same sample
interval; each tap moves the spreading-code replica instead of shifting the
sample window, so no tap deliberately spans a bit transition.
The measured code phase is referred to the centre of that aligned interval
and projected, with Doppler- and LOS-acceleration-adjusted code rate, to the
requested navigation sample time before the EKF update. Predicted signal TOW
is mapped to sample time by subtracting the TOW at sample zero. Each tracked PRN uses 21
sample-spaced code taps and frequency bins around the EKF prediction. Both
discriminators use five-point quadratic interpolation and a receiver-code
rate adjusted by the Doppler-to-carrier ratio. The code and carrier phases
also include their predicted second derivatives, derived from the satellite
prediction's frequency-independent LOS acceleration.

Tracking uses complex64 sample-domain buffers while retaining float64 time
and phase calculations. The Doppler search despreads the prompt signal once
and advances across its uniformly spaced bins with a complex mixer recurrence,
reset at each window. Code replicas are converted once per window and shared
as views by all code/noise taps.

The vector navigation EKF estimates ECEF position, ECEF velocity, receiver
clock bias and receiver clock drift at 10 Hz by default. A failed PRN
correlation is omitted from that epoch while its state continues to be
predicted. `--update-interval` changes the navigation rate.

`--tracking-output` writes every state update as CSV. `--tracking-geojson`
writes the trajectory and all epochs as a WGS84 GeoJSON FeatureCollection,
suitable for OpenStreetMap/Leaflet and other GIS tools. `--plot-tracking`
writes one self-contained HTML file per initially acquired satellite with
a time slider, forward/backward scrubbing and animated playback of the
absolute Doppler/code-tap surface. Each satellite uses the same z limits
and color range for all epochs.

## Test

```powershell
python\.venv\Scripts\python.exe -m pytest python\tests -q
```
