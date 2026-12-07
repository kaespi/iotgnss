# NumPy GPS vector receiver

GPS L1 C/A receiver implemented with NumPy. A short snapshot acquisition is
used only to obtain the initial position and clock fix; subsequent samples are
processed by a vector tracking receiver that predicts every channel from one
shared navigation state.

The implementation is organized by responsibility:

- `vector_receiver.acquisition`: packed FFT acquisition
- `vector_receiver.settings`: validated, immutable receiver and tracking configuration
- `vector_receiver.initialization`: snapshot-derived coarse PVT solution
- `vector_receiver.correlation`: channel code/Doppler measurements
- `vector_receiver.prediction`: satellite and bit-edge prediction
- `vector_receiver.kalman`: vector navigation state estimation
- `vector_receiver.tracking`: streaming multi-channel orchestration
- `vector_receiver.output` and `vector_receiver.plotting`: result exports

Python callers can group related options in `ReceiverSettings`,
`CorrelationSettings`, `TrackingSettings`, and `BitTrackingSettings`.
`VectorReceiver` stores a `ReceiverSettings` instance and the orchestration
functions accept their focused tracking settings through a `settings=`
argument. Existing individual options remain available for compatibility.

## Formatting

Python files are formatted with Black using the repository-level 120-column
configuration. The recommended VS Code extensions and workspace settings
enable format-on-save automatically. To format from the command line, run:

```powershell
python\.venv\Scripts\python.exe -m black python
```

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
  --doppler-preintegration-duration 0.0001 `
  --tracking-output python\tracking_solutions.csv `
  --tracking-geojson python\tracking_trajectory.geojson `
  --plot-tracking python\tracking_plots
```

Each tracking HTML includes the PRN's C/N0 history over GPS time beneath the
animated correlation surface.

The coherent interval can be extended to an integer number of 20 ms
navigation bits. Run `bit_receiver` first, then point the vector receiver at
its output directory:

```powershell
python\.venv\Scripts\python.exe python\run_receiver.py `
  --samples data\sxnsr_20120126-134628_Band0.stream `
  --duration 0.02 `
  --tracking-duration 100 `
  --update-interval 0.1 `
  --correlation-interval 0.1 `
  --navigation-bits python\navigation_bits `
  --tracking-output python\tracking_solutions.csv
```

`--correlation-interval` accepts values such as `0.02`, `0.04`, or `0.10`
and rejects intervals that are not exact integer multiples of the GPS 20 ms
bit period. Long correlation requires `--navigation-bits`; Python callers use
`correlation_interval` and `navigation_bits_directory` on
`VectorReceiver.track` or `track_vector`, or place the values in
`CorrelationSettings` and `TrackingSettings`. The navigation update interval
must be greater than or equal to the correlation interval.

Snapshot acquisition still determines the initial PVT from the acquired
satellites. The receiver also retains the ephemerides for every satellite in
the RINEX navigation file and, at each navigation epoch, predicts and
correlates every satellite at or above the elevation mask. The mask defaults
to 5 degrees and is configured in Python with
`TrackingSettings(elevation_mask_degrees=...)`; it is intentionally not a
command-line option. Satellites crossing the mask enter or leave the channel
set as their predicted elevation changes.

At each navigation epoch, each visible PRN independently uses the configured
interval starting on the predicted navigation-bit/code edge at or preceding
the requested solution time. All code/noise taps correlate that same sample
interval; each tap moves the spreading-code replica instead of shifting the
sample window. For intervals longer than one bit, the receiver loads the
pre-detected 0/1 sequence from the matching
`prn_XX_navigation_bits.txt` file and wipes it before the code and Doppler
correlations. A tracked PRN is excluded only from the affected navigation
epoch when a required bit is `X`, absent from the file, or its PRN file is not
present. No correlation or measurement is produced for that PRN in that epoch;
it is reconsidered normally in the next epoch.

The measured code phase is projected from the aligned interval start, with
Doppler- and LOS-acceleration-adjusted code rate, to the requested navigation
sample time before the EKF update. Predicted signal TOW is mapped to sample
time by subtracting the TOW at sample zero. Each tracked PRN uses 21
sample-spaced code taps. The residual Doppler search is bounded by +/-50 Hz,
with bin spacing `0.2 / correlation_interval` in Hz; a 20 ms interval therefore
uses 11 bins and 1 s uses 501 bins. Both discriminators use five-point
quadratic interpolation and a receiver-code rate adjusted by the
Doppler-to-carrier ratio. The code and carrier phases also include their
predicted second derivatives, derived from the satellite prediction's
frequency-independent LOS acceleration.

Tracking uses complex64 sample-domain buffers while retaining float64 time
and phase calculations. The Doppler search despreads the prompt signal once
and advances across its uniformly spaced bins with a complex mixer recurrence,
reset at each window. Code replicas are converted once per window and shared
as views by all code/noise taps.

The Doppler search pre-integrates the prompt-despread signal after removing
the predicted carrier frequency and Doppler rate. By default, each block spans
0.1 ms (2048 samples at 20.48 MHz), reducing a 20 ms Doppler search to about
200 complex samples. A single NumPy reduction sums the blocks without padding;
any short final block is retained at its own sample-time midpoint. Code/noise
taps still use every original sample, independent of the Doppler grid density.

`--doppler-preintegration-duration` sets the block duration in seconds, rounded
to the nearest whole sample (at least one). Use `--no-preintegration` to
disable it from the command line, or set the duration to `0`. If both CLI
options are provided, `--no-preintegration` takes precedence. Python callers
can pass a duration of `0` as `doppler_preintegration_duration` to
`VectorReceiver.track`, `track_vector`, or `correlate_tracking_window`.
Durations must be finite, non-negative and below 10 ms, including after
rounding, to keep the +/-50 Hz residual search below the reduced-rate Nyquist
limit. A correlation window must contain at least two blocks.

Block-midpoint mixing approximates the full-rate residual-frequency rotation.
Larger blocks increase attenuation and may change Doppler estimates, C/N0 or
detection decisions; at 0.1 ms, the ideal coherent amplitude loss at a 100 Hz
residual is approximately 0.0014 dB.

The vector navigation EKF estimates ECEF position, ECEF velocity, receiver
clock bias and receiver clock drift at 10 Hz by default. Its measurement
covariances are scaled by the measured carrier-to-noise density, so stronger
satellites carry more weight while weak but detectable newly visible
satellites remain useful. A failed PRN correlation is omitted from that epoch
while its state continues to be predicted. `--update-interval` changes the
navigation rate.

`--tracking-output` writes every state update as CSV. `--tracking-geojson`
writes the trajectory and all epochs as a WGS84 GeoJSON FeatureCollection,
suitable for OpenStreetMap/Leaflet and other GIS tools. `--plot-tracking`
writes one self-contained HTML file per satellite tracked above the mask with
a time slider, forward/backward scrubbing and animated playback of the
absolute Doppler/code-tap surface. Each satellite uses the same z limits
and color range for all epochs.

## Standalone navigation-bit extraction

The snapshot and vector receivers do not perform navigation-bit decoding.
The separate `bit_receiver` application performs independent, single-signal
tracking for each satellite acquired by the initial snapshot. Run it from the
repository root:

```powershell
python\.venv\Scripts\python.exe python\run_bit_receiver.py `
  --samples data\long-recording.stream `
  --duration 60 `
  --output python\navigation_bits `
  --plots python\navigation_bit_plots
```

`--duration` selects the number of seconds processed after the snapshot
starting point. Acquisition uses 20 ms by default; `--acquisition-duration`
changes that only when needed. Each channel has its own code/Doppler
corrections, a second-order Costas PLL for carrier phase/frequency, and a
second-order DLL for code phase/rate. Satellite prediction is feed-forward
aiding used once to initialize each channel; it is not called during the
tracking loop. The Doppler grid assists pull-in, while the PLL and DLL carry
persistent NCO state and predicted code timing between 20 ms bits. The prompt
I/Q plot therefore shows the actual NCO-corrected correlator values. No vector
navigation state or vector tracking loop is shared with this application.
Bit decisions are differential: each valid prompt is multiplied by the
conjugate prompt from the previous 20 ms interval. A positive real component
means no transition and a negative real component means a transition. Only the
first bit in a contiguous run uses the absolute prompt polarity; the remaining
bits therefore tolerate residual carrier phase error as long as it changes
slowly from one interval to the next.

The output directory contains one `prn_XX_navigation_bits.txt` file per
acquired satellite. Every line starts with the integer GPS TOW second and a
space, followed by exactly 50 transmitted GPS L1 C/A navigation bits with no
spaces:

```text
391558 10001011100010111000101110001011100010111000101110
```

The text files are the complete source of navigation-data wipe-off. Each row
is keyed by its integer signal TOW second and retains the received character
sequence. `vector_receiver` selects a sequence by signal TOW directly. It
converts the TOW to a temporary in-row index only at the point where a
character is read. No TOW or bit-count metadata is stored separately, and no
offset is applied to the transmitted bit values. The row length defines its
bit period, so reading the data is not coupled to an assumed 20 ms period.

Partial seconds and measurements that are not reliable enough are padded with
`X`. Automatic polarity detection uses the GPS `10001011` subframe preamble.
Complete 30-bit words are checked with the legacy GPS parity equations;
parity failures are reported in the diagnostics but do not suppress bits.
Only observations whose `bit_valid` flag is true are exported; `--polarity normal` or
`--polarity inverted` can be used only when the stream polarity is already
known. Automatic mode normally needs at least one complete preamble and should
therefore be run over recordings long enough to contain a subframe boundary.
If no preamble is available, auto mode still exports the internally consistent
relative sequence. It may be globally inverted by 180 degrees, which does not
change coherent integration after navigation-bit wipe-off but means the text
is not guaranteed to be in the canonical transmitted polarity.
Signal TOW is initialized from the snapshot solution and propagated
continuously in exact 20 ms increments. A 1 ms C/A snapshot does not identify
the navigation-bit/subframe phase, so the first detected preamble resolves that
initial 20 ms ambiguity once. The PLL/DLL never alter or correct TOW, and no
per-epoch timing adjustment is applied.

For every satellite, the plot directory receives an interactive HTML file
showing decision-aligned prompt I/Q, prompt and far-code-tap noise
magnitudes, and rejected bits. The plot title reports detected carrier
polarity and the number of passing parity words. `--minimum-cn0` controls the
per-bit C/N0 acceptance threshold; the default is 20 dB-Hz.
`--minimum-phase-confidence` controls the minimum `abs(I) / magnitude` for an
absolute or differential decision and defaults to 0.2. This is intentionally
lower than a phase-lock test because differential detection needs only a
stable sign between adjacent prompts. The CLI reports relative versus resolved
polarity and the number of bits rejected by C/N0 or phase confidence
separately. With a short recording, padding to 50 symbols per TOW second can
still account for most `X` values.

The bundled flight recording is only about 0.107 seconds long, so it can test
the extraction pipeline but is too short for preamble or parity validation.
Use a longer recording for useful navigation-bit files.

## Test

```powershell
python\.venv\Scripts\python.exe -m pytest python\tests -q
```
