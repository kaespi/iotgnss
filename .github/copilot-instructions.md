# Copilot instructions: Python receiver

These instructions concern only the Python implementation. Paths below are
relative to the repository root unless a command changes directory. Consult
`python\README.md` for usage, but check the current code when it disagrees
with the documentation.

## Purpose and structure

- This is a GPS L1 C/A receiver for fast experimentation in Python and NumPy.
  Snapshot acquisition supplies the initial fix; subsequent tracking is
  vector tracking, with all satellites predicted from one shared EKF state,
  not independent scalar tracking loops. Prefer measured Python improvements
  over a rewrite unless requested.
- `python\run_receiver.py` calls `vector_receiver.cli.main`; the public facade
  is `vector_receiver.receiver.VectorReceiver`. Its `initialize` and `track`
  methods call `initialization.initialize_snapshot` and `tracking.track_vector`.
- `acquisition.py` performs packed, batched FFT acquisition across GPS PRNs;
  `codes.py` generates the C/A codes. `initialization.py` computes the initial
  coarse PVT, using `navigation.py` for RINEX 2 ephemerides, satellite
  positions, geometry and atmospheric models.
- `prediction.py` predicts satellite observables and bit-aligned windows;
  `correlation.py` measures code phase and Doppler; `kalman.py` propagates
  and updates the navigation state; `tracking.py` coordinates the stream.
  Shared result types are in `models.py`; exports and plots are in `output.py`
  and `plotting.py`.
- `python\snapshot_receiver` is a compatibility shim for the old import path.
  Preserve it when changing public APIs. For tracking options, keep the CLI,
  `VectorReceiver.track`, `track_vector` and the correlator in sync.
- `io.py` reads real IfEN SX-NSR samples packed four per byte, including
  offsets that are not byte-aligned. Tracking reads the required range per
  epoch, not the entire recording.

## Running and testing

Dependencies are in `python\requirements.txt`; there is no package build
configuration. Example PowerShell commands from the repository root:

```powershell
# Only when creating the environment:
python -m venv python\.venv
python\.venv\Scripts\python.exe -m pip install -r python\requirements.txt

python\.venv\Scripts\python.exe python\run_receiver.py --help
# One tracking epoch using the short supplied flight recording:
python\.venv\Scripts\python.exe python\run_receiver.py --duration 0.02 --tracking-duration 0.05 --update-interval 0.05

# Run tests from python\ so vector_receiver is importable without PYTHONPATH:
Set-Location python
.\.venv\Scripts\python.exe -m pytest tests -q
# Focused example:
.\.venv\Scripts\python.exe -m pytest tests\test_receiver.py -q -k tracking
```

The CLI defaults to snapshot-only (`--tracking-duration 0`); pass a positive
tracking duration to run the vector loop. `--duration` controls the initial
acquisition snapshot. The defaults use a 20.48 MHz sample rate and
5,499,998.47412109 Hz intermediate frequency. For other recordings, set the
sample and navigation files, time, initial ECEF position, sampling parameters
and offset as appropriate. The bundled
`matlab\snapshotReceiver\testdata\sxnsr_test_data_flight.stream` is only
about 0.107 s at the default 20.48 MHz sample rate; use a longer recording for
multi-second tests or benchmarks. Tests also use the accompanying RINEX file
and `src\codes\gps_l1_ca_codes.txt`.

## Tracking invariants

- The float64 EKF state is ECEF position and velocity followed by receiver
  clock bias in meters and drift in meters per second. The default navigation
  update interval is 0.1 s. Invalid satellite measurements are excluded
  from the update; the state is still propagated.
- For each PRN, predict the navigation-bit edge and correlate the approximately
  20 ms window beginning at that edge. All code and noise taps use the same
  samples and shift the code replica, not the sample window. Measurements at
  the window center are projected to the navigation epoch before the EKF
  update. Preserve the mapping
  `sample_tow_origin = initial.tow - initial_sample_time`, including for
  nonzero recording offsets.
- Predicted Doppler is `-GPS_L1_FREQUENCY / SPEED_OF_LIGHT * range_rate`;
  Doppler rate uses the same factor times range acceleration. Include the
  predicted rate in carrier and code phase and in measurement projection.
  `prediction.py` estimates range acceleration from a centered difference
  of predicted range rates.
- `constants.py` defines the current grid: 21 code taps at sample offsets
  -10 through 10, eight noise taps, and 21 residual Doppler bins from -50 to
  +50 Hz in 5 Hz steps. Peak interpolation uses up to five points. A peak at
  a grid edge can still be marked valid; do not assume an out-of-range
  Doppler is automatically rejected.
- Sample-domain tracking buffers use complex64 and correlation magnitudes use
  float32, while tracking time, phase and EKF calculations use float64.
  Preserve precision where it matters for sample indexing, long TOW values
  and carrier phase; evaluate any precision reduction against measurements
  and navigation results.

## Doppler pre-integration and performance

- The hot path is per-satellite correlation at high sample rates. Tracking
  uses a `ThreadPoolExecutor` with at most eight satellite workers. Profile
  end-to-end before optimizing, including thread and allocation costs.
  Correlation surfaces are retained only when requested, such as for plots;
  retaining them changes memory and output costs.
- The correlator wipes off predicted carrier frequency and Doppler rate,
  computes full-rate code/noise taps, despreads the prompt signal once, and
  then searches residual Doppler. It advances uniformly spaced Doppler mixers
  by complex recurrence rather than creating a full-rate mixer for every bin.
- Optional Doppler pre-integration defaults to 0.0001 s: 2,048 samples per
  block at 20.48 MHz, or about 200 blocks per 20 ms window. A single
  `np.add.reduceat` accumulates complex64 blocks; retain a short final block
  and use each block's sample-time midpoint for residual-frequency mixing.
  Do not pre-integrate the full-rate code/noise tap search.
- Set `--doppler-preintegration-duration` in seconds, or use
  `--no-preintegration` to override it. Python callers can set
  `doppler_preintegration_duration=0` on `VectorReceiver.track`,
  `track_vector` or `correlate_tracking_window`. Duration is rounded to
  whole samples, with a minimum block size of one; a correlation window must
  contain at least two blocks, including a possible partial final block.
- The duration must be finite, nonnegative and less than
  `0.5 / max(abs(DOPPLER_OFFSETS))` for the residual-Doppler Nyquist limit.
  For block sizes greater than one, the rounded block duration must also be
  below that limit. Block-midpoint mixing is an approximation: longer blocks
  can change signal amplitude, estimated Doppler, C/N0 and detection decisions.
- Benchmark equivalent recordings, settings and outputs against the full-rate
  path as well as the previous version. Compare correlation grids, validity
  decisions, code phase, Doppler, C/N0, position and velocity; cover Doppler
  rate, nonzero offsets, partial blocks and boundary cases with focused tests.
  Avoid replacing scientific checks with timing alone.
- Earlier measurements on the former 41-bin grid found about 5.09x speedup
  from NumPy changes over 0.5 s of tracking, then 1.92x more from 0.1 ms
  pre-integration over 3 s. In that 3 s comparison all 270 validity decisions
  matched and maximum position difference was about 0.06 m. These are
  workload-specific historical results, not guarantees for the current grid.
