# NumPy snapshot receiver

GPS L1 C/A snapshot receiver ported from `matlab/snapshotReceiver`.
Acquisition performs packed-sample loading, carrier mixing, one-chip
integration, coherent code summation and all PRN correlations with batched
NumPy FFTs.

## Run

From the repository root:

```powershell
python\.venv\Scripts\python.exe python\run_receiver.py
```

The defaults use the supplied flight recording, broadcast ephemerides and
reference ECEF position as the coarse initialization. Use `--initial-ecef`
with `x,y,z` meters when processing another recording. Use `--offset` to
start reading the samples file at a given number of seconds (default `0`).

Save a self-contained interactive three-dimensional
frequency/code-phase/correlation surface for all 32 GPS PRNs, including
satellites that were not acquired:

```powershell
python\.venv\Scripts\python.exe python\run_receiver.py --plot-acquisition python\acquisition_plots
```

The HTML files can be rotated, zoomed, and inspected directly in a browser.

## Test

```powershell
python\.venv\Scripts\python.exe -m pytest python\tests -q
```
