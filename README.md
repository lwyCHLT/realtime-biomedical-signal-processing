# Streaming biosignal filters

How much time does a filter need per block, and does splitting the signal change the answer? This Python toolkit replays timestamped recordings through a bounded queue and compares every filtered sample against a continuous causal reference.

## Quick start

Use Python 3.12 in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run.py --lab
python run.py --pace --live
python benchmark.py
```

For your own recording, use a numeric CSV with one header row, time in seconds first and one column per channel. Set the sample rate and units explicitly.

```bash
python run.py --csv recording.csv --unit uV --fs 500 --block 25 --line 50
```

Inspect quality.json first. Nonfinite inputs are rejected. Timestamp intervals outside ±10% of the sampling period stop processing. Set --rail to the absolute clipping limit in input units. The default 1–40 Hz bandpass and 50 Hz notch require a rate above 100 Hz. Choose settings for your recording.

## Using the filter online

```python
from dsp import Filter, design

def clean(blocks, channels):
    filt = Filter(design(500), channels)
    for block in blocks:
        yield filt.push(block)  # shape (channels, samples)
```

Keep one filter per continuous stream. Start a new one after any discontinuity. In replay, --drop permits overflow, fills missing output with NaN and resets state at the next available block. The default applies backpressure. The command-line replay stores the full recording in memory. The Filter API retains only filter state.

![Continuous filtering versus restarting at each block on synthetic data](comparison.png)

## Timing and correctness

[Benchmark data](benchmark.json) cover 4, 16 and 64 channels at 500 Hz with 10, 25 and 100 samples per block. Each case replays 60 seconds of synthetic data once to warm up and five times for timing. Every run checks the full output against SciPy sosfilt with identical initial conditions.

At 64 channels and 25 samples per block, the 95th percentile filter time was **0.207 ms** for a 50 ms block on the test host. Median unpaced replay took 0.157 s for 60 s of input. Timing excludes hardware acquisition, display and file I/O. Block accumulation, queueing and frequency-dependent group delay contribute separately to live latency.

Each run writes a new results directory with the command, source hashes, environment, sample-level arrays and per-block timings. Stress the queue with --pace --drop --capacity 1 --slow-ms 100. Run --lab for frequency response and group delay estimates.

## Replay a real recording

Install MNE with `python -m pip install mne==1.13.2`. Download [S001R04.edf](https://physionet.org/files/eegmmidb/1.0.0/S001/S001R04.edf) and run `python edf_replay.py S001R04.edf`. This adapter assumes continuous, uniformly sampled EEG and ignores event annotations. Check channel types before using other EDF sources.

[Recorded run](edf_metrics.json) · 64 channels at 160 Hz, 20,000 samples per channel, eight samples per block. The replay lost zero samples and matched the continuous causal reference exactly. The local manifest records the input path. Keep it private when using sensitive recordings.

Source: Schalk, G. (2009). [EEG Motor Movement/Imagery Dataset v1.0.0](https://doi.org/10.13026/C28G6P), PhysioNet.

Development note: AI tools assisted with implementation, testing and documentation.
