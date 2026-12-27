"""Run the causal replay on a continuous EDF file without exporting raw samples."""
import argparse
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt
from common import digest, save, start
from dsp import design
from stream import replay


def main(args):
    import mne
    with mne.io.read_raw_edf(args.recording, verbose=False) as raw:
        fs = int(raw.info["sfreq"])
        if raw.info["sfreq"] != fs:
            raise ValueError("This adapter requires an integer sample rate")
        x = raw.get_data(picks="eeg")
    sos = design(fs, line=args.line)
    out, metrics, _ = replay(x, sos, fs, block=args.block, pace=args.pace)
    reference = sosfilt(sos, x)
    np.testing.assert_allclose(out, reference, atol=1e-12, rtol=1e-12)
    metrics.update(fs=fs, channels=len(x), source_sha256=digest(args.recording),
                   max_error_V=np.max(np.abs(out-reference)))
    save(start(args) / "metrics.json", metrics)
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path)
    parser.add_argument("--block", type=int, default=8)
    parser.add_argument("--line", type=float, default=60)
    parser.add_argument("--pace", action="store_true")
    parser.add_argument("--out")
    main(parser.parse_args())
