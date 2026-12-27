"""Measure kernel cost separately from threaded replay. No acquisition or display."""
from time import perf_counter
import platform
import numpy as np
import scipy
from scipy.signal import sosfilt
from dsp import simulate, design
from stream import replay
from common import save


def measure(channels, block, fs=500, seconds=60, repeats=5):
    x = simulate(fs, seconds, channels)[1]
    sos = design(fs)
    reference = sosfilt(sos, x)
    elapsed, costs = [], []
    for rep in range(repeats + 1):
        start = perf_counter()
        out, stats, times = replay(x, sos, fs, block)
        wall = perf_counter() - start
        np.testing.assert_allclose(out, reference, atol=1e-12, rtol=1e-12)
        if stats["missing"] or stats["processed"] != x.shape[1]:
            raise RuntimeError("Incomplete replay")
        if rep:
            elapsed.append(wall)
            costs.extend(times[:, 3])
    return dict(channels=channels, samples_per_block=block, fs=fs, seconds=seconds,
                wall_seconds=elapsed, replay_speed_x=seconds / np.median(elapsed),
                block_ms=1000*block/fs, filter_p95_ms=np.percentile(costs, 95),
                max_error=float(np.max(np.abs(out-reference))))


if __name__ == "__main__":
    rows = [measure(n, k) for n in (4, 16, 64) for k in (10, 25, 100)]
    save("benchmark.json", dict(python=platform.python_version(), arch=platform.machine(),
         numpy=np.__version__, scipy=scipy.__version__, cases=rows))
    for case in rows:
        print(case)
