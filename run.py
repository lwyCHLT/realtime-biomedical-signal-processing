import argparse
import numpy as np, matplotlib.pyplot as plt
from scipy import signal as s
from dsp import simulate, quality, spectrum, design, calibration
from stream import replay
from common import start, save, digest


def lessons(p, fs):
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    t = np.arange(fs) / fs
    for ax, hz in zip(axs[0], [10, 10.3]):
        x = np.sin(2 * np.pi * hz * t) + 0.5 * np.sin(100 * np.pi * t)
        for hann in [False, True]:
            f, v = spectrum(x, fs, hann)
            ax.plot(f, v, label="Hann" if hann else "Rect")
        ax.set(xlim=(0, 55), title=f"{hz} Hz + 50 Hz", xlabel="Hz", ylabel="Amplitude")
        ax.legend()
    t = np.arange(30 * fs) / fs
    x = np.sin(2 * np.pi * (10 + 10 * (t // 10)) * t) + 0.5 * np.sin(100 * np.pi * t)
    for ax, n in zip(axs[1], [fs // 2, fs * 4]):
        f, ts, z = s.stft(
            x, fs, nperseg=n, noverlap=n - fs // 10, boundary=None, padded=False
        )
        j = f <= 55
        ax.pcolormesh(ts, f[j], abs(z[j]), shading="auto")
        ax.set(title=f"{n/fs:g} s window", xlabel="s", ylabel="Hz")
    fig.tight_layout()
    fig.savefig(p / "lessons.png")
    plt.close(fig)


def main(a):
    p = start(a)
    fs = a.fs
    sos = design(fs, a.order, a.q, a.lo, a.hi, a.line)
    if a.csv:
        arr = np.loadtxt(a.csv, delimiter=",", skiprows=1, ndmin=2)
        t, x = arr[:, 0], arr[:, 1:].T
        save(p / "source.json", dict(sha256=digest(a.csv)))
    else:
        t, x = simulate(fs, a.seconds, a.channels, a.seed)
    qc = quality(t, x, fs, a.unit, a.rail)
    save(p / "quality.json", qc)
    if qc["irregular"]:
        raise ValueError(
            "Timestamp irregularity >10%. Inspect quality.json before filtering"
        )
    np.savetxt(
        p / "raw.csv",
        np.c_[t, x.T],
        delimiter=",",
        header="time_s," + ",".join(f"ch{i+1}" for i in range(len(x))),
        comments="",
    )
    err = np.max(abs(np.loadtxt(p / "raw.csv", delimiter=",", skiprows=1)[:, 1:].T - x))
    y, stats, timing = replay(
        x, sos, fs, a.block, a.capacity, a.pace or a.live, a.slow_ms, a.live, a.drop
    )
    ref = s.sosfilt(sos, x)
    reset = np.concatenate(
        [s.sosfilt(sos, x[:, i : i + a.block]) for i in range(0, len(t), a.block)],
        axis=1,
    )
    stats.update(
        csv_error=err,
        reset_max_error=np.max(abs(reset - ref)),
        state_max_error=None if stats["missing"] else np.max(abs(y - ref)),
        origin="input CSV" if a.csv else "synthetic",
    )
    if not stats["missing"]:
        np.testing.assert_allclose(y, ref, atol=1e-10)
    assert stats["processed"] + stats["missing"] == len(t)
    save(p / "metrics.json", stats)
    print(stats)
    np.savetxt(
        p / "timing.csv",
        timing,
        delimiter=",",
        header="start,n,wait_ms,filter_ms",
        comments="",
    )
    np.savez_compressed(
        p / "signals.npz", time=t, filtered=y, reference=ref, reset=reset, sos=sos
    )
    fig, axs = plt.subplots(3, 1, figsize=(10, 7))
    for data, name in [(x, "raw"), (y, "stream"), (reset, "reset")]:
        axs[0].plot(t, data[0], label=name, alpha=0.8)
        if np.isfinite(data[0]).all():
            f, v = s.welch(data[0], fs, nperseg=min(len(t), fs * 2))
            axs[1].semilogy(f, v, label=name)
        axs[2].plot(t, (data - ref)[0], label=name)
    for ax, lab in zip(axs, [a.unit, a.unit + "²/Hz", "error vs reference"]):
        ax.legend(loc="upper right")
        ax.set_ylabel(lab)
        ax.set_xlabel("Hz" if ax == axs[1] else "seconds")
    axs[0].set_xlim(t[0], min(t[-1], t[0] + 1))
    fig.tight_layout()
    fig.savefig(p / "comparison.png")
    if a.lab:
        lessons(p, fs)
        save(p / "calibration.json", calibration(fs, a.lo, a.hi, a.line, a.target))
        rows = []
        for c in [1, 4, 16]:
            for b in [10, 25, 100]:
                _, v = simulate(fs, 10.013, c, a.seed)
                for overloaded in [False, True]:
                    _, st, _ = replay(
                        v,
                        sos,
                        fs,
                        b,
                        capacity=4,
                        slow_ms=2 if overloaded else 0,
                        drop=overloaded,
                    )
                    rows.append(dict(channels=c, block=b, overload=overloaded, **st))
        save(p / "stress.json", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in dict(
        fs=500,
        seconds=10.0,
        channels=4,
        seed=42,
        block=25,
        capacity=8,
        slow_ms=0.0,
        order=4,
        q=30.0,
        lo=1.0,
        hi=40.0,
        line=50.0,
        target=10.0,
    ).items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    for k in ["live", "pace", "drop", "lab"]:
        ap.add_argument("--" + k, action="store_true")
    ap.add_argument("--rail", type=float)
    for k in ["csv", "unit", "out"]:
        ap.add_argument("--" + k)
    a = ap.parse_args()
    if a.csv and not a.unit:
        ap.error("CSV requires --unit")
    if not a.unit:
        a.unit = "a.u."
    if a.lab and (a.fs <= 100 or not a.lo < a.target < a.hi or a.target == a.line):
        ap.error("Check lab fs and target")
    main(a)
