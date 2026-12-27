"""内部约定 (channel, sample)，时间单位秒。"""

import numpy as np
from scipy import signal as s


def simulate(fs=500, seconds=10, channels=4, seed=42):
    if fs <= 100 or seconds <= 0 or channels < 1:
        raise ValueError("Need fs>100, positive duration and channels")
    t = np.arange(round(fs * seconds)) / fs
    rng = np.random.default_rng(seed)
    return t, np.array(
        [
            np.sin(2 * np.pi * (10 + i % 12) * t)
            + 0.5 * np.sin(100 * np.pi * t)
            + 0.2 * np.sin(0.5 * np.pi * t)
            + rng.normal(0, 0.08, len(t))
            for i in range(channels)
        ]
    )


def quality(t, x, fs, unit, rail=None):
    if (
        fs <= 0
        or not unit
        or x.ndim != 2
        or x.shape[0] < 1
        or len(t) < 2
        or x.shape[1] != len(t)
        or not np.isfinite(t).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid dimensions, units, fs or nonfinite data")
    dt = np.diff(t)
    return dict(
        samples=len(t),
        channels=len(x),
        unit=unit,
        median_dt_s=np.median(dt),
        non_increasing=sum(dt <= 0),
        gaps_after=np.flatnonzero(dt > 1.5 / fs),
        irregular=sum(abs(dt * fs - 1) > 0.1),
        rail_fraction=None if rail is None else (abs(x) >= rail).mean(axis=1),
        std=x.std(axis=1),
    )


def spectrum(x, fs, hann=True):
    n = len(x)
    w = s.windows.hann(n, sym=False) if hann else np.ones(n)
    a = abs(np.fft.rfft(x * w)) / w.sum()
    a[1 : (-1 if n % 2 == 0 else None)] *= 2
    return np.fft.rfftfreq(n, 1 / fs), a


def design(fs, order=4, q=30, lo=1, hi=40, line=50):
    if not 0 < lo < hi < fs / 2 or not 0 < line < fs / 2 or q <= 0:
        raise ValueError("Check passband, notch and Nyquist")
    return np.vstack(
        [
            s.butter(order, [lo, hi], fs=fs, btype="bandpass", output="sos"),
            s.tf2sos(*s.iirnotch(line, q, fs)),
        ]
    )


class Filter:
    def __init__(self, sos, channels):
        self.sos = sos
        self.state = np.zeros((len(sos), channels, 2))

    def push(self, block):
        block = np.asarray(block, dtype=float)
        if (block.ndim != 2 or block.shape[0] != self.state.shape[1]
                or not block.shape[1] or not np.isfinite(block).all()):
            raise ValueError("Expected finite, non-empty block with fixed channel count")
        y, self.state = s.sosfilt(self.sos, block, axis=-1, zi=self.state)
        return y


def calibration(fs, lo, hi, line, target):
    # 用已知双音测稳态幅度。相位斜率给出目标频率附近的群延迟。
    rows = []
    for order, q in [(4, 30), (2, 30), (6, 30), (4, 10), (4, 60)]:
        sos = design(fs, order, q, lo, hi, line)
        t = np.arange(20 * fs) / fs
        basis = np.array(
            [fun(2 * np.pi * f * t) for f in (target, line) for fun in (np.sin, np.cos)]
        ).T
        y = s.sosfilt(sos, basis @ [1, 0, 0.5, 0])
        coeff = np.linalg.lstsq(basis[10 * fs :], y[10 * fs :], rcond=None)[0]
        h = s.sosfreqz(sos, worN=np.array([target - 0.001, target + 0.001]), fs=fs)[1]
        rows.append(
            dict(
                order=order,
                Q=q,
                offset_rejection_dB=-20
                * np.log10(
                    np.maximum(
                        1e-15,
                        abs(
                            s.sosfreqz(
                                sos, worN=np.array([line - 0.5, line + 0.5]), fs=fs
                            )[1]
                        ),
                    )
                ),
                retained_pct=100 * np.linalg.norm(coeff[:2]),
                rejection_dB=-20
                * np.log10(max(1e-15, np.linalg.norm(coeff[2:]) / 0.5)),
                group_ms=-1000 * np.angle(h[1] / h[0]) / (2 * np.pi * 0.002),
            )
        )
    return rows
