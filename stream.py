from collections import deque
from queue import Queue, Full, Empty
from threading import Thread, Event
from time import perf_counter as now, sleep
import numpy as np
from dsp import Filter


def replay(
    x, sos, fs, block=25, capacity=8, pace=False, slow_ms=0, live=False, drop=False
):
    if block < 1 or capacity < 1 or slow_ms < 0:
        raise ValueError("Invalid stream parameters")
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("Expected finite channels x samples")
    if not isinstance(fs, (int, np.integer)) or fs <= 0:
        raise ValueError("Expected a positive integer sample rate")
    if not isinstance(block, (int, np.integer)) or not np.isfinite(slow_ms):
        raise ValueError("Invalid block or delay")
    queue = Queue(capacity)
    ring = deque(maxlen=5 * fs)
    done = Event()
    y = np.full(x.shape, np.nan)
    filt = Filter(sos, len(x))
    stats = dict(peak=0, missing=0, processed=0, resets=0)
    timing = []

    def offer(item):
        while not done.is_set():
            try:
                queue.put(item, timeout=0.05)
                return True
            except Full:
                continue
        return False

    def produce():
        start = now()
        for i in range(0, x.shape[1], block):
            b = x[:, i : i + block]
            if pace:
                sleep(max(0, start + (i + b.shape[1]) / fs - now()))
            try:
                item = (i, b, now())
                if drop:
                    queue.put_nowait(item)
                elif not offer(item):
                    return
            except Full:
                stats["missing"] += b.shape[1]
            stats["peak"] = max(stats["peak"], queue.qsize())

    def source():
        try:
            produce()
        except Exception as exc:
            errors.append(exc)
        finally:
            offer(None)

    errors = []

    def consume():
        expected = 0
        try:
            while True:
                item = queue.get()
                if item is None:
                    break
                i, b, stamp = item
                if expected != i:
                    filt.state.fill(0)
                    stats["resets"] += 1
                begin = now()
                z = filt.push(b)
                finish = now()
                expected = i + b.shape[1]
                y[:, i:expected] = z
                if live:
                    ring.extend(zip(range(i, expected), b[0], z[0]))
                stats["processed"] += b.shape[1]
                timing.append(
                    [i, b.shape[1], 1000 * (begin - stamp), 1000 * (finish - begin)]
                )
                if slow_ms:
                    sleep(slow_ms / 1000)
        except Exception as exc:
            errors.append(exc)
        finally:
            done.set()

    producer = Thread(target=source, daemon=True)
    worker = Thread(target=consume, daemon=True)
    if live:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        paused = [False]

        def key(e):
            if e.key == " ":
                paused[0] = not paused[0]

        fig.canvas.mpl_connect("key_press_event", key)
    producer.start()
    worker.start()
    if live:
        while not done.is_set() and plt.fignum_exists(fig.number):
            if not paused[0] and ring:
                n, raw, clean = np.array(ring.copy()).T
                ax.clear()
                ax.plot(n / fs, raw, label="raw")
                ax.plot(n / fs, clean, label="filtered")
                ax.set_title(
                    f"Ch1 | {stats['processed']} samples | Space: pause display"
                )
                ax.legend()
            plt.pause(0.1)
        plt.close(fig)
    worker.join()
    producer.join()
    if errors:
        raise errors[0]
    times = np.array(timing)
    stats.update(
        block_ms=1000 * block / fs,
        filter_p95_ms=np.percentile(times[:, 3], 95),
        wait_p95_ms=np.percentile(times[:, 2], 95),
        ring_samples=len(ring) if live else 0,
    )
    return y, stats, times
