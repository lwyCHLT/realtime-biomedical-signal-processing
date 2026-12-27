import pytest, numpy as np
from scipy.signal import sosfilt
from dsp import simulate, design, quality, spectrum
from stream import replay


def test_axis_seed():
    t, x = simulate()
    assert x.shape == (4, 5000) and t[-1] == 9.998
    np.testing.assert_array_equal(x, simulate()[1])


@pytest.mark.parametrize("fs", [0, -1, 100])
def test_fs(fs):
    with pytest.raises(ValueError):
        simulate(fs)


def test_empty():
    with pytest.raises(ValueError):
        quality(np.array([]), np.empty((4, 0)), 500, "V")


def test_gap_rail():
    q = quality(np.array([0, 0.002, 0.006]), np.array([[0, 1, 2]]), 500, "mV", 2)
    assert q["gaps_after"].tolist() == [1] and q["rail_fraction"][0] == 1 / 3


@pytest.mark.parametrize("n", [499, 500])
def test_amplitude(n):
    t = np.arange(n) / n
    f, a = spectrum(
        2 + np.sin(20 * np.pi * t) + 0.5 * np.cos(100 * np.pi * t), n, False
    )
    np.testing.assert_allclose(a[[0, 10, 50]], [2, 1, 0.5])
    if n == 500:
        assert spectrum((-1.0) ** np.arange(n), n, False)[1][-1] == 1


@pytest.mark.parametrize("block", [1, 25, 73, 6000])
def test_state_tail(block):
    x = simulate(seconds=5.014)[1]
    sos = design(500)
    y, m, t = replay(x, sos, 500, block)
    assert m["ring_samples"] == 0 and t[:, 1].sum() == 2507
    np.testing.assert_allclose(y, sosfilt(sos, x), atol=1e-12)


def test_drop_accounting():
    x = simulate()[1]
    y, m, _ = replay(x, design(500), 500, 10, 1, slow_ms=2, drop=True)
    assert (
        m["missing"] == np.isnan(y[0]).sum() and m["missing"] + m["processed"] == 5000
    )


def test_bad_block_does_not_poison_state():
    from dsp import Filter
    f = Filter(design(500), 2)
    before = f.push(np.ones((2, 4)))
    state = f.state.copy()
    with pytest.raises(ValueError):
        f.push(np.full_like(before, np.nan))
    np.testing.assert_array_equal(f.state, state)


def test_worker_failure(monkeypatch):
    from dsp import Filter
    def fail(*args):
        raise RuntimeError("worker")
    monkeypatch.setattr(Filter, "push", fail)
    with pytest.raises(RuntimeError, match="worker"):
        replay(np.ones((2, 2000)), design(500), 500, 1, 1)


@pytest.mark.parametrize("x", [np.empty((1, 0)), [1], [[np.inf]]])
def test_invalid_input(x):
    with pytest.raises(ValueError):
        replay(x, design(500), 500)
