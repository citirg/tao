import numpy as np
import pytest

from tao import maximize, minimize, tao
from tao.benchmarks import gaussian_peak, neg_sphere, rastrigin, sphere
from tao.noma import NomaWSR


def test_minimize_sphere():
    res = minimize(sphere, -10, 10, 5, pop_size=30, max_iter=300, seed=1)
    assert res.fun < 1e-3
    assert res.mode == "min"


def test_maximize_peak():
    res = maximize(gaussian_peak, -5, 5, 5, pop_size=30, max_iter=300, seed=1)
    assert res.fun > 0.99
    assert np.allclose(res.x, 0.5, atol=0.1)


def test_min_and_max_are_mirror_images():
    r_min = minimize(sphere, -5, 5, 3, max_iter=100, seed=3)
    r_max = maximize(neg_sphere, -5, 5, 3, max_iter=100, seed=3)
    assert r_min.fun == pytest.approx(-r_max.fun)


def test_history_is_monotone():
    res = minimize(rastrigin, -5.12, 5.12, 5, max_iter=100, seed=0)
    assert np.all(np.diff(res.history) <= 1e-12)
    res = maximize(gaussian_peak, -5, 5, 5, max_iter=100, seed=0)
    assert np.all(np.diff(res.history) >= -1e-12)


def test_bounds_respected():
    res = minimize(lambda x: float(np.sum(x)), 2.0, 3.0, 4, max_iter=200, seed=0)
    assert np.all(res.x >= 2.0) and np.all(res.x <= 3.0)
    assert res.fun == pytest.approx(8.0, abs=1e-2)


def test_reproducible():
    a = tao(sphere, -1, 1, 4, max_iter=30, seed=7)
    b = tao(sphere, -1, 1, 4, max_iter=30, seed=7)
    assert np.array_equal(a.x, b.x)


def test_bad_mode():
    with pytest.raises(ValueError):
        tao(sphere, -1, 1, 2, mode="minimum")


def test_noma_repair_and_gain():
    sys = NomaWSR(n_users=4, n_sub=4, p_max=1.0, seed=0, grid=6)
    res = maximize(sys.wsr, 0.0, 1.0, sys.N, pop_size=12, max_iter=10,
                   repair=sys.repair, seed=0)
    assert res.x.sum() == pytest.approx(1.0)
    assert res.fun >= sys.wsr(np.full(sys.N, 0.25)) - 1e-9
