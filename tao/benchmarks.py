"""Standard benchmark functions.

Minimization functions (global minimum 0 at the origin unless noted) and a few
maximization functions for testing ``mode="max"``.
"""
import numpy as np

# ---- minimization -------------------------------------------------------

def sphere(x):
    x = np.asarray(x, dtype=float)
    return float(np.sum(x ** 2))


def rastrigin(x):
    x = np.asarray(x, dtype=float)
    return float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def rosenbrock(x):
    """Global minimum 0 at x = (1, ..., 1)."""
    x = np.asarray(x, dtype=float)
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def ackley(x):
    x = np.asarray(x, dtype=float)
    n = x.size
    return float(-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / n))
                 - np.exp(np.sum(np.cos(2 * np.pi * x)) / n) + 20 + np.e)


def griewank(x):
    x = np.asarray(x, dtype=float)
    i = np.arange(1, x.size + 1)
    return float(1 + np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(i))))


# ---- maximization -------------------------------------------------------

def neg_sphere(x):
    """Maximum 0 at the origin."""
    return -sphere(x)


def gaussian_peak(x, center=0.5):
    """Maximum 1 at x = center."""
    x = np.asarray(x, dtype=float)
    return float(np.exp(-np.sum((x - center) ** 2)))


BENCHMARKS = {
    "sphere": (sphere, -100.0, 100.0),
    "rastrigin": (rastrigin, -5.12, 5.12),
    "rosenbrock": (rosenbrock, -30.0, 30.0),
    "ackley": (ackley, -32.0, 32.0),
    "griewank": (griewank, -600.0, 600.0),
}
