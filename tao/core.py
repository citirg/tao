"""Titip Absen Optimization (TAO).

TAO is a population-based metaheuristic inspired by *titip absen* (proxy
attendance) among university students. At every iteration the population is
ranked and split into three classes:

* present agents (proxies, top ``p_present`` fraction) move toward the global
  best while keeping a small exploratory component,
* absent agents (bottom ``q_absent`` fraction) pick a proxy that is both close
  and fit and copy it with a Gaussian perturbation whose deviation shrinks
  exponentially over the iterations,
* neutral agents (the rest) perform a light random walk.

An absent agent that becomes nearly identical to its proxy is "caught"
(proximity penalty) and is reset to a random position, which keeps the
population diverse.

The same routine solves minimization and maximization problems.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

import numpy as np

ArrayLike = Union[float, Sequence[float], np.ndarray]


@dataclass
class TAOResult:
    """Result of a TAO run.

    Attributes
    ----------
    x : best solution found.
    fun : objective value of ``x`` (in the original sense: the smallest value
        for ``mode="min"``, the largest value for ``mode="max"``).
    history : best objective value after every iteration (length ``max_iter``).
    n_evals : number of objective-function evaluations.
    mode : ``"min"`` or ``"max"``.
    """

    x: np.ndarray
    fun: float
    history: np.ndarray
    n_evals: int
    mode: str
    n_sanctions: int = 0
    info: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"TAOResult(mode={self.mode!r}, fun={self.fun:.6g}, "
                f"n_evals={self.n_evals}, n_sanctions={self.n_sanctions})")


def _bounds(lb: ArrayLike, ub: ArrayLike, dim: int):
    lb = np.broadcast_to(np.asarray(lb, dtype=float), (dim,)).copy()
    ub = np.broadcast_to(np.asarray(ub, dtype=float), (dim,)).copy()
    if np.any(ub <= lb):
        raise ValueError("every upper bound must be larger than its lower bound")
    return lb, ub


def tao(
    func: Callable[[np.ndarray], float],
    lb: ArrayLike,
    ub: ArrayLike,
    dim: int,
    pop_size: int = 40,
    max_iter: int = 50,
    mode: str = "min",
    p_present: float = 0.2,
    q_absent: float = 0.3,
    alpha: float = 0.5,
    beta: float = 0.2,
    delta: float = 1.0,
    sigma0: float = 0.1,
    lam: Optional[float] = None,
    rho: float = 1e-8,
    neutral_step: float = 0.02,
    repair: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> TAOResult:
    """Run Titip Absen Optimization.

    Parameters
    ----------
    func : objective ``f(x) -> float`` for a 1-D array ``x`` of length ``dim``.
    lb, ub : lower/upper bounds (scalars or arrays of length ``dim``).
    dim : number of decision variables.
    pop_size : number of agents.
    max_iter : number of iterations.
    mode : ``"min"`` to minimize ``func`` or ``"max"`` to maximize it.
    p_present : fraction of agents labelled present (proxies).
    q_absent : fraction of agents labelled absent.
    alpha : learning rate of proxies toward the global best.
    beta : exploration coefficient of proxies.
    delta : perturbation scale of absent agents.
    sigma0 : initial deviation of the perturbation, as a fraction of ``ub-lb``.
    lam : decay rate of the deviation, ``sigma(t) = sigma0 * exp(-lam * t)``.
        Defaults to ``5 / max_iter`` so the deviation shrinks by about
        ``e^-5`` over the run.
    rho : detection threshold of the proximity penalty, as a fraction of the
        search-space diagonal.
    neutral_step : initial step size of the neutral random walk, fraction of
        ``ub-lb``; it decays with the same rate ``lam``.
    repair : optional function mapping any candidate to a feasible one (e.g.
        projection onto a power budget). It is applied after clipping to the
        bounds.
    seed : random seed for reproducibility.
    verbose : print the best value every 10 iterations.
    """
    mode = mode.lower()
    if mode not in ("min", "max"):
        raise ValueError("mode must be 'min' or 'max'")
    if pop_size < 3:
        raise ValueError("pop_size must be at least 3")
    if not (0 < p_present < 1 and 0 < q_absent < 1 and p_present + q_absent <= 1):
        raise ValueError("need 0 < p_present, q_absent and p_present + q_absent <= 1")

    rng = np.random.default_rng(seed)
    if lam is None:
        lam = 5.0 / max_iter
    lb, ub = _bounds(lb, ub, dim)
    span = ub - lb
    diag = float(np.linalg.norm(span))
    sign = 1.0 if mode == "max" else -1.0  # internal fitness is always maximized

    n_evals = 0

    def feasible(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, lb, ub)
        if repair is not None:
            x = np.asarray(repair(x), dtype=float)
        return x

    def score(x: np.ndarray) -> float:
        nonlocal n_evals
        n_evals += 1
        return sign * float(func(x))

    pop = np.array([feasible(lb + rng.random(dim) * span) for _ in range(pop_size)])
    fit = np.array([score(x) for x in pop])
    b = int(np.argmax(fit))
    best_x, best_s = pop[b].copy(), fit[b]

    n_present = max(1, int(round(p_present * pop_size)))
    n_absent = max(1, int(round(q_absent * pop_size)))
    n_absent = min(n_absent, pop_size - n_present)
    history = np.empty(max_iter)
    n_sanctions = 0

    for t in range(max_iter):
        order = np.argsort(-fit)  # best first
        present = order[:n_present]
        absent = order[pop_size - n_absent:]
        neutral = order[n_present:pop_size - n_absent]

        # normalized, strictly positive fitness used for proxy selection
        f_lo, f_hi = fit.min(), fit.max()
        f_norm = (fit - f_lo) / (f_hi - f_lo + 1e-12) + 1e-6
        decay = np.exp(-lam * t)
        sigma = sigma0 * decay * span

        new_pop = pop.copy()

        # present agents (proxies): move toward the global best
        for i in present:
            r = pop[rng.integers(pop_size)]
            eps = rng.random()
            new_pop[i] = pop[i] + alpha * (best_x - pop[i]) + beta * eps * (pop[i] - r)

        # absent agents: copy the closest, fittest proxy with a perturbation
        for j in absent:
            d = np.linalg.norm(pop[present] - pop[j], axis=1)
            k = present[int(np.argmin(d / f_norm[present]))]
            cand = pop[k] + delta * rng.normal(0.0, 1.0, dim) * sigma
            if np.linalg.norm(cand - pop[k]) < rho * diag:  # forgery detected
                cand = lb + rng.random(dim) * span
                n_sanctions += 1
            new_pop[j] = cand

        # neutral agents: light random walk
        for i in neutral:
            new_pop[i] = pop[i] + neutral_step * decay * rng.normal(0.0, 1.0, dim) * span

        for i in range(pop_size):
            x = feasible(new_pop[i])
            s = score(x)
            # proxies and neutral agents keep the better position; absent
            # agents always move (they copy or are reset)
            if s >= fit[i] or i in absent:
                pop[i], fit[i] = x, s
            if s > best_s:
                best_x, best_s = x.copy(), s

        history[t] = sign * best_s
        if verbose and (t % 10 == 0 or t == max_iter - 1):
            print(f"iter {t + 1:4d}  best = {sign * best_s:.6g}")

    return TAOResult(x=best_x, fun=sign * best_s, history=history,
                     n_evals=n_evals, mode=mode, n_sanctions=n_sanctions)


def minimize(func, lb, ub, dim, **kwargs) -> TAOResult:
    """Minimize ``func`` with TAO (shortcut for ``tao(..., mode="min")``)."""
    return tao(func, lb, ub, dim, mode="min", **kwargs)


def maximize(func, lb, ub, dim, **kwargs) -> TAOResult:
    """Maximize ``func`` with TAO (shortcut for ``tao(..., mode="max")``)."""
    return tao(func, lb, ub, dim, mode="max", **kwargs)
