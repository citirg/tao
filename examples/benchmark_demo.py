"""Minimization and maximization with TAO on benchmark functions."""
from tao import maximize, minimize
from tao.benchmarks import BENCHMARKS, gaussian_peak

DIM = 10

print("Minimization")
for name, (f, lb, ub) in BENCHMARKS.items():
    res = minimize(f, lb, ub, DIM, pop_size=40, max_iter=500, seed=0)
    print(f"  {name:<10s} best = {res.fun:.4e}")

print("Maximization")
res = maximize(gaussian_peak, -5, 5, DIM, pop_size=40, max_iter=300, seed=0)
print(f"  gaussian_peak best = {res.fun:.6f} (optimum 1.0)")
