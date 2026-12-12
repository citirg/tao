"""WSR maximization in a simplified multi-carrier downlink NOMA system.

K = 5 users, N = 10 subcarriers, M = 2, population 40, 50 iterations, as in the
paper's setup. The channel model is a simplified one (see tao/noma.py).
"""
import numpy as np

from tao import maximize
from tao.noma import NomaWSR

for p_max in (0.05, 0.25, 0.5, 1.0):
    sys = NomaWSR(n_users=5, n_sub=10, p_max=p_max, seed=0)
    res = maximize(sys.wsr, 0.0, p_max, sys.N, pop_size=40, max_iter=50,
                   repair=sys.repair, seed=42)
    equal = sys.wsr(np.full(sys.N, p_max / sys.N))
    print(f"P_max = {p_max:4.2f} W  TAO WSR = {res.fun:7.3f} Mbps  "
          f"(equal power: {equal:7.3f} Mbps)")
