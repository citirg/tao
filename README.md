# TAO: Titip Absen Optimization for Weighted Sum Rate Maximization in Multi-Carrier NOMA Systems

Official implementation of **TAO (Titip Absen Optimization)**, a metaheuristic inspired by *titip absen* (proxy attendance) among university students, together with a simplified multi-carrier downlink NOMA weighted-sum-rate (WSR) example. The same optimizer handles **minimization** and **maximization**. The algorithm is described in the paper; please see [Citation](#citation).

## How TAO works

TAO is inspired by *titip absen*, a form of academic dishonesty in which an absent student asks a present classmate to sign the attendance list on their behalf [1]. Present students act as proxies, absent students copy a proxy's "signature", and a forgery that is too obvious is caught and sanctioned.

At every iteration the population is ranked and split into three classes:

| Class | Share | Behaviour |
|---|---|---|
| Present agents (proxies) | top `p_present` | move toward the global best with a small exploratory term |
| Absent agents | bottom `q_absent` | choose the proxy that is both close and fit, then copy it with a Gaussian perturbation whose deviation shrinks as `sigma(t) = sigma0 * exp(-lam * t)` |
| Neutral agents | the rest | light random walk |

If an absent agent becomes nearly identical to its proxy (distance below `rho`), the "forgery" is detected and the agent is reset to a random position (proximity penalty), which keeps the population diverse.

## Installation

```bash
git clone https://github.com/citirg/tao.git
cd tao
pip install .
```

## Quick start

### Minimization

```python
from tao import minimize
from tao.benchmarks import rastrigin

res = minimize(rastrigin, lb=-5.12, ub=5.12, dim=10, pop_size=40, max_iter=500, seed=0)
print(res.fun, res.x)
```

### Maximization

```python
from tao import maximize
from tao.benchmarks import gaussian_peak

res = maximize(gaussian_peak, lb=-5, ub=5, dim=10, pop_size=40, max_iter=300, seed=0)
print(res.fun)   # close to 1.0
```

### General interface

```python
from tao import tao

res = tao(func, lb, ub, dim, mode="min")   # or mode="max"
res.x          # best solution
res.fun        # best objective value (smallest for "min", largest for "max")
res.history    # best value after every iteration
res.n_evals    # number of function evaluations
```

`lb` and `ub` can be scalars or arrays of length `dim`. A `repair` function can be passed to keep candidates feasible, for example to project a power vector onto a total power budget.

### Main parameters

| Parameter | Default | Meaning |
|---|---|---|
| `pop_size` | 40 | number of agents |
| `max_iter` | 50 | number of iterations |
| `mode` | `"min"` | `"min"` or `"max"` |
| `p_present` | 0.2 | fraction of present agents (proxies) |
| `q_absent` | 0.3 | fraction of absent agents |
| `alpha` | 0.5 | learning rate of proxies toward the global best |
| `beta` | 0.2 | exploration coefficient of proxies |
| `delta` | 1.0 | perturbation scale of absent agents |
| `sigma0` | 0.1 | initial deviation, as a fraction of `ub - lb` |
| `lam` | `5 / max_iter` | decay rate of the deviation |
| `rho` | 1e-8 | proximity-penalty threshold, as a fraction of the search-space diagonal |
| `repair` | `None` | optional feasibility mapping |
| `seed` | `None` | random seed |

## Examples

```bash
python examples/benchmark_demo.py   # minimization and maximization benchmarks
python examples/noma_wsr_demo.py    # WSR maximization in multi-carrier NOMA
```

The NOMA example (`tao/noma.py`) uses a compact channel model with K = 5 users, N = 10 subcarriers, and multiplexing order M = 2, with the population of 40 and 50 iterations used in the paper. It shows how to set up the WSR problem with a power-budget `repair` function; it does not reproduce the paper's figures.

## Running the tests

```bash
pip install pytest
pytest
```

## Citation

If you use this code, please cite the paper (under review).

IEEE:

D. A. Khairunisa, M. S. Nababan, S. A. Saputri, R. Y. Pasaribu, S. Gajula, A. G. Putrada, A. S. Kurniasari, H. R. P. Sailellah, D. M. Hibban, and S. D. Ristianto, "TAO: Titip Absen Optimization for Weighted Sum Rate Maximization in Multi-Carrier NOMA Systems," *International Journal of Technological Innovation for Society (IJTIS)*, 2026, under review.

BibTeX:

```bibtex
@article{khairunisa2026tao,
  title   = {{TAO}: Titip Absen Optimization for Weighted Sum Rate Maximization in Multi-Carrier {NOMA} Systems},
  author  = {Khairunisa, Dhona Aribah and Nababan, Marthin Saborang and Saputri, Salsabila Alya and Pasaribu, Roma Yana and Gajula, Sreenivasulu and Putrada, Aji Gautama and Kurniasari, Andi Shafiradyah and Sailellah, Hassan Rizky Putra and Hibban, Daffa Maulana and Ristianto, Suma Danu},
  journal = {International Journal of Technological Innovation for Society (IJTIS)},
  year    = {2026},
  note    = {Under review}
}
```

## References

[1] Y. Rafita, "Analisis Faktor-Faktor yang Mempengaruhi Kecurangan Akademik (Titip Absen) pada Mahasiswa S1 Fakultas Matematika dan Ilmu Pengetahuan Alam Universitas Islam Indonesia," *Khazanah*, vol. 5, no. 2, pp. 25–37, 2012. [Online]. Available: https://journal.uii.ac.id/khazanah/article/view/3793

## AI statement

Generative AI tools (Claude, Anthropic) were used to assist with writing the code, tests, and documentation in this repository. The authors reviewed and verified the code and its results and take full responsibility for the content of this repository.

## License

MIT
