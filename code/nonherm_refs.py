"""Reference values of the complex spacing ratio for the non-Hermitian classes A (Ginibre), AI^dagger (complex symmetric)
and AII^dagger (sigma_y H^T sigma_y = H, Kramers pairs removed), and for Poisson points."""
import numpy as np
from sparse_nonherm import zstats
rng = np.random.default_rng(11)
n = 800
def cg(a, b): return (rng.normal(size=(a, b)) + 1j * rng.normal(size=(a, b))) / np.sqrt(2)
res = {"A": [], "AIdag": [], "AIIdag": [], "Poisson": []}
for _ in range(3):
    res["A"].append(zstats(np.linalg.eigvals(cg(n, n))))
    M = cg(n, n); res["AIdag"].append(zstats(np.linalg.eigvals((M + M.T) / 2)))
    m = n // 2; M = cg(n, n)
    sy = np.kron(np.array([[0, -1j], [1j, 0]]), np.eye(m))
    H = (M + sy @ M.T @ sy) / 2
    lam = np.sort_complex(np.linalg.eigvals(H)); lam = lam[::2]
    res["AIIdag"].append(zstats(lam))
    res["Poisson"].append(zstats(np.sqrt(rng.random(n)) * np.exp(2j * np.pi * rng.random(n))))
for k, v in res.items():
    print(k, np.round(np.mean(v, axis=0), 4), "+-", np.round(np.std(v, axis=0) / np.sqrt(len(v)), 4))
