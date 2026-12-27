"""Finite-coupling Lyapunov exponents for q = 6 and 8 from the retarded kernel (same method as lyapunov.py)."""
import numpy as np
from lyapunov import lyapunov
from largeq_check import v_of

if __name__ == "__main__":
    out = {}
    for q in [6, 8]:
        calJ = np.sqrt(q / 2 ** (q - 1)); rows = []
        for bcJ in [1.0, 2.0, 5.0, 10.0, 20.0]:
            T = calJ / bcJ                              # in units of J
            lam = lyapunov(T, q=q)
            rows.append((bcJ, lam / (2 * np.pi * T), v_of(bcJ)))
            print(q, rows[-1], flush=True)
        out[f"q{q}"] = np.array(rows)
    np.savez("../figures/data_lyapunov_q.npz", **out)
