"""Exact-diagonalization spectra of q=4 Majorana SYK for the near-extremal thermodynamics of chapter c_bulk.
Stores all eigenvalues (both parity sectors) per realization: figures/data_c_bulk_ed.npz."""
import time
import numpy as np
from ed_syk import SYKED

if __name__ == "__main__":
    plan = [(16, 400), (20, 160), (24, 48), (26, 16), (28, 4)]
    out = {}
    rng = np.random.default_rng(2026)
    for N, R in plan:
        ed = SYKED(N); spec = []
        t0 = time.time()
        for r in range(R):
            spec.append(np.sort(np.concatenate(ed.spectrum(rng))))
        out[f"E{N}"] = np.array(spec)
        np.savez("../figures/data_c_bulk_ed.npz", **out)
        print(N, R, "realizations, time", round(time.time() - t0, 1), "s, mean E0/N", out[f"E{N}"][:, 0].mean() / N, flush=True)
