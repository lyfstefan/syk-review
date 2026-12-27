"""Chaotic-to-integrable crossover in SYK_4 + SYK_2: mean spacing ratio versus kappa = J_2/J_4 (one parity sector)."""
import numpy as np
from ed_syk import SYKED


def ratio(E):
    E = np.sort(E); n = len(E); E = E[n // 4: 3 * n // 4]
    s = np.diff(E); r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
    return r[np.isfinite(r)].mean()


if __name__ == "__main__":
    import sys
    kappas = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0, 80.0])
    out = {"kappa": kappas}
    for N, R in [(16, 60), (20, 16), (24, 4)]:
        e4 = SYKED(N, 4); e2 = SYKED(N, 2); rng = np.random.default_rng(13)
        rs = np.zeros((R, len(kappas)))
        for r in range(R):
            J4 = rng.normal(scale=np.sqrt(e4.var), size=len(e4.terms)); J2 = rng.normal(scale=np.sqrt(e2.var), size=len(e2.terms))
            H4 = e4.hamiltonian_block(J4, 0); H2 = e2.hamiltonian_block(J2, 0)
            for k, kap in enumerate(kappas):
                rs[r, k] = ratio(np.linalg.eigvalsh(H4 + kap * H2))
        out[f"r{N}"] = rs.mean(0); out[f"dr{N}"] = rs.std(0) / np.sqrt(R)
        print(N, np.round(rs.mean(0), 3), flush=True)
    np.savez("../figures/data_chaos_integrable.npz", **out)
