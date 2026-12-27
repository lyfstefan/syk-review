"""Matsubara reference values (m^2, G(beta/2)) for the real-frequency Yukawa-SYK runs. Saves ../figures/data_ysyk_matsref.npz."""
import parallel_utils as pu
import numpy as np
TS = [0.1, 0.05, 0.025, 0.0125, 0.0065, 0.0045]
def run(r):
    from ysyk_solver import anneal
    out = []
    for T in TS:
        M = 2**14 if T > 0.01 else 2**16
        s = anneal(list(np.geomspace(1.0, 1 / T, 12)), ratio=r, M=M)
        out.append((T, s.mass2(), s.Gt[s.M // 2])); print(r, out[-1], flush=True)
    return r, np.array(out)
if __name__ == "__main__":
    res = pu.pmap(run, [1.0, 0.5], workers=2)
    np.savez("../figures/data_ysyk_matsref.npz", **{f"r{r}": v for r, v in res})
