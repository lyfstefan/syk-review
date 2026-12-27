"""<r~> of sparse SYK versus the number of terms per Majorana, k (kN terms on average).
Exact degeneracies (decoupled clusters at very small k) are counted as r~ = 0 when one of the two spacings vanishes."""
import numpy as np
from ed_syk import SYKED
rng = np.random.default_rng(7)

def rtilde(E, tol=1e-10):
    s = np.diff(E); a, b = s[1:], s[:-1]
    mx = np.maximum(a, b); mn = np.minimum(a, b)
    ok = mx > tol
    return np.mean(np.where(ok, mn / np.where(ok, mx, 1), 0.0)[ok]) if ok.any() else 0.0

def run(N, ks, R):
    ed = SYKED(N); nterm = len(ed.terms); out = []
    for k in ks:
        vals = []
        for _ in range(R):
            p = min(1.0, k * N / nterm); keep = rng.random(nterm) < p
            Js = np.where(keep, rng.normal(scale=np.sqrt(ed.var / p), size=nterm), 0.0)
            H = ed.hamiltonian_block(Js, 0); H = H.real if np.allclose(H.imag, 0) else H
            E = np.linalg.eigvalsh(H)
            if N % 8 == 4: E = E[::2]
            D = len(E); vals.append(rtilde(E[D // 4: 3 * D // 4]))
        out.append((np.mean(vals), np.std(vals) / np.sqrt(R)))
        print(N, k, round(out[-1][0], 4), round(out[-1][1], 4), flush=True)
    return out

if __name__ == "__main__":
    ks = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
    res = {}
    for N, R in ((16, 200), (20, 60), (22, 30), (24, 8)):
        res[N] = run(N, ks, R)
    np.savez("../figures/data_sparse.npz", ks=np.array(ks), **{f"r{N}": np.array(v) for N, v in res.items()})
