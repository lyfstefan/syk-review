"""Zero-temperature imaginary-time Green function from exact diagonalization:
G(tau) = sum_n |<n|psi_1|0>|^2 exp(-(E_n - E_0) tau). Tests the Schwarzian tau^{-3/2} law."""
import numpy as np
from ed_syk import SYKED


def gtau(N, R, taus, rng):
    out = np.zeros(len(taus)); gaps = []
    for r in range(R):
        ed = SYKED(N, 4); Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
        H0 = ed.hamiltonian_block(Js, 0); H1 = ed.hamiltonian_block(Js, 1)
        e0, v0 = np.linalg.eigh(H0); e1, v1 = np.linalg.eigh(H1)
        if e1[0] < e0[0]:                       # put the ground state in sector "a"
            ea, va, eb, vb, sa = e1, v1, e0, v0, 1
        else:
            ea, va, eb, vb, sa = e0, v0, e1, v1, 0
        idxa, idxb = ed.sectors[sa], ed.sectors[1 - sa]
        g = np.zeros(ed.dim, complex); g[idxa] = va[:, 0]
        # psi_1 = X_0/sqrt2: x -> x^1
        pg = np.zeros(ed.dim, complex); pg[ed.x ^ 1] = g / np.sqrt(2)
        amp = np.abs(vb.conj().T @ pg[idxb]) ** 2
        d = eb - ea[0]
        out += np.array([np.sum(amp * np.exp(-d * t)) for t in taus])
        gaps.append(d[0])
    return out / R, np.mean(gaps)


if __name__ == "__main__":
    rng = np.random.default_rng(21)
    taus = np.logspace(-1, 2.5, 60); res = {"tau": taus}
    for N, R in [(16, 60), (20, 20), (24, 6), (26, 3)]:
        G, gap = gtau(N, R, taus, rng); res[f"G{N}"] = G; res[f"gap{N}"] = gap
        sl = np.gradient(np.log(G), np.log(taus))
        print(N, "mean gap", gap, "slopes at tau=1,3,10,30:", [round(sl[np.argmin(abs(taus - t))], 3) for t in [1, 3, 10, 30]], flush=True)
    np.savez("../figures/data_gtau_T0.npz", **res)
