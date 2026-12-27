"""Average operator size of psi_1(t) at infinite temperature from exact diagonalization.
For odd strings, sum_j psi_j Gamma_P psi_j = (|P| - N/2) Gamma_P, hence <n> = N/2 + Tr(X^+ S)/Tr(X^+ X), S = sum_j psi_j X psi_j."""
import itertools, numpy as np
import scipy.sparse as sp
from susy_ed import jw_ops
from math import factorial


def size_curve(N, ts, rng):
    n = N // 2; cs = jw_ops(n)
    psi = []
    for c in cs:
        psi += [(c + c.getH()) / np.sqrt(2), (c - c.getH()) / (1j * np.sqrt(2))]
    var = factorial(3) / N**3
    H = sp.csr_matrix((2**n, 2**n), dtype=complex)
    for (i, j, k, l) in itertools.combinations(range(N), 4):
        H = H + rng.normal(scale=np.sqrt(var)) * (psi[i] @ psi[j] @ psi[k] @ psi[l])
    H = -H.toarray()                                  # i^{q/2} = -1 for q=4
    E, V = np.linalg.eigh(H)
    P = [V.conj().T @ (p @ V) for p in psi]           # psi_j in the eigenbasis
    out = []
    for t in ts:
        ph = np.exp(1j * E * t)
        X = (ph[:, None] * P[0]) * ph.conj()[None, :]
        S = sum(Pj @ X @ Pj for Pj in P)
        out.append(N / 2 + (np.vdot(X, S) / np.vdot(X, X)).real)
    return np.array(out)


if __name__ == "__main__":
    ts = np.linspace(0, 10, 41); res = {"t": ts}
    for N, R in [(12, 20), (16, 6), (20, 2)]:
        rng = np.random.default_rng(31)
        curves = np.array([size_curve(N, ts, rng) for _ in range(R)])
        res[f"n{N}"] = curves.mean(0); print(N, np.round(curves.mean(0)[[0, 4, 8, 12, 20, 40]], 3), flush=True)
    np.savez("../figures/data_ed_size.npz", **res)
