"""Exact diagonalization of the Maldacena-Qi model: single-fermion excitation spectrum and left-right transmission.
H = H_L + H_R + i mu sum_j psi_L^j psi_R^j (q=4, J_R = J_L), N Majoranas per side."""
import itertools, numpy as np
import scipy.sparse as sp
from susy_ed import jw_ops
from math import factorial


SIGN = 1.0


def build(N, mu, rng):
    cs = jw_ops(N)                       # N complex fermions -> 2N Majoranas: L = first of each pair? use separate labeling
    maj = []
    for c in cs:
        maj += [(c + c.getH()) / np.sqrt(2), (c - c.getH()) / (1j * np.sqrt(2))]
    L = maj[0::2]; R = maj[1::2]         # psi_L^j, psi_R^j live on the same complex mode j
    var = factorial(3) / N**3
    H = sp.csr_matrix((2**N, 2**N), dtype=complex)
    for (i, j, k, l) in itertools.combinations(range(N), 4):
        Jijkl = rng.normal(scale=np.sqrt(var))
        H = H - Jijkl * (L[i] @ L[j] @ L[k] @ L[l] + SIGN * R[i] @ R[j] @ R[k] @ R[l])
    for j in range(N):
        H = H + 1j * mu * (L[j] @ R[j])
    return H.toarray(), L, R


if __name__ == "__main__":
    rng = np.random.default_rng(5); N = 12; mu = 0.1
    H, L, R = build(N, mu, rng)
    E, V = np.linalg.eigh(H); g = V[:, 0]
    w = E - E[0]
    aL = np.array([V.conj().T @ (Lj @ g) for Lj in L])        # <n|psi_L^j|0>
    aR = np.array([V.conj().T @ (Rj @ g) for Rj in R])
    weight = np.mean(np.abs(aL) ** 2, axis=0)
    ts = np.linspace(0, 60, 1201)
    GLR = np.array([np.mean([np.sum(np.conj(aR[j]) * aL[j] * np.exp(-1j * w * t)) for j in range(N)]) for t in ts])
    GLL = np.array([np.mean([np.sum(np.abs(aL[j]) ** 2 * np.exp(-1j * w * t)) for j in range(N)]) for t in ts])
    # main peaks of the single-fermion spectral weight
    order = np.argsort(-weight)[:12]
    print("ground energy", E[0], "top excitations (energy, weight):")
    for i in sorted(order, key=lambda i: w[i]): print("  %.4f  %.4f" % (w[i], weight[i]))
    np.savez("../figures/data_mq_ed.npz", w=w, weight=weight, t=ts, GLR=GLR, GLL=GLL)
