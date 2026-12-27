"""Exact diagonalization of the Klebanov-Tarnopolsky O(N)^3 tensor model, H = (g/4) psi^{a1b1c1} psi^{a1b2c2} psi^{a2b1c2} psi^{a2b2c1},
for N = 2 (8 Majoranas) and N = 3 (27 Majoranas plus one spectator to make the Fock space well defined).
Also builds the O(N) generators Q_i^{aa'} = (i/2) sum [psi^{a..}, psi^{a'..}] and their Casimirs to identify singlets."""
import itertools
import numpy as np
import scipy.sparse as sp
from ed_syk import majoranas, product

def pauli_matrix(a, b, ph, nq):
    """sparse matrix of ph * X^a Z^b on nq qubits (convention of ed_syk.py)"""
    x = np.arange(2**nq, dtype=np.int64)
    sign = 1 - 2 * (np.array([bin(v).count("1") for v in (x & b)]) % 2)
    return sp.csr_matrix((ph * sign, (x ^ a, x)), shape=(2**nq, 2**nq))

class Tensor:
    def __init__(self, N, g=1.0):
        self.N = N; nm = N**3; self.nmaj = nm + (nm % 2); self.nq = self.nmaj // 2
        self.mj = majoranas(self.nmaj)
        self.idx = {(a, b, c): (a * N + b) * N + c for a in range(N) for b in range(N) for c in range(N)}
        terms = {}
        for a1, a2, b1, b2, c1, c2 in itertools.product(range(N), repeat=6):
            ops = [self.idx[(a1, b1, c1)], self.idx[(a1, b2, c2)], self.idx[(a2, b1, c2)], self.idx[(a2, b2, c1)]]
            a, b, ph = product([self.mj[i] for i in ops])
            terms[(a, b)] = terms.get((a, b), 0) + g / 4 * ph
        self.H = sum(pauli_matrix(a, b, ph, self.nq) for (a, b), ph in terms.items() if abs(ph) > 1e-14)

    def generators(self, which):
        """Q^{aa'} for the O(N) acting on index position `which` (0, 1, 2)"""
        N = self.N; Qs = []
        for a, ap in itertools.combinations(range(N), 2):
            tot = {}
            for r in itertools.product(range(N), repeat=2):
                k1 = list(r); k1.insert(which, a); k2 = list(r); k2.insert(which, ap)
                i, j = self.idx[tuple(k1)], self.idx[tuple(k2)]
                for (x, y, s) in ((i, j, 1), (j, i, -1)):            # (i/2)[psi_i, psi_j] = (i/2)(psi_i psi_j - psi_j psi_i)
                    A, B, ph = product([self.mj[x], self.mj[y]])
                    tot[(A, B)] = tot.get((A, B), 0) + 0.5j * s * ph
            Qs.append(sum(pauli_matrix(A, B, ph, self.nq) for (A, B), ph in tot.items() if abs(ph) > 1e-14))
        return Qs

if __name__ == "__main__":
    import time
    for N in (2, 3):
        t0 = time.time(); T = Tensor(N); H = T.H
        print(f"N={N}: dim {H.shape[0]}, |H-H^+| = {abs(H - H.getH()).max():.1e}, Tr H/dim = {H.diagonal().sum().real / H.shape[0]:.3e}, "
              f"Tr H^2/dim = {(H @ H).diagonal().sum().real / H.shape[0]:.4f}", flush=True)
        Q = [T.generators(w) for w in range(3)]
        print("  max |[H,Q]| =", max(abs(H @ q - q @ H).max() for qs in Q for q in qs), flush=True)
        C = sum(q @ q for qs in Q for q in qs)
        E, V = np.linalg.eigh(H.toarray()); print("  E0 =", E[0], " E_max =", E[-1], f" {time.time()-t0:.0f}s", flush=True)
        Cv = np.real(np.einsum("ij,ij->j", V.conj(), C @ V))
        np.savez(f"../figures/data_tensor_N{N}.npz", E=E, C=Cv)
