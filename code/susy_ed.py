"""Exact diagonalization of N=1 and N=2 supersymmetric SYK (hat q = 3).

N=1: Q = i sum_{i<j<k} C_ijk psi_i psi_j psi_k, <C^2> = 2J/N^2, H = Q^2  (Majoranas, {psi,psi}=delta).
N=2: Q = sum_{i<j<k} C_ijk c_i^+ c_j^+ c_k^+, complex Gaussian <|C|^2> = 2J/N^2, H = {Q, Q^+};
     H conserves the fermion number F, and zero-energy (BPS) states are counted in each F sector.
"""
import itertools, sys
import numpy as np
import scipy.sparse as sp

X = sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
Y = sp.csr_matrix(np.array([[0, -1j], [1j, 0]]))
Z = sp.csr_matrix(np.diag([1.0 + 0j, -1.0]))
I2 = sp.identity(2, dtype=complex, format="csr")


def kron_list(ops):
    out = ops[0]
    for o in ops[1:]:
        out = sp.kron(out, o, format="csr")
    return out


def jw_ops(n):
    """annihilation operators c_k (k=0..n-1) with Jordan-Wigner strings."""
    lower = sp.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))  # |1> -> |0>
    cs = []
    for k in range(n):
        cs.append(kron_list([Z] * k + [lower] + [I2] * (n - k - 1)))
    return cs


def n1_ground(N, rng, J=1.0):
    n = N // 2
    cs = jw_ops(n)
    psi = []
    for c in cs:
        psi += [(c + c.getH()) / np.sqrt(2), (c - c.getH()) / (1j * np.sqrt(2))]
    Q = sp.csr_matrix((2**n, 2**n), dtype=complex)
    for (i, j, k) in itertools.combinations(range(N), 3):
        Q = Q + rng.normal(scale=np.sqrt(2 * J / N**2)) * (psi[i] @ psi[j] @ psi[k])
    Q = 1j * Q
    H = (Q @ Q).toarray()
    E = np.linalg.eigvalsh(H)
    return E


def n2_bps(n, rng, J=1.0, tol=1e-9):
    cs = jw_ops(n); cd = [c.getH() for c in cs]
    Q = sp.csr_matrix((2**n, 2**n), dtype=complex)
    s = np.sqrt(2 * J / n**2 / 2)
    for (i, j, k) in itertools.combinations(range(n), 3):
        C = rng.normal(scale=s) + 1j * rng.normal(scale=s)
        Q = Q + C * (cd[i] @ cd[j] @ cd[k])
    H = (Q @ Q.getH() + Q.getH() @ Q).tocsr()
    occ = np.array([bin(x).count("1") for x in range(2**n)])
    counts = {}
    gaps = {}
    for F in range(n + 1):
        idx = np.where(occ == F)[0]
        h = H[idx][:, idx].toarray()
        e = np.linalg.eigvalsh(h)
        z = int(np.sum(e < tol * max(1, np.abs(e).max())))
        if z: counts[F] = z
        nz = e[e >= tol * max(1, np.abs(e).max())]
        gaps[F] = nz.min() if len(nz) else np.nan
    return counts, gaps


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    if sys.argv[1] == "n2":
        for n in range(5, 15):
            counts, gaps = n2_bps(n, rng)
            tot = sum(counts.values())
            print(n, tot, counts, "3^{n/2}=%.1f" % 3 ** (n / 2),
                  "min gap in BPS sectors", min(gaps[F] for F in counts) if counts else None, flush=True)
    else:
        for N in range(10, 25, 2):
            R = 20 if N <= 18 else 5
            e0 = []; e1 = []
            for r in range(R):
                E = n1_ground(N, rng); e0.append(E[0]); e1.append(E[1])
            print(N, np.mean(e0), np.median(e0), np.mean(e1), flush=True)
