"""Lanczos coefficients of the operator psi_1 at infinite temperature, from exact diagonalization.

In the energy eigenbasis the Liouvillian L O = [H, O] is diagonal, (L O)_{mn} = (E_m - E_n) O_{mn}, so the
operator Lanczos algorithm is an ordinary Lanczos iteration with a diagonal matrix on vectors of length D^2,
with the infinite-temperature inner product (A|B) = Tr(A^+ B)/D.
"""
import numpy as np
from ed_syk import SYKED


def lanczos_bn(N, nmax, rng):
    ed = SYKED(N, 4)
    Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
    E, V = [], []
    for s in (0, 1):
        H = ed.hamiltonian_block(Js, s)
        e, v = np.linalg.eigh(H); E.append(e); V.append(v)
    # psi_1 = X_0 / sqrt2 maps x -> x ^ 1 (changes parity); matrix from sector 0 to sector 1
    idx0, idx1 = ed.sectors
    P = np.zeros((len(idx1), len(idx0)))
    P[ed.pos[idx0 ^ 1], np.arange(len(idx0))] = 1 / np.sqrt(2)
    A = V[1].conj().T @ P @ V[0]           # <odd m| psi |even n>
    # full operator psi in eigenbasis has blocks A (odd<-even) and A^+ (even<-odd)
    w1 = (E[1][:, None] - E[0][None, :]).ravel()
    w2 = (E[0][:, None] - E[1][None, :]).ravel()
    w = np.concatenate([w1, w2]); o = np.concatenate([A.ravel(), A.conj().T.ravel()])
    D = len(E[0]) + len(E[1])
    ip = lambda a, b: np.vdot(a, b).real / D
    o = o / np.sqrt(ip(o, o)); prev = np.zeros_like(o); b = 0.0; bs = []
    for n in range(nmax):
        a = w * o - b * prev
        b = np.sqrt(ip(a, a)); bs.append(b)
        prev, o = o, a / b
    return np.array(bs)


if __name__ == "__main__":
    rng = np.random.default_rng(2)
    out = {}
    for N, R, nmax in [(16, 8, 60), (20, 4, 60), (24, 2, 60)]:
        B = np.mean([lanczos_bn(N, nmax, rng) for _ in range(R)], axis=0)
        out[f"b{N}"] = B
        print(N, np.round(B[:12], 4), flush=True)
    np.savez("../figures/data_krylov.npz", **out)
