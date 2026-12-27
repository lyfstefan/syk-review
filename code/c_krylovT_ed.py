"""Thermal (Wightman) Lanczos coefficients of psi_1 in q=4 SYK at finite N from exact diagonalization.

Inner product (A|B) = Tr[rho^{1/2} A^+ rho^{1/2} B].  In the energy eigenbasis the Liouvillian is diagonal,
(L O)_{mn} = (E_m - E_n) O_{mn}, and (O|f(L)|O) = sum_{mn} |O_mn|^2 e^{-beta(E_m+E_n)/2} f(E_m - E_n)/Z.
The Lanczos coefficients are therefore the recurrence coefficients of the discrete measure with nodes E_m - E_n and
weights |<m|psi_1|n>|^2 e^{-beta(E_m+E_n)/2}; they are computed with the Stieltjes recurrence of c_krylovT_lib
(the same routine as at large N).  psi_1 changes fermion parity, so only odd<-even matrix elements and their conjugates appear.

Memory: N=24 -> parity blocks of dimension 2048, 2*2048^2 = 8.4e6 nodes (0.07 GB per vector).
Check printed: the second moment at beta=0, b_1^2 = (J^2/4) binom(N-1,3) 3!/N^3 on average, and the sum rule sum |psi_mn|^2 = D/2.
Output: ../figures/data_c_krylovT_ed.npz
"""
import numpy as np
from math import comb
from ed_syk import SYKED
from c_krylovT_lib import stieltjes

BETAS = [0.0, 2.0, 5.0, 10.0, 20.0]


def one_sample(N, rng, nmax):
    ed = SYKED(N, 4)
    Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
    E, V = [], []
    for s in (0, 1):
        H = ed.hamiltonian_block(Js, s)
        if np.allclose(H.imag, 0):
            H = H.real
        e, v = np.linalg.eigh(H); E.append(e); V.append(v)
    idx0, idx1 = ed.sectors
    P = np.zeros((len(idx1), len(idx0)))
    P[ed.pos[idx0 ^ 1], np.arange(len(idx0))] = 1 / np.sqrt(2)          # psi_1 = X_0/sqrt2: even -> odd
    A2 = np.abs(V[1].conj().T @ P @ V[0]) ** 2                            # |<odd m|psi_1|even n>|^2
    sumrule = A2.sum() / len(idx0)                                         # = 1/2
    E0 = min(E[0][0], E[1][0])
    om = (E[1][:, None] - E[0][None, :]).ravel()
    x = np.concatenate([om, -om])
    out = {}
    for beta in BETAS:
        wt = (A2 * np.exp(-0.5 * beta * ((E[1][:, None] - E0) + (E[0][None, :] - E0)))).ravel()
        out[beta] = stieltjes(x, np.concatenate([wt, wt]), nmax)
    W = max(E[0][-1], E[1][-1]) - E0
    return out, sumrule, W, E0


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    res = {}
    for N, R, nmax in [(16, 16, 60), (20, 8, 60), (24, 4, 60)]:
        acc = {b: [] for b in BETAS}; Ws = []; E0s = []
        for r in range(R):
            o, sr, W, E0 = one_sample(N, rng, nmax)
            for b in BETAS:
                acc[b].append(o[b])
            Ws.append(W); E0s.append(E0)
        b1sq = np.mean([a[0] ** 2 for a in acc[0.0]])
        print(f"N={N}: {R} samples, sum rule {sr:.12f}; <b_1^2>(beta=0) = {b1sq:.5f} vs (1/4) C(N-1,3) 3!/N^3 = {0.25*comb(N-1,3)*6/N**3:.5f};"
              f" bandwidth W = {np.mean(Ws):.3f}, E0 = {np.mean(E0s):.3f}", flush=True)
        for b in BETAS:
            a = np.array(acc[b]); res[f"b_{N}_{b}"] = a.mean(0); res[f"s_{N}_{b}"] = a.std(0)
            print(f"   beta={b:5.1f}: b_n = {np.round(a.mean(0)[:10], 4)} ... plateau(n=40..60) = {a.mean(0)[39:].mean():.4f}; rel. sample spread of b_1..b_4: {np.round(a.std(0)[:4]/a.mean(0)[:4], 3)}", flush=True)
        res[f"W_{N}"] = np.mean(Ws); res[f"E0_{N}"] = np.mean(E0s)
    np.savez("../figures/data_c_krylovT_ed.npz", betas=np.array(BETAS), **res)
