"""Exact diagonalization of (i) sparse SYK and (ii) non-Hermitian SYK (complex couplings).

Sparse: each of the C(N,4) terms is kept with probability p = kN / C(N,4) (kN terms on average, k per Majorana)
and its variance is divided by p.  We report <r~> in the middle half of the spectrum.
Non-Hermitian: J_I = (a + i b)/sqrt2 with a,b Gaussian; complex spacing ratio z = (l_NN - l)/(l_NNN - l).
References are sampled directly: Poisson points in a disk and Ginibre matrices.
"""
import numpy as np
from math import comb
from ed_syk import SYKED

rng = np.random.default_rng(5)

def rtilde(E):
    s = np.diff(E); r = s[1:] / s[:-1]
    return np.mean(np.minimum(r, 1 / r))

def sparse_run(N, ks, R):
    ed = SYKED(N); nterm = len(ed.terms); out = {}
    for k in ks:
        vals = []
        for _ in range(R):
            if k is None:
                keep = np.ones(nterm, bool); p = 1.0
            else:
                p = min(1.0, k * N / nterm); keep = rng.random(nterm) < p
            Js = np.where(keep, rng.normal(scale=np.sqrt(ed.var / p), size=nterm), 0.0)
            H = ed.hamiltonian_block(Js, 0)
            H = H.real if np.allclose(H.imag, 0) else H
            E = np.linalg.eigvalsh(H)
            if N % 8 == 4: E = E[::2]                       # Kramers pairs
            D = len(E); E = E[D // 4: 3 * D // 4]
            vals.append(rtilde(E))
        out[k] = (np.mean(vals), np.std(vals) / np.sqrt(R))
    return out

def zstats(lam, bulk=0.7):
    lam = np.asarray(lam); rmax = np.max(np.abs(lam - lam.mean()))
    sel = np.abs(lam - lam.mean()) < bulk * rmax
    zs = []
    for i in np.where(sel)[0]:
        d = np.abs(lam - lam[i]); d[i] = np.inf
        j1, j2 = np.argsort(d)[:2]
        zs.append((lam[j1] - lam[i]) / (lam[j2] - lam[i]))
    zs = np.array(zs)
    return np.mean(np.abs(zs)), np.mean(np.cos(np.angle(zs)))

if __name__ == "__main__":
    print("== sparse SYK: <r~> (middle half), N, k = terms per Majorana; None = dense")
    for N, R in ((20, 40), (22, 40), (24, 10)):
        res = sparse_run(N, (0.25, 0.5, 1, 2, 4, None), R)
        print(N, {k: (round(m, 4), round(e, 4)) for k, (m, e) in res.items()}, flush=True)
    print("== references for complex spacing ratios")
    pz = [zstats(np.sqrt(rng.random(3000)) * np.exp(2j * np.pi * rng.random(3000))) for _ in range(4)]
    print("Poisson (disk):", np.round(np.mean(pz, axis=0), 4))
    gz = [zstats(np.linalg.eigvals((rng.normal(size=(1500, 1500)) + 1j * rng.normal(size=(1500, 1500))) / np.sqrt(2))) for _ in range(2)]
    print("Ginibre (GinUE):", np.round(np.mean(gz, axis=0), 4))
    print("== non-Hermitian SYK, even-parity sector")
    for N, R in ((14, 20), (16, 12), (18, 6), (20, 3), (22, 1)):
        ed = SYKED(N); st = []
        for _ in range(R):
            Js = (rng.normal(size=len(ed.terms)) + 1j * rng.normal(size=len(ed.terms))) * np.sqrt(ed.var / 2)
            lam = np.linalg.eigvals(ed.hamiltonian_block(Js, 0))
            st.append(zstats(lam))
        print(N, N % 8, np.round(np.mean(st, axis=0), 4), flush=True)
