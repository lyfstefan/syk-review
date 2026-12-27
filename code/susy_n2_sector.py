"""N=2 SYK (hat q = 3) built sector by sector with bit operations, to avoid full 2^n operators.
Q = sum_{i<j<k} C_ijk c+_i c+_j c+_k maps F -> F+3; H|_F = Q_F^+ Q_F + Q_{F-3} Q_{F-3}^+ with Q_F the block F -> F+3."""
import itertools, numpy as np
import scipy.sparse as sp
from csyk_sector import popc

def sector_states(n, F):
    st = np.array([s for s in range(1 << n) if bin(s).count("1") == F], dtype=np.int64)
    idx = -np.ones(1 << n, dtype=np.int64); idx[st] = np.arange(len(st)); return st, idx

def Q_block(n, F, C, cache):
    """sparse matrix of Q from sector F to F+3"""
    s0, i0 = cache(F); s1, i1 = cache(F + 3); rows, cols, vals = [], [], []
    for (i, j, k), c in C.items():
        m = (1 << i) | (1 << j) | (1 << k); ok = (s0 & m) == 0
        st = s0[ok]; col = np.where(ok)[0]
        g = (-1.0) ** popc(st & ((1 << k) - 1)); st = st | (1 << k)          # c+_k first
        g = g * (-1.0) ** popc(st & ((1 << j) - 1)); st = st | (1 << j)
        g = g * (-1.0) ** popc(st & ((1 << i) - 1)); st = st | (1 << i)
        rows.append(i1[st]); cols.append(col); vals.append(c * g)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(s1), len(s0)))

def n2_spectra(n, rng, J=1.0, tol=1e-9):
    s = np.sqrt(2 * J / n**2 / 2)
    C = {t: rng.normal(scale=s) + 1j * rng.normal(scale=s) for t in itertools.combinations(range(n), 3)}
    memo = {}
    cache = lambda F: memo.setdefault(F, sector_states(n, F))
    Qb = {F: Q_block(n, F, C, cache) for F in range(0, n - 2)}
    counts, gaps = {}, {}
    for F in range(n + 1):
        D = len(cache(F)[0]); H = np.zeros((D, D), complex)         # dense accumulation: sparse x sparse products fill in and cost more memory
        if F in Qb: H += (Qb[F].getH() @ Qb[F].toarray())
        if F - 3 in Qb: H += (Qb[F - 3] @ Qb[F - 3].getH().toarray())
        e = np.linalg.eigvalsh(H); del H; thr = tol * max(1, np.abs(e).max())
        z = int(np.sum(e < thr))
        if z: counts[F] = z
        nz = e[e >= thr]; gaps[F] = nz.min() if len(nz) else np.nan
    return counts, gaps

if __name__ == "__main__":
    from susy_ed import n2_bps
    for n in (6, 8, 9):
        c1, g1 = n2_spectra(n, np.random.default_rng(5)); c2, g2 = n2_bps(n, np.random.default_rng(5))
        print(n, c1, c2, {F: (round(g1[F], 6), round(g2[F], 6)) for F in c1})
