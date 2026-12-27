"""Which coupling ensembles generate pairing: exact disorder average of the second-order high-temperature pair correlation
    P = (1/N) sum_{m != n} <c^+_{m up} c^+_{m dn} c_{n dn} c_{n up}> = (beta^2/2) E[Tr(H^2 O)]/D + O(beta^3)
for H = sum_T J_T X_T, X_{ij;kl} = sum_{s s'} c^+_{i s} c^+_{j s'} c_{k s'} c_{l s}, at finite N (no sampling: E[H^2] is a sum over index tuples).
Ensembles (v = <|J_T|^2> = J^2/(8 N^3)):
  complex:  H = sqrt(v) sum_T (g_T X_T + g_T^* X_T^+)            ->  E[H^2] = v sum_T (X_T X_T^+ + X_T^+ X_T)
  real, eta = +-1:  H = sqrt(v/2) sum_T g_T [(X_T +- X_{RT}) + h.c.],  R(ij;kl) = (ik;jl)   ->  E[H^2] = (v/2) sum_T [(X_T +- X_RT) + h.c.]^2
Large-N prediction from the anomalous melon: P = eta (beta J)^2/64, i.e. p = P/(beta J)^2 -> +1/64, -1/64 (eta = +-1), 0 (complex).
Output: figures/data_c_scsyk_ensemble.npz"""
import numpy as np, scipy.sparse as sp, itertools, sys, time

def ops(N):
    n = 2 * N; D = 2**n
    c = []
    for a in range(n):                       # mode a = 2*orbital + spin, Jordan-Wigner
        idx = np.arange(D); occ = (idx >> a) & 1
        sign = np.ones(D)
        par = np.zeros(D, dtype=int)
        for b in range(a): par += (idx >> b) & 1
        sign = 1 - 2 * (par & 1)
        rows = idx[occ == 1] ^ (1 << a); cols = idx[occ == 1]
        c.append(sp.csr_matrix((sign[occ == 1].astype(float), (rows, cols)), shape=(D, D)))
    return c

def run(N):
    c = ops(N); cd = [x.T.tocsr() for x in c]; D = 2 ** (2 * N)
    hop = {}                                  # O_{il} = sum_s c^+_{i s} c_{l s}
    for i in range(N):
        for l in range(N):
            hop[i, l] = cd[2 * i] @ c[2 * l] + cd[2 * i + 1] @ c[2 * l + 1]
    def X(i, j, k, l):                        # sum_{s s'} c^+_{is} c^+_{js'} c_{ks'} c_{ls} = O_il O_jk - delta_{jl} O_ik
        M = hop[i, l] @ hop[j, k]
        if j == l: M = M - hop[i, k]
        return M
    b = [c[2 * m + 1] @ c[2 * m] for m in range(N)]            # b_m = c_{m dn} c_{m up}
    O = sum(b[m].T @ b[n] for m in range(N) for n in range(N) if m != n) / N
    OT = O.T.tocsr()
    tr = lambda A, B: (A @ B).multiply(OT).sum()                # Tr(A B O)
    Ac = Ap = Am = 0.0
    for i, j, k, l in itertools.product(range(N), repeat=4):
        x = X(i, j, k, l); xd = x.T.tocsr()
        Ac += tr(x, xd) + tr(xd, x)
        xr = X(i, k, j, l)
        yp = x + xr; yp = yp + yp.T; ym = x - xr; ym = ym + ym.T
        Ap += 0.5 * tr(yp, yp); Am += 0.5 * tr(ym, ym)
    f = 1.0 / (16 * N**3) / D                                    # p = P/(beta J)^2 = (1/2) v A / (J^2 D) = A/(16 N^3 D)
    return N, Ac * f, Ap * f, Am * f

if __name__ == "__main__":
    out = []
    for N in [int(a) for a in sys.argv[1:]] or [3, 4, 5, 6]:
        t = time.time(); r = run(N); out.append(r)
        print(f"N={r[0]}: p_complex = {r[1]:+.6f}   p(eta=+1) = {r[2]:+.6f}   p(eta=-1) = {r[3]:+.6f}   [p(+)-p(-)]/2 = {(r[2]-r[3])/2:+.6f} (1/64 = {1/64:.6f})   [p(+)+p(-)]/2 = {(r[2]+r[3])/2:+.6f}   {time.time()-t:.0f}s", flush=True)
    np.savez("../figures/data_c_scsyk_ensemble.npz", res=np.array(out))
