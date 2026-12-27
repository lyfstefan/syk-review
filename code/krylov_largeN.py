"""Exact large-N Lanczos coefficients of psi at infinite temperature for q=4 SYK.

At beta=0 the autocorrelation C(t)=2<psi(t)psi(0)> obeys C'(t) = -(J^2/4) int_0^t C(t-s)^3 C(s) ds, C(0)=1
(J=1).  Its Taylor coefficients are computed exactly with rational arithmetic, the moments are
mu_2k = (-1)^k C^(2k)(0), and the Lanczos coefficients follow from the moments (exact recursion).
"""
from fractions import Fraction as Fr
from math import comb
import numpy as np


def taylor(K):
    c = [Fr(1)] + [Fr(0)] * K
    def egf_prod(a, b, n):
        return sum(comb(n, j) * a[j] * b[n - j] for j in range(n + 1))
    for k in range(1, K + 1):
        # C' coefficients: c[k] = -(1/4) * d_{k-2} with d_n = sum_{j+l=n} (C^3)_j c_l  (ordinary conv of egf coeffs)
        if k == 1:
            c[1] = Fr(0); continue
        n = k - 2
        C2 = [egf_prod(c, c, m) for m in range(n + 1)]
        C3 = [egf_prod(C2, c, m) for m in range(n + 1)]
        d = sum(C3[j] * c[n - j] for j in range(n + 1))
        c[k] = -Fr(1, 4) * d
    return c


def lanczos(mu, nmax):
    """b_n from even moments mu[k]=mu_{2k} (mu[0]=1), via monic orthogonal polynomials (exact)."""
    M = [mu[j // 2] if j % 2 == 0 else Fr(0) for j in range(2 * len(mu))]
    def ip(p, r):
        return sum(pi * rj * M[i + j] for i, pi in enumerate(p) for j, rj in enumerate(r) if pi and rj)
    Pm, P = [Fr(0)], [Fr(1)]
    nP = ip(P, P); out = []; b2 = Fr(0)
    for n in range(nmax):
        Q = [Fr(0)] + P                                  # x P
        for i, v in enumerate(Pm):
            Q[i] -= b2 * v
        nQ = ip(Q, Q)
        b2 = nQ / nP; out.append(b2)
        Pm, P, nP = P, Q, nQ
    return [float(x) ** 0.5 for x in out]


if __name__ == "__main__":
    K = 44
    c = taylor(K)
    mu = [(-1) ** k * c[2 * k] for k in range(K // 2 + 1)]
    print("moments", [float(m) for m in mu[:6]])
    b = lanczos(mu, K // 2 - 1)
    print(np.round(b, 4))
    np.save("../figures/data_krylov_largeN.npy", np.array(b))
