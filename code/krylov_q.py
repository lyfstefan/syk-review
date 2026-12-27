"""Exact infinite-temperature Lanczos coefficients and Lyapunov exponents for general q (J=1 units, then in units of calJ).
C'(t) = -(2 calJ^2/q) int_0^t C(t-s)^{q-1} C(s) ds,  calJ^2 = q J^2 / 2^{q-1}."""
from fractions import Fraction as Fr
from math import comb
import numpy as np
from scipy.optimize import brentq
from krylov_largeN import lanczos
from lyapunov import kernel_eig


def taylor_q(K, q):
    a = Fr(2, q)                      # 2 calJ^2/q with calJ = 1
    c = [Fr(1)] + [Fr(0)] * K
    def prod(x, y, m): return sum(comb(m, j) * x[j] * y[m - j] for j in range(m + 1))
    for k in range(2, K + 1):
        n = k - 2
        P = c[:n + 1]
        for _ in range(q - 2):
            P = [prod(P, c, m) for m in range(n + 1)]
        d = sum(P[j] * c[n - j] for j in range(n + 1))
        c[k] = -a * d
    return c


def autocorr_q(q, tmax, dt):
    n = int(round(tmax / dt)) + 1; a = 2.0 / q
    C = np.ones(n); dC = np.zeros(n)
    for k in range(1, n):
        C[k] = C[k - 1] + dt * dC[k - 1]
        for _ in range(2):
            p = C[:k + 1] ** (q - 1)
            conv = np.dot(p[k::-1], C[:k + 1]) * dt - 0.5 * dt * (p[k] * C[0] + p[0] * C[k])
            dC[k] = -a * conv; C[k] = C[k - 1] + 0.5 * dt * (dC[k - 1] + dC[k])
    return np.arange(n) * dt, C


if __name__ == "__main__":
    for q in [4, 6, 8, 12]:
        c = taylor_q(36, q); mu = [(-1) ** k * c[2 * k] for k in range(19)]
        b = np.array(lanczos(mu, 17)); alpha = np.mean(np.diff(b)[-4:])
        t, C = autocorr_q(q, 30.0, 0.0025)
        # kernel in calJ units: J^2 (q-1) -> with J^2 = 2^{q-1}/q calJ^2 ; G_lr = C/2
        Jsq = 2.0 ** (q - 1) / q
        tg = np.linspace(-15, 15, 601); Ct = np.interp(np.abs(tg), t, C)
        f = lambda lam: kernel_eig(lam, tg, Ct, Ct / 2, J=np.sqrt(Jsq), q=q) - 1.0
        lam = brentq(f, 0.2, 3.0, xtol=1e-7)
        print(q, "b1..b4", np.round(b[:4], 4), "alpha/calJ", round(alpha, 4), "lambda/calJ", round(lam, 4), "ratio", round(lam / (2 * alpha), 4), flush=True)
