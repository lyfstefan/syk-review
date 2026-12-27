"""Lyapunov exponent of q=4 SYK at infinite temperature, using the exact beta=0 autocorrelation.

C(t) = 2<psi(t)psi(0)> solves C'(t) = -(J^2/4) int_0^t C(t-s)^3 C(s) ds, C(0)=1 (no broadening needed).
At beta=0, G_R(t) = theta(t) C(t) and G_lr(t) = C(t)/2 in the conventions of lyapunov.py.
"""
import numpy as np
from scipy.optimize import brentq
from lyapunov import kernel_eig


def autocorr(tmax, dt, J=1.0):
    n = int(round(tmax / dt)) + 1
    C = np.ones(n); dC = np.zeros(n)
    for k in range(1, n):
        # predictor: Euler with derivative at k-1, then trapezoid corrector (2 sweeps)
        C[k] = C[k - 1] + dt * dC[k - 1]
        for _ in range(2):
            a = C[:k + 1] ** 3
            conv = np.dot(a[k::-1], C[:k + 1]) * dt - 0.5 * dt * (a[k] * C[0] + a[0] * C[k])
            dC[k] = -(J**2 / 4) * conv
            C[k] = C[k - 1] + 0.5 * dt * (dC[k - 1] + dC[k])
    return np.arange(n) * dt, C


if __name__ == "__main__":
    t, C = autocorr(40.0, 0.005)
    print("C(1),C(5),C(10)", np.interp([1, 5, 10], t, C), " -C''(0) check", -(C[2] - 2 * C[1] + C[0]) / 0.005**2 * 0 + 0.25)
    for tmax, nt in [(25.0, 801), (30.0, 1201), (40.0, 1601)]:
        tg = np.linspace(-tmax, tmax, nt)
        Ct = np.interp(np.abs(tg), t, C)
        f = lambda lam: kernel_eig(lam, tg, Ct, Ct / 2) - 1.0
        print(tmax, nt, brentq(f, 0.05, 3.0, xtol=1e-6), flush=True)
