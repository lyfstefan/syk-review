"""Lyapunov exponent of the q=4 SYK model at finite coupling from the retarded kernel.

Ansatz F(t1,t2) = exp(lam (t1+t2)/2) f(t1-t2) turns F = K_R F into
  f(t) = J^2 (q-1) int du P_lam(u) G_lr(t-u)^{q-2} f(t-u),
  P_lam(u) = int ds g(s) g(s-u),  g(s) = theta(s) G_R(s) exp(-lam s/2),
with G_R(t) = theta(t) <{psi(t),psi(0)}> = theta(t) int dw A(w) cos(w t)
and  G_lr(t) = <psi(t - i beta/2) psi(0)> = int dw A(w) cos(w t) / (2 cosh(beta w/2)).
lam_L is the value of lam for which the largest eigenvalue of the kernel equals one.
"""
import numpy as np
from scipy.optimize import brentq
from realfreq_solver import solve

def kernel_eig(lam, tg, GR, Glr, J=1.0, q=4):
    dt = tg[1] - tg[0]
    g = np.where(tg >= 0, GR * np.exp(-lam * tg / 2), 0.0)
    g = np.where(np.isclose(tg, 0.0), 0.5 * g, g)   # theta(0)=1/2: trapezoid weight, O(dt^2) error
    # P(u) = int ds g(s) g(s-u), evaluated on the same grid by correlation
    P = np.correlate(g, g, mode='same') * dt     # P[k] ~ P(u_k), u symmetric grid
    n = len(tg)
    # matrix M[i,j] = J^2 (q-1) P(t_i - t_j) G_lr(t_j)^{q-2} dt
    idx = np.arange(n)
    D = idx[:, None] - idx[None, :] + n // 2
    D = np.clip(D, 0, n - 1)
    M = J**2 * (q - 1) * P[D] * (Glr[None, :] ** (q - 2)) * dt
    return np.max(np.linalg.eigvals(M).real)

def lyapunov(T, J=1.0, q=4, tmax=None, nt=801):
    w, A, it, d = solve(T, q=q, J=J)
    beta = 1 / T
    if tmax is None:
        tmax = min(12 * beta, 60.0) if T < 1 else 30.0
    tg = np.linspace(-tmax, tmax, nt)
    dw = w[1] - w[0]
    C = np.cos(np.outer(tg, w))
    GR = (C @ A) * dw
    Glr = (C @ (A / (2 * np.cosh(np.clip(beta * w / 2, -300, 300))))) * dw
    f = lambda lam: kernel_eig(lam, tg, GR, Glr, J, q) - 1.0
    lo, hi = 1e-4, 2 * np.pi * T * 1.2 + 0.5
    if f(lo) < 0:
        return 0.0
    return brentq(f, lo, hi, xtol=1e-5)

if __name__ == "__main__":
    out = []
    for T in [2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.04, 0.025]:
        lam = lyapunov(T)
        out.append((T, lam)); print(T, 1 / T, lam, lam / (2 * np.pi * T), flush=True)
    np.save("../figures/data_lyapunov_q4.npy", np.array(out))
