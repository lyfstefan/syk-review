"""Zero-dimensional Yukawa-SYK model (Wang 2020), normal state at half filling.

Conventions of Chapter (Yukawa-SYK): G(tau) = <T c(tau) c^+> (free: +sgn/2),
  G(i w) = -1/(i w + Sigma(i w)),   D(i W) = 1/(W^2 + m0^2 + Pi(i W)),
  Sigma(tau) = w0^3 D(tau) G(tau),   Pi(tau) = 2 w0^3 (M/N) G(tau) G(-tau) = -2 w0^3 (M/N) G(tau) G(beta - tau).
"""
import numpy as np


class YSYK:
    def __init__(self, beta, ratio=1.0, w0=1.0, m0=1.0, M=2**14):
        self.beta, self.r, self.w0, self.m0, self.M = beta, ratio, w0, m0, M
        self.dt = beta / M
        self.tau = (np.arange(M) + 0.5) * self.dt
        n = np.arange(-M // 2, M // 2)
        self.wf = (2 * n + 1) * np.pi / beta          # fermionic
        self.wb = 2 * n * np.pi / beta                # bosonic
        k = np.arange(M)
        self.phf = np.exp(1j * np.pi * (k + 0.5) / M)  # extra phase for fermions

    # generic transforms on the midpoint grid: X(i nu) = int_0^beta e^{i nu tau} X(tau)
    def t2w(self, f, ferm):
        M = self.M
        g = f * (self.phf if ferm else 1.0)
        F = np.fft.fft(g)                  # sum_k g_k e^{-2 pi i m k/M}
        F = np.conj(np.fft.fft(np.conj(g)))  # sum_k g_k e^{+2 pi i m k/M}
        m = np.arange(-M // 2, M // 2)
        F = F[m % M] * np.exp(1j * np.pi * m / M) * self.dt  # tau_k = (k+1/2) dt
        return F

    def w2t(self, F, ferm):
        M = self.M
        m = np.arange(-M // 2, M // 2)
        nu = self.wf if ferm else self.wb
        # X(tau_k) = (1/beta) sum_m e^{-i nu_m tau_k} F_m
        A = np.zeros(M, dtype=complex); A[m % M] = F * np.exp(-1j * np.pi * m / M)
        X = np.fft.fft(A)                  # sum_m A_m e^{-2 pi i m k/M}
        if ferm:
            X = X * np.conj(self.phf)
        return X / self.beta

    def solve(self, tol=1e-10, maxiter=5000, x=0.5, G0=None, D0=None):
        b, w0, m0, r = self.beta, self.w0, self.m0, self.r
        iw = 1j * self.wf; W2 = self.wb**2
        Gt = 0.5 * np.ones(self.M) if G0 is None else G0.copy()
        Dref = np.cosh(m0 * (b / 2 - self.tau)) / (2 * m0 * np.sinh(m0 * b / 2))
        Dt = Dref.copy() if D0 is None else D0.copy()
        Gw = self.t2w(Gt, True); dold = np.inf
        Pw = self.t2w(-2 * w0**3 * r * Gt * Gt[::-1], False).real
        for it in range(maxiter):
            St = w0**3 * Dt * Gt
            Pt = -2 * w0**3 * r * Gt * Gt[::-1]
            Sw = self.t2w(St, True); Pn = self.t2w(Pt, False).real
            Gn = -1.0 / (iw + Sw)
            Gm = (1 - x) * Gw + x * Gn
            Pw = (1 - x) * Pw + x * Pn
            d = np.sum(np.abs(Gm - Gw) ** 2) / b**2
            if d > dold: x = max(0.7 * x, 0.02)
            dold = d; Gw = Gm
            den = np.maximum(W2 + m0**2 + Pw, 1e-6 * m0**2 + W2)
            Dw = 1.0 / den
            Gt = (0.5 + self.w2t(Gw + 1.0 / iw, True)).real     # free part -1/(i w) <-> +1/2
            Dt = (Dref + self.w2t(Dw - 1.0 / (W2 + m0**2), False)).real
            if d < tol**2: break
        self.Gt, self.Dt, self.Gw, self.Dw, self.Pw, self.iters = Gt, Dt, Gw, Dw, Pw, it
        return Gt, Dt

    def mass2(self):
        return 1.0 / self.Dw[self.M // 2].real   # W = 0


def anneal(betas, ratio=1.0, M=2**14, **kw):
    G = D = None; sp = None
    for b in betas:
        s = YSYK(b, ratio=ratio, M=M, **kw)
        if G is not None:
            x0 = sp.tau / sp.beta; x1 = s.tau / s.beta
            G = np.interp(x1, x0, G); D = np.interp(x1, x0, D)
        G, D = s.solve(G0=G, D0=D, x=0.3); sp = s
    return s


if __name__ == "__main__":
    import sys
    # free checks
    s = YSYK(10.0, M=2**10)
    Gt = 0.5 * np.ones(s.M); print("ferm roundtrip", np.max(np.abs(s.w2t(s.t2w(Gt, True), True) - Gt)))
    Dref = np.cosh(s.m0 * (5 - s.tau)) / (2 * s.m0 * np.sinh(s.m0 * 5))
    Dw = s.t2w(Dref, False); print("boson FT", np.max(np.abs(Dw - 1 / (s.wb**2 + 1))))
