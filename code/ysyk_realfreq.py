"""Real-frequency (Keldysh) solution of the zero-dimensional Yukawa-SYK model in the normal state at half filling.

Physical correlators: g>(t) = <c(t)c+>, g<(t) = <c+ c(t)>, d>(t) = <phi(t)phi>, d<(t) = d>(-t).
Spectral functions: A(w) = -Im G_R/pi (fermion), B(W) = -Im D_R/pi (boson, odd, >0 for W>0), with
  g>(w) = 2 pi A (1-f), g<(w) = 2 pi A f, d>(W) = 2 pi B (1+n_B), d<(W) = 2 pi B n_B.
Self-energies (continuation of Sigma(tau) = w0^3 D G, Pi(tau) = 2 w0^3 (M/N) G(tau) G(-tau) of ysyk_solver.py):
  s>(t) = w0^3 d>(t) g>(t),  s<(t) = w0^3 d<(t) g<(t),   rho_S = (s> + s<)/2pi,  Im Sigma_R = -pi rho_S,
  p>(t) = -2 w0^3 (M/N) g>(t) g<(-t),  p<(t) = p>(-t),   rho_P = (p> - p<)/2pi,  Im Pi_R = +pi rho_P,
  G_R = 1/(w - Sigma_R),  D_R = 1/(W^2 - m0^2 - Pi_R).
Frequency grid w_k = (k - n/2 + 1/2) dw avoids w = 0."""
import numpy as np


def hilbert_re(im):
    n = len(im); pad = np.zeros(2 * n); pad[:n] = im
    F = np.fft.fft(pad); h = -1j * np.sign(np.fft.fftfreq(2 * n))
    return -np.fft.ifft(F * h).real[:n]


class Grid:
    def __init__(self, wmax=40.0, n=2**16):
        self.n = n; self.dw = 2 * wmax / n
        k = np.arange(n); self.a0 = -n / 2 + 0.5; self.b0 = -n / 2
        self.w = (k + self.a0) * self.dw
        self.dt = 2 * np.pi / (n * self.dw); self.t = (k + self.b0) * self.dt
        self.pk = np.exp(-2j * np.pi * k * self.b0 / n); self.pj = np.exp(-2j * np.pi * self.a0 * k / n)
        self.c = np.exp(-2j * np.pi * self.a0 * self.b0 / n)

    def w2t(self, X):   # X(t_j) = (dw/2pi) sum_k X_k e^{-i w_k t_j}
        return self.dw / (2 * np.pi) * self.c * self.pj * np.fft.fft(X * self.pk)

    def t2w(self, Y):   # X_k = dt sum_j Y_j e^{+i w_k t_j}
        return self.dt * np.conj(self.c) * np.conj(self.pk) * np.fft.ifft(Y * np.conj(self.pj)) * self.n

    def rev(self, Y):   # Y(-t_j): t_j = (j - n/2) dt, so -t_j is index n - j (mod n)
        return np.roll(Y[::-1], 1)


def solve(T, r=1.0, w0=1.0, m0=1.0, grid=None, A=None, B=None, tol=1e-8, maxiter=4000, x=0.3, verbose=False):
    """Iterate on the self-energies (Sigma_R, Pi_R) with adaptive mixing; A and B are recomputed from the mixed self-energies."""
    g = grid or Grid(); w = g.w; dw = g.dw
    f = 0.5 * (1 - np.tanh(w / (2 * T))); nb = 0.5 / np.tanh(w / (2 * T)) - 0.5
    if A is None:
        A = np.exp(-w**2 / 2) / np.sqrt(2 * np.pi)
    if B is None:
        DR = 1.0 / ((w + 0.3j)**2 - m0**2); B = -DR.imag / np.pi
    SR = PR = None; dold = np.inf
    for it in range(maxiter):
        gg = g.w2t(2 * np.pi * A * (1 - f)); gl = g.w2t(2 * np.pi * A * f)
        dg = g.w2t(2 * np.pi * B * (1 + nb)); dl = g.w2t(2 * np.pi * B * nb)
        rhoS = (g.t2w(w0**3 * dg * gg) + g.t2w(w0**3 * dl * gl)).real / (2 * np.pi)
        pg = -2 * w0**3 * r * gg * g.rev(gl)
        rhoP = (g.t2w(pg) - g.t2w(g.rev(pg))).real / (2 * np.pi)
        imS = -np.pi * np.maximum(rhoS, 0); SRn = hilbert_re(imS) + 1j * imS
        imP = np.pi * rhoP; PRn = hilbert_re(imP) + 1j * imP
        if SR is None:
            SR, PR = SRn, PRn
            if m0**2 + PR[g.n // 2].real <= 0:
                raise RuntimeError('negative boson mass at the start; use a smaller temperature step')
        else:
            d = (np.sum(np.abs(SRn - SR)) + np.sum(np.abs(PRn - PR))) * dw
            if d > dold: x = max(0.6 * x, 0.01)
            else: x = min(1.1 * x, 0.5)
            dold = d
            i0 = g.n // 2
            while True:                                   # guard: the renormalized boson mass must stay positive
                PRm = (1 - x) * PR + x * PRn
                if m0**2 + PRm[i0].real > 0 or x < 1e-4: break
                x *= 0.3
            SR = (1 - x) * SR + x * SRn; PR = PRm
            if verbose and it % 50 == 0: print(it, d, x, flush=True)
            if d < tol: break
        GR = 1.0 / (w + 1e-9j - SR); A = -GR.imag / np.pi
        den = w**2 - m0**2 - PR
        den = den.real + 1j * np.minimum(den.imag, -1e-12) * np.sign(w)   # keep -Im D_R of the sign of w
        DR = 1.0 / (w**2 - m0**2 - PR); B = -DR.imag / np.pi
    m2 = m0**2 + np.interp(0.0, w, PR.real)
    return dict(w=w, A=A, B=B, reS=SR.real, imS=SR.imag, reP=PR.real, imP=PR.imag, m2=m2, iters=it, diff=d, T=T)


if __name__ == "__main__":
    g = Grid(wmax=8.0, n=2**12)
    X = np.exp(-g.w**2); Y = g.w2t(X)
    print("FT check:", np.max(np.abs(Y - np.exp(-g.t**2 / 4) / (2 * np.sqrt(np.pi)))), np.max(np.abs(g.t2w(Y) - X)))
    print("rev check:", np.max(np.abs(g.rev(g.t) + g.t)))
