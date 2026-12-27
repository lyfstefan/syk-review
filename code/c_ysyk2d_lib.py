"""Two-dimensional Yukawa-SYK model at large N: boson sector and Matsubara fermion self-energy (library).

Model (per flavor): fermions with Fermi velocity vF and density of states N0, boson with propagator
    D(q, i W)^{-1} = q^2 + W^2 + m^2(T) - Pi(i W, q),      momentum cutoff Lam (boson velocity 1),
uniform Yukawa coupling g (variance g2), spatially random Yukawa coupling g' (variance gp2), potential disorder with
elastic rate Gam = 2 pi N0 v^2, boson quartic coupling u (large-N Hartree).  Conventions of the review:
G = 1/(i w - xi - Sigma), Sigma(i w) = -i sgn(w) S(|w|), A(w) = |w| + S(|w|).

Boson self-energy (bubble with elastic broadening only):
    -Pi(i W, q) = |W| [ c + gamma vF / sqrt(vF^2 q^2 + (|W| + Gam)^2) ],   gamma = g2 N0 / vF,  c = pi N0^2 gp2.
Thermal mass (critical point m^2(T=0) = 0):
    m^2 = u [ T sum_n Dloc(W_n; m^2) - int dW/2pi Dloc(W; 0) ],   Dloc = int d^2q/(2pi)^2 D.
Fermion self-energy on the Fermi surface:
    S(w_n) = Gam/2 + g2 T sum_m sgn(w_n + W_m) K(|W_m|, A(w_n + W_m)) + pi N0 gp2 T sum_{|m|<=n} Dloc(W_m),
    K(W, A) = int q dq/(2 pi) D(q, i W) / sqrt(vF^2 q^2 + A^2).
Matsubara sums use all frequencies near the singular points and odd blocks (midpoint rule) elsewhere."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq


def gl_log(a, b, per_efold=6, order=8):
    """Gauss-Legendre nodes/weights for int_a^b dx f(x), panels uniform in log x."""
    npan = max(2, int(np.ceil(np.log(b / a) * per_efold / order)))
    edges = np.linspace(np.log(a), np.log(b), npan + 1)
    x, w = leggauss(order)
    t = 0.5 * (edges[1:, None] + edges[:-1, None]) + 0.5 * (edges[1:, None] - edges[:-1, None]) * x[None, :]
    wt = 0.5 * (edges[1:, None] - edges[:-1, None]) * w[None, :]
    xx = np.exp(t).ravel()
    return xx, wt.ravel() * xx


def nodes(a, b, nd=48, r=0.04):
    """integers k and weights w such that sum_{k=a}^{b} f(k) ~ sum w f(k): single terms for the first nd, then odd blocks
    of size ~ r (k - a), each represented by its midpoint."""
    ks, ws, k = [], [], a
    while k <= b:
        d = k - a
        s = 1 if d < nd else max(1, int(r * d) // 2 * 2 + 1)
        if k + s - 1 > b:
            s = b - k + 1
            if s % 2 == 0:
                s -= 1
        ks.append(k + (s - 1) // 2); ws.append(s); k += s
    return np.array(ks, dtype=np.int64), np.array(ws, dtype=float)


def nodes2(a, b, nd=48, r=0.04):
    """two-sided version: dense near both ends of [a, b]."""
    if b < a:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    h = (a + b) // 2
    k1, w1 = nodes(a, h, nd, r)
    k2, w2 = nodes(0, b - h - 1, nd, r) if b > h else (np.zeros(0, dtype=np.int64), np.zeros(0))
    return np.concatenate([k1, (b - k2)[::-1]]), np.concatenate([w1, w2[::-1]])


class Model:
    def __init__(self, g2=1.0, gp2=0.0, Gam=0.0, u=1.0, N0=1.0, vF=1.0, Lam=10.0, qmin=1e-11):
        self.g2, self.gp2, self.Gam, self.u, self.N0, self.vF, self.Lam = g2, gp2, Gam, u, N0, vF, Lam
        self.gamma = g2 * N0 / vF
        self.c = np.pi * N0**2 * gp2
        self.lamp = N0 * gp2
        q, w = gl_log(qmin, Lam, per_efold=10, order=8)
        self.q, self.wq = q, w * q / (2 * np.pi)          # int d^2q/(2pi)^2 = sum wq

    # ---------------- Matsubara axis ----------------
    def damp(self, W, q):
        """-Pi(i W, q) for W >= 0"""
        return W * (self.c + self.gamma * self.vF / np.sqrt((self.vF * q)**2 + (W + self.Gam)**2))

    def D(self, W, m2):
        W = np.atleast_1d(np.asarray(W, float))[:, None]
        q = self.q[None, :]
        return 1.0 / (q**2 + W**2 + m2 + self.damp(W, q))

    def Dloc(self, W, m2):
        return self.D(W, m2) @ self.wq

    def K(self, W, A, m2):
        """K(W_i, A_i) for paired arrays"""
        return np.sum(self.D(W, m2) * self.wq[None, :] / np.sqrt((self.vF * self.q[None, :])**2 + np.asarray(A)[:, None]**2), axis=1)

    def mass(self, T, nd=256, m2max=None):
        """thermal mass from the Hartree equation; sum = nd dense terms + Euler-Maclaurin tail"""
        Wn = 2 * np.pi * T * np.arange(1, nd + 1)
        Wc = 2 * np.pi * T * (nd + 0.5)
        x0, w0 = gl_log(Wc * 1e-13, Wc, per_efold=8, order=10)
        I0 = np.sum(w0 * self.Dloc(x0, 0.0)) / np.pi                         # (1/pi) int_0^Wc Dloc(W;0)
        x1, w1 = gl_log(Wc, 1e5 * max(self.Lam, 1.0), per_efold=8, order=10)
        D0tail = self.D(x1, 0.0)
        h = 1e-4 * Wc

        def rhs(m2):
            s = T * (self.Dloc(0.0, m2)[0] + 2 * np.sum(self.Dloc(Wn, m2)))
            tail = -m2 * np.sum(w1 * ((self.D(x1, m2) * D0tail) @ self.wq)) / np.pi
            em = np.pi * T**2 / 6 * (self.Dloc(Wc + h, m2)[0] - self.Dloc(Wc - h, m2)[0]) / (2 * h)
            return self.u * (s + tail + em - I0) - m2

        hi = m2max or max(10 * self.u * T, 1e-3 * T)
        while rhs(hi) > 0:
            hi *= 4
        return brentq(rhs, 1e-12 * T, hi, xtol=1e-14 * T, rtol=1e-11)

    # ---------------- real axis ----------------
    def DR(self, W, m2):
        """retarded D_R(q, W) for W > 0 (array) on the q grid"""
        W = np.atleast_1d(np.asarray(W, float))[:, None]
        q = self.q[None, :]
        pi_R = 1j * W * (self.c + self.gamma * self.vF / np.sqrt((self.vF * q)**2 + (self.Gam - 1j * W)**2))
        return 1.0 / (q**2 + m2 - W**2 - pi_R)

    def Bloc(self, W, m2):
        """local boson spectral function (1/pi) int d^2q/(2pi)^2 Im D_R, W > 0"""
        return (self.DR(W, m2).imag @ self.wq) / np.pi

    def phase(self, W, m2):
        """int d^2q/(2pi)^2 arg D_R(q, W)  (phase shift of the damped boson), W > 0"""
        return np.angle(self.DR(W, m2)) @ self.wq


def solve_fermion(mod, T, m2, M, nmax=None, nd=48, r=0.04, tol=1e-10, maxit=200, mix=0.7, verbose=False):
    """self-consistent S(w_n) on a sparse set of fermionic indices n in [0, nmax]; boson frequencies |W_m| <= 2 pi T M.
    Returns dict with n, w, S (total), ST (m = 0 term), SQ (uniform coupling, m != 0), Sgp (random coupling)."""
    nmax = nmax or M
    F, _ = nodes(0, nmax, nd, r)
    xF = np.log(F + 0.5)
    wF = (2 * F + 1) * np.pi * T
    twoT = 2 * np.pi * T
    sets = []
    for n in F:                                   # node sets do not change during the iteration
        k1, w1 = nodes2(1, int(n), nd, r)
        k2, w2 = nodes(int(n) + 1, M, nd, r) if n < M else (np.zeros(0, dtype=np.int64), np.zeros(0))
        sets.append((k1, w1, k2, w2))
    # random-coupling part is independent of S
    Sgp = np.zeros(len(F))
    if mod.gp2 > 0:
        D0 = mod.Dloc(0.0, m2)[0]
        for i, n in enumerate(F):
            k, w = nodes(1, int(n), nd, r) if n >= 1 else (np.zeros(0, dtype=np.int64), np.zeros(0))
            Sgp[i] = np.pi * mod.N0 * mod.gp2 * T * (D0 + 2 * np.sum(w * mod.Dloc(twoT * k, m2)))
    S = 0.5 * mod.Gam + Sgp.copy()
    ST = np.zeros(len(F)); SQ = np.zeros(len(F))
    if mod.g2 == 0:
        return dict(n=F, w=wF, S=S, ST=ST, SQ=SQ, Sgp=Sgp, it=0, err=0.0)

    def Aof(l, Sarr):                             # A at integer index l >= 0 by interpolation in log(l + 1/2)
        x = np.log(np.minimum(l, F[-1]) + 0.5)
        return (2 * l + 1) * np.pi * T + np.interp(x, xF, Sarr)

    err = 1.0
    for it in range(maxit):
        STn = np.zeros(len(F)); SQn = np.zeros(len(F))
        A_F = wF + S
        STn[:] = mod.g2 * T * mod.K(np.zeros(len(F)), A_F, m2)
        for i, n in enumerate(F):
            k1, w1, k2, w2 = sets[i]
            n = int(n); acc = 0.0
            if len(k1):
                W = twoT * k1
                acc += np.sum(w1 * (mod.K(W, Aof(n + k1, S), m2) + mod.K(W, Aof(n - k1, S), m2)))
            if len(k2):
                W = twoT * k2
                acc += np.sum(w2 * (mod.K(W, Aof(n + k2, S), m2) - mod.K(W, Aof(k2 - n - 1, S), m2)))
            SQn[i] = mod.g2 * T * acc
        Snew = 0.5 * mod.Gam + Sgp + STn + SQn
        err = np.max(np.abs(Snew - S) / (np.abs(Snew) + 1e-300))
        S = mix * Snew + (1 - mix) * S
        ST, SQ = STn, SQn
        if verbose:
            print(f"   it {it}: err {err:.2e}", flush=True)
        if err < tol:
            break
    return dict(n=F, w=wF, S=S, ST=ST, SQ=SQ, Sgp=Sgp, it=it, err=err)


def pi_feedback(mod, T, sol, m, nd=48, r=0.04):
    """-Pi_g(i W_m, q) recomputed with the full self-energy: gamma vF 2 pi T sum_{k=0}^{m-1} [vF^2 q^2 + (A_k + A_{m-1-k})^2]^{-1/2}"""
    F, S = sol["n"], sol["S"]
    xF = np.log(F + 0.5)
    A = lambda l: (2 * l + 1) * np.pi * T + np.interp(np.log(np.minimum(l, F[-1]) + 0.5), xF, S)
    k, w = nodes2(0, m - 1, nd, r)
    a = (A(k) + A(m - 1 - k))[:, None]
    return mod.gamma * mod.vF * 2 * np.pi * T * np.sum(w[:, None] / np.sqrt((mod.vF * mod.q[None, :])**2 + a**2), axis=0)


if __name__ == "__main__":
    # checks of the building blocks
    m = Model(g2=0.0, gp2=1.0, u=1.0)
    # (1) z = 2 limit against code/strange_metal.py (c = pi, Lam = 10, u = 1, T = 0.002: m^2/T = 0.207)
    print("z=2 check: m2/T =", m.mass(0.002) / 0.002, " (strange_metal.py: 0.207)")
    # (2) local spectral function against the closed form of the review
    W = np.array([1e-3, 0.1, 3.0]); m2 = 4e-4
    ex = (np.arctan((m.Lam**2 + m2 - W**2) / (m.c * W)) - np.arctan((m2 - W**2) / (m.c * W))) / (4 * np.pi**2)
    print("Bloc num/exact:", m.Bloc(W, m2) / ex)
    # (3) sparse sum against the dense sum
    k, w = nodes(1, 100000); f = lambda x: 1 / (x + 3.0)**(4 / 3)
    print("sparse/dense sum:", np.sum(w * f(k)) / np.sum(f(np.arange(1, 100001))), len(k))
