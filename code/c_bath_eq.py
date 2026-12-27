"""SYK_4 system coupled to a large bath: equilibrium and quasi-equilibrium large-N solutions on the real axis and on the
Matsubara axis, and the golden-rule energy flux.

Model (chapter "SYK coupled to a bath"):  H = H_S[psi] + H_B[chi] + H_int,
    H_int = i^{p(p+1)/2} sum_i sum_{a_1<..<a_p} V_{i a_1..a_p} psi_i chi_{a_1}..chi_{a_p},   <V^2> = p! V^2 / M^p,   M >> N.
The bath (SYK_{qB} with coupling J_B, temperature T_B) is unaffected; the system self-energy is
    Sigma(tau) = J^2 G(tau)^3 + V^2 G_chi(tau)^p            (Euclidean, G = -<T psi psi>),
    Sigma^>(t) = -J^2 [G^>(t)]^3 + s_p V^2 [G_chi^>(t)]^p,   s_p = i (-i)^p  (= -1 for p = 3, +1 for p = 1).
Conventions as in realfreq_solver.py: G^>(t) = -i <psi(t) psi(0)>, G^<(t) = conj(G^>(t)), A = -Im G_R / pi,
G^>(w) = -2 pi i A (1 - f).  The retarded self-energy is obtained from Sigma_R(t) = theta(t) [Sigma^>(t) - Sigma^<(t)]
(theta(0) = 1/2) by FFT, so that no broadening eta is needed.
"""
import numpy as np
from scipy.special import gamma as Gam, loggamma


class RGrid:
    """Frequency grid [-W, W) with n points and the conjugate time grid (FFT ordering), dt = pi / W."""

    def __init__(self, W=20 * np.pi, n=2**17):
        self.W, self.n = W, n
        self.w = np.linspace(-W, W, n, endpoint=False)
        self.dw = 2 * W / n
        self.t = np.fft.fftfreq(n, d=self.dw) * 2 * np.pi
        self.dt = np.pi / W
        self._ph = np.exp(-1j * self.w[0] * self.t)
        self.theta = (self.t > 0) * 1.0
        self.theta[0] = 0.5

    def to_t(self, Xw):                      # X(t) = int dw/2pi e^{-iwt} X(w)
        return np.fft.fft(Xw) * self.dw / (2 * np.pi) * self._ph

    def to_w(self, Xt):                      # X(w) = int dt e^{iwt} X(t)
        return np.fft.ifft(Xt / self._ph) * self.n * self.dt

    def fermi(self, T):
        return 0.5 * (1 - np.tanh(self.w / (2 * T)))

    def retarded(self, Xgt_t):
        """X_R(w) from X^>(t), using X^<(t) = conj(X^>(t))."""
        return self.to_w(self.theta * (Xgt_t - np.conj(Xgt_t)))


def sp(p):
    return (1j * (-1j) ** p).real


def solve(g, T, J=1.0, q=4, SigB_R=None, A0=None, tol=1e-10, maxiter=4000, x=0.5):
    """Spectral function A(w) of a Majorana with Sigma = Sigma_SYK[G] (FDT at temperature T) + SigB_R (fixed, optional).
    Returns dict with A, G^>(t), Sigma_J^>(t), G_R(w)."""
    w = g.w
    f = g.fermi(T)
    sgn = -((-1) ** (q // 2)) * J**2
    if A0 is None:
        A = np.where(np.abs(w) < 2 * J, np.sqrt(np.clip(4 * J**2 - w**2, 0, None)) / (2 * np.pi * J**2), 0.0)
    else:
        A = A0.copy()
    extra = 0.0 if SigB_R is None else SigB_R
    for it in range(maxiter):
        Gg = g.to_t(-2j * np.pi * A * (1 - f))
        Sg = sgn * Gg ** (q - 1)
        SR = g.retarded(Sg)
        GR = 1.0 / (w - SR - extra)
        An = -GR.imag / np.pi
        d = np.sum(np.abs(An - A)) * g.dw
        A = (1 - x) * A + x * An
        if d < tol:
            break
    Gg = g.to_t(-2j * np.pi * A * (1 - f))
    return dict(A=A, Gg=Gg, Sg=sgn * Gg ** (q - 1), GR=GR, T=T, it=it, diff=d, sumrule=np.sum(A) * g.dw)


def bath_sigma(g, bath, V2, p):
    """Sigma_B^>(t) = s_p V^2 [G_chi^>(t)]^p and its retarded transform; bath = output of solve()."""
    Sg = sp(p) * V2 * bath["Gg"] ** p
    return Sg, g.retarded(Sg)


def halfline(g, Xt):
    """int_0^infty du X(u) on the FFT time grid (trapezoid, theta(0) = 1/2)."""
    return np.sum(g.theta * Xt) * g.dt


def energies(g, sol, SigB_gt=None):
    """E_S/N = -(1/2) int_0^inf du Im[Sigma_J^>(u) G^>(u)]  (q = 4),  E_int/N = -2 int_0^inf du Im[Sigma_B^>(u) G^>(u)]."""
    ES = -0.5 * halfline(g, (sol["Sg"] * sol["Gg"]).imag)
    EI = 0.0 if SigB_gt is None else -2.0 * halfline(g, (SigB_gt * sol["Gg"]).imag)
    return ES, EI


def flux(g, sol, T, SigB_R, TB):
    """Golden-rule energy current into the system per Majorana,
    P = int_0^infty dw  w gamma_B(w) A(w) [f_{TB}(w) - f_T(w)],  gamma_B = -2 Im Sigma_{B,R}."""
    gam = -2 * SigB_R.imag
    m = g.w > 0
    return np.sum((g.w * gam * sol["A"] * (g.fermi(TB) - g.fermi(T)))[m]) * g.dw


def dflux_dT(g, sol, T, SigB_R):
    """g(T) = -dP/dT at T = T_B:  int_0^infty dw w^2 gamma_B A / (4 T^2 cosh^2(w/2T))."""
    gam = -2 * SigB_R.imag
    m = g.w > 0
    f = g.fermi(T)
    return np.sum((g.w**2 * gam * sol["A"] * f * (1 - f) / T**2)[m]) * g.dw


# ---------------------------------------------------------------- conformal formulas
def b_conf(J, q=4):
    D = 1.0 / q
    return ((0.5 - D) * np.tan(np.pi * D) / (np.pi * J**2)) ** (1.0 / q)


def W_conf(w, T, h):
    """Unit-normalized conformal Wightman weight: (2 pi T)^{2h-1} e^{w/2T} |Gamma(h + i w/2 pi T)|^2 / (2 pi Gamma(2h))."""
    x = w / (2 * np.pi * T)
    lg = 2 * loggamma(h + 1j * x).real
    return (2 * np.pi * T) ** (2 * h - 1) * np.exp(w / (2 * T) + lg) / (2 * np.pi * Gam(2 * h))


def I_conf(D, DB):
    """I(D, DB) = int_0^infty dx x^{2 DB} e^{-pi x} |Gamma(D + i x)|^2."""
    from scipy.integrate import quad
    fn = lambda x: x ** (2 * DB) * np.exp(-np.pi * x + 2 * loggamma(D + 1j * x).real)
    return quad(fn, 0, np.inf, epsabs=1e-13, epsrel=1e-12, limit=400)[0]


def flux_conf(T, TB, D, DB, bbS):
    """Conformal energy current per Majorana: P = -2 pi b b_Sigma int dw w W_{DB}(w; TB) W_D(-w; T)."""
    from scipy.integrate import quad
    if TB == 0:
        return -bbS * (2 * np.pi * T) ** (2 * D + 2 * DB) * I_conf(D, DB) / (Gam(2 * D) * Gam(2 * DB))
    if T == 0:
        return bbS * (2 * np.pi * TB) ** (2 * D + 2 * DB) * I_conf(DB, D) / (Gam(2 * D) * Gam(2 * DB))
    fn = lambda w: w * W_conf(w, TB, DB) * W_conf(-w, T, D)
    L = 60 * max(T, TB)
    val = quad(fn, -L, 0, epsabs=0, epsrel=1e-11, limit=400)[0] + quad(fn, 0, L, epsabs=0, epsrel=1e-11, limit=400)[0]
    return -2 * np.pi * bbS * val


def g_conf(T, D, DB, bbS):
    """-dP/dT at T = T_B, closed form."""
    Dt = D + DB
    return bbS * (2 * np.pi) ** (2 * Dt + 1) * T ** (2 * Dt - 1) * D * DB * Dt * Gam(Dt) ** 2 / Gam(2 * Dt + 2)


# ---------------------------------------------------------------- Matsubara check of the coupled equilibrium
def matsubara_coupled(beta, V2, p=3, J=1.0, JB=1.0, qB=4, M=2**15):
    """Equilibrium at T_B of the system coupled to the bath, on the Matsubara axis (independent of the real-axis code).
    Returns G(beta/2), E_S/N = -(J^2/4) int G^4, E_int/N = -V^2 int G G_chi^p."""
    from sd_solver import SYKSolver
    sb = SYKSolver(beta, q=qB, J=JB, M=M)
    Gchi = np.real(sb.solve())
    s = SYKSolver(beta, q=4, J=J, M=M)
    iw = 1j * s.wn
    Gt = Gchi.copy()
    Gw = s.t2w(Gt)
    x, dold = 0.5, np.inf
    for it in range(20000):
        Sw = s.t2w(J**2 * Gt**3 + V2 * Gchi**p)
        Gn = 1.0 / (iw - Sw)
        Gm = (1 - x) * Gw + x * Gn
        d = np.sum(np.abs(Gm - Gw) ** 2) / beta**2
        if d > dold:
            x *= 0.5
        dold = d
        Gw = Gm
        Gt = -0.5 + s.w2t(Gw - 1.0 / iw).real
        if d < 1e-22:
            break
    ES = -(J**2 / 4) * np.sum(Gt**4) * s.dtau
    EI = -V2 * np.sum(Gt * Gchi**p) * s.dtau
    Ghalf = 0.5 * (Gt[M // 2 - 1] + Gt[M // 2])
    return dict(Ghalf=Ghalf, ES=ES, EI=EI, it=it, tau=s.tau, G=Gt, Gchi=Gchi)


if __name__ == "__main__":
    g = RGrid()
    print("grid: W = %.2f, dw = %.2e, dt = %.4f" % (g.W, g.dw, g.dt))
    # 1. isolated SYK: sum rule, energy against the Matsubara solver, G(beta/2)
    from sd_solver import SYKSolver
    for T in [0.3, 0.1, 0.05]:
        s = solve(g, T)
        ES, _ = energies(g, s)
        m = SYKSolver(1 / T, M=2**15); Gt = np.real(m.solve()); Em = -0.25 * np.sum(Gt**4) * m.dtau
        Gh = -np.sum(s["A"] / (2 * np.cosh(g.w / (2 * T)))) * g.dw
        print("T=%.2f it=%d sum rule=%.6f  E_S real axis=%.6f Matsubara=%.6f  G(beta/2)=%.6f / %.6f"
              % (T, s["it"], s["sumrule"], ES, Em, Gh, 0.5 * (Gt[m.M // 2 - 1] + Gt[m.M // 2])))
    # 2. exact check of the coupled solver: J_B^2 = J^2 + V^2 at equal temperature  =>  G_system = G_bath
    T, V2 = 0.1, 0.3
    bath = solve(g, T, J=np.sqrt(1 + V2))
    SB, SBR = bath_sigma(g, bath, V2, 3)
    s = solve(g, T, SigB_R=SBR)
    print("J_B^2 = J^2 + V^2 check: max|A_sys - A_bath| =", np.abs(s["A"] - bath["A"]).max(), " flux at T = T_B:", flux(g, s, T, SBR, T))
    # 3. coupled equilibrium against Matsubara
    for V2, p in [(0.04, 3), (0.16, 3), (0.002, 1)]:
        T = 0.05
        bath = solve(g, T)
        SB, SBR = bath_sigma(g, bath, V2, p)
        s = solve(g, T, SigB_R=SBR)
        ES, EI = energies(g, s, SB)
        Gh = -np.sum(s["A"] / (2 * np.cosh(g.w / (2 * T)))) * g.dw
        mm = matsubara_coupled(1 / T, V2, p)
        print("coupled eq. T=%.2f V2=%.3f p=%d: E_S %.6f / %.6f   E_int %.6f / %.6f   G(beta/2) %.6f / %.6f  (real axis / Matsubara)"
              % (T, V2, p, ES, mm["ES"], EI, mm["EI"], Gh, mm["Ghalf"]))
    # 4. conformal integrals
    print("I(1/4,3/4) =", I_conf(0.25, 0.75), " I(3/4,1/4) =", I_conf(0.75, 0.25), " pi^2/64 =", np.pi**2 / 64)
    print("I(1/4,1/4) =", I_conf(0.25, 0.25))
