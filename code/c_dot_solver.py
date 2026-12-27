"""Complex SYK dot (q=4) coupled to metallic leads: large-N saddle on the real-frequency axis and on the Matsubara axis.

Model (per orbital, energies measured from the dot chemical potential):
    G_R(w)^{-1} = w + mu - Sigma_R(w) + i Gam,
    Sigma^>(t) = J^2 G^>(t)^2 G^<(-t),   Sigma^<(t) = J^2 G^<(t)^2 G^>(-t),
    G^>(w) = -2 pi i A(w) [1 - f(w)],    G^<(w) = 2 pi i A(w) f(w),    A = -Im G_R / pi,
    Im Sigma_R = -(i/2)(Sigma^> - Sigma^<),  Re Sigma_R by Kramers-Kronig.
Gam = pi rho_lead |V|^2 is the level width from wide-band leads (lead self-energy -i Gam on the real axis,
-i Gam sgn(w_n) on the Matsubara axis).  Gam = 0 is the isolated complex SYK dot.

Matsubara version (independent check): G(i w_n)^{-1} = i w_n + mu - Sigma(i w_n) + i Gam sgn(w_n),
Sigma(tau) = -J^2 G(tau)^2 G(-tau), with G(tau) = -<T c(tau) c^+(0)>.

Also: conformal formulas (Luttinger relation, spectral asymmetry, conformal spectral function with asymmetry).
"""
import numpy as np
from scipy.special import loggamma
from scipy.optimize import brentq
from realfreq_solver import hilbert_re
from sd_solver import SYKSolver


# ---------------------------------------------------------------- real frequency
def solve_rf(T, mu=0.0, Gam=0.0, J=1.0, wmax=16.0, n=2**17, tol=1e-9, maxiter=6000, x=0.4, A0=None, eta=None):
    """Returns dict with w, A, ReS, ImS (SYK part only), iterations, residual."""
    w = np.linspace(-wmax, wmax, n, endpoint=False)
    dw = w[1] - w[0]
    t = np.fft.fftfreq(n, d=dw) * 2 * np.pi
    ph_t = np.exp(-1j * w[0] * t)
    f = 0.5 * (1 - np.tanh(np.clip(w / (2 * T), -350, 350)))
    if eta is None:
        eta = 1e-5 * J if Gam == 0 else 0.0     # a broadening of order dw biases A(0) at the 0.5% level at beta J = 200
    if A0 is None:
        g = max(Gam, 0.3 * J)
        A = (g / np.pi) / ((w + mu) ** 2 + g**2)
    else:
        A = A0.copy()
    to_t = lambda X: np.fft.fft(X) * dw / (2 * np.pi) * ph_t                  # X(t) = int dw/2pi e^{-iwt} X(w)
    to_w = lambda X: np.fft.ifft(X * np.conj(ph_t)) * n * (2 * np.pi / (n * dw))   # X(w) = int dt e^{iwt} X(t)
    rev = lambda X: np.roll(X[::-1], 1)                                        # X(-t) on the FFT time grid
    xm = x; dold = np.inf
    for it in range(maxiter):
        Gg = to_t(-2j * np.pi * A * (1 - f)); Gl = to_t(2j * np.pi * A * f)
        Sg = to_w(J**2 * Gg**2 * rev(Gl)); Sl = to_w(J**2 * Gl**2 * rev(Gg))
        imS = np.minimum((-0.5j * (Sg - Sl)).real, 0.0)
        reS = hilbert_re(imS, dw)
        GR = 1.0 / (w + mu - reS - 1j * imS + 1j * (Gam + eta))
        An = -GR.imag / np.pi
        d = np.sum(np.abs(An - A)) * dw
        if d > dold: xm = max(0.7 * xm, 0.05)
        dold = d
        A = (1 - xm) * A + xm * An
        if d < tol: break
    return dict(w=w, A=A, GR=GR, reS=reS, imS=imS, it=it, res=d, T=T, mu=mu, Gam=Gam, f=f, dw=dw)


def charge_rf(s):
    """Q = <n> - 1/2 from the spectral function; the Lorentzian tails beyond the grid are added analytically."""
    w, A, f, dw = s["w"], s["A"], s["f"], s["dw"]
    nocc = np.sum(A * f) * dw
    tail = (s["Gam"] / np.pi) / abs(w[0]) if s["Gam"] > 0 else 0.0     # int_{-inf}^{-wmax} Gam/(pi w^2)
    return nocc + tail - 0.5


def gtau_rf(s, tau):
    """G(tau) = -int dw A(w) e^{-w tau}/(1+e^{-beta w}) for 0<tau<beta, from the real-frequency solution."""
    w, A, dw, T = s["w"], s["A"], s["dw"], s["T"]
    # e^{-w tau} / (1 + e^{-w/T}) written without overflow
    ex = np.where(w > 0, np.exp(-w * tau) / (1 + np.exp(-np.abs(w) / T)), np.exp(w * (1 / T - tau)) / (1 + np.exp(-np.abs(w) / T)))
    return -np.sum(A * ex) * dw


def moments(s, lead="metal"):
    """L_n = int dw w^n (-f') A  (metal lead) or A^2 (SYK-SYK junction); returns L0, L1, L2."""
    w, A, T, dw = s["w"], s["A"], s["T"], s["dw"]
    mf = 1.0 / (4 * T * np.cosh(np.clip(w / (2 * T), -350, 350)) ** 2)
    W = mf * (A if lead == "metal" else A**2)
    return np.sum(W) * dw, np.sum(w * W) * dw, np.sum(w * w * W) * dw


# ---------------------------------------------------------------- Matsubara
class DotMats(SYKSolver):
    def solve_d(self, mu, Gam=0.0, tol=1e-11, maxiter=40000, x=0.3, G0=None):
        J = self.J; iw = 1j * self.wn; lead = 1j * Gam * np.sign(self.wn)
        Gt = (-0.5 * np.ones(self.M)).astype(complex) if G0 is None else G0.astype(complex)
        Gw = self.t2w(Gt); dold = np.inf
        for it in range(maxiter):
            St = -J**2 * Gt**2 * (-Gt[::-1])
            Gn = 1.0 / (iw + mu - self.t2w(St) + lead)
            Gm = (1 - x) * Gw + x * Gn
            d = np.sum(np.abs(Gm - Gw) ** 2) / self.beta**2
            if d > dold: x = max(0.7 * x, 0.02)
            dold = d; Gw = Gm
            Gt = -0.5 + self.w2t(Gw - 1.0 / iw)
            if d < tol**2: break
        self.Gt = Gt.real; self.Gw = Gw; self.iters = it
        return self.Gt

    def charge(self):
        """Q from G(beta^-) = -(1/2+Q), linear extrapolation of the midpoint grid to tau = beta."""
        g = self.Gt
        return -(1.5 * g[-1] - 0.5 * g[-2]) - 0.5

    def ghalf(self):
        return 0.5 * (self.Gt[self.M // 2 - 1] + self.Gt[self.M // 2])


def mu_of_Q(beta, Q, Gam=0.0, M=2**15, lo=0.0, hi=0.26):
    """Chemical potential at fixed charge from the Matsubara solver (Richardson-extrapolated charge in the grid)."""
    def fQ(mu):
        qs = []
        for m in (M, 2 * M):
            s = DotMats(beta, M=m); s.solve_d(mu, Gam); qs.append(s.charge())
        return 2 * qs[1] - qs[0] - Q if Gam == 0 else qs[1] - Q
    return brentq(fQ, lo, hi, xtol=1e-7)


# ---------------------------------------------------------------- conformal formulas (Delta = 1/q)
def luttinger_Q(theta, D=0.25):
    return -theta / np.pi - (0.5 - D) * np.sin(2 * theta) / np.sin(2 * np.pi * D)


def E_of_theta(theta, D=0.25):
    return np.log(np.sin(np.pi * D + theta) / np.sin(np.pi * D - theta)) / (2 * np.pi)


def E_of_Q(Q, D=0.25):
    """Spectral asymmetry from the charge (Luttinger relation of the complex SYK chapter)."""
    if abs(Q) < 1e-14: return 0.0
    th = brentq(lambda th: luttinger_Q(th, D) - Q, -np.pi * D + 1e-12, np.pi * D - 1e-12)
    return E_of_theta(th, D)


def absG2(a, y):
    """|Gamma(a + i y)|^2"""
    return np.exp(2 * loggamma(a + 1j * np.asarray(y, dtype=float)).real)


def b_of_E(E, J=1.0):
    """q=4: pi J^2 b^4 = 1/(4 cosh 2 pi E)."""
    return (4 * np.pi * J**2 * np.cosh(2 * np.pi * E)) ** -0.25


def A_conf(w, T, E=0.0, J=1.0):
    """Conformal q=4 spectral function with asymmetry E:
    A = b(E) pi^{-3/2} (2 pi T)^{-1/2} cosh(x/2) |Gamma(1/4 + i(x/2pi - E))|^2,  x = w/T."""
    x = np.asarray(w, dtype=float) / T
    lg = 2 * loggamma(0.25 + 1j * (x / (2 * np.pi) - E)).real + np.logaddexp(x / 2, -x / 2) - np.log(2)
    return b_of_E(E, J) * np.pi**-1.5 * (2 * np.pi * T) ** -0.5 * np.exp(lg)


if __name__ == "__main__":
    # (1) real-frequency vs Matsubara, isolated dot at finite mu
    print("check 1: real-frequency vs Matsubara (Gam=0)")
    for beta, mu in [(20.0, 0.1), (50.0, 0.15), (100.0, 0.1)]:
        s = solve_rf(1 / beta, mu)
        m = DotMats(beta, M=2**15); m.solve_d(mu)
        print(f"  beta={beta} mu={mu}: sum rule {np.sum(s['A'])*s['dw']:.5f}  Q_rf={charge_rf(s):.5f} Q_mats={m.charge():.5f}"
              f"  G(beta/2): rf {gtau_rf(s, beta/2):.6f} mats {m.ghalf():.6f}  it={s['it']} res={s['res']:.1e}")
    # (2) with leads
    print("check 2: real-frequency vs Matsubara (Gam>0)")
    for beta, mu, Gam in [(50.0, 0.0, 0.1), (200.0, 0.0, 0.1), (100.0, 0.1, 0.1), (100.0, 0.1, 0.2)]:
        s = solve_rf(1 / beta, mu, Gam, n=2**18)
        m = DotMats(beta, M=2**16); m.solve_d(mu, Gam)
        print(f"  beta={beta} mu={mu} Gam={Gam}: Q_rf={charge_rf(s):.5f} Q_mats={m.charge():.5f}"
              f"  G(beta/2): rf {gtau_rf(s, beta/2):.6f} mats {m.ghalf():.6f}  pi Gam A(0)={np.pi*Gam*s['A'][len(s['w'])//2]:.4f} it={s['it']}")
    # (3) conformal form vs numerics at half filling
    print("check 3: conformal A vs numerical A at w=0, half filling")
    for beta in (20.0, 50.0, 100.0, 200.0):
        s = solve_rf(1 / beta, 0.0)
        print(f"  beta={beta}: A(0) num {s['A'][len(s['w'])//2]:.5f}  conformal {A_conf(0.0, 1/beta):.5f}")
