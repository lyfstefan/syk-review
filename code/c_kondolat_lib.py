"""Large-M Kondo lattice with Sachdev-Ye exchange among the local moments (chapter c_kondolat).

Model (per flavour, after the large-M saddle point; see sections/c_kondolat.tex):
    conduction band with semicircular DOS rho(e) = 2 sqrt(D^2-e^2)/(pi D^2), filling n_c per flavour (fixed);
    spinons f, filling n_f per flavour (fixed by lambda);
    static hybridization v = |V|^2 (Read-Newns saddle), gap equation 1/J_K = -T sum_n G_c(iw)/zeta_f(iw);
    spinon self-energy of Sachdev-Ye form Sigma_f(tau) = -J^2 G_f(tau)^2 G_f(-tau).
    zeta_c = iw + mu, zeta_f = iw - lambda - Sigma_f(iw),
    G_c = H(zeta_c - v/zeta_f),  G_f = 1/zeta_f + v/zeta_f^2 G_c,   H = semicircle Hilbert transform.
Conventions: G = -<T a a^dag>, fermionic midpoint grid of kondo_largeN.Grid.
"""
import numpy as np
from scipy.optimize import root, brentq
from scipy.special import polygamma
from kondo_largeN import Grid

D = 1.0


def sqz(z):
    """sqrt(z^2-D^2) on the branch with sqz ~ z at infinity (cut on [-D, D])."""
    return np.sqrt(z - D) * np.sqrt(z + D)


def H(z):
    return 2.0 * (z - sqz(z)) / D**2


def Lsc(z):
    """int de rho(e) log(z-e) (real part is branch independent)."""
    s = sqz(z)
    return (z * z - z * s + D**2 * np.log((z + s) / 2)) / D**2 - 0.5


def rho0(e):
    return np.where(np.abs(e) < D, 2 * np.sqrt(np.clip(D**2 - e**2, 0, None)) / (np.pi * D**2), 0.0)


def Nint(e):
    """integrated DOS: int_{-D}^{e} rho."""
    x = np.clip(e / D, -1, 1)
    return 0.5 + (x * np.sqrt(1 - x * x) + np.arcsin(x)) / np.pi


def eF_of_n(n):
    return brentq(lambda e: Nint(e) - n, -D, D)


class Lattice:
    def __init__(self, beta, M=2**15, J=0.0, JK=0.4, nc=0.35, nf=0.5):
        self.g = Grid(beta, M)
        self.beta, self.M, self.J, self.JK, self.nc0, self.nf0 = beta, M, J, JK, nc, nf
        self.iw = 1j * self.g.wf
        self.T = 1.0 / beta
        self.tail = polygamma(1, M // 2 + 0.5) / (2 * np.pi**2 * self.T)   # T sum_{|n|>=M/2} 1/w_n^2
        self.Sf = np.zeros(M, complex)
        self.x = np.array([0.0, 0.0, eF_of_n(nc)])   # v, lambda, mu

    def msum(self, F, c):
        """T sum_n Re F(iw_n) over all n, F ~ c/w^2 at large |w| (c real)."""
        return self.T * np.sum(F.real) + c * self.tail

    def greens(self, v, lam, mu, Sf=None):
        Sf = self.Sf if Sf is None else Sf
        zc = self.iw + mu
        zf = self.iw - lam - Sf
        Gc = H(zc - v / zf)
        Gf = 1 / zf + v / zf**2 * Gc
        return zc, zf, Gc, Gf

    def eqs(self, x, Sf=None):
        v, lam, mu = x
        zc, zf, Gc, Gf = self.greens(v, lam, mu, Sf)
        nc = 0.5 + self.msum(Gc - 1 / self.iw, mu)     # Re G_c ~ mu/w^2  (G_c ~ 1/iw - mu/(iw)^2 ... )
        nf = 0.5 + self.msum(Gf - 1 / self.iw, -lam)   # Re G_f ~ -lam/w^2
        gap = -self.msum(Gc / zf, -1.0)
        return np.array([nf - self.nf0, nc - self.nc0, self.JK * gap - 1.0]), (Gc, Gf, zf)

    def inner(self, x0):
        """solve for (v, lam, mu) at fixed Sigma_f; v >= 0 branch."""
        # v = 0: f and c decouple; lambda from n_f, mu from n_c (monotonic, bracketed root finding)
        lam0 = brentq(lambda l: self.eqs([0.0, l, x0[2]])[0][0], -2.0, 2.0, xtol=1e-15)
        mu0 = brentq(lambda m: self.eqs([0.0, lam0, m])[0][1], -1.5 * D, 1.5 * D, xtol=1e-15)
        y0 = np.array([lam0, mu0])
        r0 = self.eqs([0.0, *y0])[0]
        if r0[2] <= 0 or getattr(self, "force0", False):          # J_K chi_K <= 1: no condensation
            return np.array([0.0, *y0])
        xs = np.array(x0, float)
        if xs[0] <= 0:
            xs[0] = 1e-4
        s = root(lambda y: self.eqs([y[0]**2, y[1], y[2]])[0], [np.sqrt(xs[0]), xs[1], xs[2]], method="hybr",
                 options={"xtol": 1e-13})
        y = s.x
        if not s.success or np.max(np.abs(s.fun)) > 1e-9:
            # try a scan of starting values
            for v0 in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4):
                s = root(lambda y: self.eqs([y[0]**2, y[1], y[2]])[0], [np.sqrt(v0), xs[1], xs[2]], method="hybr",
                         options={"xtol": 1e-13})
                if s.success and np.max(np.abs(s.fun)) < 1e-9:
                    y = s.x
                    break
            else:
                raise RuntimeError("inner solve failed: %s" % s.fun)
        return np.array([y[0]**2, y[1], y[2]])

    def Gtau(self, Gw, a):
        """G(tau) on the midpoint grid from G(iw) ~ 1/iw + a/(iw)^2."""
        g = self.g
        return -0.5 + a * (2 * g.tau - self.beta) / 4 + g.w2t_f(Gw - 1 / self.iw - a / self.iw**2)

    def solve(self, tol=1e-10, maxiter=3000, mix=0.5, verbose=False):
        J2 = self.J**2
        x = self.x.copy()
        old = np.inf
        for it in range(maxiter):
            x = self.inner(x)
            _, (Gc, Gf, zf) = self.eqs(x)
            if J2 == 0:
                diff = 0.0
                break
            Gt = self.Gtau(Gf, x[1])
            St = -J2 * Gt**2 * (-Gt[::-1])
            Snew = self.g.t2w_f(St)
            diff = np.max(np.abs(Snew - self.Sf))
            if diff > old:
                mix = max(0.05, mix * 0.8)
            old = diff
            self.Sf = (1 - mix) * self.Sf + mix * Snew
            if verbose and it % 50 == 0:
                print(it, diff, x, flush=True)
            if diff < tol:
                break
        self.x = self.inner(x)
        self.diff, self.it = diff, it
        return self.x

    # ---------- observables ----------
    def chiK(self):
        """Kondo pair susceptibility at v=0 with the current Sigma_f: -T sum G_c^0 G_f."""
        v, lam, mu = self.x
        zc = self.iw + mu
        zf = self.iw - lam - self.Sf
        return -self.msum(H(zc) / zf, -1.0)

    def free_energy(self):
        """F/(N M) per flavour at fixed n_c, n_f (grand potential + mu n_c)."""
        v, lam, mu = self.x
        zc, zf, Gc, Gf = self.greens(v, lam, mu)
        z = zc - v / zf
        iw = self.iw
        sq = sqz(z)
        dL = z / (z + sq) - 0.5 + np.log1p(-D**2 / (2 * z * (z + sq)))      # Lsc(z) - log z, stable
        L = (np.log1p((zf - iw) / iw) + dL + np.log1p((z - iw) / iw)).real
        # tail of L: fit c/w^2 from the last frequencies
        w = self.g.wf
        c_tail = np.mean((L * w**2)[-20:])
        sumL = self.T * np.sum(L) + c_tail * self.tail
        SG = (self.Sf * Gf).real
        c2 = np.mean((SG * w**2)[-20:])
        sumSG = self.T * np.sum(SG) + c2 * self.tail
        Gt = self.Gtau(Gf, lam)
        phi = (self.J**2 / 4) * np.sum((Gt * (-Gt[::-1]))**2) * self.g.dt
        Omega = v / self.JK - lam * self.nf0 - sumL - 2 * np.log(2) * self.T + (lam - mu) / 2 - sumSG - phi
        return Omega + mu * self.nc0

    def nk(self, eps):
        """momentum distribution n_c(eps_k) and -Im G_c(k, i pi T)/pi."""
        v, lam, mu = self.x
        zc, zf, Gc, Gf = self.greens(v, lam, mu)
        z = zc - v / zf
        out, A = [], []
        i0 = self.M // 2
        for e in eps:
            Gk = 1 / (z - e)
            out.append(0.5 + self.msum(Gk - 1 / self.iw, mu - e))
            A.append(-Gk[i0].imag / np.pi)
        return np.array(out), np.array(A)

    def fl_params(self, nfit=4):
        """Low-frequency extrapolation of Sigma_f: lambda_t = lam + Re Sigma_f(0), 1/Z_f = 1 - dIm Sigma/dw, Im Sigma(0)."""
        v, lam, mu = self.x
        i0 = self.M // 2
        w = self.g.wf[i0:i0 + nfit]
        S = self.Sf[i0:i0 + nfit]
        pr = np.polyfit(w, S.real, 2)
        pi_ = np.polyfit(w, S.imag, 2)
        lam_t = lam + pr[-1]
        invZ = 1 - pi_[-2]
        return lam_t, invZ, pi_[-1]

    def init_from(self, other):
        """warm start: copy (v, lam, mu) and interpolate Sigma_f(i w) from another solution."""
        self.x = other.x.copy()
        w0, S0 = other.g.wf, other.Sf
        w = self.g.wf
        self.Sf = np.interp(w, w0, S0.real) + 1j * np.interp(w, w0, S0.imag)
        # beyond the old grid continue the 1/w tail of Im Sigma
        big = np.abs(w) > w0[-1]
        if np.any(big):
            c = S0.imag[-1] * w0[-1]
            self.Sf[big] = 1j * c / w[big]
        return self


def make(T, J, JK, nc=0.35, nf=0.5, wmax=80.0):
    M = int(2 ** max(12, int(np.ceil(np.log2(wmax / (np.pi * T))))))
    return Lattice(1.0 / T, M=M, J=J, JK=JK, nc=nc, nf=nf)


def luttinger(L):
    """Luttinger counts from a low-T solution: quasiparticle Fermi level and enclosed volume."""
    v, lam, mu = L.x
    lam_t, invZ, ImS0 = L.fl_params()
    if v > 0:
        eps_star = mu + v / lam_t
        mstar = 1 + v * invZ / lam_t**2
    else:
        eps_star, mstar = mu, 1.0
    return dict(eps_star=eps_star, volume=Nint(eps_star), mstar=mstar, lam_t=lam_t, invZ=invZ, ImS0=ImS0,
                gamma_qp=np.pi**2 / 3 * rho0(eps_star) * mstar)
