"""Spinful complex SYK with an all-to-all pair-hopping attraction: Nambu Schwinger-Dyson solver (Matsubara axis).

Model (N orbitals, spin up/down, half filling mu = 0):
    H = sum_{ijkl} sum_{s s'} J_{ij;kl} c^+_{i s} c^+_{j s'} c_{k s'} c_{l s}  -  (U/N) sum_{ij} c^+_{i up} c^+_{i dn} c_{j dn} c_{j up},
    <|J_{ij;kl}|^2> = J^2 / (8 N^3).
Conventions: G(tau) = -<T c(tau) c^+(0)>,  F(tau) = -<T c_up(tau) c_dn(0)> (real, even),
    i wt_n = i w_n - Sigma(i w_n)   (wt_n real and odd at half filling),
    G_n = -i wt_n / (wt_n^2 + D_n^2),   F_n = D_n / (wt_n^2 + D_n^2),
    Sigma(tau) = J^2 G(tau)^2 G(beta-tau) + eta J^2 G(tau) F(tau)^2,
    D(tau)     = U delta(tau) F(0) + eta J^2 G(tau) G(beta-tau) F(tau) + kappa J^2 F(tau)^3.
eta = kappa = 0: independent complex couplings (the main model; D_n = Delta = U F(0) is a constant).
kappa = 1: real couplings; eta = <J_{ij;kl} J_{ik;jl}>/<J^2> in [-1, 1] (eta = +1: real orbitals, attraction from the SYK term itself).

Free energy per orbital (eta = kappa = 0):
    beta F/N = -2 log 2 - sum_n log[(wt_n^2 + Delta^2)/w_n^2] - 2 sum_n Sigma_n G_n - (J^2/2) beta int_0^beta G(tau)^2 G(beta-tau)^2 + beta Delta^2/U,
    E/N = -J^2 int_0^beta G(tau)^2 G(beta-tau)^2 - Delta^2/U,     S/N = beta (E - F)/N.
"""
import numpy as np
from sd_solver import SYKSolver


class SCSYK(SYKSolver):
    def __init__(self, beta, J=1.0, M=2**14):
        super().__init__(beta, q=4, J=J, M=M)
        self.tail = beta / (np.pi**2 * M)          # T sum_{|n| >= M/2} 1/w_n^2

    # ---- solve the normal part at a fixed constant gap Delta (eta = kappa = 0) ----
    def solve_fixed(self, Delta=0.0, G0=None, tol=1e-12, maxiter=3000, x=0.5):
        J, wn = self.J, self.wn
        Gt = -0.5 * np.ones(self.M) if G0 is None else G0.copy()
        wt = wn.copy(); dold = np.inf
        for it in range(maxiter):
            St = J**2 * Gt**2 * Gt[::-1]
            wt_new = wn + J**2 / (4 * wn) - self.t2w(St + J**2 / 8).imag     # Sigma(0+) = -J^2/8 is subtracted and transformed exactly
            d = np.sqrt(np.mean(((wt_new - wt) / wt) ** 2))               # relative change (round-off floor ~1e-15 at any beta)
            if d > dold: x = max(0.7 * x, 0.05)
            dold = d
            wt = (1 - x) * wt + x * wt_new
            Gw = -1j * wt / (wt**2 + Delta**2)
            Gt = (-0.5 + self.w2t(Gw - 1.0 / (1j * wn))).real
            if d < tol: break
        self.Gt, self.wt, self.Delta, self.iters, self.err = Gt, wt, Delta, it, d
        self.Fw = Delta / (wt**2 + Delta**2)
        return self

    def g(self):
        """T sum_n 1/(wt_n^2 + Delta^2): equals 1/U at a solution of the gap equation (pair susceptibility if Delta = 0)."""
        return np.sum(1.0 / (self.wt**2 + self.Delta**2)) / self.beta + self.tail

    def F0(self):
        return self.Delta * self.g()

    def free_energy(self, U=None):
        """beta F/N, E/N, S/N for the constant-gap solution (U from the gap equation if not given)."""
        b, J, D = self.beta, self.J, self.Delta
        if U is None: U = 1.0 / self.g() if D > 0 else np.inf
        lg = np.sum(np.log((self.wt**2 + D**2) / self.wn**2)) + (J**2 / 2 + D**2) * b * self.tail
        I4 = np.sum(self.Gt**2 * self.Gt[::-1] ** 2) * self.dtau
        # -2 sum_n Sigma_n G_n = +2 beta int Sigma(tau) G(beta - tau) = 2 beta J^2 I4
        bF = -2 * np.log(2) - lg + 2 * b * J**2 * I4 - 0.5 * b * J**2 * I4 + (b * D**2 / U if D > 0 else 0.0)
        E = -J**2 * I4 - (D**2 / U if D > 0 else 0.0)
        return bF, E, b * E - bF

    def EJ(self):
        """int_0^beta F(tau)^2 dtau = T sum_n F_n^2: the Josephson energy per bond is 2 N t^2 times this."""
        return np.sum(self.Fw**2) / self.beta

    # ---- general ensemble: frequency-dependent gap function ----
    def solve_general(self, U=0.0, eta=0.0, kappa=0.0, D0=None, wt0=None, tol=1e-11, maxiter=40000, x=0.3, seed=1e-3):
        J, wn, b = self.J, self.wn, self.beta
        wt = wn + np.sign(wn) * 0.3 if wt0 is None else wt0.copy()
        Dn = seed * np.ones(self.M) if D0 is None else D0.copy()
        dold = np.inf
        for it in range(maxiter):
            den = wt**2 + Dn**2
            Gt = (-0.5 + self.w2t(-1j * wt / den - 1.0 / (1j * wn))).real
            Fw = Dn / den
            Ft = self.w2t(Fw).real
            F0 = np.sum(Fw) / b + Dn[-1] * self.tail
            St = J**2 * Gt**2 * Gt[::-1] + eta * J**2 * Gt * Ft**2
            Dt = eta * J**2 * Gt * Gt[::-1] * Ft + kappa * J**2 * Ft**3
            wt_new = wn + J**2 / (4 * wn) - self.t2w(St + J**2 / 8).imag
            Dn_new = U * F0 + self.t2w(Dt).real
            d = np.sqrt(np.mean(((wt_new - wt) / wt) ** 2 + ((Dn_new - Dn) / (np.abs(wt) + np.abs(Dn))) ** 2))
            if d > dold: x = max(0.7 * x, 0.02)
            dold = d
            wt = (1 - x) * wt + x * wt_new; Dn = (1 - x) * Dn + x * Dn_new
            if d < tol: break
        self.Gt, self.Ft, self.wt, self.Dn, self.iters, self.err = Gt, Ft, wt, Dn, it, d
        return self

    def lam_max(self, U=0.0, eta=0.0, nmax=1024):
        """Largest eigenvalue of the linearized gap equation D_n = T sum_m [U + eta J^2 P(w_n - w_m)] |G_m|^2 D_m,
        P(tau) = G(tau) G(beta - tau), on the normal state (call solve_fixed(0) first)."""
        M, b = self.M, self.beta
        Pt = self.Gt * self.Gt[::-1]
        # bosonic transform of P on the midpoint grid
        k = np.arange(M); m = np.arange(0, 2 * nmax)
        Pw = np.array([np.sum(Pt * np.cos(2 * np.pi * mm * (k + 0.5) / M)) for mm in m]) * self.dtau
        n0 = M // 2
        idx = np.arange(n0 - nmax, n0 + nmax)
        G2 = 1.0 / self.wt[idx] ** 2
        nn = np.arange(-nmax, nmax)
        K = (U + eta * self.J**2 * Pw[np.abs(nn[:, None] - nn[None, :])]) * G2[None, :] / b
        ev = np.linalg.eigvals(K)
        return np.max(ev.real)


def grid(beta, dt=0.04, Mmin=2**13, Mmax=2**21):
    M = Mmin
    while beta / M > dt and M < Mmax: M *= 2
    return M


def chi_pair(beta, G0=None):
    s = SCSYK(beta, M=grid(beta)).solve_fixed(0.0, G0=G0)
    return s.g(), s


def gap_at(beta, U, Dguess=None, M=None, xtol=1e-10):
    """Solve the gap equation 1/U = g(Delta) at inverse temperature beta by root finding in Delta. Returns (Delta, solver)."""
    from scipy.optimize import brentq
    M = M or grid(beta)
    s = SCSYK(beta, M=M)
    st = {"G": None}
    def f(D):
        s.solve_fixed(D, G0=st["G"]); st["G"] = s.Gt
        return s.g() - 1.0 / U
    if f(1e-7) <= 0: return 0.0, s.solve_fixed(0.0)
    lo, hi = 1e-7, max(U, 1e-3)
    while f(hi) > 0: hi *= 2
    D = brentq(f, lo, hi, xtol=xtol, rtol=1e-12)
    s.solve_fixed(D, G0=st["G"])
    return D, s


def gap_stable(beta, U, M=None, nscan=40):
    """Largest solution Delta of g(Delta, T) = 1/U (the stable branch; the transition is first order at small U). Returns (Delta, solver)."""
    from scipy.optimize import brentq
    M = M or grid(beta)
    s = SCSYK(beta, M=M); st = {"G": None}
    def f(D):
        s.solve_fixed(D, G0=st["G"]); st["G"] = s.Gt
        return s.g() - 1.0 / U
    T = 1.0 / beta
    Ds = np.exp(np.linspace(np.log(max(2 * U, 1.0)), np.log(1e-3 * np.sqrt(T * (1 + T))), nscan))
    fp = f(Ds[0])
    for a, b in zip(Ds[:-1], Ds[1:]):
        fb = f(b)
        if fp < 0 <= fb:
            D = brentq(f, b, a, xtol=1e-12, rtol=1e-11); s.solve_fixed(D, G0=st["G"]); return D, s
        fp = fb
    return 0.0, s.solve_fixed(0.0)


if __name__ == "__main__":
    # checks: (1) J -> 0 limit, Delta = (U/2) tanh(beta Delta/2) and the exact free energy; (2) normal-state entropy -> 4 s0 = 0.9297
    s = SCSYK(10.0, J=1e-6, M=2**14)
    U = 1.0
    from scipy.optimize import brentq
    Dex = brentq(lambda D: D - 0.5 * U * np.tanh(5.0 * D), 1e-3, 1.0)
    D, _ = Dex, s.solve_fixed(Dex)
    print(f"J=0: 1/g = {1/s.g():.8f} (U = {U}),  beta F = {s.free_energy(U)[0]:.8f}  exact {-np.log(4*np.cosh(5*Dex)**2) + 10*Dex**2/U:.8f}")
    for bJ in (50.0, 200.0, 800.0):
        chi, s = chi_pair(bJ)
        bF, E, S = s.free_energy()
        print(f"beta J = {bJ}: chi J = {chi:.6f}, sqrt(pi) chi J - log(beta J) = {np.sqrt(np.pi)*chi - np.log(bJ):.5f}, E/N = {E:.6f}, S/N = {S:.5f} (4 s0 = 0.9297), iters {s.iters}")
