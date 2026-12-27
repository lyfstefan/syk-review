"""Large-M saddle point of the random t-J model with fermionic spinons f and bosonic holons b
(SU(M) spin, M' = k M holon flavours, electron c = f b^+, constraint f^+f + b^+b = M/2).

Conventions (as in the review): G_a(tau) = -<T a(tau) a^+(0)> for a = f, b.
    G_f(i w_n)^{-1} = i w_n + mu_f - Sigma_f(i w_n),      w_n = (2n+1) pi T
    G_b(i v_n)^{-1} = i v_n + mu_b - Sigma_b(i v_n),      v_n = 2 n pi T
    Sigma_f(tau) = -J^2 G_f(tau)^2 G_f(-tau) + k t^2 G_f(tau) G_b(tau) G_b(-tau)
    Sigma_b(tau) = -t^2 G_f(tau) G_f(-tau) G_b(tau)
    G_f(0^-) = <f^+f>/M = 1/2 - k p,     -G_b(0^-) = <b^+b>/M' = p.
On 0 < tau < beta:  G_f(-tau) = -G_f(beta - tau),  G_b(-tau) = G_b(beta - tau).
Electron: G_c(tau) = -G_f(tau) G_b(-tau);  local spin correlator chi(tau) = -G_f(tau) G_f(-tau).

Discretization: midpoint grid tau_j = (j+1/2) beta/M. Before transforming to tau the free propagator
1/(i w + mu) with the current mu is subtracted and added back analytically, so the jumps at tau = 0 are exact
and the remainder decays as 1/w^3.  The densities are evaluated from the same subtracted Matsubara sums.
The boson chemical potential is parametrized by m = -1/G_b(i v = 0) = Sigma_b(0) - mu_b > 0; holon
condensation would show up as m << T with T/m (the zero-mode occupation) a finite fraction of p.
"""
import numpy as np
from scipy.optimize import brentq


class TJSolver:
    def __init__(self, beta, p, k=0.5, t=1.0, J=1.0, M=2**14):
        self.beta, self.p, self.k, self.t, self.J, self.M = beta, p, k, t, J, M
        self.dtau = beta / M
        self.tau = (np.arange(M) + 0.5) * self.dtau
        n = np.arange(-M // 2, M // 2)
        self.n = n
        self.wn = (2 * n + 1) * np.pi / beta
        self.vn = 2 * n * np.pi / beta
        self.kk = np.arange(M)

    # ---- Fourier transforms on the midpoint grid --------------------------------------------
    def t2w(self, f, bos=False):
        """F(i w_n) = int_0^beta e^{i w_n tau} f(tau)."""
        M, k, n = self.M, self.kk, self.n
        g = f * np.exp(1j * np.pi * (k + 0.5) / M) if not bos else f.astype(complex)
        out = np.fft.fftshift(np.fft.ifft(g) * M)
        return out * np.exp(1j * np.pi * n / M) * self.dtau

    def w2t(self, F, bos=False):
        """f(tau_j) = T sum_n e^{-i w_n tau_j} F(i w_n)."""
        M, k, n = self.M, self.kk, self.n
        out = np.fft.fft(np.fft.ifftshift(F * np.exp(-1j * np.pi * n / M)))
        if not bos:
            out = out * np.exp(-1j * np.pi * (k + 0.5) / M)
        return out / self.beta

    # ---- free propagators 1/(i w + mu) in imaginary time, 0 < tau < beta -------------------
    def g0f(self, mu):
        return -np.exp(mu * self.tau - np.logaddexp(0.0, self.beta * mu))

    def g0b(self, mu):          # requires mu < 0
        return -np.exp(mu * self.tau) / (-np.expm1(self.beta * mu))

    # ---- densities from subtracted Matsubara sums -------------------------------------------
    def nf_of(self, mu, Sf):
        iw = 1j * self.wn
        d = 1.0 / (iw + mu - Sf) - 1.0 / (iw + mu)
        return np.exp(-np.logaddexp(0.0, -self.beta * mu)) + np.sum(d.real) / self.beta

    def nb_of(self, m, Sb, Sb0):
        iv = 1j * self.vn
        mu = Sb0 - m
        d = 1.0 / (iv + mu - Sb) - 1.0 / (iv + mu)
        with np.errstate(over="ignore"):
            nfree = 1.0 / np.expm1(-self.beta * mu)
        return nfree - np.sum(d.real) / self.beta

    # ---- self-energies ----------------------------------------------------------------------
    def sigmas(self, Gf, Gb):
        t2, J2, k = self.t**2, self.J**2, self.k
        Gfr, Gbr = Gf[::-1], Gb[::-1]            # G(beta - tau)
        Sf = J2 * Gf**2 * Gfr + k * t2 * Gf * Gb * Gbr
        Sb = t2 * Gf * Gfr * Gb
        return Sf, Sb

    def solve(self, Gf=None, Gb=None, tol=1e-9, maxiter=4000, x=0.4, verbose=False):
        beta, p, k = self.beta, self.p, self.k
        nf_t, nb_t = 0.5 - k * p, p
        iw, iv = 1j * self.wn, 1j * self.vn
        if Gf is None:
            Gf = self.g0f(np.log(nf_t / (1 - nf_t)) / beta)
        if Gb is None:
            Gb = self.g0b(-np.log(1 + 1 / nb_t) / beta)
        muf, m = 0.0, 1.0
        err_old = np.inf
        for it in range(maxiter):
            Sft, Sbt = self.sigmas(Gf, Gb)
            Sf, Sb = self.t2w(Sft), self.t2w(Sbt, bos=True)
            Sb0 = Sb[self.M // 2].real
            # chemical potentials
            lo, hi = muf - 1.0, muf + 1.0
            while self.nf_of(lo, Sf) > nf_t: lo -= 2.0
            while self.nf_of(hi, Sf) < nf_t: hi += 2.0
            muf = brentq(lambda mu: self.nf_of(mu, Sf) - nf_t, lo, hi, xtol=1e-13)
            fb = lambda lm: self.nb_of(np.exp(lm), Sb, Sb0) - nb_t
            lo, hi = np.log(m) - 1.0, np.log(m) + 1.0
            while fb(lo) < 0: lo -= 2.0
            while fb(hi) > 0: hi += 2.0
            m = np.exp(brentq(fb, lo, hi, xtol=1e-13))
            mub = Sb0 - m
            Gfw = 1.0 / (iw + muf - Sf)
            Gbw = 1.0 / (iv + mub - Sb)
            Gf_new = self.g0f(muf) + self.w2t(Gfw - 1.0 / (iw + muf)).real
            Gb_new = self.g0b(mub) + self.w2t(Gbw - 1.0 / (iv + mub), bos=True).real
            err = max(np.max(np.abs(Gf_new - Gf)), np.max(np.abs(Gb_new - Gb)))
            if err > err_old:
                x = max(0.7 * x, 0.03)
            err_old = err
            Gf = (1 - x) * Gf + x * Gf_new
            Gb = (1 - x) * Gb + x * Gb_new
            if verbose and it % 50 == 0:
                print(f"   it={it} err={err:.2e} x={x:.3f} muf={muf:.5f} mub={mub:.5f} m={m:.3e}", flush=True)
            if err < tol:
                break
        self.Gf, self.Gb, self.muf, self.mub, self.m = Gf, Gb, muf, mub, m
        self.Gfw, self.Gbw, self.Sfw, self.Sbw = Gfw, Gbw, Sf, Sb
        self.iters, self.err, self.converged = it + 1, err, err < tol
        return self

    # ---- observables ------------------------------------------------------------------------
    def mid(self, G):
        M = self.M
        return 0.5 * (G[M // 2 - 1] + G[M // 2])

    def at(self, G, frac):
        """Linear interpolation of G at tau = frac * beta."""
        return np.interp(frac * self.beta, self.tau, G)

    def asym(self, G):
        """E from the conformal form G ~ exp(-2 pi E (tau/beta - 1/2)): log[G(beta/4)/G(3beta/4)] = pi E."""
        return np.log(self.at(G, 0.25) / self.at(G, 0.75)) / np.pi

    def Gc(self):
        return -self.Gf * self.Gb[::-1]

    def chi(self):
        return self.Gf * self.Gf[::-1]

    def chi0(self):
        return np.sum(self.chi()) * self.dtau

    def n0frac(self):
        """Occupation of the zero Matsubara mode of the holon, T |G_b(0)| / p."""
        return 1.0 / (self.beta * self.m * self.p)


if __name__ == "__main__":
    # Check 1: t = 0 decouples the spinons, which then obey complex SYK at charge Q = -k p.
    from csyk_solver import CSYK
    s = TJSolver(50.0, 0.3, k=0.5, t=0.0, J=1.0, M=2**14).solve(tol=1e-11)
    c = CSYK(50.0, M=2**14); Gc = c.solve_c(s.muf)
    print(f"t=0: mu_f={s.muf:.6f}  n_f={0.5-0.5*0.3:.4f};  complex SYK at this mu: n={c.charge()+0.5:.5f},"
          f" max|G_f - G_cSYK| = {np.max(np.abs(s.Gf - Gc)):.2e}")
    # Check 2: densities read off at the ends of the tau grid agree with the targets
    s = TJSolver(20.0, 0.3, M=2**14).solve(tol=1e-11, verbose=False)
    ext = lambda G: 1.5 * G[-1] - 0.5 * G[-2]
    print(f"beta=20, p=0.3: iters={s.iters}, -G_f(beta^-)={-ext(s.Gf):.6f} (target {0.5-0.15:.6f}),"
          f" -G_b(beta^-)={-ext(s.Gb):.6f} (target 0.3)")
    print(f"   mu_f={s.muf:.5f} mu_b={s.mub:.5f} m={s.m:.4e} zero-mode fraction={s.n0frac():.4f}")
    # Check 3: grid convergence
    s2 = TJSolver(20.0, 0.3, M=2**16).solve(tol=1e-11)
    print(f"   M=2^14 vs 2^16: G_f(beta/2) {s.mid(s.Gf):.7f} {s2.mid(s2.Gf):.7f};  G_b(beta/2) {s.mid(s.Gb):.7f} {s2.mid(s2.Gb):.7f}")
