"""Large-N Schwinger-Dyson solver for the Majorana SYK model.

Conventions (same as the review):
    {psi_i, psi_j} = delta_ij,   G(tau) = -(1/N) sum_i <T psi_i(tau) psi_i(0)>,
    G(i w_n)^{-1} = i w_n - Sigma(i w_n),   Sigma(tau) = J^2 G(tau)^{q-1}.
Free propagator: G_0(tau) = -sgn(tau)/2,  G_0(i w_n) = 1/(i w_n).

Imaginary time is discretised on the midpoint grid tau_k = (k+1/2) beta/M,
k = 0..M-1, and the M fermionic Matsubara frequencies w_n = (2n+1) pi/beta,
n = -M/2..M/2-1.  The free part 1/(i w_n) is subtracted before Fourier
transforming back, so the jump of G at tau = 0 is treated exactly.
"""
import numpy as np


class SYKSolver:
    def __init__(self, beta, q=4, J=1.0, M=2**14):
        self.beta, self.q, self.J, self.M = beta, q, J, M
        self.dtau = beta / M
        self.tau = (np.arange(M) + 0.5) * self.dtau
        n = np.arange(-M // 2, M // 2)
        self.wn = (2 * n + 1) * np.pi / beta
        # phase factors for the midpoint grid
        self._ph = np.exp(1j * np.pi * (np.arange(M) + 0.5) / M)

    # tau -> i w_n :  G(i w_n) = int_0^beta e^{i w_n tau} G(tau)
    def t2w(self, f):
        M = self.M
        # e^{i w_n tau_k} with w_n=(2n+1)pi/beta, tau_k=(k+1/2)dtau
        # = e^{i pi (2n+1)(k+1/2)/M}
        k = np.arange(M)
        g = f * np.exp(1j * np.pi * (k + 0.5) / M)  # n-independent part
        # remaining factor e^{2 pi i n (k+1/2)/M}, n from -M/2..M/2-1
        out = np.fft.ifft(g) * M  # sum_k g_k e^{+2 pi i m k/M}, m=0..M-1
        out = np.fft.fftshift(out)  # m -> n = m - M/2 ordering
        n = np.arange(-M // 2, M // 2)
        out *= np.exp(1j * np.pi * n / M)  # the extra (1/2) in (k+1/2)
        return out * self.dtau

    # i w_n -> tau :  G(tau) = (1/beta) sum_n e^{-i w_n tau} G(i w_n)
    def w2t(self, F):
        M = self.M
        n = np.arange(-M // 2, M // 2)
        h = F * np.exp(-1j * np.pi * n / M)
        h = np.fft.ifftshift(h)
        out = np.fft.fft(h)  # sum_m h_m e^{-2 pi i m k/M}
        k = np.arange(M)
        out *= np.exp(-1j * np.pi * (k + 0.5) / M)
        return out / self.beta

    def solve(self, G0=None, tol=1e-11, maxiter=20000, x=0.5, verbose=False):
        q, J = self.q, self.J
        iw = 1j * self.wn
        Gtau = -0.5 * np.ones(self.M) if G0 is None else G0.copy()
        Gw = self.t2w(Gtau)
        diff_old = np.inf
        for it in range(maxiter):
            Sig_tau = J**2 * Gtau ** (q - 1)
            Sig_w = self.t2w(Sig_tau)
            Gw_new = 1.0 / (iw - Sig_w)
            Gw_mix = (1 - x) * Gw + x * Gw_new
            diff = np.sum(np.abs(Gw_mix - Gw) ** 2) / self.beta**2
            if diff > diff_old:
                x *= 0.5
            diff_old = diff
            Gw = Gw_mix
            Gtau = (-0.5 + self.w2t(Gw - 1.0 / iw)).real
            if diff < tol**2:
                break
        self.Gtau, self.Gw = Gtau, Gw
        self.Sig_tau = J**2 * Gtau ** (q - 1)
        self.Sig_w = self.t2w(self.Sig_tau)
        if verbose:
            print(f"beta={self.beta} iters={it} diff={diff:.2e} x={x}")
        return Gtau

    # thermodynamics per fermion -------------------------------------------
    def energy(self):
        """E/N = -(J^2/q) int_0^beta G^q."""
        return -(self.J**2 / self.q) * np.sum(self.Gtau**self.q) * self.dtau

    def logZ(self):
        """log Z / N = 1/2 log 2 + 1/2 sum_n log(1 - Sigma_n/(i w_n))
        - (beta/2)(1-1/q) J^2 int_0^beta G^q."""
        iw = 1j * self.wn
        s = 0.5 * np.sum(np.log(1.0 - self.Sig_w / iw)).real
        # tail beyond the frequency cutoff: Sigma(iw) ~ c/(iw) with
        # c = -2 Sigma(0^+) = -2 J^2 (-1/2)^{q-1}, so log(1 - Sigma/iw) ~ c/w^2
        c = -2 * self.J**2 * (-0.5) ** (self.q - 1)
        s += c * self.beta**2 / (2 * np.pi**2 * self.M)
        term = 0.5 * self.beta * (1 - 1 / self.q) * self.J**2 * np.sum(self.Gtau**self.q) * self.dtau
        return 0.5 * np.log(2) + s - term


def conformal_G(tau, beta, q=4, J=1.0):
    D = 1.0 / q
    b = ((0.5 - D) * np.tan(np.pi * D) / (np.pi * J**2)) ** D
    return -b * (np.pi / (beta * np.sin(np.pi * tau / beta))) ** (2 * D)


if __name__ == "__main__":
    for bJ in [1.0, 10.0, 50.0]:
        s = SYKSolver(bJ, q=4, M=2**15)
        s.solve(verbose=True)
        E = s.energy()
        lz = s.logZ()
        print(f"betaJ={bJ}: E/N={E:.6f}  logZ/N={lz:.6f}  S/N={lz + bJ*E:.6f}")
    # q=2 check against exact energy
    s = SYKSolver(20.0, q=2, M=2**15); s.solve(verbose=True)
    from scipy.integrate import quad
    th = lambda b: quad(lambda t: (np.cos(t)**2/np.pi)*np.log1p(np.exp(-2*b*np.sin(t))), 0, np.pi)[0]
    print("q=2 logZ numeric", s.logZ(), "exact (with E0 shift)", th(20.0) + 20.0*(2/(3*np.pi)))
