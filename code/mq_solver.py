"""Maldacena-Qi coupled SYK: H = H_L + H_R + i mu sum_j psi_L^j psi_R^j  (q = 4, J_R = J_L).

Large-N SD equations in imaginary time (convention G_ab = -<T psi_a psi_b>):
   G(i w)^{-1} = i w - h - Sigma(i w),   h = [[0, i mu], [-i mu, 0]],
   Sigma_ab(tau) = J^2 G_ab(tau)^{q-1}.
Uses the midpoint Matsubara grid of sd_solver.SYKSolver.
"""
import numpy as np
from sd_solver import SYKSolver


class MQSolver(SYKSolver):
    def __init__(self, beta, mu, q=4, J=1.0, M=2**14):
        super().__init__(beta, q=q, J=J, M=M)
        self.mu = mu

    def solve(self, G0=None, tol=1e-10, maxiter=8000, x=0.3):
        q, J, mu = self.q, self.J, self.mu
        iw = 1j * self.wn
        if G0 is None:   # free solution with the coupling only
            G0 = self.free_tau()
        Gt = G0.copy()
        Gw = np.array([[self.t2w(Gt[a, b]) for b in range(2)] for a in range(2)])
        dold = np.inf
        for it in range(maxiter):
            St = J**2 * Gt ** (q - 1)
            Sw = np.array([[self.t2w(St[a, b]) for b in range(2)] for a in range(2)])
            A11 = iw - Sw[0, 0]; A22 = iw - Sw[1, 1]
            A12 = -1j * mu - Sw[0, 1]; A21 = 1j * mu - Sw[1, 0]
            det = A11 * A22 - A12 * A21
            Gn = np.array([[A22 / det, -A12 / det], [-A21 / det, A11 / det]])
            Gm = (1 - x) * Gw + x * Gn
            d = np.sum(np.abs(Gm - Gw) ** 2) / self.beta**2
            if d > dold: x = max(0.7 * x, 0.05)
            dold = d; Gw = Gm
            Gt = np.empty((2, 2, self.M), dtype=complex)
            for a in range(2):
                for b in range(2):
                    sub = 1.0 / iw if a == b else 0.0
                    Gt[a, b] = (-0.5 if a == b else 0.0) + self.w2t(Gw[a, b] - sub)
            # enforce the symmetries of the wormhole solution
            gll = 0.5 * (Gt[0, 0].real + Gt[1, 1].real); gll = 0.5 * (gll + gll[::-1])
            glr = 0.5 * (Gt[0, 1].imag - Gt[1, 0].imag); glr = 0.5 * (glr - glr[::-1])
            Gt[0, 0] = Gt[1, 1] = gll; Gt[0, 1] = 1j * glr; Gt[1, 0] = -1j * glr
            if d < tol**2: break
        self.Gt, self.Gw, self.iters = Gt, Gw, it
        return Gt

    def free_tau(self):
        """G for H = i mu psi_L psi_R alone (exact, used as a starting point)."""
        mu, b, t = self.mu, self.beta, self.tau
        # eigenvalues +-mu/2 of the two-Majorana system: G_LL = -cosh(mu(b/2-t))/(2cosh(mu b/2)),
        # G_LR = -i sinh(mu(b/2-t))/(2cosh(mu b/2)) (sign fixed by h)
        G = np.zeros((2, 2, self.M), dtype=complex)
        c = np.cosh(mu * b / 2)
        G[0, 0] = G[1, 1] = -np.cosh(mu * (b / 2 - t)) / (2 * c)
        G[0, 1] = -1j * np.sinh(mu * (b / 2 - t)) / (2 * c)
        G[1, 0] = -G[0, 1]
        return G


def gap_from(G, s, lo=0.3, hi=0.45):
    """fit G_LL(tau) ~ e^{-E tau} on lo*beta < tau < hi*beta"""
    t = s.tau; m = (t > lo * s.beta) & (t < hi * s.beta)
    y = np.log(np.abs(G[0, 0][m].real))
    return -np.polyfit(t[m], y, 1)[0]


def regrid(G, s_old, s_new):
    """interpolate G(tau/beta) from one grid to another"""
    x0 = s_old.tau / s_old.beta; x1 = s_new.tau / s_new.beta
    out = np.empty((2, 2, s_new.M), dtype=complex)
    for a in range(2):
        for b in range(2):
            out[a, b] = np.interp(x1, x0, G[a, b].real) + 1j * np.interp(x1, x0, G[a, b].imag)
    return out


def anneal(mu, betas, M=2**15, G=None, s_prev=None):
    for beta in betas:
        s = MQSolver(beta, mu, M=M)
        G0 = None if G is None else regrid(G, s_prev, s)
        G = s.solve(G0=G0, tol=1e-9); s_prev = s
    return G, s


if __name__ == "__main__":
    import sys
    # check free limit J=0
    s = MQSolver(10.0, 0.5, J=0.0, M=2**12); G = s.solve()
    print("free check", np.max(np.abs(G - s.free_tau())), s.iters)
    out = {}
    if sys.argv[1:] == ["gap"]:
        mus = np.array([0.04, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4])
        gaps = []
        for mu in mus:
            G, s = anneal(mu, [20., 50., 100., 200., 300.], M=2**15)
            Eg = gap_from(G, s); gaps.append(Eg)
            print(mu, Eg, s.iters, "GLR(0)", G[0, 1][0], flush=True)
        np.savez("../figures/data_mq_gap.npz", mu=mus, gap=np.array(gaps))
    if sys.argv[1:] == ["hyst"]:
        mu = 0.05
        Ts = np.linspace(0.005, 0.05, 19)
        up, down = [], []
        G = None
        for T in Ts:                    # heating, start from wormhole
            s = MQSolver(1 / T, mu, M=2**15)
            if G is None:
                G, s = anneal(mu, [20., 50., 100., 1 / T], M=2**15)
            else:
                G = s.solve(G0=regrid(G, sp, s))
            sp = s; up.append(abs(G[0, 1][0]))
            print("up", T, up[-1], s.iters, flush=True)
        G = None
        for T in Ts[::-1]:              # cooling, start from two black holes
            s = MQSolver(1 / T, mu, M=2**15)
            if G is None:
                G0 = s.free_tau(); G0[0, 1] *= 0; G0[1, 0] *= 0
                G0[0, 0] = G0[1, 1] = -0.5 * np.ones(s.M)
                G = s.solve(G0=G0)
            else:
                G = s.solve(G0=regrid(G, sp, s))
            sp = s; down.append(abs(G[0, 1][0]))
            print("down", T, down[-1], s.iters, flush=True)
        np.savez("../figures/data_mq_hyst.npz", T=Ts, up=np.array(up), down=np.array(down[::-1]), mu=mu)
