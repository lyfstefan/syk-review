"""Complex SYK (q=4) at chemical potential mu: G(i w) = 1/(i w + mu - Sigma), Sigma(tau) = -J^2 G(tau)^2 G(-tau),
with G(tau) = -<T c(tau) c^+>, G(-tau) = -G(beta - tau).  Checks the Luttinger-like relation E(Q)."""
import numpy as np
from sd_solver import SYKSolver


class CSYK(SYKSolver):
    def solve_c(self, mu, tol=1e-10, maxiter=20000, x=0.3, G0=None):
        J = self.J; iw = 1j * self.wn
        Gt = (-0.5 * np.ones(self.M)).astype(complex) if G0 is None else G0.copy()
        Gw = self.t2w(Gt); dold = np.inf
        for it in range(maxiter):
            St = -J**2 * Gt**2 * (-Gt[::-1])
            Sw = self.t2w(St)
            Gn = 1.0 / (iw + mu - Sw)
            Gm = (1 - x) * Gw + x * Gn
            d = np.sum(np.abs(Gm - Gw) ** 2) / self.beta**2
            if d > dold: x = max(0.7 * x, 0.02)
            dold = d; Gw = Gm
            Gt = -0.5 + self.w2t(Gw - 1.0 / iw)
            if d < tol**2: break
        self.Gt = Gt.real; self.iters = it
        return self.Gt

    def charge(self):
        return -self.Gt[-1] - 0.5          # n = <c^+ c> = G(0^-) = -G(beta^-)

    def asym(self):
        i1, i3 = self.M // 4, 3 * self.M // 4
        return np.log(self.Gt[i1] / self.Gt[i3]) / np.pi


if __name__ == "__main__":
    out = []
    G = None
    for mu in [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]:
        s = CSYK(200.0, M=2**15)
        G = s.solve_c(mu, G0=None if G is None else G.astype(complex))
        out.append((mu, s.charge(), s.asym(), s.iters)); print(out[-1], flush=True)
    np.save("../figures/data_csyk_num.npy", np.array(out))
