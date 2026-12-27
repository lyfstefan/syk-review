"""Complex SYK at general q and charge Q: test of the large-q solution with the effective coupling calJ_eff = calJ (1-4Q^2)^{(q-2)/4}.
Sigma(tau) = J^2 G(tau)^{q/2} G(beta-tau)^{q/2-1} (G(-tau) = -G(beta-tau)), calJ^2 = q J^2 / 2^{q-1} = 1.
Interaction energy E_int/N = -(2J^2/q) int_0^beta [G(tau) G(beta-tau)]^{q/2} d tau, compared with the large-q prediction
E_int/N = -(1-4Q^2) (2 pi v/(q^2 beta)) tan(pi v/2),  beta calJ_eff = pi v / cos(pi v/2).  Saves ../figures/data_csyk_largeq.npz."""
import parallel_utils as pu
import numpy as np

def run(args):
    from csyk_solver import CSYK
    from scipy.optimize import brentq
    q, bJ, Q = args; J = np.sqrt(2.0**(q - 1) / q)
    class CQ(CSYK):
        def solve_q(self, mu, tol=1e-11, maxiter=40000, x=0.3, G0=None):
            iw = 1j * self.wn
            Gt = (-0.5 * np.ones(self.M)).astype(complex) if G0 is None else G0.copy()
            Gw = self.t2w(Gt); dold = np.inf
            for it in range(maxiter):
                St = J**2 * Gt**(q // 2) * Gt[::-1]**(q // 2 - 1)
                Gn = 1.0 / (iw + mu - self.t2w(St)); Gm = (1 - x) * Gw + x * Gn
                d = np.sum(np.abs(Gm - Gw)**2) / self.beta**2
                if d > dold: x = max(0.7 * x, 0.02)
                dold = d; Gw = Gm; Gt = -0.5 + self.w2t(Gw - 1.0 / iw)
                if d < tol**2: break
            self.Gt = Gt.real; return self.Gt
    M = 2**14
    def charge(mu):
        s = CQ(bJ, M=M); s.solve_q(mu); return s.charge(), s
    q0 = charge(0.0)[0]
    mu = 0.0 if Q == 0 else brentq(lambda m: charge(m)[0] - q0 - Q, 0.0, 40.0 / bJ, xtol=1e-10)
    _, s = charge(mu); G = s.Gt
    E = -(2 * J**2 / q) * np.sum((G * G[::-1])**(q / 2)) * bJ / M
    Jeff = (1 - 4 * Q**2)**((q - 2) / 4)
    v = brentq(lambda v: np.pi * v / np.cos(np.pi * v / 2) - bJ * Jeff, 1e-12, 1 - 1e-14)
    Elq = -(1 - 4 * Q**2) * 2 * np.pi * v / (q**2 * bJ) * np.tan(np.pi * v / 2)
    return q, bJ, Q, mu, E, Elq

if __name__ == "__main__":
    tasks = [(q, bJ, Q) for q in (8, 16, 32) for bJ in (1.0, 5.0, 20.0) for Q in (0.0, 0.1, 0.2, 0.3)]
    res = pu.pmap(run, tasks, workers=12)
    arr = np.array(res); np.savez("../figures/data_csyk_largeq.npz", res=arr)
    for r in res: print("q=%d bJ=%g Q=%.1f  mu=%.4f  E_int=%.6f  large-q %.6f  ratio %.4f" % (r[0], r[1], r[2], r[3], r[4], r[5], r[4] / r[5]), flush=True)
