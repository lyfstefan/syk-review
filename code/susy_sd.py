"""Large-N Schwinger-Dyson equations of N=1 supersymmetric SYK (hat q = 3), conventions of Fu, Gaiotto, Maldacena, Sachdev:
G_pp(tau) = <T psi psi> (free: sgn/2), G_bb free = -delta(tau);
G_pp(i w)^{-1} = -i w - S_pp(i w),  G_bb(i W)^{-1} = -1 - S_bb(i W),
S_pp(tau) = 2 J G_bb(tau) G_pp(tau),  S_bb(tau) = J G_pp(tau)^2.
The delta-function part of G_bb drops out of S_pp because G_pp(0) = 0 by antisymmetry."""
import numpy as np
from ysyk_solver import YSYK


class SUSY(YSYK):
    def solve_susy(self, J=1.0, tol=1e-11, maxiter=20000, x=0.5, G0=None):
        iw = 1j * self.wf
        Gp = 0.5 * np.ones(self.M) if G0 is None else G0.copy()
        Gw = self.t2w(Gp, True); dold = np.inf
        for it in range(maxiter):
            Sbb = self.t2w(J * Gp**2, False).real
            Gbt = (self.w2t(Sbb / (1 + Sbb), False)).real          # regular part of G_bb(tau)
            Spp = self.t2w(2 * J * Gbt * Gp, True)
            Gn = 1.0 / (-iw - Spp)
            Gm = (1 - x) * Gw + x * Gn
            d = np.sum(np.abs(Gm - Gw) ** 2) / self.beta**2
            if d > dold: x = max(0.7 * x, 0.02)
            dold = d; Gw = Gm
            Gp = (0.5 + self.w2t(Gw + 1.0 / iw, True)).real
            if d < tol**2: break
        self.Gp, self.Gbt, self.iters = Gp, Gbt, it
        return Gp


if __name__ == "__main__":
    G = None; sp = None; rows = []
    for b in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        M = 2**14 if b < 100 else (2**16 if b < 600 else 2**17)
        s = SUSY(b, M=M)
        G0 = None if G is None else np.interp(s.tau / b, sp.tau / sp.beta, G)
        G = s.solve_susy(G0=G0); sp = s
        rows.append((b, G[s.M // 2], s.Gbt[s.M // 2], s.iters)); print(rows[-1], flush=True)
    rows = np.array(rows)
    for i in range(1, len(rows)):
        print(rows[i, 0], "slope G_pp", np.log(rows[i - 1, 1] / rows[i, 1]) / np.log(rows[i, 0] / rows[i - 1, 0]),
              "slope G_bb", np.log(abs(rows[i - 1, 2] / rows[i, 2])) / np.log(rows[i, 0] / rows[i - 1, 0]))
    np.save("../figures/data_susy_sd.npy", rows)
