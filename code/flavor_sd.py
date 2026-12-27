"""Two-flavor SYK: H = sum J_{ij;kl} psi^1_i psi^1_j psi^2_k psi^2_l, N_a = x_a N, E J^2 = J^2/N^3.
Sigma_1 = J^2 (x1 x2^2/2) G1 G2^2,  Sigma_2 = J^2 (x1^2 x2/2) G1^2 G2  (Majorana conventions of sd_solver).
Conformal prediction: Delta_1 + Delta_2 = 1/2 and Delta_1 / ((1/2-Delta_1) tan^2(pi Delta_1)) = x1/x2."""
import numpy as np
from scipy.optimize import brentq
from sd_solver import SYKSolver


def delta1_pred(x1):
    x2 = 1 - x1
    return brentq(lambda d: d / ((0.5 - d) * np.tan(np.pi * d) ** 2) - x1 / x2, 1e-6, 0.5 - 1e-6)


class Flavor(SYKSolver):
    def solve2(self, x1, G0=None, tol=1e-11, maxiter=20000, x=0.4):
        x2 = 1 - x1; J = self.J; iw = 1j * self.wn
        G1 = -0.5 * np.ones(self.M) if G0 is None else G0[0].copy()
        G2 = -0.5 * np.ones(self.M) if G0 is None else G0[1].copy()
        W1, W2 = self.t2w(G1), self.t2w(G2); dold = np.inf
        for it in range(maxiter):
            S1 = self.t2w(J**2 * x1 * x2**2 / 2 * G1 * G2**2); S2 = self.t2w(J**2 * x1**2 * x2 / 2 * G1**2 * G2)
            N1 = 1 / (iw - S1); N2 = 1 / (iw - S2)
            M1 = (1 - x) * W1 + x * N1; M2 = (1 - x) * W2 + x * N2
            d = (np.sum(np.abs(M1 - W1) ** 2) + np.sum(np.abs(M2 - W2) ** 2)) / self.beta**2
            if d > dold: x = max(0.7 * x, 0.02)
            dold = d; W1, W2 = M1, M2
            G1 = (-0.5 + self.w2t(W1 - 1 / iw)).real; G2 = (-0.5 + self.w2t(W2 - 1 / iw)).real
            if d < tol**2: break
        return np.array([G1, G2])


if __name__ == "__main__":
    for x1 in [0.5, 0.3, 0.15]:
        d1 = delta1_pred(x1); G = None; sp = None; rows = []
        for b in [10, 20, 40, 80, 160, 320, 640]:
            M = int(2 ** np.ceil(np.log2(max(2**13, 200 * b))))
            s = Flavor(b, M=M)
            G0 = None if G is None else np.array([np.interp(s.tau / b, sp.tau / sp.beta, g) for g in G])
            G = s.solve2(x1, G0=G0); sp = s
            rows.append((b, -G[0][s.M // 2], -G[1][s.M // 2]))
        rows = np.array(rows)
        sl1 = np.log(rows[-2, 1] / rows[-1, 1]) / np.log(2); sl2 = np.log(rows[-2, 2] / rows[-1, 2]) / np.log(2)
        print("x1", x1, "pred 2D1", 2 * d1, "2D2", 1 - 2 * d1, "| num", sl1, sl2, flush=True)
