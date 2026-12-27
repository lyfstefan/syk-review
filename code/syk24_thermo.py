"""Large-N thermodynamics of SYK_4 + SYK_2 (Majorana): Sigma = J^2 G^3 + kappa^2 G.
E/N = -(J^2/4) int G^4 - (kappa^2/2) int G^2;  S from dS = beta dE starting at S(T->inf) = (1/2) log 2."""
import numpy as np
from sd_solver import SYKSolver


class S24(SYKSolver):
    def solve24(self, kap, G0=None, tol=1e-11, maxiter=20000, x=0.5):
        J = self.J; iw = 1j * self.wn
        Gt = -0.5 * np.ones(self.M) if G0 is None else G0.copy()
        Gw = self.t2w(Gt); dold = np.inf
        for it in range(maxiter):
            St = J**2 * Gt**3 + kap**2 * Gt
            Gn = 1.0 / (iw - self.t2w(St))
            Gm = (1 - x) * Gw + x * Gn
            d = np.sum(np.abs(Gm - Gw) ** 2) / self.beta**2
            if d > dold: x = max(0.7 * x, 0.02)
            dold = d; Gw = Gm
            Gt = (-0.5 + self.w2t(Gw - 1.0 / iw)).real
            if d < tol**2: break
        self.Gtau = Gt
        return Gt

    def energy24(self, kap):
        return (-(self.J**2 / 4) * np.sum(self.Gtau**4) - (kap**2 / 2) * np.sum(self.Gtau**2)) * self.dtau


if __name__ == "__main__":
    betas = np.logspace(-2, np.log10(800), 70)
    out = {"beta": betas}
    for kap in [0.0, 0.05, 0.1, 0.2, 0.4]:
        E = []; G = None; bp = None
        for b in betas:
            M = int(2 ** np.ceil(np.log2(max(2**12, 300 * b))))
            s = S24(b, M=M)
            G0 = None if G is None else np.interp(s.tau / b, sp.tau / bp, G)
            G = s.solve24(kap, G0=G0); sp = s; bp = b
            E.append(s.energy24(kap))
        E = np.array(E)
        # S(beta) = S_inf + int_0^beta b' dE/db' db'  (with E(beta->0) ~ -beta <H^2>)
        from scipy.interpolate import CubicSpline
        lb = np.log(betas); cs = CubicSpline(lb, E)
        dEdlb = cs(lb, 1)
        integrand = betas * dEdlb                     # beta dE/dlog(beta) = beta^2 dE/dbeta
        S = 0.5 * np.log(2) + np.concatenate([[0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(lb))])
        out[f"E{kap}"] = E; out[f"S{kap}"] = S
        print(kap, "S at T=1/800:", S[-1], "E0", E[-1], flush=True)
    np.savez("../figures/data_syk24_thermo.npz", **out)
