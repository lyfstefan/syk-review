"""Equilibrium of H = H_SYK4 + i eps sum psi_o psi_e at large N (flavor-diagonal self-energy), for the KB quench comparison."""
import numpy as np
from mq_solver import MQSolver, regrid


class PairSolver(MQSolver):
    def solve(self, G0=None, tol=1e-10, maxiter=8000, x=0.3):
        q, J, mu = self.q, self.J, self.mu
        iw = 1j * self.wn
        Gt = self.free_tau() if G0 is None else G0.copy()
        Gw = np.array([[self.t2w(Gt[a, b]) for b in range(2)] for a in range(2)])
        dold = np.inf
        for it in range(maxiter):
            Sd = self.t2w(J**2 * Gt[0, 0] ** (q - 1))
            A11 = iw - Sd; A22 = iw - Sd; A12 = -1j * mu + 0 * iw; A21 = 1j * mu + 0 * iw
            det = A11 * A22 - A12 * A21
            Gn = np.array([[A22 / det, -A12 / det], [-A21 / det, A11 / det]])
            Gm = (1 - x) * Gw + x * Gn
            d = np.sum(np.abs(Gm - Gw) ** 2) / self.beta**2
            if d > dold: x = max(0.7 * x, 0.05)
            dold = d; Gw = Gm
            Gt = np.empty((2, 2, self.M), complex)
            for a in range(2):
                for b in range(2):
                    sub = 1.0 / iw if a == b else 0.0
                    Gt[a, b] = (-0.5 if a == b else 0.0) + self.w2t(Gw[a, b] - sub)
            gll = 0.5 * (Gt[0, 0].real + Gt[1, 1].real); gll = 0.5 * (gll + gll[::-1])
            glr = 0.5 * (Gt[0, 1].imag - Gt[1, 0].imag); glr = 0.5 * (glr - glr[::-1])
            Gt[0, 0] = Gt[1, 1] = gll; Gt[0, 1] = 1j * glr; Gt[1, 0] = -1j * glr
            if d < tol**2: break
        self.Gt = Gt
        return Gt

    def energy(self):
        """E/N and |<psi_o psi_e>| (the latter equals the KB quantity oe)."""
        g0 = self.Gt[0, 1][0]                       # G_oe(0^+) ~ -i g
        E0 = -(1j * self.mu / 2) * g0
        E4 = -(self.J**2 / 4) * np.sum(self.Gt[0, 0].real ** 4) * self.dtau
        return (E0 + E4).real, abs(g0)


def T_of_energy(eps, Etarget, Ts):
    rows = []
    G = None; sp = None
    for T in Ts:                                    # from high to low temperature
        s = PairSolver(1 / T, eps, M=2**14)
        Gs = s.solve(G0=None if G is None else regrid(G, sp, s)); G = Gs; sp = s
        E, g = s.energy(); rows.append((T, E, g)); print(T, E, g, flush=True)
    rows = np.array(rows)
    Tf = np.interp(Etarget, rows[::-1, 1], rows[::-1, 0])
    gf = np.interp(Etarget, rows[::-1, 1], rows[::-1, 2])
    return Tf, gf, rows


if __name__ == "__main__":
    for eps in [0.5]:
        Tf, gf, rows = T_of_energy(eps, -eps / 4, np.array([2.0, 1.0, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05]))
        print("eps", eps, "T_f", Tf, "<psi_o psi_e>_f", gf)
