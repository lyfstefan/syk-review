"""Free energies of the wormhole and black-hole branches of the Maldacena-Qi model at mu = 0.05 (q=4, J=1).
log Z/N = log 2 + 1/2 sum_n log det[(i w_n - h - Sigma_n)/(i w_n)] - (beta/2)(1-1/q) J^2 sum_ab int G_ab^q.
The same grid is used for both branches, so discretization errors cancel in the difference."""
import numpy as np
from mq_solver import MQSolver, anneal, regrid


def logZ(s, G):
    q, J, mu = s.q, s.J, s.mu; iw = 1j * s.wn
    St = J**2 * G ** (q - 1)
    Sw = np.array([[s.t2w(St[a, b]) for b in range(2)] for a in range(2)])
    A11 = iw - Sw[0, 0]; A22 = iw - Sw[1, 1]; A12 = -1j * mu - Sw[0, 1]; A21 = 1j * mu - Sw[1, 0]
    det = (A11 * A22 - A12 * A21) / iw**2
    term1 = 0.5 * np.sum(np.log(det)).real
    term2 = -(s.beta / 2) * (1 - 1 / q) * J**2 * sum(np.sum(G[a, b] ** q).real for a in range(2) for b in range(2)) * s.dtau
    return np.log(2) + term1 + term2


if __name__ == "__main__":
    mu = 0.05; Ts = np.linspace(0.0125, 0.0225, 11); M = 2**15
    # wormhole branch: anneal in mu from 0.1 at low T, then heat
    Gw, sw = anneal(0.1, [20., 50., 100., 1 / Ts[0]], M=M)
    s = MQSolver(1 / Ts[0], mu, M=M); Gw = s.solve(G0=regrid(Gw, sw, s)); sw = s
    # black-hole branch: anneal from high T
    Gb, sb = anneal(mu, [20., 40., 1 / Ts[-1]], M=M)
    WH, BH = {}, {}
    for T in Ts:
        s = MQSolver(1 / T, mu, M=M); Gw = s.solve(G0=regrid(Gw, sw, s)); sw = s
        WH[T] = (-T * logZ(s, Gw), abs(Gw[0, 1][0]))
    for T in Ts[::-1]:
        s = MQSolver(1 / T, mu, M=M); Gb = s.solve(G0=regrid(Gb, sb, s)); sb = s
        BH[T] = (-T * logZ(s, Gb), abs(Gb[0, 1][0]))
    for T in Ts:
        print("T %.4f  F_WH %.6f (GLR %.3f)  F_BH %.6f (GLR %.3f)  dF %.2e" % (T, WH[T][0], WH[T][1], BH[T][0], BH[T][1], WH[T][0] - BH[T][0]), flush=True)
