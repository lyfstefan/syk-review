"""Free energies of the two branches of the two-flavor SYK model (x1 = 0.3) around the low-temperature jump."""
import numpy as np
from flavor_sd import Flavor


def logZ(s, G, x1):
    x2 = 1 - x1; J = s.J; iw = 1j * s.wn
    S1 = s.t2w(J**2 * x1 * x2**2 / 2 * G[0] * G[1] ** 2); S2 = s.t2w(J**2 * x1**2 * x2 / 2 * G[0] ** 2 * G[1])
    t = 0.5 * np.log(2) + 0.5 * (x1 * np.sum(np.log(1 - S1 / iw)).real + x2 * np.sum(np.log(1 - S2 / iw)).real)
    return t - (3 / 8) * J**2 * x1**2 * x2**2 * s.beta * np.sum(G[0] ** 2 * G[1] ** 2) * s.dtau


if __name__ == "__main__":
    x1 = 0.3; M = 2**15
    betas = np.array([100, 120, 140, 160, 170, 180, 190, 200, 220, 250, 300], float)
    cool = {}; G = None; sp = None
    for b in betas:
        s = Flavor(b, M=M); G0 = None if G is None else np.array([np.interp(s.tau / b, sp.tau / sp.beta, g) for g in G])
        G = s.solve2(x1, G0=G0, x=0.2, maxiter=60000); sp = s
        cool[b] = (-logZ(s, G, x1) / b, -G[0][M // 2], -G[1][M // 2])
    warm = {}
    for b in betas[::-1]:
        s = Flavor(b, M=M); G0 = np.array([np.interp(s.tau / b, sp.tau / sp.beta, g) for g in G])
        G = s.solve2(x1, G0=G0, x=0.2, maxiter=60000); sp = s
        warm[b] = (-logZ(s, G, x1) / b, -G[0][M // 2], -G[1][M // 2])
    for b in betas:
        print("bJ %5.0f  cool: F %.7f G1 %.4f | warm: F %.7f G1 %.4f | dF %.2e" % (b, cool[b][0], cool[b][1], warm[b][0], warm[b][1], cool[b][0] - warm[b][0]), flush=True)
