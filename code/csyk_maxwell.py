"""Maxwell-relation check of dS/dQ = 2 pi E in complex SYK: at fixed charge, mu(T) = mu_0 - 2 pi E(Q) T + ... at low T."""
import numpy as np
from scipy.optimize import brentq
from csyk_solver import CSYK


def charge_at(mu, beta, G0=None):
    M = int(2**15 * beta / 200)
    s = CSYK(beta, M=M); G = s.solve_c(mu, G0=G0)
    return s.charge() + 0.000495, G       # remove the O(dtau) offset measured at mu=0 (same dtau for all beta)


def mu_of(Q, beta):
    cache = {}
    f = lambda mu: charge_at(mu, beta)[0] - Q
    return brentq(f, 0.0, 0.3, xtol=1e-7)


if __name__ == "__main__":
    out = []
    for Q in [0.1, 0.2]:
        for beta in [100.0, 150.0, 200.0, 300.0]:
            mu = mu_of(Q, beta); out.append((Q, beta, mu)); print(Q, beta, mu, flush=True)
    out = np.array(out); np.save("../figures/data_csyk_maxwell.npy", out)
    for Q in [0.1, 0.2]:
        r = out[out[:, 0] == Q]; T = 1 / r[:, 1]
        p = np.polyfit(T, r[:, 2], 1); print("Q", Q, "dmu/dT", p[0], "mu0", p[1])
