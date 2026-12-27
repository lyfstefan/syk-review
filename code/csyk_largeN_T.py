"""Large-N complex SYK (q=4, J=1) at intermediate temperature, for the finite-N comparison:
chi(T) = dQ/dmu at half filling, and (dS/dQ)_T = -(dmu/dT)_Q from the Maxwell relation. Saves ../figures/data_csyk_largeN_T.npz."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from scipy.optimize import brentq
from csyk_solver import CSYK

def charge(mu, beta):
    s = CSYK(beta, M=2**14); s.solve_c(mu, tol=1e-12); return s.charge()

if __name__ == "__main__":
    Ts = np.array([0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]); dmu = 0.004
    chi = np.array([(charge(dmu, 1 / T) - charge(-dmu, 1 / T)) / (2 * dmu) for T in Ts]); print("chi", np.round(chi, 4), flush=True)
    res = []
    for T in (0.1, 0.2):
        for Q in (0.05, 0.1, 0.15, 0.2, 0.25):
            dT = 0.01 * T; mu = []
            for TT in (T - dT, T + dT):
                q0 = charge(0.0, 1 / TT)            # discretization offset at mu = 0
                mu.append(brentq(lambda m: charge(m, 1 / TT) - q0 - Q, 0.0, 0.5, xtol=1e-10))
            res.append((T, Q, -(mu[1] - mu[0]) / (2 * dT))); print(res[-1], flush=True)
    np.savez("../figures/data_csyk_largeN_T.npz", Ts=Ts, chi=chi, dSdQ=np.array(res))
