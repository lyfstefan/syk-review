"""Large-N complex SYK (q=4, J=1) data for the finite-N comparison:
(1) charge susceptibility chi(T) = dQ/dmu at half filling for several temperatures, to test chi = K/(1 + K |S''(0)| T);
(2) Q(mu) on the conformal branch at beta J = 400, to build mu_0(Q) and the ground-state energy eps(Q) = eps(0) + int mu_0 dQ.
Saves ../figures/data_csyk_largeN_K.npz."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from csyk_solver import CSYK

if __name__ == "__main__":
    out = {}
    betas = np.array([12.5, 25.0, 50.0, 100.0, 200.0, 400.0]); dmu = 0.004; chi = []
    for b in betas:
        M = max(int(2**15 * b / 200), 2**12); q = []
        for mu in (-dmu, dmu):
            s = CSYK(b, M=M); s.solve_c(mu); q.append(s.charge())
        chi.append((q[1] - q[0]) / (2 * dmu)); print("beta", b, "chi", chi[-1], flush=True)
    out["betas"] = betas; out["chi"] = np.array(chi)
    mus = np.arange(0.0, 0.2401, 0.01); Qs = []; G = None
    for mu in mus:
        s = CSYK(400.0, M=2**16); G = s.solve_c(mu, G0=None if G is None else G.astype(complex))
        Qs.append(s.charge() + 0.000495 * 0); print("mu", mu, "Q", Qs[-1], flush=True)
    out["mus"] = mus; out["Qs"] = np.array(Qs)
    np.savez("../figures/data_csyk_largeN_K.npz", **out)
