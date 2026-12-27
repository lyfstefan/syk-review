"""Linearized Eliashberg equation of the 0d Yukawa-SYK model (Chapter on superconductivity, Eq. gapeq):
Phi(w_n) = (w0^3/M) T sum_m D(w_n - w_m) |G(w_m)|^2 Phi(w_m).  T_c from max eigenvalue = 1, for fixed N and several M."""
import numpy as np
from ysyk_solver import YSYK


def lam_max(s, Mflav, ncut):
    Mg = s.M; n0 = Mg // 2
    idx = np.arange(n0 - ncut, n0 + ncut)            # fermionic indices around zero
    G2 = np.abs(s.Gw[idx]) ** 2
    k = (idx[:, None] - idx[None, :]) + n0            # bosonic index of w_n - w_m
    D = s.Dw[k].real
    K = (s.w0**3 / Mflav) / s.beta * D * G2[None, :]
    return np.max(np.linalg.eigvals(K).real)


if __name__ == "__main__":
    import sys
    N = 100
    betas = [4, 8, 16, 32, 64, 128, 256, 512]
    out = {}
    for Mflav in [4, 6, 8, 10, 12, 14]:
        r = Mflav / N; G = D = None; sp = None; rows = []
        for b in betas:
            Mg = 2**14 if b < 100 else 2**16
            s = YSYK(b, ratio=r, M=Mg)
            if G is not None:
                x0 = sp.tau / sp.beta; x1 = s.tau / s.beta; G = np.interp(x1, x0, G); D = np.interp(x1, x0, D)
            G, D = s.solve(G0=G, D0=D, x=0.3, maxiter=30000); sp = s
            ncut = int(min(Mg // 2 - 1, max(64, 4 * b)))
            rows.append((b, lam_max(s, Mflav, ncut), s.iters))
            print(Mflav, rows[-1], flush=True)
        out[f"M{Mflav}"] = np.array(rows)
    np.savez("../figures/data_ysyk_pairing.npz", **out)
