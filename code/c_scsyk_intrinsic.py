"""Intrinsic pairing of the real-orbital ensemble (eta = +1, U = 0): largest eigenvalue of the linearized gap equation
    D_n = eta J^2 T sum_m P(i w_n - i w_m) |G(i w_m)|^2 D_m,   P(tau) = G(tau) G(beta - tau),
on the numerical normal state, the instability temperature T_n(eta), and a test of the order of the transition with the full
nonlinear equations (kappa = 1): cooling with a small seed and heating from the paired state.   Output: figures/data_c_scsyk_intrinsic.npz"""
import numpy as np
from scipy.optimize import brentq
from c_scsyk_solver import SCSYK

def lam(beta, eta=1.0, nmax=1024, M=2**14):
    return SCSYK(beta, M=M).solve_fixed(0.0).lam_max(U=0.0, eta=eta, nmax=nmax)

if __name__ == "__main__":
    bs = np.array([1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0, 80.0, 160.0])
    l1 = np.array([lam(b) for b in bs])
    for b, l in zip(bs, l1): print(f"beta J = {b:6.1f}: lambda_max(eta=1) = {l:.5f}   lambda/log^2(beta J) = {l/np.log(b)**2 if b > 1 else np.nan:.4f}", flush=True)
    print("cutoff check at beta J = 5: nmax = 512:", lam(5.0, nmax=512), " 1024:", lam(5.0, nmax=1024), " 2048 (M=2^15):", lam(5.0, nmax=2048, M=2**15))
    out = dict(bs=bs, l1=l1); res = []
    for eta in (1.0, 0.5, 0.25):
        bc = brentq(lambda b: lam(b, eta) - 1.0, 0.5, 400.0, rtol=1e-6); res.append((eta, 1 / bc))
        print(f"eta = {eta}: instability at beta J = {bc:.4f}, T_n/J = {1/bc:.5f}", flush=True)
    out["Tn"] = np.array(res)
    print("eta = -1: lambda_max at beta J = 5, 40:", lam(5.0, -1.0), lam(40.0, -1.0))
    # order of the transition at eta = 1 (kappa = 1): nonlinear solutions around T_n
    tn = res[0][1]; hyst = []
    prev = None
    for r in (0.6, 0.8, 0.9, 0.97, 1.03, 1.1, 1.2, 1.3, 1.5, 1.8, 2.2):          # heating from the paired state
        s = SCSYK(1 / (r * tn), M=2**14)
        s.solve_general(eta=1.0, kappa=1.0, seed=0.5, D0=None if prev is None else np.interp(np.abs(s.wn), prev[0], prev[1]))
        n0 = s.M // 2; prev = (s.wn[n0:], s.Dn[n0:])
        c = SCSYK(1 / (r * tn), M=2**14).solve_general(eta=1.0, kappa=1.0, seed=1e-3)   # cooling: small seed
        hyst.append((r, s.Dn[n0], c.Dn[n0], s.Ft[0], s.iters, c.iters))
        print(f"T/T_n = {r:.2f}: from paired state Delta(pi T) = {s.Dn[n0]:.5f} (F(0) = {s.Ft[0]:.5f}, it {s.iters});  from seed 1e-3: {c.Dn[n0]:.3e} (it {c.iters})", flush=True)
    out["hyst"] = np.array(hyst)
    np.savez("../figures/data_c_scsyk_intrinsic.npz", **out)
