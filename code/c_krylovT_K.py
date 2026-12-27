"""Krylov chain of psi in q=4 SYK at finite temperature (Wightman inner product), from the large-N Lanczos coefficients
of c_krylovT_q4.py.  b_n is taken from the stable range n <= nok and continued as b_n = b_nok + alpha (n - nok) with
alpha = pi/(beta + 2 gamma_A) from the tail of the spectral function.  Checks: phi_0(t) against the Wightman
autocorrelation C_W(t) = int f_W cos(w t)/int f_W computed directly; norm conservation.  Output: K(t), growth rate.
Also: a longer Lyapunov window at beta J = 100 (the default window of c_krylovT_q4.py is too short there).
Output: ../figures/data_c_krylovT_K.npz
"""
import sys
import numpy as np
from c_krylovT_lib import chain_evolve, wightman_weight

if __name__ == "__main__":
    d = np.load("../figures/data_c_krylovT_q4.npz"); out = {}
    if len(sys.argv) > 1 and sys.argv[1] == "lyap100":
        from c_krylovT_q4 import lyap_one
        w, A = d["w_100.0"], d["A_100.0"]
        for tmax, nt in [(300.0, 1201), (300.0, 2401), (200.0, 1601)]:
            print("beta=100 tmax", tmax, "nt", nt, "lambda", lyap_one(w, A, 100.0, tmax, nt), flush=True)
        sys.exit()
    N = 6000
    for beta in [0.0, 2.0, 10.0, 50.0]:
        k = f"{beta}"; b0 = d["b_" + k]; par = d["par_" + k]; alpha = par[8]; nok = len(b0)
        b = np.concatenate([b0, b0[-1] + alpha * np.arange(1, N - nok)])
        s = np.linspace(0, 7.0, 141); t = s / (2 * alpha)                      # s = 2 alpha t
        phi = chain_evolve(b, t)
        n = np.arange(N); K = (phi**2) @ n; norm = (phi**2).sum(1)
        w, A = d["w_" + k], d["A_" + k]; fw = wightman_weight(w, A, beta)
        CW = (np.cos(np.outer(t, w)) @ fw) / fw.sum()
        rate = np.gradient(np.log(np.maximum(K, 1e-300)), t) / (2 * alpha)
        kap = 4 * K * np.exp(-s)
        print(f"beta={beta}: alpha={alpha:.6f}; max|phi_0 - C_W| = {np.max(np.abs(phi[:,0]-CW)):.1e}; max|norm-1| = {np.max(np.abs(norm-1)):.1e};"
              f" tail weight sum_(n>N/2) phi^2 at t_max = {np.sum(phi[-1, N//2:]**2):.1e}")
        for s0 in [1, 2, 3, 4, 5, 6, 7]:
            i = np.argmin(np.abs(s - s0))
            print(f"    2 alpha t={s0}: K={K[i]:.4f}  dlnK/dt/(2alpha)={rate[i]:.4f}  4K e^(-2 alpha t)={kap[i]:.4f}  C_W={CW[i]:.5f}")
        out["s_" + k] = s; out["K_" + k] = K; out["rate_" + k] = rate; out["phi0_" + k] = phi[:, 0]; out["CW_" + k] = CW; out["alpha_" + k] = alpha
        # conformal comparison at low T: K = (1/2) sinh^2(pi T t)
    np.savez("../figures/data_c_krylovT_K.npz", **out)
