"""Butterfly velocity of the Gu-Qi-Stanford SYK chain at finite beta J from the retarded ladder kernel.
For momentum p the kernel is s(p) K_R, s(p) = 1 - eps (1 - cos p), eps = J1^2/(3 J^2). Growth exponent lambda(p): s(p) k_R(lambda) = 1.
At imaginary momentum p = i kappa, s = 1 + eps (cosh kappa - 1); the OTOC ~ exp[t (lambda(kappa) - kappa v)],
so the velocity-dependent exponent is lambda(v) = min_kappa [lambda(kappa) - kappa v] and v_B = min_kappa lambda(kappa)/kappa.
Saves ../figures/data_chain_vb.npz."""
import parallel_utils as pu
import numpy as np

TS = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.04, 0.025]

def task(T):
    from realfreq_solver import solve
    from lyapunov import kernel_eig
    w, A, it, d = solve(T); beta = 1 / T; dw = w[1] - w[0]
    tmax = min(12 * beta, 60.0) if T < 1 else 30.0
    tg = np.linspace(-tmax, tmax, 801)
    C = np.cos(np.outer(tg, w)); GR = (C @ A) * dw
    Glr = (C @ (A / (2 * np.cosh(np.clip(beta * w / 2, -300, 300))))) * dw
    lams = np.linspace(0.0, 4 * np.pi * T + 1.0, 41)
    k = np.array([kernel_eig(l, tg, GR, Glr) for l in lams])
    return T, lams, k

if __name__ == "__main__":
    res = pu.pmap(task, TS, workers=len(TS))
    out = {"Ts": np.array(TS)}
    for T, l, k in res:
        out[f"lam_{T}"] = l; out[f"k_{T}"] = k
        print(T, np.round(k[:6], 4), flush=True)
    np.savez("../figures/data_chain_vb.npz", **out)
