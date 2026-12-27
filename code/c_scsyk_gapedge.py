"""Spectral gap E_g of the paired state from the Matsubara solution at T << E_g, without real-frequency iteration.
At T -> 0, W(w) = w - Sigma_R(w) is real and analytic for |w| < 3 E_g, and i wt_n = W(i w_n), so wt_n/w_n = h(w_n^2) with W(w)/w = h(-w^2).
h is fitted by a polynomial in x = w_n^2 on 0 < w_n < w_fit (nearest singularity at x = -9 E_g^2) and E_g solves E_g h(-E_g^2) = Delta; z = 1/(2 W'(E_g)).
Check against the real-frequency solution (c_scsyk_rf_runs.py) for U >= 0.5.   Output: figures/data_c_scsyk_gapedge.npz"""
import numpy as np
from scipy.optimize import brentq
from c_scsyk_solver import gap_stable, grid

def edge_from_matsubara(s, D, deg, wfit, wmax):
    n0 = s.M // 2; wn = s.wn[n0:]; m = wn < wfit
    x = wn[m] ** 2; h = s.wt[n0:][m] / wn[m]
    sc = x.max(); p = np.polynomial.chebyshev.Chebyshev.fit(x, h, deg, domain=[0, sc])
    W = lambda w: w * p(-w**2)
    Eg = brentq(lambda w: W(w) - D, 1e-9, wmax)
    e = 1e-4 * Eg; z = 0.5 / ((W(Eg + e) - W(Eg - e)) / (2 * e))
    return Eg, z, p(0.0)

if __name__ == "__main__":
    R = np.load("../figures/data_c_scsyk_results.npz"); rows = R["rows"]; res = []
    for U in (0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0, 2.0, 5.0, 10.0):
        _, tn, ts, tc = rows[np.argmin(np.abs(rows[:, 0] - U))][:4]
        T = 0.05 * tn
        D, s = gap_stable(1 / T, U, M=grid(1 / T, dt=0.1))
        # first estimate with a low-order fit on a narrow window, then windows scaled to E_g
        n0 = s.M // 2; E0 = D * s.wn[n0] / s.wt[n0]                    # first estimate Delta/Z(pi T)
        for _ in range(3): E0 = edge_from_matsubara(s, D, 6, 1.5 * E0, 2.5 * E0)[0]
        vals = [edge_from_matsubara(s, D, deg, c * E0, 2.5 * E0) for deg, c in ((6, 1.5), (8, 1.5), (8, 2.0), (10, 2.0), (10, 2.5))]
        Eg = np.array([v[0] for v in vals]); z = np.array([v[1] for v in vals])
        res.append((U, T, D, Eg[3], Eg.std(), z[3], z.std(), vals[3][2], tn, tc))
        print(f"U={U}: T={T:.2e} Delta={D:.5f}  E_g={Eg[3]:.6f} (spread {Eg.std():.1e})  z={z[3]:.4f} (spread {z.std():.1e})  Z(0)={vals[3][2]:.3f}  E_g J/Delta^2={Eg[3]/D**2:.4f}  z J/Delta={z[3]/D:.4f} "
              f"2E_g/T_n={2*Eg[3]/tn:.3f}  2E_g/T_c={2*Eg[3]/tc:.3f}  Z(0) E_g/Delta={vals[3][2]*Eg[3]/D:.4f}", flush=True)
    np.savez("../figures/data_c_scsyk_gapedge.npz", res=np.array(res))
    # comparison with Patel, Lawler, Kim (2018), Fig. 5: U/K = 269.35/1000, T_sc = K/1000, spectral gap 8.39 T_sc
    from c_scsyk_solver import SCSYK
    from scipy.optimize import brentq as _b
    U = 0.26935
    tn = 1 / _b(lambda b: SCSYK(b, M=grid(b, dt=0.1)).solve_fixed(0.0).g() - 1 / U, 500.0, 2000.0, rtol=1e-8)
    T = 0.05 * tn; D, s = gap_stable(1 / T, U, M=grid(1 / T, dt=0.1)); n0 = s.M // 2; E0 = D * s.wn[n0] / s.wt[n0]
    for _ in range(3): E0 = edge_from_matsubara(s, D, 6, 1.5 * E0, 2.5 * E0)[0]
    Eg = edge_from_matsubara(s, D, 10, 2.0 * E0, 2.5 * E0)[0]
    print(f"PLK point U/J = {U}: T_n/J = {tn:.5e} (PLK: 1.000e-3), Delta/J = {D:.5f}, E_g/T_n = {Eg/tn:.3f} (PLK: 8.39), 2 E_g/T_n = {2*Eg/tn:.2f}")
