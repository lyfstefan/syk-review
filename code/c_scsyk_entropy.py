"""Stage E: entropy of the normal and paired branches from the free-energy functional (spinful complex SYK + pair hopping), for U = 0.5 and 1.
S/N = beta (E - F)/N with beta F/N evaluated on the saddle; the O(beta dtau^2) discretization error is removed by Richardson extrapolation in the grid (M, 2M).
Checks: (i) F_s - F_n against the Maxwell integral of the table; (ii) the entropy jump at T_c against -2 int D dg/dT dD.   Output: figures/data_c_scsyk_entropy.npz"""
import numpy as np, sys
from c_scsyk_solver import SCSYK, gap_stable

def thermo(beta, U, branch, M):
    if branch == "s":
        D, s = gap_stable(beta, U, M=M)
        if D == 0: return np.nan, np.nan, np.nan, 0.0
    else:
        D = 0.0; s = SCSYK(beta, M=M).solve_fixed(0.0)
    bF, E, S = s.free_energy(U)
    return bF / beta, E, S, D

def rich(beta, U, branch):
    M = 2**15
    while beta / M > 0.01: M *= 2
    a = np.array(thermo(beta, U, branch, M)); b = np.array(thermo(beta, U, branch, 2 * M))
    r = (4 * b - a) / 3; r[3] = b[3]
    return r, abs(b[2] - a[2])

if __name__ == "__main__":
    R = np.load("../figures/data_c_scsyk_results.npz"); rows = R["rows"]; out = {}
    for U in (0.5, 1.0):
        _, tn, ts, tc = rows[np.argmin(np.abs(rows[:, 0] - U))][:4]
        Tn_ = np.concatenate([np.linspace(0.1, 0.9, 9), [0.95, 1.0], np.linspace(1.05, 3.0, 14)]) * tc
        Tsb = np.concatenate([np.linspace(0.1, 0.9, 9), [0.95, 0.98, 1.0], np.linspace(1.0, ts / tc, 5)[1:-1]]) * tc
        N_ = np.array([np.concatenate([[T], rich(1 / T, U, "n")[0]]) for T in Tn_])
        S_ = np.array([np.concatenate([[T], rich(1 / T, U, "s")[0]]) for T in Tsb])
        out[f"n_{U}"] = N_; out[f"s_{U}"] = S_; out[f"tc_{U}"] = tc; out[f"tn_{U}"] = tn; out[f"ts_{U}"] = ts
        rn, en = rich(1 / tc, U, "n"); rs, es = rich(1 / tc, U, "s")
        print(f"U={U}: at T_c = {tc:.6f}: F_s - F_n = {rs[0]-rn[0]:+.2e} (should vanish; scale T_c = {tc:.3f});  S_n = {rn[2]:.5f}, S_s = {rs[2]:.5f}, jump = {rn[2]-rs[2]:.5f} "
              f"(Maxwell {rows[np.argmin(np.abs(rows[:,0]-U))][6]:.5f});  Richardson corrections {en:.1e}, {es:.1e};  Delta_c = {rs[3]:.5f}")
        for r in S_[:4]: print(f"   paired branch T/T_c = {r[0]/tc:.2f}: S/N = {r[3]:.5f}  Delta = {r[4]:.5f}")
        for r in N_[:3]: print(f"   normal branch T/T_c = {r[0]/tc:.2f}: S/N = {r[3]:.5f}  (4 s0 + 4*0.396 T/J = {0.9297 + 1.584*r[0]:.5f})")
    np.savez("../figures/data_c_scsyk_entropy.npz", **out)
