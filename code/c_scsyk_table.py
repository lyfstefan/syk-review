"""Stage B: table of the gap function g(Delta, T) = T sum_n 1/(wt_n^2 + Delta^2) of the spinful complex SYK model (J = 1) on a grid of
temperatures and constant gaps Delta.  The gap equation at coupling U is g(Delta, T) = 1/U, so one table gives the solutions for every U,
and the free-energy difference follows from the exact identity  d(F/N)/dDelta = 2 Delta (1/U - g)  (F is stationary in G at fixed Delta).
Also stored: Z = wt(pi T)/(pi T), int F^2 dtau (Josephson energy / 2 N t^2), E_J/N = -J^2 int G^2 G^2, and the directly evaluated beta F_0/N
(free energy without the Delta^2/U term).   Output: figures/data_c_scsyk_table.npz"""
import parallel_utils as pu
import numpy as np
from c_scsyk_solver import SCSYK, grid

XS = np.concatenate([[0.0], np.exp(np.linspace(np.log(0.02), np.log(40.0), 56))])     # Delta in units of s(T) = sqrt(T (J + T))

def row(beta):
    T = 1.0 / beta; sc = np.sqrt(T * (1.0 + T))
    s = SCSYK(beta, M=max(grid(beta, dt=0.1), 2**13))
    out = []; G = None; n0 = s.M // 2
    for x in XS:
        D = x * sc
        s.solve_fixed(D, G0=G); G = s.Gt
        I4 = np.sum(s.Gt**2 * s.Gt[::-1] ** 2) * s.dtau
        lg = np.sum(np.log((s.wt**2 + D**2) / s.wn**2)) + (0.5 + D**2) * beta * s.tail
        bF0 = -2 * np.log(2) - lg + 1.5 * beta * I4
        out.append((D, s.g(), s.wt[n0] / s.wn[n0], s.EJ(), -I4, bF0, s.err))
    return np.array(out)

if __name__ == "__main__":
    import sys, time
    betas = np.exp(np.linspace(np.log(0.05), np.log(2.0e4), 91))
    t0 = time.time()
    res = pu.pmap(row, list(betas[::-1]), workers=int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    res = np.array(res[::-1])
    np.savez("../figures/data_c_scsyk_table.npz", betas=betas, xs=XS, tab=res)
    print("done", res.shape, "max residual", res[:, :, 6].max(), f"{time.time()-t0:.0f}s")
