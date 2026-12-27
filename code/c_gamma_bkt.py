"""c_gamma_bkt.py -- zero-temperature gap of the gamma model versus N (gamma = 1/3, units g = 1).
For each N < N_cr the nonlinear gap equation is followed from 0.5 T_c down in temperature until Delta(pi T) has
saturated (Delta(pi T) > 10^6 pi T).  Test of the infinite-order law: beta(N) log(g/Delta_0) -> pi as N -> N_cr,
with beta(N) from the T = 0 exponent equation.  Writes ../figures/data_c_gamma_bkt.npz."""
import time
import numpy as np
import c_gamma_lib as L

if __name__ == "__main__":
    t0 = time.time()
    gam = 1 / 3
    S = L.GammaLin(gam, Tmin=1e-7, n0=64, r=1.05)
    kern = L.PowerKernel(gam)
    rows = []
    for N in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.5, 7.0]:
        Tc = S.Tc(N, lo=1e-7, hi=50.0)
        beta = L.beta_of_N(gam, N)
        Tlow = Tc * 1e-9 * np.exp(-np.pi / beta) if N > 1 else 1e-4 * Tc
        grid = L.make_grid(48, 1.07, 1e9 / (2 * np.pi * Tlow))
        mats = L.build(kern, grid)
        nu = 2 * grid[2] + 1
        T = 0.5 * Tc
        K = (1 / (2 * np.pi * T)) ** gam
        D = np.where(nu == 1, 0.5, 0.2 / nu ** gam) if N > 1 else 2.0 / (1 + (nu * np.pi * T) ** gam)
        hist = []
        while True:
            K = (1 / (2 * np.pi * T)) ** gam
            D, X, it, err = L.solve_gap(K, N, grid, mats, D, tol=1e-10)
            hist.append((T, D[0] * np.pi * T, err))
            if D[0] > 1e6 or T < Tlow:
                break
            Tn = T / 10 ** 0.5
            D = np.interp(np.log(nu * np.pi * Tn), np.log(nu * np.pi * T), D * T) / Tn
            T = Tn
        h = np.array(hist)
        d0 = h[-1, 1]
        dmax = h[:, 1].max()
        rows.append([N, Tc, beta, d0, dmax, h[-1, 0], h[-2, 1] / d0 - 1, h[:, 2].max()])
        print("N=%.1f n=%d  T_c=%.5e  beta=%.5f  Delta_0=%.5e (last step change %.1e, T_last=%.1e)  max_T Delta(piT)=%.4e  2Delta_0/T_c=%.4e  beta*ln(1/Delta_0)=%.4f  ln(1/Delta_0)-pi/beta=%.3f  [%.0fs]"
              % (N, len(nu), Tc, beta, d0, rows[-1][6], h[-1, 0], dmax, 2 * d0 / Tc, beta * np.log(1 / d0), np.log(1 / d0) - np.pi / beta, time.time() - t0), flush=True)
    rows = np.array(rows)
    b, y = rows[1:, 2], rows[1:, 2] * np.log(1 / rows[1:, 3])
    p = np.polyfit(b[-4:], y[-4:], 1)
    print("linear extrapolation of beta*ln(g/Delta_0) to beta -> 0 from N = 5, 6, 6.5, 7: %.4f (pi = %.4f); slope %.3f" % (p[1], np.pi, p[0]))
    p2 = np.polyfit(b[-5:], y[-5:], 2)
    print("quadratic extrapolation from N = 4 .. 7: %.4f" % p2[2])
    np.savez("../figures/data_c_gamma_bkt.npz", rows=rows)
