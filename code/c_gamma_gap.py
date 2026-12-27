"""c_gamma_gap.py -- nonlinear gap equation of the gamma model on the Matsubara axis (units g = 1).
(1) N = 1, gamma = 1/3 and 1/2: Delta(pi T) versus T, 2 Delta(T->0)/T_c, Delta(w_m) at T = 0.01 T_c,
    mean-field check Delta(pi T)^2 ~ (T_c - T) against the T_c of the linearized equation, grid-resolution check.
(2) gamma = 1/3, N = 10 > N_cr and N = 4 < N_cr: Delta(pi T) versus T down to 10^-6 T_c, compared with the
    first-Matsubara formula Delta(pi T) = pi T sqrt(R0^2 - 1), R0 = K (1+1/N)/(1+K), K = (g/2 pi T)^gamma.
Writes ../figures/data_c_gamma_gap.npz."""
import time
import numpy as np
import c_gamma_lib as L


def run(gam, N, Tc, xs, n0=64, r=1.05, wmax=1e12, seed=None, tol=1e-10):
    kern = L.PowerKernel(gam)
    grid = L.make_grid(n0, r, wmax / (2 * np.pi * min(xs) * Tc))
    mats = L.build(kern, grid)
    nu = 2 * grid[2] + 1
    res = []
    D = None
    for x in xs:
        T = x * Tc
        K = (1 / (2 * np.pi * T)) ** gam
        if D is None:
            D0 = seed(nu, T, K) if seed else 2.0 / (1 + (nu * np.pi * T) ** gam)
        else:
            D0 = np.interp(np.log(nu * np.pi * T), np.log(nu * np.pi * Tp), D * Tp) / T
        D, X, it, err = L.solve_gap(K, N, grid, mats, D0, tol=tol)
        Tp = T
        res.append((x, T, K, D.copy(), X.copy(), it, err))
    return grid, res


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    TcN1 = {1 / 3: 3.991229, 0.5: 0.809436}          # from c_gamma_tc.py, r = 1.025
    xs = [0.995, 0.99, 0.98, 0.96, 0.93, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
    for tag, gam in (("a", 1 / 3), ("b", 0.5)):
        Tc = TcN1[gam]
        grid, res = run(gam, 1.0, Tc, xs)
        nu = 2 * grid[2] + 1
        x = np.array([q[0] for q in res]); T = x * Tc
        d0 = np.array([q[3][0] for q in res]) * np.pi * T
        print("== gamma=%.4f N=1 (n=%d): max iterations %d, max residual %.1e  [%.0fs]"
              % (gam, len(nu), max(q[5] for q in res), max(q[6] for q in res), time.time() - t0))
        for xx, dd in zip(x, d0):
            print("   T/Tc=%.3f  Delta(piT)/g=%.6f  Delta(piT)/Tc=%.5f" % (xx, dd, dd / Tc))
        p = np.polyfit(d0[:3] ** 2, x[:3], 1)
        print("   mean-field check: Delta^2 -> 0 at T/Tc = %.5f (linearized equation: 1)" % p[1])
        D = res[-1][3]; Tl = T[-1]
        print("   2 Delta(pi T)/Tc at T=0.01 Tc: %.4f ; at 0.02 Tc: %.4f ; at 0.05 Tc: %.4f" % (2 * d0[-1] / Tc, 2 * d0[-2] / Tc, 2 * d0[-3] / Tc))
        w = nu * np.pi * Tl; Dl = D * np.pi * Tl
        half = np.exp(np.interp(-0.5, -Dl / Dl[0], np.log(w)))
        tail = np.polyfit(np.log(w[(w > 1e6) & (w < 1e9)]), np.log(Dl[(w > 1e6) & (w < 1e9)]), 1)[0]
        print("   Delta(w)/Delta(piT) = 1/2 at w/g = %.3f (= %.3f Delta0) ; tail exponent for 1e6<w<1e9: %.4f (expected %.4f)"
              % (half, half / Dl[0], tail, -gam))
        Z0 = 1 + res[-1][4][0] / nu[0]
        print("   Z(pi T) = St/w at T=0.01Tc: %.4f ; normal state value 1 (Sigma(pi T)=0)" % Z0)
        # resolution check at T = 0.1 Tc
        g2, r2 = run(gam, 1.0, Tc, [0.5, 0.1], n0=128, r=1.025)
        print("   resolution: Delta(piT)/g at 0.1 Tc: r=1.05: %.6f, r=1.025: %.6f" % (d0[x == 0.1][0], r2[-1][3][0] * np.pi * 0.1 * Tc))
        out.update({"x_" + tag: x, "d0_" + tag: d0, "w_" + tag: w, "Dw_" + tag: Dl, "Tc_" + tag: Tc})

    gam = 1 / 3
    S = L.GammaLin(gam, Tmin=1e-7, n0=64, r=1.05)
    print('beta(N=4) = %.5f, Lambda exp(-pi/beta) with Lambda=1.19: %.3e' % (L.beta_of_N(gam, 4.0), 1.19 * np.exp(-np.pi / L.beta_of_N(gam, 4.0))))
    for tag, N in (("c", 10.0), ("d", 4.0)):
        Tc = S.Tc(N, lo=1e-7, hi=10.0)
        xs2 = [0.98, 0.95, 0.9, 0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7, 3e-8, 1e-8]
        seed = lambda nu, T, K: np.where(nu == 1, 0.3 * K, 0.3 * K / nu ** (1 + gam))
        grid, res = run(gam, N, Tc, xs2, seed=seed)
        x = np.array([q[0] for q in res]); T = x * Tc; K = np.array([q[2] for q in res])
        d0 = np.array([q[3][0] for q in res]) * np.pi * T
        d1 = np.array([q[3][1] for q in res]) * np.pi * T
        fm = np.pi * T * np.sqrt(np.maximum((K * (1 + 1 / N) / (1 + K)) ** 2 - 1, 0))
        print("== gamma=1/3 N=%g: T_c/g=%.6e (K_c=%.4f); max iterations %d, max residual %.1e [%.0fs]"
              % (N, Tc, (1 / (2 * np.pi * Tc)) ** gam, max(q[5] for q in res), max(q[6] for q in res), time.time() - t0))
        for i in range(len(x)):
            print("   T/Tc=%.0e  Delta(piT)/g=%.5e  Delta(piT)/(pi T)=%.5f  first-Matsubara formula=%.5f  Delta(3piT)/Delta(piT)=%.4f  [it %d, res %.0e]"
                  % (x[i], d0[i], d0[i] / (np.pi * T[i]), fm[i] / (np.pi * T[i]), d1[i] / d0[i], res[i][5], res[i][6]))
        print("   large-K limit of the first-Matsubara formula: sqrt(2/N+1/N^2) = %.5f" % np.sqrt(2 / N + 1 / N ** 2))
        out.update({"x_" + tag: x, "d0_" + tag: d0, "d1_" + tag: d1, "fm_" + tag: fm, "Tc_" + tag: Tc})
    np.savez("../figures/data_c_gamma_gap.npz", **out)
    print("done in %.0f s" % (time.time() - t0))
