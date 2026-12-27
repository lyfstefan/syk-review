"""c_gamma_tc.py -- linearized gap equation of the gamma model at finite T (units g = 1).
(A) convergence of T_c(N=1) and T_c(N=20) at gamma=1/3: uniform Matsubara grids versus the compressed grid;
(B) gamma = 2, N = 1: Allen-Dynes value T_c = 0.1827 g;
(C) T_c(N=1) for gamma = 0.1, 1/3, 1/2, 0.7, 0.9;
(D) eigenvalues N_k(T), k=0..3, on a logarithmic temperature grid (the phase boundary T_c(N) is N = N_0(T));
(E) large-N law N = K + c1(gamma), K = (g/2 pi T_c)^gamma;
(F) infinite-order law for the subleading onset temperatures: k pi / beta(N_k(T)) versus log(1/T).
Writes ../figures/data_c_gamma_tc.npz."""
import time
import numpy as np
from scipy import optimize, integrate
import c_gamma_lib as L


def Tc_uniform(gam, M, N, lo, hi):
    kern = L.PowerKernel(gam); grid = L.make_grid(M, 1.05, M); mats = L.build(kern, grid)
    f = lambda lt: L.lin_eigs((1 / (2 * np.pi * np.exp(lt))) ** gam, grid, mats, nev=1)[0] - N
    return np.exp(optimize.brentq(f, np.log(lo), np.log(hi), xtol=1e-13))


def c1_exact(gam):
    """c1 = sum_{m>=1} [m^-g + (m+1)^-g]^2 / (2 H_m): direct sum to 10^6 plus Euler-Maclaurin tail integral."""
    kern = L.PowerKernel(gam)
    Mx = 10 ** 6
    m = np.arange(1, Mx + 1, dtype=float)
    term = lambda x: (x ** -gam + (x + 1) ** -gam) ** 2 / (2 * kern.cum(x))
    s = np.sum(term(m))
    tail = integrate.quad(lambda u: term(np.array([np.exp(u)]))[0] * np.exp(u), np.log(Mx + 0.5), min(200 / gam, 650.0), limit=400)[0]
    return s + tail


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    g3 = 1 / 3
    print("== (A) convergence, gamma=1/3")
    Ms = [125, 250, 500, 1000, 2000]
    tu1 = [Tc_uniform(g3, M, 1.0, 1e-2, 50) for M in Ms]
    for M, t in zip(Ms, tu1):
        print("  uniform M=%5d  T_c(N=1)=%.6f" % (M, t))
    d = np.diff(tu1); q = d[-1] / d[-2]
    print("  geometric extrapolation of the uniform sequence: ratio %.4f (2^(-2 gamma)=%.4f) -> %.5f"
          % (q, 2 ** (-2 * g3), tu1[-1] + d[-1] * q / (1 - q)))
    tc1 = []
    for r, n0 in [(1.1, 32), (1.05, 64), (1.025, 128), (1.0125, 256)]:
        S = L.GammaLin(g3, Tmin=1e-2, n0=n0, r=r)
        tc1.append(S.Tc(1.0, lo=1e-2, hi=50))
        print("  compressed r=%.4f n0=%3d n=%4d  T_c(N=1)=%.6f" % (r, n0, S.n, tc1[-1]))
    Msb = [1, 2, 4, 8, 16, 64, 256, 1000]
    tu20 = [Tc_uniform(g3, M, 20.0, 1e-8, 1.0) for M in Msb]
    for M, t in zip(Msb, tu20):
        print("  uniform M=%5d  T_c(N=20)=%.6e" % (M, t))
    S = L.GammaLin(g3, Tmin=1e-7, n0=128, r=1.025)
    t20 = S.Tc(20.0, lo=1e-7, hi=1.0)
    print("  compressed: T_c(N=20)=%.6e ; (1/2pi) N^(-1/gamma)=%.6e" % (t20, 20.0 ** -3 / (2 * np.pi)))
    out.update(conv_M=Ms, conv_Tu1=tu1, conv_Tc1=tc1, conv_Mb=Msb, conv_Tu20=tu20, conv_T20=t20)

    print("== (B) gamma=2, N=1 (Allen-Dynes 0.1827)")
    S = L.GammaLin(2.0, Tmin=1e-2, n0=128, r=1.025)
    tAD = S.Tc(1.0, lo=1e-2, hi=5)
    print("  T_c/g = %.6f ; uniform M=1000: %.6f" % (tAD, Tc_uniform(2.0, 1000, 1.0, 1e-2, 5)))
    out.update(TcAD=tAD)

    print("== (C) T_c(N=1)")
    gl = [0.1, g3, 0.5, 0.7, 0.9]
    Tc1 = []
    for gam in gl:
        v = []
        for r, n0 in [(1.05, 64), (1.025, 128)]:
            S = L.GammaLin(gam, Tmin=1e-2, n0=n0, r=r)
            v.append(S.Tc(1.0, lo=1e-2, hi=1e14))
        w0 = (1 - gam) ** (-1 / gam)
        K = (1 / (2 * np.pi * v[1])) ** gam
        Tc1.append(v)
        print("  gamma=%.4f  T_c/g=%.6g (r=1.05: %.6g)  T_c/omega_0=%.5f  K_c=%.5f" % (gam, v[1], v[0], v[1] / w0, K))
    out.update(gl=gl, Tc1=np.array(Tc1))

    print("== (D,E,F) eigenvalue sweeps")
    for ig, gam in enumerate(gl):
        Tmin = 1e-30 if gam > 0.2 else 1e-24
        lTs = np.arange(np.log10(Tmin), (14.0 if gam < 0.2 else 2.0) + 1e-9, 0.25)[::-1]
        S = L.GammaLin(gam, Tmin=Tmin, n0=64, r=1.05)
        K = (1 / (2 * np.pi * 10.0 ** lTs)) ** gam
        sp = [S.eigs_split(10.0 ** lt, nev=4) for lt in lTs]
        dN0 = np.array([x[0] for x in sp])
        ev = np.column_stack([K + dN0, np.array([x[1] for x in sp])])
        c1 = c1_exact(gam)
        ncr = L.Ncr(gam)
        print("  gamma=%.4f n=%d  Ncr=%.5f  c1(sum)=%.6f ; N_0-K at T=1e-4,1e-8,1e-16: %.6f %.6f %.6f   [%.0fs]"
              % (gam, S.n, ncr, c1, *(dN0[np.argmin(abs(lTs - x))] for x in (-4, -8, -16)),
                 time.time() - t0))
        # BKT: k pi / beta(N_k) versus ln(1/T)
        kb = np.full((len(lTs), 3), np.nan)
        for i in range(len(lTs)):
            for k in (1, 2, 3):
                b = L.beta_of_N(gam, ev[i, k])
                if b > 0 and np.isfinite(b):
                    kb[i, k - 1] = k * np.pi / b
        x = -lTs * np.log(10)
        sel = lTs <= np.log10(Tmin) + 10
        for k in (1, 2, 3):
            p = np.polyfit(x[sel], kb[sel, k - 1], 1)
            print("     k=%d: slope of k pi/beta vs ln(1/T) = %.4f, Lambda_k/g = exp(-intercept/slope) = %.4g ; N_k(Tmin)=%.5f"
                  % (k, p[0], np.exp(-p[1] / p[0]), ev[-1, k]))
        out["lT_%d" % ig] = lTs; out["dN0_%d" % ig] = dN0; out["ev_%d" % ig] = ev; out["kb_%d" % ig] = kb; out["c1_%d" % ig] = c1
    # resolution check of the slope at gamma = 1/3
    for r, n0 in [(1.025, 128)]:
        S = L.GammaLin(g3, Tmin=1e-30, n0=n0, r=r)
        lts = np.array([-20.0, -25.0, -30.0])
        e = np.array([np.concatenate([[0.0], S.eigs_split(10.0 ** lt, nev=4)[1]]) for lt in lts])
        for k in (1, 2, 3):
            kbv = [k * np.pi / L.beta_of_N(g3, e[i, k]) for i in range(3)]
            print("  gamma=1/3, r=%.3f (n=%d): k=%d slope between 1e-20 and 1e-30: %.4f" % (r, S.n, k, (kbv[2] - kbv[0]) / (10 * np.log(10))))
            np.savez("../figures/data_c_gamma_tc.npz", **out)
    print("done in %.0f s" % (time.time() - t0))
