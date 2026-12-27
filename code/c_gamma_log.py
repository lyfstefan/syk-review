"""c_gamma_log.py -- pairing by a logarithmic interaction V(W) = (lam/2) log(1 + Lambda^2/W^2) (the gamma -> 0+ member
of the family; marginal Fermi liquid Sigma(w) ~ lam w log(e Lambda/|w|)).  Units Lambda = 1.
Linearized gap equation at N = 1 (thermal term cancelled):
    Delta_m [1 + 2 H_m/nu_m] = sum_{m'} (S- + S+)_{mm'} Delta_m'/nu_m',   f(k) = V(2 pi T k),  H_m = sum_{k<=m} f(k).
T_c(lam) is compared with log(Lambda/T_c) = pi/(2 sqrt(lam)) + C; the same with the self-energy switched off
(A = 1) isolates the shift pi^2/16 + 1/4 predicted by the WKB solution (approached linearly in sqrt(lam)).  Writes ../figures/data_c_gamma_log.npz."""
import numpy as np
from scipy import optimize, linalg
import c_gamma_lib as L


def top(lam, T, selfenergy=True, r=1.05, n0=64):
    c = 1.0 / (2 * np.pi * T)
    kern = L.LogKernel(lam, c)
    grid = L.make_grid(n0, r, 1e5 * c)
    Sm, Sp, H = L.build(kern, grid)
    if not selfenergy:
        H = 0 * H
    return L.lin_eigs(1.0, grid, (Sm, Sp, H), nev=1)[0]


def Tc(lam, selfenergy=True, r=1.05, n0=64):
    L0 = np.pi / (2 * np.sqrt(lam))
    f = lambda lt: top(lam, np.exp(lt), selfenergy, r, n0) - 1.0
    return np.exp(optimize.brentq(f, -L0 - 8.0, -L0 + 6.0, xtol=1e-10))


if __name__ == "__main__":
    # check of the block sums of the log kernel against direct summation
    kern = L.LogKernel(0.3, 37.0)
    k = np.arange(1, 400001, dtype=float); cs = np.cumsum(kern.f(k))
    print("block-sum check: cum(1000) err %.2e, cum(400000) err %.2e, blocksum(500..1500) err %.2e"
          % (kern.cum(1000.)[0] - cs[999], kern.cum(400000.)[0] - cs[-1], kern.blocksum(500., 1001.) - (cs[1499] - cs[498])))
    # normal-state self-energy check: Sigma(w_m)/w_m = 2 H_m/nu_m -> lam log(e Lambda/w) for T << w << Lambda
    lam, T = 0.1, 1e-8
    kern = L.LogKernel(lam, 1 / (2 * np.pi * T))
    for m in (1e2, 1e4):
        w = np.pi * T * (2 * m + 1)
        print("Sigma/w at w=%.2e: %.6f ; lam log(e/w) = %.6f" % (w, 2 * kern.cum(m)[0] / (2 * m + 1), lam * np.log(np.e / w)))
    lams = np.array([0.0004, 0.0007, 0.001, 0.0015, 0.0025, 0.004, 0.006, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 1.0])
    tc = np.array([Tc(l) for l in lams])
    tc0 = np.array([Tc(l, selfenergy=False) for l in lams])
    Lc, Lc0 = np.log(1 / tc), np.log(1 / tc0)
    x = np.pi / (2 * np.sqrt(lams))
    for i in range(len(lams)):
        print("lam=%.3f  T_c=%.4e  log(1/T_c)=%.4f  pi/(2 sqrt lam)=%.4f  C=%.4f | no self-energy: C0=%.4f | C-C0=%.4f"
              % (lams[i], tc[i], Lc[i], x[i], Lc[i] - x[i], Lc0[i] - x[i], Lc[i] - Lc0[i]))
    sq = np.sqrt(lams)
    for nm, y in (("C", Lc - x), ("C0", Lc0 - x), ("C-C0", Lc - Lc0)):
        p = np.polyfit(sq[:5], y[:5], 2)
        print("extrapolation of %s to lam -> 0 (quadratic in sqrt(lam), five smallest lam): %.4f ; linear coefficient %.3f" % (nm, p[2], p[1]))
    print("WKB prediction for C - C0 at lam -> 0: pi^2/16 + 1/4 = %.4f" % (np.pi ** 2 / 16 + 0.25))
    sl = np.diff(Lc) / np.diff(lams ** -0.5)
    print("local slopes d log(1/T_c)/d lam^(-1/2):", np.round(sl, 4), " (pi/2 = %.4f)" % (np.pi / 2))
    print("resolution check lam=0.05: r=1.05 %.6e, r=1.025 %.6e" % (tc[list(lams).index(0.05)], Tc(0.05, r=1.025, n0=128)))
    np.savez("../figures/data_c_gamma_log.npz", lams=lams, tc=tc, tc0=tc0)
