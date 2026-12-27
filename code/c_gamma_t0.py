"""c_gamma_t0.py -- T = 0 analysis of the gamma model: checks of J_gamma(y), N_cr(gamma), the exponent beta(N),
and the relation to the pairing condition of the 0d Yukawa-SYK model (Section "pairclosed" of the review).
Writes ../figures/data_c_gamma_t0.npz."""
import numpy as np
from scipy import integrate, optimize, special
import c_gamma_lib as L

if __name__ == "__main__":
    G = special.gamma
    print("== quadrature check of J_gamma(y)")
    for gam, y in [(1 / 3, 0.1), (0.5, 0.3), (0.7, 0.2), (0.9, 0.45)]:
        q = (integrate.quad(lambda u: u ** (gam - 1 - y) * ((1 - u) ** (-gam) + (1 + u) ** (-gam)), 0, 1, limit=400)[0]
             + integrate.quad(lambda s: s ** (y - 1) * ((1 - s) ** (-gam) + (1 + s) ** (-gam)), 0, 1, limit=400)[0])
        print("  gamma=%.4f y=%.2f quad=%.8f closed=%.8f" % (gam, y, q, L.Jg(gam, y).real))
    print("== N_cr(gamma), beta(N=1), curvature b2 = -(1/2) d^2 eps/d beta^2")
    gl = [0.1, 1 / 3, 0.5, 0.7, 0.9]
    rows = []
    for gam in gl:
        h = 1e-3
        b2 = -(L.eps_beta(gam, h) - L.Ncr(gam)) / h ** 2
        rows.append((gam, L.Ncr(gam), L.Ncr_closed(gam), 4 / gam, L.beta_of_N(gam, 1.0), b2))
        print("  gamma=%.4f Ncr=%.6f closed=%.6f 4/gamma=%.3f beta(N=1)=%.6f b2=%.5f" % rows[-1])
    gs = np.linspace(0.005, 0.995, 397)
    ncr = np.array([L.Ncr(g) for g in gs])
    b1 = np.array([L.beta_of_N(g, 1.0) for g in gs])
    print("  small gamma: Ncr*gamma/4 at gamma=0.005: %.5f ; gamma->1: Ncr(0.995)=%.5f, 1+pi(1-gamma)/2=%.5f"
          % (ncr[0] * gs[0] / 4, ncr[-1], 1 + np.pi * 0.005 / 2))

    # ---- relation to the 0d Yukawa-SYK condition: gamma = 1-2x
    print("== Yukawa-SYK: I_x(y0) (half-axis kernel of the review) versus J_{1-2x}(y0)/2 (full kernel)")
    alpha = lambda x: -G(-x) ** 2 / (4 * np.pi * G(-2 * x))
    Ix0 = lambda x: 2 * G(2 * x) * G(0.5 - x) / G(0.5 + x)
    for x in [0.1, 0.25, 0.4, 0.45]:
        gam = 1 - 2 * x
        J = L.Jg(gam, gam / 2).real
        print("  x=%.2f gamma=%.2f: I=%.6f  J/2=%.6f  ratio (J/2)/I=%.6f  cos^2(pi gamma/4)=%.6f"
              % (x, gam, Ix0(x), J / 2, J / 2 / Ix0(x), np.cos(np.pi * gam / 4) ** 2))
    xofr = lambda rat: optimize.brentq(lambda x: (1 / x - 2) / (1 + 1 / np.cos(np.pi * x)) - 2 * rat, 1e-9, 0.5 - 1e-12)
    out = []
    for N in [10, 100, 1e3, 1e4, 1e5]:
        res = []
        for full in (False, True):
            def fun(M):
                x = xofr(M / N)
                rhs = (L.Jg(1 - 2 * x, 0.5 - x).real / 2 if full else Ix0(x)) / np.pi
                return alpha(x) * M - rhs
            Mc = optimize.brentq(fun, 1e-3 * np.sqrt(2 * N), 30 * np.sqrt(2 * N))
            res.append(Mc)
        x = xofr(res[1] / N)
        out.append((N, res[0], res[1], x))
        print("  N=%g: M_c(half-axis)=%.4f [/sqrt(2N)=%.4f]   M_c(full)=%.4f [/sqrt(2N)=%.4f]  x_c=%.4f gamma=%.4f  N_gamma=2 pi x alpha M=%.4f Ncr(gamma)=%.4f"
              % (N, res[0], res[0] / np.sqrt(2 * N), res[1], res[1] / np.sqrt(2 * N), x, 1 - 2 * x,
                 2 * np.pi * x * alpha(x) * res[1], L.Ncr(1 - 2 * x)))
    np.savez("../figures/data_c_gamma_t0.npz", gs=gs, ncr=ncr, beta1=b1, table=np.array(rows), ysyk=np.array(out))
