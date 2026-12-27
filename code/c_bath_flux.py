"""Energy current between an SYK_4 system at temperature T and a bath at T_B: golden-rule formula with the exact large-N
spectral functions against the conformal formulas of the chapter "SYK coupled to a bath".

Checks printed:
  1. marginal case (psi chi^3, SYK_4 bath): I(1/4,3/4) = I(3/4,1/4) = pi^2/64, and the conformal current for arbitrary
     T, T_B equals (2 pi^3 D D_B / 3) b b_Sigma (T_B^2 - T^2)  (residue formula) -- verified by quadrature;
  2. closed form of g = -dP/dT at T = T_B against quadrature, for several (D, D_B);
  3. exact-spectral-function current / conformal current as a function of T, and its extrapolation to T -> 0;
  4. bilinear case (psi chi, SYK_4 bath): the same comparison;
  5. the specific heat from the real-axis solver.
Output: ../figures/data_c_bath_flux.npz
"""
import numpy as np
from scipy.special import gamma as Gam
import c_bath_eq as eq

if __name__ == "__main__":
    out = {}
    D = 0.25
    # ---- 1. marginal case
    I1, I2 = eq.I_conf(0.25, 0.75), eq.I_conf(0.75, 0.25)
    print("I(1/4,3/4) = %.14f  I(3/4,1/4) = %.14f  pi^2/64 = %.14f" % (I1, I2, np.pi**2 / 64))
    for T, TB in [(1.0, 0.3), (0.4, 1.0), (1.0, 0.9), (0.1, 1.0)]:
        Pq = eq.flux_conf(T, TB, 0.25, 0.75, 1.0)
        print("  marginal, T=%.2f TB=%.2f: quadrature %.10f   residue formula %.10f" % (T, TB, Pq, np.pi**3 / 8 * (TB**2 - T**2)))
    for D1, D2 in [(0.3, 0.7), (1 / 6, 5 / 6)]:
        Pq = eq.flux_conf(1.0, 0.5, D1, D2, 1.0)
        print("  marginal, D=%.3f DB=%.3f, T=1, TB=0.5: quadrature %.10f  residue %.10f" % (D1, D2, Pq, 2 * np.pi**3 * D1 * D2 / 3 * (0.25 - 1)))
    # ---- 2. linear response coefficient, generic dimensions
    for D1, D2 in [(0.25, 0.75), (0.25, 0.25), (0.25, 0.5), (0.25, 1.5)]:
        e = 1e-4
        num = -(eq.flux_conf(1 + e, 1.0, D1, D2, 1.0) - eq.flux_conf(1 - e, 1.0, D1, D2, 1.0)) / (2 * e)
        print("  g(T=1): D=%.2f DB=%.2f  quadrature %.8f  closed form %.8f   I(D,DB)=%.8f I(DB,D)=%.8f"
              % (D1, D2, num, eq.g_conf(1.0, D1, D2, 1.0), eq.I_conf(D1, D2), eq.I_conf(D2, D1)))
    # ---- 3./4. exact spectral functions (J = J_B = 1, V^2 = 1 factored out)
    g = eq.RGrid(n=2**18)
    Ts = np.array([0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4])
    sols = {}
    A0 = None
    for T in Ts[::-1]:
        sols[T] = eq.solve(g, T, A0=A0); A0 = sols[T]["A"]
    E = np.array([eq.energies(g, sols[T])[0] for T in Ts])
    bS, bB = eq.b_conf(1.0), eq.b_conf(1.0)
    for p, DB in [(3, 0.75), (1, 0.25)]:
        bbS = bS * bB**p
        gex = []; gcf = []; P0 = []; P0c = []
        bath0 = sols[Ts[0]]                               # coldest bath available, T_B = 0.01
        SB0, SBR0 = eq.bath_sigma(g, bath0, 1.0, p)
        for T in Ts:
            SB, SBR = eq.bath_sigma(g, sols[T], 1.0, p)
            gex.append(eq.dflux_dT(g, sols[T], T, SBR)); gcf.append(eq.g_conf(T, D, DB, bbS))
            P0.append(eq.flux(g, sols[T], T, SBR0, Ts[0])); P0c.append(eq.flux_conf(T, Ts[0], D, DB, bbS) if T > Ts[0] else 0.0)
        gex, gcf, P0, P0c = map(np.array, (gex, gcf, P0, P0c))
        r = gex / gcf
        c = np.polyfit(Ts[:4], r[:4], 2)
        print("p = %d (Delta_B = %.2f): b b_Sigma / V^2 = %.6f" % (p, DB, bbS))
        print("   T        :", " ".join("%7.3f" % x for x in Ts))
        print("   g/g_conf :", " ".join("%7.4f" % x for x in r))
        print("   P/P_conf (T_B = 0.01):", " ".join("%7.4f" % (a / b if b != 0 else np.nan) for a, b in zip(P0, P0c)))
        print("   quadratic extrapolation of g/g_conf to T = 0 from T <= 0.03: %.4f  (slope %.2f per T/J)" % (c[2], c[1]))
        out["g_ex_p%d" % p] = gex; out["g_cf_p%d" % p] = gcf; out["P0_p%d" % p] = P0; out["P0c_p%d" % p] = P0c
    # ---- 5. specific heat
    cT = np.gradient(E, Ts, edge_order=2) / Ts
    print("specific heat C/(N T):", " ".join("%.4f" % x for x in cT), "  (0.396 at T -> 0)")
    # relaxation rate Gamma = g / C, marginal case, in units of V^2 / J
    Cv = np.gradient(E, Ts, edge_order=2)
    print("marginal: Gamma_rel/V^2 = g/C :", " ".join("%.3f" % x for x in out["g_ex_p3"] / Cv), "  conformal: %.4f" % (np.pi**2 / 16 / 0.396))
    print("bilinear: Gamma_rel T/V^2     :", " ".join("%.3f" % x for x in out["g_ex_p1"] / Cv * Ts), "  conformal: %.4f" % (eq.g_conf(1.0, 0.25, 0.25, bS * bB) / 0.396))
    out.update(T=Ts, E=E, Cv=Cv)
    np.savez("../figures/data_c_bath_flux.npz", **out)
