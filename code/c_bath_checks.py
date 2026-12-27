"""Checks and derived numbers for the chapter "SYK coupled to a bath" (uses the run files written by c_bath_runs.py).

  A. short-time law  E_S(t) - E_S(0) = -(q V^2 / 2^p) E_S(0) t^2  after the sudden switch-on (h = 0.025);
  B. convergence in the time step: run c2 with h = 0.05 against h = 0.1;
  C. late-time relaxation rates of the energy current and of T_FDT against Gamma = g / C_V;
  D. the low-frequency FDT temperature as a mixture of the system and bath temperatures,
         1/T_FDT = (gamma_J / T + gamma_B / T_B) / (gamma_J + gamma_B)   at omega = 0;
  E. deviations between the Kadanoff-Baym temperatures and the quasi-static laws.
Output: printed; ../figures/data_c_bath_checks.npz
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
import c_bath_eq as eq
import c_bath_kb as kb

D = "../figures/data_c_bath_run_%s.npz"


def fit_rate(t, y, lo, hi):
    m = (t >= lo) & (t <= hi) & np.isfinite(y) & (np.abs(y) > 0)
    return -np.polyfit(t[m], np.log(np.abs(y[m])), 1)[0]


if __name__ == "__main__":
    out = {}
    # ---------------- A. short-time law
    g2 = eq.RGrid(W=40 * np.pi, n=2**18)
    h = 0.025
    for p, V2 in [(3, 0.04), (1, 0.01)]:
        s = eq.solve(g2, 0.2); b = eq.solve(g2, 0.05)
        SB, SBR = eq.bath_sigma(g2, b, V2, p)
        n = int(round(22.0 / h)) + 1
        t, G, k0 = kb.run(kb.table(g2, s["Gg"], h, n), kb.table(g2, SB, h, n), h, 20.0, 2.0)
        ES, EI, P = kb.observables(t, G, k0, kb.table(g2, SB, h, n))
        pred = -(4 * V2 / 2**p) * ES[k0]
        print("A. p=%d V2=%.3f: (E_S(t)-E_S(0))/t^2 at t = 0.05, 0.1, 0.2, 0.4: %s ;  -(q V^2/2^p) E_S(0) = %.5e"
              % (p, V2, " ".join("%.5e" % ((ES[k0 + int(round(x / h))] - ES[k0]) / x**2) for x in [0.05, 0.1, 0.2, 0.4]), pred))
    # ---------------- B. time-step convergence (run c2, shortened)
    g = eq.RGrid()
    Ti, TB, V2, p = 0.2, 0.05, 0.04, 3
    s = eq.solve(g, Ti); b = eq.solve(g, TB); SB, SBR = eq.bath_sigma(g, b, V2, p)
    res = {}
    for h in [0.1, 0.05]:
        tmem, tmax = 40.0, 80.0
        n = int(round((tmem + tmax) / h)) + 1
        t, G, k0 = kb.run(kb.table(g, s["Gg"], h, n), kb.table(g, SB, h, n), h, tmem, tmax)
        ES, EI, P = kb.observables(t, G, k0, kb.table(g, SB, h, n))
        res[h] = [(ES[k0 + int(round(x / h))], kb.teff_fdt(t, G, k0 + int(round(x / h)), 80.0)) for x in [5, 10, 20, 40]]
    for i, x in enumerate([5, 10, 20, 40]):
        print("B. c2 at t=%2d:  E_S(h=0.1)=%.6f  E_S(h=0.05)=%.6f   T_FDT(h=0.1)=%.5f  T_FDT(h=0.05)=%.5f"
              % (x, res[0.1][i][0], res[0.05][i][0], res[0.1][i][1], res[0.05][i][1]))
    # ---------------- C. late-time relaxation rates
    fl = np.load("../figures/data_c_bath_flux.npz")
    gC3 = PchipInterpolator(fl["T"][1:], (fl["g_ex_p3"] / fl["Cv"])[1:])
    gC1 = PchipInterpolator(fl["T"][1:], (fl["g_ex_p1"] / fl["Cv"])[1:])
    for nm in ["c1", "c2", "c3", "h1", "h2", "h3", "l1", "b0", "b1"]:
        d = np.load(D % nm)
        Ti, TB, V2, p = d["par"][:4]
        t, P, tc, Tf = d["t"], d["P"], d["tc"], d["Tfdt"]
        # window: |T_FDT - T_B| between 15% and 2% of T_B
        dev = np.abs(Tf - TB) / TB
        ok = np.where((dev < 0.15) & (dev > 0.02))[0]
        if len(ok) > 4:
            lo, hi = tc[ok[0]], tc[ok[-1]]
            rP = fit_rate(t, P, lo, hi); rT = fit_rate(tc, Tf - TB, lo, hi)
            # dressed prediction: g and C from the dressed table (finite differences at T_B)
            Tt, Eq_, Pq_ = d["tabT"], d["tabEq"], d["tabPq"]
            gq = -PchipInterpolator(Tt, Pq_).derivative()(TB); Cq = PchipInterpolator(Tt, Eq_).derivative()(TB)
            pred = V2 * (gC3(TB) if p == 3 else gC1(TB))
            print("C. %s: window t in [%.0f, %.0f]: rate of the energy current %.4f, of T_FDT - T_B %.4f | Gamma = g/C: bare %.4f, dressed %.4f | Gamma/T_B = %.2f"
                  % (nm, lo, hi, rP, rT, pred, gq / Cq, pred / TB))
            out["rate_" + nm] = np.array([rP, rT, pred, gq / Cq])
        else:
            print("C. %s: not close enough to T_B at the end of the run for a rate fit (T_FDT(end) = %.4f)" % (nm, Tf[-1]))
    # ---------------- D. mixture formula for the low-frequency FDT temperature
    i0 = g.n // 2
    for nm, times in [("c1", [20, 80]), ("c2", [10, 20, 40]), ("c3", [10, 20]), ("h2", [5, 10]), ("b0", [40, 120]), ("b1", [20, 40])]:
        d = np.load(D % nm)
        Ti, TB, V2, p = d["par"][:4]; p = int(p)
        b = eq.solve(g, TB); SB, SBR = eq.bath_sigma(g, b, V2, p)
        for x in times:
            TE = d["TE"][np.argmin(np.abs(d["t"] - x))]; Tf = d["Tfdt"][np.argmin(np.abs(d["tc"] - x))]
            sq = eq.solve(g, TE, SigB_R=SBR)
            gJ = -2 * g.retarded(sq["Sg"])[i0].imag; gB = -2 * SBR[i0].imag
            Tmix = (gJ + gB) / (gJ / TE + gB / TB)
            print("D. %s t=%3d: T_E=%.5f  T_FDT=%.5f  mixture formula %.5f   (gamma_B/gamma_J = %.4f)" % (nm, x, TE, Tf, Tmix, gB / gJ))
    # ---------------- E. deviations from the quasi-static laws
    for nm in ["c1", "c2", "c3", "h1", "h2", "h3", "l1", "b0", "b1"]:
        d = np.load(D % nm)
        Ti, TB, V2, p = d["par"][:4]
        tc, Tf, t = d["tc"], d["Tfdt"], d["t"]
        m = (tc >= 10) & (np.abs(Tf - TB) > 0.05 * abs(Ti - TB))
        I = lambda y, tt: np.interp(tc[m], tt, y)
        dv = lambda y, tt: 100 * np.nanmax(np.abs(I(y, tt) / Tf[m] - 1))
        print("E. %s (V2=%.4f, p=%d): max |T_law/T_FDT - 1| for t >= 10 until 95%% relaxed [%.0f <= t <= %.0f]: bare %.1f%%, dressed from T_i %.1f%%, dressed from t1 = 10: %.1f%% ;  max |T_E/T_FDT - 1| = %.1f%%"
              % (nm, V2, p, tc[m][0], tc[m][-1], dv(d["Tq_bare"], t), dv(d["Tq_dr0"], t), dv(d["Tq_dr"], d["t_dr"]), dv(d["TE"], t)))
    # ---------------- F. conformal law T^2 = T_B^2 + (T_i^2 - T_B^2) exp(-Gamma t), Gamma = 1.5577 V^2 (marginal case, J = J_B = 1)
    for nm in ["c1", "h1", "l1"]:
        d = np.load(D % nm)
        Ti, TB, V2, p = d["par"][:4]
        Gam = np.pi**2 / (16 * 0.396) * V2
        law = lambda x: np.sqrt(TB**2 + (Ti**2 - TB**2) * np.exp(-Gam * x))
        tc, Tf = d["tc"], d["Tfdt"]
        m = (tc >= 10) & (np.abs(Tf - TB) > 0.05 * abs(Ti - TB))
        print("F. %s: conformal law at t = 20, 40, 80, 120, 200: %s ; max |T_conf/T_FDT - 1| (10 <= t <= %.0f) = %.1f%% ; max |T_conf/T_bare law - 1| = %.1f%%"
              % (nm, " ".join("%.5f" % law(x) for x in [20, 40, 80, 120, 200]), tc[m][-1], 100 * np.max(np.abs(law(tc[m]) / Tf[m] - 1)),
                 100 * np.max(np.abs(law(d["t"]) / d["Tq_bare"] - 1))))
    # ---------------- G. dressing of E_S and E_int at fixed temperature (marginal case)
    for T in [0.05, 0.2]:
        b = eq.solve(g, T); e0 = eq.energies(g, b)[0]
        for V2 in [0.01, 0.04, 0.16]:
            SB, SBR = eq.bath_sigma(g, b, V2, 3)
            sq = eq.solve(g, T, SigB_R=SBR); e, ei = eq.energies(g, sq, SB)
            print("G. T = T_B = %.2f, V2 = %.2f: (E_S - E_S^0)/V^2 = %.5f   E_int/V^2 = %.5f   [thermal energy E_S^0(T) - E_0 = %.5f]" % (T, V2, (e - e0) / V2, ei / V2, e0 + 0.04063))
    np.savez("../figures/data_c_bath_checks.npz", **out)
