"""Kadanoff-Baym runs for the SYK system suddenly coupled to a bath, and comparison with the quasi-static law.

For every run (T_i, T_B, V^2, p) the script computes
  * E_S(t), E_int(t), the energy current P(t) (two independent formulas: d/dt of E_S and the flux formula);
  * T_FDT(t): effective temperature from the low-frequency fluctuation-dissipation ratio of the Wigner transform;
  * T_E(t): temperature from E_S(t) and the equation of state of the quasi-equilibrium (dressed) system;
  * the quasi-static prediction  dE_S/dt = P(T, T_B)  at two levels:
        "bare":    E_S(T) and A(w) of the isolated system, started from T_i at t = 0 (no free parameter);
        "dressed": E_S(T) and A(w) of the system with Sigma_B included (quasi-equilibrium ansatz), started either from
                   T = T_i at t = 0 (no free parameter) or from the Kadanoff-Baym value of E_S at t = t1;
  * the final state against the equilibrium of the coupled system at T_B (real axis and Matsubara).
Output: ../figures/data_c_bath_run_<name>.npz, one file per run (python c_bath_runs.py [names])
"""
import sys, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
import c_bath_eq as eq
import c_bath_kb as kb

g = eq.RGrid()
TGRID = np.concatenate([np.arange(0.02, 0.1, 0.005), np.arange(0.1, 0.2, 0.01), np.arange(0.2, 0.42, 0.02)])


def tables(TB, V2, p):
    bath = eq.solve(g, TB)
    SB, SBR = eq.bath_sigma(g, bath, V2, p)
    out = dict(T=TGRID, E0=[], P0=[], Eq=[], EIq=[], Pq=[])
    A0 = None; A1 = None
    for T in TGRID[::-1]:
        s0 = eq.solve(g, T, A0=A0); A0 = s0["A"]
        s1 = eq.solve(g, T, SigB_R=SBR, A0=A1 if A1 is not None else A0); A1 = s1["A"]
        out["E0"].append(eq.energies(g, s0)[0]); out["P0"].append(eq.flux(g, s0, T, SBR, TB))
        e, ei = eq.energies(g, s1, SB)
        out["Eq"].append(e); out["EIq"].append(ei); out["Pq"].append(eq.flux(g, s1, T, SBR, TB))
    for k in ["E0", "P0", "Eq", "EIq", "Pq"]:
        out[k] = np.array(out[k][::-1])
    return out, bath, SB, SBR


def quasi_static(T, E, P, E_start, t_start, t_eval):
    """Integrate dE/dt = P(T(E)); returns T(t) on t_eval (>= t_start)."""
    T_of_E = PchipInterpolator(E, T); P_of_T = PchipInterpolator(T, P)
    sol = solve_ivp(lambda t, y: [P_of_T(np.clip(T_of_E(np.clip(y[0], E[0], E[-1])), T[0], T[-1]))], [t_start, t_eval[-1]], [E_start],
                    t_eval=t_eval, rtol=1e-9, atol=1e-12)
    Eq = sol.y[0]
    return T_of_E(np.clip(Eq, E[0], E[-1])), Eq


def one_run(Ti, TB, V2, p, tmax, h=0.1, tmem=40.0, t1=10.0, smax=None, tag=""):
    t0 = time.time()
    tab, bath, SB, SBR = tables(TB, V2, p)
    si = eq.solve(g, Ti)
    n = int(round((tmem + tmax) / h)) + 1
    Geq = kb.table(g, si["Gg"], h, n); SBt = kb.table(g, SB, h, n)
    t, G, k0 = kb.run(Geq, SBt, h, tmem, tmax)
    ES, EI, P = kb.observables(t, G, k0, SBt)
    dE = np.gradient(ES, h)
    # effective temperatures
    if smax is None:
        smax = min(2 * tmem, 16.0 / min(Ti, TB))            # Re g decays as exp(-pi T s / 2)
    tc = np.arange(-tmem + smax / 2, tmax - smax / 2 + 1e-9, 2.0)
    Tfdt = np.array([kb.teff_fdt(t, G, k0 + int(round(x / h)), smax) for x in tc])
    def branch(E):                                           # part of the table above the minimum of E(T), where T(E) exists
        i0 = int(np.argmin(E))
        return slice(i0, None)
    bq, b0 = branch(tab["Eq"]), branch(tab["E0"])
    Tq_, Eq_, Pq_ = tab["T"][bq], tab["Eq"][bq], tab["Pq"][bq]
    mono = bool(np.all(np.diff(Eq_) > 0)) and Tq_[0] <= min(Ti, TB)
    TE0 = PchipInterpolator(tab["E0"], tab["T"])(np.clip(ES, tab["E0"][0], tab["E0"][-1]))
    tq = t[k0:]
    Tq_bare, Eq_bare = quasi_static(tab["T"], tab["E0"], tab["P0"], ES[k0], 0.0, tq)
    k1 = k0 + int(round(t1 / h))
    if mono:
        TE = PchipInterpolator(Eq_, Tq_)(np.clip(ES, Eq_[0], Eq_[-1]))
        Tq_dr, Eq_dr = quasi_static(Tq_, Eq_, Pq_, ES[k1], t1, t[k1:])
        Tq_dr0, Eq_dr0 = quasi_static(Tq_, Eq_, Pq_, float(PchipInterpolator(Tq_, Eq_)(Ti)), 0.0, tq)
    else:                                                    # E_S(T) of the dressed system is not monotonic: no energy thermometer
        TE = np.full(n, np.nan); Tq_dr = Eq_dr = np.full(n - k1, np.nan); Tq_dr0 = Eq_dr0 = np.full(n - k0, np.nan)
        print("   dressed E_S(T) not monotonic between T_i and T_B (minimum at T = %.3f): no energy thermometer" % tab["T"][int(np.argmin(tab["Eq"]))])
    # final state against the coupled equilibrium at T_B
    sf = eq.solve(g, TB, SigB_R=SBR)
    ESf, EIf = eq.energies(g, sf, SB)
    mm = eq.matsubara_coupled(1 / TB, V2, p)
    K = min(int(round(60.0 / h)), n - 1 - k0)
    Gend = G[n - 1, n - 1 - np.arange(K + 1)]                # G^>(t_end, t_end - s)
    Gfin = kb.table(g, sf["Gg"], h, K + 1)
    devG = np.abs(Gend - Gfin).max()
    res = dict(t=t[k0:], ES=ES[k0:], EI=EI[k0:], P=P[k0:], dE=dE[k0:], tc=tc, Tfdt=Tfdt, TE=TE[k0:], TE0=TE0[k0:],
               Tq_bare=Tq_bare, Eq_bare=Eq_bare, t_dr=t[k1:], Tq_dr=Tq_dr, Eq_dr=Eq_dr, Tq_dr0=Tq_dr0, Eq_dr0=Eq_dr0,
               ESf=ESf, EIf=EIf, ESf_mats=mm["ES"], EIf_mats=mm["EI"], devG=devG, Gend=Gend, Gfin=Gfin,
               tabT=tab["T"], tabE0=tab["E0"], tabP0=tab["P0"], tabEq=tab["Eq"], tabPq=tab["Pq"],
               par=np.array([Ti, TB, V2, p, tmax, h, tmem, smax]), mono=mono)
    ok = np.isfinite(P[k0:])
    print("%s Ti=%.3f TB=%.3f V2=%.4f p=%d h=%.2f n=%d (%.0f s)" % (tag, Ti, TB, V2, p, h, n, time.time() - t0))
    print("   flux formula vs dE_S/dt: max abs diff %.2e (max |P| %.2e)" % (np.nanmax(np.abs(P[k0:] - dE[k0:])[5:-5]), np.nanmax(np.abs(P[k0:]))))
    print("   max E_S - E_S(0) = %.3e at t = %.2f ;  E_int(end) = %.5f" % ((ES[k0:] - ES[k0]).max(), t[k0 + np.argmax(ES[k0:])], EI[-1]))
    for x in [5, 10, 20, 40, 80, 120, 160, 200, 300]:
        if x <= tc[-1] and x >= tc[0]:
            i = np.argmin(np.abs(tc - x)); m = k0 + int(round(x / h))
            print("   t=%5.0f  T_FDT=%.5f  T_E=%.5f  T_E(bare eos)=%.5f | quasi-static: bare %.5f, dressed from T_i %.5f, dressed from t1 %.5f | E_S=%.6f"
                  % (x, Tfdt[i], TE[m], TE0[m], Tq_bare[m - k0], Tq_dr0[m - k0], Tq_dr[m - k1] if m >= k1 else np.nan, ES[m]))
    print("   end: E_S=%.6f E_int=%.6f | coupled equilibrium at T_B: real axis %.6f %.6f, Matsubara %.6f %.6f | max|G^>(t_end,t_end-s)-G_eq|=%.2e"
          % (ES[-1], EI[-1], ESf, EIf, mm["ES"], mm["EI"], devG), flush=True)
    return res


RUNS = {
    # marginal coupling psi chi chi chi, bath = SYK_4 with J_B = J
    "c1": dict(Ti=0.2, TB=0.05, V2=0.01, p=3, tmax=260.0),
    "c2": dict(Ti=0.2, TB=0.05, V2=0.04, p=3, tmax=160.0),
    "c3": dict(Ti=0.2, TB=0.05, V2=0.16, p=3, tmax=100.0),
    "h1": dict(Ti=0.05, TB=0.2, V2=0.01, p=3, tmax=260.0),
    "h2": dict(Ti=0.05, TB=0.2, V2=0.04, p=3, tmax=160.0),
    "h3": dict(Ti=0.05, TB=0.2, V2=0.16, p=3, tmax=100.0),
    # low temperature (closer to the conformal regime)
    "l1": dict(Ti=0.08, TB=0.03, V2=0.01, p=3, tmax=260.0, tmem=60.0),
    # bilinear (relevant) coupling psi chi
    "b1": dict(Ti=0.2, TB=0.05, V2=0.002, p=1, tmax=260.0),
    "b0": dict(Ti=0.2, TB=0.05, V2=0.0005, p=1, tmax=260.0),
}

if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(RUNS)
    for nm in names:
        r = one_run(tag=nm, **RUNS[nm])
        np.savez("../figures/data_c_bath_run_%s.npz" % nm, **r)
