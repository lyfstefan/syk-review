"""Analysis of the superconducting-state free energies (data from c_ysth_sc.py; normal-state T -> 0 fit from c_ysth_lowT.py).

Prints: instability temperature (lambda_max = 1), end point of the superconducting branch, thermodynamic transition F_s = F_n,
entropy jump and latent heat, size of the violation of thermodynamic identities in the truncated scheme, condensation energy,
and the BCS reference curve (weak-coupling BCS free energy, computed here by quadrature).  Output: ../figures/data_c_ysth_scan.npz
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline


def bcs_curve(ts):
    """Weak-coupling BCS: [F_n - F_s](T)/[F_n - F_s](0) versus t = T/T_c, in units Delta(0) = 1 (T_c = e^gamma/pi)."""
    Tc = np.exp(np.euler_gamma) / np.pi
    out = []
    for t in ts:
        T = t * Tc
        gapeq = lambda D: quad(lambda xi: np.tanh(np.sqrt(xi**2 + D**2) / (2 * T)) / np.sqrt(xi**2 + D**2) - 1 / np.sqrt(xi**2 + 1), 0, 200, limit=400)[0]
        if t >= 1:
            out.append(0.0); continue
        D = brentq(gapeq, 1e-6, 1.0 + 1e-9) if t > 0.02 else 1.0
        def integrand(xi):
            E = np.sqrt(xi**2 + D**2)
            return xi - E + D**2 * np.tanh(E / (2 * T)) / (2 * E) - 2 * T * (np.log1p(np.exp(-E / T)) - np.log1p(np.exp(-xi / T)))
        dF = 2 * quad(integrand, 0, 200, limit=400)[0]          # (F_s - F_n)/N(0); -1/2 at T = 0
        out.append(-dF / 0.5)
    return np.array(out), Tc


if __name__ == "__main__":
    d = np.load("../figures/data_c_ysth_sc.npz"); K = list(d["keys"]); ix = K.index
    nrm, lam = d["normal"], d["lam"]
    Tn = nrm[:, 0]
    ok = np.isfinite(lam)
    Tinst = brentq(CubicSpline(Tn[ok], lam[ok] - 1), Tn[ok][0], Tn[ok][-1])
    print(f"normal state: lambda_max(T) = 1 at T_inst = {Tinst:.5f};  lambda at T = {Tn[ok][0]:.5f}: {lam[ok][0]:.5f}, at T = {Tn[ok][-1]:.5f}: {lam[ok][-1]:.5f}")
    lo = np.load("../figures/data_c_ysth_lowT.npz")
    s0n, E0n, gn = lo["s0fit_0.04"][2], lo["s0fit_0.04"][3], lo["s0fit_0.04"][4]
    print(f"normal state r = 0.04, T -> 0 (c_ysth_lowT.py): E0 = {E0n:.7f}, s0 = {s0n:.5f}, gamma = {gn:.3f}")
    Fn = CubicSpline(Tn, nrm[:, ix("F")]); Sn = CubicSpline(Tn, nrm[:, ix("S")]); En = CubicSpline(Tn, nrm[:, ix("E")])
    save = dict(Tinst=Tinst)
    for kap in (0, 1):
        s = d[f"sc{kap}"]; T = s[:, 0]
        dF = s[:, ix("F")] - Fn(T); dS = s[:, ix("S")] - Sn(T); dE = s[:, ix("E")] - En(T)
        print(f"\nkappa = {kap} ({'truncated' if kap == 0 else 'conserving'}):  {len(T)} temperatures from {T[0]:.5f} to {T[-1]:.5f}")
        print(f"   end of superconducting branch: T_sh = {T[-1]:.5f} (next step {T[-1]+2e-5:.5f} not converged), gap there {s[-1, ix('gap')]:.5f}")
        j = np.where(dF[:-1] * dF[1:] < 0)[0]
        if len(j):
            j = j[-1]; sp = CubicSpline(T[j - 3:j + 5], dF[j - 3:j + 5]); T1 = brentq(sp, T[j], T[j + 1])
            gap1 = np.interp(T1, T, s[:, ix("gap")]); dS1 = np.interp(T1, T, dS); slope = sp(T1, 1)
            print(f"   F_s = F_n at T_1 = {T1:.5f};  (T_1 - T_inst)/T_inst = {(T1-Tinst)/Tinst:+.4f};  (T_sh - T_inst)/T_inst = {(T[-1]-Tinst)/Tinst:+.4f}")
            print(f"   at T_1: gap = {gap1:.5f}, S_n - S_s (direct) = {-dS1:.5f}, d(F_s-F_n)/dT = {slope:.5f}, S_n(T_1) = {Sn(T1):.5f},"
                  f" latent heat T_1 dS = {-T1*dS1:.3e} (direct), {T1*slope:.3e} (slope)")
            save[f"T1_{kap}"] = T1
        else:
            print("   F_s - F_n does not change sign on the branch; values at the end:", dF[-3:])
            T1 = T[-1]
        # thermodynamic identities on the superconducting branch
        Fs = CubicSpline(T, s[:, ix("F")])
        Snum = -Fs(T, 1)
        sel = [np.argmin(np.abs(T - t0)) for t0 in (0.004, 0.008, 0.012, 0.014)]
        for i in sel:
            print(f"   T={T[i]:.5f}: gap={s[i, ix('gap')]:.5f} m2={s[i, ix('m2')]:.4f} F_s-F_n={dF[i]:+.4e}  S_s direct={s[i, ix('S')]:.5f} -dF_s/dT={Snum[i]:.5f}"
                  f"  E-E_eom={s[i, ix('E')]-s[i, ix('E_eom')]:+.3e}  T*W_F={s[i, ix('WF')]*T[i]:.3e}  T(bF-bF_os)={(s[i, ix('bF')]-s[i, ix('bF_os')])*T[i]:+.3e}")
        # condensation energy at T = 0: F_s(T->0) - E0n
        m = T <= 0.0041
        cs = np.polyfit(T[m]**2, s[m, ix("F")], 1)
        E0s = cs[1]
        print(f"   lowest T: F_s={s[0, ix('F')]:.7f}, S_s={s[0, ix('S')]:.2e}, gap={s[0, ix('gap')]:.5f}, Z={s[0, ix('Z')]:.3f}, m2={s[0, ix('m2')]:.4f};  E0_s = {E0s:.7f} (linear in T^2, T<=0.004)")
        cond0 = E0n - E0s
        print(f"   condensation energy E0_n - E0_s = {cond0:.5e};  /[T_1 S_n(T_1)] = {cond0/(T1*Sn(T1)):.4f};  /(s0 T_1) = {cond0/(s0n*T1):.4f};  /gap(0)^2 = {cond0/s[0, ix('gap')]**2:.3f}"
              f";  2 gap(0)/T_1 = {2*s[0, ix('gap')]/T1:.2f}")
        # normalized curve: T from 0 (normal state continued with the low-T fit below the lowest computed T)
        tt = T / T1; f = -dF / cond0
        save[f"t_{kap}"] = np.concatenate([[0.0], tt]); save[f"f_{kap}"] = np.concatenate([[1.0], f])
        save[f"res_{kap}"] = np.array([T[-1], T1, cond0, E0s])
        for t0 in (0.25, 0.5, 0.75, 0.9):
            print(f"      [F_n-F_s](T)/[F_n-F_s](0) at T/T_1 = {t0}: {np.interp(t0, tt, f):.4f}")
    save["t_c"], save["f_c"] = save["t_1"], save["f_1"]
    ts = np.linspace(0, 1, 101); fb, Tc = bcs_curve(ts)
    print("\nBCS: [F_n-F_s](T)/[F_n-F_s](0) at T/T_c = 0.25, 0.5, 0.75, 0.9:", np.round(np.interp([0.25, 0.5, 0.75, 0.9], ts, fb), 4),
          ";  [F_n-F_s](0)/(gamma T_c^2) =", 0.5 / (2 * np.pi**2 / 3 * Tc**2), " 2 Delta/T_c =", 2 / Tc)
    save["t_bcs"], save["f_bcs"] = ts, fb
    np.savez("../figures/data_c_ysth_scan.npz", **save)
