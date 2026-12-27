"""Tables for the quantum-dot chapter from ../figures/data_c_dot_scan.npz (produced by c_dot_scan.py)."""
import numpy as np
from scipy.special import gamma, polygamma
from c_dot_solver import E_of_Q, absG2
from c_dot_checks import Phi

d = np.load("../figures/data_c_dot_scan.npz")
v = d["vgrid"]; iv = lambda x: int(np.argmin(np.abs(v - x)))
L0conf = lambda T, E: absG2(0.75, E) / (np.pi**1.25 * np.cosh(2 * np.pi * E) ** 0.25 * np.sqrt(T))

if __name__ == "__main__":
    print("high-T CB coefficient 1/4+psi1(a)/(2pi^2): SYK", 0.25 + float(polygamma(1, 0.75)) / (2 * np.pi**2), " FL", 0.25 + float(polygamma(1, 1.0)) / (2 * np.pi**2))
    print("prefactor ratio L0(E)/L0(0):", [(E, round(float(L0conf(1, E) / L0conf(1, 0)), 4)) for E in (0.05, 0.1, 0.2)])
    print("\n=== cross-checks real-frequency vs Matsubara (all fixed-charge points) ===")
    for Q in (0.0, 0.05, 0.1, 0.2):
        r = d["fixQ_%g" % Q]
        print(f"  Q={Q}: max |Q_rf - Q_mats| = {np.max(np.abs(r[:,3]-r[:,4])):.1e}   max |G(beta/2)_rf/mats - 1| = {np.max(np.abs(r[:,5]/r[:,6]-1)):.1e}   max iters {int(r[:,14].max())}")

    print("\n=== Table 1: tunneling conductance, numerics vs conformal ===")
    for Q in (0.0, 0.1, 0.2):
        r = d["fixQ_%g" % Q]; G = d["fixQ_%g_Gv" % Q]; E = E_of_Q(Q)
        print(f"Q={Q}  E(Luttinger)={E:.5f}  e^(2piE)={np.exp(2*np.pi*E):.4f}")
        pc = {x: Phi(x, 0.25, E) for x in (-20, -10, -0.5, 0, 0.5, 10, 20)}
        for row, g in zip(r, G):
            T = row[1]
            if T > 0.051: continue
            num = {x: g[iv(x)] for x in pc}
            print(f"  T={T:<7g} sqrtT*L0: num {np.sqrt(T)*row[7]:.4f} conf {np.sqrt(T)*L0conf(T,E):.4f} ratio {row[7]/L0conf(T,E):.4f} |"
                  f" G(10)/G(0): {num[10]/num[0]:.4f} ({pc[10]/pc[0]:.4f})  G(-10)/G(0): {num[-10]/num[0]:.4f} ({pc[-10]/pc[0]:.4f})"
                  f"  G(20)/G(0): {num[20]/num[0]:.4f} ({pc[20]/pc[0]:.4f}) |"
                  f" G(20)/G(-20): {num[20]/num[-20]:.4f} ({pc[20]/pc[-20]:.4f})  G(10)/G(-10): {num[10]/num[-10]:.4f} ({pc[10]/pc[-10]:.4f}) |"
                  f" slope: {(num[0.5]-num[-0.5])/num[0]:.5f} ({(pc[0.5]-pc[-0.5])/pc[0]:.5f})")

    print("\n=== Table 2: thermopower of the isolated dot (x = L1/(T L0); S = -(k_B/e) x) ===")
    for Q in (0.05, 0.1, 0.2):
        r = d["fixQ_%g" % Q]; E = E_of_Q(Q); T = r[:, 1]
        xm = r[:, 8] / (T * r[:, 7]); xs = r[:, 11] / (T * r[:, 10])
        vm = r[:, 9] / (T**2 * r[:, 7]) - xm**2; vs = r[:, 12] / (T**2 * r[:, 10]) - xs**2
        print(f"Q={Q}: E={E:.5f}  (4pi/3)E={4*np.pi*E/3:.5f}  2piE={2*np.pi*E:.5f}  Heikes={np.log((1-2*Q)/(1+2*Q)):.5f}")
        for k in range(len(T)):
            print(f"   T={T[k]:<7g} mu={r[k,2]:.5f}  x_metal={xm[k]:.5f}  x_syk={xs[k]:.5f}  -mu/T={-r[k,2]/T[k]:.5f}  var_metal={vm[k]:.4f}  var_syk={vs[k]:.4f}")
        lo = T <= 0.0101
        pm = np.polyfit(T[lo], xm[lo], 1); psy = np.polyfit(T[lo], xs[lo], 1)
        print(f"   linear fit T<=0.01: x_metal(T->0)={pm[1]:.5f} [ratio to (4pi/3)E {pm[1]/(4*np.pi*E/3):.4f}], slope {pm[0]:.3f};"
              f"  x_syk(T->0)={psy[1]:.5f} [ratio to 2piE {psy[1]/(2*np.pi*E):.4f}], slope {psy[0]:.3f}")
        pv = np.polyfit(T[lo], vm[lo], 1); pvs = np.polyfit(T[lo], vs[lo], 1)
        print(f"   variance T->0: metal {pv[1]:.4f} vs (pi^2/5)(1+16E^2/9)={np.pi**2/5*(1+16*E*E/9):.4f};  syk {pvs[1]:.4f} vs pi^2/8={np.pi**2/8:.4f}")
        mu0 = np.polyfit(T[lo], r[lo, 2], 1)
        print(f"   mu(T) fit: mu0={mu0[1]:.5f}  dmu/dT={mu0[0]:.4f}  vs -2piE={-2*np.pi*E:.4f}")
    r = d["fixQ_0"]; T = r[:, 1]
    print("Q=0 variances (Lorenz numbers): T, var_metal, var_syk")
    for k in range(len(T)):
        print(f"   T={T[k]:<7g} {r[k,9]/(T[k]**2*r[k,7]):.4f}  {r[k,12]/(T[k]**2*r[k,10]):.4f}")

    print("\n=== Table 3: dot with leads at half filling ===")
    c_hi = gamma(0.75) ** 2 / np.pi**0.25
    for Gam in (0.05, 0.1, 0.2):
        r = d["lead_G%g_Q0" % Gam]; T = r[:, 2]; t = T / Gam**2
        F = np.pi * Gam * r[:, 6]
        print(f"Gam={Gam}: Z/Gam at lowest T = {r[-1,9]/Gam:.4f};  pi Gam A(0) at lowest T = {np.pi*Gam*r[-1,5]:.5f}")
        for k in range(len(T)):
            print(f"   T/Ec={t[k]:<9.4g} T={T[k]:<9.3g} F=pi Gam L0={F[k]:.5f}  1.128/sqrt(t)={c_hi/np.sqrt(t[k]):.5f}  ratio={F[k]*np.sqrt(t[k])/c_hi:.4f}  (1-F)/t^2={(1-F[k])/t[k]**2:.4f}  piGamA0={np.pi*Gam*r[k,5]:.5f}  -ImS(0)/Gam={-r[k,10]/Gam:.4f} FLpred={T[k]**2/(2*Gam**4):.4f}")
        a = r[-1, 9] / Gam
        print(f"   predicted low-T coefficient pi^2/(3 a^2) + 2/3 with a=Z J/Gam={a:.3f}: {np.pi**2/(3*a*a)+2/3:.4f}")

    print("\n=== Table 4: dot with leads at fixed charge, Gam=0.1 ===")
    for Q in (0.1, 0.2):
        r = d["lead_G0.1_Q%g" % Q]; T = r[:, 2]; Gam = 0.1; E = E_of_Q(Q)
        x = r[:, 7] / (T * r[:, 6])
        print(f"Q={Q}: E={E:.5f} (4pi/3)E={4*np.pi*E/3:.5f}; lowest T: pi Gam A(0)={np.pi*Gam*r[-1,5]:.5f} vs cos^2(pi Q)={np.cos(np.pi*Q)**2:.5f};"
              f" mu~/Gam={r[-1,12]/Gam:.5f} vs tan(pi Q)={np.tan(np.pi*Q):.5f}; Z={r[-1,9]:.4f}; dlnA/dw={r[-1,11]:.3f} vs -sin(2piQ)/(Z Gam)={-np.sin(2*np.pi*Q)/(r[-1,9]*Gam):.3f}")
        for k in range(len(T)):
            print(f"   T/Ec={T[k]/Gam**2:<9.4g} Qrf={r[k,4]:.5f} x={x[k]:.5f}  Mott (pi^2/3) T dlnA/dw(T->0)={np.pi**2/3*T[k]*r[-1,11]:.5f}  analytic={-np.pi**2/3*T[k]*np.sin(2*np.pi*Q)/(r[-1,9]*Gam):.5f}  pi Gam L0={np.pi*Gam*r[k,6]:.5f}")
