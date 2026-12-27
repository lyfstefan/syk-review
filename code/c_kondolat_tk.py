"""Kondo instability of the Sachdev-Ye spin liquid (chapter c_kondolat).

1. delta(T/J) = 2 pi T sum_{n>=0} [ -Im G_SY(i w_n) - 1/w_n ]  for the q=4 SY spinon at half filling.
   Wide-band phase boundary: T_K^0 = T exp(-delta(T/J)); T=0 limit: J_c/T_K^0 = (pi/(2 e^gamma)) e^a,
   a = lim_{T->0} [delta + log(2 e^gamma J/(pi T))].
2. Free-spin mean-field Kondo temperature T_K^0(J_K) of the semicircular band at n_c = 0.35, versus the
   asymptotic formula rho(mu)[log(sqrt(AB)/T) + log(2e^gamma/pi)] + R_I.
3. Direct finite-D check: chi_K(T) of the lattice at v=0 compared with the wide-band prediction.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from c_kondolat_lib import Lattice, rho0, Nint, eF_of_n, H, D

if __name__ == "__main__":
    gE = np.euler_gamma
    # ---------------- 1. SY delta(T/J) ----------------
    bJ = np.array([0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 800, 1200, 2000, 3000, 5000])
    delta = []
    for b in bJ:
        M = int(2 ** max(14, int(np.ceil(np.log2(b * 60)))))
        L = Lattice(float(b), M=M, J=1.0, JK=1e-6, nc=0.5)    # JK tiny: pure SY spinons, half-filled band
        L.solve(tol=1e-12)
        Gf = 1 / (L.iw - L.x[1] - L.Sf)
        i0 = M // 2
        w = L.g.wf[i0:]
        summand = -Gf[i0:].imag - 1 / w
        # tail ~ c/w^3
        c3 = np.mean((summand * w**3)[-50:])
        tail = c3 * 2 * np.pi / b * np.sum(1.0 / ((2 * np.arange(M // 2, 40 * M) + 1) * np.pi / b) ** 3)
        d = 2 * np.pi / b * np.sum(summand) + tail
        delta.append(d)
        print(f"betaJ={b:7.2f} M={M:7d} conv={L.diff:.1e} delta={d:.6f} a(T)={d + np.log(2*np.exp(gE)*b/np.pi):.6f}", flush=True)
    delta = np.array(delta)
    aT = delta + np.log(2 * np.exp(gE) * bJ / np.pi)
    # extrapolate a(T) in sqrt(T/J) using the 6 lowest temperatures
    x = 1 / np.sqrt(bJ)
    p = np.polyfit(x[-6:], aT[-6:], 2)
    a0 = p[-1]
    p1 = np.polyfit(x[-6:], aT[-6:], 1)
    print("a(T->0) quadratic fit:", a0, " linear fit:", p1[-1])
    Jc_over_TK0 = np.pi / (2 * np.exp(gE)) * np.exp(a0)
    print("J_c / T_K^0 =", Jc_over_TK0)
    TK0_over_J = (1 / bJ) * np.exp(-delta)       # phase boundary, parametric in T/J
    for b, t in zip(bJ, TK0_over_J):
        print(f"T_K/J = {1/b:.5f}   T_K^0/J = {t:.5f}   T_K/T_K^0 = {1/b/t:.4f}   J/T_K^0 = {1/t:.4f}")

    # ---------------- 2. free-spin T_K^0(J_K) ----------------
    nc = 0.35

    def mu_of_T(T):
        return brentq(lambda m: quad(lambda e: rho0(e) / (1 + np.exp(np.clip((e - m) / T, -700, 700))), -D, D,
                                     limit=400, points=[m])[0] - nc, -D, D)

    def chi_free(T):
        m = mu_of_T(T)
        f = lambda e: rho0(e) * (np.tanh((e - m) / (2 * T)) / (2 * (e - m)) if abs(e - m) > 1e-14 else 1 / (4 * T))
        return quad(f, -D, D, limit=400, points=[m])[0]

    mu0 = eF_of_n(nc)
    r = rho0(mu0)
    A, B = D + mu0, D - mu0
    RI = quad(lambda e: (rho0(e) - r) / (2 * abs(e - mu0)), -D, D, limit=400, points=[mu0])[0]
    JKs = np.array([0.3, 0.35, 0.4, 0.45, 0.5, 0.6])
    TK0 = []
    for JK in JKs:
        t = brentq(lambda T: JK * chi_free(T) - 1, 1e-7, 0.5)
        tas = np.sqrt(A * B) * 2 * np.exp(gE) / np.pi * np.exp((RI - 1 / JK) / r)
        TK0.append(t)
        print(f"J_K={JK:.2f}  T_K^0 (exact MF) = {t:.6e}   asymptotic = {tas:.6e}   ratio = {t/tas:.4f}", flush=True)
    TK0 = np.array(TK0)
    print("mu0 =", mu0, " rho(mu0) =", r, " R_I =", RI)

    # ---------------- 3. finite-D lattice chi_K versus wide band ----------------
    JK = 0.35
    TK0_04 = TK0[list(JKs).index(0.35)]
    checks = []
    for (J, T) in [(1.0 * TK0_04, 0.9 * TK0_04), (3.0 * TK0_04, 0.6 * TK0_04), (5.0 * TK0_04, 0.25 * TK0_04), (7.0 * TK0_04, 0.04 * TK0_04)]:
        M = int(2 ** int(np.ceil(np.log2(40 / T))))
        L = Lattice(1 / T, M=M, J=J, JK=1e-6, nc=nc)
        L.solve(tol=1e-11)
        chi_lat = L.chiK()
        # wide-band prediction: chi_free(T_K^0) + rho [delta(T/J) + log(T_K^0/T)], delta interpolated in log(T/J)
        dl = np.interp(np.log(J / T), np.log(bJ), delta)
        pred = 1 / JK + r * (dl + np.log(TK0_04 / T))
        checks.append((J, T, chi_lat, pred))
        print(f"J={J:.4e} T={T:.4e}  J_K chi_K lattice = {JK*chi_lat:.5f}   wide band = {JK*pred:.5f}", flush=True)
    np.savez("../figures/data_c_kondolat_tk.npz", bJ=bJ, delta=delta, aT=aT, a0=a0, Jc_over_TK0=Jc_over_TK0,
             TK0_over_J=TK0_over_J, JKs=JKs, TK0=TK0, mu0=mu0, rho_mu0=r, RI=RI, checks=np.array(checks))
