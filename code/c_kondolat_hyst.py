"""Hysteresis test of the mean-field transition (chapter c_kondolat): sweep J/T_K^0 up (from the heavy Fermi liquid) and down
(from the SY spin liquid) at fixed T = 0.035 T_K^0, warm-starting each point from the previous one.  A first-order transition
would show two branches.  Also: lattice J_c at T -> 0 from chi_K of the decoupled phase (sqrt(T) extrapolation).
"""
import numpy as np
from c_kondolat_lib import make

JK, NC, TK0 = 0.35, 0.35, 8.219490e-03

if __name__ == "__main__":
    T = 0.035 * TK0
    Js = np.round(np.arange(6.0, 7.61, 0.1), 2)
    up, down = [], []
    prev = None
    for Jr in Js:
        L = make(T, Jr * TK0, JK, NC)
        if prev is not None:
            L.init_from(prev)
        L.solve(tol=1e-11, maxiter=6000)
        up.append(L.x[0]); prev = L
        print(f"up   J/TK0={Jr:.2f} v={L.x[0]:.5e} conv={L.diff:.1e} it={L.it}", flush=True)
    prev = None
    for Jr in Js[::-1]:
        L = make(T, Jr * TK0, JK, NC)
        if prev is not None:
            L.init_from(prev)
        L.solve(tol=1e-11, maxiter=6000)
        down.append(L.x[0]); prev = L
        print(f"down J/TK0={Jr:.2f} v={L.x[0]:.5e} conv={L.diff:.1e} it={L.it}", flush=True)
    down = down[::-1]
    print("max |v_up - v_down| =", np.max(np.abs(np.array(up) - np.array(down))))
    # lattice J_c: chi_K(T) of the decoupled phase extrapolated to T = 0
    Jcs = [7.5, 8.0, 8.5, 9.0]
    chi0 = []
    for Jr in Jcs:
        J = Jr * TK0
        xs, cs = [], []
        prev = None
        for bJ in (250, 500, 1000, 2000):
            L = make(J / bJ, J, JK, NC, wmax=20.0)
            if prev is not None:
                L.init_from(prev)
            L.x[0] = 0.0
            L.force0 = True          # decoupled phase (v = 0 imposed), also below T_K
            L.solve(tol=1e-11)
            xs.append(1 / np.sqrt(bJ)); cs.append(JK * L.chiK()); prev = L
        p = np.polyfit(xs, cs, 2)
        chi0.append(p[-1])
        print(f"J/TK0={Jr}: J_K chi_K at betaJ=250..2000: {np.round(cs, 5)}  -> T=0: {p[-1]:.5f}", flush=True)
    chi0 = np.array(chi0)
    Jc = np.interp(1.0, chi0[::-1], np.array(Jcs)[::-1])
    print("lattice J_c/T_K^0 (J_K=0.35, n_c=0.35, D=1) =", Jc, "   wide-band value 8.08")
    np.savez("../figures/data_c_kondolat_hyst.npz", Js=Js, up=np.array(up), down=np.array(down), T=T,
             Jcs=np.array(Jcs), chi0=chi0, Jc=Jc)
