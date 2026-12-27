"""Magnetoresistance and Hall angle of the translation-invariant SYK lattice (t = 0.1 J, Q = -0.2) at finite flux
theta = 2 pi/q per plaquette, from the exact Kubo-Bastin evaluation with the zero-field local self-energy
(c_magneto_hof.py).  Compared with the order-t^4 interference formula of the incoherent regime (dot functions)."""
import numpy as np
import c_magneto_solver as cs
from c_magneto_hof import hof_sigma

if __name__ == "__main__":
    J = 1.0; t = 0.1; Q = -0.2; kw = dict(wmax=10.0, n=2**16)
    qs = (128, 96, 64, 48, 32, 24, 16, 12, 8)
    rows = []; A0 = None; Ad = None; mu = -0.31; mud = -0.29
    for T in (0.2, 0.1, 0.05, 0.025, 0.017, 0.012):
        s = cs.solve_Q(T, Q, mu, J, t, A0=A0, **kw); A0 = s["A"]; mu = s["mu"]
        d = cs.solve_Q(T, Q, mud, J, 0.0, A0=Ad, **kw); Ad = d["A"]; mud = d["mu"]
        inc = cs.incoherent(d, t)
        s0 = hof_sigma(s["w"], s["z"], T, t, 0, 4, nkx=24, sea=False)[0]
        for q in qs:
            th = 2 * np.pi / q
            sxx, sxy, sI, sII = hof_sigma(s["w"], s["z"], T, t, 1, q)
            rxx = sxx / (sxx**2 + sxy**2)
            rows.append((T, th, s0, sxx, sxy, rxx * s0 - 1, sII, inc["sxx"], inc["sxy"], inc["dsxx"]))
            print("T=%.3f theta=%.4f  sxx(0)=%.5g sxx=%.5g sxy=%.5g (sea %.2e)  drho/rho=%.4e  [order t^4: %.4e]  tan(theta_H)=%.4e"
                  % (T, th, s0, sxx, sxy, sII, rxx * s0 - 1, -inc["dsxx"] * (1 - np.cos(th)) / inc["sxx"], sxy / sxx), flush=True)
    np.savez("../figures/data_c_magneto_mr.npz", rows=np.array(rows), t=t, Q=Q)
