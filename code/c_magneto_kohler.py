"""Kohler test in the coherent (heavy-Fermi-liquid) regime of the translation-invariant SYK lattice (t = 0.1 J, Q = -0.2):
drho/rho against theta*sigma_xx(0) ~ B/rho(0) from the exact Kubo-Bastin evaluation, with z(w) spline-refined."""
import numpy as np
import c_magneto_solver as cs
from c_magneto_hof import hof_sigma, refine

if __name__ == "__main__":
    J = 1.0; t = 0.1; Q = -0.2; kw = dict(wmax=10.0, n=2**16)
    runs = {0.012: (64, 128, 256), 0.008: (64, 96, 128, 192, 256, 384), 0.0055: (128, 192, 256, 384, 512), 0.004: (256, 384, 512)}
    rows = []; A0 = None; mu = -0.2133
    for T, qs in runs.items():
        s = cs.solve_Q(T, Q, mu, J, t, A0=A0, **kw); A0 = s["A"]; mu = s["mu"]
        w, z = refine(s["w"], s["z"])
        s0 = hof_sigma(w, z, T, t, 0, 4, nkx=48, sea=False)[0]
        for q in qs:
            th = 2 * np.pi / q
            sxx, sxy, sI, sII = hof_sigma(w, z, T, t, 1, q, nkx=2 if q >= 96 else 3, wfine=0.15)
            rxx = sxx / (sxx**2 + sxy**2)
            rows.append((T, th, s0, sxx, sxy, rxx * s0 - 1, sII))
            print("T=%.4f theta=%.5f  sxx(0)=%.5g  theta*sxx(0)=%.4f  sxx=%.5g sxy=%.5g (sea %.2e)  drho/rho=%.4e  tan(theta_H)=%.4f"
                  % (T, th, s0, th * s0, sxx, sxy, sII, rxx * s0 - 1, sxy / sxx), flush=True)
    np.savez("../figures/data_c_magneto_kohler.npz", rows=np.array(rows), t=t, Q=Q)
