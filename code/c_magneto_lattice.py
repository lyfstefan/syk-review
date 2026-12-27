"""Weak-field Hall response of the translation-invariant SYK lattice (uniform hopping t, local self-energy) at fixed charge,
from the band formulas with the self-consistent real-frequency solution, across the coherence scale E_c = t^2/J.
Compared with (i) the leading hopping expansion evaluated with the same local functions of a single dot (incoherent regime),
(ii) the conformal incoherent-metal formulas, (iii) the Fermi-liquid limit R_H = [Phi_H/Phi_xx^2](eps_F) <tau^2>/<tau>^2."""
import sys
import numpy as np
from scipy.integrate import quad
import c_magneto_solver as cs
from c_magneto_dot import h0, k1, h2

if __name__ == "__main__":
    J = 1.0; t = 0.1; Q = float(sys.argv[1]) if len(sys.argv) > 1 else -0.2
    E = cs.E_of_Q(Q); tf = cs.transport_functions(t); e, pxx, pH = tf
    # Fermi-liquid reference: Luttinger Fermi energy of the bare band and the lifetime ratio for 1/tau ~ w^2 + pi^2 T^2
    nk = 2000; k = (np.arange(nk) + 0.5) * 2 * np.pi / nk
    ek = np.sort((-2 * t * (np.cos(k)[:, None] + np.cos(k)[None, :])).ravel()); eF = ek[int(round((0.5 + Q) * ek.size))]
    m1 = quad(lambda x: 1 / (4 * np.cosh(x / 2) ** 2) / (x * x + np.pi**2), -60, 60)[0]
    m2 = quad(lambda x: 1 / (4 * np.cosh(x / 2) ** 2) / (x * x + np.pi**2) ** 2, -60, 60)[0]
    RH_band = np.interp(eF, e, pH) / np.interp(eF, e, pxx) ** 2
    print("Q=%.2f E=%.4f eF=%.5f  Phi_H/Phi_xx^2 at eF = %.4f  <tau^2>/<tau>^2 (FL) = %.5f (12 m1 = %.6f)  R_H(FL) = %.4f  R_H(conf.incoh) = %.4f"
          % (Q, E, eF, RH_band, m2 / m1**2, 12 * m1, RH_band * m2 / m1**2, h0 / np.pi**6 * np.sinh(2 * np.pi * E)), flush=True)
    kw = dict(wmax=10.0, n=2**16)
    rows = []; A0 = None; Ad = None; mu = Q / 1.0; mud = Q / 1.0
    for T in (0.3, 0.2, 0.14, 0.1, 0.07, 0.05, 0.035, 0.025, 0.017, 0.012, 0.008, 0.0055, 0.004, 0.003, 0.002):
        s = cs.solve_Q(T, Q, mu, J, t, A0=A0, **kw); A0 = s["A"]; mu = s["mu"]
        r = cs.weak_field(s, tf)
        d = cs.solve_Q(T, Q, mud, J, 0.0, A0=Ad, **kw); Ad = d["A"]; mud = d["mu"]
        ri = cs.incoherent(d, t)
        i0 = len(s["w"]) // 2; z0 = s["z"][i0]
        ch = np.cosh(2 * np.pi * E)
        sxx_c = np.sqrt(np.pi) / 2 * t**2 / (J * T * np.sqrt(ch)); sxy_c = h0 / (4 * np.pi**5) * t**4 * np.tanh(2 * np.pi * E) / (J * T) ** 2
        S = r["sxx1"] / r["sxx"]; SH = r["sxy1"] / r["sxy"]; LH = r["sxy2"] / r["sxy"] - 2 * S * SH + S * S
        L = r["sxx2"] / r["sxx"] - S * S
        rows.append((T, mu, r["sxx"], r["sxy"], ri["sxx"], ri["sxy"], sxx_c, sxy_c, z0.real, z0.imag, S, SH, L, LH, s["it"], s["diff"]))
        print("T=%.4f mu=%.5f sxx=%.5g sxy/th=%.5g | hop.exp. %.5g %.5g | conf %.5g %.5g | R_H=%.4f (exp %.4f) cot*th=%.4g  Re z(0)=%.5f Gam(0)=%.3e  S=%.4f SH=%.4f L=%.4f LH=%.4f it=%d"
              % (T, mu, r["sxx"], r["sxy"], ri["sxx"], ri["sxy"], sxx_c, sxy_c, r["sxy"] / r["sxx"]**2, ri["sxy"] / ri["sxx"]**2,
                 r["sxx"] / r["sxy"], z0.real, z0.imag, S, SH, L, LH, s["it"]), flush=True)
    np.savez("../figures/data_c_magneto_lattice_Q%02d.npz" % round(-100 * Q), rows=np.array(rows), Q=Q, E=E, eF=eF, RH_FL=RH_band * m2 / m1**2,
             RH_band=RH_band, t=t, J=J)
