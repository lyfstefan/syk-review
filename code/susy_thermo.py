"""Thermodynamics of N=1 SUSY SYK at large N.  E/N = E_c/N + E_int/N with E_c/N = J/24 (trace of H = Q^2)
and E_int/N = -(J/2) int_0^beta Gbb_reg(tau) G_pp(tau)^2 dtau.  S from dS = beta dE."""
import numpy as np
from scipy.interpolate import CubicSpline
from susy_sd import SUSY

if __name__ == "__main__":
    betas = np.logspace(-2, np.log10(1000), 60); E = []; G = None; sp = None
    for b in betas:
        M = int(2 ** np.ceil(np.log2(max(2**12, 120 * b))))
        s = SUSY(b, M=M)
        G0 = None if G is None else np.interp(s.tau / b, sp.tau / sp.beta, G)
        G = s.solve_susy(G0=G0); sp = s
        E.append(1 / 24 - 0.5 * np.sum(s.Gbt * s.Gp**2) * s.dt)
    E = np.array(E); lb = np.log(betas); cs = CubicSpline(lb, E)
    integ = betas * cs(lb, 1)
    S = 0.5 * np.log(2) + np.concatenate([[0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(lb))])
    for i in [0, 20, 40, 50, 55, 59]:
        print("beta %.3g  E %.6f  S %.5f" % (betas[i], E[i], S[i]))
    print("target s0 = log(3)/4 =", np.log(3) / 4)
    np.savez("../figures/data_susy_thermo.npz", beta=betas, E=E, S=S)
