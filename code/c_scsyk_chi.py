"""Stage A: pair susceptibility chi(T) = T sum_n |G(i w_n)|^2 = int_0^beta G(tau)^2 dtau of the normal state (spinful complex SYK, half filling),
the prefactor C of T_c = C J exp(-sqrt(pi) J/U), and T_c(U) from chi(T_c) = 1/U.  Output: figures/data_c_scsyk_chi.npz"""
import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
from c_scsyk_solver import SCSYK, grid

if __name__ == "__main__":
    betas = np.exp(np.linspace(np.log(0.05), np.log(1e5), 117))
    chi = []; G = None
    for b in betas:
        s = SCSYK(b, M=max(grid(b, dt=0.05), 2**14)).solve_fixed(0.0)
        chi.append(s.g())
    chi = np.array(chi)
    # grid convergence at the largest beta
    b = betas[-1]; c1 = SCSYK(b, M=2**21).solve_fixed(0.0).g(); c2 = SCSYK(b, M=2**22).solve_fixed(0.0).g()
    print(f"beta J = {b:.0f}: chi J = {chi[-1]:.7f} (M=2^21 {c1:.7f}, 2^22 {c2:.7f})")
    y = np.sqrt(np.pi) * chi - np.log(betas)                 # -> log C
    for i in range(60, len(betas), 8): print(f"beta J = {betas[i]:10.2f}  sqrt(pi) J chi - log(beta J) = {y[i]:.6f}   chi/(beta/4) = {4*chi[i]/betas[i]:.5f}")
    # fit y = logC + a/(beta J) + ... on beta J > 200
    m = betas > 200
    p = np.polyfit(1 / betas[m], y[m], 2); logC = p[-1]; C = np.exp(logC)
    print(f"log C = {logC:.5f}, C = {C:.5f}, slope a = {p[-2]:.3f}  (PLK cutoff formula corresponds to C = 2/pi = {2/np.pi:.4f})")
    sp = CubicSpline(np.log(betas), chi)
    Us = np.array([0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0])
    Tc = []
    for U in Us:
        lb = brentq(lambda x: sp(x) - 1 / U, np.log(betas[0]), np.log(betas[-1])); b = np.exp(lb)
        # polish with direct solves
        f = lambda bb: SCSYK(bb, M=max(grid(bb, dt=0.05), 2**14)).solve_fixed(0.0).g() - 1 / U
        b = brentq(f, 0.97 * b, 1.03 * b, rtol=1e-9)
        Tc.append(1 / b)
        print(f"U/J = {U:5.2f}: T_c/J = {1/b:.6e}   C exp(-sqrt(pi) J/U) = {C*np.exp(-np.sqrt(np.pi)/U):.6e}  ratio {1/b/(C*np.exp(-np.sqrt(np.pi)/U)):.4f}   U/4 = {U/4:.4f} ratio {4/(b*U):.4f}")
    np.savez("../figures/data_c_scsyk_chi.npz", betas=betas, chi=chi, C=C, logC=logC, fit=p, Us=Us, Tc=np.array(Tc))
