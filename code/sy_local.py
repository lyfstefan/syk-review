"""Local spin dynamics of the large-M Sachdev-Ye magnet = q=4 SYK at half filling.
chi_loc(tau)/M = G(tau)^2.  Conformal prediction: G^2 = b^2 (pi T)/sin(pi T tau), b^2 = 1/(2 sqrt(pi) J),
so beta J G(beta/2)^2 -> sqrt(pi)/2 and chi_loc(omega=0)/M = int_0^beta G^2 = (1/(sqrt(pi) J)) log(beta J) + const.
"""
import numpy as np
from sd_solver import SYKSolver
from scipy.special import gamma as Gm
from scipy.integrate import quad
rows = []
G0 = None
for bJ in (50, 100, 200, 400, 800, 1600, 3200):
    M = 2 ** 15 if bJ <= 800 else 2 ** 17
    s = SYKSolver(beta=bJ, q=4, J=1.0, M=M)
    s.solve(tol=1e-12)
    G = s.Gtau
    chi0 = np.sum(G ** 2) * s.dtau
    mid = G[M // 2 - 1: M // 2 + 1].mean()
    rows.append((bJ, bJ * mid ** 2, chi0))
    print(f"beta J={bJ:5d}  beta J G(beta/2)^2 = {bJ*mid**2:.5f}  (conformal {np.sqrt(np.pi)/2:.5f})   chi0/M = {chi0:.5f}", flush=True)
rows = np.array(rows)
sl = np.diff(rows[:, 2]) / np.diff(np.log(rows[:, 0]))
print("d chi0/d log(beta J):", np.round(sl, 4), " conformal 1/sqrt(pi) =", round(1 / np.sqrt(np.pi), 4))
