"""Large-N thermodynamics of q=4 SYK via thermodynamic integration of E(beta).
S(beta)/N = 1/2 log 2 - int_0^beta E dbeta' + beta E."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from sd_solver import SYKSolver

def run(q=4, bmax=2000.0, npts=400):
    betas = np.logspace(-2, np.log10(bmax), npts)
    E = np.zeros(npts)
    for i, b in enumerate(betas):
        M = int(2 ** max(12, int(np.ceil(np.log2(b * 400)))))
        s = SYKSolver(b, q=q, M=M); s.solve(tol=1e-12)
        E[i] = s.energy()
    # small-beta piece: E = -beta J^2/(q 2^q)  for beta < betas[0]
    I0 = -betas[0] ** 2 / (2 * q * 2**q)
    I = I0 + cumulative_trapezoid(E * betas, np.log(betas), initial=0.0)
    S = 0.5 * np.log(2) - I + betas * E
    return betas, E, S

if __name__ == "__main__":
    for q in [4]:
        b, E, S = run(q)
        np.savez(f"../figures/data_thermo_q{q}.npz", beta=b, E=E, S=S)
        T = 1 / b
        m = (T < 0.02) & (T > 0.002)
        for deg in [1, 2]:
            c = np.polyfit(T[m], S[m], deg)
            print(q, deg, "fit S0, slope:", c[::-1])
        print("E0 ~", E[-1], " S(T=1/2000)=", S[-1])
