"""Large-N thermodynamics for several q: E0, s0 and the linear-T entropy slope."""
import numpy as np
from scipy.interpolate import CubicSpline
from sd_solver import SYKSolver

def run(q, bmax=1500.0, npts=260):
    betas = np.logspace(-2, np.log10(bmax), npts)
    E = np.zeros(npts)
    G0 = None
    for i, b in enumerate(betas):
        M = int(2 ** max(12, int(np.ceil(np.log2(b * 300)))))
        s = SYKSolver(b, q=q, M=M); s.solve(tol=1e-12)
        E[i] = s.energy()
    u = np.log(betas); cs = CubicSpline(u, E)
    integrand = betas * cs.derivative()(u)
    ci = CubicSpline(u, integrand).antiderivative()
    I0 = -betas[0] ** 2 / (2 * q * 2**q)
    S = 0.5 * np.log(2) + I0 + (ci(u) - ci(u[0]))
    return betas, E, S

if __name__ == "__main__":
    out = {}
    for q in [6, 8]:
        b, E, S = run(q)
        T = 1 / b
        m = (T < 0.01) & (T > 0.001)
        c = np.polyfit(T[m], S[m], 2)[::-1]
        print(q, "E0", E[-1], "S0 fit", c[0], "slope", c[1], flush=True)
        out[f"b{q}"] = b; out[f"E{q}"] = E; out[f"S{q}"] = S
    np.savez("../figures/data_thermo_q68.npz", **out)
