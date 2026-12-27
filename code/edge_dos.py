"""Integrated density of states near the ground state from ED versus the Schwarzian form
N(E) = A int_0^{E-E0} sinh(2 pi sqrt(2 C x)) dx (amplitude A and edge E0 fitted, C = N alpha_S/calJ fixed)."""
import numpy as np
from scipy.optimize import curve_fit
from ed_syk import SYKED

aS = 0.00709; cJ = 1 / np.sqrt(2)


def Nsch(E, A, E0, C):
    x = np.clip(E - E0, 0, None)
    s = 2 * np.pi * np.sqrt(2 * C * x)
    # int_0^x sinh(2 pi sqrt(2 C y)) dy = [ (s cosh s - sinh s) ] / (4 pi^2 C)
    return A * (s * np.cosh(s) - np.sinh(s)) / (4 * np.pi**2 * C)


if __name__ == "__main__":
    out = {}
    for N, R in [(20, 20), (24, 4), (26, 2)]:
        C = N * aS / cJ; ed = SYKED(N); rng = np.random.default_rng(14); curves = []
        grid = np.linspace(0, 0.6, 121)
        for r in range(R):
            E = np.sort(np.concatenate(ed.spectrum(rng)))
            curves.append(np.searchsorted(E, E[0] + grid))     # number of states below E0 + x
        Nx = np.mean(curves, axis=0)
        m = (Nx > 3) & (Nx < 400)
        f = lambda x, A, e0: Nsch(x, A, e0, C)
        p, _ = curve_fit(f, grid[m], Nx[m], p0=(1.0, -0.01), maxfev=20000)
        out[f"x{N}"] = grid; out[f"N{N}"] = Nx; out[f"fit{N}"] = f(grid, *p)
        # free-C fit for comparison
        g = lambda x, A, e0, Cf: Nsch(x, A, e0, Cf)
        p2, _ = curve_fit(g, grid[m], Nx[m], p0=(p[0], p[1], C), maxfev=20000)
        print(N, "C fixed", round(C, 4), "fit A,E0", np.round(p, 4), "| free C fit:", np.round(p2, 4), flush=True)
    np.savez("../figures/data_edge_dos.npz", **out)
