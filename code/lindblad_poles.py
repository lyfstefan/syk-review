"""Rightmost singularities of the Laplace transform of the large-N Lindbladian SYK autocorrelation:
C^(z) = 1/(z + mu + Sigma^(z)),  Sigma^(z) = (1/4) int_0^inf e^{-z t} C(t)^3 dt,  C from the damped Volterra equation.
The decay rate is Gamma = -Re z*. Saves ../figures/data_lindblad_poles.npz."""
import parallel_utils as pu
import numpy as np

def task(mu):
    from lindblad_analysis import volterra
    from scipy.optimize import fsolve
    t, C = volterra(mu, 30.0, 1501); C3 = C**3; h = t[1] - t[0]; w = np.full_like(t, h); w[0] = w[-1] = h / 2
    F = lambda z: z + mu + 0.25 * np.sum(w * np.exp(-z * t) * C3)
    roots = []
    for x0 in np.linspace(-2.4, -0.1, 12):
        for y0 in (0.0, 0.3, 0.6, 1.0):
            sol, info, ier, msg = fsolve(lambda v: [F(v[0] + 1j * v[1]).real, F(v[0] + 1j * v[1]).imag], [x0, y0], full_output=True)
            if ier == 1 and abs(F(sol[0] + 1j * sol[1])) < 1e-9 and sol[0] > -2.6: roots.append((sol[0], abs(sol[1])))
    roots.sort(key=lambda r: -r[0])
    return mu, roots[0], roots

if __name__ == "__main__":
    mus = np.round(np.r_[np.arange(0, 0.3, 0.01), np.arange(0.3, 2.001, 0.05)], 4)
    res = pu.pmap(task, list(mus))
    G = np.array([-r[1][0] for r in res]); Om = np.array([r[1][1] for r in res])
    G2 = np.array([-(r[2][1][0]) if len(r[2]) > 1 and r[1][1] < 1e-6 and r[2][1][1] < 1e-6 else np.nan for r in res])
    for m, g, o, g2 in zip(mus, G, Om, G2): print(f"{m:.2f} {g:.4f} {o:.4f} {g2:.4f}")
    np.savez("../figures/data_lindblad_poles.npz", mus=mus, Gamma=G, Omega=Om, Gamma2=G2)
