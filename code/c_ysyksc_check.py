"""c_ysyksc_check.py -- checks of the Matsubara machinery of c_ysyksc_lib.py.
(1) gamma = 1/3 model, V = (gbar/|W|)^(1/3): T_c/gbar must be 3.9912 (c_gamma, compressed grid of c_gamma_lib).
(2) clean 2d Yukawa-SYK (g only): T_c and its convergence with the grid parameters; comparison with 3.99 gbar,
    gbar = g^4/(81 sqrt3 pi^3 vF^2 N0).
(3) BCS limit of the stiffness formulas: constant Delta, local elastic rate -> dirty-limit tanh formula."""
import numpy as np
import c_ysyksc_lib as L


def gamma_model_Tc(gbar=1.0, n0=48, r=1.08):
    def lam(T):
        p = L.SCProblem(g2=0.0, gp2=0.0, T=T, m2=1e-3 * T, n0=n0, r=r, wmax=1e12 * gbar)
        kt = p.kt
        f = lambda k: np.pi * (gbar / (2 * np.pi * T * k)) ** (1 / 3)
        ker = L.kernel_from_function(f, p.uu, kt)
        Sm, Sp, Dm = L.block_mats(ker, p.grid, np.zeros(p.n, dtype=np.int64))
        w = p.w
        wt = w + T * Dm @ np.ones(p.n)
        A = wt / w
        M = (T * (Sm + Sp) / w[None, :]) / A[:, None]
        return np.max(np.linalg.eigvals(M).real)
    from scipy.optimize import brentq
    return np.exp(brentq(lambda x: np.log(lam(np.exp(x))), np.log(1.0), np.log(20.0), xtol=1e-8))


def _prep(T, n0, r, wmax, hu):
    p = L.SCProblem(g2=1.0, T=T, n0=n0, r=r, wmax=wmax, hu=hu)
    p.normal()
    return p


if __name__ == "__main__":
    print("(1) gamma=1/3 model: T_c/gbar =", gamma_model_Tc(), " (c_gamma: 3.9912)")
    print("    finer grid (n0=96, r=1.04):", gamma_model_Tc(n0=96, r=1.04))

    g2 = 1.0
    gbar = g2 ** 2 / (81 * np.sqrt(3) * np.pi ** 3)
    print("(2) clean model, gbar =", gbar, " 3.9912 gbar =", 3.9912 * gbar)
    for (n0, r, wmax, hu) in [(48, 1.08, 3e3, 1 / 20), (96, 1.04, 3e3, 1 / 20), (48, 1.08, 3e4, 1 / 20), (48, 1.08, 3e3, 1 / 40)]:
        mk = lambda T: _prep(T, n0, r, wmax, hu)
        Tc, _ = L.Tc_search(mk, 5e-4, 2e-3, tol=1e-6)
        print(f"    n0={n0} r={r} wmax={wmax} hu={hu:.4f}:  T_c = {Tc:.6e}   T_c/gbar = {Tc / gbar:.4f}")

    # (3) stiffness formula, local scattering, constant gap: rho/(n/m) = 2 pi T sum Delta^2/((w^2+D^2)^{3/2} Z)
    p = L.SCProblem(g2=0.0, gp2=0.0, Gam=0.0, T=1e-3, m2=1e-6)
    w = p.w
    for Gam in [0.0, 0.05, 1.0]:
        Dl = 0.01
        R = np.sqrt(w ** 2 + Dl ** 2)
        Z = 1 + 0.5 * Gam / R
        p.wt, p.Phi = Z * w, Z * Dl * np.ones(p.n)
        p.E = np.sqrt(p.wt ** 2 + p.Phi ** 2)
        rho = p.stiffness(vertex=False)
        k = np.arange(0, 2000000); wn = (2 * k + 1) * np.pi * p.T; Rn = np.sqrt(wn ** 2 + Dl ** 2)
        ex = 2 * np.pi * p.T * np.sum(Dl ** 2 / (Rn ** 2 * (Rn + 0.5 * Gam)))
        dirty = np.pi * Dl / Gam * np.tanh(Dl / (2 * p.T)) if Gam > 0 else np.nan
        print(f"(3) Gam={Gam}: grid {rho:.6f}  direct sum {ex:.6f}  dirty limit pi D tau tanh = {dirty:.6f}")

