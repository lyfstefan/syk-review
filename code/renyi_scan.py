"""Scan S_2(gamma) at several beta with Newton-Krylov on the two-replica saddle (renyi_largeN.py).
Also computes the small-gamma coefficient c(beta) = (J^2/4) int_{R1} int_{R2} G_probe^4 from the gamma -> 0 probe propagator.
Saves ../figures/data_renyi.npz."""
import parallel_utils as pu
import numpy as np
GAMMAS = np.round(np.linspace(0, 1, 21), 3)
def task(beta):
    import renyi_largeN as R
    from scipy.optimize import newton_krylov
    M = int(max(100, 20 * beta)); n = 2 * M; dt = beta / M
    I1, Gs = R.single(beta, M, return_G=True); G = R.block_start(Gs)
    GA0 = R.g0(n, dt, False); GB0 = R.g0(n, dt, True); E = np.eye(n)
    Sb = G**3; Gp = np.linalg.solve(E - dt**2 * GA0 @ Sb, GA0)          # probe propagator at gamma -> 0
    c = 0.25 * dt**2 * np.sum(Gp[:M, M:]**4)
    def res(X, gam):
        S = X**3
        try:
            return gam * np.linalg.solve(E - dt**2 * GA0 @ S, GA0) + (1 - gam) * np.linalg.solve(E - dt**2 * GB0 @ S, GB0) - X
        except np.linalg.LinAlgError:
            return 1e3 * np.ones_like(X)              # reject trial points where a propagator is singular
    out = []
    for gam in GAMMAS:
        if gam > 0:
            try:
                G = newton_krylov(lambda X: res(X, gam), G, f_tol=1e-10, method="lgmres", line_search="wolfe")
            except Exception as e:
                print(beta, gam, "newton failed:", type(e).__name__, flush=True); break
        I2 = R.action([GA0, GB0], [gam, 1 - gam], G, dt)
        out.append((gam, 0.5 * gam * np.log(2) + I2 - 2 * I1, np.abs(res(G, gam)).max() if gam > 0 else 0.0))
    return beta, np.array(out), c
if __name__ == "__main__":
    res = pu.pmap(task, [1.0, 2.0, 5.0, 10.0, 20.0], workers=5)
    out = {}
    for b, r, c in res:
        out[f"b{b}"] = r; out[f"c{b}"] = c
        print(b, "c =", c, "\n  S2:", np.round(r[:, 1], 5), "\n  max residual", r[:, 2].max(), flush=True)
    np.savez("../figures/data_renyi.npz", **out)
