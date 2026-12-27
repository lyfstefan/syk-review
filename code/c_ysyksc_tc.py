"""c_ysyksc_tc.py -- transition temperature of the 2d Yukawa-SYK model from the linearized gap equation.
Scans: (a) clean (Gam = 0), g = 1, g'^2 for eta' = 1, 0, -1, with the first-Matsubara bound T_1;
       (b) g' = 0, T_c versus the elastic rate Gam;
       (c) Gam = 1, eta' = -1 (and 0, +1): T_c versus g'^2 up to the pair-breaking critical point g'^2_c = 2 g^2/(pi Gam N0).
Output: ../figures/data_c_ysyksc_tc.npz and the log c_ysyksc_tc.log (stdout)."""
import parallel_utils as pu
import numpy as np


def prep(T, g2, gp2, eta, Gam):
    import c_ysyksc_lib as L
    p = L.SCProblem(g2=g2, gp2=gp2, eta=eta, Gam=Gam, T=T)
    p.normal()
    return p


def find_Tc(args):
    g2, gp2, eta, Gam = args
    import c_ysyksc_lib as L
    lam = lambda T: prep(T, g2, gp2, eta, Gam).lam_max()
    Thi = 3e-2
    if lam(Thi) > 1:
        return np.nan, np.nan
    T = Thi
    while True:
        Tn = T / 10
        if Tn < 1e-40:
            return 0.0, np.nan
        if lam(Tn) > 1:
            break
        T = Tn
    Tc, _ = L.Tc_search(lambda t: prep(t, g2, gp2, eta, Gam), Tn, T, tol=2e-5)
    # first-Matsubara quantity (diagonal element) and its own crossing T_1 (a lower bound for T_c)
    def one(t):
        return prep(t, g2, gp2, eta, Gam).one_freq()
    T1 = np.nan
    try:
        lo, hi = Tc * 1e-12, Tc * 1.0000001
        if one(lo) > 1 and one(hi) < 1:
            xl, xh = np.log(lo), np.log(hi)
            for _ in range(50):
                xm = 0.5 * (xl + xh)
                if one(np.exp(xm)) > 1:
                    xl = xm
                else:
                    xh = xm
                if xh - xl < 1e-4:
                    break
            T1 = float(np.exp(0.5 * (xl + xh)))
    except Exception:
        pass
    return Tc, T1


if __name__ == "__main__":
    tasks, labels = [], []
    gp2s_clean = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    for eta in [1.0, 0.0, -1.0]:
        for gp2 in gp2s_clean:
            if gp2 == 0 and eta != -1.0:
                continue
            tasks.append((1.0, gp2, eta, 0.0)); labels.append(("clean", eta, gp2, 0.0))
    for Gam in [0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 4.0, 8.0]:
        tasks.append((1.0, 0.0, -1.0, Gam)); labels.append(("gam", -1.0, 0.0, Gam))
    gp2s_dirty = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.53, 0.56]
    for gp2 in gp2s_dirty:
        tasks.append((1.0, gp2, -1.0, 1.0)); labels.append(("dirty", -1.0, gp2, 1.0))
    for eta in [0.0, 1.0]:
        for gp2 in [0.1, 0.25, 0.5, 1.0]:
            tasks.append((1.0, gp2, eta, 1.0)); labels.append(("dirty", eta, gp2, 1.0))
    res = pu.pmap(find_Tc, tasks, workers=2)
    out = np.array([[l[1], l[2], l[3], r[0], r[1]] for l, r in zip(labels, res)])
    kind = np.array([l[0] for l in labels])
    for l, r in zip(labels, res):
        print(f"{l[0]:6s} eta'={l[1]:+.0f} g'^2={l[2]:5.2f} Gam={l[3]:5.2f}:  T_c = {r[0]:.5e}   T_1 = {r[1]:.4e}", flush=True)
    np.savez("../figures/data_c_ysyksc_tc.npz", data=out, kind=kind)
