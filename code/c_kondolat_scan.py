"""Temperature scans of the large-M Kondo lattice with SY exchange (chapter c_kondolat).

J_K = 0.35, n_c = 0.35, n_f = 1/2, semicircle D = 1.  For each J/T_K^0, cool from 2 T_K^0 to 0.025 T_K^0 with warm starts;
record v = |V|^2, lambda, mu, J_K chi_K, the free energy F and the entropy S = -dF/dT (centred difference, beta(1 +- 0.004)),
low-frequency Fermi-liquid parameters and the Luttinger count at the lowest temperature.
"""
import parallel_utils as pu
import numpy as np
from c_kondolat_lib import make, luttinger, Nint

JK, NC = 0.35, 0.35
TK0 = 8.219490e-03          # free-spin mean-field Kondo temperature for J_K = 0.35, n_c = 0.35 (c_kondolat_tk.py)
TS = np.array([2.0, 1.5, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.035, 0.025])


def run(Jr):
    out = {k: [] for k in ("T", "v", "lam", "mu", "chiK", "F", "S", "lam_t", "invZ", "ImS0", "diff", "Gf_half")}
    prev = None
    for t in TS:
        T = t * TK0
        Fs = []
        sols = []
        for fac in (1.0, 1.004, 0.996):
            L = make(T * fac, Jr * TK0, JK, NC)
            if prev is not None:
                L.init_from(prev)
            L.solve(tol=1e-11, maxiter=4000)
            Fs.append(L.free_energy())
            sols.append(L)
            if fac == 1.0:
                prev = L
        L = sols[0]
        S = -(Fs[1] - Fs[2]) / (T * 1.004 - T * 0.996)
        lt, iz, im = L.fl_params()
        Gt = L.Gtau(1 / (L.iw - L.x[1] - L.Sf) if L.x[0] == 0 else L.greens(*L.x)[3], L.x[1])
        for k, val in zip(out.keys(), (T, L.x[0], L.x[1], L.x[2], JK * L.chiK(), Fs[0], S, lt, iz, im,
                                       max(s.diff for s in sols), Gt[L.M // 2])):
            out[k].append(val)
        print(f"J/TK0={Jr:5.2f} T/TK0={t:6.3f} v={L.x[0]:.4e} lam={L.x[1]:.4e} mu={L.x[2]:.5f} JKchi={JK*L.chiK():.4f} "
              f"S={S:.5f} conv={max(s.diff for s in sols):.1e} it={L.it}", flush=True)
    lut = luttinger(prev)
    eps = np.linspace(-1, 1, 801)
    nk, Ak = prev.nk(eps)
    res = {k: np.array(v) for k, v in out.items()}
    res.update({"lut_" + k: v for k, v in lut.items()})
    res.update(Jr=Jr, eps=eps, nk=nk, Ak=Ak)
    print(f"J/TK0={Jr:5.2f} Luttinger: eps*={lut['eps_star']:.5f} volume={lut['volume']:.5f} m*/m={lut['mstar']:.3f} "
          f"gamma_qp={lut['gamma_qp']:.2f}", flush=True)
    return res


if __name__ == "__main__":
    import sys
    Jrs = [float(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else [0, 1, 2, 3, 4, 5, 6, 6.5, 7, 7.5, 8, 9, 10, 12]
    results = pu.pmap(run, Jrs, workers=2)
    save = {}
    for r in results:
        tag = ("%.2f" % r["Jr"]).replace(".", "p")
        for k, v in r.items():
            save[k + "_" + tag] = v
    save["Jrs"] = np.array(Jrs)
    save["TS"] = TS
    save["TK0"] = TK0
    np.savez("../figures/data_c_kondolat_scan.npz", **save)
