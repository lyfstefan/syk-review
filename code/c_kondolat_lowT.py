"""Low-temperature heavy-Fermi-liquid runs (chapter c_kondolat): Luttinger count, Sommerfeld coefficient, momentum distribution.

J_K = 0.35, n_c = 0.35; J/T_K^0 in {0, 2, 4, 6}; T/T_K^0 from 0.025 down to 0.0015625 (Matsubara cutoff w_max = 20 D).
"""
import parallel_utils as pu
import numpy as np
from c_kondolat_lib import make, luttinger

JK, NC = 0.35, 0.35
TK0 = 8.219490e-03
TS = np.array([0.025, 0.0125, 0.00625, 0.003125, 0.0015625])


def run(Jr):
    rows, prev = [], None
    for t in TS:
        T = t * TK0
        Fs, sols = [], []
        for fac in (1.0, 1.004, 0.996):
            L = make(T * fac, Jr * TK0, JK, NC, wmax=20.0)
            if prev is not None:
                L.init_from(prev)
            L.solve(tol=1e-11, maxiter=6000)
            Fs.append(L.free_energy()); sols.append(L)
            if fac == 1.0:
                prev = L
        S = -(Fs[1] - Fs[2]) / (T * 0.008)
        lut = luttinger(prev)
        rows.append((t, prev.x[0], prev.x[1], prev.x[2], S / T, lut["gamma_qp"], lut["volume"], lut["eps_star"],
                     lut["mstar"], lut["lam_t"], lut["invZ"], lut["ImS0"], max(s.diff for s in sols)))
        print(f"J/TK0={Jr:4.1f} T/TK0={t:.5f} M={prev.M} v={prev.x[0]:.5e} S/T={S/T:.2f} gamma_qp={lut['gamma_qp']:.2f} "
              f"volume={lut['volume']:.5f} eps*={lut['eps_star']:.5f} m*/m={lut['mstar']:.2f} lam_t={lut['lam_t']:.4e} "
              f"1/Z={lut['invZ']:.3f} ImS0={lut['ImS0']:.2e} conv={max(s.diff for s in sols):.1e}", flush=True)
    eps = np.linspace(-1, 1, 1601)
    nk, Ak = prev.nk(eps)
    return dict(Jr=Jr, rows=np.array(rows), eps=eps, nk=nk, Ak=Ak)


if __name__ == "__main__":
    res = pu.pmap(run, [0.0, 2.0, 4.0, 6.0], workers=2)
    save = {}
    for r in res:
        tag = ("%.1f" % r["Jr"]).replace(".", "p")
        for k in ("rows", "eps", "nk", "Ak"):
            save[k + "_" + tag] = r[k]
    np.savez("../figures/data_c_kondolat_lowT.npz", TS=TS, TK0=TK0, **save)
