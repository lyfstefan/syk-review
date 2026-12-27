"""Multichannel limit K = k M of the Kondo lattice with SY exchange (chapter c_kondolat), particle-hole symmetric point.

    G_f(iw) = 1/(iw - Sigma_f),   Sigma_f(tau) = J^2 G_f(tau)^3 + k B(tau) G_c(tau),
    B(inu)  = 1/(1/J_K + Pi(inu)),  Pi(tau) = G_f(tau) G_c(-tau),
G_c = local semicircle propagator at half filling (unrenormalized at leading order in 1/M).
Conformal predictions derived in the text: for k < 1 a solution with Delta_f = 1/4 in which the Kondo part carries a fraction
k of the self-energy, beta J G_f(beta/2)^2 -> (sqrt(pi)/2) sqrt(1-k); the pure Kondo solution has 2 Delta_f = 1/(1+k).
"""
import numpy as np
from kondo_largeN import Grid
from c_kondolat_lib import H


def solve(k, J, JK, beta, M, Gf_w=None, tol=1e-11, maxiter=20000, mix=0.3):
    g = Grid(beta, M)
    iw = 1j * g.wf
    Gc_w = H(iw)
    Gc_t = -0.5 + g.w2t_f(Gc_w - 1 / iw)
    Gc_mt = -Gc_t[::-1]
    if Gf_w is None:
        Gf_w = 1 / iw
    old = np.inf
    for it in range(maxiter):
        Gf_t = -0.5 + g.w2t_f(Gf_w - 1 / iw)
        Pi_w = g.t2w_b(Gf_t * Gc_mt)
        B_w = 1 / (1 / JK + Pi_w)
        B_t = g.w2t_b(B_w - JK)
        SK_t = k * B_t * Gc_t
        S_t = J**2 * Gf_t**3 + SK_t
        S_w = g.t2w_f(S_t)
        new = 1 / (iw - S_w)
        diff = np.max(np.abs(new - Gf_w))
        if diff > old:
            mix = max(0.02, mix * 0.7)
        old = diff
        Gf_w = (1 - mix) * Gf_w + mix * new
        if diff < tol:
            break
    Gf_t = -0.5 + g.w2t_f(Gf_w - 1 / iw)
    SK_w = g.t2w_f(SK_t)
    i0 = M // 2
    frac = (SK_w[i0] / S_w[i0]).real          # Kondo fraction of Sigma_f at the lowest Matsubara frequency
    return dict(Gf_w=Gf_w, Ghalf=-Gf_t[M // 2], frac=frac, B0=B_w[M // 2].real, JKPi0=JK * Pi_w[M // 2].real,
                diff=diff, it=it)


if __name__ == "__main__":
    import sys
    k = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    JK = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    J = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    pred = np.sqrt(np.pi) / 2 * np.sqrt(max(1 - k, 0))
    print(f"k={k} J_K={JK} J={J}: prediction beta J G(beta/2)^2 -> {pred:.4f} (Delta_f=1/4 solution), Kondo fraction -> {k}")
    Gw = None
    prevM = None
    rows = []
    for bJ in (10, 20, 40, 80, 160, 320, 640, 1280):
        beta = bJ / J
        M = int(2 ** max(13, int(np.ceil(np.log2(30 * beta / np.pi)))))
        if Gw is not None and M != prevM:
            gold = Grid(beta / 2, prevM); gnew = Grid(beta, M)
            Gw = 1 / (1j * gnew.wf - np.interp(gnew.wf, gold.wf, (1j * gold.wf - 1 / Gw).real)
                      - 1j * np.interp(gnew.wf, gold.wf, (1j * gold.wf - 1 / Gw).imag))
        elif Gw is not None:
            gold = Grid(beta / 2, M); gnew = Grid(beta, M)
            S = 1j * gold.wf - 1 / Gw
            Gw = 1 / (1j * gnew.wf - np.interp(gnew.wf, gold.wf, S.real) - 1j * np.interp(gnew.wf, gold.wf, S.imag))
        r = solve(k, J, JK, beta, M, Gf_w=Gw)
        Gw, prevM = r["Gf_w"], M
        rows.append((bJ, bJ * r["Ghalf"]**2, r["frac"], r["JKPi0"], r["diff"]))
        print(f"betaJ={bJ:5d} M={M:7d} betaJ G(b/2)^2={bJ*r['Ghalf']**2:.4f} Kondo frac={r['frac']:.4f} "
              f"J_K Pi(0)={r['JKPi0']:.5f} conv={r['diff']:.1e} it={r['it']}", flush=True)
    np.savez("../figures/data_c_kondolat_mc_k%.2f_JK%.2f_J%.3f.npz" % (k, JK, J), rows=np.array(rows), k=k, JK=JK, J=J)
