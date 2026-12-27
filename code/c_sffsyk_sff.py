"""Spectral form factors from the stored ED spectra (chapter c_sffsyk).

usage: python c_sffsyk_sff.py N [WORKERS] [tag]     (tag e.g. '_k4' for sparse data)

Reads ../figures/data_c_sffsyk_spec_N{N}{tag}_s*.npz and writes ../figures/data_c_sffsyk_sff_N{N}{tag}.npz with
ensemble sums over realizations (R) of
  * block (even-parity) SFF on a log grid tg:  Z(it), |Z|^2, |Z|^4 (raw spectra),  Z(it), |Z|^2 for the
    fixed-norm ensemble (E -> E/s_J, s_J^2 = Tr H^2 / <Tr H^2>), and Z(beta1+it), |Z|^2 at beta1, plus Z(beta1), Z(2 beta1);
  * full-space SFF (both blocks, or 2 x even block when N = 2,6 mod 8) at beta = 0 and beta1;
  * windowed SFF Y(t) = sum_n f(E_n) e^{-i E_n t}, f = exp(-E^2/2w^2), on distinct levels, on a grid tw,
    for four treatments of each realization: raw, scale-fixed, moments 1..4 fixed, moments 1..6 fixed,
    and two window widths w = 0.5 sigma and 0.25 sigma (sigma^2 = mean Tr H^2 / D);
  * histograms of distinct levels for each treatment (to build the random-matrix prediction).
"""
import parallel_utils as pu
import sys, glob
import numpy as np
from math import comb, factorial

BETA1 = 5.0
NB_HIST = 400


def moment_map(E, targets, K):
    """Polynomial map g(E) = sum_{k<K} a_k E^k such that mean(g(E)^j) = targets[j-1], j = 1..K."""
    from scipy.optimize import root
    E = E.astype(np.float64)
    s = np.sqrt(np.mean(E ** 2) / targets[1])
    a0 = np.zeros(K); a0[1] = 1.0 / s
    V = np.vander(E, K, increasing=True)          # D x K

    def F(a):
        g = V @ a
        return np.array([np.mean(g ** j) for j in range(1, K + 1)]) / targets[:K] ** 0 - targets[:K]

    def Jac(a):
        g = V @ a
        return np.array([j * (g ** (j - 1))[:, None] * V for j in range(1, K + 1)]).mean(axis=1)

    sol = root(F, a0, jac=Jac, method="hybr", options={"xtol": 1e-13})
    g = V @ sol.x
    ok = sol.success and np.all(np.diff(np.sort(E)) >= 0) and np.all(np.diff(g[np.argsort(E)]) > 0)
    return g, ok, np.max(np.abs(F(sol.x)))


def work(task):
    (N, E0, E1, s, tg, tw, ws, targets, hedges, dfac, full_mode) = task
    R, D = E0.shape
    nT, nW = len(tg), len(tw)
    acc = {k: np.zeros(nT, complex) for k in ["Z0", "ZF0", "ZF1", "Zb", "Zfull0", "Zfullb"]}
    acc.update({k: np.zeros(nT) for k in ["Z0sq", "Z0q", "ZF0sq", "Zbsq", "Zfull0sq", "Zfullbsq"]})
    acc["Zb_beta"] = 0.0; acc["Zb_2beta"] = 0.0; acc["Zfull_beta"] = 0.0; acc["Zfull_2beta"] = 0.0
    nv = 4
    acc["Y"] = np.zeros((nv, len(ws), nW), complex); acc["Ysq"] = np.zeros((nv, len(ws), nW))
    acc["YF_Ef"] = np.zeros((len(ws), nW), complex); acc["YF_Efp"] = np.zeros((len(ws), nW), complex)
    acc["hist"] = np.zeros((nv, len(hedges) - 1))
    acc["fail"] = 0; acc["resid"] = 0.0
    dE = np.zeros(R); mom = np.zeros((R, 6))
    for r in range(R):
        e0 = E0[r].astype(np.float64)
        # --- block SFF on the log grid
        P = np.exp(-1j * np.outer(tg, e0))
        wb = np.exp(-BETA1 * e0)
        z0 = P.sum(1); zb = P @ wb
        acc["Z0"] += z0; acc["Z0sq"] += np.abs(z0) ** 2; acc["Z0q"] += np.abs(z0) ** 4
        acc["Zb"] += zb; acc["Zbsq"] += np.abs(zb) ** 2
        acc["Zb_beta"] += wb.sum(); acc["Zb_2beta"] += (wb ** 2).sum()
        PF = np.exp(-1j * np.outer(tg, e0 / s[r]))
        zf = PF.sum(1)
        acc["ZF0"] += zf; acc["ZF0sq"] += np.abs(zf) ** 2
        acc["ZF1"] += PF @ (e0 / s[r])            # sum E e^{-iEt}: <Z_F>'(t) = -i <ZF1>
        # --- full space
        if full_mode == "double":
            zfull0, zfullb = 2 * z0, 2 * zb; Zfb, Zf2b = 2 * wb.sum(), 2 * (wb ** 2).sum()
        elif full_mode == "none":                  # odd block not computed
            zfull0, zfullb = 0 * z0, 0 * zb; Zfb, Zf2b = 0.0, 0.0
        else:
            e1 = E1[r].astype(np.float64)
            P1 = np.exp(-1j * np.outer(tg, e1)); w1 = np.exp(-BETA1 * e1)
            zfull0 = z0 + P1.sum(1); zfullb = zb + P1 @ w1
            Zfb, Zf2b = wb.sum() + w1.sum(), (wb ** 2).sum() + (w1 ** 2).sum()
        acc["Zfull0"] += zfull0; acc["Zfull0sq"] += np.abs(zfull0) ** 2
        acc["Zfullb"] += zfullb; acc["Zfullbsq"] += np.abs(zfullb) ** 2
        acc["Zfull_beta"] += Zfb; acc["Zfull_2beta"] += Zf2b
        # --- windowed SFF on distinct levels, four treatments
        ed = np.sort(e0)[::dfac]
        dE[r] = e0.max() - e0.min()
        mom[r] = [np.mean(ed ** j) for j in range(1, 7)]
        variants = [ed, ed / s[r]]
        for K in (4, 6):
            g, ok, res = moment_map(ed, targets, K)
            if not ok:
                acc["fail"] += 1
            acc["resid"] = max(acc["resid"], res)
            variants.append(g)
        for v, ev in enumerate(variants):
            Pw = np.exp(-1j * np.outer(tw, ev))
            acc["hist"][v] += np.histogram(ev, bins=hedges)[0]
            for iw, w in enumerate(ws):
                y = Pw @ np.exp(-ev ** 2 / (2 * w ** 2))
                acc["Y"][v, iw] += y; acc["Ysq"][v, iw] += np.abs(y) ** 2
                if v == 1:   # fixed-norm ensemble: sum E f(E) e^{-iEt} and sum E f'(E) e^{-iEt}
                    fw = np.exp(-ev ** 2 / (2 * w ** 2))
                    acc["YF_Ef"][iw] += Pw @ (ev * fw)
                    acc["YF_Efp"][iw] += Pw @ (ev * fw * (-ev / w ** 2))
    acc["dE"] = dE; acc["mom"] = mom
    return acc


if __name__ == "__main__":
    N = int(sys.argv[1]); W = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    files = sorted(glob.glob(f"../figures/data_c_sffsyk_spec_N{N}{tag}_s*.npz"))
    E0, E1, sJ2 = [], [], []
    for fn in files:
        d = np.load(fn)
        E0.append(d["E0"]); sJ2.append(d["sumJ2"])
        if "E1" in d:
            E1.append(d["E1"])
    E0 = np.concatenate(E0); sJ2 = np.concatenate(sJ2)
    E1 = np.concatenate(E1) if E1 else None
    R, D = E0.shape
    M = comb(N, 4); v = factorial(3) / N ** 3
    s = np.sqrt(sJ2 / (M * v))
    sigma = np.sqrt(M * v / 16)
    dfac = 2 if N % 8 == 4 else 1
    full_mode = "double" if N % 8 in (2, 6) else "both"
    if full_mode == "both" and E1 is None:
        full_mode = "none"
    # grids
    rho0 = (D / dfac) / (np.sqrt(2 * np.pi) * sigma)          # Gaussian estimate of the central density
    tH = 2 * np.pi * rho0
    tg = np.logspace(-1.3, np.log10(30 * tH), 1600)
    tw = np.logspace(np.log10(0.3), np.log10(0.6 * tH), 260)
    ws = np.array([0.5, 0.25]) * sigma
    ed_all = np.sort(E0, axis=1)[:, ::dfac].astype(np.float64)
    targets = np.array([np.mean(ed_all ** j) for j in range(1, 7)])
    hedges = np.linspace(-1.2 * np.abs(E0).max(), 1.2 * np.abs(E0).max(), NB_HIST + 1)
    nchunk = max(W, min(R // 8, 6 * W))
    idx = np.array_split(np.arange(R), nchunk)
    tasks = []
    for ii in idx:
        tasks.append((N, E0[ii], (E1[ii] if (E1 is not None and full_mode == "both") else None), s[ii], tg, tw, ws,
                      targets, hedges, dfac, full_mode))
    if full_mode == "none":
        print("  (only the even block: full-space accumulators set to zero)")
    res = pu.pmap(work, tasks, workers=W)
    out = {}
    for k in res[0]:
        if k in ("dE", "mom"):
            out[k] = np.concatenate([r[k] for r in res])
        elif k == "resid":
            out[k] = max(r[k] for r in res)
        else:
            out[k] = sum(r[k] for r in res)
    out.update(dict(N=N, R=R, D=D, M=M, sigma=sigma, s=s, tg=tg, tw=tw, ws=ws, beta1=BETA1, dfac=dfac,
                    targets=targets, hedges=hedges, tH_gauss=tH, full_mode=full_mode))
    np.savez(f"../figures/data_c_sffsyk_sff_N{N}{tag}.npz", **out)
    print(f"N={N}{tag}: R={R}, D={D}, sigma={sigma:.4f}, var(s^2)*M/2 = {np.var(s**2)*M/2:.3f} (exact 1), "
          f"moment-map failures {out['fail']}, max residual {out['resid']:.1e}")
    print(f"  plateau check: <|Z_block(it)|^2> at largest t / D = {out['Z0sq'][-50:].mean()/R/D:.4f} "
          f"(1 for N=0,2,6 mod 8, 2 for N=4 mod 8 Kramers)")
