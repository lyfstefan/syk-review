"""Analysis of the c_fock scans: crossover scales, scaling collapse, golden-rule IPR, occupation memory, energy-resolved data.
Reads ../figures/data_c_fock_scan_N*.npz (from c_fock_scan.py); prints every number quoted in the chapter.
Writes ../figures/data_c_fock_analysis.npz (crossover scales and predictions) for c_fock_figs.py."""
import numpy as np, os
from math import comb
from scipy.optimize import brentq, minimize_scalar

R_GUE, R_POI = 0.5996, 2 * np.log(2) - 1
NS = [N for N in (16, 18, 20, 22, 24, 26) if os.path.exists("../figures/data_c_fock_scan_N%d.npz" % N)]
dat = {N: np.load("../figures/data_c_fock_scan_N%d.npz" % N) for N in NS}


def consts(N):
    n = N // 2; s2 = 6.0 / N**3
    V4 = np.sqrt(s2); V2 = np.sqrt((n - 2) / 4 * s2)
    sig4sq = comb(N, 4) * s2 / 16; sig2 = np.sqrt((N - 1) / 8)          # sigma_2 / kappa
    return n, V4, V2, comb(n, 2), comb(n, 4), sig4sq, sig2


def kc_formula(N, nu4k=None):
    """Eq. (fock_kc): x ln(K4/x) = 1, x = 2 V4 nu4; nu4*kappa = K4/sqrt(8 pi) unless given (measured)."""
    n, V4, V2, K2, K4, _, _ = consts(N)
    A = 2 * V4 * (K4 / np.sqrt(8 * np.pi) if nu4k is None else nu4k)
    xc = brentq(lambda x: x * np.log(K4 / x) - 1, 1e-5, 0.999)
    return A / xc, A, xc


def cross(k, y, y0):
    lk = np.log(k); i = np.where((y[:-1] - y0) * (y[1:] - y0) <= 0)[0]
    if len(i) == 0: return np.nan
    i = i[-1]
    return np.exp(lk[i] + (y0 - y[i]) * (lk[i + 1] - lk[i]) / (y[i + 1] - y[i]))


def spread(scale, key="r_mid", ylo=0.42, yhi=0.58):
    """collapse quality: rms spread in log(kappa/scale_N) of the level crossings y0 in [ylo, yhi]"""
    levels = np.linspace(ylo, yhi, 9); dev = []
    for y0 in levels:
        xs = [np.log(cross(dat[N]["kappa"], dat[N][key].mean(0), y0) / scale[N]) for N in NS]
        xs = np.array(xs); xs = xs[np.isfinite(xs)]
        dev.append(np.var(xs))
    return np.sqrt(np.mean(dev))


if __name__ == "__main__":
    out = {"N": np.array(NS)}
    print("=== constants and predicted kappa_c (J=1)")
    kcs = {}; kcm = {}
    for N in NS:
        n, V4, V2, K2, K4, s4, s2 = consts(N)
        kc, A, xc = kc_formula(N)
        nu4 = dat[N]["nu4_mid"].mean(); nu2 = dat[N]["nu2_mid"].mean()
        kcm[N] = kc_formula(N, nu4)[0]; kcs[N] = kc
        print("N=%d D=%d K2=%d K4=%d sigma4=%.3f A_N=%.3f x_c=%.3f kappa_c=%.2f (measured nu4: %.2f) naive(x=1)=%.2f asym 4A lnN=%.2f"
              % (N, 2 ** (n - 1), K2, K4, np.sqrt(s4), A, xc, kc, kcm[N], A, 4 * A * np.log(N)))
        print("      nu4*kappa: measured %.2f, Gaussian %.2f (ratio %.2f);  nu2*kappa: measured %.2f, Gaussian %.2f (ratio %.2f); <eps^2> = %.4f, exact %.4f"
              % (nu4, K4 / np.sqrt(8 * np.pi), nu4 / (K4 / np.sqrt(8 * np.pi)), nu2, K2 / np.sqrt(4 * np.pi), nu2 / (K2 / np.sqrt(4 * np.pi)),
                 (dat[N]["eps"] ** 2).mean(), (N - 1) / N))
        print("      2 V4 nu4 kappa = %.3f ; 2 V2 nu2 kappa = %.3f (measured nu)" % (2 * V4 * nu4, 2 * V2 * nu2))
    out["kc"] = np.array([kcs[N] for N in NS]); out["kcm"] = np.array([kcm[N] for N in NS])

    print("=== crossover scales from the data")
    rm = 0.5 * (R_GUE + R_POI)
    rows = []
    for N in NS:
        d = dat[N]; k = d["kappa"]; D = 2 ** (N // 2 - 1)
        kr = cross(k, d["r_mid"].mean(0), rm)
        if d["S2_mid"].any():
            D2 = d["S2_mid"].mean(0) / np.log(D / 2); kd = cross(k, D2, 0.5); kF = cross(k, d["F_mid"].mean(0), 0.5)
        else:
            kd = kF = np.nan
        rows.append((N, kr, kd, kF)); print("N=%d kappa(<r>=%.3f) = %.2f, kappa(D2=0.5) = %.2f, kappa(F=0.5) = %.2f, ratio kappa_r/kappa_c = %.2f"
                                           % (N, rm, kr, kd, kF, kr / kcs[N]))
    rows = np.array(rows); out["cross"] = rows
    lN = np.log(rows[:, 0])
    for j, nm in [(1, "<r>"), (2, "D2"), (3, "F")]:
        m = np.isfinite(rows[:, j])
        print("  power-law fit kappa_x ~ N^a for %s: a = %.2f" % (nm, np.polyfit(lN[m], np.log(rows[m, j]), 1)[0]))
    print("  local exponent of the formula kappa_c(N): %.2f (N=16..%d)" % (np.polyfit(lN, np.log(out["kc"]), 1)[0], NS[-1]))

    print("=== collapse of <r>(kappa): rms spread of log crossings")
    for nm, sc in [("kappa", {N: 1.0 for N in NS}), ("kappa/N^2", {N: N**2.0 for N in NS}),
                   ("kappa/N^2.5", {N: N**2.5 for N in NS}), ("kappa/(N^2.5 lnN)", {N: N**2.5 * np.log(N) for N in NS}),
                   ("kappa/kappa_c(formula)", kcs)]:
        print("  %-24s %.3f" % (nm, spread(sc)))
    res = minimize_scalar(lambda a: spread({N: N**a for N in NS}), bounds=(0.5, 5), method="bounded")
    out["a_best"] = res.x
    print("  best a for kappa/N^a: %.2f (spread %.3f)" % (res.x, res.fun))

    print("=== golden-rule participation ratio, D*IPR/2 measured vs sqrt(2/pi) sigma_2/Gamma (measured nu)")
    for N in [N for N in NS if dat[N]["I_mid"].any()]:
        d = dat[N]; k = d["kappa"]; D = 2 ** (N // 2 - 1)
        n, V4, V2, K2, K4, s4, s2 = consts(N)
        G = 2 * np.pi * (V4**2 * d["nu4_mid"].mean() + V2**2 * d["nu2_mid"].mean()) / k
        pred = np.sqrt(2 / np.pi) * s2 * k / G
        meas = D * d["I_mid"].mean(0) / 2
        sel = (k >= 0.5) & (k <= 4)
        print("N=%d sigma4=%.3f" % (N, np.sqrt(s4)), " kappa", k[sel], "\n    meas", np.round(meas[sel], 2), "\n    pred", np.round(pred[sel], 2),
              "\n    Gamma*nu4", np.round(G[sel] * d["nu4_mid"].mean() / k[sel], 2), " Gamma/kappa", np.round(G[sel] / k[sel], 3))
        out["IPRpred%d" % N] = pred

    print("=== occupation memory M vs energy-conservation value M_th = (1/n) s^2/(s^2 + sigma4^2), s^2 = kappa^2 sum eps^2/4")
    for N in [N for N in NS if dat[N]["M"].any()]:
        d = dat[N]; k = d["kappa"]; n, V4, V2, K2, K4, s4, s2 = consts(N)
        se = (d["eps"] ** 2).sum(1).mean() / 4
        Mth = (1 / n) * k**2 * se / (k**2 * se + s4)
        out["Mth%d" % N] = Mth
        sel = [0, 4, 6, 9, 12, 16, 22] if len(k) > 22 else range(len(k))
        print("N=%d" % N, " kappa", k[sel], "\n    M  ", np.round(d["M"].mean(0)[sel], 4), "\n    Mth", np.round(Mth[sel], 4),
              "\n    F  ", np.round(d["F_mid"].mean(0)[sel], 4), " D*F:", np.round((2 ** (N // 2 - 1) * d["F_mid"].mean(0))[sel], 2))

    print("=== energy-resolved data (16 quantile bins), local criterion kappa_c(E) from measured nu4(E)")
    for N in NS:
        d = dat[N]; k = d["kappa"]
        nu4b = d["nu4_b"].mean(0)
        kcE = np.array([kc_formula(N, v)[0] if v > 0 else 0 for v in nu4b])
        out["kcE%d" % N] = kcE; out["nu4b%d" % N] = nu4b
        for kap in (4.0, 8.0):
            if kap not in k: continue
            ik = list(k).index(kap)
            eb = d["E_b"].mean(0)[ik]; s = np.sqrt((N - 1) / 8 * kap**2 + consts(N)[5])
            print("N=%d kappa=%g  E/sigma" % (N, kap), np.round(eb / s, 2)[::2], "\n    r(E)  ", np.round(d["r_b"].mean(0)[ik], 3)[::2],
                  "\n    D2(E) ", (np.round(-d["lnI_b"].mean(0)[ik] / np.log(2 ** (N // 2 - 2)), 2)[::2] if d["lnI_b"].any() else "-"),
                  "\n    nu4(E)kappa", np.round(nu4b, 1)[::2], "\n    kappa_c(E)", np.round(kcE, 1)[::2])
    np.savez("../figures/data_c_fock_analysis.npz", **out)


def kappa_global():
    """kappa* at which the golden-rule width equals the mean level spacing at the band centre, Gamma rho = 1
    (Gamma = 2 pi (V4^2 nu4 + V2^2 nu2)/kappa with measured nu, rho = D / (sqrt(2 pi) sigma)); solved by bisection."""
    for N in NS:
        n, V4, V2, K2, K4, s4, s2 = consts(N); D = 2 ** (n - 1); d = dat[N]
        g = 2 * np.pi * (V4**2 * d["nu4_mid"].mean() + V2**2 * d["nu2_mid"].mean())
        f = lambda k: g / k * D / (np.sqrt(2 * np.pi) * np.sqrt(s2**2 * k**2 + s4)) - 1
        ks = brentq(f, 0.1, 1e4)
        print("N=%d  kappa*(Gamma rho = 1) = %.2f" % (N, ks))
