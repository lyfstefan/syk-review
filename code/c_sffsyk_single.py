"""Single-realization SFF: fluctuations and time averaging (chapter c_sffsyk).

usage: python c_sffsyk_single.py
 (1) N=22 (GUE block): for R0 realizations compute Z(it) on a linear grid t in [T1, T2]; variance of the
     time average over windows T_w compared with tau_c / T_w, tau_c = 2 pi int w^2 / (int w)^2,
     w(E) = min(t/2pi, rho(E)) (GUE, Eq. tavg).
 (2) one N=30 realization (even block, GUE, D=16384, complex64 ED from c_sffsyk_ed-type run) and one N=26
     realization: |Z(it)|^2 on a log grid and its running time average, versus the ramp t Delta E / 2 pi.
Writes ../figures/data_c_sffsyk_single.npz.
"""
import parallel_utils as pu
import glob
import numpy as np

T1, T2, DT = 300.0, 1300.0, 0.25


def series(E):
    t = np.arange(T1, T2, DT)
    z = np.zeros(len(t), complex)
    # recurrence in t: e^{-iE(t+dt)} = e^{-iEt} e^{-iE dt}, re-seeded every 400 steps for accuracy
    for i0 in range(0, len(t), 400):
        ph = np.exp(-1j * E * t[i0]); st = np.exp(-1j * E * DT)
        for i in range(i0, min(i0 + 400, len(t))):
            z[i] = ph.sum(); ph *= st
    return z


def work(Es):
    return np.array([series(E.astype(np.float64)) for E in Es])


if __name__ == "__main__":
    fns = sorted(glob.glob("../figures/data_c_sffsyk_spec_N22_s*.npz"))
    d = np.load(fns[0])
    E = d["E0"][:1200]
    R, D = E.shape
    import os
    res = pu.pmap(work, np.array_split(E, 12), workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    Z = np.concatenate(res)
    t = np.arange(T1, T2, DT)
    Zm = Z.mean(0); K = np.mean(np.abs(Z) ** 2, 0) - np.abs(Zm) ** 2
    A = np.abs(Z) ** 2
    print(f"N=22, R={R}: mean |<Z>|^2/K on [T1,T2] = {np.mean(np.abs(Zm)**2/K):.2e} (slope negligible)")
    print(f"  <|Z|^4>/<|Z|^2>^2 (time average of the ratio) = {np.mean(np.mean(A**2,0)/np.mean(A,0)**2):.3f} (Gaussian 2);  "
          f"pseudo-variance |<(Z-<Z>)^2>|/K = {np.mean(np.abs(np.mean((Z-Zm)**2,0))/K):.3f}")
    # density of the block, and tau_c from Eq. (tavg) at the centre of the window
    allE = E.ravel(); hist, he = np.histogram(allE, bins=300); Ec = 0.5 * (he[1:] + he[:-1]); dEb = he[1] - he[0]
    rho = hist / R / dEb
    tc = 0.5 * (T1 + T2)
    wE = np.minimum(tc / (2 * np.pi), rho)
    tau_c = 2 * np.pi * np.sum(wE ** 2) * dEb / (np.sum(wE) * dEb) ** 2
    dEm = np.mean(E.max(1) - E.min(1))
    print(f"  tau_c = {tau_c:.3f}   (flat-band value 2 pi / Delta E = {2*np.pi/dEm:.3f})")
    # normalize each time point by the ensemble mean, then average over windows
    a = A / np.mean(A, 0)
    Tws = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500])
    var_tw = []
    for Tw in Tws:
        n = int(round(Tw / DT)); nwin = a.shape[1] // n
        av = a[:, :nwin * n].reshape(R, nwin, n).mean(2)
        var_tw.append(av.var())
    var_tw = np.array(var_tw)
    for Tw, v in zip(Tws, var_tw):
        print(f"  T_w={Tw:5.0f}: var of time average = {v:.4f}   tau_c/T_w = {tau_c/Tw:.4f}   ratio {v/(tau_c/Tw):.3f}")
    # autocorrelation of |Z|^2 versus |<Z(t+u)Z(t)^*>_c|^2 / K^2
    us = np.arange(0, 40, DT); nu = len(us)
    ac = np.array([np.mean((a[:, :-nu] - 1) * (a[:, k:k - nu] - 1)) for k in range(nu)])
    cc = np.array([np.mean(np.abs(np.mean((Z[:, :-nu] - Zm[:-nu]) * np.conj(Z[:, k:k - nu] - Zm[k:k - nu]), 0)) ** 2
                           / (K[:-nu] * K[k:k - nu])) for k in range(nu)])
    print(f"  autocorrelation: int du C(u) = {2*np.sum(ac)*DT - ac[0]*DT:.3f}; Wick |<ZZ*>|^2/K^2 integral = "
          f"{2*np.sum(cc)*DT - cc[0]*DT:.3f}")
    # finite-window variance from the Wick correlator: (1/T_w) int_{-T_w}^{T_w} (1-|u|/T_w) C(u) du
    var_w = []
    for Tw in Tws:
        sel = us <= Tw
        var_w.append((2 * np.sum((1 - us[sel] / Tw) * cc[sel]) * DT - cc[0] * DT) / Tw)
    var_w = np.array(var_w)
    for Tw, v, vw in zip(Tws, var_tw, var_w):
        print(f"  T_w={Tw:5.0f}: measured {v:.4f}, Wick finite-window formula {vw:.4f} (ratio {v/vw:.3f})")
    # single realizations on a log grid: N=26 (first realization) and N=30 (bench run)
    out = dict(t=t, us=us, ac=ac, cc=cc, Tws=Tws, var_tw=var_tw, var_w=var_w, tau_c=tau_c, A0=A[0], Kmean=np.mean(A, 0))
    tl = np.logspace(-1, 6.8, 8000)
    for N, fn in [(30, "../figures/data_c_sffsyk_spec_N30_s100.npz"), (34, "../figures/data_c_sffsyk_spec_N34_s100.npz")]:
        try:
            e = np.load(fn)["E0"][0].astype(np.float64)
        except FileNotFoundError:
            print(f"  (no data for N={N})"); continue
        zz = np.array([np.exp(-1j * tt * e).sum() for tt in tl])
        A1 = np.abs(zz) ** 2
        dE1 = e.max() - e.min()
        # running average over a window of 10% in log t
        lt = np.log(tl); sm = np.array([A1[(lt > x - 0.05) & (lt < x + 0.05)].mean() for x in lt])
        out[f"tl"] = tl; out[f"A_N{N}"] = A1; out[f"Asm_N{N}"] = sm; out[f"dE_N{N}"] = dE1; out[f"D_N{N}"] = len(e)
        tHg = 2 * np.pi * len(e) / (np.sqrt(2 * np.pi) * e.std())
        late = (tl > 0.02 * tHg) & (tl < 0.1 * tHg)
        print(f"  N={N} single realization: <|Z|^2 / (t dE/2pi)> over t in [{0.02*tHg:.0f},{0.1*tHg:.0f}], 10% log-window average: "
              f"{np.mean(sm[late] / (tl[late] * dE1 / (2 * np.pi))):.3f} (GUE block: 1); late plateau "
              f"{A1[-800:].mean()/len(e):.3f} D (t > {tl[-800]:.0f}, t_H(Gauss) = {tHg:.0f})")
    np.savez("../figures/data_c_sffsyk_single.npz", **out)
