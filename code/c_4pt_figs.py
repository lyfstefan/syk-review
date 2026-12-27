"""Figures and fits for the chapter c_4pt.  Run after c_4pt_analytic.py, c_4pt_ladder.py eig, c_4pt_ladder.py F.
    python c_4pt_figs.py > c_4pt_figs.log
Prints every fitted number quoted in Section 'The ladder sum at finite coupling'."""
import os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import publication_style as ps
import mpmath as mp

ps.apply_style(); C, DASH = ps.C, ps.DASH
FIG = "../figures/"


def Fh2_table(q=4, nterm=30):
    """F_{h!=2}(chi) for q=4 on a chi grid (cached)."""
    fn = FIG + "data_c_4pt_Fh2table.npz"
    if os.path.exists(fn):
        d = np.load(fn); return d["chi"], d["F"]
    from c_4pt_analytic import roots, cn2, Fh
    hs = roots(q, nterm); cs = [cn2(h, q) for h in hs]
    chi = np.concatenate([np.linspace(1e-4, 0.9, 400), np.linspace(0.9, 0.98, 41)[1:]])
    F = np.array([float(sum(c * Fh(h, mp.mpf(x)) for c, h in zip(cs, hs))) for x in chi])
    np.savez(fn, chi=chi, F=F)
    return chi, F


def S(th):
    return th / (2 * np.tan(th / 2)) - 1


if __name__ == "__main__":
    an = np.load(FIG + "data_c_4pt_analytic.npz")
    # ------------------------------------------------------------------ fig 1: k_c and F_{h!=2}
    fig, (a, a2, b) = plt.subplots(1, 3, figsize=(ps.width(2), 2.5), layout="constrained")
    hg = an["hgrid"]
    for q, col in ((4, C["blue"]), (6, C["red"]), (8, C["green"])):
        y = an[f"kc_q{q}"].copy(); y[np.abs(y) > 8] = np.nan
        a.plot(hg, y, color=col, lw=1.0, label=rf"${q}$")
        tab = an[f"ope_q{q}"]
        hs = np.concatenate([[2.0], tab[:3, 1]])
        a.plot(hs, np.ones_like(hs), "o", color=col, ms=3.0, mfc="none", mew=0.8)
        a2.plot(an["sgrid"], an[f"kc_line_q{q}"], color=col, lw=1.0, label=rf"${q}$")
    a.axhline(1, color="k", lw=0.5, ls=(0, (2, 2)))
    a.axhline(0, color="k", lw=0.4)
    a.set_xlim(-1.5, 8.5); a.set_ylim(-4, 4)
    a.set_xlabel(r"$h$"); a.set_ylabel(r"$k_c(h)$"); a.set_title("(a)", loc="left", pad=3)
    a2.set_xlabel(r"$s$"); a2.set_ylabel(r"$k_c(\frac12+is)$"); a2.set_title("(b)", loc="left", pad=3)
    a2.set_xlim(0, 6); a2.set_ylim(-4.2, 0)
    a2.legend(title=r"$q$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="lower right")
    chi = an["chi"]
    b.semilogy(chi, an["Fh2_q4"], color=C["blue"], lw=1.0, label=r"$\mathcal{F}_{h\neq2}$")
    b.semilogy(chi, an["Fh2_first_q4"], color=C["red"], lw=1.0, ls=DASH[1], label=r"$c_1^2F_{h_1}$")
    b.semilogy(chi, an["F0_q4"], color=C["green"], lw=1.0, ls=DASH[2], label=r"$\mathcal{F}_0$")
    b.set_xlabel(r"$\chi$"); b.set_ylabel(r"$\mathcal{F}(\chi)$, $q=4$"); b.set_title("(c)", loc="left", pad=3)
    b.set_xlim(0, 0.9); b.set_ylim(1e-7, 3)
    b.legend(frameon=False, fontsize=7, handlelength=1.6, loc="lower right")
    ps.save(fig, FIG + "fig_c_4pt_kc")
    plt.close(fig)

    # ------------------------------------------------------------------ eigenvalue analysis
    ev = np.load(FIG + "data_c_4pt_eig.npz")
    kc4 = {4: 3 / 7, 6: 0.318182}
    print("=== k(2,n): (1-k) bcJ/n, extrapolations")
    fits = {}
    for q in (4, 6):
        rows = ev[f"q{q}"]; aK = float(ev[f"alphaK_q{q}"])
        # keep the finer grid of each beta J
        bcJs = np.unique(rows[:, 0]); best = []
        for x in bcJs:
            r = rows[rows[:, 0] == x]; best.append(r[np.argmax(r[:, 1])])
        best = np.array(best)
        # discretization: compare with the M/2 run
        for x in bcJs:
            r = rows[rows[:, 0] == x]
            if len(r) == 2:
                i = np.argsort(-r[:, 1])
                print(f"  q={q} bcJ={x}: k(2,2) M={int(r[i[0],1])}: {r[i[0],2]:.6f}, M/2: {r[i[1],2]:.6f}, diff {abs(r[i[0],2]-r[i[1],2]):.1e}")
        X = []; Y = []
        for j, n in enumerate(range(2, 7)):
            k = best[:, 2 + 2 * j]; y = (1 - k) * best[:, 0] / n
            # two-point extrapolation in 1/bcJ from the two largest bcJ
            ext = 2 * y[-1] - y[-2]
            print(f"  q={q} n={n}: (1-k)bcJ/n = " + " ".join(f"{v:.4f}" for v in y) + f"   linear extrap. -> {ext:.4f}  (alpha_K = {aK:.4f})")
            sel = best[:, 0] >= 50
            for x, v in zip(best[sel, 0], y[sel]):
                X.append([1.0, n / x, 1 / x, (n / x) ** 2, 1 / x ** 2]); Y.append(v)
        X = np.array(X); Y = np.array(Y)
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = np.max(np.abs(X @ coef - Y))
        print(f"  q={q} global fit (bcJ>=50, n=2..6): alpha_K={coef[0]:.4f}, a(n/bcJ)={coef[1]:.3f}, b(1/bcJ)={coef[2]:.3f}, max resid {resid:.1e};  predicted alpha_K={aK:.4f}  rel diff {coef[0]/aK-1:+.2%}")
        X3 = X[:, :3]; c3, *_ = np.linalg.lstsq(X3, Y, rcond=None)
        print(f"  q={q} 3-param fit: alpha_K={c3[0]:.4f}  (n/bcJ) {c3[1]:.3f}  (1/bcJ) {c3[2]:.3f}  max resid {np.max(np.abs(X3@c3-Y)):.1e}")
        fits[q] = (best, coef, aK)
        sec = best[:, 7::2]
        print(f"  q={q} second eigenvalue n=4,5,6 at largest bcJ: {sec[-1]}, k_c(4)={kc4[q]:.4f};  extrap (2x-y): {2*sec[-1]-sec[-2]}")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    cols = [C["blue"], C["red"], C["green"], "0.35", "C4"]
    for q, mk in ((4, "o"), (6, "s")):
        best, coef, aK = fits[q]
        for j, n in enumerate(range(2, 7)):
            k = best[:, 2 + 2 * j]; y = (1 - k) * best[:, 0] / n
            a.plot(1 / best[:, 0], y, mk, color=cols[j], ms=3.0, mfc="none" if q == 6 else cols[j], mew=0.8,
                   label=rf"${n}$" if q == 4 else None)
            xx = np.linspace(0, 1 / 50, 50)
            a.plot(xx, coef[0] + coef[1] * n * xx + coef[2] * xx + coef[3] * (n * xx) ** 2 + coef[4] * xx ** 2,
                   color=cols[j], lw=0.6)
        a.plot([0], [aK], "*", color="k" if q == 4 else "0.5", ms=6)
    a.set_xlabel(r"$1/\beta\mathcal{J}$"); a.set_ylabel(r"$(1-k(2,n))\,\beta\mathcal{J}/|n|$")
    a.set_xlim(-0.002, 0.075); a.set_ylim(0.6, 3.05)
    a.set_title("(a)", loc="left", pad=3)
    a.legend(title=r"$n$", frameon=False, fontsize=6.5, title_fontsize=6.5, handlelength=0.8, ncol=5, columnspacing=0.6, loc="lower left")
    for q, mk, kk in ((4, "o", 3 / 7), (6, "s", kc4[6])):
        best = fits[q][0]
        for j, n in enumerate(range(4, 7)):
            b.plot(1 / best[:, 0], best[:, 7 + 2 * j], mk, color=cols[j + 2], ms=3.0, mfc="none" if q == 6 else cols[j + 2], mew=0.8,
                   label=rf"${n}$" if q == 4 else None)
        b.axhline(kk, color="k", lw=0.6, ls=(0, (3, 2)))
    b.text(0.045, 3 / 7 + 0.01, r"$k_c(4),\ q=4$", fontsize=7)
    b.text(0.045, kc4[6] + 0.01, r"$k_c(4),\ q=6$", fontsize=7)
    b.set_xlabel(r"$1/\beta\mathcal{J}$"); b.set_ylabel(r"$h=4$ eigenvalue of $K_n$")
    b.set_ylim(0.1, 0.47)
    b.set_xlim(-0.002, 0.075); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$n$", frameon=False, fontsize=6.5, title_fontsize=6.5, handlelength=0.8, ncol=3, columnspacing=0.6, loc="lower left")
    ps.save(fig, FIG + "fig_c_4pt_eig")
    plt.close(fig)

    # ------------------------------------------------------------------ four-point function
    F = np.load(FIG + "data_c_4pt_F.npz")
    chit, Ft = Fh2_table()
    Fh2 = lambda x: np.interp(x, chit, Ft)
    aK = 4 * (np.pi + 2 / 3) * 0.1872
    pref = 6 * (4 * np.pi / 3) / (np.pi ** 2 * aK) / np.sqrt(2)      # per beta J
    print(f"=== four-point function: 6 alpha0/(pi^2 alpha_K)/sqrt2 = {pref:.5f} per beta J (alpha_K={aK:.4f})")
    bJs = [10, 20, 40, 80, 160, 320]
    def Mof(bJ):
        return int(2 ** np.ceil(np.log2(12.8 * bJ)))
    configs = [(25, 1, "theta12=theta34=pi/2"), (25, 0, "theta12=pi/4, theta34=pi/2"), (50, 1, "theta12=pi/2, theta34=pi"),
               (50, 0, "theta12=pi/4, theta34=pi")]
    summary = []
    for w34, a_idx, name in configs:
        th34 = 2 * np.pi * w34 / 100
        Rv, Rh, chis = [], [], []
        for bJ in bJs:
            M = Mof(bJ)
            for MM, store in ((M, Rv), (M // 2, Rh)):
                key = f"bJ{bJ}_M{MM}_w{w34}"
                R = F[key + "_R"][a_idx]; ch = F[key + "_chi"][a_idx]
                store.append(R[0])
                if MM == M: chis.append(ch[0])
        Rv, Rh = np.array(Rv), np.array(Rh)
        w12 = F[f"bJ10_M128_w{w34}_w12"][a_idx]; th12 = 2 * np.pi * w12
        A_pred = pref * S(th12) * S(th34)
        chi0 = chis[-1]
        sel = np.array(bJs) >= 40
        X = np.vstack([np.array(bJs)[sel], np.ones(sel.sum()), 1 / np.array(bJs)[sel]]).T
        c, *_ = np.linalg.lstsq(X, Rv[sel], rcond=None)
        slope_last = (Rv[-1] - Rv[-2]) / (bJs[-1] - bJs[-2])
        print(f"  {name}: chi={chi0:.4f}  R(bJ)={np.round(Rv,5)}  (M/2: {np.round(Rh,5)})")
        print(f"     max |R(M)-R(M/2)| = {np.max(np.abs(Rv-Rh)):.1e};  slope pred {A_pred:.6f}, fit A={c[0]:.6f} ({c[0]/A_pred-1:+.2%}), last-pair slope {slope_last:.6f} ({slope_last/A_pred-1:+.2%})")
        f0 = lambda t: 2 + (np.pi - t) / np.tan(t / 2)
        shift = 6 * (4 * np.pi / 3) / (np.pi ** 2 * aK) * S(th12) * S(th34) * 0.1872 * (f0(th12) + f0(th34))
        print(f"     intercept B={c[1]:.4f}, C={c[2]:.3f};  F_(h!=2)(chi)={Fh2(chi0):.5f};  remainder R_h2=B-F_(h!=2)={c[1]-Fh2(chi0):.4f}")
        print(f"     of which normalisation by G instead of G_c: alpha_G(f0+f0) x F_big/bcJ = {shift:.4f};  rest {c[1]-Fh2(chi0)-shift:.4f}")
        summary.append((name, chi0, A_pred, c[0], c[1], Fh2(chi0)))
    # separation dependence at the largest beta J
    print("=== separation dependence, w12=w34=beta/4 (non-interleaved part), R - F_(h!=2)(chi) - A_pred bJ")
    for bJ in (80, 320):
        M = Mof(bJ); key = f"bJ{bJ}_M{M}_w25"
        R = F[key + "_R"][1]; ch = F[key + "_chi"][1]
        ic = np.arange(M); sep = np.minimum(ic, M - ic) / M   # distance of (1,2) centre from 0 in units beta
        ok = (ch < 0.95) & (np.abs(ic / M - 0.5) > 0.25 + 1e-9)
        A_pred = pref * S(np.pi / 2) ** 2
        dev = R[ok] - Fh2(ch[ok]) - A_pred * bJ
        print(f"  bJ={bJ}: over {ok.sum()} non-interleaved positions with chi<0.95: R ranges {R[ok].min():.4f}..{R[ok].max():.4f};"
              f" R-F_(h!=2)-A bJ ranges {dev.min():.4f}..{dev.max():.4f}")
    fig, (a, b, c3) = plt.subplots(1, 3, figsize=(ps.width(2), 2.4), layout="constrained")
    cmap = [C["blue"], C["red"], C["green"], "0.3", "C4", "C1"]
    for j, bJ in enumerate(bJs[1:]):
        M = Mof(bJ); key = f"bJ{bJ}_M{M}_w25"
        R = F[key + "_R"][1]; ch = F[key + "_chi"][1]
        ic = np.arange(M); x = ic / M; x = np.where(x > 0.5, x - 1, x)
        o = np.argsort(x); x, R, ch = x[o], R[o], ch[o]
        ok = (np.abs(np.abs(x) - 0.5) > 0.25 + 1e-9) & (ch < 0.98)
        y = np.where(ok, R / bJ, np.nan)
        a.plot(x, y, color=cmap[j], lw=1.0, label=rf"${bJ}$")
    a.axhline(pref * S(np.pi / 2) ** 2, color="k", lw=0.7, ls=(0, (3, 2)))
    a.set_xlabel(r"centre of $(\tau_1,\tau_2)$ $/\beta$"); a.set_ylabel(r"$\mathcal{F}/(G_{12}G_{34}\,\beta J)$")
    a.set_xlim(-0.25, 0.25); a.set_ylim(0.027, 0.042); a.set_title("(a)", loc="left", pad=3)

    mk = ["o", "s", "^", "v"]
    for j, (name, chi0, A_pred, A_fit, B, f2) in enumerate(summary):
        w34, a_idx, _ = configs[j]
        Rv = [F[f"bJ{bJ}_M{Mof(bJ)}_w{w34}_R"][a_idx][0] for bJ in bJs]
        lab = [r"$\frac{\pi}{2},\frac{\pi}{2}$", r"$\frac{\pi}{4},\frac{\pi}{2}$", r"$\frac{\pi}{2},\pi$", r"$\frac{\pi}{4},\pi$"][j]
        b.plot(bJs, Rv, mk[j], color=cmap[j], ms=3.2, mfc="none", mew=0.8, label=lab)
        xx = np.linspace(0, 340, 50)
        b.plot(xx, A_pred * xx + f2, color=cmap[j], lw=0.7, ls=DASH[1])
    b.set_xlabel(r"$\beta J$"); b.set_ylabel(r"$\mathcal{F}/(G_{12}G_{34})$"); b.set_title("(b)", loc="left", pad=3)
    b.set_yscale("log"); b.set_xscale("log"); b.set_xlim(8, 400); b.set_ylim(0.1, 80)

    # profile at the antipodal point vs theta12, theta34 = pi/2
    for j, bJ in enumerate((40, 80, 160, 320)):
        M = Mof(bJ); key = f"bJ{bJ}_M{M}_w25"
        wv = F[key + "_prof_w"]; Rp = F[key + "_prof_R"]
        c3.plot(2 * np.pi * wv / np.pi, Rp / bJ, color=cmap[j + 1], lw=1.0, label=rf"${bJ}$")
    th = np.linspace(0.05, 1.5 * np.pi, 200)
    c3.plot(th / np.pi, pref * S(th) * S(np.pi / 2), color="k", lw=0.7, ls=(0, (3, 2)))
    c3.set_xlabel(r"$\theta_{12}/\pi$"); c3.set_ylabel(r"$\mathcal{F}/(G_{12}G_{34}\,\beta J)$"); c3.set_title("(c)", loc="left", pad=3)
    c3.set_xlim(0, 1.5); c3.set_ylim(0, None)
    c3.legend(title=r"$\beta J$", frameon=False, fontsize=6.5, title_fontsize=6.5, handlelength=1.0, loc="upper left")
    ps.save(fig, FIG + "fig_c_4pt_F")
    plt.close(fig)
    # profile deviation numbers
    print("=== antipodal profile, theta34=pi/2: R/bJ vs prediction at theta12 = pi/4, pi/2, pi, 5pi/4")
    for bJ in (80, 320):
        M = Mof(bJ); key = f"bJ{bJ}_M{M}_w25"
        wv = F[key + "_prof_w"]; Rp = F[key + "_prof_R"]
        for t in (0.25, 0.5, 1.0, 1.25):
            i = np.argmin(np.abs(2 * wv - t))
            print(f"  bJ={bJ} theta12={t}pi: R/bJ={Rp[i]/bJ:.5f}  pred={pref*S(np.pi*t)*S(np.pi/2):.5f}")
