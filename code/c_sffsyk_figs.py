"""Figures for the chapter c_sffsyk.  usage: python c_sffsyk_figs.py"""
import os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import publication_style as ps
from c_sffsyk_lib import K_rmt, rmt_class, logbin
from c_sffsyk_analysis import load, density, kpred, first_time_within

ps.apply_style(); C, DASH = ps.C, ps.DASH
NS = [N for N in (16, 18, 20, 22, 24, 26, 28, 30, 32, 34) if os.path.exists(f"../figures/data_c_sffsyk_sff_N{N}.npz")]
COL = dict(zip((16, 18, 20, 22, 24, 26, 28, 30, 32, 34),
               [C["blue"], C["sky"], C["green"], C["gray"], C["orange"], C["black"], C["red"], C["purple"], "#8c564b", C["black"]]))
SUB = [N for N in (16, 20, 24, 28, 32) if N in NS]          # subset shown as curves


def fig_overview():
    fig, axs = plt.subplots(2, 2, figsize=(ps.width(2), 3.6), layout="constrained")
    a, b, c, e = axs.ravel()
    for N in SUB:
        d = load(N); D = d["D"]; cls, dfac = rmt_class(N)
        tg = d["tg"]
        tb, gb = logbin(tg, d["Z0sq"] / D ** 2, nb=260)
        a.loglog(tb, gb, color=COL[N], lw=0.8, label=f"${N}$")
        a.axhline(dfac / D, color=COL[N], lw=0.5, ls=":")
        gbeta = d["Zbsq"] / d["Zb_beta"] ** 2
        tb, gb = logbin(tg, gbeta, nb=260)
        b.loglog(tb, gb, color=COL[N], lw=0.8)
        b.axhline(dfac * d["Zb_2beta"] / d["Zb_beta"] ** 2, color=COL[N], lw=0.5, ls=":")
    a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$g(0,t)$"); a.set_title(r"(a) $\beta=0$", loc="left", pad=3)
    hs, ls_ = a.get_legend_handles_labels()
    b.legend(hs, ls_, title=r"$N$", frameon=False, handlelength=1.0, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    b.set_xlabel(r"$Jt$"); b.set_ylabel(r"$g(\beta,t)$"); b.set_title(r"(b) $\beta J=5$", loc="left", pad=3)
    # (c) connected SFF / plateau versus t / t_H with the random-matrix prediction, three classes
    for N in [n for n in (24, 26, 28) if n in NS]:
        d = load(N); D = d["D"]; cls, dfac = rmt_class(N)
        Ec, rho = density(d, 0); tH = 2 * np.pi * rho.max(); tg = d["tg"]
        conn = d["ZF0sq"] - np.abs(d["ZF0"]) ** 2
        Kp = kpred(tg, Ec, rho, cls, np.ones_like(Ec), dfac)
        tb, cb = logbin(tg, conn / (dfac * D), nb=150)
        sel = tb > 0.02 * tH
        c.plot(tb[sel] / tH, cb[sel], "o", color=COL[N], ms=2.2, mfc="none", mew=0.6, label=f"${N}$ ({cls})")
        c.plot(tg / tH, Kp / (dfac * D), color=COL[N], lw=0.8)
    c.set_xscale("log"); c.set_xlim(0.02, 5)
    c.set_xlabel(r"$t/2\pi\rho_{\max}$"); c.set_ylabel(r"$\langle|Z|^2\rangle_c/dD$")
    c.set_title("(c)", loc="left", pad=3)
    ps.inset_legend(c, ncol=1, data_top=1.05)
    # (d) time scales versus N
    Ns, td, t9, tH_, t9p, tdb, t9b = [], [], [], [], [], [], []
    for N in NS:
        d = load(N); D = d["D"]; cls, dfac = rmt_class(N); tg = d["tg"]
        Ec, rho = density(d, 0); tH = 2 * np.pi * rho.max()
        tb, gb = logbin(tg, d["Z0sq"] / D ** 2, nb=200); i = np.argmin(gb[tb > 1]) + np.sum(tb <= 1)
        conn = d["ZF0sq"] - np.abs(d["ZF0"]) ** 2
        tcb, ccb = logbin(tg, conn / (dfac * D), nb=300)
        disc = np.abs(d["Z0"]) ** 2; cn = d["Z0sq"] - disc
        tbx, dbx = logbin(tg, disc, nb=400); _, cbx = logbin(tg, cn, nb=400)
        ix = np.where((dbx > cbx) & (tbx > 1))[0]
        Ns.append(N); td.append(tbx[ix[-1]]); tH_.append(tH)
        j = np.where(ccb >= 0.9)[0]; t9.append(tcb[j[0]] if len(j) else np.nan)
        gbeta = d["Zbsq"] / d["Zb_beta"] ** 2
        tb2, gb2 = logbin(tg, gbeta, nb=200); i2 = np.argmin(gb2[tb2 > 0.5]) + np.sum(tb2 <= 0.5); tdb.append(tb2[i2])
    Ns = np.array(Ns)
    e.semilogy(Ns, tH_, "-", color=C["black"], lw=0.8, label=r"$2\pi\rho_{\max}$")
    e.semilogy(Ns, t9, "s", color=C["black"], ms=3.5, mfc="none", mew=0.8, label=r"$t_{0.9}$ ($\beta=0$)")
    e.semilogy(Ns, td, "o", color=C["blue"], ms=3.5, mfc="none", mew=0.8, label=r"$t_\times$ ($\beta=0$)")
    e.semilogy(Ns, tdb, "^", color=C["red"], ms=3.5, mfc="none", mew=0.8, label=r"$t_{\rm dip}$ ($\beta J=5$)")
    p = np.polyfit(Ns, np.log(td), 1)
    e.semilogy(Ns, np.exp(np.polyval(p, Ns)), color=C["blue"], lw=0.6, ls="--")
    e.set_xlabel(r"$N$"); e.set_ylabel(r"$Jt$"); e.set_title("(d)", loc="left", pad=3)
    e.legend(frameon=False, handlelength=1.2, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ps.save(fig, "../figures/fig_c_sffsyk_overview")


def fig_thouless():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    Nref = 24 if 24 in NS else NS[-1]
    d = load(Nref); cls, dfac = rmt_class(Nref); tw = d["tw"]; iw = 0; w = d["ws"][iw]
    names = ["raw", "fixed $s$", "fixed $m_{1\\ldots4}$"]
    cols = [C["red"], C["blue"], C["green"]]
    for v in range(3):
        Ecv, rhov = density(d, v)
        Kw = kpred(tw, Ecv, rhov, cls, np.exp(-Ecv ** 2 / w ** 2), 1, wwin=w)
        cw = d["Ysq"][v, iw] - np.abs(d["Y"][v, iw]) ** 2
        tb, rb = logbin(tw, cw / Kw, nb=60)
        a.semilogx(tb, rb, "o-", color=cols[v], ms=2.0, lw=0.6, mfc="none", mew=0.6, label=names[v])
        if v == 1:
            dY = d["YF_Efp"][iw] - 1j * tw * d["YF_Ef"][iw]
            pr = np.var(d["s"]) * np.abs(dY) ** 2
            a.semilogx(tw, 1 + pr / Kw, color=C["red"], lw=0.8, ls=DASH[1], label="fixed + scale")
    a.axhspan(0.9, 1.1, color="0.9", lw=0)
    a.axhline(1, color="k", lw=0.5)
    a.set_ylim(0.0, 3.0); a.set_xlim(1, 200)
    a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$\langle|Y|^2\rangle_c/\mathrm{RMT}$")
    a.set_title(f"(a) $N={Nref}$, $w=\\sigma/2$", loc="left", pad=3)
    lg = a.legend(frameon=False, handlelength=1.2, loc="upper right", borderaxespad=0.2, labelspacing=0.1,
                  handletextpad=0.3, fontsize=ps.INSET_LEGEND_FONT)
    lg._publication_fontsize = ps.INSET_LEGEND_FONT
    # (b) t_Th versus N
    res = {k: [] for k in ("raw", "fix", "m4", "pred")}
    for N in NS:
        dd = load(N); cls, dfac = rmt_class(N); R = dd["R"]; tw = dd["tw"]; w = dd["ws"][0]
        for v, k in enumerate(("raw", "fix", "m4")):
            Ecv, rhov = density(dd, v)
            Kw = kpred(tw, Ecv, rhov, cls, np.exp(-Ecv ** 2 / w ** 2), 1, wwin=w)
            cw = dd["Ysq"][v, 0] - np.abs(dd["Y"][v, 0]) ** 2
            tb, rb = logbin(tw, cw / Kw, nb=80)
            edges = np.logspace(np.log10(tw[0]), np.log10(tw[-1]), 81)
            nind = np.maximum(1.0, np.diff(edges)[:len(tb)] * w / np.pi)
            res[k].append(first_time_within(tb, rb, rb / np.sqrt(R * nind), 0.1, 0.2 * 2 * np.pi * rhov.max(),
                                                tlo=2 / dd["sigma"]))
        Ec1, rho1 = density(dd, 1)
        Kw1 = kpred(tw, Ec1, rho1, cls, np.exp(-Ec1 ** 2 / w ** 2), 1, wwin=w)
        dY = dd["YF_Efp"][0] - 1j * tw * dd["YF_Ef"][0]
        pr = np.var(dd["s"]) * np.abs(dY) ** 2
        bigm = pr > 0.1 * Kw1
        i0 = np.argmax(tw > 0.5 / w); run = np.where(~bigm[i0:])[0]
        res["pred"].append(tw[i0 + run[0] - 1] if (len(run) and run[0] > 0) else np.nan)
    for k, mk, col, lab in (("raw", "o", C["red"], "raw"), ("fix", "s", C["blue"], r"fixed $\mathrm{Tr}\,H^2$"),
                            ("m4", "^", C["green"], r"fixed $m_{1\ldots4}$")):
        x = np.array(NS, float) + {"raw": -0.25, "fix": 0.0, "m4": 0.25}[k]; y = np.array(res[k])
        up = y > 0
        b.plot(x[up], y[up], mk, color=col, ms=3.5, mfc="none", mew=0.8, label=lab)
        b.plot(x[~up], -y[~up], "v", color=col, ms=3.0, mew=0.8, mfc=col)        # upper bounds: t_Th <= 2/sigma
    from c_sffsyk_analysis import tth_gauss
    from math import comb
    Nc = np.arange(16, 35)
    gm = [tth_gauss(2 ** (n // 2 - 1) // (2 if n % 8 == 4 else 1), comb(n, 4), np.sqrt(comb(n, 4) * 6 / n ** 3 / 16),
                    0.5 * np.sqrt(comb(n, 4) * 6 / n ** 3 / 16), {0: 1, 2: 2, 4: 4, 6: 2}[n % 8]) for n in Nc[::2]]
    b.plot(Nc[::2], gm, color=C["gray"], lw=0.8, ls=DASH[1], label="Gaussian model")
    b.plot(NS, res["pred"], "-", color=C["red"], lw=0.8, label="scale mode (data)")
    b.set_xlabel(r"$N$"); b.set_ylabel(r"$Jt_{\rm Th}$"); b.set_ylim(0, None)
    b.set_title("(b)", loc="left", pad=3)
    b.legend(frameon=False, handlelength=1.2, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ps.save(fig, "../figures/fig_c_sffsyk_thouless")
    return res


def fig_ramp():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    RS = [N for N in (16, 18, 20, 24, 26, 28, 30) if N in NS]
    for N in RS:
        d = load(N); D = d["D"]; cls, dfac = rmt_class(N); tg = d["tg"]
        Ec, rho = density(d, 0); tH = 2 * np.pi * rho.max()
        dEm = d["dE"].mean()
        if str(d.get("full_mode", "both")) == "none":
            continue
        connfull = d["Zfull0sq"] - np.abs(d["Zfull0"]) ** 2
        tb, rb = logbin(tg, connfull / (4 * tg * dEm / (2 * np.pi)), nb=150)
        sel = (tb > 5) & (tb < 2 * tH)
        a.semilogx(tb[sel] / tH, rb[sel], color=COL[N], lw=0.8, label=f"${N}$ ({cls})")
    a.axhline(1, color="k", lw=0.5, ls=DASH[1])
    a.set_xlim(3e-3, 2); a.set_ylim(0, 2.0)
    a.set_xlabel(r"$t/2\pi\rho_{\max}$"); a.set_ylabel(r"$\langle|Z|^2\rangle_c^{\rm full}\,/\,(4t\Delta E/2\pi)$")
    a.set_title(r"(a) full space, $\beta=0$", loc="left", pad=3)
    for N in RS:
        d = load(N); D = d["D"]; cls, dfac = rmt_class(N); tg = d["tg"]
        Ec, rho = density(d, 0); b1 = float(d["beta1"])
        connb = d["Zbsq"] - np.abs(d["Zb"]) ** 2
        Kpb = kpred(tg, Ec, rho, cls, np.exp(-2 * b1 * Ec), dfac)
        tb, rb = logbin(tg, connb / Kpb, nb=150)
        sel = (tb > 20) & (tb < 3 * 2 * np.pi * rho.max())
        b.semilogx(tb[sel], rb[sel], color=COL[N], lw=0.8, label=f"${N}$ ({cls})")
    b.axhline(1, color="k", lw=0.5, ls=DASH[1])
    b.set_ylim(0, 2.0); b.set_xlabel(r"$Jt$"); b.set_ylabel(r"$\langle|Z(\beta+it)|^2\rangle_c/\mathrm{RMT}$")
    b.set_title(r"(b) one block, $\beta J=5$", loc="left", pad=3)
    b.legend(title=r"$N$", frameon=False, handlelength=1.0, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ps.save(fig, "../figures/fig_c_sffsyk_ramp")


def fig_single():
    if not os.path.exists("../figures/data_c_sffsyk_single.npz"):
        return
    s = np.load("../figures/data_c_sffsyk_single.npz")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(ps.width(2), 2.3), layout="constrained")
    Nn = 34 if "A_N34" in s else 30
    key = f"A_N{Nn}"
    tl = s["tl"]; A = s[key]; sm = s[f"Asm_N{Nn}"]; D = s[f"D_N{Nn}"]; dE = s[f"dE_N{Nn}"]
    a.loglog(tl, A, color="0.7", lw=0.3, rasterized=True)
    a.loglog(tl, sm, color=C["black"], lw=0.8)
    a.loglog(tl, tl * dE / (2 * np.pi), color=C["red"], lw=0.8, ls=DASH[1])
    a.axhline(D, color=C["blue"], lw=0.6, ls=":")
    a.set_ylim(1e1, 1e9); a.set_xlim(1e-1, tl.max())
    a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$|Z(it)|^2$"); a.set_title(f"(a) one sample, $N={Nn}$", loc="left", pad=3)
    # (b) <|Z|^4>/<|Z|^2>^2 for N=22 from the sff accumulators + Gaussian formula
    Nb = 26 if 26 in NS else 22
    if Nb in NS:
        d = load(Nb); tg = d["tg"]
        zb_ = np.abs(d["Z0"]) ** 2; conn = d["Z0sq"] - zb_
        q4 = d["Z0q"] / d["Z0sq"] ** 2
        gauss = (zb_ ** 2 + 4 * zb_ * conn + 2 * conn ** 2) / d["Z0sq"] ** 2
        tb, qb = logbin(tg, q4, nb=120); _, gb = logbin(tg, gauss, nb=120)
        b.semilogx(tb, qb, "o", color=C["blue"], ms=2.0, mfc="none", mew=0.6)
        b.semilogx(tb, gb, color=C["red"], lw=0.8)
        b.set_ylim(0.9, 2.2)
        b.set_xlabel(r"$Jt$"); b.set_ylabel(r"$\langle|Z|^4\rangle/\langle|Z|^2\rangle^2$")
        b.set_title(f"(b) $N={Nb}$", loc="left", pad=3)
    Tws = s["Tws"]; v = s["var_tw"]; tc = float(s["tau_c"])
    c.loglog(Tws, v, "o", color=C["blue"], ms=3.0, mfc="none", mew=0.8)
    tt = np.logspace(np.log10(3), np.log10(Tws.max()), 50)
    c.loglog(tt, tc / tt, color=C["red"], lw=0.8, ls=DASH[1])
    if "var_w" in s:
        c.loglog(Tws, s["var_w"], color=C["red"], lw=0.8)
    c.set_xlabel(r"$JT_w$"); c.set_ylabel(r"var of time average"); c.set_title(r"(c) $N=22$", loc="left", pad=3)
    ps.save(fig, "../figures/fig_c_sffsyk_single")


if __name__ == "__main__":
    fig_overview()
    r = fig_thouless()
    print("t_Th (w = sigma/2):", {k: np.round(v, 2) for k, v in r.items()}, "N =", NS)
    fig_ramp()
    try:
        fig_single()
    except KeyError as err:
        print("fig_single skipped:", err)
