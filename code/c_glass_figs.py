"""Figures for the c_glass chapter (reads ../figures/data_c_glass_*.npz)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import publication_style as ps
from c_glass_analysis import stats, load, SIZES, crossing

ps.apply_style(); C, DASH = ps.C, ps.DASH
COL = {("syk", 4): C["blue"], ("spin", 2): C["red"], ("spin", 3): C["green"], ("spin", 4): C["orange"]}
LAB = {("syk", 4): r"SYK", ("spin", 2): r"$q=2$", ("spin", 3): r"$q=3$", ("spin", 4): r"$q=4$"}
LS = {8: DASH[2], 10: DASH[1], 12: DASH[0]}


def fig_corr():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.9), layout="constrained")
    n = 12
    for (kind, q), col in COL.items():
        d = load(kind, q, n)
        if d is None:
            continue
        ts = d["ts"]; it = int(np.argmin(abs(d["Tsel"] - 0.05)))
        if kind == "syk":
            a.plot(ts[1:], d["C_psi"].mean(0)[it, 1:], color=col, lw=1.0, label=r"SYK")
            a.plot(ts[1:], d["C_bil"].mean(0)[it, 1:], color=col, lw=0.9, ls=DASH[3])
        else:
            a.plot(ts[1:], d["C_sig"].mean(0)[it, 1:], color=col, lw=1.0, label=LAB[(kind, q)])
    a.set_xscale("log"); a.set_xlim(1, 3000); a.set_ylim(-0.05, 0.3)
    a.set_xlabel(r"$t\epsilon$"); a.set_ylabel(r"$C(t)$")
    a.axhline(0, color=C["gray"], lw=0.5)
    a.set_title("(a)", loc="left", pad=3)
    for (kind, q), col in COL.items():
        for n in SIZES:
            d = load(kind, q, n)
            if d is None:
                continue
            key = "psi" if kind == "syk" else "sig"
            b.plot(d["T"], d["qtw_" + key].mean(0)[0], color=col, lw=1.0, ls=LS[n])
            if kind == "syk" and n == 12:
                b.plot(d["T"], d["qtw_bil"].mean(0)[0], color=col, lw=0.9, ls=DASH[3])
    b.set_xscale("log"); b.set_xlabel(r"$T/\epsilon$"); b.set_ylabel(r"$q(t_w=30/\epsilon)$")
    b.set_title("(b)", loc="left", pad=3)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=4, frameon=False, fontsize=7, handlelength=1.6)
    ps.save(fig, "../figures/fig_c_glass_corr")


def fig_qa():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for (kind, q), col in COL.items():
        st = stats(kind, q, 12)
        if st is None:
            continue
        T = st["T"]
        a.plot(T, T * st["cert"], color=col, lw=1.0, label=LAB[(kind, q)])
    a.axhline(0, color=C["gray"], lw=0.5)
    a.set_xscale("log"); a.set_xlim(0.01, 1.0); a.set_ylim(-0.6, 0.15)
    a.set_xlabel(r"$T/\epsilon$"); a.set_ylabel(r"$(f-f_{\rm b})/\epsilon$")
    a.set_title("(a)", loc="left", pad=3)
    a.legend(frameon=False, fontsize=7, handlelength=1.2, title=r"$n=12$", title_fontsize=7)
    for (kind, q), col in COL.items():
        ns, Tx, Ts = [], [], []
        for n in SIZES:
            st = stats(kind, q, n)
            if st is None:
                continue
            ns.append(n); Ts.append(st["v"] / (2 * abs(st["e0"])))
            c, T = st["cert"], st["T"]
            # cert is positive at low T; find the highest T where it changes sign
            Tx.append(crossing(T, c))
        b.plot(ns, Tx, "o", color=col, ms=3.5, mfc="none", mew=0.8)
        b.plot(ns, Ts, color=col, lw=1.0, ls=DASH[1], label=LAB[(kind, q)])
    b.set_yscale("log"); b.set_xlabel(r"$n$"); b.set_ylabel(r"$T/\epsilon$")
    b.set_xticks(SIZES)
    b.set_title("(b)", loc="left", pad=3)
    b.legend(frameon=False, fontsize=7, handlelength=1.6, ncol=2)
    ps.save(fig, "../figures/fig_c_glass_qa")


def fig_crit():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for n in SIZES:
        d = load("spin", 2, n)
        if d is not None:
            lam = 2 * n / (3 * (n - 1)) * d["chi_sig"].mean(0) ** 2
            a.plot(d["T"], lam, color=COL[("spin", 2)], lw=1.0, ls=LS[n], label=(r"$q=2$, $n=%d$" % n))
        d = load("syk", 4, n) if n != 10 else None   # N=20: Kramers Curie term, discussed in the text
        if d is not None:
            N = 2 * n; JN = float(d["J_N"])
            lam = JN ** 2 * (d["chi_bil"].mean(0) / 4) ** 2 / N
            a.plot(d["T"], lam, color=COL[("syk", 4)], lw=1.0, ls=LS[n], label=(r"SYK, $N=%d$" % N))
    a.axhline(1, color=C["gray"], lw=0.6)
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1e-2, 1e2)
    a.set_xlabel(r"$T/\epsilon$"); a.set_ylabel(r"$\lambda$")
    a.set_title("(a)", loc="left", pad=3)
    a.legend(frameon=False, fontsize=6, handlelength=1.6, ncol=1, loc="upper right", borderaxespad=0.2)
    L = np.load("../figures/data_c_glass_largeN.npz")
    Tj = 1 / L["bJ"]
    cols = [C["red"], C["orange"], C["green"], C["blue"]]
    for M, col in zip((2, 4, 8, 16), cols):
        b.plot(Tj, L["chi"] ** 2 / M, color=col, lw=1.0, label=r"$M=%d$" % M)
        i = list(L["Ms"]).index(M)
        b.plot([L["Tg_num"][i]], [1.0], "o", color=col, ms=3.5, mfc="none", mew=0.8)
    for N, ls in ((24, DASH[1]), (100, DASH[2])):
        # SYK: same chi divided by N; it stops growing at beta J ~ 2.4 N (ED, Sec. numerics), then flat
        bs = 2.4 * N
        m = L["bJ"] <= bs
        cs = np.interp(np.log(bs), np.log(L["bJ"]), L["chi"])
        b.plot(np.r_[Tj[m], 1 / bs, 1e-4], np.r_[L["chi"][m], cs, cs] ** 2 / N, color=C["gray"], lw=0.9, ls=ls, label=r"SYK $N=%d$" % N)
    b.axhline(1, color=C["gray"], lw=0.6)
    b.set_xscale("log"); b.set_yscale("log"); b.set_ylim(1e-8, 30); b.set_xlim(1e-4, 1)
    b.set_xlabel(r"$T/J$"); b.set_ylabel(r"$J^2\chi^2/\mathcal{M}$")
    b.set_title("(b)", loc="left", pad=3)
    b.legend(frameon=False, fontsize=6.5, handlelength=1.6, loc="lower left")
    ps.save(fig, "../figures/fig_c_glass_crit")


if __name__ == "__main__":
    fig_corr(); fig_qa(); fig_crit()
