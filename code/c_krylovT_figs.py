"""Figures of the chapter 'Operator growth at finite temperature' (data from c_krylovT_q4.py, c_krylovT_K.py, c_krylovT_ed.py)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import publication_style as ps
from scipy.optimize import brentq

if __name__ == "__main__":
    ps.apply_style(); C, DASH = ps.C, ps.DASH
    d = np.load("../figures/data_c_krylovT_q4.npz"); dK = np.load("../figures/data_c_krylovT_K.npz"); dE = np.load("../figures/data_c_krylovT_ed.npz")
    def small(leg):
        leg._publication_fontsize = 7
        return leg
    cols = [C["black"], C["blue"], C["green"], C["orange"], C["red"], C["purple"]]

    # --- Fig. 1: Lanczos coefficients ---------------------------------------------------------
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for c, beta in zip(cols, [0.0, 2.0, 5.0, 10.0, 20.0, 50.0]):
        k = f"{beta}"; bn = d["b_" + k][:30]; n = np.arange(1, len(bn) + 1); al = d["par_" + k][8]
        a.plot(n, bn, "o", color=c, ms=2.6, mfc="none", mew=0.7, label=rf"${beta:g}$")
        a.plot([0, 31], [0, 31 * al], color=c, lw=0.6)
    a.set_xlim(0, 31); a.set_ylim(0, 14); a.set_xlabel(r"$n$"); a.set_ylabel(r"$b_n/J$"); a.set_title("(a)", loc="left", pad=3)
    small(a.legend(title=r"$\beta J$", frameon=False, fontsize=7, title_fontsize=7, handlelength=0.8, loc="upper left", ncol=2,
                   labelspacing=0.1, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.2))
    n = np.arange(1, 41); conf = np.sqrt((n + 1) * (n + 0.5)) - np.sqrt(n * (n - 0.5))
    b.plot(n, conf, color=C["gray"], lw=0.8, ls=DASH[2], label=r"conformal")
    for c, beta in zip(cols[2:], [5.0, 10.0, 20.0, 50.0]):
        k = f"{beta}"; bn = d["b_" + k][:41]; al = d["par_" + k][8]; s = np.diff(bn) * beta / np.pi
        b.plot(np.arange(1, len(s) + 1), s, "-o", color=c, ms=2.2, lw=0.6, mfc="none", mew=0.6)
        b.axhline(al * beta / np.pi, color=c, lw=0.5, ls=DASH[1])
        b.text(39, al * beta / np.pi + 0.008, rf"${beta:g}$", fontsize=7, color=c, ha="right", va="bottom")
    b.axhline(1.0, color=C["black"], lw=0.6)
    b.set_xlim(0, 40); b.set_ylim(0.4, 1.1); b.set_xlabel(r"$n$"); b.set_ylabel(r"$(b_{n+1}-b_n)/\pi T$"); b.set_title("(b)", loc="left", pad=3)
    ps.save(fig, "../figures/fig_c_krylovT_bn")

    # --- Fig. 2: alpha(T) against the Lyapunov exponent -------------------------------------------
    betas = [x for x in d["betas"] if x > 0]
    al = np.array([d[f"par_{x}"][8] for x in betas]); lam = np.array([d[f"lam_{x}"][2] for x in betas]); betas = np.array(betas)
    old = np.load("../figures/data_lyapunov_q4_broadened.npy")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    bj = np.logspace(np.log10(0.4), np.log10(130), 200)
    v = np.array([brentq(lambda v: np.pi * v / np.cos(np.pi * v / 2) - x / np.sqrt(2), 0, 1 - 1e-12) for x in bj])
    a.plot(bj, v, color=C["gray"], lw=0.9, ls=DASH[1], label=r"large $q$: $v$")
    a.plot(betas, al * betas / np.pi, "-", color=C["blue"], lw=1.0, label=r"$2\alpha/2\pi T$")
    a.plot(betas, lam * betas / (2 * np.pi), "o", color=C["red"], ms=3.5, mfc="none", mew=0.8, label=r"$\lambda_L/2\pi T$")
    a.plot(1 / old[:, 0], old[:, 1] / (2 * np.pi * old[:, 0]), "x", color=C["green"], ms=3.0, mew=0.7, label=r"$\lambda_L$ (broadened)")
    a.axhline(1.0, color=C["black"], lw=0.6)
    a.set_xscale("log"); a.set_xlim(0.4, 130); a.set_ylim(0, 1.08); a.set_xlabel(r"$\beta J$"); a.set_ylabel(r"rate$/2\pi T$"); a.set_title("(a)", loc="left", pad=3)
    b0 = np.concatenate([[0.25], betas]); r0 = np.concatenate([[d["lam_0.0"][2] / (2 * d["par_0.0"][8])], lam / (2 * al)])
    b.plot(b0[1:], 100 * (1 - r0[1:]), "-o", color=C["red"], ms=3.5, lw=0.8, mfc="none", mew=0.8)
    b.axhline(100 * (1 - r0[0]), color=C["gray"], lw=0.8, ls=DASH[1])
    b.text(0.5, 100 * (1 - r0[0]) + 0.02, r"$\beta=0$", color=C["gray"])
    b.set_xscale("log"); b.set_xlim(0.4, 130); b.set_ylim(0, 0.9); b.set_xlabel(r"$\beta J$"); b.set_ylabel(r"$1-\lambda_L/2\alpha$ (\%)"); b.set_title("(b)", loc="left", pad=3)
    ps.save(fig, "../figures/fig_c_krylovT_alpha")

    # --- Fig. 3: Krylov complexity and finite N ---------------------------------------------------
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for c, beta in zip([cols[0], cols[1], cols[3], cols[5]], [0.0, 2.0, 10.0, 50.0]):
        k = f"{beta}"; a.plot(dK["s_" + k][1:], dK["K_" + k][1:], color=c, lw=1.0, label=rf"${beta:g}$")
    s = np.linspace(0, 7, 100); a.plot(s, 0.25 * np.exp(s), color=C["gray"], lw=0.8, ls=DASH[1])
    a.set_yscale("log"); a.set_xlim(0, 7); a.set_ylim(1e-2, 6e2); a.set_xlabel(r"$2\alpha t$"); a.set_ylabel(r"$K(t)$"); a.set_title("(a)", loc="left", pad=3)
    small(a.legend(title=r"$\beta J$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="lower right", labelspacing=0.1, borderaxespad=0.2))
    mk = {16: "s", 20: "^", 24: "D"}
    for c, beta in zip([C["blue"], C["red"]], [5.0, 20.0]):
        bn = d[f"b_{beta}"][:14]; b.plot(np.arange(1, 15), bn, "-", color=c, lw=1.0, label=(r"$\infty$" if beta == 5.0 else None))
        for N in [16, 20, 24]:
            e = dE[f"b_{N}_{beta}"][:14]
            b.plot(np.arange(1, 15), e, mk[N], color=c, ms=3.0, mfc="none", mew=0.7, label=(rf"${N}$" if beta == 5.0 else None))
    b.set_xlim(0, 14.5); b.set_ylim(0, 2.6); b.set_xlabel(r"$n$"); b.set_ylabel(r"$b_n/J$"); b.set_title("(b)", loc="left", pad=3)
    small(b.legend(title=r"$N$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="upper left", labelspacing=0.1, borderaxespad=0.2))
    b.text(8.3, 2.25, r"$5$", color=C["blue"]); b.text(12.3, 1.75, r"$20$", color=C["red"])
    ps.save(fig, "../figures/fig_c_krylovT_K")
