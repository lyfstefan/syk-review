"""Make all figures of the SYK review with the user's publication style.

Run from syk_claude/code:  python make_figures.py
Needs: data_thermo_q4.npz, data_ed_entropy.npz, data_ed_sff.npz, data_ed_ratio.npz
(produced by thermo_largeN.py and run_ed.py).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import gamma, loggamma
from scipy.integrate import quad
from scipy.optimize import brentq

import publication_style as ps
from sd_solver import SYKSolver, conformal_G

ps.apply_style()
C, DASH = ps.C, ps.DASH
FIG = "../figures/"


def panel_label(ax, s):
    ax.set_title(s, loc="left", pad=3)


# ---------------------------------------------------------------- Fig. 1
def fig_sd():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for bJ, col in [(10.0, C["blue"]), (50.0, C["red"])]:
        s = SYKSolver(bJ, M=2**15); s.solve()
        x = s.tau / bJ
        a.plot(x, -s.Gtau, color=col, label=rf"${int(bJ)}$")
        a.plot(x, -conformal_G(s.tau, bJ), color=col, ls=DASH[1], lw=1.0)
    a.set_xlim(0, 1); a.set_ylim(0, 0.55)
    a.set_xlabel(r"$\tau/\beta$"); a.set_ylabel(r"$-G(\tau)$")
    a.set_ylim(0, 0.62)
    a.legend(title=r"$\beta J$", loc="upper center", frameon=False, ncol=2,
             handlelength=1.2, columnspacing=0.8, fontsize=7, title_fontsize=7)
    panel_label(a, "(a)")

    x = np.linspace(-12, 12, 801)
    for q, col in [(4, C["blue"]), (6, C["green"])]:
        D = 1 / q
        bq = ((0.5 - D) * np.tan(np.pi * D) / np.pi) ** D  # J = 1
        pref = bq * gamma(1 - 2 * D) * np.sin(2 * np.pi * D) / np.pi**2
        A = pref * (2 * np.pi) ** (2 * D - 1) * np.cosh(x / 2) * np.abs(
            np.exp(loggamma(D + 1j * x / (2 * np.pi)))) ** 2
        b.plot(x, A, color=col, label=rf"$q={q}$")
        A0 = (bq / np.pi) * gamma(1 - 2 * D) * np.sin(2 * np.pi * D) * np.abs(x) ** (2 * D - 1)
        b.plot(x, A0, color=col, ls=DASH[2], lw=0.9)
    b.set_xlim(-12, 12); b.set_ylim(0, 0.8)
    b.set_xlabel(r"$\omega/T$"); b.set_ylabel(r"$J^{2\Delta}T^{1-2\Delta}A(\omega)$")
    b.legend(loc="center right", frameon=False, handlelength=1.2, fontsize=7,
             bbox_to_anchor=(1.0, 0.62))
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_sd")


# ---------------------------------------------------------------- Fig. 2
def s0_of(D):
    return quad(lambda s: np.pi * s / np.tan(np.pi * s) if s > 0 else 1.0, 0, 0.5 - D)[0]


def fig_thermo():
    d = np.load(FIG + "data_thermo_q4.npz")
    e = np.load(FIG + "data_ed_entropy.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    T = 1 / d["beta"]; m = T <= 1.0
    a.plot(T[m], d["S"][m], color=C["black"], zorder=4)
    a.text(0.46, 0.285, r"$N=\infty$", fontsize=7, ha="center", va="top")
    s0 = s0_of(0.25)
    Tl = np.linspace(0, 0.15, 50)
    a.plot(Tl, s0 + 0.396 * Tl, color=C["gray"], ls=DASH[1], lw=1.0)
    a.axhline(s0, color=C["gray"], lw=0.7, ls=DASH[2])
    a.axhline(0.5 * np.log(2), color=C["gray"], lw=0.7, ls=DASH[2])
    marks = ["o", "s", "^", "D"]
    cols = [C["sky"], C["green"], C["orange"], C["red"]]
    for (N, mk, col) in zip([16, 20, 24, 28], marks, cols):
        Te = e["T"]; S = e[f"S{N}"]
        targets = np.concatenate([np.geomspace(0.005, 0.05, 6), np.linspace(0.08, 0.58, 8)])
        idx = np.unique([np.argmin(np.abs(Te - x)) for x in targets])
        a.plot(Te[idx], S[idx], mk, ms=2.8, mfc="none", mec=col, mew=0.8, label=rf"${N}$",
               zorder=ps.OBSERVATION_ZORDER)
    a.set_xlim(0, 0.6); a.set_ylim(0, 0.38)
    a.set_xlabel(r"$T/J$"); a.set_ylabel(r"$S/N$")
    a.legend(loc="lower right", frameon=False, ncol=2, handlelength=0.8, fontsize=7,
             labelspacing=0.1, borderaxespad=0.2, columnspacing=0.4, handletextpad=0.3,
             title=r"$N$", title_fontsize=7)
    panel_label(a, "(a)")

    Ds = np.linspace(0, 0.5, 200)
    b.plot(Ds, [s0_of(D) for D in Ds], color=C["blue"])
    for q in [2, 4, 6, 8, 10]:
        b.plot(1 / q, s0_of(1 / q), "o", ms=3.0, color=C["red"])
    for q, off in [(2, (-22, 4)), (4, (4, 3)), (6, (4, 3))]:
        b.annotate(rf"$q={q}$", (1 / q, s0_of(1 / q)), textcoords="offset points",
                   xytext=off, fontsize=7)

    b.set_xlim(0, 0.52); b.set_ylim(0, 0.38)
    b.set_xlabel(r"$\Delta=1/q$"); b.set_ylabel(r"$s_0$")
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_thermo")


# ---------------------------------------------------------------- Fig. 3
def kc(h, q):
    D = 1 / q
    return -(q - 1) * gamma(1.5 - D) * gamma(1 - D) / (gamma(0.5 + D) * gamma(D)) * \
        gamma(D + h / 2) * gamma(0.5 + D - h / 2) / (gamma(1.5 - D - h / 2) * gamma(1 - D + h / 2))


def fig_chaos():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    q = 4
    h = np.linspace(-1.5, 10.5, 6000)
    k = kc(h, q)
    k[np.abs(k) > 8] = np.nan
    a.plot(h, k, color=C["blue"])
    a.axhline(1, color=C["gray"], lw=0.8, ls=DASH[1])
    roots = [2.0, 3.7735, 5.6795, 7.632, 9.604]
    a.plot(roots, [1] * len(roots), "o", ms=3.2, mfc="white", mec=C["red"], mew=0.9)
    a.set_xlim(-1.5, 10.5); a.set_ylim(-3, 3)
    a.set_xlabel(r"$h$"); a.set_ylabel(r"$k_c(h)$")
    panel_label(a, "(a)")

    v = np.linspace(1e-3, 0.9995, 2000)
    bJ = np.pi * v / np.cos(np.pi * v / 2)
    b.plot(bJ, v, color=C["blue"], label="large $q$")
    x = np.linspace(4, 200, 400)
    b.plot(x, 1 - 2 / x, color=C["red"], ls=DASH[1], lw=1.0, label=r"$1-2/\beta\mathcal{J}$")
    try:
        L = np.load(FIG + "data_lyapunov_q4.npy")
        bJcal = (1 / L[:, 0]) / np.sqrt(2)
        b.plot(bJcal, L[:, 1] / (2 * np.pi * L[:, 0]), "o", ms=3.2, mfc="white", mec=C["green"], mew=0.9,
               label=r"$q=4$ (numerics)", zorder=ps.OBSERVATION_ZORDER + 2)
    except FileNotFoundError:
        pass
    b.set_xscale("log"); b.set_xlim(0.1, 200); b.set_ylim(0, 1.05)
    b.set_xlabel(r"$\beta\mathcal{J}$"); b.set_ylabel(r"$\lambda_L\beta/2\pi$")
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_chaos")


# ---------------------------------------------------------------- Fig. 4
def surmise(r, beta):
    Z = {1: 8 / 27, 2: 4 * np.pi / (81 * np.sqrt(3)), 4: 4 * np.pi / (729 * np.sqrt(3))}[beta]
    return 2 * (r + r**2) ** beta / (1 + r + r**2) ** (1 + 1.5 * beta) / Z


def fig_finiteN():
    s = np.load(FIG + "data_ed_sff.npz")
    r = np.load(FIG + "data_ed_ratio.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    t, g, D = s["t"], s["g"], int(s["D"])
    a.loglog(t, g, color=C["blue"], lw=0.9)
    a.axhline(1 / D, color=C["gray"], lw=0.8, ls=DASH[2])
    t0 = 300.0; g0 = np.interp(np.log(t0), np.log(t), np.log(g)); g0 = np.exp(g0)
    tt = np.geomspace(60, 1500, 20)
    a.loglog(tt, 0.6 * g0 * tt / t0, color=C["red"], ls=DASH[1], lw=1.0)
    a.set_xlim(0.1, 1e5); a.set_ylim(1e-6, 1.5)
    a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$g(t)$")
    panel_label(a, "(a)")

    bins = np.linspace(0, 1, 26)
    rr = np.linspace(0, 1, 300)
    for N, beta, col in [(24, 1, C["blue"]), (22, 2, C["green"]), (20, 4, C["red"])]:
        hist, edges = np.histogram(r[f"r{N}"], bins=bins, density=True)
        cen = 0.5 * (edges[1:] + edges[:-1])
        b.plot(cen, hist, "o", ms=2.6, mfc="none", mec=col, mew=0.8,
               zorder=ps.OBSERVATION_ZORDER)
        lab = {1: "GOE", 2: "GUE", 4: "GSE"}[beta]
        b.plot(rr, surmise(rr, beta), color=col, lw=1.0, label=rf"${N}$ {lab}", zorder=ps.FIT_ZORDER)
    b.plot(rr, 2 / (1 + rr) ** 2, color=C["gray"], ls=DASH[2], lw=0.9, label="Poisson")
    b.set_xlim(0, 1); b.set_ylim(0, 3.3)
    b.set_xlabel(r"$\tilde r$"); b.set_ylabel(r"$P(\tilde r)$")
    b.legend(loc="upper center", frameon=False, fontsize=7, handlelength=1.0, labelspacing=0.1,
             ncol=2, columnspacing=0.6)
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_finiteN")


def fig_realfreq():
    from realfreq_solver import solve
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    temps = [(1.0, C["sky"]), (0.2, C["green"]), (0.05, C["orange"]), (0.02, C["red"])]
    D = 0.25
    bq = ((0.5 - D) * np.tan(np.pi * D) / np.pi) ** D
    pref = bq * gamma(1 - 2 * D) * np.sin(2 * np.pi * D) / np.pi**2
    for T, col in temps:
        w, A, it, d = solve(T)
        m = np.abs(w) < 2
        a.plot(w[m], A[m], color=col, label=rf"${T:g}$")
        x = w / T; mm = np.abs(x) < 12
        b.plot(x[mm], np.sqrt(T) * A[mm], color=col)
    a.set_xlim(-1.5, 1.5); a.set_ylim(0, 3.2)
    a.set_xlabel(r"$\omega/J$"); a.set_ylabel(r"$J A(\omega)$")
    a.legend(title=r"$T/J$", loc="upper right", frameon=False, fontsize=7, title_fontsize=7,
             handlelength=0.8, labelspacing=0.1, borderaxespad=0.1, bbox_to_anchor=(1.0, 1.0))
    panel_label(a, "(a)")
    x = np.linspace(-12, 12, 600)
    Ac = pref * (2 * np.pi) ** (2 * D - 1) * np.cosh(x / 2) * np.abs(np.exp(loggamma(D + 1j * x / (2 * np.pi)))) ** 2
    b.plot(x, Ac, color=C["black"], ls=DASH[1], lw=1.0, label="conformal")
    b.set_xlim(-12, 12); b.set_ylim(0, 0.75)
    b.set_xlabel(r"$\omega/T$"); b.set_ylabel(r"$(JT)^{1/2}A(\omega)$")
    b.legend(loc="upper right", frameon=False, fontsize=7, handlelength=1.2)
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_realfreq")


def fig_csyk():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for q, col, ls in [(4, C["blue"], DASH[0]), (6, C["green"], DASH[1])]:
        D = 1 / q
        s0 = s0_of(D)
        th = np.linspace(-np.pi * D * (1 - 1e-6), np.pi * D * (1 - 1e-6), 801)
        Q = -th / np.pi - (0.5 - D) * np.sin(2 * th) / np.sin(2 * np.pi * D)
        dQ = -1 / np.pi - (0.5 - D) * 2 * np.cos(2 * th) / np.sin(2 * np.pi * D)
        E = np.log(np.sin(np.pi * D + th) / np.sin(np.pi * D - th)) / (2 * np.pi)
        # S(theta) = 2 s0 + int_0^theta 2 pi E dQ
        integrand = 2 * np.pi * E * dQ
        from scipy.integrate import cumulative_trapezoid
        i0 = len(th) // 2
        S = 2 * s0 + cumulative_trapezoid(integrand, th, initial=0.0) - cumulative_trapezoid(integrand, th, initial=0.0)[i0]
        a.plot(Q, S, color=col, ls=ls, label=rf"$q={q}$")
        b.plot(Q, E, color=col, ls=ls, label=rf"$q={q}$")
    a.set_xlim(-0.5, 0.5); a.set_ylim(0, 0.65)
    a.set_xlabel(r"$\mathcal Q$"); a.set_ylabel(r"$\mathcal S(\mathcal Q)$")
    a.legend(loc="lower center", frameon=False, fontsize=7, handlelength=1.4)
    panel_label(a, "(a)")
    b.axhline(0, color=C["gray"], lw=0.6)
    b.set_xlim(-0.5, 0.5); b.set_ylim(-1.2, 1.2)
    b.set_xlabel(r"$\mathcal Q$"); b.set_ylabel(r"$\mathcal E$")
    b.legend(loc="upper right", frameon=False, fontsize=7, handlelength=1.4)
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_csyk")


def fig_eth():
    d = np.load(FIG + "data_eth.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for N, col, ms in [(16, C["sky"], 2.0), (24, C["blue"], 0.8)]:
        a.plot(d[f"E{N}"], d[f"O{N}"], "o", ms=ms, mec="none", color=col, alpha=0.7, label=rf"$N={N}$",
               zorder=ps.OBSERVATION_ZORDER)
    a.set_xlim(-0.05, 0.05); a.set_ylim(-0.42, 0.42)
    a.set_xlabel(r"$E_n/N$"); a.set_ylabel(r"$\langle n|\mathcal O|n\rangle$")
    panel_label(a, "(a)")
    for N, col, mk in [(16, C["sky"], "o"), (20, C["green"], "s"), (24, C["blue"], "^")]:
        S = d[f"S{N}"]; n = N // 2; nA = np.arange(1, n)
        b.plot(nA / n, S / np.log(2) / n, mk, ms=3, mfc="none", mec=col, mew=0.8, label=rf"$N={N}$",
               zorder=ps.OBSERVATION_ZORDER)
        f = np.linspace(0, 1, 200)
        page = (np.minimum(f, 1 - f) * n * np.log(2) - 0.5 * 2.0 ** (-np.abs(1 - 2 * f) * n)) / np.log(2) / n
        b.plot(f, page, color=col, lw=0.8, ls=DASH[1], zorder=ps.FIT_ZORDER)
    b.set_xlim(0, 1); b.set_ylim(0, 0.55)
    b.set_xlabel(r"$n_A/n$"); b.set_ylabel(r"$S_A/(n\log 2)$")
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_eth")


# ---------------------------------------------------------------- large q
def fig_largeq():
    from largeq_check import g_largeq, E_largeq
    d = np.load("data_largeq.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    cols = {4: C["blue"], 8: C["green"], 16: C["red"]}
    mk = {4: "o", 8: "s", 16: "^"}
    x = np.linspace(0, 1, 400)
    a.plot(x, g_largeq(x * 10.0, 10.0, 10.0), color="k", lw=1.0, ls=DASH[1])
    for q in [4, 8, 16]:
        t, g = d[f"tau_{q}"], d[f"g_{q}"]
        a.plot(t / 10.0, g, color=cols[q])
    a.set_xlim(0, 1); a.set_xlabel(r"$\tau/\beta$"); a.set_ylabel(r"$q\log 2|G(\tau)|$")
    panel_label(a, "(a)")
    bb = np.logspace(np.log10(0.3), np.log10(100), 200)
    b.semilogx(bb, [E_largeq(z) for z in bb], color="k", lw=1.0, ls=DASH[1])
    for q in [4, 8, 16]:
        b.semilogx(d[f"bJ_{q}"], d[f"E_{q}"], mk[q], color=cols[q], ms=3.5, mfc="none")
    b.set_xlabel(r"$\beta\mathcal{J}$"); b.set_ylabel(r"$q^2E/(N\mathcal{J})$")
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_largeq")


# ---------------------------------------------------------------- DSSYK
def fig_dssyk():
    from dssyk_check import rho_E
    d = np.load("../figures/data_dssyk.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for qq, col in [(0.0, C["blue"]), (0.5, C["green"]), (0.8, C["red"])]:
        Em = 2 / np.sqrt(1 - qq); E = np.linspace(-Em, Em, 801)[1:-1]
        a.plot(E, rho_E(E, qq), color=col)
    E = np.linspace(-4, 4, 400)
    a.plot(E, np.exp(-E**2 / 2) / np.sqrt(2 * np.pi), color="k", lw=1.0, ls=DASH[1])
    a.set_xlim(-4.2, 4.2); a.set_ylim(0, 0.44)
    a.set_xlabel(r"$E/\sqrt{\mathrm{Tr}H^2/\mathrm{Tr}1}$"); a.set_ylabel(r"$\rho(E)$")
    panel_label(a, "(a)")
    bins = np.linspace(-2.4, 2.4, 61)
    b.hist(d["E_20_4"], bins=bins, density=True, color=C["blue"], alpha=0.30, lw=0)
    b.hist(d["E_24_4"], bins=bins, density=True, histtype="step", color=C["red"], lw=0.9)
    for key, col in [("eta_20_4", C["blue"]), ("eta_24_4", C["red"])]:
        qq = float(d[key]); Em = 2 / np.sqrt(1 - qq); E = np.linspace(-Em, Em, 801)[1:-1]
        b.plot(E, rho_E(E, qq), color=col, lw=1.2)
    b.set_xlim(-2.4, 2.4); b.set_xlabel(r"$E/\sqrt{\mathrm{Tr}H^2/\mathrm{Tr}1}$"); b.set_ylabel(r"$\rho(E)$")
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_dssyk")


# ---------------------------------------------------------------- SUSY SYK
def fig_susy():
    from math import comb
    d = np.load("../figures/data_susy.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    a.semilogy(d["N"], d["E0med"], "o", color=C["blue"], ms=3.5, mfc="none")
    p = np.polyfit(d["N"][2:], np.log(d["E0med"][2:]), 1)
    x = np.linspace(9, 25, 50); a.semilogy(x, np.exp(np.polyval(p, x)), color="k", lw=1.0, ls=DASH[1])
    a.set_xlabel(r"$N$"); a.set_ylabel(r"$E_0/J$"); panel_label(a, "(a)")
    n = d["n"]
    idx = [sum(abs(sum((-1)**F*comb(int(m), F) for F in range(int(m)+1) if F % 3 == r)) for r in range(3)) for m in n]
    b.semilogy(n, d["bps"], "s", color=C["red"], ms=3.5, mfc="none")
    b.semilogy(n, idx, "+", color="k", ms=5)
    x = np.linspace(4.5, 14.5, 50); b.semilogy(x, 3**(x/2), color=C["blue"], lw=1.0, ls=DASH[1])
    b.set_xlabel(r"$n$"); b.set_ylabel(r"$D_{\rm BPS}$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_susy")


# ---------------------------------------------------------------- Maldacena-Qi
def fig_mq():
    d = np.load("../figures/data_mq_gap.npz"); h = np.load("../figures/data_mq_hyst.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    mu, gap = d["mu"], d["gap"]
    a.loglog(mu, gap, "o", color=C["blue"], ms=3.5, mfc="none")
    m = mu <= 0.06
    co = np.linalg.lstsq(np.vstack([mu[m]**(2/3), mu[m]]).T, gap[m], rcond=None)[0]
    x = np.logspace(np.log10(0.005), np.log10(0.8), 100)
    a.loglog(x, co[0] * x**(2/3) + co[1] * x, color="k", lw=1.0)
    a.loglog(x, co[0] * x**(2/3), color=C["red"], lw=1.0, ls=DASH[1])
    a.loglog(x, x, color="0.5", lw=0.8, ls=":")
    a.set_xlabel(r"$\mu/J$"); a.set_ylabel(r"$E_{\rm gap}/J$"); panel_label(a, "(a)")
    b.plot(h["T"], h["up"], "o-", color=C["red"], ms=3, mfc="none", lw=0.8)
    b.plot(h["T"], h["down"], "s-", color=C["blue"], ms=3, mfc="none", lw=0.8)
    b.set_xlabel(r"$T/J$"); b.set_ylabel(r"$|G_{LR}(0)|$"); b.set_ylim(0, 0.32); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_mq")


# ---------------------------------------------------------------- SFF vs RMT
def K_goe(t):
    t = np.asarray(t, float)
    return np.where(t <= 1, 2 * t - t * np.log(1 + 2 * t), 2 - t * np.log((2 * t + 1) / (2 * t - 1 + 1e-300)))


def K_gue(t):
    return np.minimum(np.asarray(t, float), 1.0)


def K_gse(t):
    t = np.asarray(t, float)
    return np.where(t <= 2, t / 2 - t / 4 * np.log(np.abs(1 - t) + 1e-300), 1.0)


def fig_sff_rmt():
    d = np.load("../figures/data_sff_rmt.npz"); tau = d["tau"]
    fig, axs = plt.subplots(1, 3, figsize=(ps.width(2), 2.3), layout="constrained", sharey=True)
    x = np.linspace(0.005, 2.5, 600)
    for ax, N, Kf, lab, col in [(axs[0], 16, K_goe, "(a) $N=16$", C["blue"]),
                                (axs[1], 18, K_gue, "(b) $N=18$", C["green"]),
                                (axs[2], 20, K_gse, "(c) $N=20$", C["red"])]:
        ax.plot(tau, d[f"K{N}"], "o", color=col, ms=2.2, mfc="none", mew=0.6)
        ax.plot(x, Kf(x), color="k", lw=1.0)
        ax.set_xlim(0, 2.5); ax.set_ylim(0, 1.3); ax.set_xlabel(r"$\tau$")
        panel_label(ax, lab)
    axs[0].set_ylabel(r"$K(\tau)$")
    ps.save(fig, FIG + "fig_sff_rmt")


# ---------------------------------------------------------------- Krylov
def fig_krylov():
    bN = np.load("../figures/data_krylov_largeN.npy"); d = np.load("../figures/data_krylov.npz")
    c = np.load("../figures/data_Cinf.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    n = np.arange(1, len(bN) + 1)
    a.plot(n, bN, "o", color="k", ms=3, mfc="none")
    a.plot(n, 0.4407 * n, color="k", lw=0.8, ls=DASH[1])
    for N, col, mk in [(16, C["blue"], "s"), (20, C["green"], "^"), (24, C["red"], "D")]:
        bb = d[f"b{N}"][:30]
        a.plot(np.arange(1, len(bb) + 1), bb, mk, color=col, ms=2.5, mfc="none", mew=0.6)
    a.set_xlim(0, 22); a.set_ylim(0, 6); a.set_xlabel(r"$n$"); a.set_ylabel(r"$b_n/J$"); panel_label(a, "(a)")
    b.plot(c["t"], c["C"], color="k")
    tt = np.linspace(0, 20, 400)
    b.plot(tt, np.cosh(tt / np.sqrt(2)) ** -0.5, color=C["blue"], lw=1.0, ls=DASH[1])
    b.axhline(0, color="0.6", lw=0.5)
    b.set_xlim(0, 12); b.set_xlabel(r"$Jt$"); b.set_ylabel(r"$C(t)$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_krylov")


# ---------------------------------------------------------------- Yukawa-SYK
def fig_ysyk():
    from scipy.optimize import brentq
    xo = lambda r: brentq(lambda x: (1/x - 2)/(1 + 1/np.cos(np.pi*x)) - 2*r, 1e-6, 0.5 - 1e-9)
    d1 = np.load("../figures/data_ysyk_0.25_1.0.npz"); d2 = np.load("../figures/data_ysyk_0.5_2.0.npz")
    data = {0.25: d1["r0.25"], 0.5: d2["r0.5"], 1.0: d1["r1.0"], 2.0: d2["r2.0"]}
    cols = {0.25: C["blue"], 0.5: C["green"], 1.0: C["red"], 2.0: "0.3"}
    mk = {0.25: "o", 0.5: "s", 1.0: "^", 2.0: "D"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for r, d in data.items():
        T = 1 / d[:, 0]; x = xo(r)
        a.loglog(T, d[:, 1], mk[r], color=cols[r], ms=3, mfc="none", mew=0.7)
        b.loglog(T, d[:, 3], mk[r], color=cols[r], ms=3, mfc="none", mew=0.7)
        Tl = np.logspace(np.log10(T.min()), np.log10(0.03), 20)
        a.loglog(Tl, d[-1, 1] * (Tl / T[-1]) ** (1 - x), color=cols[r], lw=0.8)
        b.loglog(Tl, d[-1, 3] * (Tl / T[-1]) ** (1 - 2 * x), color=cols[r], lw=0.8)
    a.set_xlabel(r"$T/\omega_0$"); a.set_ylabel(r"$G(\beta/2)$"); panel_label(a, "(a)")
    b.set_xlabel(r"$T/\omega_0$"); b.set_ylabel(r"$m^2/\omega_0^2$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_ysyk")


# ---------------------------------------------------------------- Schwarzian one loop in ED
def fig_schlog():
    d = np.load("../figures/data_ed_entropy.npz"); T = d["T"]
    s0, aS, cJ = 0.232424, 0.00709, 1 / np.sqrt(2)
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    cols = {16: C["blue"], 20: C["green"], 24: C["red"], 28: "0.25"}
    for N in [16, 20, 24, 28]:
        S = d[f"S{N}"] * N
        y = S - N * s0 - 4 * np.pi**2 * N * aS / cJ * T
        a.semilogx(T, y, color=cols[N])
        b.semilogx(T, np.gradient(y, np.log(T)), color=cols[N])
    Tl = np.logspace(-2.3, -1.2, 20)
    a.semilogx(Tl, 1.5 * np.log(Tl / 0.05) - 1.5, color="k", lw=0.9, ls=DASH[1])
    b.axhline(1.5, color="k", lw=0.9, ls=DASH[1])
    a.set_xlabel(r"$T/J$"); a.set_ylabel(r"$S-Ns_0-4\pi^2CT$"); a.set_xlim(4e-3, 1); panel_label(a, "(a)")
    b.set_xlabel(r"$T/J$"); b.set_ylabel(r"$\mathrm{d}(\ldots)/\mathrm{d}\log T$"); b.set_xlim(4e-3, 1); b.set_ylim(-0.8, 2.0)
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_schlog")


# ---------------------------------------------------------------- infinite-T spectral function
def fig_spec_inf():
    d = np.load("../figures/data_spec_inf.npz"); w = d["w"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    a.plot(w, d["A_inf"], color="k")
    for N, col, mk in [(16, C["blue"], "s"), (20, C["green"], "^"), (24, C["red"], "o")]:
        a.plot(w, d[f"A{N}"], mk, color=col, ms=2.2, mfc="none", mew=0.6)
    a.set_xlim(-2.5, 2.5); a.set_xlabel(r"$\omega/J$"); a.set_ylabel(r"$A(\omega)$"); panel_label(a, "(a)")
    i0 = np.argmin(np.abs(w - 0.025))
    Ns = np.array([16, 20, 24]); A0 = np.array([d[f"A{N}"][i0] for N in Ns])
    b.plot(1 / Ns, A0, "o", color=C["red"], ms=3.5, mfc="none")
    p = np.polyfit(1 / Ns, A0, 1); x = np.linspace(0, 0.07, 10)
    b.plot(x, np.polyval(p, x), color=C["red"], lw=0.8, ls=DASH[1])
    b.plot([0], [d["A_inf"][i0]], "*", color="k", ms=7)
    b.set_xlim(0, 0.07); b.set_ylim(0.8, 1.15); b.set_xlabel(r"$1/N$"); b.set_ylabel(r"$A(\omega\simeq0)$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_spec_inf")
    print("extrapolated A(0)", p[1], "large N", d["A_inf"][i0])


# ---------------------------------------------------------------- Brownian SYK size
def fig_brownian():
    d = np.load("../figures/data_brownian.npz"); t = d["t"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for N, col, mk in [(100, C["blue"], "s"), (400, C["green"], "^"), (1600, C["red"], "o")]:
        F = 1 - 2 * d[f"mean{N}"] / N
        a.plot(t - np.log(N) / 8, F, color=col, lw=1.4)
    import mpmath as mp
    s = np.linspace(-1.2, 0.8, 200)
    a.plot(s, (1 + 4 * np.exp(8 * s)) ** -0.5, color="0.5", lw=0.8, ls=":")
    z = np.exp(-8 * s) / 8
    a.plot(s, [float(mp.sqrt(zz) * mp.hyperu(0.5, 1, zz)) for zz in z], color="k", lw=0.9, ls=DASH[1])
    a.set_xlim(-1.2, 0.8); a.set_xlabel(r"$\mathcal J_Bt-\frac18\log N$"); a.set_ylabel(r"$1-2\langle n\rangle/N$")
    panel_label(a, "(a)")
    P = d["P400"]; n = np.arange(P.shape[0]); tt = t[::50]
    odd = n % 2 == 1
    for i, col in zip([1, 2, 3, 6], [C["blue"], C["green"], C["red"], "0.3"]):
        b.plot(n[odd] / 400, 2 * P[odd, i] * 400, color=col, lw=1.0)
    b.set_xlim(0, 0.8); b.set_yscale("log"); b.set_ylim(1e-2, 60)
    b.set_xlabel(r"$n/N$"); b.set_ylabel(r"$N\,P(n)$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_brownian")
    print("snapshot times", tt[[1, 2, 3, 6]])


# ---------------------------------------------------------------- SYK lattice resistivity
def fig_lattice_rho():
    d = np.load("../figures/data_lattice_rho.npy"); T, rho = d[:, 0], d[:, 2]
    t, J = 0.1, 1.0
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    a.plot(T, rho, "o", color=C["blue"], ms=3.5, mfc="none")
    x = np.linspace(0, 0.32, 100)
    a.plot(x, 2 / np.sqrt(np.pi) * J * x / t**2, color="k", lw=0.9, ls=DASH[1])
    a.axhline(np.pi / 2, color=C["red"], lw=0.8, ls=":")
    a.set_xlim(0, 0.32); a.set_ylim(0, 37); a.set_xlabel(r"$T/J$"); a.set_ylabel(r"$\rho\ [\hbar/(Ne^2)]$"); panel_label(a, "(a)")
    b.loglog(T / (t**2 / J), rho - np.pi / 2, "o", color=C["blue"], ms=3.5, mfc="none")
    xx = np.logspace(-0.5, 1.6, 50)
    b.loglog(xx, 2 / np.sqrt(np.pi) * xx, color="k", lw=0.9, ls=DASH[1])
    x0 = T[-1] / (t**2 / J); xs = np.logspace(-0.5, 0.3, 10)
    b.loglog(xs, (rho[-1] - np.pi / 2) * (xs / x0) ** 2, color=C["red"], lw=0.9, ls=":")
    b.set_xlabel(r"$T/E_c$"); b.set_ylabel(r"$\rho-\pi/2$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_lattice_rho")


# ---------------------------------------------------------------- KB thermalization
def fig_kb():
    d = np.load("../figures/data_kb.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    cols = {1.0: C["blue"], 0.5: C["green"], 0.25: C["red"]}
    for eps in [1.0, 0.5, 0.25]:
        if f"t{eps}" not in d: continue
        t, oe, gf = d[f"t{eps}"], d[f"oe{eps}"], float(d[f"gf{eps}"])
        a.plot(t, oe, color=cols[eps], lw=1.0)
        a.axhline(gf, color=cols[eps], lw=0.7, ls=DASH[1])
        E = d[f"E{eps}"]; E0 = -(eps / 2) * oe
        b.plot(t, (E - E0) / (eps / 4), color=cols[eps], lw=1.0)
    a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$|\langle\psi_{2k-1}\psi_{2k}\rangle|$"); panel_label(a, "(a)")
    b.set_xlabel(r"$Jt$"); b.set_ylabel(r"$\langle H_{\rm SYK}\rangle/|E|$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_kb")


# ---------------------------------------------------------------- ETH / KMS from single eigenstates
def fig_eth_kms():
    d = np.load("../figures/data_eth_kms.npy", allow_pickle=True)
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.6), layout="constrained")
    cols = [C["red"], C["green"], C["blue"], "0.3"]; mks = ["o", "s", "^", "D"]
    for (c, nst, w, meas, pred), col, mk in zip(d, cols, mks):
        ok = np.isfinite(meas)
        a.plot(w[ok], meas[ok], mk, color=col, ms=3, mfc="none", mew=0.7)
        a.plot(w, pred, color=col, lw=1.0)
    a.set_xlabel(r"$\omega/J$"); a.set_ylabel(r"$\log[S(\omega)/S(-\omega)]$"); a.set_xlim(0, 0.42); a.set_ylim(-0.2, 3.0)
    ps.save(fig, FIG + "fig_eth_kms")


# ---------------------------------------------------------------- G(tau) at T=0 from ED
def fig_gtau_T0():
    d = np.load("../figures/data_gtau_T0.npz"); t = d["tau"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    cols = {16: C["blue"], 20: C["green"], 24: C["red"], 26: "0.3"}
    for N in [16, 20, 24, 26]:
        a.loglog(t, d[f"G{N}"], color=cols[N], lw=1.0)
        b.semilogx(t, np.gradient(np.log(d[f"G{N}"]), np.log(t)), color=cols[N], lw=1.0)
    x1 = np.logspace(0, 1.3, 10); x2 = np.logspace(1, 2.5, 10)
    a.loglog(x1, 0.33 * x1 ** -0.5, color="k", lw=0.8, ls=":"); a.loglog(x2, 0.03 * (x2 / 10) ** -1.5, color="k", lw=0.8, ls=DASH[1])
    for y, ls in [(-0.5, ":"), (-1.5, DASH[1])]:
        b.axhline(y, color="k", lw=0.8, ls=ls)
    a.set_xlabel(r"$J\tau$"); a.set_ylabel(r"$|G(\tau)|$"); panel_label(a, "(a)")
    b.set_xlabel(r"$J\tau$"); b.set_ylabel(r"$\mathrm{d}\log|G|/\mathrm{d}\log\tau$"); b.set_ylim(-1.7, 0.1); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_gtau_T0")


# ---------------------------------------------------------------- SYK4 + SYK2
def fig_syk24():
    d = np.load("../figures/data_syk24_thermo.npz"); c = np.load("../figures/data_chaos_integrable.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    T = 1 / d["beta"]
    cols = {0.0: "k", 0.05: C["blue"], 0.1: C["green"], 0.2: C["red"], 0.4: "0.5"}
    for kap in [0.0, 0.05, 0.1, 0.2, 0.4]:
        a.semilogx(T, d[f"S{kap}"], color=cols[kap], lw=1.0)
    a.axhline(0.2324, color="0.6", lw=0.5, ls=":"); a.axhline(0.5 * np.log(2), color="0.6", lw=0.5, ls=":")
    a.set_xlim(1.25e-3, 10); a.set_ylim(0, 0.37); a.set_xlabel(r"$T/J$"); a.set_ylabel(r"$S/N$"); panel_label(a, "(a)")
    k = c["kappa"]
    for N, col, mk in [(16, C["blue"], "s"), (20, C["green"], "^"), (24, C["red"], "o")]:
        r = c[f"r{N}"]; m = (k > 0)
        b.semilogx(k[m], r[m], mk + "-", color=col, ms=3, mfc="none", lw=0.7)
    for y in [0.5996, 0.3863]:
        b.axhline(y, color="0.5", lw=0.6, ls=DASH[1])
    b.set_xlabel(r"$\kappa/J$"); b.set_ylabel(r"$\langle\tilde r\rangle$"); b.set_ylim(0.35, 0.65); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_syk24")


# ---------------------------------------------------------------- finite-T spectral function, ED vs large N
def fig_spec_T():
    d = np.load("../figures/data_spec_T.npz")
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.6), layout="constrained")
    a.plot(d["wl"], d["Al"], color="k", lw=1.1)
    for N, col, mk in [(16, C["blue"], "s"), (20, C["green"], "^"), (24, C["red"], "o")]:
        a.plot(d["w"], d[f"A{N}"], mk, color=col, ms=2.4, mfc="none", mew=0.6)
    a.set_xlim(-1.5, 1.5); a.set_ylim(0, 1.8); a.set_xlabel(r"$\omega/J$"); a.set_ylabel(r"$A(\omega)$")
    ps.save(fig, FIG + "fig_spec_T")


# ---------------------------------------------------------------- ED operator size
def fig_ed_size():
    d = np.load("../figures/data_ed_size.npz"); t = d["t"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for N, col in [(12, C["blue"]), (16, C["green"]), (20, C["red"])]:
        n = d[f"n{N}"]
        a.plot(t, n, color=col, lw=1.1); a.axhline(N / 2, color=col, lw=0.6, ls=":")
        b.plot(t[1:], np.gradient(np.log(n - 1 + 1e-14), t)[1:], color=col, lw=1.1)
    b.axhline(0.8768, color="k", lw=0.8, ls=DASH[1])
    a.set_xlim(0, 8); a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$\langle n(t)\rangle$"); panel_label(a, "(a)")
    b.set_xlim(0, 8); b.set_ylim(0, 3); b.set_xlabel(r"$Jt$"); b.set_ylabel(r"$\mathrm{d}\log(\langle n\rangle-1)/\mathrm{d}t$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_ed_size")


# ---------------------------------------------------------------- SUSY SYK large N
def fig_susy_sd():
    r = np.load("../figures/data_susy_sd.npy"); t = np.load("../figures/data_susy_thermo.npz")
    s4 = np.load("../figures/data_syk24_thermo.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    be = r[:, 0]; bm = np.sqrt(be[1:] * be[:-1])
    a.semilogx(bm, np.log(r[:-1, 1] / r[1:, 1]) / np.log(be[1:] / be[:-1]), "o-", color=C["blue"], ms=3, mfc="none", lw=0.8)
    a.semilogx(bm, np.log(np.abs(r[:-1, 2] / r[1:, 2])) / np.log(be[1:] / be[:-1]), "s-", color=C["red"], ms=3, mfc="none", lw=0.8)
    for y in [1 / 3, 4 / 3]:
        a.axhline(y, color="k", lw=0.7, ls=DASH[1])
    a.set_xlabel(r"$\beta J$"); a.set_ylabel(r"local exponent"); panel_label(a, "(a)")
    b.semilogx(1 / t["beta"], t["S"], color=C["blue"], lw=1.1)
    b.semilogx(1 / s4["beta"], s4["S0.0"], color="k", lw=1.0)
    b.axhline(np.log(3) / 4, color=C["blue"], lw=0.6, ls=":"); b.axhline(0.2324, color="k", lw=0.6, ls=":")
    b.set_xlim(1e-3, 30); b.set_ylim(0.2, 0.36); b.set_xlabel(r"$T/J$"); b.set_ylabel(r"$S/N$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_susy_sd")


# ---------------------------------------------------------------- complex SYK hysteresis
def fig_csyk_phase():
    d = np.load("../figures/data_csyk_phase.npz"); mu = d["mu"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for be, col in [(25, C["blue"]), (100, C["green"]), (400, C["red"])]:
        a.plot(mu, d[f"up{be}"], "-", color=col, lw=1.1)
        a.plot(mu, d[f"dn{be}"], "--", color=col, lw=1.1)
    a.set_xlabel(r"$\mu/J$"); a.set_ylabel(r"$\mathcal Q$"); a.set_xlim(0, 0.5); a.set_ylim(-0.02, 0.52); panel_label(a, "(a)")
    T = np.array([1/25, 1/50, 1/100, 1/200, 1/400])
    up = []; dn = []
    for be in [25, 50, 100, 200, 400]:
        u = d[f"up{be}"]; w = d[f"dn{be}"]
        up.append(mu[np.argmax(np.diff(u)) + 1]); dn.append(mu[np.argmax(np.diff(w)) + 1])
    b.plot(up, T, "o-", color=C["red"], ms=3.5, mfc="none", lw=0.8)
    b.plot(dn, T, "s-", color=C["blue"], ms=3.5, mfc="none", lw=0.8)
    b.set_xlabel(r"$\mu/J$"); b.set_ylabel(r"$T/J$"); b.set_xlim(0, 0.35); b.set_ylim(0, 0.045); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_csyk_phase")


# ---------------------------------------------------------------- Yukawa-SYK pairing eigenvalue
def fig_ysyk_pairing():
    d = np.load("../figures/data_ysyk_pairing.npz")
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.6), layout="constrained")
    cols = [C["blue"], C["green"], C["red"], "0.2", "0.5", "0.7"]
    for (Mf, col) in zip([4, 6, 8, 10, 12, 14], cols):
        r = d[f"M{Mf}"]
        a.semilogx(1 / r[:, 0], r[:, 1], "o-", color=col, ms=2.8, mfc="none", lw=0.8)
    a.axhline(1, color="k", lw=0.7, ls=DASH[1])
    a.set_xlabel(r"$T/\omega_0$"); a.set_ylabel(r"$\lambda_{\max}$"); a.invert_xaxis()
    ps.save(fig, FIG + "fig_ysyk_pairing")


# ---------------------------------------------------------------- exact Schwarzian correlators
def fig_schcorr():
    d = np.load("../figures/data_schcorr.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    a.loglog(d["tau"], d["R0"], color="k", lw=1.1)
    x = np.logspace(1, 3, 10); a.loglog(x, 0.055 * (x / 1e3) ** -1.0, color=C["red"], lw=0.8, ls=DASH[1])
    a.set_xlabel(r"$\tau/C$"); a.set_ylabel(r"$G_{\rm Sch}/G_{\rm conf}$"); a.set_ylim(0.03, 1.5); panel_label(a, "(a)")
    for beta, col in [(0.3, C["blue"]), (3.0, C["green"]), (30.0, C["red"])]:
        b.plot(d[f"x{beta}"], d[f"R{beta}"], "o-", color=col, ms=2.8, mfc="none", lw=0.8)
    b.set_xlabel(r"$\tau/\beta$"); b.set_ylabel(r"$G_{\rm Sch}/G_{\rm conf}$"); b.set_xlim(0, 0.52); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_schcorr")


# ---------------------------------------------------------------- SFF at finite beta
def fig_sff_beta():
    d = np.load("../figures/data_sff_beta.npz"); t = d["t"]
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.8), layout="constrained")
    cols = {16: C["blue"], 18: C["green"], 20: C["red"], 22: "0.2", 24: "0.55"}
    for N in [16, 18, 20, 22, 24]:
        g = np.convolve(d[f"g{N}"], np.ones(5) / 5, mode="same")
        a.loglog(t[2:-2], g[2:-2], color=cols[N], lw=0.9)
        a.axhline(float(d[f"plat{N}"]), color=cols[N], lw=0.5, ls=":")
    a.set_xlim(0.1, 2e4); a.set_ylim(5e-6, 1.2); a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$g(\beta,t)$")
    ps.save(fig, FIG + "fig_sff_beta")


# ---------------------------------------------------------------- Brownian: weight outside a region
def fig_brown_region():
    d = np.load("../figures/data_brown_region.npz"); t = d["t"]
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.6), layout="constrained")
    cols = [C["blue"], C["green"], C["red"], "0.2", "0.45", "0.7"]
    for nD, col in zip([1, 2, 4, 8, 16, 32], cols):
        a.semilogy(t, d[f"P{nD}"], color=col, lw=1.0)
        a.axhline(2.0**-nD, color=col, lw=0.5, ls=":")
    a.set_ylim(1e-6, 1.3); a.set_xlim(0, 3); a.set_xlabel(r"$\mathcal J_Bt$"); a.set_ylabel(r"$P_{\rm out}(t)$")
    ps.save(fig, FIG + "fig_brown_region")


# ---------------------------------------------------------------- G(beta/2): ED vs exact Schwarzian
def fig_g_half():
    from math import comb
    d = np.load("../figures/data_g_half.npz")
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.7), layout="constrained")
    cols = {16: C["blue"], 20: C["green"], 24: C["red"], 26: "0.3"}
    for N in [16, 20, 24, 26]:
        corr = (comb(N, 4) * 24 / N**4) ** -0.25
        a.semilogx(d["beta"], d[f"G{N}"] / (d["large"] * corr), "o", color=cols[N], ms=3.2, mfc="none")
        a.semilogx(d["bb"], d[f"sch{N}"], color=cols[N], lw=0.9)
    a.set_xlabel(r"$\beta J$"); a.set_ylabel(r"$G_N(\beta/2)/G_\infty(\beta/2)$"); a.set_ylim(0.35, 1.02)
    ps.save(fig, FIG + "fig_g_half")


# ---------------------------------------------------------------- G(tau) profile ED vs Schwarzian
def fig_gtau_profile():
    d = np.load("../figures/data_gtau_profile.npz")
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.6), layout="constrained")
    for be, col in [(10, C["blue"]), (40, C["red"])]:
        a.plot(d[f"x{be}"], d[f"ed{be}"], "o", color=col, ms=3.2, mfc="none")
        a.plot(d[f"x{be}"], d[f"sch{be}"], color=col, lw=1.0)
    a.set_xlabel(r"$\tau/\beta$"); a.set_ylabel(r"$G_N(\tau)/G_\infty(\tau)$"); a.set_xlim(0, 0.52); a.set_ylim(0.5, 1.0)
    ps.save(fig, FIG + "fig_gtau_profile")


# ---------------------------------------------------------------- spectral functions vs large q
def fig_lq_spec():
    d = np.load("../figures/data_lq_spec.npz")
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.6), layout="constrained")
    for q, col in [(4, C["blue"]), (8, C["green"]), (16, C["red"])]:
        a.plot(q * d[f"w{q}"], d[f"A{q}"] / q, color=col, lw=1.1)
        a.plot(q * d[f"w{q}"], d[f"Alq{q}"] / q, color=col, lw=0.9, ls=DASH[1])
    a.set_xlim(-12, 12); a.set_ylim(0, 0.38); a.set_xlabel(r"$q\omega/\mathcal J$"); a.set_ylabel(r"$\mathcal J A(\omega)/q$")
    ps.save(fig, FIG + "fig_lq_spec")


# ---------------------------------------------------------------- DSSYK thermodynamics
def fig_ds_thermo():
    d = np.load("../figures/data_ds_thermo.npz"); T = d["Ts"]
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.6), layout="constrained")
    a.semilogx(T, d["lq"], color="k", lw=1.2, ls=DASH[1])
    for lam, col in [(0.05, C["blue"]), (0.2, C["green"]), (0.5, C["red"])]:
        a.semilogx(T, d[f"S{lam}"], color=col, lw=1.0)
    a.axhline(-np.pi**2 / 2, color="0.6", lw=0.5, ls=":")
    a.set_xlabel(r"$T/\mathcal J$"); a.set_ylabel(r"$\lambda\,(S-S_\infty)$"); a.set_xlim(1e-3, 10)
    ps.save(fig, FIG + "fig_ds_thermo")


# ---------------------------------------------------------------- late-time C(t)
def fig_ct_late():
    d = np.load("../figures/data_ct_late.npz"); t = d["t"]
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.7), layout="constrained")
    a.loglog(t, np.abs(d["Clarge"]), color="k", lw=1.2, ls=DASH[1])
    cols = {16: C["blue"], 18: C["green"], 20: C["red"], 22: "0.2", 24: "0.55"}
    for N in [16, 18, 20, 22, 24]:
        c = np.convolve(np.abs(d[f"C{N}"]), np.ones(5) / 5, mode="same")
        a.loglog(t[2:-2], c[2:-2], color=cols[N], lw=0.9)
    a.set_xlim(0.1, 1e4); a.set_ylim(1e-6, 1.5); a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$|C(t)|$")
    ps.save(fig, FIG + "fig_ct_late")


# ---------------------------------------------------------------- specific heat ED vs large N + 3/(2N)
def fig_cv():
    d = np.load("../figures/data_ed_entropy.npz"); T = d["T"]
    th = np.load("../figures/data_thermo_q4.npz"); Tl = 1 / th["beta"]; Sl = th["S"]
    o = np.argsort(Tl); Tl, Sl = Tl[o], Sl[o]
    Cl = np.gradient(Sl, np.log(Tl))
    fig, a = plt.subplots(1, 1, figsize=(ps.width(1), 2.7), layout="constrained")
    cols = {16: C["blue"], 20: C["green"], 24: C["red"], 28: "0.3"}
    a.semilogx(Tl, Cl, color="k", lw=1.2)
    for N in [16, 20, 24, 28]:
        a.semilogx(T, np.gradient(d[f"S{N}"], np.log(T)), color=cols[N], lw=1.0)
        a.semilogx(Tl, Cl + 1.5 / N, color=cols[N], lw=0.7, ls=DASH[1])
    a.set_xlim(4e-3, 1); a.set_ylim(0, 0.16); a.set_xlabel(r"$T/J$"); a.set_ylabel(r"$C_V/N$")
    ps.save(fig, FIG + "fig_cv")


# ---------------------------------------------------------------- Krylov wavefunction
def fig_krylovK():
    d = np.load("../figures/data_krylovK.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.5), layout="constrained")
    a.semilogy(d["t"], np.abs(d["C"]), color="k", lw=1.2)
    a.semilogy(d["t"][::4], np.abs(d["phi0"][::4]), "o", color=C["red"], ms=2.8, mfc="none")
    a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$|\varphi_0(t)|,\ |C(t)|$"); a.set_xlim(0, 12); a.set_ylim(1e-5, 1.5); panel_label(a, "(a)")
    t = d["tK"]; K = d["KK"]; m = t < 10.5
    i8 = np.argmin(np.abs(t - 8.0))
    b.semilogy(t[m], K[m], color=C["blue"], lw=1.2)
    b.semilogy(t[m], 1.6 * K[i8] * np.exp(0.8814 * (t[m] - t[i8])), color="k", lw=0.8, ls=DASH[1])
    b.set_xlabel(r"$Jt$"); b.set_ylabel(r"$K(t)$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_krylovK")


# ---------------------------------------------------------------- sparse and non-Hermitian SYK
def fig_sparse_nh():
    from ed_syk import SYKED
    d = np.load(FIG + "data_sparse.npz"); ks = d["ks"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    sty = {16: (C["sky"], "o"), 20: (C["green"], "s"), 22: (C["red"], "D"), 24: (C["blue"], "^")}
    for N, (col, mk) in sty.items():
        r = d[f"r{N}"]
        a.errorbar(ks, r[:, 0], yerr=r[:, 1], fmt=mk, ms=3, mfc="none", mec=col, mew=0.8, color=col, lw=0.6,
                   label=rf"$N={N}$", zorder=ps.OBSERVATION_ZORDER)
    for val, lab in ((0.5307, "GOE"), (0.5996, "GUE"), (0.6744, "GSE"), (0.3863, "Poisson")):
        a.axhline(val, color="0.5", lw=0.6, ls=DASH[1], zorder=ps.FIT_ZORDER)
    a.set_xlim(0.4, 4.6); a.set_ylim(0, 0.9)
    a.set_xlabel(r"$k$ (terms per Majorana)"); a.set_ylabel(r"$\langle\tilde r\rangle$")
    a.legend(loc="upper left", fontsize=6, frameon=False, ncol=2, columnspacing=0.6, handletextpad=0.2, borderaxespad=0.2)
    panel_label(a, "(a)")
    rng = np.random.default_rng(2)
    ed = SYKED(18)
    Js = (rng.normal(size=len(ed.terms)) + 1j * rng.normal(size=len(ed.terms))) * np.sqrt(ed.var / 2)
    lam = np.linalg.eigvals(ed.hamiltonian_block(Js, 0))
    b.plot(lam.real, lam.imag, "o", ms=1.5, mec="none", color=C["blue"], zorder=ps.OBSERVATION_ZORDER)
    b.set_xlim(-0.5, 0.5); b.set_ylim(-0.5, 0.5)
    b.set_xlabel(r"$\mathrm{Re}\,\lambda/J$"); b.set_ylabel(r"$\mathrm{Im}\,\lambda/J$")
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_sparse_nh")


# ---------------------------------------------------------------- spectroscopy of the incoherent metal
def fig_spectro():
    from scipy.special import loggamma
    from scipy.integrate import quad
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    z = np.linspace(0.01, 30, 400)
    for D, col, lab in ((0.25, C["blue"], r"$q=4$"), (1 / 6, C["red"], r"$q=6$")):
        g2 = lambda u: np.exp(2 * loggamma(2 * D + 1j * u / (2 * np.pi)).real)
        S = np.sinh(z / 2) / z * g2(z) / (0.5 * g2(0.0))
        a.plot(z, S, color=col, lw=1.2, label=lab, zorder=ps.FIT_ZORDER)
        A = lambda x: np.cosh(x / 2) * np.exp(2 * loggamma(D + 1j * x / (2 * np.pi)).real)
        Phi = lambda v: quad(lambda x: A(x) / (4 * np.cosh((x - v) / 2) ** 2), v - 60, v + 60, limit=300)[0]
        v = np.linspace(-30, 30, 121); P = np.array([Phi(t) for t in v])
        b.plot(v, P / Phi(0.0), color=col, lw=1.2, label=lab, zorder=ps.FIT_ZORDER)
    a.plot(z, 2 / z, color="k", lw=0.8, ls=DASH[1], zorder=ps.FIT_ZORDER)
    a.set_xlim(0, 30); a.set_ylim(0, 1.05)
    a.set_xlabel(r"$\omega/T$"); a.set_ylabel(r"$\sigma(\omega)/\sigma_{\rm dc}$"); a.legend(frameon=False, fontsize=7)
    panel_label(a, "(a)")
    b.set_xlim(-30, 30); b.set_ylim(0, 1.05)
    b.set_xlabel(r"$eV/T$"); b.set_ylabel(r"$\mathcal G(V)/\mathcal G(0)$")
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_spectro")


# ---------------------------------------------------------------- nonlinear Eliashberg, 0d Yukawa-SYK
def fig_eliashberg():
    d = np.load(FIG + "data_ysyk_eliashberg.npy")
    g = np.load(FIG + "data_ysyk_gapfn.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    T, gap = d[:, 0], d[:, 1]
    ok = d[:, 5] < 1e-9
    a.plot(T[ok] * 1e3, gap[ok] * 1e2, "o", ms=3.5, mfc="none", mec=C["blue"], mew=0.8, zorder=ps.OBSERVATION_ZORDER)
    a.axvline(14.4, color="0.5", lw=0.6, ls=DASH[1])
    a.set_xlabel(r"$10^3\,T/\omega_0$"); a.set_ylabel(r"$10^2\,\Delta(\pi T)/\omega_0$")
    a.set_xlim(0, 52); a.set_ylim(-0.3, 6)
    panel_label(a, "(a)")
    b.semilogx(g["wn"], g["gap"] / g["gap"][0], color=C["red"], lw=1.2, zorder=ps.FIT_ZORDER)
    b.set_xlabel(r"$\omega_n/\omega_0$"); b.set_ylabel(r"$\Delta(\omega_n)/\Delta(\pi T)$")
    b.set_ylim(0, 1.1)
    panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_eliashberg")


# ---------------------------------------------------------------- complex SYK at finite N
def fig_csyk_finiteN():
    F = np.load("../figures/data_csyk_finiteN.npz"); L = np.load("../figures/data_csyk_largeN_T.npz")
    fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
    a, b, c, e = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    cols = {10: C["blue"], 12: C["green"], 14: C["red"]}; mk = {10: "o", 12: "s", 14: "^"}
    a.plot(F["Qg"], F["epsg"], color="k", lw=1.1, zorder=ps.FIT_ZORDER)
    a.plot(F["Qg"], F["Qg"]**2 / (2 * F["K"]), color="0.5", lw=0.8, ls=DASH[1])
    for n in (10, 12, 14):
        Q = F[f"Q{n}"]; sel = (Q >= 0) & (Q < 0.32)
        a.plot(Q[sel], F[f"dE{n}"][sel], mk[n], color=cols[n], ms=3.5, mfc="none", mew=0.8, zorder=ps.OBSERVATION_ZORDER, label=rf"${n}$")
    a.set_xlabel(r"$\mathcal Q$"); a.set_ylabel(r"$[E_0(Q)-E_0(0)]/(nJ)$"); a.set_xlim(-0.01, 0.32); a.set_ylim(-0.002, 0.047)
    a.legend(title=r"$n$", loc="upper left", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0); panel_label(a, "(a)")
    for n in (10, 12, 14):
        Q = F[f"Q{n}"][1:-1]; sel = np.abs(Q) < 0.36
        b.plot(Q[sel], F[f"d2_{n}"][sel], mk[n] + "-", color=cols[n], ms=3.2, mfc="none", mew=0.8, lw=0.6)
    b.axhline(1 / F["K"], color="k", lw=0.9)
    b.set_xlabel(r"$\mathcal Q$"); b.set_ylabel(r"$n\,\Delta^2E_0/J$"); b.set_ylim(0.4, 1.3); panel_label(b, "(b)")
    T = np.linspace(0.005, 0.55, 200); K = F["K"]
    c.plot(L["Ts"], L["chi"], "-", color="k", lw=1.1, zorder=ps.FIT_ZORDER)
    c.plot(T, K / (1 + K * abs(F["Spp0"]) * T), color="0.5", lw=0.8, ls=DASH[1])
    for n in (10, 12, 14):
        c.plot(F["Ts"], F[f"chi{n}"], mk[n], color=cols[n], ms=3.5, mfc="none", mew=0.8, zorder=ps.OBSERVATION_ZORDER)
    c.set_xlabel(r"$T/J$"); c.set_ylabel(r"$\langle\delta Q^2\rangle/(nT)$"); c.set_xlim(0, 0.52); c.set_ylim(0.35, 1.1); panel_label(c, "(c)")
    r = L["dSdQ"]; s2 = r[r[:, 0] == 0.2]
    A = np.vstack([s2[:, 1], s2[:, 1]**3, s2[:, 1]**5]).T; cf = np.linalg.lstsq(A, s2[:, 2], rcond=None)[0]
    q = np.linspace(0, 0.33, 100)
    e.plot(q, cf[0] * q + cf[1] * q**3 + cf[2] * q**5, color="k", lw=1.1, zorder=ps.FIT_ZORDER)
    QE = F["QE"]; sel = (QE >= 0) & (QE < 0.34)
    e.plot(QE[sel], F["E2g"][sel], color="0.5", lw=0.8, ls=DASH[1])
    for n in (10, 12, 14):
        Qm = F[f"Qm{n}"]; sel = (Qm > 0) & (Qm < 0.34)
        e.plot(Qm[sel], F[f"dS{n}_0.2"][sel], mk[n], color=cols[n], ms=3.5, mfc="none", mew=0.8, zorder=ps.OBSERVATION_ZORDER)
    e.set_xlabel(r"$\mathcal Q$"); e.set_ylabel(r"$\Delta S$"); e.set_xlim(0, 0.34); e.set_ylim(-1.05, 0.02); panel_label(e, "(d)")
    ps.save(fig, FIG + "fig_csyk_finiteN")


# ---------------------------------------------------------------- Lindbladian SYK
def fig_lindblad():
    d = np.load("../figures/data_lindblad.npz"); P = np.load("../figures/data_lindblad_poles.npz"); A = np.load("../figures/data_lindblad_an.npz")
    t = d["t"]; MUS = [0.0, 0.1, 0.25, 0.5, 1.0]
    fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
    a, b, c, e = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    for i, (mu, col) in enumerate([(0.0, C["blue"]), (0.25, C["green"]), (1.0, C["red"])]):
        k = MUS.index(mu)
        a.semilogy(t, np.abs(d[f"V{mu}"]), color=col, lw=1.1, zorder=ps.FIT_ZORDER, label=rf"${mu:g}$")
        a.semilogy(t[::8], np.abs(d["C16"][k, ::8]), "o", color=col, ms=3.0, mfc="none", mew=0.8, zorder=ps.OBSERVATION_ZORDER)
    a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$|C(t)|$"); a.set_xlim(0, 12); a.set_ylim(1e-5, 1.5)
    a.legend(title=r"$\mu/J$", loc="lower left", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2); panel_label(a, "(a)")
    D = 2 ** 9
    for par, col, m in [(0, C["blue"], "o"), (1, C["red"], "s")]:
        ev = d[f"S10_0.25_{par}"][:D]
        b.plot(ev.real, ev.imag, m, color=col, ms=1.4, mfc="none", mew=0.4, zorder=ps.OBSERVATION_ZORDER)
    b.set_xlabel(r"${\rm Re}\,\lambda/J$"); b.set_ylabel(r"${\rm Im}\,\lambda/J$"); panel_label(b, "(b)")
    mus = P["mus"]; G = P["Gamma"]
    c.plot(mus, G, color="k", lw=1.1, zorder=ps.FIT_ZORDER)
    x = np.linspace(0.2, 2.0, 100); c.plot(x, x + 1 / (8 * x), color="0.5", lw=0.8, ls=DASH[1])
    cols = {8: C["blue"], 10: C["green"], 12: C["red"]}; mk = {8: "o", 10: "s", 12: "^"}
    for N in (8, 10, 12):
        c.plot(A["mug"], A[f"go{N}"], mk[N], color=cols[N], ms=3.5, mfc="none", mew=0.8, zorder=ps.OBSERVATION_ZORDER, label=rf"${N}$")
    c.set_xlabel(r"$\mu/J$"); c.set_ylabel(r"$\Gamma/J$"); c.set_xlim(0, 1.05); c.set_ylim(0, 1.3)
    c.legend(title=r"$N$", loc="lower right", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0); panel_label(c, "(c)")
    x = np.linspace(0, 1.05, 50); e.plot(x, 4 * x, color="0.5", lw=0.8, ls=DASH[1])
    e.plot(mus, 2 * G, color="k", lw=1.1, zorder=ps.FIT_ZORDER)
    for N in (8, 10, 12):
        e.plot(A["mug"], A[f"ge{N}"], mk[N], color=cols[N], ms=3.5, mfc="none", mew=0.8, zorder=ps.OBSERVATION_ZORDER)
    e.set_xlabel(r"$\mu/J$"); e.set_ylabel(r"even gap$/J$"); e.set_xlim(0, 1.05); e.set_ylim(0, 2.6); panel_label(e, "(d)")
    ps.save(fig, FIG + "fig_lindblad")


# ---------------------------------------------------------------- SYK chain: exponent at imaginary momentum and front velocities
def fig_chain_vb():
    from scipy.interpolate import interp1d
    d = np.load("../figures/data_chain_vb.npz"); an = np.load("../figures/data_chain_vb_an.npy"); eps = 1 / 6
    D = 2 * np.pi / np.sqrt(2) / 2.852 * eps
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    kap = np.linspace(0, 3.2, 200); s = 1 + 2 * eps * (np.cosh(kap) - 1)
    a.plot(kap, (3 * s - 1) / 2, color="k", lw=1.1, zorder=ps.FIT_ZORDER)
    for T, col in [(0.025, C["red"]), (0.125, C["green"]), (1.0, C["blue"])]:
        l, k = d[f"lam_{T}"], d[f"k_{T}"]; f = interp1d(np.log(k), l, kind="cubic")
        ok = -np.log(s) > np.log(k.min()) + 1e-6
        a.plot(kap[ok], f(-np.log(s[ok])) / (2 * np.pi * T), color=col, lw=1.0, ls=DASH[1], label=rf"${T:g}$")
    a.set_xlabel(r"$\kappa$"); a.set_ylabel(r"$\lambda(i\kappa)/2\pi T$"); a.set_xlim(0, 3.2); a.set_ylim(0, 4.6)
    a.legend(title=r"$T/J$", loc="upper left", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.4); panel_label(a, "(a)")
    T = np.geomspace(0.02, 1.0, 100)
    b.loglog(T, np.sqrt(2 * np.pi * D * T), color="k", lw=1.1, zorder=ps.FIT_ZORDER)
    b.loglog(T, 2.2334 * np.pi * T, color="0.5", lw=0.8, ls=DASH[1])
    b.loglog(an[:, 0], an[:, 2], "o", color=C["red"], ms=3.5, mfc="none", mew=0.8, zorder=ps.OBSERVATION_ZORDER)
    b.loglog(an[:, 0], an[:, 5], "s", color=C["blue"], ms=3.2, mfc="none", mew=0.8, zorder=ps.OBSERVATION_ZORDER)
    b.set_xlabel(r"$T/J$"); b.set_ylabel(r"velocity (sites$\,\cdot J$)"); b.set_ylim(0.05, 3); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_chain_vb")


# ---------------------------------------------------------------- Yukawa-SYK real frequency
def fig_ysyk_realfreq():
    from scipy.special import gamma as Gm, loggamma
    from ysyk_rf_analysis import x_of
    d = np.load("../figures/data_ysyk_realfreq.npz"); R = np.load("../figures/data_ysyk_matsref.npz")
    r = 0.5; x = x_of(r); D = (1 - x) / 2; Tl = 0.0065
    w = d[f"r{r}_w_{Tl}"].astype(float); A = d[f"r{r}_A_{Tl}"].astype(float)
    bf = np.pi * np.interp(0, w, A) * (2 * np.pi * Tl) ** x * Gm(2 * D) / Gm(D) ** 2
    bb = x * np.tan(np.pi * D) / (2 * np.pi) / bf**2
    u = np.linspace(-30, 30, 600)
    Ac = lambda b, Dl, u: b / np.pi * (2 * np.pi) ** (2 * Dl - 1) * np.cosh(u / 2) * np.exp(2 * loggamma(Dl + 1j * u / (2 * np.pi)).real) / Gm(2 * Dl)
    Bc = lambda b, Dl, u: b / np.pi * (2 * np.pi) ** (2 * Dl - 1) * np.sinh(u / 2) * np.exp(2 * loggamma(Dl + 1j * u / (2 * np.pi)).real) / Gm(2 * Dl)
    fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
    a, b, c, e = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    cols = [C["blue"], C["green"], C["red"]]
    a.plot(u, Ac(bf, D, u), color="k", lw=1.1, zorder=ps.FIT_ZORDER)
    b.plot(u, Bc(bb, x, u), color="k", lw=1.1, zorder=ps.FIT_ZORDER)
    for T, col in zip([0.05, 0.018, 0.0065], cols):
        w = d[f"r{r}_w_{T}"].astype(float); A = d[f"r{r}_A_{T}"].astype(float); B = d[f"r{r}_B_{T}"].astype(float)
        sel = np.abs(w / T) < 30; st = max(1, sel.sum() // 60)
        a.plot((w / T)[sel][::st], (T**x * A)[sel][::st], "o", color=col, ms=2.5, mfc="none", mew=0.6, zorder=ps.OBSERVATION_ZORDER, label=rf"${T:g}$")
        b.plot((w / T)[sel][::st], (T**(1 - 2 * x) * B)[sel][::st], "o", color=col, ms=2.5, mfc="none", mew=0.6, zorder=ps.OBSERVATION_ZORDER)
    a.set_xlabel(r"$\omega/T$"); a.set_ylabel(r"$T^{x}A(\omega)$"); a.set_xlim(-30, 30); a.set_ylim(0, 1.0)
    a.legend(title=r"$T/\omega_0$", loc="upper right", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0); panel_label(a, "(a)")
    b.set_xlabel(r"$\Omega/T$"); b.set_ylabel(r"$T^{1-2x}B(\Omega)$"); b.set_xlim(-30, 30); panel_label(b, "(b)")
    for rr, col, mk in [(0.5, C["blue"], "o"), (1.0, C["red"], "s")]:
        Ts = [T for T in d["Ts"] if f"r{rr}_m2_{T}" in d]
        c.loglog(Ts, [d[f"r{rr}_m2_{T}"] for T in Ts], mk, color=col, ms=3.2, mfc="none", mew=0.8, zorder=ps.OBSERVATION_ZORDER)
        m = R[f"r{rr}"]; c.loglog(m[:, 0], m[:, 1], "-", color=col, lw=0.9)
    c.set_xlabel(r"$T/\omega_0$"); c.set_ylabel(r"$m^2/\omega_0^2$"); panel_label(c, "(c)")
    w = d[f"r{r}_w_{Tl}"].astype(float); A = d[f"r{r}_A_{Tl}"].astype(float); sel = w > 0
    e.loglog(w[sel], A[sel], color=C["blue"], lw=1.0)
    ww = np.geomspace(0.03, 0.3, 20)
    A0 = bf / Gm(2 * D)                                              # T = 0 conformal: A = b_f |w|^{2D-1} / Gamma(2D)
    e.loglog(ww, A0 * ww ** (2 * D - 1), color="k", lw=0.9, ls=DASH[1])
    e.set_xlabel(r"$\omega/\omega_0$"); e.set_ylabel(r"$A(\omega)\,\omega_0$"); e.set_xlim(1e-3, 4); panel_label(e, "(d)")
    ps.save(fig, FIG + "fig_ysyk_realfreq")


# ---------------------------------------------------------------- strange metal from spatially random Yukawa coupling
def fig_strange_metal():
    from strange_metal import m2_of_T, Gamma
    d = np.load("../figures/data_strange_metal.npy"); c, Lam = np.pi, 10.0
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for u, col, mk in [(0.3, C["blue"], "o"), (1.0, C["green"], "s"), (3.0, C["red"], "^")]:
        r = d[d[:, 0] == u]
        a.semilogx(r[:, 1], r[:, 4] / r[:, 1], mk + "-", color=col, ms=3.5, mfc="none", mew=0.8, lw=0.7, label=rf"${u:g}$")
        a.semilogx(r[:, 1], r[:, 3] / r[:, 1], mk, color=col, ms=2.0, lw=0.6, ls=DASH[1])
    a.set_xlabel(r"$T$"); a.set_ylabel(r"$\hbar/(\tau T)$"); a.set_ylim(0, 2.8)
    a.legend(title=r"$u$", loc="lower left", frameon=False, fontsize=7, title_fontsize=7, ncol=3, handlelength=1.2); panel_label(a, "(a)")
    xs = np.linspace(-12, 12, 121)
    for T, col in [(0.004, C["blue"]), (0.032, C["red"])]:
        m2 = m2_of_T(T, 1.0, c, Lam); b.plot(xs, Gamma(xs * T, T, m2, c, Lam) / T, color=col, lw=1.0, ls="-" if T < 0.01 else DASH[1], label=rf"${T:g}$")
    b.plot(xs, np.abs(xs) / 4, color="0.5", lw=0.8, ls=":")
    b.set_xlabel(r"$\omega/T$"); b.set_ylabel(r"$\Gamma(\omega)/T$")
    b.legend(title=r"$T$", loc="lower right", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.6); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_strange_metal")


# ---------------------------------------------------------------- Yukawa-SYK superconductor on the real axis
def fig_ysyk_sc_rf():
    d = np.load("../figures/data_ysyk_sc_rf.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for T, col in [(0.008, C["blue"]), (0.011, C["green"]), (0.013, C["red"])]:
        w = d[f"w_{T}"].astype(float); A = d[f"A_{T}"].astype(float); sel = (w > -0.3) & (w < 0.3)
        a.semilogy(w[sel], A[sel], color=col, lw=0.9, label=rf"${T:g}$")
    a.set_xlabel(r"$\omega/\omega_0$"); a.set_ylabel(r"$A(\omega)\,\omega_0$"); a.set_xlim(-0.3, 0.3); a.set_ylim(3e-3, 3e4)
    a.legend(title=r"$T/\omega_0$", loc="upper center", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, ncol=3); panel_label(a, "(a)")
    T = 0.008; w = d[f"w_{T}"].astype(float); sel = (w >= 0) & (w < 0.3)
    b.plot(w[sel], d[f"DRe_{T}"].astype(float)[sel], color=C["blue"], lw=1.0)
    b.plot(w[sel], -d[f"DIm_{T}"].astype(float)[sel], color=C["red"], lw=1.0, ls=DASH[1])
    b.plot(w[sel], w[sel], color="0.6", lw=0.6, ls=":")
    for xv in (0.05287, 3 * 0.05287): b.axvline(xv, color="0.5", lw=0.5, ls=":")
    b.set_xlabel(r"$\omega/\omega_0$"); b.set_ylabel(r"$\Delta(\omega)/\omega_0$"); b.set_xlim(0, 0.3); b.set_ylim(-0.005, 0.08); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_ysyk_sc_rf")


# ---------------------------------------------------------------- Renyi entropy of a subsystem
def fig_renyi():
    L = np.load("../figures/data_renyi.npz"); E = np.load("../figures/data_renyi_ed.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    cols = {2.0: C["blue"], 5.0: C["green"], 10.0: C["red"], 20.0: "0.3"}
    g = np.linspace(0, 1, 50); a.plot(g, g * np.log(2) / 2, color="0.6", lw=0.7, ls=":")
    for bb, col in cols.items():
        r = L[f"b{bb}"]; a.plot(r[:, 0], r[:, 1], color=col, lw=1.0, label=rf"${bb:g}$")
    for ib, bb in enumerate(E["betas"]):
        if bb not in cols: continue
        S = E["S24"][:, ib, :] / 24; gg = 2 * np.arange(S.shape[1]) / 24
        a.plot(gg, S.mean(0), "o", color=cols[bb], ms=3.0, mfc="none", mew=0.8, zorder=ps.OBSERVATION_ZORDER)
    a.set_xlabel(r"$\gamma$"); a.set_ylabel(r"$S_2/N$"); a.set_xlim(0, 1); a.set_ylim(0, 0.36)
    a.legend(title=r"$\beta J$", loc="lower right", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, ncol=2); panel_label(a, "(a)")
    bs = np.array([1.0, 2.0, 5.0, 10.0, 20.0]); cs = np.array([float(L[f"c{x}"]) for x in bs])
    b.loglog(bs, cs, "o-", color=C["red"], ms=3.5, mfc="none", mew=0.8, lw=0.8)
    x = np.geomspace(0.5, 4, 20); b.loglog(x, x**2 / 64, color="0.5", lw=0.8, ls=DASH[1])
    b.set_xlabel(r"$\beta J$"); b.set_ylabel(r"$c(\beta)$"); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_renyi")


# ---------------------------------------------------------------- N=2 SYK BPS gap
def fig_susy_gap():
    r = np.load("../figures/data_susy_gap.npy")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for par, col, mk, lab in [(0, C["blue"], "o", "even $n$"), (1, C["red"], "s", "odd $n$")]:
        ns = [n for n in range(6, 16) if n % 2 == par]
        m = np.array([r[r[:, 0] == n][:, 2].mean() for n in ns]); e = np.array([r[r[:, 0] == n][:, 2].std() / np.sqrt((r[:, 0] == n).sum()) for n in ns])
        a.errorbar(ns, m, yerr=e, fmt=mk + "-", color=col, ms=3.5, mfc="none", mew=0.8, lw=0.7, capsize=1.5, label=lab)
        b.errorbar(ns, np.array(ns) * m, yerr=np.array(ns) * e, fmt=mk + "-", color=col, ms=3.5, mfc="none", mew=0.8, lw=0.7, capsize=1.5)
    a.set_yscale("log"); a.set_xlabel(r"$n$"); a.set_ylabel(r"$E_{\rm gap}/J$")
    a.legend(loc="upper right", frameon=False, fontsize=7, handlelength=1.4); panel_label(a, "(a)")
    b.set_xlabel(r"$n$"); b.set_ylabel(r"$n\,E_{\rm gap}/J$"); b.set_ylim(0, 7.2); panel_label(b, "(b)")
    ps.save(fig, FIG + "fig_susy_gap")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        globals()[sys.argv[1]](); sys.exit()
    fig_sd(); fig_thermo(); fig_chaos(); fig_finiteN(); fig_realfreq()
    print("figures written")
