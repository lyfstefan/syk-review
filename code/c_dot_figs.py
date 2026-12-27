"""Figures of the quantum-dot chapter: python c_dot_figs.py   (needs data_c_dot_scan.npz and data_c_dot_cb.npz)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import publication_style as ps
from scipy.special import gamma
from c_dot_solver import E_of_Q
from c_dot_checks import Phi
from c_dot_cb import ratio_conf

ps.apply_style(); C, DASH = ps.C, ps.DASH
d = np.load("../figures/data_c_dot_scan.npz")
v = d["vgrid"]


def fig_tunnel():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    vv = np.linspace(-30, 30, 121)
    for Q, col in ((0.0, C["blue"]), (0.2, C["red"])):
        E = E_of_Q(Q); p0 = Phi(0, 0.25, E)
        a.plot(vv, [Phi(x, 0.25, E) / p0 for x in vv], color=col, lw=1.0, label=r"$%g$" % Q)
        r = d["fixQ_%g" % Q]; G = d["fixQ_%g_Gv" % Q]
        for T, mk in ((0.0025, "o"), (0.01, "s")):
            k = int(np.argmin(np.abs(r[:, 1] - T))); sel = (np.abs(v) <= 30) & (np.arange(len(v)) % 4 == 0)
            a.plot(v[sel], G[k][sel] / G[k][len(v) // 2], mk, color=col, ms=3.2, mfc="none", mew=0.7)
    a.set_xlabel(r"$eV/T$"); a.set_ylabel(r"$\mathcal{G}(V,T)/\mathcal{G}(0,T)$"); a.set_title("(a)", loc="left", pad=3)
    a.legend(title=r"$\mathcal{Q}$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="upper right")
    vp = np.linspace(0.5, 40, 80)
    for Q, col in ((0.1, C["green"]), (0.2, C["red"])):
        E = E_of_Q(Q)
        b.plot(vp, [Phi(x, 0.25, E) / Phi(-x, 0.25, E) for x in vp], color=col, lw=1.0, label=r"$%g$" % Q)
        b.axhline(np.exp(2 * np.pi * E), color=col, lw=0.7, ls=DASH[2])
        r = d["fixQ_%g" % Q]; G = d["fixQ_%g_Gv" % Q]; i0 = len(v) // 2
        for T, mk in ((0.0025, "o"), (0.01, "s")):
            k = int(np.argmin(np.abs(r[:, 1] - T))); idx = np.arange(i0 + 2, len(v), 4)
            b.plot(v[idx], G[k][idx] / G[k][2 * i0 - idx], mk, color=col, ms=3.2, mfc="none", mew=0.7)
    b.set_xlabel(r"$eV/T$"); b.set_ylabel(r"$\mathcal{G}(V)/\mathcal{G}(-V)$"); b.set_title("(b)", loc="left", pad=3)
    b.set_ylim(0.3, 1.25)
    b.legend(title=r"$\mathcal{Q}$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="upper right", ncol=2, columnspacing=0.8)
    ps.save(fig, "../figures/fig_c_dot_tunnel")


def fig_coh():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    Gam = 0.1; Ec = Gam**2; r = d["lead_G0.1_Q0"]; sp = d["lead_G0.1_Q0_spec"]; w = d["wspec"]
    sel = np.abs(w) <= 40 * Ec
    for t, col in ((0.0316, C["blue"]), (1.0, C["green"]), (10.0, C["red"])):
        k = int(np.argmin(np.abs(r[:, 2] / Ec - t)))
        a.plot(w[sel] / Ec, np.pi * Gam * sp[k][sel], color=col, lw=1.0, label=r"$%g$" % (round(r[k, 2] / Ec, 2)))
    ww = np.linspace(1.5, 40, 100) * Ec
    conf = np.pi * Gam / (np.sqrt(np.pi) * (4 * np.pi) ** 0.25 * np.sqrt(ww))
    a.plot(ww / Ec, conf, color=C["black"], lw=0.8, ls=DASH[1]); a.plot(-ww / Ec, conf, color=C["black"], lw=0.8, ls=DASH[1])
    a.set_ylim(0, 1.6)
    a.set_xlabel(r"$\omega J/\Gamma^2$"); a.set_ylabel(r"$\pi\Gamma A(\omega)$"); a.set_title("(a)", loc="left", pad=3)
    a.legend(title=r"$TJ/\Gamma^2$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="upper right")
    for Gam, col, mk in ((0.05, C["blue"], "o"), (0.1, C["green"], "s"), (0.2, C["red"], "^")):
        r = d["lead_G%g_Q0" % Gam]; t = r[:, 2] / Gam**2
        b.plot(t, np.pi * Gam * r[:, 6], mk, color=col, ms=3.5, mfc="none", mew=0.8, label=r"$%g$" % Gam)
    tt = np.logspace(-1.6, 2.4, 50)
    b.plot(tt[tt > 0.8], gamma(0.75) ** 2 / np.pi**0.25 / np.sqrt(tt[tt > 0.8]), color=C["black"], lw=0.8, ls=DASH[1])
    b.plot(tt[tt < 0.6], 1 - 1.04 * tt[tt < 0.6] ** 2, color=C["black"], lw=0.8, ls=DASH[2])
    b.set_xscale("log"); b.set_yscale("log"); b.set_ylim(0.06, 1.6)
    b.set_xlabel(r"$TJ/\Gamma^2$"); b.set_ylabel(r"$\mathcal{G}/\mathcal{G}_0$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$\Gamma/J$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="lower left")
    ps.save(fig, "../figures/fig_c_dot_coh")


def fig_thermo():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for Q, col in ((0.05, C["blue"]), (0.1, C["green"]), (0.2, C["red"])):
        r = d["fixQ_%g" % Q]; T = r[:, 1]; E = E_of_Q(Q)
        a.plot(T, -r[:, 8] / (T * r[:, 7]), "o-", color=col, ms=3.0, mfc="none", mew=0.7, lw=0.8, label=r"$%g$" % Q)
        a.plot(T, -r[:, 11] / (T * r[:, 10]), "s", color=col, ms=2.6, mfc="none", mew=0.6)
        a.plot([2e-3, 3e-2], [-4 * np.pi * E / 3] * 2, color=col, lw=0.8, ls=DASH[1])
        a.plot([2e-3, 3e-2], [-2 * np.pi * E] * 2, color=col, lw=0.8, ls=DASH[2])
        a.plot([1.0, 5.0], [np.log((1 + 2 * Q) / (1 - 2 * Q))] * 2, color=col, lw=0.8, ls=DASH[3])
    a.set_xscale("log"); a.set_xlabel(r"$T/J$"); a.set_ylabel(r"$S\;[k_B/e]$"); a.set_title("(a)", loc="left", pad=3)
    a.set_ylim(0, 1.75); a.set_xticks([1e-2, 1e0])
    a.legend(title=r"$\mathcal{Q}$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="upper left", labelspacing=0.15, handletextpad=0.4)
    Gam = 0.1
    for Q, col in ((0.1, C["green"]), (0.2, C["red"])):
        r = d["lead_G0.1_Q%g" % Q]; T = r[:, 2]; E = E_of_Q(Q)
        b.plot(T, -r[:, 7] / (T * r[:, 6]), "o", color=col, ms=3.3, mfc="none", mew=0.8, label=r"$%g$" % Q)
        r0 = d["fixQ_%g" % Q]; T0 = r0[:, 1]; s0 = T0 <= 0.6
        b.plot(T0[s0], -r0[s0, 8] / (T0[s0] * r0[s0, 7]), color=col, lw=0.9)
        Tm = np.array([2.5e-4, 4e-3]); Z = r[-1, 9]
        b.plot(Tm, np.pi**2 / 3 * Tm * np.sin(2 * np.pi * Q) / (Z * Gam), color=col, lw=0.8, ls=DASH[1])
        b.axhline(-4 * np.pi * E / 3, color=col, lw=0.7, ls=DASH[2])
    b.axvline(Gam**2, color=C["gray"], lw=0.6, ls=DASH[2])
    b.set_xscale("log"); b.set_yscale("log"); b.set_ylim(0.015, 1.2); b.set_xlim(2e-4, 0.8); b.set_xticks([1e-3, 1e-1])
    b.set_xlabel(r"$T/J$"); b.set_ylabel(r"$S\;[k_B/e]$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$\mathcal{Q}$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="lower right")
    ps.save(fig, "../figures/fig_c_dot_thermo")


def fig_cb():
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    ng = np.linspace(-0.5, 1.5, 401)
    for t, col in ((0.1, C["blue"]), (0.3, C["green"]), (1.0, C["red"])):
        a.plot(ng, ratio_conf(ng, t, 0.75), color=col, lw=1.0, label=r"$%g$" % t)
        a.plot(ng, ratio_conf(ng, t, 1.0), color=col, lw=0.8, ls=DASH[1])
    a.set_xlabel(r"$n_g$"); a.set_ylabel(r"$\mathcal{G}/\mathcal{G}_\infty$"); a.set_title("(a)", loc="left", pad=3); a.set_ylim(0, 1.5)
    a.legend(title=r"$T/E_C$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="upper left", labelspacing=0.15, handletextpad=0.4)
    c = np.load("../figures/data_c_dot_cb.npz"); ngs = c["ngs"]; ged = c["ged"]; gln = c["gln"]
    gm = ged.mean(axis=0); ge = ged.std(axis=0) / np.sqrt(ged.shape[0])
    for k, (T, col) in enumerate(zip(c["Ts"], (C["blue"], C["green"], C["red"]))):
        rr = ged[:, k, 1] / ged[:, k, 0]; rm = rr.mean(axis=0); re = rr.std(axis=0) / np.sqrt(ged.shape[0])
        b.errorbar(ngs[::2], rm[::2], yerr=re[::2], fmt="o", color=col, ms=3.2, mfc="none", mew=0.7, lw=0.6, label=r"$%g$" % T)
        b.plot(ngs, gln[k, 1] / gln[k, 0], color=col, lw=1.0)
    b.set_ylim(0, 1.5); b.set_xlabel(r"$n_g$"); b.set_ylabel(r"$g(E_g)/g(0)$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$T/J$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="upper left", labelspacing=0.15, handletextpad=0.4)
    ps.save(fig, "../figures/fig_c_dot_cb")


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["tunnel", "coh", "thermo", "cb"]
    for name in todo:
        globals()["fig_" + name]()
        print("made", name)
