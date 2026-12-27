"""c_eph_figs.py -- figures of the electron-phonon SYK chapter from the data of c_eph_normal.py, c_eph_tc.py, c_eph_gap.py."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import publication_style as ps

ps.apply_style(); C, DASH = ps.C, ps.DASH
cols = [C["blue"], C["red"], C["green"], "0.35", "#9467bd", "#8c564b", "#e377c2"]
mk = ["o", "s", "^", "D", "v", "<", ">"]


def u_imp(T, g):
    b = 8 * g / (3 * np.pi * np.sqrt(T))
    return ((np.sqrt(b * b + 4) - b) / 2) ** 2


def fig_normal():
    d = np.load("../figures/data_c_eph_normal.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.7), layout="constrained")
    for i, g in enumerate([0.25, 0.5, 1.0, 2.0, 4.0, 8.0]):
        r = d[f"g{g}"]
        a.loglog(r[:, 0], r[:, 1], color=cols[i], lw=1.0, label=f"${g:g}$")
        if g >= 4:
            T = r[:, 0]; m = (T > 0.05 / g ** 2) & (T < 0.5 * g ** 2)
            a.loglog(T[m], u_imp(T[m], g), color=cols[i], lw=0.8, ls=DASH[1])
            a.loglog(T[m], (np.pi / 4) ** 2 * T[m] / g ** 2, color=cols[i], lw=0.6, ls=":")
    a.set_xlabel(r"$T/\omega_0$"); a.set_ylabel(r"$\omega_r^2/\omega_0^2$"); a.set_title("(a)", loc="left", pad=3)
    a.set_ylim(1e-4, 2); a.set_xlim(3e-3, 1e3)
    for i, g in enumerate([0.125, 0.25, 0.5]):
        r = d[f"g{g}"]
        b.loglog(r[:, 0] / g ** 2, r[:, 1], mk[i], color=cols[i], ms=3.0, mfc="none", mew=0.7, label=f"${g:g}$")
    x = np.geomspace(0.02, 0.12, 10)
    r = d["g0.5"]; y0 = np.interp(np.log(0.02), np.log(r[::-1, 0] / 0.25), r[::-1, 1])
    b.loglog(x, 1.5 * y0 * (x / 0.02) ** 0.6815, color="k", lw=0.8, ls=DASH[1])
    x = np.geomspace(1.0, 60, 20); b.loglog(x, 1 - 1 / (2 * x), color="k", lw=0.6, ls=":")
    b.axvline(0.164, color="0.6", lw=0.6)
    b.text(0.19, 0.035, r"$T_c$", fontsize=7, color="0.4")
    b.set_xlabel(r"$T/(g^2\omega_0)$"); b.set_ylabel(r"$\omega_r^2/\omega_0^2$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$g$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="lower right")
    ps.save(fig, "../figures/fig_c_eph_normal")


def fig_tc():
    d = np.load("../figures/data_c_eph_tc.npz")
    g, Tc, wr2 = d["g"], d["Tc"], d["wr2"]; Tinf = float(d["Tc_inf"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    a.semilogx(g, Tc, "o", color=C["blue"], ms=3.5, mfc="none", mew=0.8)
    x = np.geomspace(0.08, 0.6, 50); a.semilogx(x, 0.164 * x ** 2, color=C["red"], lw=0.8, ls=DASH[1], label=r"$0.164\,g^2$")
    a.axhline(Tinf, color=C["green"], lw=0.8, ls=":", label=r"$0.1827\sqrt{3/8}$")
    a.set_xlabel(r"$g$"); a.set_ylabel(r"$T_c/\omega_0$"); a.set_title("(a)", loc="left", pad=3); a.set_ylim(0, 0.125)
    b.loglog(g, wr2, "s", color=C["blue"], ms=3.5, mfc="none", mew=0.8, label=r"numerics")
    m = g >= 1.4
    b.loglog(g[m], (3 * np.pi / 8) ** 2 * Tc[m] / g[m] ** 2, color=C["red"], lw=0.8, ls=DASH[1], label=r"$(3\pi/8)^2T_c/g^2$")
    b.axhline(0.150, color=C["green"], lw=0.8, ls=":", label=r"$g\to0$")
    b.set_xlabel(r"$g$"); b.set_ylabel(r"$\omega_r^2(T_c)/\omega_0^2$"); b.set_title("(b)", loc="left", pad=3)
    ps.save(fig, "../figures/fig_c_eph_tc")


def fig_gap():
    d = np.load("../figures/data_c_eph_gap.npz")
    t = np.load("../figures/data_c_eph_tc.npz"); Tcs = dict(zip(np.round(t["g"], 3), t["Tc"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for i, g in enumerate([0.5, 1.0, 2.0, 4.0, 8.0]):
        r = d[f"rows_{g}"]; r = r[r[:, 7] < 1e-8]; Tc = Tcs[g]
        a.plot(r[:, 0], r[:, 2] / Tc, mk[i] + "-", color=cols[i], ms=3.0, mfc="none", mew=0.7, lw=0.7, label=f"${g:g}$")
        gf = d[f"gapfun_{g}"]
        b.semilogx(gf[0], gf[1] / gf[1][0], color=cols[i], lw=0.9, label=f"${g:g}$")
    g2 = d["gamma2"]
    a.plot(np.r_[1.0, g2[0]], np.r_[0.0, g2[1]] / 0.18272625, color="k", lw=0.8, ls=DASH[1], label=r"$\gamma=2$")
    x = np.linspace(0.0, 1, 200)
    a.set_xlabel(r"$T/T_c$"); a.set_ylabel(r"$\Delta(\pi T)/T_c$"); a.set_title("(a)", loc="left", pad=3); a.set_xlim(0, 1.02); a.set_ylim(0, 4.6)
    a.legend(title=r"$g$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, ncol=2, loc="lower left", columnspacing=0.5, handletextpad=0.3, borderaxespad=0.2)
    b.set_xlabel(r"$\omega_n/\omega_0$"); b.set_ylabel(r"$\Delta(\omega_n)/\Delta(\pi T)$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$g$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="lower left")
    ps.save(fig, "../figures/fig_c_eph_gap")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["normal", "tc", "gap"]
    for w in which:
        {"normal": fig_normal, "tc": fig_tc, "gap": fig_gap}[w]()
