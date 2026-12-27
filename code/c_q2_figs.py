"""Figures of the q=2 chapter (prefix c_q2). Reads ../figures/data_c_q2_*.npz written by c_q2_spectrum.py, c_q2_levels.py,
c_q2_sff.py, c_q2_dyn.py, c_q2_ent.py and, for the q=4 comparison curves, data_ed_sff.npz and data_eth.npz of the review."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.special import j1
import publication_style as ps
ps.apply_style(); C, DASH = ps.C, ps.DASH
F = "../figures/"


def fig_spectrum():
    d = np.load(F + "data_c_q2_spectrum.npz"); l = np.load(F + "data_c_q2_levels.npz")
    fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained"); (a, b), (c, e) = ax
    cen = 0.5 * (d["edges16"][1:] + d["edges16"][:-1])
    a.plot(cen[::3], d["hist16"][::3], "o", color=C["red"], ms=3, mfc="none", mew=0.7)
    a.plot(d["eps16"], d["rho16"], color=C["blue"], lw=1.0)
    a.plot(d["eps16"], d["semi16"], color=C["black"], lw=0.8, ls=DASH[1])
    a.set_xlabel(r"$\varepsilon/J$"); a.set_ylabel(r"$\rho(\varepsilon)J$"); a.set_xlim(0, 2.5); a.set_ylim(0, 11.5); a.set_title("(a)", loc="left", pad=3)
    E0 = float(l["dos_E0"]); m = l["dos"] > 0
    b.semilogy(l["dos_E"][m][::3] / abs(E0), l["dos"][m][::3], "o", color=C["red"], ms=3, mfc="none", mew=0.7)
    ms = np.abs(l["dos_Eb"]) < 0.985 * abs(E0)
    b.semilogy(l["dos_Eb"][ms] / abs(E0), l["dos_saddle"][ms], color=C["blue"], lw=1.0)
    b.semilogy(l["dos_E"] / abs(E0), l["dos_gauss"], color=C["black"], lw=0.8, ls=DASH[1])
    b.set_xlim(-1.02, 1.02); b.set_ylim(0.5, 1e6); b.set_xlabel(r"$E/|E_0|$"); b.set_ylabel(r"$\rho_{\rm mb}(E)J$"); b.set_title("(b)", loc="left", pad=3)
    r = np.linspace(0, 1, 200)
    c.errorbar(l["r40_c"], l["r40_hist"], yerr=l["r40_err"], fmt="o", color=C["red"], ms=3, mfc="none", mew=0.7, lw=0.6)
    c.plot(r, 2 / (1 + r) ** 2, color=C["red"], lw=0.9)
    rc = (np.arange(40) + 0.5) / 40
    c.plot(rc[::2], l["rsp_hist"][::2], "s", color=C["blue"], ms=3, mfc="none", mew=0.7)
    c.plot(r, 2 * (81 * np.sqrt(3) / (4 * np.pi)) * (r + r * r) ** 2 / (1 + r + r * r) ** 4, color=C["blue"], lw=0.9)
    c.plot(r, 2 * (27 / 8) * (r + r * r) / (1 + r + r * r) ** 2.5, color=C["gray"], lw=0.8, ls=DASH[1])
    c.set_xlabel(r"$\tilde r$"); c.set_ylabel(r"$P(\tilde r)$"); c.set_ylim(0, 2.2); c.set_title("(c)", loc="left", pad=3)
    e.errorbar(l["Ns"], l["rmean"], yerr=l["rerr"], fmt="o", color=C["red"], ms=3.5, mfc="none", mew=0.8, lw=0.7)
    e.axhline(2 * np.log(2) - 1, color=C["black"], lw=0.8, ls=DASH[1])
    e.set_xlabel(r"$N$"); e.set_ylabel(r"$\langle\tilde r\rangle$"); e.set_ylim(0.36, 0.48); e.set_title("(d)", loc="left", pad=3)
    ps.save(fig, F + "fig_c_q2_spectrum")


def fig_sff():
    d = np.load(F + "data_c_q2_sff.npz"); q4 = np.load(F + "data_ed_sff.npz")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(ps.width(2), 2.4), layout="constrained")
    N = 400; t = d["t400"]
    a.semilogx(t, d["ld400"], color=C["blue"], lw=1.0)
    a.semilogx(t, d["pred400"], color=C["red"], lw=0.9, ls=DASH[1])
    a.semilogx(t, d["ns400"], color=C["gray"], lw=0.8, ls=DASH[2])
    a.axhline(N / 2 * np.log(2), color=C["black"], lw=0.6, ls=DASH[2])
    a.set_xlim(0.5, 1040); a.set_ylim(-60, 160); a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$\log\langle|Z(it)|^2\rangle$"); a.set_title("(a)", loc="left", pad=3)
    for N, col in ((100, "green"), (200, "orange"), (400, "blue")):
        t = d[f"t{N}"]; m = t > 3
        b.plot(t[m] / N, (d[f"ld{N}"][m] - N / 2 * np.log(2)) / N, color=C[col], lw=1.0, label=rf"${N}$")
    t = d["t400"]; m = t > 3
    b.plot(t[m] / 400, (d["pred400"][m] - d["ns400"][m] - 200 * np.log(2)) / 400, color=C["black"], lw=0.8, ls=DASH[1])
    b.set_xlabel(r"$Jt/N$"); b.set_ylabel(r"$N^{-1}\log[\langle|Z|^2\rangle/2^{N/2}]$"); b.set_xlim(0, 2.5); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$N$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="lower right")
    c.loglog(q4["t"], q4["g"], color=C["red"], lw=0.8)
    c.loglog(d["t24"], d["g24"], color=C["blue"], lw=1.0)
    c.loglog([d["t24"][-1], q4["t"].max()], [1 / 2048, 1 / 2048], color=C["blue"], lw=1.0)
    c.axhline(1 / 2048, color=C["black"], lw=0.6, ls=DASH[2])
    c.set_xlabel(r"$Jt$"); c.set_ylabel(r"$g(t)$"); c.set_xlim(0.1, max(q4["t"].max(), 400)); c.set_ylim(1e-7, 2); c.set_title("(c)", loc="left", pad=3)
    ps.save(fig, F + "fig_c_q2_sff")


def fig_dyn():
    d = np.load(F + "data_c_q2_dyn.npz"); en = np.load(F + "data_c_q2_ent.npz"); q4 = np.load(F + "data_eth.npz")
    fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained"); (a, b), (c, e) = ax
    t = d["t"]
    a.loglog(t, np.abs(d["C400"]), color=C["light"], lw=0.6)
    a.loglog(t, np.abs(d["C64"]), color=C["red"], lw=0.9)
    a.loglog(t, np.abs(d["Cinf"]), color=C["blue"], lw=0.9)
    a.loglog(t, 1 / (np.sqrt(np.pi) * t ** 1.5), color=C["black"], lw=0.7, ls=DASH[1])
    a.set_xlim(0.3, 400); a.set_ylim(1e-6, 2); a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$|C(t)|$"); a.set_title("(a)", loc="left", pad=3)
    tb = d["tb"]
    for key, col, lab in (("G0", "blue", r"$0$"), ("G005", "green", r"$0.05$"), ("G02", "orange", r"$0.2$")):
        b.loglog(tb, 2 * np.abs(d[key]), color=C[col], lw=0.9, label=lab)
    b.loglog(tb, 2 / (np.pi * tb), color=C["black"], lw=0.7, ls=DASH[2])
    b.loglog(tb, 1 / (np.sqrt(np.pi) * tb ** 1.5), color=C["black"], lw=0.7, ls=DASH[1])
    b.set_xlim(0.3, 300); b.set_ylim(1e-6, 2); b.set_xlabel(r"$Jt$"); b.set_ylabel(r"$2|G^>(t)|$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$T/J$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="lower left")
    tc = d["tc"]; tt = np.linspace(1e-3, 6, 400)
    c.plot(tc, 32 * d["off32"], "o", color=C["green"], ms=3, mfc="none", mew=0.7, label=r"$32$")
    c.plot(tc, 128 * d["off128"], "s", color=C["red"], ms=3, mfc="none", mew=0.7, label=r"$128$")
    c.plot(tt, 1 - (j1(2 * tt) / tt) ** 2, color=C["blue"], lw=1.0)
    c.set_xlim(0, 6); c.set_ylim(0, 1.15); c.set_xlabel(r"$Jt$"); c.set_ylabel(r"$N\,\overline{U_{ij}(t)^2}$"); c.set_title("(c)", loc="left", pad=3)
    c.legend(title=r"$N$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="lower right")
    tab = en["tab"]; f = np.linspace(1e-4, 0.5, 200)
    e.plot(f, f / 2 * (np.log(2) - 1 - (1 - f) / f * np.log1p(-f)), color=C["blue"], lw=1.0)
    e.plot(f, f / 2 * np.log(2), color=C["black"], lw=0.8, ls=DASH[1])
    for N, mk, col in ((32, "o", "green"), (128, "s", "red")):
        m = tab[:, 0] == N
        e.plot(tab[m, 1] / N, tab[m, 4] / N, mk, color=C[col], ms=3, mfc="none", mew=0.7)
    nA = np.arange(1, 7)
    e.plot(nA / 12, q4["S24"][:6] / 24, "^", color=C["black"], ms=3.5, mfc="none", mew=0.8)
    e.set_xlim(0, 0.52); e.set_ylim(0, 0.19); e.set_xlabel(r"$f=N_A/N$"); e.set_ylabel(r"$S_A/N$"); e.set_title("(d)", loc="left", pad=3)
    ps.save(fig, F + "fig_c_q2_dyn")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["spectrum", "sff", "dyn"]
    if "spectrum" in which: fig_spectrum()
    if "sff" in which: fig_sff()
    if "dyn" in which: fig_dyn()
