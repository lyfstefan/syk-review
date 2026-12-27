"""Figures of the chapter "SYK coupled to a bath" (data from c_bath_flux.py and c_bath_runs.py)."""
import sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import publication_style as ps

ps.apply_style(); C, DASH = ps.C, ps.DASH
R = lambda nm: np.load("../figures/data_c_bath_run_%s.npz" % nm)


def fig_flux():
    d = np.load("../figures/data_c_bath_flux.npz")
    T = d["T"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for p, col, lab in [(3, "blue", r"$\psi\chi\chi\chi$"), (1, "red", r"$\psi\chi$")]:
        a.plot(T[1:], -d["P0_p%d" % p][1:], "o", color=C[col], ms=3.5, mfc="none", mew=0.8, label=lab)
        a.plot(T[1:], -d["P0c_p%d" % p][1:], color=C[col], lw=1.0, dashes=DASH[1][1])
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel(r"$T/J$"); a.set_ylabel(r"$-J\dot E_S/(NV^2)$"); a.set_title("(a)", loc="left", pad=3)
    for p, col in [(3, "blue"), (1, "red")]:
        b.plot(T, d["g_ex_p%d" % p] / d["g_cf_p%d" % p], "o", color=C[col], ms=3.5, mfc="none", mew=0.8)
    b.plot(T, d["g_ex_p3"] / d["Cv"] / (np.pi**2 / 16 / 0.396), "s", color=C["green"], ms=3.2, mfc="none", mew=0.8)
    b.axhline(1.0, color=C["gray"], lw=0.6, dashes=DASH[2][1])
    b.set_xlim(0, 0.31); b.set_ylim(0.2, 1.08)
    b.set_xlabel(r"$T/J$"); b.set_ylabel(r"ratio to conformal"); b.set_title("(b)", loc="left", pad=3)
    ps.save(fig, "../figures/fig_c_bath_flux")


def fig_kb():
    fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
    cols = ["blue", "green", "red"]
    for a, names, tit in [(ax[0, 0], ["c1", "c2", "c3"], "(a)"), (ax[0, 1], ["h1", "h2", "h3"], "(b)")]:
        for nm, col in zip(names, cols):
            d = R(nm); V2 = d["par"][2]
            a.plot(d["tc"][::3], d["Tfdt"][::3], "o", color=C[col], ms=2.6, mfc="none", mew=0.7, label=r"$%.2f$" % V2)
            m = d["t"] >= 4
            a.plot(d["t"][m], d["TE"][m], color=C[col], lw=0.9)
            a.plot(d["t"], d["Tq_dr0"], color=C[col], lw=0.9, dashes=DASH[1][1])
        a.set_xlim(0, 200); a.set_ylim(0.035, 0.27 if tit == "(a)" else 0.215); a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$T_{\rm eff}/J$"); a.set_title(tit, loc="left", pad=3)
        a.legend(title=r"$V^2/J^2$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2)
    a = ax[1, 0]
    for nm, col in zip(["c1", "c2", "c3"], cols):
        d = R(nm); V2 = d["par"][2]
        m = d["t"] <= 12
        a.plot(d["t"][m], (d["ES"][m] - d["ES"][0]) / V2 * 100, color=C[col], lw=1.0)
    d = R("c1"); tt = np.linspace(0, 1.6, 50)
    a.plot(tt, -0.5 * d["ES"][0] * tt**2 * 100, color=C["black"], lw=0.8, dashes=DASH[2][1])
    a.axhline(0, color=C["gray"], lw=0.5)
    a.set_xlabel(r"$Jt$"); a.set_ylabel(r"$10^2\,J[E_S(t)-E_S(0)]/(NV^2)$"); a.set_title("(c)", loc="left", pad=3)
    a = ax[1, 1]
    for nm, col in [("c1", "blue"), ("c2", "green"), ("l1", "orange")]:
        d = R(nm); V2 = d["par"][2]
        m = d["tc"] >= 10
        P = np.interp(d["tc"][m], d["t"], np.nan_to_num(d["P"]))
        a.plot(d["Tfdt"][m][::2], -P[::2] / V2 * 1e3, "o", color=C[col], ms=2.6, mfc="none", mew=0.7)
        a.plot(d["tabT"], -d["tabP0"] / V2 * 1e3, color=C[col], lw=0.9)
    Tt = np.linspace(0.03, 0.2, 100)
    a.plot(Tt, np.pi**2 / 32 * (Tt**2 - 0.05**2) * 1e3, color=C["black"], lw=0.8, dashes=DASH[1][1])
    a.set_xlim(0.03, 0.2); a.set_ylim(0, 7.5)
    a.set_xlabel(r"$T_{\rm eff}/J$"); a.set_ylabel(r"$-10^3\,J\dot E_S/(NV^2)$"); a.set_title("(d)", loc="left", pad=3)
    ps.save(fig, "../figures/fig_c_bath_kb")


def fig_final():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(ps.width(2), 2.3), layout="constrained")
    for nm, col in [("c2", "green"), ("c3", "red")]:
        d = R(nm); TB = d["par"][1]
        i10 = np.argmin(np.abs(d["t"] - 10)); j10 = np.argmin(np.abs(d["tc"] - 10)); m = d["t"] >= 10
        a.plot(d["t"][m], np.abs(d["P"][m]) / np.abs(d["P"][i10]), color=C[col], lw=1.0)
        a.plot(d["tc"][j10:], np.abs(d["Tfdt"][j10:] - TB) / np.abs(d["Tfdt"][j10] - TB), "o", color=C[col], ms=2.4, mfc="none", mew=0.7)
    a.set_yscale("log"); a.set_xlim(0, 110); a.set_ylim(1e-3, 2)
    a.set_xlabel(r"$Jt$"); a.set_ylabel(r"normalized deviation"); a.set_title("(a)", loc="left", pad=3)
    d = R("c3"); h = d["par"][5]; s = np.arange(len(d["Gend"])) * h
    b.plot(s[::8], d["Gend"].real[::8], "o", color=C["blue"], ms=2.6, mfc="none", mew=0.7)
    b.plot(s[::8], d["Gend"].imag[::8], "s", color=C["red"], ms=2.6, mfc="none", mew=0.7)
    b.plot(s, d["Gfin"].real, color=C["blue"], lw=0.9); b.plot(s, d["Gfin"].imag, color=C["red"], lw=0.9)
    b.set_xlim(0, 30); b.set_xlabel(r"$Js$"); b.set_ylabel(r"$G^>(t_{\rm end},t_{\rm end}-s)$"); b.set_title("(b)", loc="left", pad=3)
    for nm, col in [("b0", "blue"), ("b1", "green")]:
        d = R(nm); V2 = d["par"][2]
        c.plot(d["tc"][::4], d["Tfdt"][::4], "o", color=C[col], ms=2.6, mfc="none", mew=0.7, label=r"$%g$" % (V2 * 1e3))
        c.plot(d["t"], d["TE"], color=C[col], lw=0.9)
        c.plot(d["t"], d["Tq_dr0"], color=C[col], lw=0.9, dashes=DASH[1][1])
    c.set_xlim(0, 220); c.set_ylim(0.04, 0.29); c.set_xlabel(r"$Jt$"); c.set_ylabel(r"$T_{\rm eff}/J$"); c.set_title("(c)", loc="left", pad=3)
    c.legend(title=r"$10^3V^2/J^2$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="upper right")
    ps.save(fig, "../figures/fig_c_bath_final")


if __name__ == "__main__":
    which = sys.argv[1:] or ["flux", "kb", "final"]
    for w in which:
        {"flux": fig_flux, "kb": fig_kb, "final": fig_final}[w]()
