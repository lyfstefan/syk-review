"""Figures of the c_fock chapter (mass-deformed SYK in Fock space). Run after c_fock_scan.py, c_fock_sff.py, c_fock_analysis.py."""
import os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import publication_style as ps
ps.apply_style(); C, DASH = ps.C, ps.DASH
FIG = "../figures/"
R_GUE, R_POI = 0.5996, 2 * np.log(2) - 1
NS = [N for N in (16, 18, 20, 22, 24, 26) if os.path.exists(FIG + "data_c_fock_scan_N%d.npz" % N)]
dat = {N: np.load(FIG + "data_c_fock_scan_N%d.npz" % N) for N in NS}
COL = {16: C["blue"], 18: C["green"], 20: C["orange"], 22: C["red"], 24: C["purple"], 26: C["black"]}
MK = {16: "s", 18: "^", 20: "v", 22: "o", 24: "D", 26: "x"}


def fig_r():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(ps.width(2), 2.4), layout="constrained")
    for N in NS:
        d = dat[N]; k = d["kappa"]; r = d["r_mid"].mean(0); D = 2 ** (N // 2 - 1)
        kw = dict(color=COL[N], ms=2.6, mfc="none", mew=0.6, lw=0.6)
        a.semilogx(k, r, MK[N] + "-", **kw)
        b.semilogx(k / N**2.5, r, MK[N] + "-", label=r"$%d$" % N, **kw)
        if d["S2_mid"].any():
            c.semilogx(k, d["S2_mid"].mean(0) / np.log(D / 2), MK[N] + "-", **kw)
    for ax in (a, b):
        for y in (R_GUE, R_POI):
            ax.axhline(y, color="0.5", lw=0.6, ls=DASH[1])
        ax.set_ylim(0.37, 0.62); ax.set_ylabel(r"$\langle\tilde r\rangle$")
    a.set_xlabel(r"$\kappa/J$"); b.set_xlabel(r"$\kappa/(N^{5/2}J)$"); c.set_xlabel(r"$\kappa/J$"); c.set_ylabel(r"$D_2$")
    a.set_xlim(0.04, 250); c.set_xlim(0.04, 250); c.set_ylim(0, 1.05)
    b.legend(title=r"$N$", frameon=False, fontsize=6, title_fontsize=6.5, handlelength=1.0, loc="upper right", ncol=2,
             columnspacing=0.6, handletextpad=0.3, labelspacing=0.2)
    a.set_title("(a)", loc="left", pad=3); b.set_title("(b)", loc="left", pad=3); c.set_title("(c)", loc="left", pad=3)
    ps.save(fig, FIG + "fig_c_fock_r")


def fig_eig():
    an = np.load(FIG + "data_c_fock_analysis.npz")
    fig, axs = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
    a, b, c, e = axs.ravel()
    for N in [N for N in NS if dat[N]["I_mid"].any()]:
        d = dat[N]; k = d["kappa"]; D = 2 ** (N // 2 - 1)
        kw = dict(color=COL[N], ms=2.6, mfc="none", mew=0.6, lw=0.6)
        a.loglog(k, D * d["I_mid"].mean(0) / 2, MK[N] + "-", label=r"$%d$" % N, **kw)
        m = (k >= 0.7) & (k <= 4)
        a.loglog(k[m], an["IPRpred%d" % N][m], color=COL[N], lw=0.8, ls=DASH[2])
        b.loglog(k, d["F_mid"].mean(0), MK[N] + "-", **kw)
        c.semilogx(k, d["M"].mean(0), MK[N] + "-", **kw)
        c.semilogx(k, an["Mth%d" % N], color=COL[N], lw=0.8, ls=DASH[2])
    a.set_xlabel(r"$\kappa/J$"); a.set_ylabel(r"$D\,\mathrm{IPR}/2$"); a.set_title("(a)", loc="left", pad=3)
    a.legend(title=r"$N$", frameon=False, fontsize=6.5, title_fontsize=7, handlelength=1.2, loc="upper left", ncol=2,
             columnspacing=0.6, handletextpad=0.3, labelspacing=0.2)
    b.set_xlabel(r"$\kappa/J$"); b.set_ylabel(r"$F$"); b.set_title("(b)", loc="left", pad=3)
    c.set_xlabel(r"$\kappa/J$"); c.set_ylabel(r"$M$"); c.set_title("(c)", loc="left", pad=3); c.set_ylim(0, 1.02)
    if os.path.exists(FIG + "data_c_fock_sff_N22.npz"):
        s = np.load(FIG + "data_c_fock_sff_N22.npz"); tau = s["tau"]
        cols = [C["blue"], C["green"], C["orange"], C["red"], C["purple"], C["sky"], C["black"]]
        for ik, kap in enumerate(s["kappa"]):
            e.loglog(tau, s["K"][ik], color=cols[ik % len(cols)], lw=0.9, label=r"$%g$" % kap)
        e.loglog(tau, np.minimum(tau, 1), color="0.4", lw=0.7, ls=DASH[1])
        e.set_xlim(4e-3, 2); e.set_ylim(4e-5, 3); e.set_xlabel(r"$\tau=t/t_H$"); e.set_ylabel(r"$K(\tau)$")
        e.legend(title=r"$\kappa/J$", frameon=False, fontsize=6, title_fontsize=6.5, handlelength=0.9, loc="lower right", ncol=4,
                 columnspacing=0.5, handletextpad=0.3, labelspacing=0.15)
    e.set_title("(d)", loc="left", pad=3)
    ps.save(fig, FIG + "fig_c_fock_eig")


def fig_energy(kap=4.0):
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for N in [N for N in NS if kap in dat[N]["kappa"]]:
        d = dat[N]; ik = list(d["kappa"]).index(kap)
        s4sq = (N - 1) * (N - 2) * (N - 3) / (64 * N**2)
        sig = np.sqrt((N - 1) / 8 * kap**2 + s4sq)
        x = d["E_b"].mean(0)[ik] / sig
        kw = dict(color=COL[N], ms=2.8, mfc="none", mew=0.6, lw=0.6)
        a.plot(x, d["r_b"].mean(0)[ik], MK[N] + "-", label=r"$%d$" % N, **kw)
        if d["lnI_b"].any():
            b.plot(x, -d["lnI_b"].mean(0)[ik] / np.log(2 ** (N // 2 - 2)), MK[N] + "-", **kw)
    for y in (R_GUE, R_POI):
        a.axhline(y, color="0.5", lw=0.6, ls=DASH[1])
    a.set_xlabel(r"$E/\sigma$"); a.set_ylabel(r"$\langle\tilde r\rangle(E)$"); a.set_ylim(0.30, 0.62)
    b.set_xlabel(r"$E/\sigma$"); b.set_ylabel(r"$D_2(E)$")
    a.legend(title=r"$N$", frameon=False, fontsize=6.5, title_fontsize=7, handlelength=1.2, loc="lower center", ncol=3,
             columnspacing=0.6, handletextpad=0.3, labelspacing=0.2)
    a.set_title("(a)", loc="left", pad=3); b.set_title("(b)", loc="left", pad=3)
    ps.save(fig, FIG + "fig_c_fock_energy")


if __name__ == "__main__":
    fig_r(); fig_eig(); fig_energy()
