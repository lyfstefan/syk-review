"""c_gamma_figs.py -- figures of the chapter on the gamma model.  Reads ../figures/data_c_gamma_*.npz
(written by c_gamma_t0.py, c_gamma_tc.py, c_gamma_edge.py, c_gamma_gap.py, c_gamma_bkt.py)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import publication_style as ps
import c_gamma_lib as L

ps.apply_style(); C, DASH = ps.C, ps.DASH
cols = [C["blue"], C["red"], C["green"], C["orange"], C["purple"]]
glab = [r"$0.1$", r"$1/3$", r"$1/2$", r"$0.7$", r"$0.9$"]


def fig_phase():
    t0 = np.load("../figures/data_c_gamma_t0.npz"); tc = np.load("../figures/data_c_gamma_tc.npz")
    ed = np.load("../figures/data_c_gamma_edge.npz")["rows"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    a.plot(t0["gs"], t0["ncr"], color=C["blue"], lw=1.0, label=r"$N_{\rm cr}(\gamma)$")
    a.plot(t0["gs"], 4 / t0["gs"], color="0.4", lw=0.8, ls=DASH[1], label=r"$4/\gamma$")
    a.plot(ed[:, 0], ed[:, 5], "o", color=C["red"], ms=3.5, mfc="none", mew=0.8, label=r"$N_1(T=10^{-30}g)$")
    a.plot(ed[:, 0], ed[:, 6], "s", color=C["green"], ms=3.2, mfc="none", mew=0.8, label=r"$N_2(T=10^{-30}g)$")
    a.set_yscale("log"); a.set_xlim(0, 1); a.set_ylim(0.9, 300)
    a.set_xlabel(r"$\gamma$"); a.set_ylabel(r"$N$"); a.set_title("(a)", loc="left", pad=3)
    a.legend(frameon=False, fontsize=7, handlelength=1.6)
    for ig in range(5):
        lT = tc["lT_%d" % ig]; ev = tc["ev_%d" % ig]
        b.plot(ev[:, 0], 10.0 ** lT, color=cols[ig], lw=1.0, label=glab[ig])
        gam = float(tc["gl"][ig]); c1 = float(tc["c1_%d" % ig])
        Ns = np.geomspace(c1 * 1.3, 400, 80)
        b.plot(Ns, (Ns - c1) ** (-1 / gam) / (2 * np.pi), color=cols[ig], lw=0.7, ls=DASH[1])
        b.plot([L.Ncr(gam)], [3e-13], "|", color=cols[ig], ms=7, mew=1.0)
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(0.8, 300); b.set_ylim(1e-13, 1e10)
    b.set_xlabel(r"$N$"); b.set_ylabel(r"$T_c/g$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$\gamma$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="upper right", ncol=2, columnspacing=0.8)
    ps.save(fig, "../figures/fig_c_gamma_phase")


def fig_eigs():
    tc = np.load("../figures/data_c_gamma_tc.npz")
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    lT = tc["lT_1"]; ev = tc["ev_1"]; gam = 1 / 3
    x = -lT
    for k in range(4):
        a.plot(x, ev[:, k], color=cols[k], lw=1.0, label=r"$%d$" % k)
    a.plot(x, (1 / (2 * np.pi * 10.0 ** lT)) ** gam + float(tc["c1_1"]), color="0.3", lw=0.7, ls=DASH[1])
    a.axhline(L.Ncr(gam), color="0.3", lw=0.7, ls=DASH[2])
    a.set_xlim(-1, 30); a.set_ylim(0, 16)
    a.set_xlabel(r"$\log_{10}(g/T)$"); a.set_ylabel(r"$N_k(T)$"); a.set_title("(a)", loc="left", pad=3)
    a.legend(title=r"$k$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="upper right", ncol=2, columnspacing=0.8, bbox_to_anchor=(1.0, 1.0))
    for ig, mk in ((1, "o"), (2, "s")):
        lT = tc["lT_%d" % ig]; kb = tc["kb_%d" % ig]
        xx = -lT * np.log(10)
        for k in range(3):
            sel = np.isfinite(kb[:, k]) & (np.arange(len(lT)) % 12 == 4 * k)
            b.plot(xx[sel], kb[sel, k], mk, color=cols[k], ms=3.2, mfc="none", mew=0.8,
                   label=(r"$%d$" % (k + 1)) if ig == 1 else None)
    xs = np.linspace(0, 70, 10)
    b.plot(xs, xs, color="0.3", lw=0.7, ls=DASH[1])
    b.set_xlim(0, 70); b.set_ylim(0, 70)
    b.set_xlabel(r"$\ln(g/T)$"); b.set_ylabel(r"$k\pi/\beta(N_k(T))$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$k$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="upper left")
    ps.save(fig, "../figures/fig_c_gamma_eigs")


def fig_gap():
    g = np.load("../figures/data_c_gamma_gap.npz"); bk = np.load("../figures/data_c_gamma_bkt.npz")["rows"]
    fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
    a, b, c, d = ax.ravel()
    for tag, col, lab in (("a", C["blue"], r"$1/3$"), ("b", C["red"], r"$1/2$")):
        a.plot(np.concatenate([[1.0], g["x_" + tag]]), np.concatenate([[0.0], g["d0_" + tag] / g["Tc_" + tag]]), color=col, lw=1.0, label=lab)
        b.plot(g["w_" + tag], g["Dw_" + tag] / g["Dw_" + tag][0], color=col, lw=1.0, label=lab)
    # BCS weak-coupling gap for comparison: Delta(T)/Tc from the BCS gap equation
    from scipy import integrate, optimize
    def bcs(t):
        f = lambda dl: integrate.quad(lambda e: np.tanh(np.sqrt(e * e + dl * dl) / (2 * t)) / np.sqrt(e * e + dl * dl) - np.tanh(e / 2) / e, 0, 200, limit=200)[0]
        return optimize.brentq(f, 1e-6, 3.0)
    ts = np.concatenate([np.linspace(0.05, 0.9, 18), np.linspace(0.92, 0.999, 12)])
    a.plot(np.concatenate([ts, [1.0]]), np.concatenate([[bcs(t) for t in ts], [0.0]]), color="0.3", lw=0.8, ls=DASH[1], label="BCS")
    a.set_xlim(0, 1.02); a.set_ylim(0, 2.4)
    a.set_xlabel(r"$T/T_c$"); a.set_ylabel(r"$\Delta(\pi T)/T_c$"); a.set_title("(a)", loc="left", pad=3)
    a.legend(title=r"$\gamma$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.4, loc="lower left")
    b.set_xscale("log"); b.set_xlim(1e-2, 1e8); b.set_ylim(0, 1.05)
    b.set_xlabel(r"$\omega_m/g$"); b.set_ylabel(r"$\Delta(\omega_m)/\Delta(\pi T)$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$\gamma$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2)
    for tag, col, lab in (("d", C["blue"], r"$4$"), ("c", C["red"], r"$10$")):
        c.plot(g["x_" + tag], g["d0_" + tag], color=col, lw=1.0, label=lab)
    xx = np.geomspace(1e-8, 1e-3, 10)
    c.plot(xx, 0.68 * np.pi * xx * g["Tc_c"], color="0.3", lw=0.7, ls=DASH[1])
    c.set_xscale("log"); c.set_yscale("log"); c.set_xlim(1e-8, 1.2); c.set_ylim(1e-11, 0.1)
    c.set_xlabel(r"$T/T_c$"); c.set_ylabel(r"$\Delta(\pi T)/g$"); c.set_title("(c)", loc="left", pad=3)
    c.legend(title=r"$N$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="lower right")
    be = bk[1:, 2]; y = be * np.log(1 / bk[1:, 3])
    d.plot(be, y, "o", color=C["blue"], ms=3.5, mfc="none", mew=0.8)
    p2 = np.polyfit(be[-5:], y[-5:], 2); bb = np.linspace(0, be[2], 50)
    d.plot(bb, np.polyval(p2, bb), color=C["blue"], lw=0.8)
    d.plot([0], [np.pi], "x", color=C["red"], ms=5, mew=1.0)
    d.set_xlim(-0.01, 0.34); d.set_ylim(0, 3.4)
    d.set_xlabel(r"$\beta(N)$"); d.set_ylabel(r"$\beta\,\ln(g/\Delta_0)$"); d.set_title("(d)", loc="left", pad=3)
    ps.save(fig, "../figures/fig_c_gamma_gap")


if __name__ == "__main__":
    fig_phase(); fig_eigs(); fig_gap()
