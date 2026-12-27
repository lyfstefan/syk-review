"""c_ysyksc_figs.py -- figures of the chapter on the superconducting 2d Yukawa-SYK model.
fig_c_ysyksc_tc: transition temperature; fig_c_ysyksc_gap: gap below T_c; fig_c_ysyksc_rhos: stiffness and BKT.
Reads ../figures/data_c_ysyksc_tc.npz (c_ysyksc_tc.py) and ../figures/data_c_ysyksc_gap.npz (c_ysyksc_gap.py)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import publication_style as ps
import c_ysyksc_logmodel as LM

ps.apply_style()
C, DASH = ps.C, ps.DASH
MK = dict(ms=3.2, mfc="none", mew=0.8)
LEG = dict(frameon=False, fontsize=7, title_fontsize=7, handlelength=1.4)


def rows_of(dat, kind, k, eta=None, Gam=None):
    out = [r for r, kk in zip(dat, kind) if kk == k and (eta is None or r[0] == eta) and (Gam is None or r[2] == Gam)]
    out = np.array(out)
    return out


def fig_tc():
    d = np.load("../figures/data_c_ysyksc_tc.npz")
    dat, kind = d["data"], d["kind"]
    fig, axs = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
    a, b, c, e = axs.ravel()
    # (a) clean: T_c versus g'^2
    r0 = rows_of(dat, kind, "clean", -1.0)
    r0 = r0[np.argsort(r0[:, 1])]
    rz = rows_of(dat, kind, "clean", 0.0)
    rz = np.vstack([r0[:1], rz[np.argsort(rz[:, 1])]])
    a.semilogy(r0[:, 1], r0[:, 3], "o-", color=C["red"], lw=0.8, label=r"$\eta'=-1$", **MK)
    a.semilogy(r0[:, 1], r0[:, 4], ls=DASH[1], color=C["red"], lw=0.8, label=r"$T_1$, $\eta'=-1$")
    a.semilogy(rz[:, 1], rz[:, 3], "s-", color=C["green"], lw=0.8, label=r"$\eta'=0$", **MK)
    a.set_xlabel(r"$g'^2/g^2$"); a.set_ylabel(r"$T_c$"); a.set_title("(a)", loc="left", pad=3)
    a.legend(**LEG)
    # (b) T_c versus Gamma at g' = 0
    rg = rows_of(dat, kind, "gam")
    rg = rg[np.argsort(rg[:, 2])]
    b.loglog(rg[:, 2], rg[:, 3], "o", color=C["blue"], label="numerical", **MK)
    b.axhline(r0[0, 3], color="0.5", lw=0.6, ls=":")
    Gs = np.geomspace(1.0, 8.0, 40)
    pred = np.array([LM.predict(1.0, 0.0, -1.0, G)[0]["Wc"] * np.exp(-LM.predict(1.0, 0.0, -1.0, G)[1]) for G in Gs])
    b.loglog(Gs, pred, color=C["red"], lw=0.9, ls=DASH[1], label="Bessel solution")
    b.set_xlabel(r"$\Gamma$"); b.set_ylabel(r"$T_c$ ($g'=0$)"); b.set_title("(b)", loc="left", pad=3)
    b.legend(loc="lower left", **LEG)
    # (c) Gamma = 1: T_c versus g'^2
    rd0 = rows_of(dat, kind, "gam", Gam=1.0)
    for eta, col, mk in [(-1.0, C["red"], "o"), (0.0, C["green"], "s")]:
        rr = rows_of(dat, kind, "dirty", eta)
        rr = np.vstack([rd0, rr]); rr = rr[np.argsort(rr[:, 1])]
        rr = rr[rr[:, 3] > 0]
        c.semilogy(rr[:, 1], rr[:, 3], mk + "-", color=col, lw=0.8, label=rf"$\eta'={int(eta)}$", **MK)
    xs = np.linspace(0.0, 0.6, 121)
    pr = np.array([LM.predict(1.0, x, -1.0, 1.0)[0]["Wc"] * np.exp(-LM.predict(1.0, x, -1.0, 1.0)[1]) for x in xs])
    c.semilogy(xs, pr, color=C["red"], lw=0.8, ls=DASH[1], label="Bessel, $\\eta'=-1$")
    c.axvline(2 / np.pi, color="0.5", lw=0.6, ls=":")
    c.set_ylim(1e-30, 1e-2)
    c.set_xlabel(r"$g'^2/g^2$"); c.set_ylabel(r"$T_c$ ($\Gamma=1$)"); c.set_title("(c)", loc="left", pad=3)
    c.legend(loc="lower left", **LEG)
    # (d) log(W_c/T_c) for eta' = -1, Gamma = 1
    rr = rows_of(dat, kind, "dirty", -1.0); rr = rr[rr[:, 3] > 0]
    y = np.log(np.array([LM.params(1.0, x, -1.0, 1.0)["Wc"] for x in rr[:, 1]]) / rr[:, 3])
    e.plot(rr[:, 1], y, "o", color=C["red"], label="numerical", **MK)
    xs2 = np.linspace(0.0, 0.62, 125)
    e.plot(xs2, [LM.predict(1.0, x, -1.0, 1.0)[1] for x in xs2], color=C["red"], lw=0.8, ls=DASH[1], label="Bessel solution")
    e.plot(xs2, [1.446 * LM.params(1.0, x, -1.0, 1.0)["lamN"] / LM.params(1.0, x, -1.0, 1.0)["lamP"] for x in xs2],
           color="0.45", lw=0.7, ls=DASH[2], label=r"$1.446\,\lambda_N/\lambda_P$")
    e.axvline(2 / np.pi, color="0.5", lw=0.6, ls=":")
    e.set_ylim(0, 80); e.set_xlim(0, 0.66)
    e.set_xlabel(r"$g'^2/g^2$"); e.set_ylabel(r"$\log(\Omega_c/T_c)$"); e.set_title("(d)", loc="left", pad=3)
    e.legend(loc="upper left", **LEG)
    ps.save(fig, "../figures/fig_c_ysyksc_tc")


def load_gap():
    d = np.load("../figures/data_c_ysyksc_gap.npz")
    out = []
    for i in range(int(d["ncase"])):
        r = {k: d[f"{k}{i}"] for k in ["t", "D0", "Z0", "rv", "rp", "rn", "err", "wD", "Dw", "Gtr"]}
        g2, gp2, eta, Gam, Tc = d[f"case{i}"]
        r.update(g2=g2, gp2=gp2, eta=eta, Gam=Gam, Tc=Tc)
        out.append(r)
    return out


def T_theta(r, N=1.0):
    """solve t T_c = (pi N/8) rho(t) with the mean-field stiffness (n/m = 1); rho ~ (1 - t) above the largest computed t."""
    t, rho = r["t"][::-1], r["rv"][::-1]
    t = np.concatenate([t, [1.0]]); rho = np.concatenate([rho, [0.0]])
    f = np.pi * N / 8 * rho - t * r["Tc"]
    if f[0] < 0:
        return np.nan
    k = np.where(f < 0)[0][0]
    return t[k - 1] + (t[k] - t[k - 1]) * f[k - 1] / (f[k - 1] - f[k])


def bcs_gap(t):
    from scipy.optimize import brentq
    nn = 2 * np.arange(20000) + 1
    f = lambda D: np.log(t) + 2 * np.sum(1 / nn - 1 / np.sqrt(nn ** 2 + (D / (np.pi * t)) ** 2))
    return brentq(f, 1e-9, 5.0)


CLEAN, DIRTY = [0, 1, 2, 3, 4], [5, 6, 7, 8, 9]
PAL = [C["blue"], C["green"], C["red"], "0.35", "0.6"]


def fig_gap():
    R = load_gap()
    fig, axs = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
    a, b, c, e = axs.ravel()
    tb = np.linspace(0.02, 0.999, 60)
    db = [bcs_gap(t) for t in tb]
    for ax, sel in [(a, CLEAN), (b, DIRTY)]:
        for j, i in enumerate(sel):
            r = R[i]
            ax.plot(np.concatenate([[1.0], r["t"]]), np.concatenate([[0.0], r["D0"] / r["Tc"]]), "-", color=PAL[j], lw=0.9,
                    label=f"${r['gp2']:g}$")
        ax.plot(tb, db, color="0.3", lw=0.8, ls=DASH[1], label="BCS")
        ax.set_xlim(0, 1.02); ax.set_ylim(0, None)
        ax.set_xlabel(r"$T/T_c$"); ax.set_ylabel(r"$\Delta(\pi T)/T_c$")
        ax.legend(ncol=3, columnspacing=0.8, loc="lower left", frameon=False, fontsize=6.5, handlelength=1.2, title=r"$g'^2$", title_fontsize=6.5)
        ax.set_ylim(0, 1.25 * ax.get_ylim()[1])
    a.set_title("(a) $\\Gamma=0$", loc="left", pad=3); b.set_title("(b) $\\Gamma=1$", loc="left", pad=3)
    for j, i in enumerate([0, 4]):
        r = R[i]
        c.semilogx(r["wD"] / r["Tc"], r["Dw"] / r["Dw"][0], color=PAL[j], lw=0.9, label=f"$\\Gamma=0$, $g'^2={r['gp2']:g}$")
    for j, i in enumerate([8]):
        r = R[i]
        c.semilogx(r["wD"] / r["Tc"], r["Dw"] / r["Dw"][0], color=PAL[j + 1], lw=0.9, ls=DASH[1], label=f"$\\Gamma=1$, $g'^2={r['gp2']:g}$")
    c.set_xlabel(r"$\omega_n/T_c$"); c.set_ylabel(r"$\Delta(\omega_n)/\Delta(\pi T)$"); c.set_title("(c) $T=0.06\\,T_c$", loc="left", pad=3)
    c.legend(loc="lower left", fontsize=6.5, frameon=False, handlelength=1.6)
    for sel, col, mk, lab in [(CLEAN, C["blue"], "o", r"$\Gamma=0$"), (DIRTY, C["red"], "s", r"$\Gamma=1$")]:
        x = [R[i]["gp2"] for i in sel]; y = [2 * R[i]["D0"][-1] / R[i]["Tc"] for i in sel]
        e.plot(x, y, mk + "-", color=col, lw=0.8, label=lab, **MK)
    e.axhline(3.528, color="0.5", lw=0.6, ls=":")
    e.set_xlabel(r"$g'^2/g^2$"); e.set_ylabel(r"$2\Delta(\pi T)/T_c$"); e.set_title("(d) $T=0.06\\,T_c$", loc="left", pad=3)
    e.legend(**LEG)
    ps.save(fig, "../figures/fig_c_ysyksc_gap")


def fig_rhos():
    R = load_gap()
    fig, axs = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
    a, b, c, e = axs.ravel()
    for j, i in enumerate(CLEAN):
        r = R[i]
        a.plot(np.concatenate([[1], r["t"]]), np.concatenate([[0], r["rv"]]), "-", color=PAL[j], lw=0.9, label=f"${r['gp2']:g}$")
        a.plot(np.concatenate([[1], r["t"]]), np.concatenate([[0], r["rn"]]), ls=DASH[1], color=PAL[j], lw=0.7)
    a.set_xlabel(r"$T/T_c$"); a.set_ylabel(r"$\rho_s/(n/m)$"); a.set_title("(a) $\\Gamma=0$", loc="left", pad=3)
    a.legend(ncol=3, columnspacing=0.6, loc="upper right", frameon=False, fontsize=6, handlelength=1.0); a.set_xlim(0, 1.02); a.set_ylim(0, 1.4)
    for j, i in enumerate(DIRTY):
        r = R[i]
        b.plot(np.concatenate([[1], r["t"]]), np.concatenate([[0], r["rv"] / r["Tc"]]), "-", color=PAL[j], lw=0.9, label=f"${r['gp2']:g}$")
    r = R[5]
    D = r["D0"]; T = r["t"] * r["Tc"]
    b.plot(r["t"], np.pi * D / r["Gtr"] * np.tanh(D / (2 * T)) / r["Tc"], "o", color=PAL[0], **MK)
    b.set_xlabel(r"$T/T_c$"); b.set_ylabel(r"$\rho_s/[(n/m)\,T_c]$"); b.set_title("(b) $\\Gamma=1$", loc="left", pad=3)
    b.legend(ncol=3, columnspacing=0.6, loc="lower left", frameon=False, fontsize=6, handlelength=1.0); b.set_xlim(0, 1.02); b.set_ylim(0, 7)
    x = [R[i]["gp2"] for i in CLEAN]
    c.plot(x, [R[i]["rv"][-1] for i in CLEAN], "o-", color=C["blue"], lw=0.8, label=r"$\rho_s(0.06T_c)$", **MK)
    c.plot(x, [R[i]["rn"][-1] for i in CLEAN], "s", color=C["blue"], label="no vertex", **MK)
    # optical-mass estimate (n/m) / [1 + (lam'/4 pi) log(Lam^2/(c' Delta))]
    xx = np.array(x[1:])
    Dl = np.array([R[i]["D0"][-1] for i in CLEAN[1:]])
    est = 1 / (1 + xx / (4 * np.pi) * np.log(100 / (np.pi * xx * Dl)))
    c.plot(xx, est, ls=DASH[1], color="0.4", lw=0.8, label="$m/m^*(\\Delta)$")
    c.set_xlabel(r"$g'^2/g^2$"); c.set_ylabel(r"$\rho_s/(n/m)$, $\Gamma=0$"); c.set_title("(c)", loc="left", pad=3)
    c.set_yscale("log"); c.set_ylim(5e-3, 60); c.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.4)
    # (d) T_theta / T_c for N = 1
    x = [R[i]["gp2"] for i in DIRTY]
    e.plot(x, [T_theta(R[i]) for i in DIRTY], "o-", color=C["red"], lw=0.8, label=r"$\Gamma=1$", **MK)
    for i, mk in [(10, "^"), (11, "v")]:
        e.plot([0.0], [T_theta(R[i])], mk, color=C["blue"], label=f"$\\Gamma={R[i]['Gam']:g}$", **MK)
    e.set_ylim(0, 1.05); e.set_xlim(-0.02, 0.42)
    e.set_xlabel(r"$g'^2/g^2$"); e.set_ylabel(r"$T_\theta/T_c$ ($N=1$)"); e.set_title("(d)", loc="left", pad=3)
    e.legend(loc="lower right", **LEG)
    ps.save(fig, "../figures/fig_c_ysyksc_rhos")
    for r in R:
        Homes = r["rv"][-1] * r["Gtr"] / r["Tc"] if r["Gtr"] > 0 else np.nan
        print(f"Gam={r['Gam']:g} g'^2={r['gp2']:g}: Tc={r['Tc']:.4e} 2D/Tc={2 * r['D0'][-1] / r['Tc']:.3f} rho_v={r['rv'][-1]:.4e} "
              f"rho_patch={r['rp'][-1]:.4e} rho_nv={r['rn'][-1]:.4e} Gtr={r['Gtr']:.4e} Homes={Homes:.3f} "
              f"rho/Tc={r['rv'][-1] / r['Tc']:.3f} T_theta/Tc(N=1)={T_theta(r):.4f}")
    xx = np.array([R[i]["gp2"] for i in CLEAN[1:]])
    print("optical-mass estimate:", est, " numerical:", [R[i]["rv"][-1] for i in CLEAN[1:]])


if __name__ == "__main__":
    which = sys.argv[1:] or ["tc", "gap", "rhos"]
    if "tc" in which:
        fig_tc()
    if "gap" in which:
        fig_gap()
    if "rhos" in which:
        fig_rhos()


def bkt_table():
    """T_theta/T_c for N = 1, 2, 4 and the dirty-BCS estimate T = (pi N/8) pi sigma Delta_BCS(T) tanh(Delta/2T), sigma = 1/Gam."""
    from scipy.optimize import brentq
    R = load_gap()
    for i in [5, 9, 10, 11]:
        r = R[i]
        tn = [T_theta(r, N) for N in (1, 2, 4)]

        def f(t, N, Gam=r["Gam"], Tc=r["Tc"]):
            D = bcs_gap(t) * Tc
            return np.pi * N / 8 * np.pi * D / Gam * np.tanh(D / (2 * t * Tc)) - t * Tc
        est = [brentq(lambda t: f(t, N), 0.05, 0.9999) if f(0.05, N) > 0 else np.nan for N in (1, 2, 4)]
        print(f"Gam={r['Gam']:g} g'^2={r['gp2']:g}: T_theta/T_c (N=1,2,4) = {np.round(tn, 4)}   dirty-BCS estimate = {np.round(est, 4)}")


if __name__ == "__main__" and "bkt" in sys.argv[1:]:
    bkt_table()
