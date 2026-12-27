"""Figures of the chapter 'Thermodynamics of the Yukawa-SYK model' (data: c_ysth_lowT.py, c_ysth_sc.py, c_ysth_sc_analysis.py)."""
import sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import publication_style as ps
ps.apply_style(); C, DASH = ps.C, ps.DASH
which = sys.argv[1:] or ["thermo", "s0", "sc"]
COL = {0.25: C["blue"], 0.5: C["red"], 1.0: C["green"], 0.04: C["purple"], 0.1: C["orange"], 2.0: C["gray"]}
LAB = {0.25: r"$1/4$", 0.5: r"$1/2$", 1.0: r"$1$", 0.04: r"$0.04$", 0.1: r"$0.1$", 2.0: r"$2$"}

if "thermo" in which:
    d = np.load("../figures/data_c_ysth_lowT.npz")
    import c_ysth_lowT as A
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(ps.width(2), 2.4), layout="constrained")
    for r in (0.25, 0.5, 1.0):
        T, S, Cv, Sf = d[f"T_{r}"], d[f"S_{r}"], d[f"C_{r}"], d[f"Sfree_{r}"]
        a.plot(T, S, color=COL[r], lw=1.0, label=LAB[r])
        a.plot(T[T > 0.3], Sf[T > 0.3], color=COL[r], lw=0.7, ls=DASH[2])
        a.plot([T.min() * 0.6], [A.s0_conf(r)], "<", color=COL[r], ms=3.5, clip_on=False)
        b.plot(T[2:-2], Cv[2:-2], color=COL[r], lw=1.0)
        m = T < 0.012
        c.plot(1e3 * T[m], S[m], "o", color=COL[r], ms=2.2, mfc="none", mew=0.6)
        s0, g = d[f"fit_{r}"][7][1], d[f"fit_{r}"][7][2]      # s0 + g T + c T^2 on T <= 1/128
        cc = np.polyfit(T[T <= 1 / 128 * 1.0001], S[T <= 1 / 128 * 1.0001], 2)
        tt = np.linspace(0, 0.012, 50); c.plot(1e3 * tt, np.polyval(cc, tt), color=COL[r], lw=0.8)
        c.plot([0], [A.s0_conf(r)], "s", color=COL[r], ms=3.5, clip_on=False, zorder=5)
    a.set_xscale("log"); a.set_xlim(4e-4, 64); a.set_ylim(0, 3.0); a.set_xticks([1e-3, 1e-1, 1e1])
    a.set_xlabel(r"$T/\omega_0$"); a.set_ylabel(r"$S/NM$"); a.set_title("(a)", loc="left", pad=3)
    a.legend(title=r"$M/N$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="upper left")
    tt = np.array([6e-4, 2e-2]); b.plot(tt, 3.0 * tt, color=C["black"], lw=0.7, ls=DASH[1])
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(4e-4, 64); b.set_ylim(1e-3, 5); b.set_xticks([1e-3, 1e-1, 1e1])
    b.set_xlabel(r"$T/\omega_0$"); b.set_ylabel(r"$C/NM$"); b.set_title("(b)", loc="left", pad=3)
    c.set_xlim(0, 12); c.set_ylim(0.2, 0.42)
    c.set_xlabel(r"$10^3\,T/\omega_0$"); c.set_ylabel(r"$S/NM$"); c.set_title("(c)", loc="left", pad=3)
    ps.save(fig, "../figures/fig_c_ysth_thermo")

if "s0" in which:
    d = np.load("../figures/data_c_ysth_lowT.npz")
    import c_ysth_lowT as A
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2) * 0.72, 2.4), layout="constrained")
    rr, s0c, xc = d["r_curve"], d["s0_curve"], d["x_curve"]
    sf = np.array([A.s_fermion((1 - x) / 2) for x in xc])
    a.plot(rr, s0c, color=C["black"], lw=1.0, label=r"total")
    a.plot(rr, sf, color=C["blue"], lw=0.8, ls=DASH[1], label=r"fermions")
    a.plot(rr, s0c - sf, color=C["red"], lw=0.8, ls=DASH[2], label=r"bosons")
    a.axhline(0.464848, color=C["gray"], lw=0.5, ls=DASH[2])
    for r in (0.04, 0.1, 0.25, 0.5, 1.0, 2.0):
        if f"s0fit_{r}" in d:
            a.errorbar([r], [d[f"s0fit_{r}"][0]], yerr=[max(d[f"s0fit_{r}"][1], 1e-4)], fmt="o", color=C["green"], ms=3.2, mfc="none", mew=0.8, lw=0.8, zorder=5)
    a.set_xscale("log"); a.set_xlim(1e-3, 1e3); a.set_ylim(0, 0.5)
    a.set_xlabel(r"$M/N$"); a.set_ylabel(r"$s_0$"); a.set_title("(a)", loc="left", pad=3)
    for r in (0.25, 0.5, 1.0):
        T, S = d[f"T_{r}"], d[f"S_{r}"]; m = T < 0.02
        b.plot(1e3 * T[m], (S[m] - A.s0_conf(r)) / T[m], color=COL[r], lw=1.0, label=LAB[r])
    b.set_xlim(0, 20); b.set_ylim(0, 4.5)
    b.set_xlabel(r"$10^3\,T/\omega_0$"); b.set_ylabel(r"$(S-s_0^{\rm conf})\,\omega_0/T$"); b.set_title("(b)", loc="left", pad=3)
    ps.inset_legend(b, title=r"$M/N$", ncol=3)
    ps.save(fig, "../figures/fig_c_ysth_s0")

if "sc" in which:
    d = np.load("../figures/data_c_ysth_sc.npz"); an = np.load("../figures/data_c_ysth_scan.npz")
    K = list(d["keys"]); iF, ig, iS = K.index("F"), K.index("gap"), K.index("S")
    nrm = d["normal"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(ps.width(2), 2.4), layout="constrained")
    for kap, col, lab in ((0, C["blue"], r"truncated"), (1, C["red"], r"conserving")):
        s = d[f"sc{kap}"]; T = s[:, 0]
        a.plot(1e2 * T, 1e2 * s[:, ig], color=col, lw=1.0, label=lab)
        dF = s[:, iF] - np.interp(T, nrm[:, 0], nrm[:, iF])
        m = T > 0.0136
        b.plot(1e2 * T[m], 1e5 * dF[m], color=col, lw=1.0)
        b.plot(1e2 * T[-1:], 1e5 * dF[-1:], "o", color=col, ms=2.5)
    a.axvline(1e2 * float(an["Tinst"]), color=C["gray"], lw=0.6, ls=DASH[1])
    a.set_xlim(0, 1.6); a.set_ylim(0, 6.5)
    a.set_xlabel(r"$10^2\,T/\omega_0$"); a.set_ylabel(r"$10^2\,\Delta(\pi T)/\omega_0$"); a.set_title("(a)", loc="left", pad=3)
    b.axhline(0, color=C["black"], lw=0.5); b.axvline(1e2 * float(an["Tinst"]), color=C["gray"], lw=0.6, ls=DASH[1])
    b.set_xlim(1.36, 1.48); b.set_ylim(-25, 6); b.set_xticks([1.36, 1.40, 1.44, 1.48])
    b.set_xlabel(r"$10^2\,T/\omega_0$"); b.set_ylabel(r"$10^5\,(F_s-F_n)/NM\omega_0$"); b.set_title("(b)", loc="left", pad=3)
    t = an["t_bcs"]; c.plot(t, an["f_bcs"], color=C["black"], lw=0.8, ls=DASH[1], label=r"BCS")
    c.plot(an["t_c"], an["f_c"], color=C["red"], lw=1.0, label=r"YSYK")
    c.set_xlim(0, 1.02); c.set_ylim(0, 1.05)
    c.set_xlabel(r"$T/T_1$"); c.set_ylabel(r"$\Delta F(T)/\Delta F(0)$"); c.set_title("(c)", loc="left", pad=3)
    ps.save(fig, "../figures/fig_c_ysth_sc")
