"""Figures of the chapter on the two-dimensional Yukawa-SYK model (data from c_ysyk2d_matsubara.py and c_ysyk2d_transport.py)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import publication_style as ps
ps.apply_style(); C, DASH = ps.C, ps.DASH
M = np.load("../figures/data_c_ysyk2d_matsubara.npz"); R = np.load("../figures/data_c_ysyk2d_transport.npz")
cf = 1 / (2 * np.sqrt(3) * np.pi)
cols = [C["blue"], C["red"], C["green"], C["orange"], C["purple"]]

# ------------------------------------------------------------------ Fig. 1: clean critical Fermi surface
fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
a = ax[0, 0]
for T, col, lab in ((1e-8, cols[0], r"$10^{-8}$"), (1e-6, cols[1], r"$10^{-6}$"), (1e-4, cols[2], r"$10^{-4}$")):
    n, w, S, ST, SQ, pred = M[f"clean_T{T:g}"]
    sel = (n >= 1) & (np.arange(len(n)) % 6 == 1)
    a.loglog(w[sel], SQ[sel], "o", color=col, ms=2.6, mfc="none", mew=0.7, label=lab)
    a.loglog(w[n >= 1], pred[n >= 1], color=col, lw=0.8)
ww = np.logspace(-8, -1.5, 50); a.loglog(ww, cf * ww**(2 / 3), color=C["black"], lw=0.8, ls=DASH[1])
a.set_xlabel(r"$\omega_n$"); a.set_ylabel(r"$S_Q(\omega_n)$"); a.set_title("(a)", loc="left", pad=3)
a.set_xlim(2e-8, 6e-2); a.set_ylim(2e-7, 20)
a.legend(title=r"$T$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="upper left")
a = ax[0, 1]
n, w, S, ST, SQ, pred = M["clean_T1e-08"]; co = M["fit_clean"]
sel = (w > 60 * np.pi * 1e-8) & (w < 3e-2)
a.plot(w[sel]**(1 / 3), SQ[sel] / pred[sel], "o", color=cols[0], ms=2.6, mfc="none", mew=0.7)
x = np.linspace(0, 0.1, 50); a.plot(x, co[0] + co[1] * x + co[2] * x**2, color=cols[1], lw=1.0)
a.axhline(1.0, color=C["gray"], lw=0.6, ls=DASH[2]); a.set_xlim(0, 0.32); a.set_ylim(0.78, 1.01)
a.set_xlabel(r"$\omega_n^{1/3}$"); a.set_ylabel(r"$S_Q/S_Q^{(0)}$"); a.set_title("(b)", loc="left", pad=3)
a = ax[1, 0]
m = M["mass"]
a.semilogx(m[:, 0], m[:, 1] / m[:, 0], "o", color=cols[0], ms=3.0, mfc="none", mew=0.8, label="numerical")
a.semilogx(m[:, 0], m[:, 3] / m[:, 0], color=cols[1], lw=1.0, label=r"law, $u_R$")
a.semilogx(m[:, 0], m[:, 2] / m[:, 0], color=C["gray"], lw=1.0, ls=DASH[1], label=r"law, $u$")
a.set_ylim(0.15, 0.95)
a.set_xlabel(r"$T$"); a.set_ylabel(r"$m^2/T$"); a.set_title("(c)", loc="left", pad=3)
a.legend(frameon=False, fontsize=7, handlelength=1.4, loc="upper right")
a = ax[1, 1]
a.loglog(m[:, 0], m[:, 5], "o", color=cols[0], ms=3.0, mfc="none", mew=0.8, label=r"$h(T)$")
a.loglog(m[:, 0], m[:, 6], color=C["gray"], lw=1.0, ls=DASH[1], label=r"$g^2T/4v_Fm$")
a.loglog(m[:, 0], cf * (2 / 3) * (2 * np.pi * m[:, 0])**(2 / 3), color=cols[2], lw=1.0, ls=DASH[2], label=r"$S_Q(3\pi T)$")
a.set_ylim(1e-7, 3e3)
a.set_xlabel(r"$T$"); a.set_ylabel(r"self-energy"); a.set_title("(d)", loc="left", pad=3)
a.legend(frameon=False, fontsize=7, handlelength=1.4, loc="upper left")
ps.save(fig, "../figures/fig_c_ysyk2d_clean")

# ------------------------------------------------------------------ Fig. 2: disorder and the full model
fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
a = ax[0, 0]
for key, col, lab, Gam in (("dis_G1", cols[0], r"$1$", 1.0), ("dis_G0.1", cols[1], r"$0.1$", 0.1)):
    n, w, S, ST, SQ, cl, T0 = M[key]
    sel = (w > 3e-6) & (np.arange(len(n)) % 5 == 0)
    a.semilogx(w[sel], (S[sel] - Gam / 2 - ST[sel]) / w[sel] * 2 * np.pi**2 * Gam, "o", color=col, ms=2.6, mfc="none", mew=0.7, label=lab)
    b = (cl[0] - (S[0] - Gam / 2)) / w[0]
    ww = np.logspace(-5.5, np.log10(0.3 * Gam**3), 40)
    a.semilogx(ww, np.log(np.e * Gam**2 / (ww / Gam)) - b * 2 * np.pi**2 * Gam, color=C["black"], lw=0.8, zorder=5)
ww = np.logspace(-3.3, -1.5, 30); a.semilogx(ww, 2 * np.pi**2 * 0.1 * cf * ww**(-1 / 3), color=C["black"], lw=0.8, ls=DASH[1], zorder=5)
a.set_ylim(0, 16); a.set_xlim(2e-6, 4e-2)
a.set_xlabel(r"$\omega_n$"); a.set_ylabel(r"$2\pi^2\Gamma\,S_g/(g^2\omega_n)$"); a.set_title("(a)", loc="left", pad=3)
a.legend(title=r"$\Gamma$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="upper right")
a = ax[0, 1]
for T, ls in ((0.002, "-"), (0.008, DASH[1])):
    x, Gg, Ggp = R[f"rates_T{T:g}"]
    a.plot(x, Ggp, color=cols[0], lw=1.0, ls=ls, label=r"$\Gamma_{g'}$" if T == 0.002 else None)
    a.plot(x, Gg, color=cols[1], lw=1.0, ls=ls, label=r"$\Gamma_{g}$" if T == 0.002 else None)
sc = R["scan"]; z = sc[(sc[:, 0] == 1) & (sc[:, 1] == 1) & (sc[:, 2] == 1)][0][5]
xx = np.linspace(0, 20, 60); a.plot(xx, 0.5 * np.log(2 * z * np.cosh(xx / 2)), color=C["gray"], lw=0.8, ls=DASH[2], label="asymptotic")
a.set_xlabel(r"$\omega/T$"); a.set_ylabel(r"$\Gamma(\omega,T)/T$"); a.set_title("(b)", loc="left", pad=3)
a.legend(frameon=False, fontsize=7, handlelength=1.4)
a = ax[1, 0]
for (key, col, lab) in (("rhoT_g20_gp21", cols[0], r"$0,\ 1$"), ("rhoT_g21_gp21", cols[1], r"$1,\ 1$"), ("rhoT_g24_gp21", cols[2], r"$4,\ 1$"), ("rhoT_g21_gp20.25", cols[3], r"$1,\ \frac{1}{4}$")):
    r = R[key]
    a.plot(r[:, 0], 1 + r[:, 3], "o", color=col, ms=3.0, mfc="none", mew=0.8, label=lab)
    a.plot(r[:, 0], 1 + r[1, 3] / r[1, 0] * r[:, 0], color=col, lw=0.8)
a.set_xlabel(r"$T$"); a.set_ylabel(r"$1/\tau_{\rm tr}\ \propto\ \rho$"); a.set_title("(c)", loc="left", pad=3)
a.set_ylim(0.995, 1.17)
a.legend(title=r"$g^2,\ g'^2$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="upper left", ncol=2, columnspacing=0.8)
a = ax[1, 1]
grp = [(sc[:, 0] == 0) & (sc[:, 2] == 1), (sc[:, 0] == 0) & (sc[:, 1] == 1) & (sc[:, 2] != 1), (sc[:, 0] > 0)]
for gsel, col, mk, lab in zip(grp, cols, ("o", "s", "^"), (r"vary $g'^2$", r"vary $u$", r"vary $g^2$")):
    lam = sc[gsel, 1]
    a.semilogx(sc[gsel, 5], sc[gsel, 7] / lam, mk, color=col, ms=3.2, mfc="none", mew=0.8, label=lab)
zz = np.logspace(0.5, 2.4, 50); a.semilogx(zz, 0.5 * np.log(np.e * zz), color=C["black"], lw=0.9, label=r"$\frac12\log(ez)$")
a.set_xlabel(r"$z=c_d/a$"); a.set_ylabel(r"$\alpha/(N_0g'^2)$"); a.set_title("(d)", loc="left", pad=3)
a.set_ylim(0.8, 3.4)
ps.save(fig, "../figures/fig_c_ysyk2d_full")

# ------------------------------------------------------------------ Fig. 3: optical conductivity and specific heat
fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
a = ax[0, 0]
for T, col, lab in ((0.001, cols[0], r"$0.001$"), (0.004, cols[1], r"$0.004$"), (0.016, cols[2], r"$0.016$")):
    d = R[f"opt_G1_T{T:g}"]; a.loglog(d[0], (d[1] - 1) / T, color=col, lw=1.0, label=lab)
    d = R[f"opt_G0_T{T:g}"]; a.loglog(d[0][::6], d[1][::6] / T, "o", color=col, ms=2.4, mfc="none", mew=0.6)
xx = np.logspace(0.8, 2.6, 20); a.loglog(xx, xx / 8, color=C["gray"], lw=0.8, ls=DASH[1])
a.set_xlabel(r"$\omega/T$"); a.set_ylabel(r"$[1/\tau(\omega)-\Gamma]/T$"); a.set_title("(a)", loc="left", pad=3)
a.legend(title=r"$T$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2)
a = ax[0, 1]
for T, col in ((0.001, cols[0]), (0.004, cols[1]), (0.016, cols[2])):
    d = R[f"opt_G1_T{T:g}"]; a.semilogx(d[0] * T, d[2], color=col, lw=1.0)
ww = np.logspace(-2.2, -0.4, 20); a.semilogx(ww, 1 + np.log(np.e**1.5 * 100 / (np.pi * ww)) / (4 * np.pi), color=C["gray"], lw=0.8, ls=DASH[1])
a.set_xlabel(r"$\omega$"); a.set_ylabel(r"$m^*(\omega)/m$"); a.set_title("(b)", loc="left", pad=3)
a = ax[1, 0]
for key, col, lab, ct in (("C_gp", cols[0], r"$g'$", np.pi), ("C_full", cols[1], r"$g,\,g',\,v$", np.pi + 1), ("C_dis", cols[2], r"$g,\,v$", 4.0)):
    d = R[key]; a.semilogx(d[0], d[1] / d[0], "o", color=col, ms=3.0, mfc="none", mew=0.8, label=lab)
    k = d[1][0] / d[0][0] - ct / 12 * np.log(1 / d[0][0])
    a.semilogx(d[0], ct / 12 * np.log(1 / d[0]) + k, color=col, lw=0.8)
a.set_xlabel(r"$T$"); a.set_ylabel(r"$C_b/T$"); a.set_title("(c)", loc="left", pad=3)
a.set_ylim(0, 8.2)
a.legend(frameon=False, fontsize=7, handlelength=1.0, loc="upper right", ncol=3, columnspacing=0.6, handletextpad=0.2)
a = ax[1, 1]
d = R["C_clean"]
a.semilogx(d[0], d[1] / d[0]**(2 / 3), "o", color=cols[0], ms=3.0, mfc="none", mew=0.8)
a.axhline(d[2][0] / d[0][0]**(2 / 3), color=cols[1], lw=1.0)
a.set_ylim(0.15, 0.175)
a.set_xlabel(r"$T$"); a.set_ylabel(r"$C_b/(\gamma T)^{2/3}$"); a.set_title("(d)", loc="left", pad=3)
ps.save(fig, "../figures/fig_c_ysyk2d_optical")
