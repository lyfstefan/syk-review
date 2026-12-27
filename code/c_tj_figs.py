"""Analysis and figures for the random t-J chapter.  Reads data_c_tj_scan.npz (c_tj_scan.py), data_c_tj_exponents.npz
(c_tj_exponents.py) and data_c_tj_ed_N*.npz (c_tj_ed.py); prints every number quoted in the text."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import brentq
import publication_style as ps
import c_tj_exponents as ex
ps.apply_style(); C, DASH = ps.C, ps.DASH

d = np.load("../figures/data_c_tj_scan.npz"); PS, B, R, PR = d["ps"], d["betas"], d["R"], d["prof"]
th = np.load("../figures/data_c_tj_exponents.npz")["tab"]          # p, Db, Df, thf, thb, Ef, Eb, tCC
T = 1.0 / B; l2 = np.log(2.0); k = 0.5
loc = lambda col: np.log(np.abs(R[:, :-1, col] / R[:, 1:, col])) / l2

# ---------------------------------------------------------------- tables
print("=== exponents from the two lowest temperatures (beta = 1280, 2560) and asymmetries at beta = 2560 ===")
print("  p    2Df(num) 2Df(th)  2Db(num) 2Db(th)   Ef(num) Ef(th)   Eb(num) Eb(th)   tCfCb(num) (th)")
for i, p in enumerate(PS):
    t0 = ex.solve(p)
    print(f" {p:4.2f}  {loc(1)[i,-1]:.4f}  {2*t0['Df']:.4f}   {loc(2)[i,-1]:.4f}  {2*t0['Db']:.4f}   {R[i,-1,4]:.4f}  {t0['Ef']:.4f}"
          f"   {R[i,-1,5]:.4f}  {t0['Eb']:.4f}   {-B[-1]*R[i,-1,9]/np.pi:.4f}   {t0['tCC']:.4f}")
print("=== low doping: asymmetries against the Luttinger relations of the Delta = 1/4 solution ===")
for i, p in enumerate(PS[:2]):
    tf = brentq(lambda x: x / np.pi + 0.25 * np.sin(2 * x) - k * p, 0, np.pi / 4)
    tb = brentq(lambda x: ex.nb_quarter(x) - p, np.pi / 4 + 1e-9, 1.13045)
    Ef = np.log(np.sin(np.pi / 4 + tf) / np.sin(np.pi / 4 - tf)) / (2 * np.pi)
    Eb = np.log(np.sin(tb + np.pi / 4) / np.sin(tb - np.pi / 4)) / (2 * np.pi)
    print(f" p={p}: E_f numerics {R[i,-1,4]:.5f}, Delta=1/4 Luttinger {Ef:.5f};  E_b numerics (beta=640,1280,2560) {np.round(R[i,-3:,5],4)}, Luttinger {Eb:.4f}")
    print(f"        local 2Df {np.round(loc(1)[i,-3:],4)}  local 2Db {np.round(loc(2)[i,-3:],4)}; beta J G_f(beta/2)^2 = {B[-1]*R[i,-1,1]**2:.4f}")
print("=== spin-glass criterion J^2 chi(0)^2 / M = 1 at M = 2: chi(0) and critical doping ===")
g = R[:, :, 8]**2 / 2.0
for ib in range(len(B)):
    s = np.sign(g[:, ib] - 1)
    j = np.where(s[:-1] * s[1:] < 0)[0]
    pc = [PS[a] + (1 - g[a, ib]) * (PS[a + 1] - PS[a]) / (g[a + 1, ib] - g[a, ib]) for a in j]
    print(f" beta={B[ib]:5d}: chi0(p=0.1..0.5) = {np.round(R[[2,4,6,8,9],ib,8],3)}  p_c = {np.round(pc,3)}")
print("=== Maxwell check: d mu/dT at fixed p (between beta = 1280 and 2560) against -2 pi E ===")
for i, p in enumerate(PS):
    if p < 0.25: continue
    t0 = ex.solve(p)
    dmf = (R[i, -1, 6] - R[i, -2, 6]) / (T[-1] - T[-2]); dmb = (R[i, -1, 7] - R[i, -2, 7]) / (T[-1] - T[-2])
    print(f" p={p}: dmu_f/dT = {dmf:.4f} (-2 pi E_f = {-2*np.pi*t0['Ef']:.4f});  dmu_b/dT = {dmb:.4f} (-2 pi E_b = {-2*np.pi*t0['Eb']:.4f});"
          f"  dS/dp = k d(mu_f - mu_b)/dT = {k*(dmf-dmb):.4f}  (2 pi k (E_b - E_f) = {2*np.pi*k*(t0['Eb']-t0['Ef']):.4f})")
print("=== resistivity proxy rho/rho_0 = [pi t C_f C_b / (beta G_c(beta/2))]^2 : slope in T ===")
slopes = {}
for i, p in enumerate(PS):
    if p < 0.3: continue
    t0 = ex.solve(p)
    r = (np.pi * t0["tCC"] / (B * R[i, :, 9]))**2
    sl = (r[-3:] - 1) / T[-3:]
    slopes[p] = sl[-1]
    print(f" p={p}: rho/rho_0 - 1 at beta=160..2560: {np.round(r[4:]-1,5)};  (rho/rho_0 - 1)/T at the three lowest T: {np.round(sl,3)}")

# ---------------------------------------------------------------- figure 1: exponents, asymmetries, flow
fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
a = ax[0, 0]
a.plot(th[:, 0], 2 * th[:, 2], color=C["blue"], lw=1.0, label=r"$2\Delta_f$")
a.plot(th[:, 0], 2 * th[:, 1], color=C["red"], lw=1.0, label=r"$2\Delta_b$")
a.plot(PS, loc(1)[:, -1], "o", color=C["blue"], ms=3.5, mfc="none", mew=0.8)
a.plot(PS, loc(2)[:, -1], "s", color=C["red"], ms=3.5, mfc="none", mew=0.8)
a.axhline(0.5, color=C["gray"], lw=0.6, ls=":")
a.set_xlabel(r"$p$"); a.set_ylabel(r"exponents"); a.set_title("(a)", loc="left", pad=3)
a.legend(frameon=False, fontsize=7, handlelength=1.2, loc="center right")
a = ax[0, 1]
a.plot(th[:, 0], th[:, 5], color=C["blue"], lw=1.0, label=r"$\mathcal{E}_f$")
a.plot(th[:, 0], th[:, 6], color=C["red"], lw=1.0, label=r"$\mathcal{E}_b$")
sel = PS >= 0.2
a.plot(PS[sel], R[sel, -1, 4], "o", color=C["blue"], ms=3.5, mfc="none", mew=0.8)
a.plot(PS[sel], R[sel, -1, 5], "s", color=C["red"], ms=3.5, mfc="none", mew=0.8)
a.set_xlabel(r"$p$"); a.set_ylabel(r"asymmetries"); a.set_title("(b)", loc="left", pad=3)
a.legend(frameon=False, fontsize=7, handlelength=1.2)
a = ax[1, 0]
Tm = np.sqrt(T[:-1] * T[1:])
cols = [C["black"], C["purple"], C["blue"], C["green"], C["orange"], C["red"]]
for c, p in zip([C["black"], C["blue"], C["green"], C["red"]], [0.02, 0.1, 0.2, 0.5]):
    i = int(np.argmin(np.abs(PS - p)))
    a.semilogx(Tm, loc(1)[i], "-o", color=c, lw=0.9, ms=2.5, label=rf"${p}$")
    a.plot([Tm[-1] / 2.2], [2 * ex.solve(p)["Df"]], "<", color=c, ms=3.5)
a.axhline(0.5, color=C["gray"], lw=0.6, ls=":")
a.set_xlabel(r"$T/J$"); a.set_ylabel(r"local $2\Delta_f$"); a.set_title("(c)", loc="left", pad=3)
a.legend(title=r"$p$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, ncol=2, loc="upper center", columnspacing=0.8)
a.set_ylim(0.42, 1.45)
a = ax[1, 1]
a.plot(th[:, 0], th[:, 7], color=C["black"], lw=1.0, label=r"$t\,C_fC_b$")
for c, ib in zip([C["orange"], C["green"], C["blue"]], [4, 6, 8]):
    a.plot(PS, -B[ib] * R[:, ib, 9] / np.pi, "o", color=c, ms=3.2, mfc="none", mew=0.8, label=rf"$\beta J={B[ib]}$")
a.set_xlabel(r"$p$"); a.set_ylabel(r"$-\beta\,G_c(\beta/2)/\pi$"); a.set_title("(d)", loc="left", pad=3)
a.set_ylim(-0.33, 0.47); a.legend(frameon=False, fontsize=7, handlelength=1.0, loc="lower center", labelspacing=0.2)
ps.save(fig, "../figures/fig_c_tj_exponents")

# ---------------------------------------------------------------- figure 2: scaling functions, glass criterion, resistivity proxy
fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
NS = PR.shape[-1]; x = (np.arange(NS) + 0.5) / NS
a = ax[0, 0]
for c, p in zip([C["green"], C["blue"], C["red"]], [0.3, 0.5, 0.7]):
    i = int(np.argmin(np.abs(PS - p))); t0 = ex.solve(p)
    for ib, ls in ((6, DASH[1]), (8, "-")):
        Gc = -PR[i, ib, 0] * PR[i, ib, 1][::-1]
        a.semilogy(x, -Gc * np.sin(np.pi * x) * B[ib] / np.pi, color=c, lw=0.9, ls=ls, label=rf"${p}$" if ib == 8 else None)
    a.semilogy(x[::32], t0["tCC"] * np.exp(-2 * np.pi * (t0["Ef"] - t0["Eb"]) * (x[::32] - 0.5)), "o", color=c, ms=3, mfc="none", mew=0.7)
a.set_xlabel(r"$\tau/\beta$"); a.set_ylabel(r"rescaled $-G_c(\tau)$"); a.set_title("(a)", loc="left", pad=3)
a.set_ylim(0.17, 0.56); a.set_yticks([0.2, 0.3, 0.4, 0.5]); a.set_yticks([], minor=True); a.set_yticklabels(["0.2", "0.3", "0.4", "0.5"])
a.legend(title=r"$p$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="lower right", labelspacing=0.2)
a = ax[0, 1]
for c, p in zip([C["green"], C["blue"], C["red"]], [0.3, 0.5, 0.7]):
    i = int(np.argmin(np.abs(PS - p))); t0 = ex.solve(p)
    for ib, ls in ((6, DASH[1]), (8, "-")):
        chi = PR[i, ib, 0] * PR[i, ib, 0][::-1]
        a.plot(x, chi * (np.sin(np.pi * x) * B[ib] / np.pi)**(4 * t0["Df"]), color=c, lw=0.9, ls=ls, label=rf"${p}$" if ib == 8 else None)
a.set_xlabel(r"$\tau/\beta$"); a.set_ylabel(r"rescaled $\chi(\tau)$"); a.set_title("(b)", loc="left", pad=3)
a.set_ylim(0, 0.75)
a = ax[1, 0]
for c, ib in zip([C["orange"], C["green"], C["blue"], C["black"]], [2, 4, 6, 8]):
    a.plot(PS, R[:, ib, 8], "-o", color=c, lw=0.9, ms=2.5, label=rf"${B[ib]}$")
a.axhline(np.sqrt(2), color=C["gray"], lw=0.6, ls=":")
a.set_xlabel(r"$p$"); a.set_ylabel(r"$J\chi(\mathrm{i}\omega=0)$"); a.set_title("(c)", loc="left", pad=3)
a.legend(title=r"$\beta J$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="upper right", labelspacing=0.2); a.set_ylim(0, 6)
a = ax[1, 1]
for c, p in zip([C["green"], C["blue"], C["red"], C["purple"]], [0.3, 0.5, 0.7, 0.9]):
    i = int(np.argmin(np.abs(PS - p))); t0 = ex.solve(p)
    r = (np.pi * t0["tCC"] / (B * R[i, :, 9]))**2
    a.plot(T[3:], r[3:], "-o", color=c, lw=0.9, ms=2.5, label=rf"${p}$")
a.set_xlabel(r"$T/J$"); a.set_ylabel(r"$\rho/\rho_0$ (proxy)"); a.set_title("(d)", loc="left", pad=3)
a.legend(title=r"$p$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="upper left", labelspacing=0.2)
ps.save(fig, "../figures/fig_c_tj_scaling")

# ---------------------------------------------------------------- figure 3: exact diagonalization
E8, E10 = np.load("../figures/data_c_tj_ed_N8.npz"), np.load("../figures/data_c_tj_ed_N10.npz")
print("=== ED ===")
for E in (E8, E10):
    N = int(E["N"]); ns = int(E["ns"])
    for Nh in E["Nhs"]:
        p = Nh / N; ws = E[f"wsum_{Nh}"]; Ct = E[f"Ct_{Nh}"] / ws[:, None]; S2 = E[f"S2_{Nh}"]
        Sg = 0.5 * (-1 + np.sqrt(1 + 4 * np.abs(S2)))
        i10, i30 = int(np.argmin(np.abs(E["TAUS"] - 10))), int(np.argmin(np.abs(E["TAUS"] - 30)))
        lw = (E[f"Wc_{Nh}"] / ws[:, None]).mean(0)
        print(f" N={N} p={p:.3f} ({ns} samples): C(10)/C(0) = {Ct[:,i10].mean():.4f} +- {Ct[:,i10].std()/np.sqrt(ns):.4f};"
              f" C(30)/C(0) = {Ct[:,i30].mean():.4f} +- {Ct[:,i30].std()/np.sqrt(ns):.4f}; weight below 0.1, 0.2: {lw[1]:.3f}, {lw[2]:.3f};"
              f" <S> = {Sg.mean():.2f}; mean gap = {E[f'gap_{Nh}'].mean():.3f}")
fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained")
cols = [C["black"], C["blue"], C["green"], C["orange"], C["red"]]
E = E10; N = 10
ws_c = 0.5 * (E["WS"][1:] + E["WS"][:-1]); we_c = 0.5 * (E["WE"][1:] + E["WE"][:-1])


def smooth(xc, h, eta):
    """Gaussian broadening of a histogram of delta-function weights; returns a density."""
    K = np.exp(-(xc[:, None] - xc[None, :])**2 / (2 * eta**2)) / np.sqrt(2 * np.pi * eta**2)
    return K @ h


a = ax[0, 0]
for c, Nh in zip(cols, E["Nhs"]):
    h = E[f"hs_{Nh}"].mean(0) / E[f"wsum_{Nh}"].mean()
    a.plot(ws_c, smooth(ws_c, h, 0.06), color=c, lw=0.9, label=rf"${Nh/N:.1f}$")
a.set_xlim(0, 3); a.set_ylim(0, 2.3)
a.set_xlabel(r"$\omega/J$"); a.set_ylabel(r"$\chi''_{\rm loc}(\omega)$ (norm.)"); a.set_title("(a)", loc="left", pad=3)
a.legend(title=r"$p$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, ncol=2, loc="upper right", columnspacing=0.6, labelspacing=0.2)
a = ax[0, 1]
for c, Nh in zip(cols, E["Nhs"]):
    Ct = (E[f"Ct_{Nh}"] / E[f"wsum_{Nh}"][:, None]).mean(0)
    a.loglog(E["TAUS"], Ct, color=c, lw=0.9, label=rf"${Nh/N:.1f}$")
tt = np.array([2.0, 30.0]); a.loglog(tt, 0.55 / tt, color=C["gray"], lw=0.6, ls=":")
a.set_xlabel(r"$J\tau$"); a.set_ylabel(r"$C(\tau)/C(0)$"); a.set_title("(b)", loc="left", pad=3)
a.set_ylim(2e-4, 1.5); a.legend(title=r"$p$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, loc="lower left", ncol=2, columnspacing=0.6, labelspacing=0.2)
a = ax[1, 0]
for c, Nh in zip(cols[1:], E["Nhs"][1:]):
    h = E[f"he_{Nh}"].mean(0)
    a.plot(we_c, smooth(we_c, h, 0.12), color=c, lw=0.9, label=rf"${Nh/N:.1f}$")
a.axvline(0, color=C["gray"], lw=0.6, ls=":")
a.set_xlim(-4, 4); a.set_ylim(0, 0.62)
a.set_xlabel(r"$\omega/t$"); a.set_ylabel(r"$\rho_c(\omega)$"); a.set_title("(c)", loc="left", pad=3)
a.legend(title=r"$p$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.0, ncol=2, loc="upper center", columnspacing=0.6, labelspacing=0.2)
a = ax[1, 1]
for E, mk, c in ((E8, "s", C["orange"]), (E10, "o", C["blue"])):
    N = int(E["N"]); ns = int(E["ns"]); i10 = int(np.argmin(np.abs(E["TAUS"] - 10)))
    pp = E["Nhs"] / N
    y = np.array([(E[f"Ct_{Nh}"][:, i10] / E[f"wsum_{Nh}"]).mean() for Nh in E["Nhs"]])
    e = np.array([(E[f"Ct_{Nh}"][:, i10] / E[f"wsum_{Nh}"]).std() / np.sqrt(ns) for Nh in E["Nhs"]])
    a.errorbar(pp, y, yerr=e, fmt="-" + mk, color=c, lw=0.9, ms=3.5, mfc="none", mew=0.8, capsize=1.5, label=rf"$N={N}$")
a.set_xlabel(r"$p$"); a.set_ylabel(r"$C(\tau=10/J)/C(0)$"); a.set_title("(d)", loc="left", pad=3)
a.set_ylim(0, None); a.legend(frameon=False, fontsize=7, handlelength=1.2)
ps.save(fig, "../figures/fig_c_tj_ed")
