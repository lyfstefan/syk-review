"""Figures for chapter c_kondolat (Kondo lattice with SY exchange)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import publication_style as ps

ps.apply_style(); C, DASH = ps.C, ps.DASH
tk = np.load("../figures/data_c_kondolat_tk.npz")
sc = np.load("../figures/data_c_kondolat_scan.npz")
lo = np.load("../figures/data_c_kondolat_lowT.npz")
TK0 = float(sc["TK0"]); TS = sc["TS"]
tag = lambda J: ("%.2f" % J).replace(".", "p")
cols = [C["blue"], C["green"], C["red"], "0.35", "#9467bd", "#8c564b"]


def lattice_TK(Jr):
    v, chi, T = sc["v_" + tag(Jr)], sc["chiK_" + tag(Jr)], sc["T_" + tag(Jr)]
    m = v == 0
    if m.all() or Jr == 0:
        return np.nan
    i = np.where(m)[0][-1]
    p = np.polyfit(np.log(T[i - 2:i + 1]), chi[i - 2:i + 1], 2)
    r = np.roots(p - np.array([0, 0, 1.0]))
    r = r[np.isreal(r)].real
    return np.exp(r[np.argmin(np.abs(np.exp(r) - T[i]))]) / TK0


# ---------------- Fig 1: phase diagram and hybridization ----------------
fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 3.0), layout="constrained", width_ratios=[1.4, 1])
xJ = 1 / tk["TK0_over_J"]; yT = (1 / tk["bJ"]) / tk["TK0_over_J"]
srt = np.argsort(xJ)
a.plot(np.r_[0, xJ[srt]], np.r_[1, yT[srt]], color=C["blue"], lw=1.0, label=r"wide band")
Jl = [J for J in sc["Jrs"] if 0 < J <= 7.5]
a.plot(Jl, [lattice_TK(J) for J in Jl], "o", color=C["red"], ms=3.5, mfc="none", mew=0.8, label=r"lattice, $D=1$")
# coherence scale sqrt(pi) Gamma^2 / J from the lowest-T hybridization
rho_mu = float(tk["rho_mu0"])
Jc_ = [J for J in sc["Jrs"] if 0 < J <= 7]
Ec = [np.sqrt(np.pi) * (np.pi * rho_mu * sc["v_" + tag(J)][-1]) ** 2 / (J * TK0) / TK0 for J in Jc_]
a.plot(Jc_, Ec, "s", color=C["green"], ms=3.0, mfc="none", mew=0.8, label=r"$E_{\rm coh}=\sqrt{\pi}\,\Gamma^2/J$")
a.axvline(float(tk["Jc_over_TK0"]), color="0.4", lw=0.7, ls=DASH[1])
a.set_yscale("log"); a.set_ylim(1e-6, 4); a.set_xlim(0, 10)
a.text(1.0, 0.02, "heavy FL", fontsize=7)
a.text(8.4, 0.004, "FL$^*$", fontsize=7)
a.set_xlabel(r"$J/T_K^0$"); a.set_ylabel(r"$T/T_K^0$"); a.set_title("(a)", loc="left", pad=3)
a.legend(frameon=False, fontsize=6.5, loc="lower left", handlelength=1.2)
v0 = sc["v_" + tag(0.0)][-1]
for c, J in zip(cols, (0.0, 2.0, 4.0, 6.0, 7.0)):
    b.plot(sc["T_" + tag(J)] / TK0, sc["v_" + tag(J)] / v0, "-o", color=c, lw=0.9, ms=2.0, label=r"$%g$" % J)
b.set_xscale("log"); b.set_xlabel(r"$T/T_K^0$"); b.set_ylabel(r"$v(T)/v_0$"); b.set_title("(b)", loc="left", pad=3)
b.set_xlim(0.02, 60)
b.legend(title=r"$J/T_K^0$", frameon=False, fontsize=6.5, title_fontsize=6.5, handlelength=1.0, loc="center right", bbox_to_anchor=(1.02, 0.55))
ps.save(fig, "../figures/fig_c_kondolat_phase")

# ---------------- Fig 2: Fermi volume ----------------
fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.9), layout="constrained")
for c, J in zip(cols, (0.0, 2.0, 4.0, 6.0)):
    t = ("%.1f" % J).replace(".", "p")
    a.plot(lo["eps_" + t], lo["nk_" + t], color=c, lw=1.0, label=r"$J/T_K^0=%g$" % J if J == 0 else r"$%g$" % J)
a.plot(sc["eps_" + tag(10.0)], sc["nk_" + tag(10.0)], color=cols[4], lw=1.0, ls=DASH[1], label=r"$10$ (FL$^*$)")
a.axvline(float(tk["mu0"]), color="0.6", lw=0.5); a.axvline(0.5851, color="0.6", lw=0.5)
a.set_yscale("log"); a.set_ylim(1e-5, 2)
a.set_xlabel(r"$\varepsilon_k/D$"); a.set_ylabel(r"$n_c(\varepsilon_k)$"); a.set_title("(a)", loc="left", pad=3)
fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncol=5, frameon=False, fontsize=7, handlelength=1.4, columnspacing=1.0)
for c, J in zip(cols, (0.0, 2.0, 4.0, 6.0)):
    t = ("%.1f" % J).replace(".", "p")
    r = lo["rows_" + t]
    b.plot(r[:, 0], np.abs(0.85 - r[:, 6]), "-o", color=c, lw=0.9, ms=2.5, label=r"$%g$" % J)
b.plot([1.2e-3, 3e-2], 2.0 * np.array([1.2e-3, 3e-2]) ** 2, color="0.5", lw=0.6, ls=DASH[1])
b.text(2.2e-3, 3.5e-6, r"$\propto T^2$", fontsize=7, color="0.4"); b.set_ylim(2e-6, 2e-2)
b.set_xscale("log"); b.set_yscale("log"); b.set_xlabel(r"$T/T_K^0$")
b.set_ylabel(r"$|n_c+n_f-\int_{-D}^{\varepsilon^*}\rho_0|$")
b.set_title("(b)", loc="left", pad=3)
ps.save(fig, "../figures/fig_c_kondolat_fermi")

# ---------------- Fig 3: thermodynamics ----------------
fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.9), layout="constrained")
for c, J in zip([cols[0], cols[1], cols[2], cols[3], cols[5], cols[4]], (0.0, 2.0, 4.0, 6.0, 7.0, 10.0)):
    T = sc["T_" + tag(J)] / TK0; S = sc["S_" + tag(J)]
    a.plot(T, S, "-o", color=c, lw=0.9, ms=2.0, label=(r"$J/T_K^0=%g$" % J) if J == 0 else r"$%g$" % J)
    b.plot(T, S / (T * TK0), "-o", color=c, lw=0.9, ms=2.0, label=r"$%g$" % J)
a.axhline(0.4648, color="0.4", lw=0.7, ls=DASH[1]); a.axhline(np.log(2), color="0.6", lw=0.5, ls=":")
a.set_xscale("log"); a.set_xlabel(r"$T/T_K^0$"); a.set_ylabel(r"$S/(NM)$"); a.set_title("(a)", loc="left", pad=3)
fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncol=6, frameon=False, fontsize=7, handlelength=1.4, columnspacing=1.0)
a.set_ylim(0, 0.78)
b.axhline(276.24, color=C["blue"], lw=0.6, ls=":")
b.set_xscale("log"); b.set_yscale("log"); b.set_xlabel(r"$T/T_K^0$"); b.set_ylabel(r"$S/(NMT)$")
b.set_title("(b)", loc="left", pad=3)
ps.save(fig, "../figures/fig_c_kondolat_thermo")

# numbers quoted in the text
for J in Jl:
    print("J/TK0=%.2f lattice T_K/T_K0=%.4f" % (J, lattice_TK(J)))
for J, e in zip(Jc_, Ec):
    print("J/TK0=%.2f v(0.025)=%.4e E_coh/T_K0=%.4f lam_t/T_K0=%.4f" % (J, sc["v_" + tag(J)][-1], e, sc["lam_t_" + tag(J)][-1] / TK0))
