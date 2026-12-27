"""Figures of the magnetotransport chapter (data from c_magneto_dot/hof/lattice/mr/kohler/emt.py)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import publication_style as ps
ps.apply_style(); C, DASH = ps.C, ps.DASH
F = "../figures/"

# ---------------- Fig. 1: plaquette formulas and the Hall coefficient across the coherence scale
hof = np.load(F + "data_c_magneto_hof_tests.npz"); lat = np.load(F + "data_c_magneto_lattice_Q20.npz"); r = lat["rows"]
fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.2), layout="constrained")
ph = np.linspace(0, 2.6, 200)
a.plot(ph, np.sin(ph), color=C["blue"], lw=1.0)
a.plot(ph, 1 - np.cos(ph), color=C["red"], lw=1.0, ls=DASH[1])
a.text(0.05, 1.12, r"$\sin\phi$", fontsize=8, color=C["blue"]); a.text(0.05, 1.5, r"$1-\cos\phi$", fontsize=8, color=C["red"])
for key, mk in (("plaq_t010", "o"), ("plaq_t020", "s")):
    d = hof[key]
    a.plot(d[:, 0], d[:, 2] / (d[:, 3] / np.sin(d[:, 0])), mk, color=C["blue"], ms=3.5, mfc="none", mew=0.8)
    a.plot(d[:, 0], d[:, 4] / (d[:, 5] / (1 - np.cos(d[:, 0]))), mk, color=C["red"], ms=3.5, mfc="none", mew=0.8)
a.set_xlabel(r"$\phi$"); a.set_ylabel("exact / prefactor"); a.set_title("(a)", loc="left", pad=3)
Ec = float(lat["t"]) ** 2 / float(lat["J"]); T = r[:, 0]
b.semilogx(T / Ec, r[:, 3] / r[:, 2] ** 2, "o-", color=C["blue"], ms=3.5, mfc="none", mew=0.8, lw=0.8, label="band formula")
b.semilogx(T / Ec, r[:, 5] / r[:, 4] ** 2, "s", color=C["red"], ms=3.2, mfc="none", mew=0.8, label="hopping expansion")
b.axhline(float(lat["RH_FL"]), color=C["gray"], lw=0.8, ls=DASH[2]); b.axhline(7.221829 * np.sinh(2 * np.pi * float(lat["E"])), color=C["gray"], lw=0.8, ls=DASH[1])
b.set_ylim(2.7, 4.15); b.set_xlabel(r"$T/E_c$"); b.set_ylabel(r"$R_H\,Ne/a^2$"); b.set_title("(b)", loc="left", pad=3)
b.legend(frameon=False, fontsize=7, handlelength=1.4, loc="center left", bbox_to_anchor=(1.02, 0.5))
ps.save(fig, F + "fig_c_magneto_hall")

# ---------------- Fig. 2: resistivity, Hall angle and Kohler plot
mr = np.load(F + "data_c_magneto_mr.npz")["rows"]; ko = np.load(F + "data_c_magneto_kohler.npz")["rows"]
fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.2), layout="constrained")
a.loglog(T / Ec, 1 / r[:, 2], "o", color=C["blue"], ms=3.5, mfc="none", mew=0.8, label=r"$\rho$")
a.loglog(T / Ec, r[:, 2] / r[:, 3], "s", color=C["red"], ms=3.2, mfc="none", mew=0.8, label=r"$\phi\cot\theta_H$")
x = np.array([0.2, 1.0]); a.loglog(x, 1 / r[-1, 2] * (x / (T[-1] / Ec)) ** 2, color=C["gray"], lw=0.8, ls=DASH[2])
x = np.array([8.0, 30.0]); a.loglog(x, 1 / r[0, 2] * (x / (T[0] / Ec)), color=C["gray"], lw=0.8, ls=DASH[1])
a.set_xlabel(r"$T/E_c$"); a.set_ylabel(r"$\rho\,Ne^2/\hbar$,  $\phi\cot\theta_H$"); a.set_title("(a)", loc="left", pad=3)
a.legend(frameon=False, fontsize=7, handlelength=1.2, loc="lower right")
cols = [C["red"], C["orange"], C["green"], C["sky"]]
for Tv, c in zip((0.2, 0.1, 0.05, 0.025), cols):
    d = mr[np.isclose(mr[:, 0], Tv)]; o = np.argsort(d[:, 1])
    b.loglog(d[o, 1] * d[o, 2], d[o, 5], "-", color=c, lw=0.9, label=r"$%g$" % (Tv / Ec))
for Tv, mk, c in zip((0.012, 0.008, 0.0055, 0.004), ("o", "s", "^", "v"), (C["blue"], C["purple"], C["black"], C["gray"])):
    d = ko[np.isclose(ko[:, 0], Tv)]; o = np.argsort(d[:, 1])
    b.loglog(d[o, 1] * d[o, 2], d[o, 5], mk, color=c, ms=3.5, mfc="none", mew=0.8, label=r"$%g$" % (Tv / Ec))
b.set_xlabel(r"$\phi\,\sigma_{xx}(0)\,\hbar/Ne^2$"); b.set_ylabel(r"$\Delta\rho/\rho$"); b.set_title("(b)", loc="left", pad=3)
b.legend(title=r"$T/E_c$", frameon=False, fontsize=6.5, title_fontsize=7, handlelength=1.2, loc="center left", bbox_to_anchor=(1.02, 0.5), labelspacing=0.2)
ps.save(fig, F + "fig_c_magneto_mr")

# ---------------- Fig. 3: effective-medium magnetoresistance
em = np.load(F + "data_c_magneto_emt.npz"); m = em["mfl"]; m1 = em["mom_MFL"][0]
fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.2), layout="constrained")
sel = m[0] <= 12.5
a.plot(m[0][sel], m[1][sel] / m[1][0], color=C["blue"], lw=1.0, label=r"$0$")
for k, (dl, c) in enumerate(((0.3, C["green"]), (0.6, C["red"]))):
    a.plot(m[0][sel], m[3 + k][sel] / m[3 + k][0], color=c, lw=1.0, label=r"$%.1f$" % dl)
    a.plot(m[0][sel], np.sqrt(1 + (m1 * dl * m[0][sel]) ** 2), color=c, lw=0.8, ls=DASH[1])
a.set_xlabel(r"$\omega_c\tau_0\propto B/T$"); a.set_ylabel(r"$\rho_{xx}(B)/\rho_{xx}(0)$"); a.set_title("(a)", loc="left", pad=3)
a.text(0.6, 5.0, r"$\delta=0.6$", fontsize=7, color=C["red"]); a.text(8.6, 1.5, r"$0.3$", fontsize=7, color=C["green"]); a.text(10.4, 0.3, r"$0$", fontsize=7, color=C["blue"]); a.set_ylim(0, 6.2)
lab = (("drude_binary_density_delta0.3", "binary, $p=\\frac{1}{2}$", C["red"], "-"), ("drude_Gaussian_density_rms_0.3", "Gaussian", C["green"], "-"),
       ("drude_binary_density_delta0.3_fractions_0.3_0.7", "binary, $p=0.3$", C["blue"], DASH[1]), ("drude_binary_mobility_1.5_0.5_equal_density", "mobility only", C["gray"], DASH[2]))
for key, name, c, ls in lab:
    d = em[key]; k = (d[:, 0] > 0.09) & (d[:, 0] < 110); b.loglog(d[k, 0], d[k, 1] / d[0, 1], color=c, lw=1.0, ls=ls, label=name)
b.set_xlabel(r"$\mu B$"); b.set_ylabel(r"$\rho_{xx}(B)/\rho_{xx}(0)$"); b.set_title("(b)", loc="left", pad=3)
b.legend(frameon=False, fontsize=7, handlelength=1.6, loc="center left", bbox_to_anchor=(1.02, 0.5))
ps.save(fig, F + "fig_c_magneto_emt")
