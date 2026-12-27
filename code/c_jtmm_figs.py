"""c_jtmm_figs.py -- figures for chapter c_jtmm (JT gravity beyond the disk).
Needs figures/data_c_jtmm_mm.npz from c_jtmm_mm.py.  Run from code/:  python c_jtmm_figs.py
Also prints the numbers quoted in the text for the sampled ensembles."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erf
import publication_style as ps

ps.apply_style(); C, DASH = ps.C, ps.DASH
d = np.load("../figures/data_c_jtmm_mm.npz")
t, b, eS0 = d["t"], float(d["beta"]), float(d["eS0"])
tau = t / eS0

def Kmin(tau, b):
    ks = np.arcsinh(2 * np.pi * tau) / (2 * np.pi)
    A = np.pi / np.sqrt(2 * b)
    return np.exp(np.pi ** 2 / (2 * b)) / (16 * np.sqrt(2 * np.pi) * b ** 1.5) * (erf(np.sqrt(2 * b) * ks + A) + erf(np.sqrt(2 * b) * ks - A))

def series_coeffs(b):
    pi = np.pi
    return [1 / (4 * pi * b), -1 / (6 * pi), b / (10 * pi) + 2 * pi / 15,
            -(15 * b ** 2 + 60 * pi ** 2 * b + 64 * pi ** 4) / (315 * pi),
            (35 * b ** 3 + 280 * pi ** 2 * b ** 2 + 784 * pi ** 4 * b + 768 * pi ** 6) / (1890 * pi)]

def partial(tau, b, G):
    c = series_coeffs(b)
    return sum(c[g] * tau ** (2 * g + 1) for g in range(G + 1))

def kgoe(x):
    x = np.asarray(x, float)
    out = np.where(x <= 1, 2 * x - x * np.log1p(2 * x), 2 - x * np.log((2 * x + 1) / np.maximum(2 * x - 1, 1e-300)))
    return out

EE = np.linspace(1e-7, float(d["E_top"]), 400001)
rho = eS0 * np.sinh(2 * np.pi * np.sqrt(EE)) / (4 * np.pi ** 2)
w = np.exp(-2 * b * EE)
conn_goe = np.array([np.trapz(w * rho * kgoe(tv / (2 * np.pi * rho)), EE) for tv in t])
conn_gue = np.array([np.trapz(w * rho * np.minimum(tv / (2 * np.pi * rho), 1), EE) for tv in t])

# ---------------------------------------------------------------- numbers for the text
print("e^S0 = %.2f, beta = %g, N = %d" % (eS0, b, int(d["N"])))
for bD in (2, 1):
    c = d["conn_%d" % bD]; e = d["err_%d" % bD]
    pred = d["conn_min"] if bD == 2 else conn_goe
    print("beta_D=%d  <Z(2beta)> sample %.5f  vs disk %.5f ;  <Z(beta)> sample %.5f" % (bD, d["Z2b_%d" % bD], d["Z2b"], d["Zb_%d" % bD]))
    for tv in (30, 60, 100, 150, 200, 300, 500, 1000, 2000):
        i = np.argmin(np.abs(t - tv))
        print("   t=%7.1f tau=%.4f  conn=%.4f +- %.4f  pred=%.4f  ratio=%.3f  ramp=%.4f  disc=%.3e" %
              (t[i], tau[i], c[i], e[i], pred[i], c[i] / pred[i], d["ramp"][i], d["disc"][i]))
    late = t > 1500
    print("   late-time mean conn/pred (t>1500): %.4f; plateau pred %.4f" % (np.mean(c[late] / pred[late]), pred[-1]))
    # dip time: minimum of <|Z|^2>
    i = np.argmin(d["mZ2_%d" % bD]); print("   minimum of <|Z|^2> at t=%.1f, value %.4f" % (t[i], d["mZ2_%d" % bD][i]))
# GUE: compare the closed-form min formula and the numerically truncated one
print("max |conn_min/conn_trunc - 1| = %.2e" % np.max(np.abs(d["conn_min"] / conn_gue - 1)))
# where does the genus series fail
for G in (1, 2, 3, 4):
    for tv in (0.05, 0.1, 0.15, 0.2):
        pass
print("tau-scaled K at beta=1: tau, exact, partial sums G=1..4")
for tv in (0.05, 0.1, 0.15, 0.2, 0.3):
    print("  %.2f  %.5f  " % (tv, Kmin(tv, 1.0)) + "  ".join("%.5f" % partial(tv, 1.0, G) for G in (1, 2, 3, 4)))

# ---------------------------------------------------------------- figure 1: tau scaling
fig, (a, bx) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
bb = 1.0
tt = np.linspace(0, 0.45, 400)
a.plot(tt, Kmin(tt, bb), color=C["black"], lw=1.2, label=r"exact")
cols = [C["blue"], C["green"], C["orange"], C["red"]]
for G, col in zip((1, 2, 3, 4), cols):
    a.plot(tt, partial(tt, bb, G), color=col, lw=0.9, ls=("-" if G % 2 == 0 else "--"), label=r"$g\le%d$" % G)
a.plot(tt, tt / (4 * np.pi * bb), color=C["gray"], lw=0.8, ls=":")
a.axvline(1 / (2 * np.pi), color=C["gray"], lw=0.6)
a.set_xlim(0, 0.45); a.set_ylim(0, 0.08)
a.set_xlabel(r"$\tau=t\,e^{-S_0}$"); a.set_ylabel(r"$e^{-S_0}K_\beta$")
a.set_title(r"(a) $\beta=1$", loc="left", pad=3)
a.legend(frameon=False, fontsize=6, handlelength=1.6, loc="upper left")
m = (tau > 2e-3) & (np.arange(len(tau)) % 3 == 0)
bx.plot(tau[m], d["conn_2"][m] / eS0, "o", color=C["red"], ms=2.2, mfc="none", mew=0.6, label=r"GUE$\to$JT")
mt = tau > 2e-3
bx.plot(tau[mt], d["conn_min"][mt] / eS0, color=C["black"], lw=1.0, label=r"Eq.~(min)")
for G, col in zip((1, 4), (C["blue"], C["orange"])):
    bx.plot(tau[mt], partial(tau[mt], b, G), color=col, lw=0.8, ls=DASH[1], label=r"$g\le%d$" % G)
bx.plot(tau[mt], d["ramp"][mt] / eS0, color=C["gray"], lw=0.8, ls=":", label=r"double trumpet")
bx.set_xscale("log"); bx.set_yscale("log")
bx.set_xlim(2e-3, 3.2); bx.set_ylim(1e-5, 5e-3)
bx.set_xlabel(r"$\tau=t\,e^{-S_0}$"); bx.set_ylabel(r"$e^{-S_0}K_\beta$")
bx.set_title(r"(b) $\beta=%g$, sampled" % b, loc="left", pad=3)
ps.save(fig, "../figures/fig_c_jtmm_tau", legend_fontsize=6)

# ---------------------------------------------------------------- figure 2: full SFF, GUE and GOE
fig, (a, bx) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
ms_ = np.arange(len(t)) % 3 == 0
a.plot(t[ms_], d["mZ2_2"][ms_], "o", color=C["red"], ms=2.0, mfc="none", mew=0.6, label=r"sampled")
a.plot(t, d["disc"] + d["conn_min"], color=C["black"], lw=1.0, label=r"disk$^2$ + Eq.~(min)")
a.plot(t, d["disc"], color=C["blue"], lw=0.8, ls=DASH[1], label=r"$|Z_{\rm disk}|^2$")
a.plot(t, d["ramp"], color=C["green"], lw=0.8, ls=":", label=r"double trumpet")
a.axhline(float(d["Z2b"]), color=C["gray"], lw=0.6, ls="--")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlim(0.3, 3000); a.set_ylim(1e-2, 2e4)
a.set_xlabel(r"$t$"); a.set_ylabel(r"$\langle|Z(\beta+it)|^2\rangle$")
a.set_title(r"(a) GUE, $\beta=%g$" % b, loc="left", pad=3)
m = (t > 5) & ms_
bx.plot(t[m], d["conn_2"][m], "o", color=C["red"], ms=2.0, mfc="none", mew=0.6, label=r"GUE")
bx.plot(t[m], d["conn_1"][m], "s", color=C["blue"], ms=2.0, mfc="none", mew=0.6, label=r"GOE")
tl = t > 5
bx.plot(t[tl], d["conn_min"][tl], color=C["red"], lw=0.9)
bx.plot(t[tl], conn_goe[tl], color=C["blue"], lw=0.9)
bx.plot(t[tl], 2 * d["ramp"][tl], color=C["blue"], lw=0.7, ls=":")
bx.plot(t[tl], d["ramp"][tl], color=C["red"], lw=0.7, ls=":")
bx.axhline(float(d["Z2b"]), color=C["gray"], lw=0.6, ls="--")
bx.set_xscale("log"); bx.set_yscale("log")
bx.set_xlim(5, 3000); bx.set_ylim(3e-2, 4)
bx.set_xlabel(r"$t$"); bx.set_ylabel(r"$K_\beta(t)$ (connected)")
bx.set_title(r"(b) GUE vs GOE", loc="left", pad=3)
bx.legend(frameon=False, fontsize=6, handlelength=1.2, loc="lower right")
ps.save(fig, "../figures/fig_c_jtmm_sff", legend_fontsize=6)
print("figures written")

# ---------------------------------------------------------------- e^{S0} scaling of the deviations
import os
print("\nScaling with e^{S0} (beta = 12): deviation of the sampled ensembles from the leading-order predictions")
print("  class  e^S0     b^1.5 e^-S0   <Z(2b)>/Zdisk(2b)-1   mean(conn/min - 1) over tau in [0.1,1]   (+- chunk error)")
for cls, files in ((2, ["_N2350", "_N4700", ""]), (1, ["_goeN2350", "_goeN4700", ""])):
    for tag in files:
        fn = "../figures/data_c_jtmm_mm%s.npz" % tag
        if not os.path.exists(fn):
            continue
        D = np.load(fn)
        if "conn_%d" % cls not in D:
            continue
        es, tt_ = float(D["eS0"]), D["t"]
        ta = tt_ / es
        EEs = np.linspace(1e-7, float(D["E_top"]), 200001)
        rh = es * np.sinh(2 * np.pi * np.sqrt(EEs)) / (4 * np.pi ** 2)
        ww = np.exp(-2 * b * EEs)
        if cls == 2:
            pr = D["conn_min"]
        else:
            pr = np.array([np.trapz(ww * rh * kgoe(tv / (2 * np.pi * rh)), EEs) for tv in tt_])
        sel = (ta > 0.1) & (ta < 1.0)
        dev = D["conn_%d" % cls][sel] / pr[sel] - 1
        er = np.mean(D["err_%d" % cls][sel] / pr[sel]) / np.sqrt(sel.sum() / 10)
        print("  %s  %7.1f   %.4f        %+.4f               %+.4f  (+- %.4f)" % ("GUE" if cls == 2 else "GOE", es, b ** 1.5 / es,
              float(D["Z2b_%d" % cls]) / float(D["Z2b"]) - 1, dev.mean(), er))
