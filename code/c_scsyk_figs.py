"""Figures of the chapter 'Superconductivity of SYK fermions with attraction' (fig_c_scsyk_pair, fig_c_scsyk_gap, fig_c_scsyk_spec).
Data: data_c_scsyk_chi.npz (c_scsyk_chi.py), data_c_scsyk_table.npz, data_c_scsyk_results.npz (c_scsyk_analysis.py),
data_c_scsyk_entropy.npz, data_c_scsyk_rf1.npz, data_c_scsyk_rf2.npz (c_scsyk_rf_runs.py)."""
import sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import publication_style as ps
ps.apply_style(); C, DASH = ps.C, ps.DASH
F = "../figures/"

def fig_pair():
    d = np.load(F + "data_c_scsyk_chi.npz")
    b, chi, Cc = d["betas"], d["chi"], float(d["C"])
    fig, (a, c) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    a.semilogx(b, np.sqrt(np.pi) * chi, color=C["blue"], lw=1.3)
    m = b > 3; a.semilogx(b[m], np.log(Cc * b[m]), color=C["red"], lw=1.0, ls=DASH[1])
    m = b < 14; a.semilogx(b[m], np.sqrt(np.pi) * b[m] / 4, color=C["gray"], lw=1.0, ls=DASH[2])
    a.set_xlim(0.1, 1e5); a.set_ylim(0, 12); a.set_xlabel(r"$J/T$"); a.set_ylabel(r"$\sqrt{\pi}\,J\chi_{\rm pair}$"); a.set_title("(a)", loc="left", pad=3)
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq
    sp = CubicSpline(np.log(b), chi)
    x = np.linspace(0.08, 4.6, 120); Tn = np.array([np.exp(-brentq(lambda l: sp(l) - xx, np.log(b[0]), np.log(b[-1]))) for xx in x])     # x = J/U
    c.semilogy(x, Tn, color=C["blue"], lw=1.3)
    c.semilogy(x, Cc * np.exp(-np.sqrt(np.pi) * x), color=C["red"], lw=1.0, ls=DASH[1])
    m = x < 1.6; c.semilogy(x[m], 1 / (4 * x[m]), color=C["gray"], lw=1.0, ls=DASH[2])
    c.set_xlim(0, 4.6); c.set_ylim(1e-4, 5); c.set_xlabel(r"$J/U$"); c.set_ylabel(r"$T_n/J$"); c.set_title("(b)", loc="left", pad=3)
    ps.save(fig, F + "fig_c_scsyk_pair")

def fig_gap():
    R = np.load(F + "data_c_scsyk_results.npz"); E = np.load(F + "data_c_scsyk_entropy.npz")
    rows = R["rows"]
    fig, ax = plt.subplots(2, 2, figsize=(ps.width(2), 4.8), layout="constrained"); (a, b), (c, e) = ax
    a.semilogx(R["scal_y"], R["scal_Phi"], color=C["blue"], lw=1.3)
    a.semilogx(R["scal_y2"][::2], R["scal_Phi2"][::2], "o", color=C["red"], ms=2.8, mfc="none", mew=0.7)
    a.axhline(0, color=C["gray"], lw=0.6)
    a.set_xlim(1e-2, 1e2); a.set_ylim(-3.2, 1.0); a.set_xlabel(r"$\Delta^2/JT$"); a.set_ylabel(r"$\Phi$"); a.set_title("(a)", loc="left", pad=3)
    cols = [C["blue"], C["green"], C["orange"], C["red"]]
    for U, col in zip((0.3, 0.5, 1.0, 3.0), cols):
        r = rows[np.argmin(np.abs(rows[:, 0] - U))]; tc, ts, D0 = r[3], r[2], r[4]
        T, D = R[f"T_{U}"], R[f"D_{U}"]; m = T <= tc
        b.plot(np.concatenate([[0], T[m] / tc]), np.concatenate([[1], D[m] / D0]), color=col, lw=1.2, label=rf"${U:g}$")
        if (~m).sum() > 1:
            b.plot(T[~m] / tc, D[~m] / D0, color=col, lw=0.9, ls=DASH[2])
            b.plot([1, 1], [0, np.interp(tc, T, D) / D0], color=col, lw=0.7, ls=DASH[1])
    b.set_xlim(0, 1.3); b.set_ylim(0, 1.1); b.set_xlabel(r"$T/T_c$"); b.set_ylabel(r"$\Delta(T)/\Delta(0)$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$U/J$", frameon=False, fontsize=6, title_fontsize=6, handlelength=1.0, loc="lower left", labelspacing=0.2)
    pd = R["pd"]; m = pd[:, 0] < 1.2
    c.plot(pd[m, 0], pd[m, 3] / pd[m, 1], color=C["red"], lw=1.3)
    c.plot(pd[m, 0], pd[m, 2] / pd[m, 1], color=C["green"], lw=1.1, ls=DASH[1])
    c.axhline(1.0, color=C["blue"], lw=0.8); c.plot([0.87], [1.0], "o", color=C["black"], ms=3)
    c.set_xlim(0.2, 1.2); c.set_ylim(0.9, 1.7); c.set_xlabel(r"$U/J$"); c.set_ylabel(r"$T/T_n$"); c.set_title("(c)", loc="left", pad=3)
    n, s, tc = E["n_0.5"], E["s_0.5"], float(E["tc_0.5"])
    n = n[np.argsort(n[:, 0])]; s = s[np.argsort(s[:, 0])]
    m = n[:, 0] >= tc * 0.999; e.plot(n[m, 0] / tc, n[m, 3], color=C["blue"], lw=1.3)
    m = n[:, 0] <= tc * 1.001; e.plot(n[m, 0] / tc, n[m, 3], color=C["blue"], lw=0.9, ls=DASH[2])
    m = s[:, 0] <= tc * 1.001; e.plot(s[m, 0] / tc, s[m, 3], color=C["red"], lw=1.3)
    m = s[:, 0] >= tc * 0.999; e.plot(s[m, 0] / tc, s[m, 3], color=C["red"], lw=0.9, ls=DASH[2])
    e.axhline(0.9297, color=C["gray"], lw=0.8, ls=DASH[1])
    e.set_xlim(0, 2.0); e.set_ylim(0, 1.1); e.set_xlabel(r"$T/T_c$"); e.set_ylabel(r"$S/N$"); e.set_title("(d)", loc="left", pad=3)
    ps.save(fig, F + "fig_c_scsyk_gap")

def fig_spec():
    d = np.load(F + "data_c_scsyk_rf1.npz"); q = np.load(F + "data_c_scsyk_rf2.npz"); tc = float(d["tc"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for k, col in zip((0, 2, 4), (C["gray"], C["blue"], C["red"])):
        w, A, T = d[f"w{k}"], d[f"A{k}"], float(d[f"T{k}"])
        a.semilogy(w, A, color=col, lw=1.0, label=rf"${T/tc:.2f}$")
    a.set_xlim(-0.8, 0.8); a.set_ylim(1e-3, 3e3); a.set_xlabel(r"$\omega/J$"); a.set_ylabel(r"$J A(\omega)$"); a.set_title("(a)", loc="left", pad=3)
    res = q["res"]
    for U, col in zip((0.5, 1.0, 2.0), (C["blue"], C["green"], C["red"])):
        r = res[np.argmin(np.abs(res[:, 0] - U))]; Eg = r[3]
        b.plot(q[f"w_{U}"] / Eg, q[f"cum_{U}"], color=col, lw=1.1, label=rf"${U:g}$")
    b.axvline(3, color=C["gray"], lw=0.7, ls=DASH[1])
    b.set_xlim(0, 10); b.set_ylim(0, 0.5); b.set_xlabel(r"$\omega/E_g$"); b.set_ylabel(r"$\int_0^\omega A$"); b.set_title("(b)", loc="left", pad=3)
    b.legend(title=r"$U/J$", frameon=False, fontsize=6, title_fontsize=6, handlelength=1.0, loc="lower right", labelspacing=0.2)
    ps.save(fig, F + "fig_c_scsyk_spec")

if __name__ == "__main__":
    which = sys.argv[1:] or ["pair", "gap", "spec"]
    for w in which: {"pair": fig_pair, "gap": fig_gap, "spec": fig_spec}[w]()
