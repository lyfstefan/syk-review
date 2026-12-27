"""Figures of chapter c_bulk (run from code/ after c_bulk_exchange.py, c_bulk_threept.py, c_bulk_thermo.py)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import publication_style as ps

ps.apply_style(); C, DASH = ps.C, ps.DASH


def fig_couplings():
    ex = np.load("../figures/data_c_bulk_exchange.npz"); tp = np.load("../figures/data_c_bulk_threept.npz")
    R, h = ex["R"], ex["h"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    n = np.arange(0, 13)
    a.plot(n, R[n], "o", color=C["blue"], ms=3.5, mfc="none", mew=0.8, label=r"$R_n$")
    a.axhline(6 / np.pi, color=C["blue"], lw=0.8, ls=DASH[1])
    a.set_xlabel(r"$n$"); a.set_ylabel(r"$R_n$"); a.set_ylim(0, 2.2); a.set_title("(a)", loc="left", pad=3)
    a.text(9.5, 6 / np.pi - 0.25, r"$6/\pi$", fontsize=7, color=C["blue"])
    d, o = tp["diag"], tp["ones"]
    def pl(x, y, mk, col, lab):
        neg = y < 0
        b.semilogy(x[neg], -y[neg], mk, color=col, ms=3.5, mew=0.8, label=lab)
        b.semilogy(x[~neg], y[~neg], mk, color=col, ms=3.5, mfc="none", mew=0.8)
    pl(d[:, 0], d[:, 4], "o", C["blue"], r"$|\lambda_{nnn}|$")
    pl(d[:, 0], d[:, 6], "s", C["red"], r"$|\lambda^{(1)}_{nnn}|$")
    pl(o[2:, 0], o[2:, 4], "^", C["green"], r"$|\lambda_{11k}|$")
    b.set_xlabel(r"$n$, $k$"); b.set_ylabel(r"$|\lambda|$"); b.set_title("(b)", loc="left", pad=3)
    b.set_ylim(3, 1e19); b.set_xticks(range(1, 9))
    b.legend(frameon=False, fontsize=7, handlelength=1.2, loc="upper left")
    ps.save(fig, "../figures/fig_c_bulk_couplings")


def fig_thermo():
    d = np.load("../figures/data_c_bulk_thermo.npz")
    T, Ns = d["T"], d["Ns"]
    cols = [C["blue"], C["green"], C["orange"], C["red"], "0.3"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ps.width(2), 2.6), layout="constrained")
    for i, N in enumerate(Ns):
        col = cols[i % len(cols)]
        a.semilogx(T, d[f"y{N}"], color=col, lw=1.0, label=rf"${N}$")
        a.semilogx(T, d[f"ylN{N}"], color=col, lw=0.8, ls=DASH[1])
    a.axhline(1.5, color="k", lw=0.6, ls=":")
    a.set_xlabel(r"$T/J$"); a.set_ylabel(r"$(E-E_0)/T$"); a.set_ylim(0, 2.0); a.set_xlim(T[0], T[-1])
    a.set_title("(a)", loc="left", pad=3)
    a.legend(title=r"$N$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, ncol=2, loc="lower right",
             columnspacing=0.8)
    g, ge, w = d["gam"], d["gerr"], d["wins"]
    mk = ["o", "s"]
    for iw in range(g.shape[1]):
        b.errorbar(Ns + 0.25 * (iw - 0.5), g[:, iw], ge[:, iw], fmt=mk[iw], color=[C["blue"], C["red"]][iw], ms=3.5, mfc="none", mew=0.8,
                   capsize=1.5, elinewidth=0.7, label=rf"${w[iw][0]:g}$--${w[iw][1]:g}$")
    b.axhline(1.5, color="k", lw=0.8, ls=DASH[1])
    b.set_xlabel(r"$N$"); b.set_ylabel(r"$\gamma$"); b.set_ylim(0.8, 1.95); b.set_title("(b)", loc="left", pad=3)
    b.set_xticks(Ns); b.set_xlim(Ns[0] - 1.5, Ns[-1] + 1.5)
    b.legend(title=r"window $T/J$", frameon=False, fontsize=7, title_fontsize=7, handlelength=1.2, loc="upper left", ncol=2,
             columnspacing=0.8)
    ps.save(fig, "../figures/fig_c_bulk_thermo")


if __name__ == "__main__":
    fig_couplings()
    fig_thermo()
