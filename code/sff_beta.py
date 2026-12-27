"""Unnormalized spectral form factor g(beta,t) = <|Z(beta+it)|^2>/<Z(beta)>^2 for one parity sector, N = 16..24,
and the dip time versus N."""
import numpy as np
from ed_syk import SYKED

if __name__ == "__main__":
    beta = 1.0; ts = np.logspace(-1, 4.5, 400); out = {"t": ts}
    for N, R in [(16, 600), (18, 400), (20, 200), (22, 100), (24, 40)]:
        ed = SYKED(N, 4); rng = np.random.default_rng(3)
        Zt = np.zeros((R, len(ts)), complex); Zb = np.zeros(R); Z2 = np.zeros(R)
        for r in range(R):
            E = ed.spectrum(rng, sectors=(0,))[0]
            Zt[r] = np.exp(-(beta + 1j * ts[:, None]) * E[None, :]).sum(1)
            Zb[r] = np.exp(-beta * E).sum(); Z2[r] = np.exp(-2 * beta * E).sum()
        g = np.mean(np.abs(Zt) ** 2, 0) / np.mean(Zb) ** 2
        gd = np.abs(Zt.mean(0)) ** 2 / np.mean(Zb) ** 2
        out[f"g{N}"] = g; out[f"gd{N}"] = gd; out[f"plat{N}"] = np.mean(Z2) / np.mean(Zb) ** 2
        # dip: minimum of log-smoothed g
        lg = np.convolve(np.log(g), np.ones(9) / 9, mode="same"); i = np.argmin(lg[10:-10]) + 10
        out[f"tdip{N}"] = ts[i]
        print(N, "t_dip", ts[i], "g_min", g[i], "plateau", out[f"plat{N}"], flush=True)
    np.savez("../figures/data_sff_beta.npz", **out)
