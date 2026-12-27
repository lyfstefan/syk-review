"""Unfolded spectral form factor of q=4 SYK in one parity sector, N=16 (GOE), 18 (GUE), 20 (GSE)."""
import numpy as np
from ed_syk import SYKED


def unfold(E, deg=11):
    """unfold with a polynomial fit to the cumulative level count of one realization"""
    E = np.sort(E); n = np.arange(1, len(E) + 1)
    x = (E - E.mean()) / E.std()
    p = np.polyfit(x, n, deg)
    return np.polyval(p, x)


out = {}
taus = np.linspace(0.01, 2.5, 250)
for N, R, kramers in [(16, 3000, False), (18, 1500, False), (20, 700, True)]:
    ed = SYKED(N, 4); rng = np.random.default_rng(5)
    Z = np.zeros((R, len(taus)), dtype=complex); nlev = 0
    for r in range(R):
        E = ed.spectrum(rng, sectors=(0,))[0]
        if kramers:
            E = np.sort(E)[::2]
        e = unfold(E)
        D = len(e); sel = e[int(0.25 * D):int(0.75 * D)]   # middle half of the spectrum
        nlev = len(sel)
        Z[r] = np.exp(2j * np.pi * np.outer(taus, sel)).sum(axis=1)
    K = (np.mean(np.abs(Z) ** 2, axis=0) - np.abs(Z.mean(axis=0)) ** 2) / nlev
    out[f"K{N}"] = K
    print(N, nlev, K[[10, 50, 100, 150, 200]], flush=True)
out["tau"] = taus
np.savez("../figures/data_sff_rmt.npz", **out)
