import numpy as np, time
from ed_syk import SYKED
T = np.logspace(np.log10(0.004), 0, 120)
rng = np.random.default_rng(17); res = {"T": T}
for N, nreal in [(18, 40), (20, 20), (22, 10), (24, 4), (26, 2)]:
    ed = SYKED(N); S = np.zeros((nreal, len(T)))
    for r in range(nreal):
        E = np.concatenate(ed.spectrum(rng)); e0 = E.min()
        w = np.exp(-(E[None, :] - e0) / T[:, None]); Z = w.sum(1); Em = (w * E[None, :]).sum(1) / Z
        S[r] = np.log(Z) + (Em - e0) / T
    res[f"S{N}"] = S.mean(0)
    y = S.mean(0) - N * 0.232424 - 4 * np.pi**2 * N * 0.00709 * np.sqrt(2) * T
    sl = np.gradient(y, np.log(T)); i = np.argmax(sl[:60])
    print(N, "max slope", sl[i], "at T", T[i], flush=True)
    np.savez("../figures/data_ed_entropy2.npz", **res)
