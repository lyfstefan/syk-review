"""Production ED runs: entropy S(T)/N, spectral form factor, level-spacing ratios."""
import sys, time
import numpy as np
from ed_syk import SYKED

out = "../figures/"
rng = np.random.default_rng(2026)
task = sys.argv[1]

if task == "entropy":
    T = np.logspace(np.log10(0.004), 0, 120)
    res = {}
    for N, nreal in [(16, 200), (20, 60), (24, 12), (28, 2)]:
        ed = SYKED(N); t0 = time.time()
        S = np.zeros((nreal, len(T))); E0 = []
        for r in range(nreal):
            E = np.concatenate(ed.spectrum(rng))
            e0 = E.min(); E0.append(e0 / N)
            w = np.exp(-(E[None, :] - e0) / T[:, None])
            Z = w.sum(1); Em = (w * E[None, :]).sum(1) / Z
            S[r] = (np.log(Z) + (Em - e0) / T) / N
        res[f"S{N}"] = S.mean(0); res[f"E0_{N}"] = np.array(E0)
        print(N, "done", time.time() - t0, "E0/N", np.mean(E0), flush=True)
        np.savez(out + "data_ed_entropy.npz", T=T, **res)

elif task == "sff":
    N, nreal = 24, 300
    ed = SYKED(N)
    t = np.logspace(-1, 5, 600)
    g = np.zeros_like(t); Z0 = 0.0
    for r in range(nreal):
        E = ed.spectrum(rng, sectors=(0,))[0]
        Zt = np.exp(-1j * np.outer(t, E)).sum(1)
        g += np.abs(Zt) ** 2; Z0 += len(E) ** 2
    g /= Z0
    np.savez(out + "data_ed_sff.npz", t=t, g=g, D=len(E), N=N)
    print("sff done", flush=True)

elif task == "ratio":
    res = {}
    for N, nreal in [(20, 400), (22, 100), (24, 30)]:
        ed = SYKED(N); rs = []
        for r in range(nreal):
            E = np.sort(ed.spectrum(rng, sectors=(0,))[0])
            if N % 8 == 4:  # Kramers pairs inside the sector (GSE)
                E = E[::2]
            n = len(E); E = E[n // 4: 3 * n // 4]  # middle of the spectrum
            s = np.diff(E); rr = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
            rs.append(rr)
        rs = np.concatenate(rs); res[f"r{N}"] = rs
        print(N, "mean r", rs.mean(), flush=True)
    np.savez(out + "data_ed_ratio.npz", **res)
