"""Infinite-temperature spectral function: exact large-N (Fourier transform of the Volterra solution C(t))
versus exact diagonalization A(w) = (2/D) sum_{mn} |psi_mn|^2 delta(w - (E_n - E_m))."""
import numpy as np
from ed_syk import SYKED
from lyapunov_inf import autocorr


def A_largeN(w, tmax=40.0, dt=0.005):
    t, C = autocorr(tmax, dt)
    win = np.exp(-(t / (0.8 * tmax)) ** 8)            # gentle window to suppress truncation ripples
    return np.array([np.trapz(C * win * np.cos(x * t), t) for x in w]) / np.pi


def A_ed(N, R, bins, rng):
    H = np.zeros(len(bins) - 1)
    for r in range(R):
        ed = SYKED(N, 4)
        Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
        E, V = [], []
        for s in (0, 1):
            e, v = np.linalg.eigh(ed.hamiltonian_block(Js, s)); E.append(e); V.append(v)
        idx0, idx1 = ed.sectors
        P = np.zeros((len(idx1), len(idx0))); P[ed.pos[idx0 ^ 1], np.arange(len(idx0))] = 1 / np.sqrt(2)
        A = V[1].conj().T @ P @ V[0]
        w = (E[1][:, None] - E[0][None, :]).ravel(); a2 = np.abs(A.ravel()) ** 2
        D = len(E[0]) + len(E[1])
        h1, _ = np.histogram(w, bins=bins, weights=a2); h2, _ = np.histogram(-w, bins=bins, weights=a2)
        H += 2 * (h1 + h2) / D
    return H / R / np.diff(bins)


if __name__ == "__main__":
    bins = np.linspace(-2.5, 2.5, 101); wc = 0.5 * (bins[1:] + bins[:-1])
    out = {"w": wc, "A_inf": A_largeN(wc)}
    rng = np.random.default_rng(4)
    for N, R in [(16, 40), (20, 10), (24, 3)]:
        out[f"A{N}"] = A_ed(N, R, bins, rng); print(N, out[f"A{N}"][[50, 60, 70]], flush=True)
    print("largeN", out["A_inf"][[50, 60, 70]], "norm", np.sum(out["A_inf"]) * (wc[1] - wc[0]))
    np.savez("../figures/data_spec_inf.npz", **out)
