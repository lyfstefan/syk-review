"""Finite-temperature spectral function: large-N real-frequency solution versus exact diagonalization.
A(w) = (1/Z) sum_{mn} (e^{-beta E_m} + e^{-beta E_n}) |<n|psi_1|m>|^2 delta(w - (E_n - E_m))."""
import numpy as np
from ed_syk import SYKED
from realfreq_solver import solve


def A_ed_T(N, R, beta, bins, rng):
    H = np.zeros(len(bins) - 1)
    for r in range(R):
        ed = SYKED(N, 4); Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
        E, V = [], []
        for s in (0, 1):
            e, v = np.linalg.eigh(ed.hamiltonian_block(Js, s)); E.append(e); V.append(v)
        idx0, idx1 = ed.sectors
        P = np.zeros((len(idx1), len(idx0))); P[ed.pos[idx0 ^ 1], np.arange(len(idx0))] = 1 / np.sqrt(2)
        A2 = np.abs(V[1].conj().T @ P @ V[0]) ** 2          # (n odd, m even)
        e0 = min(E[0].min(), E[1].min())
        w0 = np.exp(-beta * (E[0] - e0)); w1 = np.exp(-beta * (E[1] - e0)); Z = w0.sum() + w1.sum()
        om = (E[1][:, None] - E[0][None, :])                  # E_n(odd) - E_m(even)
        wt = (w0[None, :] + w1[:, None]) * A2 / Z
        h1, _ = np.histogram(om.ravel(), bins=bins, weights=wt.ravel())
        h2, _ = np.histogram(-om.ravel(), bins=bins, weights=wt.ravel())
        H += (h1 + h2)
    return H / R / np.diff(bins)


if __name__ == "__main__":
    beta = 10.0
    bins = np.linspace(-2.0, 2.0, 81); wc = 0.5 * (bins[1:] + bins[:-1])
    w, A, it, d = solve(1 / beta, q=4, J=1.0, wmax=8.0, n=2**15)
    out = {"w": wc, "wl": w, "Al": A}
    rng = np.random.default_rng(6)
    for N, R in [(16, 40), (20, 10), (24, 3)]:
        out[f"A{N}"] = A_ed_T(N, R, beta, bins, rng); print(N, out[f"A{N}"][[40, 45, 50]], flush=True)
    print("largeN A at 0.025,0.275,0.525", np.interp([0.025, 0.275, 0.525], w, A), "norm", np.sum(A) * (w[1] - w[0]))
    np.savez("../figures/data_spec_T.npz", **out)
