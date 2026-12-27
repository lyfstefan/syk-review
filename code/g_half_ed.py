"""G(beta/2) at finite N from ED versus large N: test of the Schwarzian-enhanced 1/N correction -0.61 beta J/N."""
import numpy as np
from ed_syk import SYKED
from sd_solver import SYKSolver

if __name__ == "__main__":
    betas = np.array([2.0, 5.0, 10.0, 20.0, 40.0])
    large = []
    for b in betas:
        s = SYKSolver(b, M=2**15); s.solve(); large.append(-s.Gtau[s.M // 2])
    large = np.array(large); print("large N G(b/2):", np.round(large, 5), flush=True)
    out = {"beta": betas, "large": large}
    rng = np.random.default_rng(9)
    for N, R in [(16, 80), (20, 24), (24, 8), (26, 4)]:
        acc = np.zeros(len(betas)); ed = SYKED(N, 4)
        for r in range(R):
            Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
            E, V = [], []
            for sct in (0, 1):
                e, v = np.linalg.eigh(ed.hamiltonian_block(Js, sct)); E.append(e); V.append(v)
            idx0, idx1 = ed.sectors
            P = np.zeros((len(idx1), len(idx0))); P[ed.pos[idx0 ^ 1], np.arange(len(idx0))] = 1 / np.sqrt(2)
            A2 = np.abs(V[1].conj().T @ P @ V[0]) ** 2
            e0 = min(E[0].min(), E[1].min())
            for k, b in enumerate(betas):
                w0 = np.exp(-b * (E[0] - e0) / 2); w1 = np.exp(-b * (E[1] - e0) / 2)
                Z = (w0**2).sum() + (w1**2).sum()
                acc[k] += 2 * (w1[:, None] * A2 * w0[None, :]).sum() / Z
        out[f"G{N}"] = acc / R
        print(N, np.round(acc / R, 5), "  N*(G/G_inf-1):", np.round(N * (acc / R / large - 1), 3), flush=True)
    np.savez("../figures/data_g_half.npz", **out)
