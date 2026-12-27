"""Late-time infinite-temperature autocorrelation C(t) = 2<psi(t)psi> from ED, compared with large N (Volterra)."""
import numpy as np
from ed_syk import SYKED
from lyapunov_inf import autocorr

if __name__ == "__main__":
    ts = np.logspace(-1, 4, 300); out = {"t": ts}
    tc, Cl = autocorr(40.0, 0.005); out["Clarge"] = np.interp(ts, tc, Cl, right=np.nan)
    for N, R in [(16, 100), (18, 60), (20, 30), (22, 12), (24, 6)]:
        ed = SYKED(N, 4); rng = np.random.default_rng(23); acc = np.zeros(len(ts))
        for r in range(R):
            Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
            E, V = [], []
            for s in (0, 1):
                e, v = np.linalg.eigh(ed.hamiltonian_block(Js, s)); E.append(e); V.append(v)
            idx0, idx1 = ed.sectors
            P = np.zeros((len(idx1), len(idx0))); P[ed.pos[idx0 ^ 1], np.arange(len(idx0))] = 1 / np.sqrt(2)
            A2 = (np.abs(V[1].conj().T @ P @ V[0]) ** 2).ravel()
            w = (E[1][:, None] - E[0][None, :]).ravel()
            D = len(E[0]) + len(E[1])
            # C(t) = (2/D) * 2 * sum_{n odd, m even} |psi|^2 cos(w t)  (both orderings)
            acc += np.array([4 / D * np.sum(A2 * np.cos(w * t)) for t in ts])
        out[f"C{N}"] = acc / R
        print(N, "C at t=1,10,100,1000:", np.round(np.interp([1, 10, 100, 1000], ts, acc / R), 6), flush=True)
    np.savez("../figures/data_ct_late.npz", **out)
