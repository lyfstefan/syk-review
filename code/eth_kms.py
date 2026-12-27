"""ETH test with single eigenstates: for |m> in a narrow window around E, the matrix elements of psi_1 obey
   log[S(w)/S(-w)] = log[rho(E+w)/rho(E-w)] - log[rho(E+w/2)/rho(E-w/2)]      (*)
if |<n|psi|m>|^2 = exp(-S(Ebar)) |f(Ebar,w)|^2 with Ebar=(E_m+E_n)/2 and |f|^2 smooth and even in w.
For small w the right side is beta(E) w (KMS from a single eigenstate)."""
import numpy as np
from ed_syk import SYKED


def run(N=24, R=3, seed=8, centers=(-0.8, -0.6, -0.4, -0.2), half=0.03):
    rng = np.random.default_rng(seed)
    bins = np.linspace(-0.6, 0.6, 25); wc = 0.5 * (bins[1:] + bins[:-1]); pos = wc > 0
    acc = {c: [np.zeros(len(wc)), 0, []] for c in centers}
    for r in range(R):
        ed = SYKED(N, 4); Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
        E, V = [], []
        for s in (0, 1):
            e, v = np.linalg.eigh(ed.hamiltonian_block(Js, s)); E.append(e); V.append(v)
        idx0, idx1 = ed.sectors
        P = np.zeros((len(idx1), len(idx0))); P[ed.pos[idx0 ^ 1], np.arange(len(idx0))] = 1 / np.sqrt(2)
        A = np.abs(V[1].conj().T @ P @ V[0]) ** 2
        lr = lambda x, wd=0.04: np.log(np.sum(np.exp(-0.5 * ((E[1] - x) / wd) ** 2)))
        for c in centers:
            m = np.where(np.abs(E[0] - c) < half)[0]
            w = (E[1][:, None] - E[0][None, m]).ravel(); a = A[:, m].ravel()
            h, _ = np.histogram(w, bins=bins, weights=a); acc[c][0] += h; acc[c][1] += len(m)
            pred = np.array([lr(c + x) - lr(c - x) - lr(c + x / 2) + lr(c - x / 2) for x in wc[pos]])
            acc[c][2].append(pred)
    out = []
    for c in centers:
        h = acc[c][0]; meas = np.log(h[pos] / h[~pos][::-1]); pred = np.mean(acc[c][2], axis=0)
        out.append((c, acc[c][1], wc[pos], meas, pred))
        print(c, acc[c][1], np.round(meas[:6], 3), np.round(pred[:6], 3), flush=True)
    return out


if __name__ == "__main__":
    out = run()
    np.save("../figures/data_eth_kms.npy", np.array(out, dtype=object), allow_pickle=True)
