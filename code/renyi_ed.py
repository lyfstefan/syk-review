"""Second Renyi entropy of the first N_A Majoranas in the thermal state of q=4 SYK by exact diagonalization.
A = first N_A/2 qubits of the Jordan-Wigner chain, so the fermionic and qubit partial traces agree for parity-even states.
Saves ../figures/data_renyi_ed.npz with S2/N for N = 20, 24."""
import numpy as np
from ed_syk import SYKED

BETAS = [1.0, 2.0, 5.0, 10.0]

def run(N, R, seed):
    ed = SYKED(N); rng = np.random.default_rng(seed); dim = ed.dim; nq = N // 2
    S = np.zeros((R, len(BETAS), nq + 1))
    for r in range(R):
        Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
        E, V = [], []
        for s in (0, 1):
            H = ed.hamiltonian_block(Js, s); e, v = np.linalg.eigh(H)
            full = np.zeros((dim, len(e)), complex); full[ed.sectors[s]] = v
            E.append(e); V.append(full)
        E = np.concatenate(E); V = np.hstack(V); E0 = E.min()
        for ib, b in enumerate(BETAS):
            w = np.exp(-b * (E - E0)); w /= w.sum()
            rho = (V * w) @ V.conj().T
            for kA in range(nq + 1):
                dA = 2 ** kA; dB = dim // dA
                rA = np.einsum("iaib->ab", rho.reshape(dB, dA, dB, dA))
                S[r, ib, kA] = -np.log(np.real(np.trace(rA @ rA)))
        print(N, r, np.round(S[r, -1] / N, 4), flush=True)
    return S

if __name__ == "__main__":
    out = {"betas": np.array(BETAS)}
    out["S20"] = run(20, 12, 5); out["S24"] = run(24, 6, 6)
    np.savez("../figures/data_renyi_ed.npz", **out)
