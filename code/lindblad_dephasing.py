"""Complex SYK (antisymmetrized, q=4) with dephasing jump operators L_m = sqrt(mu) n_m: exact Liouvillian dynamics for n <= 8.
Heisenberg picture: L+(O) = i[H,O] + mu sum_m (n_m O n_m - {n_m, O}/2), vectorized row-major: vec(A O B) = (A kron B^T) vec(O).
C(t) = 2 <c_0(t) c_0^+> at infinite temperature. Couplings are rescaled so that -C''(0) = J^2/4 with J=1 at mu=0
(the large-N normalization of the damped Volterra equation). Saves ../figures/data_lindblad_dephasing.npz."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from csyk_sector import couplings, sector, antisym_terms, popc

def full_H(n, rng):
    pairs, Jm = couplings(n, rng); at = antisym_terms(n, pairs, Jm); D = 1 << n
    H = np.zeros((D, D), complex)
    for Nf in range(n + 1):
        h, st = sector(n, Nf, pairs, Jm, at); H[np.ix_(st, st)] = h
    return H

def c_op(n, k):
    D = 1 << n; s = np.arange(D); occ = (s >> k) & 1 == 1
    sg = (-1.0) ** popc(s[occ] & ((1 << k) - 1))
    return sp.csr_matrix((sg, (s[occ] ^ (1 << k), s[occ])), shape=(D, D))

def liouvillian(H, n, mu):
    D = H.shape[0]; I = sp.identity(D, format="csr"); Hs = sp.csr_matrix(H)
    L = 1j * (sp.kron(Hs, I) - sp.kron(I, Hs.T))
    s = np.arange(D)
    for m in range(n):
        nm = sp.diags(((s >> m) & 1).astype(float))
        L = L + mu * (sp.kron(nm, nm) - 0.5 * (sp.kron(nm, I) + sp.kron(I, nm)))
    return L.tocsr()

def corr(H, n, mu, ts):
    D = H.shape[0]; c0 = c_op(n, 0); cd = c0.getH().toarray()
    L = liouvillian(H, n, mu); v = c0.toarray().reshape(-1).astype(complex)
    V = expm_multiply(L, v, start=ts[0], stop=ts[-1], num=len(ts))
    return np.array([2 * np.trace(Vk.reshape(D, D) @ cd).real / D for Vk in V])

if __name__ == "__main__":
    import sys
    from lindblad_analysis import volterra
    ts = np.linspace(0, 10, 201); MUS = [0.0, 0.5, 1.0, 2.0]; out = {"t": ts}
    for n, R in ((6, 12), (7, 6), (8, 3)):
        rng = np.random.default_rng(40 + n); acc = np.zeros((len(MUS), len(ts)))
        for r in range(R):
            H = full_H(n, rng)
            c0 = c_op(n, 0).toarray(); D = 1 << n
            # -C''(0) = 2 Tr([H,[H,c]] c+)/D  -> rescale H so that it equals 1/4
            Hc = H @ c0 - c0 @ H; c2 = 2 * np.trace((H @ Hc - Hc @ H) @ c0.conj().T).real / D
            H = H * np.sqrt(0.25 / c2)
            for i, mu in enumerate(MUS): acc[i] += corr(H, n, mu, ts)
        out[f"C{n}"] = acc / R; print(n, "done", np.round(out[f"C{n}"][:, ::40], 4), flush=True)
    for mu in MUS:
        t, Cv = volterra(mu / 2, 10.0, 201); out[f"V{mu}"] = Cv
    np.savez("../figures/data_lindblad_dephasing.npz", **out)
    # exact checks for one n=6 realization: number of steady states and energy relaxation
    rng = np.random.default_rng(7); H = full_H(6, rng); L = liouvillian(H, 6, 0.5).toarray()
    ev = np.linalg.eigvals(L); print("n=6, mu=0.5: zero modes", np.sum(np.abs(ev) < 1e-9), " (charge sectors: 7, and their powers of N within the commutant)")
