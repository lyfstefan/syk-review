"""ETH diagnostics from exact diagonalization: diagonal matrix elements of 2i psi_1 psi_2
and eigenstate entanglement of mid-spectrum states (one parity sector)."""
import numpy as np
from ed_syk import SYKED

rng = np.random.default_rng(11)
out = {}
for N in [16, 20, 24]:
    ed = SYKED(N)
    Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
    H = ed.hamiltonian_block(Js, 0)
    if np.allclose(H.imag, 0): H = H.real
    E, V = np.linalg.eigh(H)
    # operator O = (2i psi_1 psi_2)(2i psi_3 psi_4) = Z_0 Z_1 -> diagonal in occupation basis
    # (2i psi_1 psi_2 alone is odd under the antiunitary P and has vanishing diagonal elements for N = 0 mod 8)
    xs = ed.x[ed.sectors[0]]
    Odiag = (1 - 2 * (xs & 1)) * (1 - 2 * ((xs >> 1) & 1))
    Onn = np.einsum('in,i,in->n', V.conj(), Odiag, V).real
    out[f"E{N}"] = E / N; out[f"O{N}"] = Onn
    # entanglement of mid-spectrum states for contiguous qubit blocks [0, nA)
    n = N // 2
    D = len(E); mid = np.arange(D // 2 - 20, D // 2 + 20)
    SA = []
    for nA in range(1, n):
        vals = []
        for k in mid:
            psi = np.zeros(2**n, dtype=complex); psi[xs] = V[:, k]
            M = psi.reshape(2**(n - nA), 2**nA)   # low bits = qubits 0..nA-1
            sv = np.linalg.svd(M, compute_uv=False); p = sv**2; p = p[p > 1e-14]
            vals.append(-(p * np.log(p)).sum())
        SA.append(np.mean(vals))
    out[f"S{N}"] = np.array(SA)
    print(N, "done", flush=True)
np.savez("../figures/data_eth.npz", **out)
