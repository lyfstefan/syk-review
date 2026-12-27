"""Exact diagonalization of the Majorana SYK model (Jordan-Wigner, parity blocks).

H = i^{q/2} sum_{i1<...<iq} J_{i1..iq} psi_i1 ... psi_iq,
<J^2> = (q-1)! J^2 / N^{q-1},  {psi_i, psi_j} = delta_ij.

Each Majorana is phase * X^a Z^b on N/2 qubits (a, b bit masks):
  psi_{2k}   = (1/sqrt2)  Z_{<k} X_k   -> a = 1<<k, b = (1<<k)-1,       phase 1/sqrt2
  psi_{2k+1} = (1/sqrt2)  Z_{<k} Y_k   -> a = 1<<k, b = (1<<(k+1))-1,   phase i/sqrt2
Product rule: (X^a Z^b)(X^c Z^d) = (-1)^{|b & c|} X^{a^c} Z^{b^d}.
Matrix element: <x^a| X^a Z^b |x> = (-1)^{|x & b|}.
"""
import itertools
import numpy as np
from math import factorial

def popcount(arr):
    arr = arr.astype(np.uint64)
    c = np.zeros(arr.shape, dtype=np.int64)
    while np.any(arr):
        c += (arr & np.uint64(1)).astype(np.int64)
        arr = arr >> np.uint64(1)
    return c


def majoranas(N):
    ops = []
    for k in range(N // 2):
        ops.append((1 << k, (1 << k) - 1, 1 / np.sqrt(2)))
        ops.append((1 << k, (1 << (k + 1)) - 1, 1j / np.sqrt(2)))
    return ops


def product(ops):
    a, b, ph = 0, 0, 1.0 + 0j
    for (c, d, p) in ops:
        sign = -1 if bin(b & c).count("1") % 2 else 1
        a, b, ph = a ^ c, b ^ d, ph * p * sign
    return a, b, ph


class SYKED:
    def __init__(self, N, q=4):
        self.N, self.q, self.nq = N, q, N // 2
        self.dim = 2 ** self.nq
        mj = majoranas(N)
        self.terms = []
        pref = (1j) ** (q // 2)
        for idx in itertools.combinations(range(N), q):
            a, b, ph = product([mj[i] for i in idx])
            self.terms.append((a, b, pref * ph))
        x = np.arange(self.dim, dtype=np.int64)
        self.x = x
        par = popcount(x) % 2
        self.sectors = [np.where(par == s)[0] for s in (0, 1)]
        # index of each basis state inside its own sector
        self.pos = np.empty(self.dim, dtype=np.int64)
        for sec in self.sectors:
            self.pos[sec] = np.arange(len(sec))
        self.var = factorial(q - 1) / N ** (q - 1)
        self.ptab = 1 - 2 * (popcount(x) % 2)  # (-1)^{popcount}

    def hamiltonian_block(self, Js, sector):
        idx = self.sectors[sector]
        D = len(idx)
        H = np.zeros((D, D), dtype=complex)
        xs = self.x[idx]
        for (a, b, ph), J in zip(self.terms, Js):
            sign = self.ptab[xs & b]
            rows = self.pos[xs ^ a]
            H[rows, np.arange(D)] += J * ph * sign
        return H

    def spectrum(self, rng, sectors=(0, 1)):
        Js = rng.normal(scale=np.sqrt(self.var), size=len(self.terms))
        out = []
        for s in sectors:
            H = self.hamiltonian_block(Js, s)
            if np.allclose(H.imag, 0):
                H = H.real
            out.append(np.linalg.eigvalsh(H))
        return out


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    ed = SYKED(12, 4)
    E = np.concatenate(ed.spectrum(rng))
    print(len(E), E.min(), "sum E^2/dim per N:", np.mean(E**2) / 12, "expected", 1 / (4 * 16))
