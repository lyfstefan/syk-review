"""Page formula vs. Haar-random states (fixed fermion parity) and SYK mid-spectrum eigenstates."""
import numpy as np
from scipy.special import digamma

def page(m, n):   # exact Page average, m <= n
    if m > n: m, n = n, m
    return digamma(m * n + 1) - digamma(n + 1) - (m - 1) / (2 * n)

def page_parity(nq, nA):
    """Average entropy of a random state with even total parity on nq qubits (Jordan-Wigner), block of nA qubits.
    The reduced state is rho_even (+) rho_odd with blocks of size 2^(nA-1) x 2^(nq-nA-1)."""
    m, n = 2 ** (nA - 1), 2 ** (nq - nA - 1)
    return np.log(2) + page(m, n)          # leading: equal weights; corrections O(1/(mn))

rng = np.random.default_rng(1)
def haar_parity(nq, nA, samples=40):
    x = np.arange(2 ** nq); par = np.array([bin(i).count('1') % 2 for i in x])
    even = x[par == 0]; vals = []
    for _ in range(samples):
        psi = np.zeros(2 ** nq, complex)
        v = rng.normal(size=len(even)) + 1j * rng.normal(size=len(even)); psi[even] = v / np.linalg.norm(v)
        M = psi.reshape(2 ** (nq - nA), 2 ** nA); p = np.linalg.svd(M, compute_uv=False) ** 2; p = p[p > 1e-15]
        vals.append(-(p * np.log(p)).sum())
    return np.mean(vals)

d = np.load("../figures/data_eth.npz")
print(" N  N_A(Maj)   Haar(parity)  Page(parity)  Page(no parity)  maximal   SYK mid-spectrum")
for N in (16, 20, 24):
    nq = N // 2
    for nA in (2, nq // 2 - 1, nq // 2):
        print(f"{N:3d}  {2*nA:3d}     {haar_parity(nq, nA):.4f}      {page_parity(nq, nA):.4f}       {page(2**nA, 2**(nq-nA)):.4f}       {nA*np.log(2):.4f}    {d[f'S{N}'][nA-1]:.4f}")
