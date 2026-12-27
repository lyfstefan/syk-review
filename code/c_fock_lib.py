"""Mass-deformed SYK in the Fock basis of the quadratic term (library + exact checks).

H = H_4 + H_2,   H_4 = -sum_{i<j<k<l} J_ijkl psi_i psi_j psi_k psi_l,  E J^2 = 6 J^2 / N^3,
                 H_2 = i sum_{i<j} K_ij psi_i psi_j,                    E K^2 = kappa^2 / N,
{psi_i, psi_j} = delta_ij.

Real normal form K = O Lam O^T, Lam = sum_k eps_k (e_{2k-1} e_{2k}^T - e_{2k} e_{2k-1}^T), eps_k >= 0, and chi = O^T psi give
    H_2 = sum_k eps_k (n_k - 1/2),   n_k = c_k^+ c_k,   c_k = (chi_{2k-1} + i chi_{2k}) / sqrt2 .
The Gaussian measure of J_ijkl is O(N) invariant, so H_4 written in the chi's is again an SYK_4 Hamiltonian with independent couplings
of the same variance.  In the Jordan-Wigner basis of ed_syk.py (psi_{2k}, psi_{2k+1} -> qubit k) the occupation states |x> are the
Fock states of H_2:  i psi_{2k} psi_{2k+1} = -Z_k/2 = x_k - 1/2.

Functions here are imported by the c_fock_* run scripts.  Running this file performs the exact checks:
  (1) spectrum of H_4(J) + H_2(K) in the original basis  ==  spectrum of H_4(J') + diag(eps) with the rotated tensor J' (N = 10);
  (2) variances of the Fock-space matrix elements of H_4 at Hamming distance 0, 2, 4 against the closed formulas;
  (3) the density of directly coupled states nu_d = K_d p_d(0) from sampled eps_k against the Gaussian estimate.
"""
import itertools
import numpy as np
from math import comb
from ed_syk import SYKED, popcount

R_GUE, R_GOE, R_POI = 0.5996, 0.5307, 2 * np.log(2) - 1


# ----------------------------------------------------------------------------------------------------------------------
def sample_eps(N, rng):
    """N/2 non-negative normal-form frequencies of a real antisymmetric Gaussian K with E K_ij^2 = 1/N (kappa = 1)."""
    A = rng.normal(scale=np.sqrt(1.0 / N), size=(N, N))
    K = np.triu(A, 1); K = K - K.T
    ev = np.linalg.eigvalsh(1j * K)
    return np.sort(ev[ev > 0]) if N % 2 == 0 else None


def fock_energies(eps, sector, N):
    """Diagonal of H_2 = sum_k eps_k (x_k - 1/2) on the states of one parity sector (ordering of SYKED.sectors)."""
    n = N // 2
    x = np.arange(2 ** n, dtype=np.int64)
    par = popcount(x) % 2
    xs = x[par == sector]
    bits = ((xs[:, None] >> np.arange(n)[None, :]) & 1).astype(float)      # D x n occupations
    return bits @ eps - 0.5 * eps.sum(), bits


def h4_block(ed, rng, sector=0):
    """One realization of the SYK_4 block (complex Hermitian, J = 1) in the Jordan-Wigner = Fock basis."""
    J4 = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
    return ed.hamiltonian_block(J4, sector)


def ratios(E):
    s = np.diff(E)
    r = np.minimum(s[1:], s[:-1]) / np.maximum(np.maximum(s[1:], s[:-1]), 1e-300)
    return r                                                                # r[i] belongs to level i+1


# ----------------------------------------------------------------------------------------------------------------------
# closed formulas of the chapter
def n_neighbours(N):
    n = N // 2
    return comb(n, 2), comb(n, 4)


def var_elements(N, J=1.0):
    """E|V|^2 of the H_4 matrix elements between Fock states at Hamming distance 0 (diagonal), 2 and 4."""
    n = N // 2; s2 = 6 * J**2 / N**3
    return comb(n, 2) * s2 / 16, (n - 2) * s2 / 4, s2


def sigma4(N, J=1.0):
    return np.sqrt(comb(N, 4) * 6 * J**2 / N**3 / 16)


def sigma2(N, kappa=1.0):
    return np.sqrt(comb(N, 2) * kappa**2 / N / 4)


def nu_coupled(eps, bits, E, w=0.25, d=4, nq=16):
    """Density of states at Hamming distance d from a Fock state, at zero energy difference:
    nu_d(n) = #{S, |S| = d : |sum_{k in S} eps_k (1 - 2 n_k)| < w} / (2 w).
    Returns the average over the Fock states in nq energy-quantile bins and over the middle half (kappa = 1 units)."""
    n = len(eps)
    de = eps[None, :] * (1 - 2 * bits)                                       # energy change for flipping mode k
    cnt = np.zeros(len(bits))
    for S in itertools.combinations(range(n), d):
        cnt += (np.abs(de[:, list(S)].sum(1)) < w)
    nu = cnt / (2 * w)
    order = np.argsort(E); D = len(E)
    nus = nu[order]
    binned = np.array([nus[(b * D) // nq:((b + 1) * D) // nq].mean() for b in range(nq)])
    return binned, nus[D // 4:3 * D // 4].mean()


# ----------------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(7)

    # (1) rotation to the eigenbasis of H_2: exact equality of spectra, N = 10 (both parity sectors together)
    N = 10; kap = 1.7
    e4 = SYKED(N, 4); e2 = SYKED(N, 2)
    J4 = rng.normal(scale=np.sqrt(e4.var), size=len(e4.terms))
    A = rng.normal(scale=np.sqrt(1.0 / N), size=(N, N)); K = np.triu(A, 1); K = K - K.T
    J2 = np.array([K[i, j] for i, j in itertools.combinations(range(N), 2)])
    Eorig = np.sort(np.concatenate([np.linalg.eigvalsh(e4.hamiltonian_block(J4, s) + kap * e2.hamiltonian_block(J2, s)) for s in (0, 1)]))
    from scipy.linalg import schur
    T, O = schur(K, output="real")                                            # K = O T O^T, T block diagonal
    eps = np.array([T[2 * k, 2 * k + 1] for k in range(N // 2)])
    for k in range(N // 2):                                                   # make eps_k > 0 by swapping the pair
        if eps[k] < 0:
            O[:, [2 * k, 2 * k + 1]] = O[:, [2 * k + 1, 2 * k]]; eps[k] = -eps[k]
    Jt = np.zeros((N,) * 4)
    for (idx, v) in zip(itertools.combinations(range(N), 4), J4):
        for p in itertools.permutations(range(4)):
            sgn = np.linalg.det(np.eye(4)[list(p)])
            Jt[tuple(idx[i] for i in p)] = sgn * v
    Jr = np.einsum("ijkl,ia,jb,kc,ld->abcd", Jt, O, O, O, O, optimize=True)
    J4r = np.array([Jr[idx] for idx in itertools.combinations(range(N), 4)])
    Erot = []
    for s in (0, 1):
        Ed, _ = fock_energies(eps, s, N)
        Erot.append(np.linalg.eigvalsh(e4.hamiltonian_block(J4r, s) + kap * np.diag(Ed)))
    Erot = np.sort(np.concatenate(Erot))
    print("(1) rotation check N=10: max |E_orig - E_rot| = %.2e" % np.abs(Eorig - Erot).max())
    # H_2 alone: diagonal form against the Majorana bilinear
    H2d = [np.sort(fock_energies(eps, s, N)[0]) for s in (0, 1)]
    H2o = np.sort(np.concatenate([np.linalg.eigvalsh(e2.hamiltonian_block(J2, s)) for s in (0, 1)]))
    print("    H_2 spectrum, diagonal form vs bilinear: %.2e" % np.abs(np.sort(np.concatenate(H2d)) - H2o).max())
    # variance of the rotated couplings (O(N) invariance), single sample: mean J'^2 / (6/N^3)
    print("    rotated couplings: <J'^2>/(6/N^3) = %.3f (210 couplings, one sample)" % (np.mean(J4r**2) / e4.var))

    # (2) matrix-element variances by Hamming distance
    for N, R in [(12, 40), (16, 12)]:
        ed = SYKED(N, 4); xs = ed.x[ed.sectors[0]]
        hd = popcount(xs[:, None] ^ xs[None, :])
        acc = {0: [], 2: [], 4: []}; other = 0.0
        for r in range(R):
            H = h4_block(ed, rng)
            for d in acc:
                acc[d].append(np.mean(np.abs(H[hd == d]) ** 2))
            other = max(other, np.abs(H[hd > 4]).max() if (hd > 4).any() else 0.0)
        v0, v2, v4 = var_elements(N)
        K2, K4 = n_neighbours(N)
        print("(2) N=%d: E|V|^2 ED/formula  d=0: %.3f  d=2: %.3f  d=4: %.3f ; max |H| beyond distance 4: %.1e ; K2, K4 = %d, %d (counted %d, %d)"
              % (N, np.mean(acc[0]) / v0, np.mean(acc[2]) / v2, np.mean(acc[4]) / v4, other, K2, K4,
                 (hd[0] == 2).sum(), (hd[0] == 4).sum()))
        print("    sum rule: v0 + K2 v2 + K4 v4 = %.6f, sigma_4^2 = %.6f" % (v0 + K2 * v2 + K4 * v4, sigma4(N) ** 2))

    # (3) density of directly coupled states at the band centre, sampled eps vs Gaussian estimate K_d / (sqrt(2 pi d) kappa)
    for N in (16, 20, 24):
        a4 = []; a2 = []
        for r in range(20 if N < 24 else 6):
            eps = sample_eps(N, rng); E, bits = fock_energies(eps, 0, N)
            a4.append(nu_coupled(eps, bits, E, d=4)[1]); a2.append(nu_coupled(eps, bits, E, d=2)[1])
        K2, K4 = n_neighbours(N)
        print("(3) N=%d: nu_4 kappa = %.2f (Gaussian %.2f), nu_2 kappa = %.2f (Gaussian %.2f); <eps^2> check done in scan"
              % (N, np.mean(a4), K4 / np.sqrt(8 * np.pi), np.mean(a2), K2 / np.sqrt(4 * np.pi)))
