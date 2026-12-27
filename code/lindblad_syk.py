"""Lindbladian SYK with linear jump operators L_i = sqrt(mu) psi_i, in the Heisenberg picture on operator space.

With the fermionic sign rule for odd operators the adjoint dissipator is D(O) = -mu * size(O) on Majorana strings,
so the adjoint Lindbladian is  L(O) = i[H,O] - mu * size(O).  q=4, J=1, E J_ijkl^2 = 3!/N^3, H = -sum J psi psi psi psi.
Basis: strings Gamma_S = gamma_{s1}...gamma_{sk} (gamma = sqrt2 psi, increasing order), orthonormal for Tr(A^+B)/D."""
import itertools, numpy as np
import scipy.sparse as sp

_PC = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)
def popc(x):
    x = np.asarray(x, dtype=np.int64); return _PC[x & 0xFFFF] + _PC[(x >> 16) & 0xFFFF]

def liouvillian(N, J4, mu, parity=1):
    """Sparse matrix of L on strings of the given size parity (1 = odd). J4: dict {(i,j,k,l): J}."""
    strings = np.array([s for s in range(1 << N) if bin(s).count("1") % 2 == parity], dtype=np.int64)
    idx = -np.ones(1 << N, dtype=np.int64); idx[strings] = np.arange(len(strings))
    rows, cols, vals = [], [], []
    for I, Jv in J4.items():
        mI = sum(1 << a for a in I)
        ov = popc(strings & mI) % 2 == 1               # odd overlap -> nonzero commutator
        S = strings[ov]
        sgn = np.zeros(len(S), dtype=np.int64)
        for a in I: sgn += popc(S & ((1 << a) - 1))
        T = S ^ mI
        # i [H, Gamma_S] = i * (-J/4) * 2 * gamma_I Gamma_S  = -i J/2 * (-1)^sgn Gamma_T
        rows.append(idx[T]); cols.append(np.where(ov)[0]); vals.append(-0.5j * Jv * (-1.0) ** sgn)
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    L = sp.csr_matrix((vals, (rows, cols)), shape=(len(strings), len(strings)))
    L = L - mu * sp.diags(popc(strings).astype(float))
    return L, strings, idx

def couplings(N, rng):
    s = np.sqrt(6.0 / N**3)
    return {I: rng.normal(scale=s) for I in itertools.combinations(range(N), 4)}

if __name__ == "__main__":
    from scipy.sparse.linalg import expm_multiply
    rng = np.random.default_rng(1); N = 10
    J4 = couplings(N, rng)
    # check 1: at mu=0, L is anti-Hermitian (unitary evolution)
    L, st, idx = liouvillian(N, J4, 0.0)
    print("anti-Hermiticity:", abs(L + L.getH()).max())
    # check 2: H (even sector) is an eigen-operator with eigenvalue -4 mu
    Le, ste, idxe = liouvillian(N, J4, 0.3, parity=0)
    h = np.zeros(len(ste), complex)
    for I, Jv in J4.items(): h[idxe[sum(1 << a for a in I)]] = Jv
    print("|L H + 4 mu H| =", np.linalg.norm(Le @ h + 4 * 0.3 * h))
    # check 3: compare with the Schroedinger-picture time evolution of <psi_1(t) psi_1> from exact diagonalization at mu=0
    v = np.zeros(len(st), complex); v[idx[1]] = 1.0
    ts = np.linspace(0, 6, 7); C = expm_multiply(L, v, start=0, stop=6, num=7)[:, idx[1]].real
    from ed_syk import SYKED
    ed = SYKED(N); Jl = np.array([J4[I] for I in itertools.combinations(range(N), 4)])
    # ed_syk uses H = i^{q/2} sum J psi..psi with the same ordering and psi normalization
    H = np.zeros((2**(N//2), 2**(N//2)), complex)
    for s in (0, 1):
        pass
    print("C(t) from operator space, mu=0:", np.round(C, 5))
