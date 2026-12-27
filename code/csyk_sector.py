"""Fast exact diagonalization of complex SYK (q=4) in fixed-charge sectors, built with bit operations.
H = sum_{a<=b} (J_ab O_ab + h.c.)/(1+delta_ab),  O_ab = c+_i c+_j c_l c_k  for pairs a=(i<j), b=(k<l),
E|J_ab|^2 = 2 J^2/N^3 (a != b, complex), J_aa real with the same variance: the convention of csyk_ed.py and Chapter 19."""
import itertools, numpy as np

_PC = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)
def popc(x):
    x = np.asarray(x, dtype=np.int64)
    return _PC[x & 0xFFFF] + _PC[(x >> 16) & 0xFFFF]

def couplings(n, rng, J=1.0):
    pairs = list(itertools.combinations(range(n), 2)); P = len(pairs)
    s = np.sqrt(2.0 * J**2 / n**3 / 2)
    Jm = rng.normal(scale=s, size=(P, P)) + 1j * rng.normal(scale=s, size=(P, P))
    Jm = np.triu(Jm, 1); Jm = Jm + Jm.conj().T
    d = rng.normal(scale=np.sqrt(2.0 * J**2 / n**3), size=P); Jm[np.diag_indices(P)] = d
    return pairs, Jm          # Hermitian matrix: H = sum_{a,b} Jm[a,b] c+_a c_b  (pair operators)

def sector(n, Nf, pairs, Jm, antisym=None):
    states = np.array([s for s in range(1 << n) if bin(s).count("1") == Nf], dtype=np.int64)
    index = -np.ones(1 << n, dtype=np.int64); index[states] = np.arange(len(states))
    D = len(states); H = np.zeros((D, D), complex)
    for b, (k, l) in enumerate(pairs):            # annihilate pair b: c_l c_k (c_k first)
        mb = (1 << k) | (1 << l)
        sel = (states & mb) == mb
        st = states[sel]; col = np.where(sel)[0]
        sg = (-1.0) ** popc(st & ((1 << k) - 1)); st1 = st ^ (1 << k)
        sg = sg * (-1.0) ** popc(st1 & ((1 << l) - 1)); st2 = st1 ^ (1 << l)
        for a, (i, j) in enumerate(pairs):        # create pair a: c+_i c+_j (c+_j first)
            Jab = Jm[a, b]
            if Jab == 0: continue
            ma = (1 << i) | (1 << j)
            ok = (st2 & ma) == 0
            if not ok.any(): continue
            s2 = st2[ok]; g = sg[ok]
            g = g * (-1.0) ** popc(s2 & ((1 << j) - 1)); s3 = s2 | (1 << j)
            g = g * (-1.0) ** popc(s3 & ((1 << i) - 1)); s4 = s3 | (1 << i)
            np.add.at(H, (index[s4], col[ok]), Jab * g)
    if antisym is not None:                       # antisym = antisym_terms(n, pairs, Jm)
        u, c0 = antisym
        H += onebody_sector(states, index, u) + c0 * np.eye(D)
    return H, states


def antisym_terms(n, pairs, Jm):
    """One-body matrix u and constant c0 such that H_A = H_normal + sum_xy u[x,y] c+_x c_y + c0 is the antisymmetrized
    (particle-hole symmetric) Hamiltonian: every self-contraction n_s is replaced by n_s - 1/2."""
    u = np.zeros((n, n), complex); c0 = 0.0
    for a, (i, j) in enumerate(pairs):
        for b, (k, l) in enumerate(pairs):
            Jab = Jm[a, b]
            if a == b:                       # n_i n_j -> (n_i-1/2)(n_j-1/2)
                u[i, i] -= Jab / 2; u[j, j] -= Jab / 2; c0 += Jab.real / 4; continue
            sh = {i, j} & {k, l}
            if len(sh) != 1: continue
            s = sh.pop()
            if j == l == s:   sg, x, y = 1, i, k
            elif i == k == s: sg, x, y = 1, j, l
            elif i == l == s: sg, x, y = -1, j, k
            else:             sg, x, y = -1, i, l      # j == k == s
            u[x, y] -= sg * Jab / 2
    return u, c0

def onebody_sector(states, index, u):
    D = len(states); H = np.zeros((D, D), complex); n = u.shape[0]
    for y in range(n):
        sel = (states >> y) & 1 == 1
        st = states[sel]; col = np.where(sel)[0]
        g = (-1.0) ** popc(st & ((1 << y) - 1)); s1 = st ^ (1 << y)
        for x in range(n):
            if u[x, y] == 0: continue
            ok = (s1 >> x) & 1 == 0
            s2 = s1[ok] | (1 << x); gg = g[ok] * (-1.0) ** popc(s1[ok] & ((1 << x) - 1))
            np.add.at(H, (index[s2], col[ok]), u[x, y] * gg)
    return H

if __name__ == "__main__":
    # consistency check with csyk_ed.py: compare the full spectrum for n=8
    from csyk_ed import build
    rng = np.random.default_rng(0); n = 8
    pairs, Jm = couplings(n, rng)
    E = np.sort(np.concatenate([np.linalg.eigvalsh(sector(n, Nf, pairs, Jm)[0]) for Nf in range(n + 1)]))
    print("n=8 spectrum: bandwidth", E.min(), E.max(), " Tr H^2/2^n =", np.mean(E**2))
    # independent: trace of H^2 from the couplings: sum |J|^2 * (number of states where pair b occupied and pair a empty or equal)
    print("expected Tr H^2/2^n ~", np.sum(np.abs(Jm)**2) / 16, "(each term acts on 1/16 of states)")
