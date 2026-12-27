"""Exact diagonalization for the glassiness chapter (prefix c_glass).

Two families of models on n qubits (Hilbert space dimension D = 2^n):

  * Majorana SYK, N = 2n Majoranas, q = 4, review normalization E J^2 = 3! J^2 / N^3
    (reuses ed_syk.majoranas / ed_syk.product).
  * q-local Pauli-string ("quantum q-spin") model
        H = sum_{i1<...<iq} sum_{a1..aq in {x,y,z}} J^{a1..aq}_{i1..iq} s^{a1}_{i1} ... s^{aq}_{iq},
        E J^2 = n eps^2 / (3^q C(n,q))   (-> q! eps^2/(3^q n^{q-1}) at large n),
    so that (1/n) E Tr H^2 / D = eps^2 exactly.  SYK uses the same exact normalization,
    E J_I^2 = n 2^q eps^2 / C(N,q) = (q-1)! J_N^2 / N^{q-1}, with J_N -> sqrt(32) eps as N -> inf.

Energy unit: eps = 1, the infinite-temperature energy standard deviation per qubit.
For SYK q=4 at large N this means J = sqrt(32) eps (E Tr H^2/D -> N J^2/(q 2^q) = n J^2/32).

Every Pauli string (or Majorana string) is stored as (a, b, ph): the operator ph * X^a Z^b,
acting as X^a Z^b |x> = (-1)^{|x & b|} |x ^ a>.  Y = i X Z.
"""
import itertools
from math import factorial, comb
import numpy as np

import ed_syk


def ptable(D):
    x = np.arange(D, dtype=np.int64)
    return 1 - 2 * (ed_syk.popcount(x) % 2)


def pauli_terms(n, q):
    """All 3^q C(n,q) Pauli strings of weight q, as (a, b, ph)."""
    out = []
    for sites in itertools.combinations(range(n), q):
        for alph in itertools.product((0, 1, 2), repeat=q):  # 0=x,1=y,2=z
            a = b = 0
            ny = 0
            for s, al in zip(sites, alph):
                if al == 0:
                    a |= 1 << s
                elif al == 1:
                    a |= 1 << s; b |= 1 << s; ny += 1
                else:
                    b |= 1 << s
            out.append((a, b, (1j) ** ny))
    return out


def syk_terms(N, q=4):
    mj = ed_syk.majoranas(N)
    pref = (1j) ** (q // 2)
    out = []
    for idx in itertools.combinations(range(N), q):
        a, b, ph = ed_syk.product([mj[i] for i in idx])
        out.append((a, b, pref * ph))
    return out


MAGIC = np.array([[1, 1j, 0, 0], [0, 0, 1j, 1], [0, 0, 1j, -1], [1, -1j, 0, 0]]) / np.sqrt(2)
# columns: (|00>+|11>)/sqrt2, i(|00>-|11>)/sqrt2, i(|01>+|10>)/sqrt2, (|01>-|10>)/sqrt2 in the
# pair basis d = x_{2k} + 2 x_{2k+1}.  In the product of these pair bases the antiunitary
# T = prod_i (i sigma^y_i) K acts as complex conjugation, so a T-invariant H is real.


def magic_transform(A, n):
    """B^dagger A B with B = (x) over qubit pairs of MAGIC (n even)."""
    n2 = n // 2
    D = 2 ** n
    T = A.reshape((4,) * (2 * n2))
    Md = MAGIC.conj().T
    for j in range(n2):          # row digits: axis j <-> digit n2-1-j
        T = np.moveaxis(np.tensordot(Md, T, axes=([1], [j])), 0, j)
    for j in range(n2):          # column digits
        T = np.moveaxis(np.tensordot(T, MAGIC, axes=([n2 + j], [0])), -1, n2 + j)
    return T.reshape(D, D)


class Model:
    """kind = 'syk' (q=4 Majorana, N=2n) or 'spin' (q-local Pauli strings on n qubits)."""

    def __init__(self, kind, n, q):
        self.kind, self.n, self.q = kind, n, q
        self.D = 2 ** n
        self.x = np.arange(self.D, dtype=np.int64)
        self.pt = ptable(self.D)
        if kind == "syk":
            self.N = 2 * n
            self.terms = syk_terms(self.N, q)
            # exact normalization (1/D) E Tr H^2 = n eps^2; J_N defined by var = (q-1)! J_N^2 / N^(q-1)
            self.var = n * 2.0 ** q / comb(self.N, q)
            self.J = np.sqrt(self.var * self.N ** (q - 1) / factorial(q - 1))
            mj = ed_syk.majoranas(self.N)
            a, b, ph = ed_syk.product([mj[0], mj[1]])
            # psi_0 (norm 1/2) and O_01 = i psi_0 psi_1 (norm 1/4)
            self.ops = {"psi": [(mj[0], 0.5)], "bil": [((a, b, 1j * ph), 0.25)]}
        else:
            self.terms = pauli_terms(n, q)
            self.var = n / (3 ** q * comb(n, q))   # exact: (1/D) E Tr H^2 = n eps^2
            # sigma^z on sites 0 and 1 (the ensemble is statistically SU(2) invariant, so x, y, z are equivalent)
            self.ops = {"sig": [((0, 1, 1.0 + 0j), 1.0), ((0, 2, 1.0 + 0j), 1.0)]}
        # real (magic) basis for T-invariant spin models: q even, n even
        self.real = (kind == "spin" and q % 2 == 0 and n % 2 == 0)
        if self.real:
            self.dense_ops = {}
            for key, lst in self.ops.items():
                mats = []
                for op, nrm in lst:
                    O = magic_transform(self.apply(op, np.eye(self.D, dtype=complex)), n)
                    # sigma is T-odd: O = i A with A real antisymmetric
                    assert np.abs(O.real).max() < 1e-12
                    mats.append(np.ascontiguousarray(O.imag))
                self.dense_ops[key] = mats
        # group terms by flip mask a for fast assembly
        self.groups = {}
        for k, (a, b, ph) in enumerate(self.terms):
            self.groups.setdefault(a, []).append((k, b, ph))

    def exact_var(self):
        """(1/D) E Tr H^2 for this finite n (each string squares to |ph|^2 * 1)."""
        nrm = 1.0 if self.kind == "spin" else 2.0 ** (-self.q)
        return len(self.terms) * self.var * nrm

    def hamiltonian(self, rng):
        Js = rng.normal(scale=np.sqrt(self.var), size=len(self.terms))
        D, x, pt = self.D, self.x, self.pt
        H = np.zeros((D, D), dtype=complex)
        for a, lst in self.groups.items():
            col = np.zeros(D, dtype=complex)
            for (k, b, ph) in lst:
                col += Js[k] * ph * pt[x & b]
            H[x ^ a, x] += col
        if self.real:
            H = magic_transform(H, self.n)
            assert np.abs(H.imag).max() < 1e-10 * max(1.0, np.abs(H.real).max())
            H = np.ascontiguousarray(H.real)
        return H, Js

    def sectors(self):
        par = ed_syk.popcount(self.x) % 2
        return [np.where(par == p)[0] for p in (0, 1)]

    def eig_blocks(self, H):
        """SYK: diagonalize the two parity blocks; returns E (sorted), list of (sector rows, V_block, column slice)."""
        secs = self.sectors()
        Es, blocks, off = [], [], 0
        for sec in secs:
            e, v = np.linalg.eigh(H[np.ix_(sec, sec)])
            Es.append(e); blocks.append((sec, v, slice(off, off + len(e)))); off += len(e)
        E = np.concatenate(Es)
        order = np.argsort(E)
        return E, blocks, order

    def op_eig_blocks(self, key, i, blocks, order):
        op, nrm = self.ops[key][i]
        D = self.D
        W = np.zeros((D, D))
        for (sec_s, v_s, sl_s) in blocks:
            full = np.zeros((D, v_s.shape[1]), dtype=complex)
            full[sec_s] = v_s
            Ov = self.apply(op, full)
            for (sec_t, v_t, sl_t) in blocks:
                blk = Ov[sec_t]
                if np.abs(blk).max() == 0:
                    continue
                W[sl_t, sl_s] = np.abs(v_t.conj().T @ blk) ** 2 / nrm
        return W[np.ix_(order, order)]

    def op_eig(self, key, i, V):
        """|<n|O|m>|^2 / <O^2> for operator i of class key, eigenvectors V."""
        op, nrm = self.ops[key][i]
        if self.real:
            A = self.dense_ops[key][i]
            Oe = V.T @ (A @ V)
        else:
            Oe = V.conj().T @ self.apply(op, V)
        return np.abs(Oe) ** 2 / nrm

    def apply(self, op, V):
        """(op) @ V for op = (a, b, ph)."""
        a, b, ph = op
        W = np.empty_like(V)
        W[self.x ^ a] = (ph * self.pt[self.x & b])[:, None] * V
        return W


def op_stats(E, W, betas, tws, tol=1e-9):
    """From W_nm = |O_nm|^2 (symmetric): for all beta
       chi(beta)  = int_0^beta <O(tau)O(0)> dtau = (1/Z) sum_nm W_nm (p_m - p_n)/(E_n - E_m)
                  = (2/Z) sum_m p_m u_m + (beta/Z) sum_m p_m d_m,
         u_m = sum_{n non-deg} W_nm/(E_n-E_m),  d_m = sum_{n deg m} W_nm  (exact identity, W symmetric);
       q_tw(beta) = (1/Z) sum_nm p_n W_nm exp(-(E_n-E_m)^2 t_w^2/2)   (t_w = inf: exact degeneracies d_m)."""
    Es = E - E[0]
    dE = E[:, None] - E[None, :]
    deg = np.abs(dE) < tol
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(deg, 0.0, W / np.where(deg, 1.0, dE))
    u = R.sum(axis=0)
    del R
    d = np.where(deg, W, 0.0).sum(axis=0)
    rows = [d]
    for tw in tws:
        if not np.isinf(tw):
            rows.append(np.sum(W * np.exp(-0.5 * (dE * tw) ** 2), axis=1))
    chi, q = [], []
    for b in betas:
        p = np.exp(-b * Es); Z = p.sum()
        chi.append((2 * p @ u + b * p @ d) / Z)
        q.append([p @ r / Z for r in rows])
    return np.array(chi), np.array(q).T


def kubo_chi(E, W, betas):
    """Direct (slow) evaluation, used only as a check of op_stats."""
    E = E - E[0]
    dE = E[:, None] - E[None, :]
    out = []
    for b in betas:
        p = np.exp(-b * E)
        Z = p.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            K = (p[None, :] - p[:, None]) / dE
        deg = np.abs(dE) < 1e-9
        K[deg] = (b * p[:, None] * np.ones_like(dE))[deg]
        out.append(np.sum(W * K) / Z)
    return np.array(out)


def autocorr_t(E, W, beta, ts, cut=1e-13):
    """C(t) = Re (1/Z) sum_nm e^{-beta E_n} W_nm cos((E_n-E_m) t); rows with p_n < cut dropped."""
    E = E - E[0]
    p = np.exp(-beta * E); p /= p.sum()
    keep = p > cut
    Wk, pk, Ek = W[keep], p[keep], E[keep]
    out = []
    for t in ts:
        u = np.exp(1j * E * t)
        out.append(np.real(np.sum(pk * u[keep] * (Wk @ np.conj(u)))))
    return np.array(out)


def rstat(levels):
    """Mean adjacent-gap ratio <min(s_k,s_{k+1})/max(...)> of a sorted level list."""
    s = np.diff(levels)
    s = s[s > 1e-9]
    r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
    return r


if __name__ == "__main__":
    # exact checks: variance normalization, Hermiticity, operator norms, Majorana anticommutator
    rng = np.random.default_rng(0)
    for kind, n, q in [("spin", 6, 2), ("spin", 6, 3), ("spin", 6, 4), ("syk", 6, 4)]:
        m = Model(kind, n, q)
        H, _ = m.hamiltonian(rng)
        print(kind, n, q, "herm err", np.abs(H - H.conj().T).max(),
              "Tr H^2/D / exact_var (one sample)", (np.trace(H @ H).real / m.D) / m.exact_var(),
              "exact_var/n", m.exact_var() / n)
        for key, lst in m.ops.items():
            for op, nrm in lst:
                O = m.apply(op, np.eye(m.D, dtype=complex))
                print("   op", key, "herm", np.abs(O - O.conj().T).max(), "O^2 =", np.trace(O @ O).real / m.D, "expected", nrm)
    m = Model("spin", 6, 3); H, _ = m.hamiltonian(rng); E, V = np.linalg.eigh(H)
    O = V.conj().T @ m.apply(m.ops["sig"][0][0], V); W = np.abs(O) ** 2
    bs = np.array([0.1, 1.0, 10.0, 100.0])
    print("op_stats vs direct chi:", np.abs(op_stats(E, W, bs, [np.inf])[0] - kubo_chi(E, W, bs)).max())
    m = Model("syk", 4, 4)
    mj = ed_syk.majoranas(8)
    P = [m.apply(o, np.eye(16, dtype=complex)) for o in mj]
    print("max |{psi_i,psi_j} - delta_ij| =", max(np.abs(P[i] @ P[j] + P[j] @ P[i] - (i == j) * np.eye(16)).max() for i in range(8) for j in range(8)))
