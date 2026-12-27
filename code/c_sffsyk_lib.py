"""Library for the chapter c_sffsyk (spectral form factor of q=4 Majorana SYK).

Fast construction of one fermion-parity block of
    H = i^{q/2} sum_{i1<..<iq} J_{i1..iq} psi_i1 ... psi_iq,   <J^2> = (q-1)! J^2 / N^{q-1},
in the Jordan-Wigner basis of ed_syk.py ({psi_i, psi_j} = delta_ij).  Terms are grouped by their
qubit-flip mask a; inside a group every term maps column c to the same row c^a, so the block is
    H[c^a, c] += sum_{I in group} J_I ph_I (-1)^{|c & b_I|},
which is one small matrix-vector product per group (signs stored as int8).

Also: spectral form factors from stored spectra, random-matrix form factors, unfolding helpers.
"""
import itertools
from math import factorial, comb
import numpy as np
import ed_syk


class SectorH:
    def __init__(self, N, q=4, sector=0, dtype=np.complex128):
        self.N, self.q, self.sector, self.dtype = N, q, sector, dtype
        nq = N // 2
        x = np.arange(2 ** nq, dtype=np.int64)
        par = ed_syk.popcount(x) % 2
        self.states = np.where(par == sector)[0]
        D = len(self.states); self.D = D
        pos = np.full(2 ** nq, -1, dtype=np.int64); pos[self.states] = np.arange(D)
        mj = ed_syk.majoranas(N)
        pref = (1j) ** (q // 2)
        terms = []
        for idx in itertools.combinations(range(N), q):
            a, b, ph = ed_syk.product([mj[i] for i in idx])
            terms.append((a, b, pref * ph))
        self.nterms = len(terms)
        a_all = np.array([t[0] for t in terms], dtype=np.int64)
        b_all = np.array([t[1] for t in terms], dtype=np.int64)
        ph_all = np.array([t[2] for t in terms], dtype=np.complex128)
        self.ph = ph_all
        xs = self.states
        self.groups = []
        for a in np.unique(a_all):
            ids = np.where(a_all == a)[0]
            rows = pos[xs ^ a]
            assert np.all(rows >= 0)
            # signs (-1)^{popcount(x & b)} as int8, shape (n_g, D)
            S = np.empty((len(ids), D), dtype=np.int8)
            for k, i in enumerate(ids):
                S[k] = 1 - 2 * (ed_syk.popcount(xs & b_all[i]) % 2)
            self.groups.append((ids, rows.astype(np.int64), S))
        self.cols = np.arange(D)
        self.var = factorial(q - 1) / N ** (q - 1)

    def draw(self, rng, mask=None, scale=1.0):
        """Gaussian couplings with variance (q-1)!/N^{q-1}; optional sparsity mask (bool array)."""
        J = rng.normal(scale=np.sqrt(self.var) * scale, size=self.nterms)
        if mask is not None:
            J = J * mask
        return J

    def build(self, J):
        D = self.D
        H = np.zeros((D, D), dtype=self.dtype)
        Jph = J * self.ph
        for ids, rows, S in self.groups:
            v = Jph[ids] @ S          # (D,)
            H[rows, self.cols] += v.astype(self.dtype)
        return H


def m2_exact(N, q=4):
    """Mean of Tr H^2 / dim:  C(N,q) (q-1)!/N^{q-1} 2^{-q}  (units J^2)."""
    return comb(N, q) * factorial(q - 1) / N ** (q - 1) / 2 ** q


# --------------------------------------------------------------------------- random-matrix form factors
def K_rmt(tau, cls):
    """Connected form factor of unfolded levels (unit mean spacing), tau = t / (2 pi rho).
    cls: 'GOE', 'GUE', 'GSE' (GSE: distinct levels, one per Kramers pair)."""
    tau = np.asarray(tau, dtype=float)
    out = np.ones_like(tau)
    if cls == "GUE":
        return np.minimum(tau, 1.0)
    if cls == "GOE":
        s = tau <= 1
        out[s] = 2 * tau[s] - tau[s] * np.log1p(2 * tau[s])
        l = ~s
        out[l] = 2 - tau[l] * np.log((2 * tau[l] + 1) / (2 * tau[l] - 1))
        return out
    if cls == "GSE":
        s = tau < 2
        with np.errstate(divide="ignore"):
            out[s] = tau[s] / 2 - tau[s] / 4 * np.log(np.abs(1 - tau[s]))
        return out
    raise ValueError(cls)


def rmt_class(N):
    """Class of one parity block of q=4 SYK and the number of copies of each distinct level in the block."""
    r = N % 8
    return {0: ("GOE", 1), 2: ("GUE", 1), 4: ("GSE", 2), 6: ("GUE", 1)}[r]


def distinct_levels(E, N):
    """One level per Kramers doublet for N = 4 mod 8 (E sorted along last axis)."""
    cls, d = rmt_class(N)
    E = np.sort(E, axis=-1)
    return E[..., ::d] if d == 2 else E


# --------------------------------------------------------------------------- SFF helpers
def Zt(E, ts, beta=0.0, weights=None, chunk=64):
    """Z(beta+it) = sum_n w_n e^{-(beta+it)E_n} for each row of E (shape R x D). Returns R x len(ts) complex."""
    E = np.atleast_2d(E)
    R = E.shape[0]
    out = np.empty((R, len(ts)), dtype=np.complex128)
    for r0 in range(0, R, chunk):
        Eb = E[r0:r0 + chunk].astype(np.float64)
        w = np.exp(-beta * Eb) if weights is None else weights[r0:r0 + chunk] * np.exp(-beta * Eb)
        # sum over levels via matrix product: (R_b, D) x (D, T) per row -> loop rows (D large)
        for k in range(Eb.shape[0]):
            out[r0 + k] = np.exp(-1j * np.outer(ts, Eb[k])) @ w[k]
    return out


def logbin(t, y, nb=60, tmin=None, tmax=None):
    """Average y over logarithmic bins of t."""
    tmin = tmin or t[t > 0].min(); tmax = tmax or t.max()
    edges = np.logspace(np.log10(tmin), np.log10(tmax), nb + 1)
    tc, yc = [], []
    for i in range(nb):
        s = (t >= edges[i]) & (t < edges[i + 1])
        if s.sum():
            tc.append(np.exp(np.mean(np.log(t[s])))); yc.append(np.mean(y[..., s], axis=-1))
    return np.array(tc), np.array(yc).T


if __name__ == "__main__":
    # self-test: compare with ed_syk.SYKED for N=12, and the identity Tr_sector H^2 = D sum J^2/16
    rng = np.random.default_rng(0)
    N = 12
    sh = SectorH(N, sector=0)
    ed = ed_syk.SYKED(N, 4)
    J = sh.draw(rng)
    H1 = sh.build(J); H2 = ed.hamiltonian_block(J, 0)
    print("max |H_lib - H_ed| =", np.abs(H1 - H2).max())
    print("Tr H^2 / D =", np.trace(H1 @ H1).real / sh.D, " sum J^2/16 =", np.sum(J ** 2) / 16)
    print("<Tr H^2/dim> formula (N=12):", m2_exact(12))
