"""Exact diagonalization of complex SYK (q=4): spectral asymmetry at finite N versus the Luttinger relation, and level statistics.
H = sum_{i<j, k<l} J_{ij;kl} c_i^+ c_j^+ c_k c_l - mu sum n,  J_{kl;ij} = J_{ij;kl}^*,  E|J|^2 = 2 J^2 / N^3."""
import itertools, numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq
from susy_ed import jw_ops


def build(n, rng):
    cs = jw_ops(n); cd = [c.getH() for c in cs]
    pairs = list(itertools.combinations(range(n), 2)); H = sp.csr_matrix((2**n, 2**n), dtype=complex)
    s = np.sqrt(2.0 / n**3 / 2)
    for a, (i, j) in enumerate(pairs):
        for b, (k, l) in enumerate(pairs):
            if b < a: continue
            Jc = rng.normal(scale=s) + 1j * rng.normal(scale=s)
            if a == b: Jc = np.sqrt(2) * Jc.real
            term = Jc * (cd[i] @ cd[j] @ cs[l] @ cs[k])
            H = H + (term + term.getH() if a != b else term)
    return H.toarray(), cs


def luttinger_E(Q):
    th = brentq(lambda t: -t / np.pi - 0.25 * np.sin(2 * t) - Q, -np.pi / 4 + 1e-12, np.pi / 4 - 1e-12)
    return np.log(np.sin(np.pi / 4 + th) / np.sin(np.pi / 4 - th)) / (2 * np.pi)


if __name__ == "__main__":
    n = 12; beta = 10.0; rng = np.random.default_rng(2); R = 4
    occ = np.array([bin(x).count("1") for x in range(2**n)])
    res = {}
    rr = []
    for r in range(R):
        H, cs = build(n, rng)
        # block diagonalize by particle number
        E = np.zeros(2**n); V = np.zeros((2**n, 2**n), complex)
        for N in range(n + 1):
            idx = np.where(occ == N)[0]
            e, v = np.linalg.eigh(H[np.ix_(idx, idx)]); E[idx] = e; V[np.ix_(idx, idx)] = v
            if len(idx) > 50:
                e = np.sort(e); m = len(e); ee = e[m // 4:3 * m // 4]; sp_ = np.diff(ee)
                rr.append(np.mean(np.minimum(sp_[1:], sp_[:-1]) / np.maximum(sp_[1:], sp_[:-1])))
        C = [V.conj().T @ (c @ V) for c in cs]            # c_i in eigenbasis
        for mu in [0.0, 0.03, 0.06, 0.09]:
            Eg = E - mu * occ; e0 = Eg.min(); w = np.exp(-beta * (Eg - e0)); Z = w.sum()
            Q = (w * occ).sum() / Z / n - 0.5
            def G(tau):    # -<c(tau) c^+> averaged over sites, 0<tau<beta
                tot = 0.0
                for c in C:
                    a2 = np.abs(c) ** 2                    # |<m|c|n>|^2, c: n -> m
                    tot += np.sum(w[None, :] * np.exp(-tau * (Eg[:, None] - Eg[None, :])) * a2)
                return -tot / n / Z
            Eps = np.log(G(beta / 4) / G(3 * beta / 4)) / np.pi
            res.setdefault(mu, []).append((Q, Eps))
    print("mean spacing ratio over sectors:", np.mean(rr), "(GUE 0.600)")
    for mu, v in res.items():
        v = np.array(v); Q = v[:, 0].mean(); Ep = v[:, 1].mean()
        print("mu %.2f  Q %.4f  E_ED %.4f  Luttinger %.4f" % (mu, Q, Ep, luttinger_E(Q) if abs(Q) > 1e-6 else 0.0))
