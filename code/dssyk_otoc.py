"""Four-point functions of double-scaled SYK from chord diagrams with two matter chords.

Open-chord states: H-chords are counted in segments separated by the open matter chords (in order of opening).
  no matter chord:  |n>,            T|n> = |n+1> + [n]_q |n-1>
  one (m1):        |n0,n1>,         closing an H-chord in segment 0 crosses the n1 later H-chords and m1: [n0]_q q^{n1} qt
  two (m1,m2):     |n0,n1,n2>,      segment 0: [n0] q^{n1+n2} qt^2, segment 1: [n1] q^{n2} qt, segment 2: [n2]
Closing m1 while m2 is open (crossed diagram) gives qt^{n1+n2} * q^{Delta^2} (crossing with m2) and merges segments 0 and 1.
H = JJ T with JJ = calJ/sqrt(lambda), q = e^{-lambda}, qt = q^Delta. Two different random matter operators of the same dimension are used,
so that the only Wick contraction is the crossed (or the uncrossed) one."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

def qint(n, q):
    return (1 - q ** n) / (1 - q)

class Chords:
    def __init__(self, lam, Delta, nmax):
        self.q = q = np.exp(-lam); self.qt = q ** Delta; self.q12 = q ** (Delta * Delta)
        self.JJ = 1 / np.sqrt(lam); self.nmax = nmax
        # index maps
        self.s0 = [(n,) for n in range(nmax + 1)]
        self.s1 = [(a, b) for a in range(nmax + 1) for b in range(nmax + 1 - a)]
        self.s2 = [(a, b, c) for a in range(nmax + 1) for b in range(nmax + 1 - a) for c in range(nmax + 1 - a - b)]
        self.i0 = {s: i for i, s in enumerate(self.s0)}; self.i1 = {s: i for i, s in enumerate(self.s1)}; self.i2 = {s: i for i, s in enumerate(self.s2)}
        self.T0 = self._T(self.s0, self.i0); self.T1 = self._T(self.s1, self.i1); self.T2 = self._T(self.s2, self.i2)

    def _T(self, states, idx):
        q, qt = self.q, self.qt; r, c, v = [], [], []
        for j, s in enumerate(states):
            k = len(s)
            up = s[:-1] + (s[-1] + 1,)
            if up in idx: r.append(idx[up]); c.append(j); v.append(1.0)
            for seg in range(k):
                if s[seg] == 0: continue
                later = sum(s[seg + 1:]); nm = k - 1 - seg            # H-chords and matter chords opened later
                w = qint(s[seg], q) * q ** later * qt ** nm
                dn = s[:seg] + (s[seg] - 1,) + s[seg + 1:]
                r.append(idx[dn]); c.append(j); v.append(w)
        n = len(states)
        return sp.csr_matrix((v, (r, c)), shape=(n, n)) * self.JJ

    def evolve(self, T, vec, z):
        return expm_multiply(-z * T, vec)

    def open0to1(self, v):
        out = np.zeros(len(self.s1), complex)
        for i, (n,) in enumerate(self.s0): out[self.i1[(n, 0)]] += v[i]
        return out

    def open1to2(self, v):
        out = np.zeros(len(self.s2), complex)
        for i, (a, b) in enumerate(self.s1):
            if (a, b, 0) in self.i2: out[self.i2[(a, b, 0)]] += v[i]
        return out

    def close1in1(self, v):          # close m1 with one matter chord open: (n0,n1) -> (n0+n1), weight qt^{n1}
        out = np.zeros(len(self.s0), complex)
        for i, (a, b) in enumerate(self.s1): out[self.i0[(a + b,)]] += v[i] * self.qt ** b
        return out

    def close1in2(self, v):          # crossed: close m1 while m2 open: (n0,n1,n2) -> (n0+n1, n2), weight qt^{n1+n2} q^{Delta^2}
        out = np.zeros(len(self.s1), complex)
        for i, (a, b, c) in enumerate(self.s2): out[self.i1[(a + b, c)]] += v[i] * self.qt ** (b + c) * self.q12
        return out

    def vac(self):
        v = np.zeros(len(self.s0), complex); v[0] = 1.0; return v

    def Z(self, beta):
        return self.evolve(self.T0, self.vac(), beta)[0].real

    def two_point(self, beta, tau):
        v = self.open0to1(self.vac()); v = self.evolve(self.T1, v, tau); v = self.close1in1(v)
        return (self.evolve(self.T0, v, beta - tau)[0] / self.Z(beta))

    def crossed(self, z1, z2, z3, z4):
        """O1 at 0, O2 after z1, O1 after z2, O2 after z3, then z4 back to the start: chords (1,3),(2,4) cross."""
        v = self.open0to1(self.vac()); v = self.evolve(self.T1, v, z1)
        v = self.open1to2(v); v = self.evolve(self.T2, v, z2)
        v = self.close1in2(v); v = self.evolve(self.T1, v, z3)
        v = self.close1in1(v); v = self.evolve(self.T0, v, z4)
        return v[0]

if __name__ == "__main__":
    from dssyk_2pt import g_ds
    lam, D, bJ = 0.2, 0.25, 6.0
    for nmax in (30, 45):
        c = Chords(lam, D, nmax)
        g = c.two_point(bJ, bJ / 2).real
        print(nmax, len(c.s2), "G(beta/2) chords:", g, " dssyk_2pt:", g_ds(lam, bJ, D, np.array([0.5]))[0])
        Z = c.Z(bJ); F0 = c.crossed(bJ / 4, bJ / 4, bJ / 4, bJ / 4).real / Z
        print("   Euclidean crossed F/G^2 =", F0 / g**2)
