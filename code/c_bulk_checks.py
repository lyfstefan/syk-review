"""Checks of the closed forms used in chapter c_bulk:
 (1) contact integral I1 (Selberg form) vs direct 2D integration;
 (2) planar integral I2 (four small-z regions, 4F3 at z=1) vs direct 3D integration of GR (3.24);
 (3) permutation symmetry of I2 at physical q=4 dimensions;
 (4) AdS2 three-point Witten integral vs a_witten;
 (5) large-q limit of the contact coefficient vs GR (3.24)-(3.25)."""
import numpy as np, mpmath as mp
np.seterr(all="ignore")
import c_bulk_lib as L
from c_bulk_quad import line_rule

if __name__ == "__main__":
    # (1) contact: frame t1=0, t2=1, t3=inf: I1 = int da db |a-b|^{H-2} |a|^{-h1}|b|^{-h1}|1-a|^{-h2}|1-b|^{-h2}
    for (h1, h2, h3) in [(0.45, 0.5, 0.6), (0.4, 0.55, 0.5)]:
        H = h1 + h2 + h3
        a, wa = line_rule(np.array([0.0, 1.0]), n=60); a = a[0]; wa = wa[0]
        br = np.stack([np.zeros_like(a), np.ones_like(a), a], -1)
        b, wb = line_rule(br, n=60)
        A = a[:, None]
        f = np.abs(A - b) ** (H - 2) * np.abs(A) ** -h1 * np.abs(b) ** -h1 * np.abs(1 - A) ** -h2 * np.abs(1 - b) ** -h2
        f[~np.isfinite(f)] = 0.0
        num = np.sum(wa * np.sum(wb * f, 1))
        print("I1 check h=", (h1, h2, h3), "numeric", num, "closed", float(L.I1(h1, h2, h3)))
    # (2) planar, frame t1=0,t2=1,t3=inf:
    # I2 = - int sgn(a b (1-a)(1-c)) |a-b|^{h1-1}|c-a|^{h2-1}|b-c|^{h3-1} / (|a|^{h1-1+2D}|b|^{h1+1-2D}|1-c|^{h2-1+2D}|1-a|^{h2+1-2D})
    D = 0.45
    for (h1, h2, h3) in [(0.42, 0.47, 0.44), (0.46, 0.43, 0.41)]:
        n = 34
        a, wa = line_rule(np.array([0.0, 1.0]), n=n); a = a[0]; wa = wa[0]
        tot = 0.0
        for i in range(len(a)):
            ai = a[i]
            b, wb = line_rule(np.array([0.0, 1.0, ai]), n=n); b = b[0]; wb = wb[0]
            br = np.stack([np.ones_like(b), np.full_like(b, ai), b, np.zeros_like(b)], -1)
            c, wc = line_rule(br, n=n)
            B = b[:, None]
            f = np.sign(ai * B * (1 - ai) * (1 - c)) * np.abs(ai - B) ** (h1 - 1) * np.abs(c - ai) ** (h2 - 1) * \
                np.abs(B - c) ** (h3 - 1) / (np.abs(ai) ** (h1 - 1 + 2 * D) * np.abs(B) ** (h1 + 1 - 2 * D) *
                                             np.abs(1 - c) ** (h2 - 1 + 2 * D) * np.abs(1 - ai) ** (h2 + 1 - 2 * D))
            f[~np.isfinite(f)] = 0.0
            tot += wa[i] * np.sum(wb * np.sum(wc * f, 1))
        print("I2 check h=", (h1, h2, h3), "D=", D, "numeric", -tot, "closed", float(L.I2(h1, h2, h3, D)))
    # (3) permutation symmetry at q=4 physical dims
    q = 4; Dq = mp.mpf(1) / q
    hs = [L.hn(n, q) for n in (1, 2, 3)]
    import itertools
    for trip in [(0, 0, 0), (0, 0, 1), (0, 1, 2)]:
        vals = set()
        out = []
        for p in itertools.permutations(trip):
            out.append(mp.nstr(L.I2(hs[p[0]], hs[p[1]], hs[p[2]], Dq), 12))
        print("I2 permutations", trip, out)
    # (4) AdS2 Witten 3-pt: x1=0,x2=1,x3=inf: int dt dz z^{-2} K1 K2 z^{h3}, K=(z/(z^2+(t-x)^2))^h
    for (h1, h2, h3) in [(1.3, 1.5, 1.7), (2.2, 1.6, 1.9)]:
        u = np.linspace(-8, 8, 801); du = u[1] - u[0]          # z = e^u
        z = np.exp(u)[:, None]
        t, wt = line_rule(np.array([0.0, 1.0]), n=80); t = t[0]; wt = wt[0]
        f = z ** (h1 + h2 + h3 - 2) / ((z ** 2 + t ** 2) ** h1 * (z ** 2 + (t - 1) ** 2) ** h2) * z   # dz = z du
        num = np.sum(f * wt) * du
        pred = mp.sqrt(mp.pi) / 2 * mp.gamma((h1 + h2 - h3) / 2) * mp.gamma((h2 + h3 - h1) / 2) * mp.gamma((h1 + h3 - h2) / 2) * \
            mp.gamma((h1 + h2 + h3 - 1) / 2) / (mp.gamma(h1) * mp.gamma(h2) * mp.gamma(h3))
        print("Witten check", (h1, h2, h3), "numeric", num, "formula", float(pred))
    # (5) large q: contact coefficient vs GR (3.24),(3.25)
    for (n, m, k) in [(1, 1, 1), (1, 2, 2), (1, 2, 3)]:
        eps = mp.mpf("1e-7")
        en, em, ek = eps * 1.0, eps * 1.3, eps * 1.7
        val = L.I1(2 * n + 1 + 2 * en, 2 * m + 1 + 2 * em, 2 * k + 1 + 2 * ek)
        s1 = (-4) ** (n + m + k) * mp.gamma(0.5 + k + m - n) * mp.gamma(0.5 + k - m + n) * mp.gamma(0.5 - k + m + n) * \
            mp.gamma(1 + k + m + n) / (mp.pi ** 1.5 * mp.gamma(1 + 2 * n) * mp.gamma(1 + 2 * m) * mp.gamma(1 + 2 * k))
        pred = 2 * s1 * (en + em + ek) / (en * em * ek)
        print("large-q I1", (n, m, k), mp.nstr(val, 10), mp.nstr(pred, 10), mp.nstr(val / pred, 8))
