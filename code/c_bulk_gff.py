"""End-to-end check of the planar three-point formula on a generalized free field (GFF):
Majoranas with <T psi psi> = sgn(t)/|t|^{2D}, double-trace primaries O_J ~ sum_k d_k d^k psi d^{J-k} psi.
Direct Wick contraction gives c_J (OPE) and c_{J1J2J3}; the conformal-integral formula
c^(2) = c1 c2 c3 xi1 xi2 xi3 I2 is evaluated at h = 2D+J+eps and extrapolated eps -> 0."""
import itertools
import mpmath as mp
import c_bulk_lib as L

mp.mp.dps = 40


def gder(m, t, D):
    """m-th derivative of sgn(t)|t|^{-2D}."""
    a = 2 * D
    coef = mp.mpf(1)
    for j in range(m):
        coef *= (-a - j)
    return coef * abs(t) ** (-a - m) * mp.sign(t) ** (m + 1)


def dcoef(J, D):
    return [(-1) ** k / (mp.factorial(k) * mp.factorial(J - k) * mp.gamma(k + 2 * D) * mp.gamma(J - k + 2 * D)) for k in range(J + 1)]


def perm_sign(p):
    s = 1
    p = list(p)
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s


def matchings(groups):
    """perfect matchings of points 0..2g-1 with no pair inside a group (groups = list of index pairs)."""
    pts = [p for g in groups for p in g]
    gid = {p: i for i, g in enumerate(groups) for p in g}
    out = []

    def rec(rem, cur):
        if not rem:
            out.append(list(cur)); return
        a = rem[0]
        for b in rem[1:]:
            if gid[a] != gid[b]:
                rec([r for r in rem if r not in (a, b)], cur + [(a, b)])
    rec(pts, [])
    return out


def corr(ops, D):
    """connected (single-loop) correlator of bilinears. ops: list of (time, J or None).
    J=None means a bare pair psi(t)psi(t') given as (t, t'). Returns value."""
    # build points: each op gives two points with derivative orders
    groups = []; pts = []
    for i, op in enumerate(ops):
        groups.append((2 * i, 2 * i + 1))
    ms = matchings(groups)
    # expand derivative sums
    lists = []
    for op in ops:
        if op[0] == "pair":
            lists.append([((op[1], 0), (op[2], 0), mp.mpf(1))])
        else:
            t, J = op[1], op[2]
            d = dcoef(J, D)
            lists.append([((t, k), (t, J - k), d[k]) for k in range(J + 1)])
    total = mp.mpf(0)
    for combo in itertools.product(*lists):
        pts = []
        w = mp.mpf(1)
        for (p1, p2, c) in combo:
            pts += [p1, p2]; w *= c
        for m in ms:
            flat = [x for pr in m for x in pr]
            val = perm_sign(flat) * w
            for (i, j) in m:
                (ti, mi), (tj, mj) = pts[i], pts[j]
                val *= (-1) ** mj * gder(mi + mj, ti - tj, D)
            total += val
    return total


if __name__ == "__main__":
    D = mp.mpf(1) / 4
    Js = [1, 3, 5]
    norm, cJ = {}, {}
    for J in Js:
        h = 2 * D + J
        n1 = corr([("op", 0, J), ("op", 1, J)], D)
        n2 = corr([("op", 0, J), ("op", 2, J)], D)
        print("J", J, "two-point power check:", mp.nstr(n1 / n2 * 2 ** (-2 * h), 12))
        norm[J] = n1
        # OPE coefficient from <psi(t1) psi(t2) O(t3)>
        t1, t2, t3 = mp.mpf("0.3"), mp.mpf("-0.2"), mp.mpf("2.1")
        v = corr([("pair", t1, t2), ("op", t3, J)], D) / mp.sqrt(abs(n1))
        struct = mp.sign(t1 - t2) * abs(t1 - t2) ** (h - 2 * D) / (abs(t1 - t3) ** h * abs(t2 - t3) ** h)
        t1b = mp.mpf("1.7")
        vb = corr([("pair", t1b, t2), ("op", t3, J)], D) / mp.sqrt(abs(n1))
        structb = mp.sign(t1b - t2) * abs(t1b - t2) ** (h - 2 * D) / (abs(t1b - t3) ** h * abs(t2 - t3) ** h)
        cJ[J] = v / struct
        print("   c_J =", mp.nstr(cJ[J], 12), " (second config:", mp.nstr(vb / structb, 12), ")  c_J^2 =", mp.nstr(cJ[J] ** 2, 10))
    # three-point coefficients, sign convention c_J>0: O_J = sgn(c_J) B_J/sqrt(n)
    t = [mp.mpf(0), mp.mpf(1), mp.mpf("3.3")]
    for trip in [(1, 1, 1), (1, 1, 3), (1, 3, 3), (1, 3, 5), (3, 3, 3)]:
        hs = [2 * D + J for J in trip]
        v = corr([("op", t[i], trip[i]) for i in range(3)], D)
        for J in trip:
            v *= mp.sign(cJ[J]) / mp.sqrt(abs(norm[J]))
        h1, h2, h3 = hs
        struct = 1 / (abs(t[0] - t[1]) ** (h1 + h2 - h3) * abs(t[1] - t[2]) ** (h2 + h3 - h1) * abs(t[0] - t[2]) ** (h1 + h3 - h2))
        direct = v / struct
        preds = []
        for eps in [mp.mpf("1e-6"), mp.mpf("5e-7")]:
            e = [eps, eps * mp.mpf("1.3"), eps * mp.mpf("1.7")]
            hh = [hs[i] + e[i] for i in range(3)]
            preds.append(abs(cJ[trip[0]] * cJ[trip[1]] * cJ[trip[2]]) * L.xi(hh[0], D) * L.xi(hh[1], D) * L.xi(hh[2], D) *
                         L.I2(hh[0], hh[1], hh[2], D))
        print("triple", trip, "direct Wick", mp.nstr(direct, 12), " formula (eps->0)", mp.nstr(2 * preds[1] - preds[0], 12))
