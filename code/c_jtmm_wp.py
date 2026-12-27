"""c_jtmm_wp.py -- Weil-Petersson volumes, topological recursion and JT partition functions.

Chapter c_jt_mm ("JT gravity beyond the disk").  Everything is exact rational arithmetic.

Homogeneity trick: V_{g,n}(b) is a polynomial in b_i^2 and pi^2, homogeneous of degree 6g-6+2n in (b, pi).
We store V as {alpha: Fraction}, meaning  sum_alpha c_alpha * prod_i b_i^(2 alpha_i) * pi^(6g-6+2n-2|alpha|).
Likewise W_{g,n}(z) = sum_e c_e prod_i z_i^(-e_i) * pi^(6g-6+4n - |e|) (z counted with degree -1).

Parts
  1. checks of the kernel: moments F_{2k+1}(t) = int x^{2k+1} H(x,t) dx (quadrature), dD/dx = H, dR/dx = (H+H)/2
  2. Mirzakhani's recursion -> V_{g,n}; symmetry check; comparison with published tables (N. Do, arXiv:1103.4674)
     and V_{g,0} via the dilaton equation
  3. Eynard-Orantin recursion on y = sin(2 pi z)/(4 pi) -> W_{g,n}; comparison with the Laplace transform of V_{g,n}
  4. Z_{g,n}(beta) by gluing trumpets; tau-scaled spectral form factor: cancellation of t^m, m>2g+1, and
     the t^{2g+1} coefficient vs the series of int dE e^{-2 beta E} min(tau/2pi, rho0(E))
Run:  python c_jtmm_wp.py  > c_jtmm_wp.log
"""
from fractions import Fraction as Fr
from math import factorial, comb
from itertools import combinations
from functools import lru_cache
import time
import numpy as np
import sympy as sp
from scipy.integrate import quad

T0 = time.time()

# ------------------------------------------------------------------ zeta(2i)/pi^{2i}, rational
def zeta_even_rat(i):
    """zeta(2i)/pi^(2i) as a Fraction; zeta(0) = -1/2."""
    if i == 0:
        return Fr(-1, 2)
    B = sp.bernoulli(2 * i)
    val = sp.Rational((-1) ** (i + 1)) * B * 2 ** (2 * i) / (2 * sp.factorial(2 * i))
    return Fr(int(val.p), int(val.q))

@lru_cache(None)
def Fcoef(K):
    """F_{2K+1}(t) = sum_i f[i] t^{2K+2-2i} pi^{2i}, i = 0..K+1.  Returns list f."""
    return [Fr(factorial(2 * K + 1)) * zeta_even_rat(i) * (2 ** (2 * i + 1) - 4) / factorial(2 * K + 2 - 2 * i)
            for i in range(K + 2)]

def H(x, y):
    return 1.0 / (1.0 + np.exp((x + y) / 2)) + 1.0 / (1.0 + np.exp((x - y) / 2))

def Dfun(x, y, z):
    return 2 * np.log((np.exp(x / 2) + np.exp((y + z) / 2)) / (np.exp(-x / 2) + np.exp((y + z) / 2)))

def Rfun(x, y, z):
    return x - np.log((np.cosh(y / 2) + np.cosh((x + z) / 2)) / (np.cosh(y / 2) + np.cosh((x - z) / 2)))

print("=" * 78)
print("1. Kernel checks")
print("F_{2k+1}(t) polynomials (coefficients of t^{2K+2-2i} pi^{2i}):")
for K in range(4):
    print("  K=%d:" % K, [str(c) for c in Fcoef(K)])
maxerr = 0.0
for K in range(4):
    for t in (0.3, 1.7, 4.0):
        num = quad(lambda x: x ** (2 * K + 1) * H(x, t), 0, 200, limit=400)[0]
        ex = sum(float(c) * t ** (2 * K + 2 - 2 * i) * np.pi ** (2 * i) for i, c in enumerate(Fcoef(K)))
        maxerr = max(maxerr, abs(num / ex - 1))
print("  max relative error of quadrature vs closed form F_{2k+1}, k=0..3, t in {0.3,1.7,4}: %.2e" % maxerr)
h = 1e-5
e1 = max(abs((Dfun(x + h, y, z) - Dfun(x - h, y, z)) / (2 * h) - H(y + z, x)) for x, y, z in [(1., 2., .5), (3., .2, 1.1), (.4, 2.5, 3.)])
e2 = max(abs((Rfun(x + h, y, z) - Rfun(x - h, y, z)) / (2 * h) - 0.5 * (H(z, x + y) + H(z, x - y)))
         for x, y, z in [(1., 2., .5), (3., .2, 1.1), (.4, 2.5, 3.)])
print("  max |dD/dx - H(y+z,x)| = %.1e,  max |dR/dx - [H(z,x+y)+H(z,x-y)]/2| = %.1e" % (e1, e2))

# ------------------------------------------------------------------ Mirzakhani recursion
def add(d, k, v):
    if v:
        d[k] = d.get(k, 0) + v

def stable(g, n):
    return 2 * g - 2 + n > 0

@lru_cache(None)
def V(g, n):
    """WP volume V_{g,n} as dict {alpha (n-tuple): Fraction}."""
    if (g, n) == (0, 3):
        return {(0, 0, 0): Fr(1)}
    if (g, n) == (1, 1):
        return {(1,): Fr(1, 48), (0,): Fr(4, 48)}    # (b^2 + 4 pi^2)/48
    P = {}  # 2 d/db1 (b1 V) as dict over alpha with alpha[0] = power of b1^2
    rest = list(range(1, n))  # labels of b2..bn (positions 1..n-1)

    def xy_term(c, a, b, other):  # c * x^{2a} y^{2b} * other  ->  c (2a+1)!(2b+1)!/(2a+2b+3)! F_{2a+2b+3}(b1)
        K = a + b + 1
        pref = Fr(factorial(2 * a + 1) * factorial(2 * b + 1), factorial(2 * a + 2 * b + 3))
        for i, f in enumerate(Fcoef(K)):
            add(P, (K + 1 - i,) + other, c * pref * f)

    # connected term: V_{g-1,n+1}(x, y, b2..bn)
    if g >= 1 and stable(g - 1, n + 1):
        for al, c in V(g - 1, n + 1).items():
            xy_term(c, al[0], al[1], al[2:])
    # disconnected: sum over g1+g2=g, I u J = {2..n} (ordered)
    for g1 in range(g + 1):
        g2 = g - g1
        for r in range(len(rest) + 1):
            for I in combinations(rest, r):
                J = [j for j in rest if j not in I]
                if not (stable(g1, len(I) + 1) and stable(g2, len(J) + 1)):
                    continue
                for a1, c1 in V(g1, len(I) + 1).items():
                    for a2, c2 in V(g2, len(J) + 1).items():
                        other = [0] * (n - 1)
                        for idx, j in enumerate(I):
                            other[j - 1] = a1[1 + idx]
                        for idx, j in enumerate(J):
                            other[j - 1] = a2[1 + idx]
                        xy_term(c1 * c2, a1[0], a2[0], tuple(other))
    # boundary term: sum_k int x [H(x,b1+bk) + H(x,b1-bk)] V_{g,n-1}(x, b-hat_k)
    if stable(g, n - 1):
        for k in rest:
            others = [j for j in rest if j != k]
            for al, c in V(g, n - 1).items():
                a = al[0]
                for i, f in enumerate(Fcoef(a)):
                    m = a + 1 - i  # (b1+bk)^{2m} + (b1-bk)^{2m} = 2 sum_{j even} C(2m,j) b1^{2m-j} bk^j
                    for jj in range(0, m + 1):
                        other = [0] * (n - 1)
                        other[k - 1] = jj
                        for idx, j in enumerate(others):
                            other[j - 1] = al[1 + idx]
                        add(P, (m - jj,) + tuple(other), c * f * 2 * comb(2 * m, 2 * jj))
    # d/db1 (b1 V) = P/2  ->  V = sum P_alpha/2 * b1^{2p}/(2p+1)
    out = {}
    for al, c in P.items():
        add(out, al, c / 2 / (2 * al[0] + 1))
    return {k: v for k, v in out.items() if v != 0}

def is_symmetric(d):
    for al, c in d.items():
        for perm_al in set(__import__("itertools").permutations(al)):
            if d.get(perm_al, 0) != c:
                return False
    return True

def deg(g, n):
    return 6 * g - 6 + 2 * n

def to_sympy(d, g, n, bs=None):
    bs = bs or sp.symbols("b1:%d" % (n + 1))
    return sp.expand(sum(sp.Rational(c.numerator, c.denominator) * sp.Mul(*[b ** (2 * a) for b, a in zip(bs, al)])
                         * sp.pi ** (deg(g, n) - 2 * sum(al)) for al, c in d.items()))

def mono(n, *parts):
    """monomial symmetric polynomial m(parts) in n variables, as dict exponent tuples -> 1 (exponents of b^2)."""
    from itertools import permutations
    parts = list(parts) + [0] * (n - len(parts))
    return {p: 1 for p in set(permutations(parts))}

def from_table(g, n, terms):
    """terms: list of (coef Fraction, partition tuple) -> dict."""
    d = {}
    for c, part in terms:
        for p in mono(n, *part):
            add(d, p, Fr(c))
    return d

print("=" * 78)
print("2. Mirzakhani recursion")
pi = sp.pi
b1, b2, b3, b4 = sp.symbols("b1:5")
for (g, n) in [(0, 4), (1, 2), (0, 5), (1, 3), (2, 1), (2, 2), (0, 6), (3, 1)]:
    t = time.time()
    d = V(g, n)
    print("  V_{%d,%d}: %d monomials, symmetric: %s, %.2fs" % (g, n, len(d), is_symmetric(d), time.time() - t))
print("  V_{0,4} =", sp.factor(to_sympy(V(0, 4), 0, 4)))
print("  V_{1,2} =", sp.factor(to_sympy(V(1, 2), 1, 2)))
print("  V_{2,1} =", sp.factor(to_sympy(V(2, 1), 2, 1)))
print("  V_{0,5} =", to_sympy(V(0, 5), 0, 5))

table = {  # N. Do, arXiv:1103.4674, Appendix B  (m(...) = monomial symmetric polynomials in b_i^2)
    (0, 4): [(Fr(1, 2), (1,)), (2, ())],
    (0, 5): [(Fr(1, 8), (2,)), (Fr(1, 2), (1, 1)), (3, (1,)), (10, ())],
    (0, 6): [(Fr(1, 48), (3,)), (Fr(3, 16), (2, 1)), (Fr(3, 4), (1, 1, 1)), (Fr(3, 2), (2,)), (6, (1, 1)), (26, (1,)), (Fr(244, 3), ())],
    (1, 2): [(Fr(1, 192), (2,)), (Fr(1, 96), (1, 1)), (Fr(1, 12), (1,)), (Fr(1, 4), ())],
    (1, 3): [(Fr(1, 1152), (3,)), (Fr(1, 192), (2, 1)), (Fr(1, 96), (1, 1, 1)), (Fr(1, 24), (2,)), (Fr(1, 8), (1, 1)),
             (Fr(13, 24), (1,)), (Fr(14, 9), ())],
    (2, 1): [(Fr(1, 442368), (4,)), (Fr(29, 138240), (3,)), (Fr(139, 23040), (2,)), (Fr(169, 2880), (1,)), (Fr(29, 192), ())],
    (2, 2): [(Fr(1, 4423680), (5,)), (Fr(1, 294912), (4, 1)), (Fr(29, 2211840), (3, 2)), (Fr(11, 276480), (4,)),
             (Fr(29, 69120), (3, 1)), (Fr(7, 7680), (2, 2)), (Fr(19, 7680), (3,)), (Fr(181, 11520), (2, 1)),
             (Fr(551, 8640), (2,)), (Fr(7, 36), (1, 1)), (Fr(1085, 1728), (1,)), (Fr(787, 480), ())],
}
for (g, n), terms in table.items():
    ref = from_table(g, n, terms)
    ok = ref == V(g, n)
    print("  V_{%d,%d} vs Do's table: %s" % (g, n, "identical" if ok else "DIFFERENT"))
v31 = V(3, 1)
print("  V_{3,1}: top coefficient", v31[(7,)], "(table 1/53508833280),  constant", v31[(0,)], "(table 9292841/4082400)")

def Vg0(g):
    """dilaton equation: V_{g,0} = [dV_{g,1}/db]_{b=2 pi i} / (2 pi i (2g-2)); returns rational coefficient of pi^{6g-6}."""
    s = Fr(0)
    for (a,), c in V(g, 1).items():
        if a >= 1:
            s += c * 2 * a * Fr(-4) ** (a - 1)
    return s / (2 * g - 2)
print("  V_{2,0} = %s pi^6  (Zograf/Do: 43/2160 = %s)" % (Vg0(2), Fr(43, 2160)))
print("  V_{3,0} = %s pi^12 (Do: 176557/1209600 = %s)" % (Vg0(3), Fr(176557, 1209600)))
print("  V_{g,n}(0): ", {(g, n): str(V(g, n)[tuple([0] * n)]) + " pi^%d" % deg(g, n) for (g, n) in [(0, 4), (1, 1), (1, 2), (2, 1), (2, 2), (3, 1)]})
print("  elapsed %.1fs" % (time.time() - T0))

# ------------------------------------------------------------------ Eynard-Orantin recursion
print("=" * 78)
print("3. Topological recursion on the JT spectral curve y = sin(2 pi z)/(4 pi)")
# pi/sin(2 pi z) = sum_k s_k pi^{2k} z^{2k-1}
zz = sp.symbols("z")
NS = 14
ser = sp.series(sp.pi / sp.sin(2 * sp.pi * zz), zz, 0, 2 * NS).removeO()
sk = []
for k in range(NS):
    c = sp.simplify(ser.coeff(zz, 2 * k - 1) / sp.pi ** (2 * k))
    sk.append(Fr(int(sp.Rational(c).p), int(sp.Rational(c).q)))
print("  pi/sin(2 pi z) = z^-1 x", [str(s) for s in sk[:5]], "...  (coefficients of (pi z)^{2k})")

# Series in z: dict {zpow: {etuple(full n): Fraction}}; etuple holds exponents of 1/z_i for the external variables.
def smul(A, B, maxpow):
    C = {}
    for pa, da in A.items():
        for pb, db in B.items():
            p = pa + pb
            if p > maxpow:
                continue
            Cp = C.setdefault(p, {})
            for ea, ca in da.items():
                for eb, cb in db.items():
                    e = tuple(x + y for x, y in zip(ea, eb))
                    Cp[e] = Cp.get(e, 0) + ca * cb
    return C

def sadd(A, B):
    C = {p: dict(d) for p, d in A.items()}
    for p, d in B.items():
        Cp = C.setdefault(p, {})
        for e, c in d.items():
            Cp[e] = Cp.get(e, 0) + c
    return C

@lru_cache(None)
def Wtr(g, n):
    """W_{g,n} from topological recursion, as dict {e tuple: Fraction} (e_i = power of 1/z_i)."""
    if (g, n) == (0, 3):
        return {(2, 2, 2): Fr(1)}
    ext = list(range(1, n))

    def Wseries(h, slots, sign, maxpow):
        """W_{h,1+|slots|}(sign*z, z_slots) as z-series; slots = list of external labels."""
        S = {}
        if (h, len(slots)) == (0, 1):  # W_{0,2}(sign z, z_j) = sum_m (m+1) (sign z)^m z_j^{-m-2}
            j = slots[0]
            for m in range(maxpow + 1):
                e = [0] * n
                e[j] = m + 2
                S.setdefault(m, {})[tuple(e)] = Fr((m + 1) * sign ** m)
            return S
        for e, c in Wtr(h, len(slots) + 1).items():
            full = [0] * n
            for idx, j in enumerate(slots):
                full[j] = e[1 + idx]
            S.setdefault(-e[0], {})
            S[-e[0]][tuple(full)] = S[-e[0]].get(tuple(full), 0) + c * sign ** e[0]
        return S

    MAXP = 6 * g + 4 * n + 4
    br = {}
    if g >= 1:
        if (g - 1, n + 1) == (0, 2):
            br = sadd(br, {-2: {tuple([0] * n): Fr(1, 4)}})  # W_{0,2}(z,-z) = 1/(4 z^2)
        else:
            S = {}
            for e, c in Wtr(g - 1, n + 1).items():  # W(z,-z,J): even in each slot
                full = [0] * n
                for idx, j in enumerate(ext):
                    full[j] = e[2 + idx]
                p = -(e[0] + e[1])
                S.setdefault(p, {})
                S[p][tuple(full)] = S[p].get(tuple(full), 0) + c
            br = sadd(br, S)
    for h in range(g + 1):
        for r in range(len(ext) + 1):
            for I in combinations(ext, r):
                J = [j for j in ext if j not in I]
                if (h, r) == (0, 0) or (h, r) == (g, len(ext)):
                    continue
                if not (stable(h, r + 1) or (h, r) == (0, 1)):
                    continue
                if not (stable(g - h, len(J) + 1) or (g - h, len(J)) == (0, 1)):
                    continue
                A = Wseries(h, list(I), 1, MAXP)
                B = Wseries(g - h, J, -1, MAXP)
                br = sadd(br, smul(A, B, MAXP))
    # kernel K = 1/(z1^2 - z^2) * pi/sin(2 pi z) = sum_{m,k} s_k pi^{2k} z^{2m+2k-1} z1^{-2m-2}
    Kser = {}
    for m in range(MAXP):
        for k in range(min(NS, MAXP)):
            p = 2 * m + 2 * k - 1
            if p > MAXP:
                continue
            e = [0] * n
            e[0] = 2 * m + 2
            Kser.setdefault(p, {})
            Kser[p][tuple(e)] = Kser[p].get(tuple(e), 0) + sk[k]
    prod = smul(Kser, br, 0)
    res = {e: c for e, c in prod.get(-1, {}).items() if c != 0}
    return res

def laplace(d):
    """b^{2a} -> int b db b^{2a} e^{-bz} = (2a+1)!/z^{2a+2}"""
    out = {}
    for al, c in d.items():
        e = tuple(2 * a + 2 for a in al)
        f = 1
        for a in al:
            f *= factorial(2 * a + 1)
        out[e] = c * f
    return out

print("  W_{1,1}(z) =", {k: str(v) for k, v in Wtr(1, 1).items()}, " (expect {4:1/8, 2:pi^2/12} i.e. (3+2pi^2 z^2)/(24 z^4))")
for (g, n) in [(1, 1), (0, 4), (1, 2), (0, 5), (2, 1), (1, 3), (2, 2), (3, 1)]:
    t = time.time()
    W = Wtr(g, n)
    L = laplace(V(g, n))
    print("  (g,n)=(%d,%d): W_TR == Laplace[V_Mirzakhani]: %s  (%d terms, %.2fs)" % (g, n, W == L, len(W), time.time() - t))
print("  elapsed %.1fs" % (time.time() - T0))

# ------------------------------------------------------------------ partition functions
print("=" * 78)
print("4. Partition functions by gluing trumpets, Z_tr = exp(-b^2/4beta)/(2 sqrt(pi beta))")
be = sp.symbols("beta", positive=True)
bes = sp.symbols("beta1:5", positive=True)
bb = sp.symbols("b", positive=True)
Ztr = sp.exp(-bb ** 2 / (4 * be)) / (2 * sp.sqrt(sp.pi * be))
for k in range(4):
    lhs = sp.integrate(bb ** (2 * k + 1) * Ztr, (bb, 0, sp.oo))
    rhs = (4 * be) ** (k + 1) * sp.factorial(k) / (4 * sp.sqrt(sp.pi * be))
    assert sp.simplify(lhs - rhs) == 0
print("  moment formula int b^{2k+1} Z_tr db = (4beta)^{k+1} k!/(4 sqrt(pi beta)) verified for k=0..3")
Zdt = sp.simplify(sp.integrate(bb * Ztr.subs(be, bes[0]) * Ztr.subs(be, bes[1]), (bb, 0, sp.oo)))
print("  double trumpet Z_{0,2} =", Zdt)
tt = sp.symbols("t", positive=True)
Zramp = sp.simplify(Zdt.subs({bes[0]: be + sp.I * tt, bes[1]: be - sp.I * tt}))
print("  Z_{0,2}(beta+it, beta-it) =", sp.simplify(sp.sqrt(sp.expand(Zramp ** 2))), "(squared and rooted)")

def Zgn(g, n, betas):
    out = 0
    for al, c in V(g, n).items():
        term = sp.Rational(c.numerator, c.denominator) * sp.pi ** (deg(g, n) - 2 * sum(al))
        for a, B in zip(al, betas):
            term *= (4 * B) ** (a + 1) * sp.factorial(a) / (4 * sp.sqrt(sp.pi * B))
        out += term
    return out

print("  Z_{0,3} =", sp.simplify(Zgn(0, 3, bes[:3])))
print("  Z_{1,1} =", sp.factor(sp.simplify(Zgn(1, 1, [be]))))
print("  Z_{2,1} =", sp.factor(sp.simplify(Zgn(2, 1, [be]))))
print("  Z_{0,4} =", sp.factor(sp.simplify(Zgn(0, 4, bes[:4]))))
print("  Z_{1,2} =", sp.factor(sp.simplify(Zgn(1, 2, bes[:2]))))

# numbers for the genus expansion of <Z(beta)> at beta = 1, e^{S0}-stripped
print("  genus expansion of <Z(beta)>, coefficients of e^{(1-2g)S0} at beta=1 and beta=10:")
Zdisk = sp.exp(sp.pi ** 2 / be) / (4 * sp.sqrt(sp.pi) * be ** sp.Rational(3, 2))
for bv in (1, 10):
    vals = [float(Zdisk.subs(be, bv))] + [float(Zgn(g, 1, [be]).subs(be, bv)) for g in range(1, 5)]
    print("    beta=%g:" % bv, ["%.4e" % v for v in vals], " ratios g/g-1:", ["%.3g" % (vals[i] / vals[i - 1]) for i in range(2, 5)])

# ------------------------------------------------------------------ tau scaling of the SFF
print("=" * 78)
print("5. Spectral form factor: Z_{g,2}(beta+it, beta-it) at large t")
tau = sp.symbols("tau", positive=True)
s = sp.symbols("s", positive=True)
Kp = sp.exp(-2 * be * sp.asinh(2 * sp.pi * s) ** 2 / (4 * sp.pi ** 2)) / (4 * sp.pi * be)
NG = 4
Kser_tau = sp.integrate(sp.series(Kp, s, 0, 2 * NG + 2).removeO(), (s, 0, tau))
Kser_tau = sp.expand(Kser_tau)
print("  min-formula series: K(tau) =", Kser_tau)
SFFdata = {}
for g in range(1, NG + 1):
    t0 = time.time()
    # Z_{g,2} = sqrt(beta1 beta2)/pi * sum c pi^p 4^{a1+a2} a1! a2! beta1^a1 beta2^a2 ; sqrt(beta1 beta2) = sqrt(beta^2+t^2)
    Pexpr = 0
    for al, c in V(g, 2).items():
        Pexpr += (sp.Rational(c.numerator, c.denominator) * sp.pi ** (deg(g, 2) - 2 * sum(al)) * 4 ** (al[0] + al[1])
                  * sp.factorial(al[0]) * sp.factorial(al[1]) * (be + sp.I * tt) ** al[0] * (be - sp.I * tt) ** al[1])
    poly = sp.Poly(sp.expand(Pexpr / sp.pi), tt)
    # large-t expansion of sqrt(beta^2+t^2) * poly(t)
    x = sp.symbols("x", positive=True)  # x = 1/t
    expr = sp.sqrt(1 + be ** 2 * x ** 2) / x * poly.as_expr().subs(tt, 1 / x)
    ser = sp.expand(sp.series(expr, x, 0, 2).removeO())
    top = poly.degree() + 1
    coeffs = {m: sp.simplify(ser.coeff(x, -m)) for m in range(top, 2 * g, -1)}
    pred = sp.simplify(Kser_tau.coeff(tau, 2 * g + 1))
    naive = max(sum(al) for al in V(g, 2))
    print("  g=%d: max a1+a2 in V_{g,2} = %d, actual degree of the polynomial in t = %d (= 2g: higher powers cancel)" % (g, naive, poly.degree()))
    for m, c in coeffs.items():
        print("       t^%d : %s" % (m, c))
    print("       min-formula prediction for t^%d: %s ; difference = %s   (%.1fs)" % (2 * g + 1, pred, sp.simplify(coeffs[2 * g + 1] - pred), time.time() - t0))
    SFFdata[g] = (str(coeffs[2 * g + 1]), str(pred))

# radius of convergence of the tau series
print("  branch point of asinh(2 pi tau): tau = i/(2 pi), |tau| = %.6f" % (1 / (2 * np.pi)))
print("total elapsed %.1fs" % (time.time() - T0))
