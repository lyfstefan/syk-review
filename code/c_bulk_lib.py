"""c_bulk: conformal data of SYK bilinears and their three-point couplings.

Conventions (chapter c_bulk): calG(tau) = <T psi(tau) psi(0)> = -G_review(tau) = b sgn(tau)/|J tau|^{2 Delta},
b^q = (1-2 Delta) tan(pi Delta)/(2 pi).  OPE: (1/N) sum_i psi_i(t1) psi_i(t2) = calG(t12)
  + N^{-1/2} sum_n c_n calG(t12) |t12|^{h_n} O_n(t2) + ...,  <O_n O_n> = |t|^{-2 h_n}, c_n > 0.
<O_1 O_2 O_3> = N^{-1/2} c_123 / (|t12|^{h1+h2-h3} |t23|^{h2+h3-h1} |t13|^{h1+h3-h2}).
c_123 = c1 c2 c3 [ (q-1)(q-2) b^q I1(h)/2  +  xi1 xi2 xi3 I2(h) ]   (contact + planar).
"""
import mpmath as mp

mp.mp.dps = 30


# ------------------------------------------------------------------ two- and four-point data
def bq(q):
    D = mp.mpf(1) / q
    return (1 - 2 * D) * mp.tan(mp.pi * D) / (2 * mp.pi)


def kc(h, q):
    D = mp.mpf(1) / q
    return -(q - 1) * mp.gamma(1.5 - D) * mp.gamma(1 - D) / (mp.gamma(0.5 + D) * mp.gamma(D)) * \
        mp.gamma(D + h / 2) * mp.gamma(0.5 + D - h / 2) / (mp.gamma(1.5 - D - h / 2) * mp.gamma(1 - D + h / 2))


def hn(n, q):
    """n-th solution (n>=1) of k_c(h)=1 above 2; n=0 returns 2."""
    if n == 0:
        return mp.mpf(2)
    D = mp.mpf(1) / q
    lo = 2 * D + 2 * n + 1       # pole of k_c just below h_n
    hi = 2 * D + 2 * n + 3       # next pole
    return mp.findroot(lambda h: kc(h, q) - 1, (lo + mp.mpf("1e-6"), hi - mp.mpf("1e-6")), solver="anderson")


def alpha0(q):
    return 2 * mp.pi * q / ((q - 1) * (q - 2) * mp.tan(mp.pi / q))


def cn2(h, q):
    kp = mp.diff(lambda x: kc(x, q), h)
    return alpha0(q) * (h - 0.5) / (mp.pi * mp.tan(mp.pi * h / 2)) * mp.gamma(h) ** 2 / mp.gamma(2 * h) / kp


# ------------------------------------------------------------------ amputation factor
def xi(h, D):
    """D-amputation of one leg of <O_h psi psi>: equals Gross-Rosenhaus xi(h) [1710.08113, (3.22)]."""
    return mp.gamma((2 * D + 1) / 2) * mp.gamma((1 - h) / 2) * mp.gamma((2 - 2 * D + h) / 2) / \
        (mp.sqrt(mp.pi) * mp.gamma(1 - D) * mp.gamma(h / 2) * mp.gamma((1 + 2 * D - h) / 2))


# ------------------------------------------------------------------ contact integral I1
def _rho(h1, h2, h3):
    return mp.gamma((h2 + h3 - h1) / 2) / (mp.gamma((2 - h1 - h2 + h3) / 2) * mp.gamma((2 - h1 - h3 + h2) / 2)) * \
        (1 + mp.sin(mp.pi * h2) / (mp.sin(mp.pi * h3) - mp.sin(mp.pi * h1 + mp.pi * h2)))


def I1(h1, h2, h3):
    """int da db |ab|^{H-2} / prod_i |t_i a|^{h_i}|t_i b|^{h_i}, coefficient of the 3-pt structure (GR 1702.08016 (3.27))."""
    H = h1 + h2 + h3
    return mp.sqrt(mp.pi) * 2 ** (H - 1) * mp.gamma(1 - h1) * mp.gamma(1 - h2) * mp.gamma(1 - h3) / \
        mp.gamma((3 - H) / 2) * (_rho(h1, h2, h3) + _rho(h2, h3, h1) + _rho(h3, h1, h2))


# ------------------------------------------------------------------ planar integral I2
def J1(a, b, s):
    """int_R s(x) |x|^{a-1} |1-x|^{b-1} dx, s=(s_-, s_01, s_+) signs on (-inf,0),(0,1),(1,inf)."""
    B = lambda x, y: mp.gamma(x) * mp.gamma(y) / mp.gamma(x + y)
    return s[0] * B(a, 1 - a - b) + s[1] * B(a, b) + s[2] * B(b, 1 - a - b)


PP, SX, S1X, SXX, MM = (1, 1, 1), (-1, 1, 1), (1, 1, -1), (-1, 1, -1), (-1, -1, -1)


def I2_coeffs(h1, h2, h3, D):
    """alpha_i of the four small-z regions of the planar integral (derived in the chapter)."""
    a1 = J1(1 - h1, h1 + h2 - h3, PP) * J1(h1, 2 * D - h1, S1X) * J1(2 * D - h3, 2 - h2 - 2 * D, SXX)
    a2 = J1(h2 - h3, h3, PP) * J1(h1 + h3 - h2, 2 * D - h1, S1X) * J1(2 * D - h2, 2 - h2 - 2 * D, SXX)
    a3 = J1(2 * D - 1, h3, (1, -1, -1)) * J1(2 - h1 - 2 * D, h1 + h2 - h3, SX) * J1(1 - h3, 2 - h2 - 2 * D, S1X)
    a4 = J1(1 - h2 - h3, h3, MM) * J1(h2 + h3 - h1, h1 + h2 - h3, PP) * J1(h1 + h2 + h3 - 1, 2 * D - h1, S1X)
    return a1, a2, a3, a4


def I2_parts(h1, h2, h3, D, z=1):
    a1, a2, a3, a4 = I2_coeffs(h1, h2, h3, D)
    F1 = mp.hyper([1 - h1, h1, 2 * D - h3, 1 - h3], [1 + h2 - h3, 2 * D, 2 - h2 - h3], z)
    F2 = mp.hyper([1 - h1 - h2 + h3, h1 - h2 + h3, 2 * D - h2, 1 - h2], [2 - 2 * h2, 1 - h2 + h3, 2 * D - h2 + h3], z)
    F3 = mp.hyper([2 - h1 - 2 * D, 1 + h1 - 2 * D, 1 - h3, 2 - h3 - 2 * D], [2 + h2 - h3 - 2 * D, 3 - h2 - h3 - 2 * D, 2 - 2 * D], z)
    F4 = mp.hyper([h2 + h3 - h1, h1 + h2 + h3 - 1, h2 - 1 + 2 * D, h2], [2 * h2, h2 + h3 - 1 + 2 * D, h2 + h3], z)
    return (a1 * F1, a2 * z ** (h3 - h2) * F2, a3 * z ** (1 - 2 * D) * F3, a4 * z ** (h2 + h3 - 1) * F4)


def I2(h1, h2, h3, D, z=1, delta="1e-12"):
    """Planar integral, GR 1710.08113 (3.24) normalization (includes its overall minus sign).
    Some region coefficients have canceling poles when two dimensions coincide (or h2+h3 = 1 etc.);
    we then evaluate at split dimensions h2 + delta, h3 + 2 delta and Richardson-extrapolate delta -> 0."""
    try:
        with mp.workdps(mp.mp.dps):
            return sum(I2_parts(h1, h2, h3, D, z))
    except (ValueError, ZeroDivisionError):
        pass
    with mp.workdps(60):
        d = mp.mpf(delta)
        f = lambda e: sum(I2_parts(h1, h2 + e, h3 + 2 * e, D, z))
        return +(2 * f(d) - f(2 * d))


# ------------------------------------------------------------------ AdS2 Witten diagram
def a_witten(h1, h2, h3):
    """<O1O2O3> = -(lambda) a_123 /(N1 N2 N3) x structure, for bulk vertex lambda phi1 phi2 phi3 (unit-normalized ops)."""
    return mp.gamma((h1 + h2 - h3) / 2) * mp.gamma((h2 + h3 - h1) / 2) * mp.gamma((h1 + h3 - h2) / 2) * \
        mp.gamma((h1 + h2 + h3 - 1) / 2) / (2 * mp.pi * mp.gamma(h1 - 0.5) * mp.gamma(h2 - 0.5) * mp.gamma(h3 - 0.5))


def Nnorm(h):
    """two-point normalization of the boundary operator dual to a canonically normalized bulk scalar (d=1)."""
    return mp.sqrt((2 * h - 1) * mp.gamma(h) / (mp.sqrt(mp.pi) * mp.gamma(h - 0.5)))


def c3(h, c, q):
    """full c_123 and its two parts, h=(h1,h2,h3), c=(c1,c2,c3) OPE coefficients."""
    D = mp.mpf(1) / q
    h1, h2, h3 = h
    cc = c[0] * c[1] * c[2]
    cont = cc * (q - 1) * (q - 2) * bq(q) * I1(h1, h2, h3) / 2
    plan = cc * xi(h1, D) * xi(h2, D) * xi(h3, D) * I2(h1, h2, h3, D)
    return cont + plan, cont, plan


if __name__ == "__main__":
    for q in [4]:
        print([mp.nstr(hn(n, q), 8) for n in range(1, 6)])
