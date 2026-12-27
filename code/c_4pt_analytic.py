"""Analytic checks for the chapter 'The four-point function in detail' (prefix c_4pt).

Every number quoted in Sections 1-5 of sections/c_4pt.tex is printed by this script.
Run:  OMP_NUM_THREADS=2 python c_4pt_analytic.py  > c_4pt_analytic.log
Data: ../figures/data_c_4pt_analytic.npz  (operator tables, F_{h!=2}(chi), k_c(h) curves)
"""
import numpy as np
import mpmath as mp

mp.mp.dps = 15
pi = mp.pi


# ------------------------------------------------------------------ basic objects
def kc(h, q):
    """Conformal ladder-kernel eigenvalue (Maldacena-Stanford form)."""
    D = mp.mpf(1) / q
    return -(q - 1) * mp.gamma(1.5 - D) * mp.gamma(1 - D) / (mp.gamma(0.5 + D) * mp.gamma(D)) * \
        mp.gamma(D + h / 2) * mp.gamma(0.5 + D - h / 2) / (mp.gamma(1.5 - D - h / 2) * mp.gamma(1 - D + h / 2))


def alpha0(q):
    return 2 * pi * q / ((q - 1) * (q - 2) * mp.tan(pi / q))


def Ocl(a, b):
    """closed form of int dy sgn(x-y)|x-y|^-a sgn(y)|y|^-b  =  Ocl * |x|^(1-a-b)"""
    return 2 * mp.gamma(1 - a) * mp.gamma(1 - b) * mp.cos(pi * a / 2) * mp.cos(pi * b / 2) / \
        (mp.gamma(2 - a - b) * mp.cos(pi * (a + b) / 2))


def Ecl(a, b):
    """closed form of int dy sgn(x-y)|x-y|^-a |y|^-b  =  Ecl * sgn(x)|x|^(1-a-b)"""
    return 2 * mp.gamma(1 - a) * mp.gamma(1 - b) * mp.cos(pi * a / 2) * mp.sin(pi * b / 2) / \
        (mp.gamma(2 - a - b) * mp.sin(pi * (a + b) / 2))


def Obeta(a, b):
    s = a + b - 1
    return mp.beta(1 - a, 1 - b) - mp.beta(1 - b, s) - mp.beta(1 - a, s)


def Ebeta(a, b):
    s = a + b - 1
    return mp.beta(1 - a, 1 - b) + mp.beta(1 - b, s) - mp.beta(1 - a, s)


def kc_position(h, q):
    """k_c from the two position-space convolutions: k_c = (1/alpha0) O(2D,2-2D-h) E(2D,1-h)."""
    D = mp.mpf(1) / q
    return Ocl(2 * D, 2 - 2 * D - h) * Ecl(2 * D, 1 - h) / alpha0(q)


def Fh(h, chi):
    return chi ** h * mp.hyp2f1(h, h, 2 * h, chi)


def Acoef(h):
    return mp.gamma(h) ** 2 / mp.gamma(2 * h) * mp.cos(pi * h / 2) ** 2 / mp.cos(pi * h)


def Bcoef(h):
    return -mp.gamma(1 - h) ** 2 / mp.gamma(2 - 2 * h) * mp.sin(pi * h / 2) ** 2 / mp.cos(pi * h)


def Psi(h, chi):
    """SL(2,R) eigenfunction, closed forms; h=2n handled through A F_h only."""
    chi = mp.mpf(chi) if not isinstance(chi, mp.mpc) else chi
    if chi < 1:
        if abs(mp.im(h)) < 1e-30 and abs(mp.re(h) / 2 - mp.nint(mp.re(h) / 2)) < 1e-20 and mp.re(h) > 1:
            return mp.gamma(h) ** 2 / mp.gamma(2 * h) * Fh(h, chi)
        return Acoef(h) * Fh(h, chi) + Bcoef(h) * Fh(1 - h, chi)
    z2 = ((2 - chi) / chi) ** 2
    return mp.gamma(h / 2) * mp.gamma(0.5 - h / 2) / mp.sqrt(pi) * mp.hyp2f1(h / 2, 0.5 - h / 2, 0.5, z2)


def Psi_int(h, chi):
    """integral representation (1/2) int dy |chi|^h / (|y|^h |y-chi|^h |1-y|^(1-h))"""
    f = lambda y: abs(chi) ** h / (abs(y) ** h * abs(y - chi) ** h * abs(1 - y) ** (1 - h))
    pts = sorted([-mp.inf, 0, chi, 1, mp.inf])
    return 0.5 * mp.quad(f, pts)


def F0(chi, q):
    D = mp.mpf(1) / q
    if chi < 1:
        return -chi ** (2 * D) + (chi / (1 - chi)) ** (2 * D)
    return -chi ** (2 * D) - (chi / (chi - 1)) ** (2 * D)


def inner(f, g):
    """<f,g> = int_0^2 dchi/chi^2 f g  (f, g real or complex functions of chi)"""
    return mp.quad(lambda x: f(x) * g(x) / x ** 2, [0, 0.5, 1, 1.5, 2])


def roots(q, nmax):
    D = mp.mpf(1) / q
    out = []
    for n in range(1, nmax + 1):
        pole = 2 * D + 2 * n + 1
        # k_c decreases from +inf just above the pole to 0 at pole+2-4D; bracket the root of k_c=1
        a, b = pole + mp.mpf('1e-10'), pole + min(mp.mpf('0.999'), 2 - 4 * D - mp.mpf('1e-6'))
        for _ in range(80):              # bisection (k_c - 1 changes sign once on (a,b))
            m = (a + b) / 2
            if kc(m, q) > 1: a = m
            else: b = m
        h = mp.findroot(lambda x: kc(x, q) - 1, (a + b) / 2)
        out.append(h)
    return out


def dkc(h, q):
    return mp.diff(lambda x: kc(x, q), h)


def cn2(h, q):
    return alpha0(q) * (h - 0.5) / (pi * mp.tan(pi * h / 2)) * mp.gamma(h) ** 2 / mp.gamma(2 * h) / dkc(h, q)


def cn2_largeq(n, q):
    n = mp.mpf(n)
    return 4 / mp.mpf(q) ** 2 * n * (2 * n + 1) * (2 * n * n + n + 1) / ((2 * n - 1) ** 3 * (n + 1) ** 3) * \
        mp.factorial(2 * n) ** 2 / mp.factorial(4 * n)


def kc2prime_closed(q):
    D = mp.mpf(1) / q
    return -pi / mp.sin(2 * pi * D) + (1 / D - 1 / (1 - D) - 2 / (1 - 2 * D)) / 2


if __name__ == "__main__":
    out = {}
    print("=== 1. position-space convolutions: Beta sums vs closed forms vs quadrature")
    for (a, b) in [(0.5, 0.8), (1 / 3., 0.9), (0.25, 0.95)]:
        a, b = mp.mpf(a), mp.mpf(b)
        num = mp.quad(lambda y: mp.sign(1 - y) * abs(1 - y) ** (-a) * mp.sign(y) * abs(y) ** (-b), [-mp.inf, 0, 1, mp.inf])
        print(f"  O(a={float(a):.3f},b={float(b):.3f}): quad={float(num):+.10f} beta={float(Obeta(a,b)):+.10f} closed={float(Ocl(a,b)):+.10f}")
    for (a, b) in [(0.5, 0.3), (1 / 3., 0.2), (0.25, 0.6)]:
        a, b = mp.mpf(a), mp.mpf(b)
        L = mp.mpf(10) ** 6
        # principal-value symmetric cutoff at infinity
        num = mp.quad(lambda y: mp.sign(1 - y) * abs(1 - y) ** (-a) * abs(y) ** (-b), [-L, 0, 1, L + 1])
        print(f"  E(a={float(a):.3f},b={float(b):.3f}): quad(|y|<1e6)={float(num):+.6f} beta={float(Ebeta(a,b)):+.10f} closed={float(Ecl(a,b)):+.10f}")

    print("=== 2. k_c(h) from position space vs MS form; q=4 tangent form")
    for q in (4, 6, 8):
        for h in (mp.mpf('0.7'), mp.mpf(2), mp.mpf('3.3'), mp.mpf('-0.4'), mp.mpc(0.5, 1.2)):
            print(f"  q={q} h={complex(h)}: position={complex(kc_position(h,q)):.12f}  MS={complex(kc(h,q)):.12f}")
    for h in (mp.mpf('0.7'), mp.mpf('3.3'), mp.mpf(5)):
        print(f"  q=4 h={float(h)}: -3/2 tan(pi(h-1/2)/2)/(h-1/2)={float(-1.5*mp.tan(pi*(h-0.5)/2)/(h-0.5)):.12f}  MS={float(kc(h,4)):.12f}")
    for q in (4, 6, 8):
        print(f"  q={q}: k_c(0)={float(kc(mp.mpf('1e-30'),q)):.6f} (expect {-(q-1)}), k_c(1/2)={float(kc(mp.mpf(0.5),q)):.6f}, k_c(4)={float(kc(mp.mpf(4),q)):.6f}, k_c(6)={float(kc(mp.mpf(6),q)):.6f}")
    print(f"  large q: q=1e6 k_c(3.3)={float(kc(mp.mpf('3.3'),10**6)):.6f} vs 2/(h(h-1))={2/(3.3*2.3):.6f}")

    print("=== 3. Psi_h: integral representation vs hypergeometric forms")
    for h in (mp.mpf('0.3'), mp.mpf('0.65'), mp.mpc(0.5, 0.8)):
        for chi in (mp.mpf('0.3'), mp.mpf('0.7'), mp.mpf('1.5'), mp.mpf('3.0'), mp.mpf('-0.6')):
            ch_eff = chi if chi > 0 else chi / (chi - 1)
            print(f"  h={complex(h)} chi={float(chi)}: integral={complex(Psi_int(h,chi)):.10f} closed={complex(Psi(h,ch_eff)):.10f}")
    print("  value at chi=2: Psi_h(2)=Gamma(h/2)Gamma(1/2-h/2)/sqrt(pi) vs 2^h Gamma(h/2)Gamma(1-h)/Gamma(1-h/2)")
    for h in (mp.mpf('0.3'), mp.mpf('0.65')):
        print("   ", float(mp.gamma(h/2)*mp.gamma(0.5-h/2)/mp.sqrt(pi)), float(2**h*mp.gamma(h/2)*mp.gamma(1-h)/mp.gamma(1-h/2)))
    print("  B(h) near h=2n: B(2n+eps)/eps -> pi^2 Gamma(2h-1)/(2 Gamma(h)^2)")
    for n in (1, 2, 3):
        with mp.workdps(40):
            e = mp.mpf('1e-20')
            h = 2 * n
            print(f"   n={n}: B/eps={float(Bcoef(h+e)/e):.10f}  formula={float(pi**2*mp.gamma(2*h-1)/(2*mp.gamma(h)**2)):.10f}")
    print("  boundary condition at chi=1: Psi = a_pm + b_pm log|1-chi| on both sides")
    for h in (mp.mpf('0.3'), mp.mpf(2), mp.mpc(0.5, 0.8)):
        res = []
        for sgn in (-1, 1):
            e1, e2 = mp.mpf('1e-8'), mp.mpf('1e-9')
            p1, p2 = Psi(h, 1 + sgn * e1), Psi(h, 1 + sgn * e2)
            bb = (p1 - p2) / (mp.log(e1) - mp.log(e2)); aa = p1 - bb * mp.log(e1)
            res.append((complex(aa), complex(bb)))
        print(f"   h={complex(h)}: chi<1 (a,b)={res[0][0]:.6f},{res[0][1]:.6f}   chi>1 (a,b)={res[1][0]:.6f},{res[1][1]:.6f}")

    print("=== 4. inner products <f,g> = int_0^2 dchi/chi^2 f g")
    for n in (1, 2, 3):
        for m in (1, 2, 3):
            if m < n: continue
            v = inner(lambda x: Psi(mp.mpf(2 * n), x), lambda x: Psi(mp.mpf(2 * m), x))
            exp = pi ** 2 / (8 * n - 2) if n == m else 0
            print(f"  <Psi_{2*n},Psi_{2*m}> = {float(v):+.10f}   expected {float(exp):.10f}")
    for n in (1, 2):
        for s in (0.7, 1.9):
            h = mp.mpc(0.5, s)
            v = inner(lambda x: Psi(mp.mpf(2 * n), x), lambda x: Psi(h, x))
            print(f"  <Psi_{2*n},Psi_(1/2+{s}i)> = {complex(v):.3e}   expected 0")
    print("  continuous series: |A(h)|^2 = pi tan(pi h)/(4h-2) on h=1/2+is")
    for s in (0.3, 1.0, 2.5):
        h = mp.mpc(0.5, s)
        print(f"   s={s}: |A|^2={float(abs(Acoef(h))**2):.10f}  A*B={complex(Acoef(h)*Bcoef(h)*0+Acoef(h)*mp.conj(Acoef(h))):.6f} formula={complex(pi*mp.tan(pi*h)/(4*h-2)):.10f}")
    print("  Wronskian identity at finite eps (tests the cancellation at chi=1): (l'-l) int_eps^2 Psi_h Psi_h'/chi^2 = -(1-eps) W(eps)")
    for (h, hp) in ((mp.mpc(0.5, 0.7), mp.mpc(0.5, 1.1)), (mp.mpf(2), mp.mpc(0.5, 0.9)), (mp.mpf('0.3'), mp.mpf('0.8'))):
        eps = mp.mpf('1e-3')
        lhs = (hp * (hp - 1) - h * (h - 1)) * mp.quad(lambda x: Psi(h, x) * Psi(hp, x) / x ** 2, [eps, 0.5, 1, 1.5, 2])
        f = lambda x: Psi(h, x); g = lambda x: Psi(hp, x)
        W = f(eps) * mp.diff(g, eps) - mp.diff(f, eps) * g(eps)
        print(f"   h={complex(h)} h'={complex(hp)}: lhs={complex(lhs):.10f}  rhs={complex(-(1-eps)*W):.10f}")

    print("=== 5. projection of the zero-rung function: <Psi_h,F0> = alpha0 k_c(h)/2")
    for q in (4, 6):
        for h in (mp.mpf(2), mp.mpf(4), mp.mpc(0.5, 0.6), mp.mpc(0.5, 1.7)):
            v = inner(lambda x: Psi(h, x), lambda x: F0(x, q))
            print(f"  q={q} h={complex(h)}: numeric={complex(v):.10f}  alpha0 k_c/2={complex(alpha0(q)*kc(h,q)/2):.10f}")

    print("=== 6. F0 rebuilt from the poles of k_c at h=1+2D+2n (no free parameter)")
    for q in (4, 6):
        D = mp.mpf(1) / q
        def resid(n):
            h0 = 1 + 2 * D + 2 * n
            # Res k_c at h0 (Gamma(1/2+D-h/2) pole) times the rest of the integrand
            P = -(q - 1) * mp.gamma(1.5 - D) * mp.gamma(1 - D) / (mp.gamma(0.5 + D) * mp.gamma(D))
            res_k = P * mp.gamma(D + h0 / 2) * (-2 * (-1) ** n / mp.factorial(n)) / (mp.gamma(1.5 - D - h0 / 2) * mp.gamma(1 - D + h0 / 2))
            pref = (2 * h0 - 1) / (2 * pi * mp.tan(pi * h0 / 2)) * mp.gamma(h0) ** 2 / mp.gamma(2 * h0)
            return h0, -alpha0(q) * pref * res_k
        print(f"  q={q}: r_0={float(resid(0)[1]):.12f}  2*Delta={float(2*D):.12f};  r_1={float(resid(1)[1]):.6e}")
        for chi in (mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.8')):
            s = mp.nsum(lambda n: (lambda hr: hr[1] * Fh(hr[0], chi))(resid(int(n))), [0, mp.inf])
            print(f"  q={q} chi={float(chi)}: pole sum={float(s):.12f}  F0={float(F0(chi,q)):.12f}")

    print("=== 7. operator spectrum h_n, k_c'(h_n), c_n^2")
    tab = {}
    for q in (4, 6, 8, 12, 100, 1000):
        hs = roots(q, 6)
        rows = []
        for n, h in enumerate(hs, 1):
            rows.append((n, float(h), float(dkc(h, q)), float(cn2(h, q)), float(cn2_largeq(n, q))))
        tab[q] = np.array(rows)
        print(f"  q={q}: alpha0={float(alpha0(q)):.6f}")
        for r in rows:
            print(f"    n={r[0]} h_n={r[1]:.6f} k_c'={r[2]:+.5f} c_n^2={r[3]:.6e}  large-q formula {r[4]:.6e}  ratio={r[3]/r[4]:.4f}")
    for q in (4, 6, 8, 12, 100, 1000):
        out[f"ope_q{q}"] = tab[q]
    print("  q^2 c_1^2 for q -> inf:", [float(cn2(roots(q,1)[0], q) * q * q) for q in (100, 1000, 10000)], " (limit 1)")

    print("=== 8. k_c'(2): closed form vs numerical derivative; alpha_K")
    aG = {4: 0.1871, 6: 0.1737, 8: 0.1522}
    for q in (4, 6, 8, 12, 100, 10**4):
        num = dkc(mp.mpf(2), q); cl = kc2prime_closed(q)
        s = f"  q={q}: k_c'(2) numeric={float(num):.8f} closed={float(cl):.8f}"
        if q in aG:
            s += f"  alpha_K=-q k_c'(2) alpha_G={float(-q*cl*aG[q]):.4f}  alpha_S=alpha_K/(6 q^2 alpha0)={float(-q*cl*aG[q]/(6*q*q*alpha0(q))):.5f}"
        print(s)
    print("  q=4 exact: -pi-2/3 =", float(-pi - mp.mpf(2) / 3))

    print("=== 9. h=2 mode norms and the time-ordered mode sum")
    for n in (2, 3, 4, 5, 7):
        f = lambda t: mp.sin(n * t / 2) / mp.tan(t / 2) - n * mp.cos(n * t / 2)
        I = 2 * mp.quad(lambda t: f(t) ** 2 / (4 * mp.sin(t / 2) ** 2), [0, pi / 2, pi])
        print(f"  n={n}: int_0^2pi f_n^2/(4 sin^2) = {float(I):.10f}   pi n(n^2-1)/6 = {float(pi*n*(n*n-1)/6):.10f}")
    def modesum(t12, t34, tb, nmax=4000):
        s = 0
        for n in range(2, nmax):
            fn = lambda t: np.sin(n * t / 2) / np.tan(t / 2) - n * np.cos(n * t / 2)
            s += 2 * np.cos(n * tb) * fn(t12) * fn(t34) / (n * n * (n * n - 1.0))
        return s
    for (t12, t34, tb) in [(1.0, 0.8, np.pi), (1.5, 1.5, 2.6), (2.0, 0.5, 2.0)]:
        cl = (t12 / (2 * np.tan(t12 / 2)) - 1) * (t34 / (2 * np.tan(t34 / 2)) - 1)
        print(f"  theta12={t12} theta34={t34} sep={tb:.2f}: mode sum={modesum(t12,t34,tb):.8f}  closed={cl:.8f}")

    print("=== 10. conformal F_{h!=2}(chi) (sum over poles, 30 terms) for the figure")
    chis = np.linspace(0.02, 0.9, 45)
    for q in (4,):
        hs = roots(q, 30)
        cs = [cn2(h, q) for h in hs]
        Fv = np.array([float(sum(c * Fh(h, mp.mpf(x)) for c, h in zip(cs, hs))) for x in chis])
        F1 = np.array([float(cs[0] * Fh(hs[0], mp.mpf(x))) for x in chis])
        out["chi"] = chis; out["Fh2_q4"] = Fv; out["Fh2_first_q4"] = F1
        out["F0_q4"] = np.array([float(F0(mp.mpf(x), 4)) for x in chis])
        for x in (0.1, 0.3, 0.5, 0.7, 0.9):
            terms = [float(c * Fh(h, mp.mpf(x))) for c, h in zip(cs, hs)]
            print(f"  chi={x}: F_(h!=2)={sum(terms):.8f}  (n=1 term {terms[0]:.8f}, n<=3 {sum(terms[:3]):.8f}, n<=10 {sum(terms[:10]):.8f})")
    # k_c(h) curves for the figure
    hgrid = np.linspace(-1.5, 8.5, 2001)
    for q in (4, 6, 8):
        vals = []
        for x in hgrid:
            try:
                vals.append(float(kc(mp.mpf(x), q)))
            except Exception:
                vals.append(np.nan)
        out[f"kc_q{q}"] = np.array(vals)
    out["hgrid"] = hgrid
    sgrid = np.linspace(0, 6, 301)
    for q in (4, 6, 8):
        out[f"kc_line_q{q}"] = np.array([float(mp.re(kc(mp.mpc(0.5, s), q))) for s in sgrid])
    out["sgrid"] = sgrid
    np.savez("../figures/data_c_4pt_analytic.npz", **out)
    print("saved ../figures/data_c_4pt_analytic.npz")
