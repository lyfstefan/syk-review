"""Numerical checks of the derivations in Appendix 'Detailed derivations'.

Run:  python derivation_checks.py
Each block prints the analytic value next to an independent numerical evaluation.
"""
import numpy as np
from scipy import integrate, optimize, special
from scipy.special import gamma as G, airy
import sympy as sp

# ---------------------------------------------------------------- D.1  k_c(h)
def kc_ms(h, q):
    """Maldacena-Stanford form of the conformal kernel eigenvalue."""
    D = 1.0 / q
    return -(q - 1) * G(1.5 - D) * G(1 - D) / (G(0.5 + D) * G(D)) * \
        G(D + h / 2) * G(0.5 + D - h / 2) / (G(1.5 - D - h / 2) * G(1 - D + h / 2))

def kc_fourier(h, q):
    """Product of Fourier prefactors, Eq. (kc-fourier) of the appendix."""
    D = 1.0 / q
    return (q - 1) * (1 - 2 * D) * np.sin(2 * np.pi * D) / np.pi * G(1 - 2 * D) ** 2 * \
        G(h + 2 * D - 1) * np.cos(np.pi * (D + h / 2)) / (G(1 - 2 * D + h) * np.cos(np.pi * (D - h / 2)))

print("D.1  k_c(h): Fourier-space product vs. Maldacena-Stanford form")
for q in (4, 6, 8):
    for h in (2.0, 3.3, 0.7, -0.4):
        print(f"   q={q} h={h:5.2f}  fourier={kc_fourier(h,q):+.10f}  MS={kc_ms(h,q):+.10f}")

def eps_asym(n, q):
    D = 1.0 / q
    A = G(1.5 - D) * G(1 - D) / (G(0.5 + D) * G(D))
    return 2 * (q - 1) * A * np.sin(2 * np.pi * D) / np.pi * \
        G(2 * D + n) * G(2 * D + n + 0.5) / (G(n + 1) * G(n + 1.5))

print("   roots h_n of k_c(h)=1 vs. h_n ~ 2Delta+2n+1+eps_n")
for q in (4, 6):
    D = 1.0 / q
    for n in (1, 2, 3, 5, 10, 20):
        base = 2 * D + 2 * n + 1
        root = optimize.brentq(lambda h: kc_ms(h, q) - 1, base + 1e-9, base + 0.999)
        print(f"   q={q} n={n:2d}  exact={root:.5f}  asymptotic={base+eps_asym(n,q):.5f}")

# ---------------------------------------------------------------- D.2  k_R(h)
print("\nD.2  double integral  I(alpha,s)=Gamma(alpha)^2 Gamma(s-2alpha)/Gamma(s)")
for q, h in ((4, -1.0), (4, -0.5), (6, -1.0), (8, -0.25)):
    D = 1.0 / q; al = 1 - 2 * D; s = 2 - 2 * D - h
    # substitute a=u^(1/al), c=v^(1/al) to remove the integrable endpoint singularities
    f = lambda v, u: (1 + u ** (1 / al) + v ** (1 / al)) ** (-s) / al ** 2
    num, err = integrate.dblquad(f, 0, np.inf, 0, np.inf, epsabs=1e-11, epsrel=1e-9)
    ana = G(al) ** 2 * G(s - 2 * al) / G(s)
    kR = G(3 - 2 * D) * G(2 * D - h) / (G(1 + 2 * D) * G(2 - 2 * D - h))
    print(f"   q={q} h={h:5.2f}  numeric={num:.8f}  analytic={ana:.8f}   k_R(h)={kR:.6f}")
for q in (4, 6, 8, 1e6):
    D = 1.0 / q
    pref = (1 - D) / D * (1 - 2 * D) * np.sin(2 * np.pi * D) / np.pi * G(1 - 2 * D) ** 2
    print(f"   q={q:g}: prefactor={pref:.10f}  Gamma(3-2D)/Gamma(1+2D)={G(3-2*D)/G(1+2*D):.10f}")

# ---------------------------------------------------------------- D.3  large q
print("\nD.3  large-q thermodynamics: q^2 (S - log2/2) vs. -pi^2/4 + pi^2 T/J")
def v_of(bJ):
    return optimize.brentq(lambda v: np.pi * v / np.cos(np.pi * v / 2) - bJ, 1e-12, 1 - 1e-14)
def logZq2(bJ):   # q^2 (log Z/N - log2/2)
    v = v_of(bJ)
    return np.pi * v * (np.tan(np.pi * v / 2) - np.pi * v / 4)
for bJ in (50., 100., 200., 400.):
    h = 1e-3 * bJ
    dlog = (logZq2(bJ + h) - logZq2(bJ - h)) / (2 * h)
    S = logZq2(bJ) - bJ * dlog       # q^2 (S/N - log2/2)
    print(f"   beta J={bJ:5.0f}:  numeric={S:+.6f}   -pi^2/4+pi^2/(beta J)={-np.pi**2/4+np.pi**2/bJ:+.6f}")

# ---------------------------------------------------------------- D.4  JT gravity
print("\nD.4  JT gravity")
z, z1 = sp.symbols('z z1')
y = sp.sin(2 * sp.pi * z) / (4 * sp.pi)
integrand = 1 / ((z1 ** 2 - z ** 2) * 4 * y) * 1 / (2 * z) ** 2
W11 = sp.simplify(sp.residue(sp.series(integrand, z, 0, 4).removeO(), z, 0))
print("   W_{1,1}(z1) from topological recursion:", sp.factor(W11))
b = sp.symbols('b', positive=True)
lap = sp.integrate(b * (b ** 2 + 4 * sp.pi ** 2) / 48 * sp.exp(-b * z1), (b, 0, sp.oo), conds='none')
print("   Laplace transform of b V_{1,1}(b):      ", sp.factor(sp.simplify(lap)))
for beta in (0.5, 1.0, 3.0):
    ztr = lambda bb: np.exp(-bb ** 2 / (4 * beta)) / (2 * np.sqrt(np.pi * beta))
    Z11 = integrate.quad(lambda bb: bb * ztr(bb) * (bb ** 2 + 4 * np.pi ** 2) / 48, 0, np.inf)[0]
    Zd = integrate.quad(lambda E: (np.exp(-beta * E + 2 * np.pi * np.sqrt(E)) - np.exp(-beta * E - 2 * np.pi * np.sqrt(E))) / (8 * np.pi ** 2), 0, np.inf, limit=400)[0]
    V21 = lambda bb: (4*np.pi**2+bb**2)*(12*np.pi**2+bb**2)*(6960*np.pi**4+384*np.pi**2*bb**2+5*bb**4)/2211840
    Z21 = integrate.quad(lambda bb: bb * ztr(bb) * V21(bb), 0, np.inf)[0]
    print(f"   beta={beta}: Z_11 quad={Z11:.8f}  closed={np.sqrt(beta)*(beta+np.pi**2)/(12*np.sqrt(np.pi)):.8f};"
          f"  Z_disk quad={Zd:.6f} closed={np.exp(np.pi**2/beta)/(4*np.sqrt(np.pi)*beta**1.5):.6f};  Z_21={Z21:.6f}")
print("   Airy model: int dx e^{beta x}[Ai'(x)^2 - x Ai(x)^2]  vs  e^{beta^3/12}/(2 sqrt(pi) beta^{3/2})")
def rho_ai(x):
    ai, aip, _, _ = airy(x)
    return aip ** 2 - x * ai ** 2
for beta in (0.5, 1.0, 2.0):
    num = integrate.quad(lambda x: np.exp(beta * x) * rho_ai(x), -np.inf, 30, limit=2000)[0]
    print(f"   beta={beta}: numeric={num:.8f}  exact={np.exp(beta**3/12)/(2*np.sqrt(np.pi)*beta**1.5):.8f}")
# top coefficients of V_{g,1}: Airy prediction vs JT
print("   leading large-beta coefficient of Z_{g,1} after Airy rescaling:  g=1 ->",
      "JT", 1/(12*2**1), "Airy", 1/24, ";  g=2 -> JT", 1/(72*2**3), "Airy", 1/(12**2*2*2))

# ---------------------------------------------------------------- D.5  sine kernel
print("\nD.5  GUE kernel K_N(x,y) at the band centre vs. sine kernel")
def herm_funcs(N, x):
    """Normalized Hermite functions phi_0..phi_N at points x (weight e^{-x^2/2})."""
    phi = np.zeros((N + 1, len(x)))
    phi[0] = np.pi ** -0.25 * np.exp(-x ** 2 / 2)
    phi[1] = np.sqrt(2) * x * phi[0]
    for n in range(1, N):
        phi[n + 1] = np.sqrt(2 / (n + 1)) * x * phi[n] - np.sqrt(n / (n + 1)) * phi[n - 1]
    return phi
N = 400
rho0 = np.sqrt(2 * N) / np.pi
for s in (0.25, 0.5, 1.0, 1.5, 2.5):
    x = np.array([0.0, s / rho0])
    ph = herm_funcs(N, x)
    Kxy = np.sum(ph[:N, 0] * ph[:N, 1])          # direct sum
    KCD = np.sqrt(N / 2) * (ph[N, 0] * ph[N - 1, 1] - ph[N - 1, 0] * ph[N, 1]) / (x[0] - x[1])
    print(f"   s={s:4.2f}: sum={Kxy/rho0:+.6f}  Christoffel-Darboux={KCD/rho0:+.6f}  sin(pi s)/(pi s)={np.sin(np.pi*s)/(np.pi*s):+.6f}")
