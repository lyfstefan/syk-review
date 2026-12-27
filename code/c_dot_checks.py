"""Closed forms of the quantum-dot chapter checked by quadrature (conformal regime, Delta = 1/q, asymmetry E).
a(x) = cosh(x/2) |Gamma(Delta + i(x/2pi - E))|^2 is the conformal spectral function up to a constant, x = w/T.
 (1) zero-bias conductance:   Phi_E(0) = int a(x)/(4 cosh^2(x/2)) = pi |Gamma(Delta+1/2+iE)|^2 / (2 Delta)
 (2) zero-bias slope:         dlog Phi_E/dv at 0 = (2/pi) Im psi(Delta + 1/2 + iE)
 (3) large bias:              Phi_E(v) -> pi (|v|/2pi)^{2 Delta-1} e^{+-pi E}
 (4) dot-metal junction:      <x> = 2 pi E/(1+2 Delta),  var x = 2 pi^2 Delta (D^2+E^2)/(D^2 (2D+1)),  D = Delta+1/2
 (5) junction of two critical systems: <y> = (D2 E1 + D1 E2)/(D1+D2),  var y = D1 D2 (D^2+dE^2)/(D^2(2D+1))
 (6) Coulomb blockade rate:   int dx f(x)[1-f(x-d)] a(x-d) = (pi/(2 Delta)) e^{-d/2} |Gamma(Delta+1/2+i(E+d/2pi))|^2,
     mean energy of the transferred electrons <x> = (2 pi E + d)/(1+2 Delta)
 (7) single-channel contact: transmission 4u sin(phi)/(1+2u sin(phi)+u^2), u -> 1/u duality
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import loggamma, digamma, gamma

def g2(a, y): return np.exp(2 * loggamma(a + 1j * y).real)
def a_of(x, D, E): return np.exp(np.logaddexp(x / 2, -x / 2) - np.log(2)) * g2(D, x / (2 * np.pi) - E)
def mfp(x): return 0.25 / np.cosh(np.clip(x / 2, -300, 300)) ** 2
def Phi(v, D, E): return quad(lambda x: a_of(x, D, E) * mfp(x - v), v - 60, v + 60, limit=400)[0]

if __name__ == "__main__":
    print("(1),(2) zero bias: quadrature / closed form")
    for D in (0.25, 1 / 6):
        for E in (0.0, 0.05, 0.1, 0.2):
            p0 = Phi(0, D, E); cf = np.pi * g2(D + 0.5, E) / (2 * D)
            h = 1e-3; sl = (Phi(h, D, E) - Phi(-h, D, E)) / (2 * h) / p0
            print(f"  Delta={D:.4f} E={E:.2f}: Phi(0)={p0:.8f} closed={cf:.8f}   slope={sl:.6f} closed={(2/np.pi)*digamma(D+0.5+1j*E).imag:.6f}")
    print("(3) large bias, Delta=1/4: Phi(v) / [pi (|v|/2pi)^(-1/2) e^{+-pi E}]")
    for E in (0.0, 0.1):
        for v in (20, 80, -20, -80):
            print(f"  E={E} v={v}: {Phi(v, 0.25, E) / (np.pi * (abs(v)/(2*np.pi))**-0.5 * np.exp(np.sign(v)*np.pi*E)):.5f}")
    print("    half width at half maximum (E=0): ", end="")
    from scipy.optimize import brentq
    print(brentq(lambda v: Phi(v, 0.25, 0.0) / Phi(0, 0.25, 0.0) - 0.5, 1, 10))
    print("    Phi(v)/Phi(0) sqrt(v) at v=80:", Phi(80, 0.25, 0) / Phi(0, 0.25, 0) * np.sqrt(80), " exact", np.pi * np.sqrt(2 * np.pi) / (2 * np.pi * gamma(0.75) ** 2))
    print("(4) dot-metal junction moments, Delta=1/4")
    for E in (0.05, 0.1, 0.2, 0.3):
        w = lambda x: a_of(x, 0.25, E) * mfp(x)
        L0 = quad(w, -80, 80, limit=400)[0]; L1 = quad(lambda x: x * w(x), -80, 80, limit=400)[0]; L2 = quad(lambda x: x * x * w(x), -80, 80, limit=400)[0]
        m = L1 / L0; var = L2 / L0 - m * m
        print(f"  E={E}: <x>={m:.7f}  4piE/3={4*np.pi*E/3:.7f}   var={var:.7f}  (pi^2/5)(1+16E^2/9)={np.pi**2/5*(1+16*E*E/9):.7f}")
    print("(5) general junction")
    for D1, E1, D2, E2 in [(0.25, 0.2, 0.25, 0.2), (0.25, 0.2, 0.5, 0.0), (0.25, 0.15, 1 / 6, -0.1), (1 / 6, 0.3, 0.5, 0.0)]:
        w = lambda y: g2(D1, y - E1) * g2(D2, y - E2)
        L0 = quad(w, -30, 30, limit=400)[0]; L1 = quad(lambda y: y * w(y), -30, 30, limit=400)[0]; L2 = quad(lambda y: y * y * w(y), -30, 30, limit=400)[0]
        D = D1 + D2; dE = E1 - E2
        print(f"  D1={D1:.3f} E1={E1} D2={D2:.3f} E2={E2}: <y>={L1/L0:.7f} closed={(D2*E1+D1*E2)/D:.7f}  var={L2/L0-(L1/L0)**2:.7f} closed={D1*D2*(D*D+dE*dE)/(D*D*(2*D+1)):.7f}")
    print("(6) Coulomb-blockade rate integral, Delta=1/4")
    f = lambda x: 1 / (1 + np.exp(np.clip(x, -300, 300)))
    for E, d in [(0.0, 0.0), (0.0, 3.0), (0.1, -2.0), (0.1, 5.0)]:
        w = lambda x: f(x) * (1 - f(x - d)) * a_of(x - d, 0.25, E)
        L0 = quad(w, -80, 80, limit=400)[0]; L1 = quad(lambda x: x * w(x), -80, 80, limit=400)[0]
        cf = np.pi / (2 * 0.25) * np.exp(-d / 2) * g2(0.75, E + d / (2 * np.pi))
        print(f"  E={E} delta={d}: rate={L0:.8f} closed={cf:.8f}   <x>={L1/L0:.7f} closed={(2*np.pi*E+d)/1.5:.7f}")
    print("    Fermi-liquid limit (Delta=1/2): peak shape (1/2) d/sinh d:", end=" ")
    for d in (0.5, 2.0):
        r = 0.5 * g2(1.0, d / (2 * np.pi)) / (g2(1.0, 0) * np.cosh(d / 2)); print(f"{r:.6f} vs {0.5*d/np.sinh(d):.6f}", end="; ")
    print()
    print("    peak position xi*/T for small E, q=4: 2 pi/(1+2 psi'(3/4)/pi^2) =", 2 * np.pi / (1 + 2 * float(__import__('scipy.special', fromlist=['polygamma']).polygamma(1, 0.75)) / np.pi**2))
    E = 0.02
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda z: -(g2(0.75, z / (2 * np.pi)) / np.cosh(z / 2 - np.pi * E)), bounds=(-2, 2), method="bounded", options=dict(xatol=1e-10))
    print("    numerical maximum of |Gamma(3/4+i z/2pi)|^2/cosh(z/2 - pi E) at E=0.02: z*/E =", r.x / E)
    print("(7) single-channel contact, Delta=1/4: T(u) = 2 sqrt2 u/(1+sqrt2 u+u^2)")
    Tr = lambda u: 4 * u * np.sin(np.pi / 4) / (1 + 2 * u * np.sin(np.pi / 4) + u * u)
    print("    T(0.3), T(1/0.3):", Tr(0.3), Tr(1 / 0.3), "  T_max = T(1) =", Tr(1.0), " 2 sin(phi)/(1+sin(phi)) =", 2 * np.sin(np.pi / 4) / (1 + np.sin(np.pi / 4)))
    print("constants: Gamma(3/4)^2/pi^(5/4) =", gamma(0.75) ** 2 / np.pi**1.25, "  Gamma(3/4)^2/pi^(1/4) =", gamma(0.75) ** 2 / np.pi**0.25,
          "  T=0 prefactor 1/(sqrt(pi)(4pi)^(1/4)) =", 1 / (np.sqrt(np.pi) * (4 * np.pi) ** 0.25), " psi'(3/4) =", float(__import__('scipy.special', fromlist=['polygamma']).polygamma(1, 0.75)))
