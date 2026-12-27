"""Real-frequency large-N solver for complex SYK dots (q=4) on a square lattice with uniform, flavor-diagonal
nearest-neighbour hopping t (the translation-invariant lattice), at chemical potential mu:

    G(k,w) = 1/(z(w) - eps_k),  z = w + mu - Sigma_R(w),  eps_k = -2t(cos kx + cos ky),
    G_loc(w) = int_k G(k,w) = (2/(pi z)) K(4t/z)   (t = 0: single dot, G_loc = 1/z),
    Sigma^>(time) = J^2 G^>(time)^2 G^<(-time),  Sigma^<(time) = J^2 G^<(time)^2 G^>(-time),
    Im Sigma_R = -(i/2)(Sigma^> - Sigma^<),  Re Sigma_R by Kramers-Kronig.

Conventions as in realfreq_solver.py: G^>(w) = -2 pi i A (1-f), G^<(w) = 2 pi i A f, A = -Im G_loc/pi.
Also: transport functions of the square lattice (a = 1)
    Phi_xx(e) = int_k delta(e-eps_k) v_x^2,  Phi_H(e) = int_k delta(e-eps_k) v_x^2 d^2eps/dky^2,
and the energy integrals  int de Phi(e) A(e,w)^n  for Lorentzian A(e,w) = -Im[1/(z-e)]/pi.
"""
import numpy as np
from realfreq_solver import hilbert_re


def ellipk_agm(k):
    """Complete elliptic integral K(k) (modulus k, complex) from the arithmetic-geometric mean."""
    a = np.ones_like(k, dtype=complex); b = np.sqrt(1 - k * k)
    for _ in range(14):
        an = 0.5 * (a + b); bn = np.sqrt(a * b)
        bn = np.where((an.conjugate() * bn).real < 0, -bn, bn)      # the branch closer to the arithmetic mean
        a, b = an, bn
    return np.pi / (2 * a)


def gloc_square(z, t):
    """Local Green function of the square lattice, int_k 1/(z - eps_k), Im z > 0."""
    if t == 0: return 1 / z
    return 2 / (np.pi * z) * ellipk_agm(4 * t / z)


def solve(T, mu, J=1.0, t=0.0, wmax=16.0, n=2**17, tol=1e-9, maxiter=6000, x=0.3, A0=None, eta=None):
    w = np.linspace(-wmax, wmax, n, endpoint=False); dw = w[1] - w[0]
    tt = np.fft.fftfreq(n, d=dw) * 2 * np.pi
    f = 0.5 * (1 - np.tanh(w / (2 * T)))
    if eta is None: eta = 2 * dw if t == 0 else 1e-6
    if A0 is None:
        W = 2 * J
        A = np.where(np.abs(w + mu) < W, np.sqrt(np.clip(W**2 - (w + mu)**2, 0, None)) / (0.5 * np.pi * W**2), 0)
    else:
        A = A0.copy()
    ph_m = np.exp(-1j * w[0] * tt); ph_p = np.exp(1j * w[0] * tt)
    to_t = lambda X: np.fft.fft(X) * dw / (2 * np.pi) * ph_m
    to_w = lambda X: np.fft.ifft(X * ph_p) * (2 * np.pi / dw)
    rev = lambda X: np.roll(X[::-1], 1)                              # X(-time)
    for it in range(maxiter):
        Gg = to_t(-2j * np.pi * A * (1 - f)); Gl = to_t(2j * np.pi * A * f)
        Sg = to_w(J**2 * Gg**2 * rev(Gl)); Sl = to_w(J**2 * Gl**2 * rev(Gg))
        imS = np.minimum((-0.5j * (Sg - Sl)).real, 0.0)
        reS = hilbert_re(imS, dw)
        z = w + mu + 1j * eta - reS - 1j * imS
        G = gloc_square(z, t)
        An = np.maximum(-G.imag / np.pi, 0)
        d = np.sum(np.abs(An - A)) * dw
        A = (1 - x) * A + x * An
        if d < tol: break
    return dict(w=w, A=A, G=G, z=z, f=f, it=it, diff=d, T=T, mu=mu, J=J, t=t)


def charge(s):
    w = s["w"]; return np.sum(s["A"] * s["f"]) * (w[1] - w[0]) - 0.5


def solve_Q(T, Q, mu0, J=1.0, t=0.0, A0=None, dmu=0.01, tolQ=2e-6, **kw):
    """Secant iteration on mu for fixed charge Q = <n> - 1/2."""
    s0 = solve(T, mu0, J, t, A0=A0, **kw); q0 = charge(s0) - Q
    mu1 = mu0 - q0 / 1.0 if abs(q0) > 1e-4 else mu0 + dmu           # compressibility ~ 1/J as first guess
    for _ in range(12):
        s1 = solve(T, mu1, J, t, A0=s0["A"], **kw); q1 = charge(s1) - Q
        if abs(q1) < tolQ: break
        mu2 = mu1 - q1 * (mu1 - mu0) / (q1 - q0)
        mu0, q0, s0 = mu1, q1, s1; mu1 = mu2
    return s1


# ---------------------------------------------------------------- Luttinger relation and conformal forms
def E_of_Q(Q, D=0.25):
    """Spectral asymmetry from the charge: Q = -theta/pi - (1/2-D) sin(2 theta)/sin(2 pi D), e^{2 pi E} = sin(pi D+theta)/sin(pi D-theta)."""
    from scipy.optimize import brentq
    th = brentq(lambda th: -th / np.pi - (0.5 - D) * np.sin(2 * th) / np.sin(2 * np.pi * D) - Q, -np.pi * D + 1e-12, np.pi * D - 1e-12)
    return np.log(np.sin(np.pi * D + th) / np.sin(np.pi * D - th)) / (2 * np.pi)


# ---------------------------------------------------------------- transport functions of the square lattice
def transport_functions(t, ne=16001, nphi=4000):
    """rho(e), Phi_xx(e), Phi_H(e) on a grid e in [-4t, 4t] (a = 1).
    With u = cos ky = cos(phi) and c = cos kx = -e/2t - cos(phi):
    Phi_xx = (2t/pi^2) int_0^pi dphi sqrt(1-c^2),  Phi_H = (4t^2/pi^2) int_0^pi dphi cos(phi) sqrt(1-c^2)."""
    e = np.linspace(-4 * t, 4 * t, ne)
    phi = (np.arange(nphi) + 0.5) * np.pi / nphi
    pxx = np.empty(ne); pH = np.empty(ne)
    cp = np.cos(phi)
    for i0 in range(0, ne, 2000):
        c = -e[i0:i0 + 2000, None] / (2 * t) - cp[None, :]
        s = np.sqrt(np.clip(1 - c * c, 0, None))
        pxx[i0:i0 + 2000] = 2 * t / np.pi**2 * s.sum(1) * np.pi / nphi
        pH[i0:i0 + 2000] = 4 * t**2 / np.pi**2 * (s * cp[None, :]).sum(1) * np.pi / nphi
    return e, pxx, pH


_GL = {}
def band_integral(z, e, Phi, n, t, ngl=400):
    """int de Phi(e) A(e,w)^n with A = (Gam/pi)/((e-e0)^2+Gam^2), e0 = Re z, Gam = Im z, for an array z.
    Substitution e = e0 + Gam tan(phi) and Gauss-Legendre nodes on the image of the band."""
    if ngl not in _GL: _GL[ngl] = np.polynomial.legendre.leggauss(ngl)
    xg, wg = _GL[ngl]
    e0 = z.real[:, None]; Gam = z.imag[:, None]
    p1 = np.arctan((-4 * t - e0) / Gam); p2 = np.arctan((4 * t - e0) / Gam)
    ph = 0.5 * (p1 + p2) + 0.5 * (p2 - p1) * xg[None, :]
    val = np.interp(e0 + Gam * np.tan(ph), e, Phi, left=0, right=0) * np.cos(ph) ** (2 * n - 2)
    return (0.5 * (p2 - p1) * (val * wg[None, :]).sum(1, keepdims=True) / (np.pi**n * Gam ** (n - 1)))[:, 0]


def thermal_window(s, cut=45.0):
    w = s["w"]; T = s["T"]
    m = np.abs(w) < cut * T
    mf = 1 / (4 * T * np.cosh(w[m] / (2 * T)) ** 2) * (w[1] - w[0])
    return m, mf


def weak_field(s, tf):
    """sigma_xx and sigma_xy/theta (units N e^2/hbar, a = 1, theta = e B a^2/hbar) from the band formulas
    sigma_xx = pi int(-f') int de Phi_xx A^2,  sigma_xy = (2 pi^2/3) theta int(-f') int de Phi_H A^3,
    together with the moments with one and two powers of w/T."""
    e, pxx, pH = tf; m, mf = thermal_window(s); z = s["z"][m]; x = s["w"][m] / s["T"]
    sx = np.pi * band_integral(z, e, pxx, 2, s["t"]); sh = 2 * np.pi**2 / 3 * band_integral(z, e, pH, 3, s["t"])
    return dict(sxx=np.sum(mf * sx), sxy=np.sum(mf * sh), sxx1=np.sum(mf * sx * x), sxy1=np.sum(mf * sh * x),
                sxx2=np.sum(mf * sx * x * x), sxy2=np.sum(mf * sh * x * x))


def incoherent(s, t):
    """Leading orders of the hopping expansion from local functions (pass a dot solution, s['t']=0):
    sigma_xx = 2 pi t^2 int(-f')A^2,  sigma_xy = -16 pi^2 t^4 sin(theta) int(-f') A^3 Re G,
    delta sigma_xx = -16 pi t^4 (1-cos theta) int(-f') A^2 (Re G)^2.  Returns the three integrals times the prefactors."""
    m, mf = thermal_window(s); A = s["A"][m]; R = s["G"].real[m]; x = s["w"][m] / s["T"]
    out = dict(sxx=2 * np.pi * t**2 * np.sum(mf * A**2), sxy=-16 * np.pi**2 * t**4 * np.sum(mf * A**3 * R),
               dsxx=-16 * np.pi * t**4 * np.sum(mf * A**2 * R**2))
    hw = -16 * np.pi**2 * t**4 * mf * A**3 * R; lw = 2 * np.pi * t**2 * mf * A**2
    out.update(sxy1=np.sum(hw * x), sxy2=np.sum(hw * x * x), sxx1=np.sum(lw * x), sxx2=np.sum(lw * x * x))
    return out


if __name__ == "__main__":
    # check 1: AGM local Green function against a direct k-sum
    t = 0.1; nk = 1200; k = (np.arange(nk) + 0.5) * 2 * np.pi / nk
    ek = -2 * t * (np.cos(k)[:, None] + np.cos(k)[None, :])
    for z in (0.05 + 0.02j, -0.3 + 0.05j, 0.7 + 0.01j, 0.0 + 0.03j):
        print("z =", z, " AGM", gloc_square(np.array([z]), t)[0], " k-sum", np.mean(1 / (z - ek)))
    # check 2: moments of the transport functions
    e, pxx, pH = transport_functions(t); de = e[1] - e[0]
    print("int Phi_xx = %.6f (2t^2 = %.6f);  int Phi_H = %.2e;  int e Phi_H = %.6e (-4t^4 = %.6e)"
          % (pxx.sum() * de, 2 * t**2, pH.sum() * de, (e * pH).sum() * de, -4 * t**4))
    # check 3: single dot at half filling against the Majorana solver and the conformal A(0)
    import realfreq_solver as rf
    T = 0.05; s = solve(T, 0.0); w = s["w"]; dw = w[1] - w[0]
    wm, Am, _, _ = rf.solve(T)
    b = (4 * np.pi) ** -0.25
    from scipy.special import gamma
    print("dot T=0.05: iters %d diff %.1e sum rule %.5f  A(0) = %.5f  Majorana solver %.5f  conformal %.5f"
          % (s["it"], s["diff"], s["A"].sum() * dw, s["A"][len(w) // 2], Am[len(wm) // 2], b / np.pi**1.5 / np.sqrt(2 * np.pi * T) * gamma(0.25) ** 2))
