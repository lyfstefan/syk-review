"""Checks of the closed-form thermal Lanczos coefficients of large-q SYK,  b_n = alpha sqrt(n(n-1+eta)),
alpha = pi v/beta, eta = 2/q, for the Wightman autocorrelation C_W(t) = sech^eta(alpha t).

(1) exact rational arithmetic: Taylor coefficients of sech^eta(t) -> moments -> Lanczos recursion; b_n^2 = n(n-1+eta) exactly.
(2) spectral side, multiprecision: f_W(w) ~ |Gamma(eta/2 + i w/(2 alpha))|^2 (Eq. lqA divided by 2 cosh(beta w/2));
    moments by mpmath quadrature -> Lanczos recursion.
(3) calibration of the double-precision procedure used for q=4 (Stieltjes recurrence on a uniform frequency grid):
    same grid, analytic f_W at beta calJ = 10 (q=4 value of eta), compared with the closed form.
(4) exact Krylov wavefunction: chain evolution with the closed-form b_n against phi_n(t) and K(t) = eta sinh^2(alpha t).
(5) table of v(beta calJ).
"""
from fractions import Fraction as Fr
from math import factorial
import numpy as np
import mpmath as mp
from scipy.optimize import brentq
from scipy.special import loggamma
from c_krylovT_lib import stieltjes, lanczos_from_moments, chain_evolve


def vofbJ(bJ):
    return brentq(lambda v: np.pi * v / np.cos(np.pi * v / 2) - bJ, 0.0, 1 - 1e-13, xtol=1e-15)


def sech_moments(eta, K):
    """mu_{2k} = (-1)^k d^{2k}/dt^{2k} sech^eta(t) at 0, k = 0..K, exact (eta a Fraction)."""
    n = 2 * K + 1
    u = [Fr(0)] * (n + 1); f = [Fr(0)] * (n + 1); f[0] = Fr(1)
    for k in range(n):
        u[k + 1] = ((1 if k == 0 else 0) - sum(u[i] * u[k - i] for i in range(k + 1))) / (k + 1)     # u' = 1 - u^2
    for k in range(n):
        f[k + 1] = -eta * sum(u[i] * f[k - i] for i in range(k + 1)) / (k + 1)                      # f' = -eta u f
    return [(-1) ** k * f[2 * k] * factorial(2 * k) for k in range(K + 1)]


if __name__ == "__main__":
    print("(1) exact rational check of b_n^2 = n(n-1+eta) from the Taylor series of sech^eta")
    for q in [4, 6, 8, 16]:
        eta = Fr(2, q); nmax = 30
        mu = sech_moments(eta, nmax + 1)
        b2 = lanczos_from_moments(mu, nmax, zero=Fr(0))
        ok = all(b2[n - 1] == n * (n - 1 + eta) for n in range(1, nmax + 1))
        print(f"   q={q}: eta={eta}, first moments {[str(m) for m in mu[:5]]}, b_n^2 == n(n-1+eta) exactly for n=1..{nmax}: {ok}")

    print("(2) multiprecision check on the spectral side: weight |Gamma(Delta + i x)|^2, x = w/(2 alpha); expect b_n^2 = n(n-1+2 Delta)/4")
    mp.mp.dps = 60
    for q in [4, 8]:
        D = mp.mpf(1) / q; nmax = 16
        wfun = lambda x: mp.re(mp.gamma(D + 1j * x) * mp.gamma(D - 1j * x))
        mu = [2 * mp.quad(lambda x: x ** (2 * k) * wfun(x), mp.linspace(0, 120, 61)) for k in range(nmax + 2)]
        b2 = lanczos_from_moments(mu, nmax, zero=mp.mpf(0))
        err = max(abs(b2[n - 1] / (mp.mpf(n) * (n - 1 + 2 * D) / 4) - 1) for n in range(1, nmax + 1))
        # normalization: int |Gamma(D+ix)|^2 dx = 2 pi Gamma(2D) 2^{-2D}
        print(f"   q={q}: mu_0/(2 pi Gamma(2D) 4^-D) - 1 = {mp.nstr(mu[0]/(2*mp.pi*mp.gamma(2*D)*mp.mpf(4)**(-D)) - 1, 3)};"
              f"  max rel deviation of b_n^2 (n<={nmax}) = {mp.nstr(err, 3)}")

    print("(3) calibration of the double-precision Stieltjes procedure on the q=4 frequency grid (analytic large-q f_W, beta calJ = 10)")
    bJ = 10.0; v = vofbJ(bJ); beta = bJ; alpha = np.pi * v / beta; eta = 0.5
    for h, Om in [(0.02, 45.0), (0.04, 45.0), (0.02, 30.0)]:
        w = h * np.arange(-int(Om / h), int(Om / h) + 1)
        lf = 2 * loggamma(eta / 2 + 1j * w / (2 * alpha)).real
        fw = np.exp(lf - lf.max())
        nmax = int(0.42 * Om / alpha)
        b = stieltjes(w, fw, nmax); n = np.arange(1, nmax + 1); ex = alpha * np.sqrt(n * (n - 1 + eta))
        rel = np.abs(b / ex - 1)
        m = np.abs(w) < 0.85 * Om; bt = stieltjes(w[m], fw[m], nmax); bad = np.where(np.abs(bt / b - 1) > 1e-8)[0]
        nok = bad[0] if len(bad) else nmax
        print(f"   h={h}, Om={Om}: v={v:.6f} alpha={alpha:.6f}; max rel error n<=20: {rel[:20].max():.1e}; n<=nok={nok}: {rel[:nok].max():.1e}; n<={nmax}: {rel.max():.1e}")

    print("(4) Krylov chain with b_n = sqrt(n(n-1+eta)) (alpha = 1), eta = 1/2: phi_n(t) and K(t) = eta sinh^2 t")
    eta = 0.5; N = 6000; n = np.arange(1, N); b = np.sqrt(n * (n - 1 + eta))
    ts = np.array([1.0, 2.0, 3.0])
    phi = chain_evolve(b, ts)
    from scipy.special import gammaln
    for i, t in enumerate(ts):
        k = np.arange(N)
        ex = np.exp(0.5 * (gammaln(eta + k) - gammaln(eta) - gammaln(k + 1)) + k * np.log(np.tanh(t)) - eta * np.log(np.cosh(t)))
        K = np.sum(k * phi[i] ** 2)
        print(f"   t={t}: max|phi_n - exact| = {np.max(np.abs(phi[i]-ex)):.1e}, K = {K:.8f}, eta sinh^2 t = {eta*np.sinh(t)**2:.8f}, norm-1 = {np.sum(phi[i]**2)-1:.1e}")

    print("(5) v(beta calJ) and alpha/(pi T) = v, lambda_L = 2 alpha")
    for bJ in [0.5, 1, 2, 5, 10, 20, 50, 100]:
        v = vofbJ(bJ); print(f"   beta calJ={bJ:6.1f}  v={v:.5f}   gamma_A calJ = (beta calJ/2)(1/v-1) = {bJ/2*(1/v-1):.5f}")
