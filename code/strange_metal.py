"""Spatially random Yukawa model (2d, Patel-Guo-Esterlis-Sachdev) at its critical point: thermal boson mass, fermion decay rate
and dc resistivity, with only the random coupling g' (no uniform g) plus potential disorder.

Units: fermion DOS per flavor N0 = 1, boson velocity 1, momentum cutoff Lambda.
  Landau damping from g':   Pi(i W) = c |W|,  c = pi N0^2 g'^2
  boson:                    D(q, i W) = 1/(W^2 + q^2 + m^2(T) + c|W|),  phi^4 coupling u (large-N Hartree) gives
                            m^2(T) = (u/4 pi) [ T sum_n L(M_n^2) - int dW/2pi L(M0^2(W)) ],  L(M^2) = log((Lambda^2+M^2)/M^2),
                            M_n^2 = W_n^2 + c|W_n| + m^2, M0^2 = W^2 + c|W|   (critical point: m^2(T=0) = 0)
  local boson spectral fn:  B(W) = [atan((Lambda^2+m^2-W^2)/(cW)) - atan((m^2-W^2)/(cW))]/(4 pi^2)
  fermion decay rate:       Gamma(w) = -2 Im Sigma_R = 2 pi g'^2 N0 int dW B(W)[n_B(W) + f(W - w)]
  dc conductivity (no vertex corrections for local scattering):  sigma ~ int dw (-f') / (Gamma(w) + Gamma_v),  rho ~ 1/sigma."""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

def m2_of_T(T, u, c, Lam, nmax=200000):
    n = np.arange(1, nmax + 1); Wn = 2 * np.pi * T * n
    def rhs(m2):
        L = lambda M2: np.log((Lam**2 + M2) / M2)
        s = T * (L(m2) + 2 * np.sum(L(Wn**2 + c * Wn + m2)))
        # T=0 integral, same functions: int_{-inf}^{inf} dW/2pi L(W^2 + c|W|) (Euler-Maclaurin tail of the sum handled by matching nmax)
        Wmax = 2 * np.pi * T * (nmax + 0.5)
        I0 = 2 * quad(lambda W: L(W**2 + c * W) / (2 * np.pi), 0, Wmax, limit=400, points=[c, 1, Lam])[0]
        return u / (4 * np.pi) * (s - I0) - m2
    return brentq(rhs, 1e-14, 10.0)

def B(W, m2, c, Lam):
    W = np.asarray(W, float)
    return (np.arctan((Lam**2 + m2 - W**2) / (c * W)) - np.arctan((m2 - W**2) / (c * W))) / (4 * np.pi**2)   # odd in W (W != 0)

def Gamma(w, T, m2, c, Lam, gp2=1.0):
    """vectorized in w: trapezoid on a symmetric grid that resolves m^2/c, T and the cutoff"""
    pos = np.unique(np.concatenate([np.geomspace(1e-9, 4 * Lam**2, 6000), np.linspace(1e-9, 40 * T, 4000)]))
    W = np.concatenate([-pos[::-1], pos])
    Bw = B(W, m2, c, Lam); nb = 0.5 / np.tanh(W / (2 * T)) - 0.5
    w = np.atleast_1d(w)
    f = 0.5 * (1 - np.tanh((W[None, :] - w[:, None]) / (2 * T)))
    return 2 * np.pi * gp2 * np.trapz(Bw[None, :] * (nb[None, :] + f), W, axis=1)

def resistivity(T, m2, c, Lam, Gv=0.0):
    xs = np.linspace(-14, 14, 281) * T
    G = Gamma(xs, T, m2, c, Lam)
    wgt = 1 / (4 * T * np.cosh(xs / (2 * T))**2)
    return 1 / np.trapz(wgt / (G + Gv), xs), G[len(xs) // 2]

if __name__ == "__main__":
    c, Lam = np.pi, 10.0
    out = []
    for u in (0.3, 1.0, 3.0):
        for T in (0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128):
            m2 = m2_of_T(T, u, c, Lam)
            rho, G0 = resistivity(T, m2, c, Lam)
            out.append((u, T, m2, G0, rho)); print(f"u={u} T={T}: m2={m2:.4e} (uT/4pi log={u*T/(4*np.pi)*np.log(Lam**2/m2):.4e})  Gamma(0)/T={G0/T:.4f}  rho/T={rho/T:.4f}", flush=True)
    np.save("../figures/data_strange_metal.npy", np.array(out))
