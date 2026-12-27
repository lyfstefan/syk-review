"""Thermoelectric transport of the doped incoherent SYK metal (tunneling/Kubo, large N).
Spectral function at finite T and asymmetry E (Delta = 1/q):
    A(x) = c cosh(x/2) |Gamma(Delta + i(x/2pi - E))|^2,  x = omega/T,
checked against G(tau) ~ e^{pi E (1 - 2 tau/beta)} / sin(pi tau/beta)^{2 Delta}.
Transport weight (-f')A^2 ~ |Gamma(Delta + i(x/2pi - E))|^4: <x> = 2 pi E, var(x) = pi^2/8 for Delta=1/4."""
import numpy as np
from scipy.special import loggamma
from scipy.integrate import quad

def absG2(D, y): return np.exp(2 * loggamma(D + 1j * y).real)

D = 0.25
# (1) spectral representation reproduces the tau dependence (beta = 2 pi)
for E in (0.0, 0.1, 0.3):
    vals = []
    for tau in (0.5, 1.5, np.pi, 4.5):
        num = quad(lambda x: np.cosh(x / 2) * absG2(D, x / (2 * np.pi) - E) * np.exp(-x * tau / (2 * np.pi)) / (1 + np.exp(-x)), -200, 200, limit=400)[0]
        ref = np.exp(np.pi * E * (1 - 2 * tau / (2 * np.pi))) / np.sin(tau / 2) ** (2 * D)
        vals.append(num / ref)
    print("E=%.1f  ratio G_spectral/G_conformal at 4 times:" % E, np.round(vals, 8))
# (2) transport moments
for E in (0.0, 0.05, 0.1, 0.2, 0.3):
    w = lambda x: absG2(D, x / (2 * np.pi) - E) ** 2
    L0 = quad(w, -300, 300, limit=500)[0]
    L1 = quad(lambda x: x * w(x), -300, 300, limit=500)[0]
    L2 = quad(lambda x: x * x * w(x), -300, 300, limit=500)[0]
    mean = L1 / L0; var = L2 / L0 - mean ** 2
    print(f"E={E:.2f}  <x>={mean:.6f}  2piE={2*np.pi*E:.6f}   Lorenz={var:.6f}  pi^2/8={np.pi**2/8:.6f}")
