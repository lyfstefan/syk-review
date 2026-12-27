"""Universal spectroscopic functions of the incoherent SYK metal (Delta = 1/4, half filling), in units T = 1.
A(x) = cosh(x/2) |Gamma(Delta + i x/2pi)|^2 (normalization dropped).
(1) Tunneling: dI/dV(v) ~ Phi(v) = int dx A(x) / (4 cosh^2((x-v)/2)); Phi(0) = pi Gamma(Delta+1/2)^2/(2 Delta).
(2) Optical (inter-dot) conductivity: S(z) = sigma(omega)/sigma_dc with z = omega/T,
    sigma(z) ~ int dx A(x) A(x+z) [f(x) - f(x+z)]/z,  sigma_dc ~ int dx A^2 (-f')."""
import numpy as np
from scipy.special import loggamma, gamma
from scipy.integrate import quad
D = 0.25
A = lambda x: np.cosh(x / 2) * np.exp(2 * loggamma(D + 1j * x / (2 * np.pi)).real)
f = lambda x: 0.5 * (1 - np.tanh(x / 2))
Phi = lambda v: quad(lambda x: A(x) / (4 * np.cosh((x - v) / 2) ** 2), v - 60, v + 60, limit=400)[0]
print("Phi(0) numeric", Phi(0), " closed form", np.pi * gamma(D + 0.5) ** 2 / (2 * D))
for v in (0, 2, 5, 10, 20, 40, 80):
    print(f"  v={v:3d}  Phi(v)/Phi(0)={Phi(v)/Phi(0):.5f}   Phi(v)*v^(1/2)/Phi(0)={Phi(v)*np.sqrt(max(v,1e-9))/Phi(0):.4f}")
# half width of the zero-bias peak
from scipy.optimize import brentq
vh = brentq(lambda v: Phi(v) / Phi(0) - 0.5, 1, 60); print("half-maximum at eV/T =", vh)
sdc = quad(lambda x: A(x) ** 2 / (4 * np.cosh(x / 2) ** 2), -80, 80, limit=400)[0]
def S(z):
    return quad(lambda x: A(x) * A(x + z) * (f(x) - f(x + z)) / z, -z - 60, 60, limit=600)[0] / sdc
for z in (0.5, 1, 2, 5, 10, 20, 50, 100):
    print(f"  z={z:5.1f}  S(z)={S(z):.5f}   z*S(z)={z*S(z):.4f}")
zh = brentq(lambda z: S(z) - 0.5, 0.5, 50); print("optical half width omega/T =", zh)
# T=0 asymptote: z S(z) -> a; a = [B(2D,2D) * (norm)] computed numerically above
