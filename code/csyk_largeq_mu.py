"""Large-q chemical potential mu(Q,T) = T log((1+2Q)/(1-2Q)) + dF_int/dQ, with beta F_int = int_0^beta E_int(beta') d beta' and
E_int = -(1-4Q^2) (2 pi v/(q^2 beta)) tan(pi v/2), beta calJ_eff = pi v/cos(pi v/2), calJ_eff = (1-4Q^2)^{(q-2)/4}. Compares with csyk_largeq.py."""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
def Eint(b, Q, q):
    Je = (1 - 4 * Q**2)**((q - 2) / 4)
    v = brentq(lambda v: np.pi * v / np.cos(np.pi * v / 2) - b * Je, 1e-14, 1 - 1e-15)
    return -(1 - 4 * Q**2) * 2 * np.pi * v / (q**2 * b) * np.tan(np.pi * v / 2)
def Fint(b, Q, q):
    return quad(lambda x: Eint(x, Q, q), 1e-9, b, limit=200)[0] / b
def mu(b, Q, q, h=1e-4):
    return np.log((1 + 2 * Q) / (1 - 2 * Q)) / b + (Fint(b, Q + h, q) - Fint(b, Q - h, q)) / (2 * h)
if __name__ == "__main__":
    r = np.load("../figures/data_csyk_largeq.npz")["res"]
    for q, b, Q, m, E, El in r:
        if Q > 0: print("q=%d bJ=%g Q=%.1f  mu num %.5f  large-q %.5f  ratio %.4f" % (q, b, Q, m, mu(b, Q, int(q)), m / mu(b, Q, int(q))))
    for q in (4, 8, 16, 32): print("K large q, T=0: q=%d  K calJ = q^2/(4(q+2)) = %.4f" % (q, q * q / (4 * (q + 2))))
