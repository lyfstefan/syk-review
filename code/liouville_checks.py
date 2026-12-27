"""Checks for the Liouville-quantum-mechanics derivation of the exact Schwarzian two-point function.
(1) psi_k(l) = K_{2ik}(4 e^{-l/2}) solves -psi'' + 4 e^{-l} psi = k^2 psi.
(2) int dl e^{-Delta l} psi_k1 psi_k2 = 2^{-2Delta-2} prod Gamma(Delta +- i k1 +- i k2) / Gamma(2 Delta).
"""
import mpmath as mp
mp.mp.dps = 30

def psi(k, l):
    return mp.besselk(2j * k, 4 * mp.e ** (-l / 2)).real

k = mp.mpf('0.7')
for l in (mp.mpf(-1), mp.mpf(0.5), mp.mpf(2)):
    d2 = mp.diff(lambda x: psi(k, x), l, 2)
    print("(1) l=%s  residual of Schroedinger eq: %s" % (l, mp.nstr(-d2 + 4 * mp.e ** (-l) * psi(k, l) - k ** 2 * psi(k, l), 5)))

for Delta, k1, k2 in ((0.25, 0.3, 0.8), (0.4, 1.1, 0.5), (0.75, 0.2, 0.2)):
    Delta, k1, k2 = mp.mpf(Delta), mp.mpf(k1), mp.mpf(k2)
    # integrate in x = 4 e^{-l/2}: dl = -2 dx/x, e^{-Delta l} = (x/4)^{2 Delta}
    f = lambda x: 2 * (x / 4) ** (2 * Delta) * mp.besselk(2j * k1, x).real * mp.besselk(2j * k2, x).real / x
    num = mp.quad(f, [0, 0.01, 0.1, 1, 5, 40])
    g = 1
    for s1 in (1, -1):
        for s2 in (1, -1):
            g *= mp.gamma(Delta + s1 * 1j * k1 + s2 * 1j * k2)
    ana = (2 ** (-2 * Delta - 2) * g / mp.gamma(2 * Delta)).real
    print("(2) Delta=%s k1=%s k2=%s  numeric=%s  analytic=%s" % (Delta, k1, k2, mp.nstr(num, 12), mp.nstr(ana, 12)))
