"""Matter two-point function of double-scaled SYK from the truncated chord Hilbert space:
G(tau) = <0| e^{-(beta-tau) H} qt^{n} e^{-tau H} |0> / <0| e^{-beta H} |0>,  H = JJ T, T_{n,n+1} = sqrt([n+1]_q), qt = q^Delta.
For lambda -> 0 at fixed beta*calJ it should reduce to the large-q result [cos(pi v/2)/cos(pi v (1/2 - tau/beta))]^{2 Delta}."""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from largeq_check import v_of


def g_ds(lam, bcJ, Delta, xs, nmax=3000):
    q = np.exp(-lam); n = np.arange(nmax)
    off = np.sqrt((1 - q ** (n[1:])) / (1 - q))
    e, V = eigh_tridiagonal(np.zeros(nmax), off)
    JJ = 1 / np.sqrt(lam)                       # calJ = 1
    beta = bcJ
    v0 = V[0, :]                                # <0|eigenvectors>
    Dn = q ** (Delta * n)
    emin = e.min() * JJ
    def prop(t):                                # e^{-t H}|0> in chord basis
        return V @ (np.exp(-t * (e * JJ - emin)) * v0)
    Z = np.sum(np.exp(-beta * (e * JJ - emin)) * v0**2)
    out = []
    for x in xs:
        a = prop((1 - x) * beta); b = prop(x * beta)
        out.append(np.sum(a * Dn * b) / Z)
    return np.array(out)


if __name__ == "__main__":
    Delta = 0.25; xs = np.array([0.1, 0.25, 0.5])
    for bcJ in [2.0, 10.0]:
        v = v_of(bcJ)
        lq = (np.cos(np.pi * v / 2) / np.cos(np.pi * v * (0.5 - xs))) ** (2 * Delta)
        print("beta calJ", bcJ, "large q:", np.round(lq, 4))
        for lam in [0.4, 0.2, 0.1, 0.05, 0.025]:
            print("   lambda", lam, np.round(g_ds(lam, bcJ, Delta, xs), 4), flush=True)
