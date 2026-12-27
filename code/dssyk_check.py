"""Double-scaled SYK checks: Touchard-Riordan moments, q-Hermite density,
and comparison with exact diagonalization at finite N, q.  Saves data_dssyk.npz."""
import numpy as np
from math import comb
import sys


def eta_exact(N, q):
    """E[(-1)^{|I cap I'|}] for two random q-subsets of N."""
    return sum((-1) ** r * comb(q, r) * comb(N - q, q - r) for r in range(q + 1)) / comb(N, q)


def moments_transfer(qq, kmax):
    """m_k = <0|T^{2k}|0> with T|n>=|n+1>+[n]|n-1> (J=1)."""
    n = 2 * kmax + 2
    T = np.zeros((n, n))
    for j in range(n - 1):
        T[j + 1, j] = 1.0
        T[j, j + 1] = (1 - qq ** (j + 1)) / (1 - qq)
    v = np.zeros(n); v[0] = 1
    out = []
    for k in range(1, kmax + 1):
        v = T @ (T @ v); out.append(v[0])
    return np.array(out)


def moments_TR(qq, kmax):
    """Touchard-Riordan formula."""
    out = []
    for k in range(1, kmax + 1):
        s = sum((-1) ** j * qq ** (j * (j + 1) // 2) * (comb(2 * k, k - j) - (comb(2 * k, k - j - 1) if k - j - 1 >= 0 else 0))
                for j in range(k + 1))
        out.append(s / (1 - qq) ** k)
    return np.array(out)


def rho_theta(theta, qq, K=4000):
    """rho(theta) = (q;q)_inf |(e^{2i theta};q)_inf|^2 / (2 pi), normalized on [0,pi]."""
    k = np.arange(K)[:, None]
    qk = qq ** k
    val = np.prod(1 - qk[1:], axis=0) * np.prod(np.abs(1 - qk * np.exp(2j * theta)[None, :]) ** 2, axis=0)
    return val / (2 * np.pi)


def rho_E(E, qq):
    """density in E (units of sqrt(Tr H^2/Tr 1)); E = 2 cos(theta)/sqrt(1-q)."""
    Emax = 2 / np.sqrt(1 - qq)
    th = np.arccos(np.clip(E / Emax, -1, 1))
    return rho_theta(th, qq) / (Emax * np.sin(th) + 1e-300)


if __name__ == "__main__":
    for qq in [0.0, 0.3, 0.7]:
        print("q=", qq, moments_transfer(qq, 6).round(6), moments_TR(qq, 6).round(6))
    th = np.linspace(1e-4, np.pi - 1e-4, 20001)
    for qq in [0.0, 0.3, 0.7, 0.95]:
        r = rho_theta(th, qq)
        E = 2 * np.cos(th) / np.sqrt(1 - qq)
        print("norm", qq, np.trapz(r, th), "m2", np.trapz(r * E**2, th))
    if len(sys.argv) > 1 and sys.argv[1] == "ed":
        from ed_syk import SYKED
        out = {}
        for N, q, R in [(20, 4, 40), (20, 6, 12)]:
            ed = SYKED(N, q); rng = np.random.default_rng(7)
            Es = []
            for r in range(R):
                E = np.concatenate(ed.spectrum(rng))
                Es.append(E / np.sqrt(np.mean(E**2)))
                print(N, q, r, flush=True)
            out[f"E_{N}_{q}"] = np.concatenate(Es)
            out[f"eta_{N}_{q}"] = eta_exact(N, q)
            print("eta", N, q, eta_exact(N, q))
        np.savez("../figures/data_dssyk.npz", **out)
