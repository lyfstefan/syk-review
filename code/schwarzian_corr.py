"""Exact Schwarzian two-point function (eq:schcorr), normalized by its conformal short-time limit.
G(tau) = (1/Z) int dmu(k1) dmu(k2) exp(-tau k1^2/2C - (beta-tau) k2^2/2C) prod Gamma(D +- i k1 +- i k2) / (Gamma(2D) (2C)^{2D}),
dmu(k) = 2 k sinh(2 pi k) dk.  Units C = 1."""
import numpy as np
from scipy.special import loggamma


def lg4(D, k1, k2):
    s = 0.0
    for a in (1, -1):
        for b in (1, -1):
            s = s + loggamma(D + 1j * (a * k1 + b * k2)).real
    return s


def G_T0(tau, D=0.25, C=1.0, kmax=400.0, n=80000):
    k = np.linspace(1e-6, kmax, n)
    lmu = np.log(2 * k) + np.where(2 * np.pi * k > 30, 2 * np.pi * k - np.log(2), np.log(np.sinh(2 * np.pi * k)))
    out = []
    for t in np.atleast_1d(tau):
        f = np.exp(lmu - t * k**2 / (2 * C) + 4 * loggamma(D + 1j * k).real - loggamma(2 * D).real) / (2 * C) ** (2 * D)
        out.append(np.trapz(f, k))
    return np.array(out)


def G_beta(tau, beta, D=0.25, C=1.0, kmax=40.0, n=1200):
    k = np.linspace(1e-6, kmax, n)
    lmu = np.log(2 * k) + np.where(2 * np.pi * k > 30, 2 * np.pi * k - np.log(2), np.log(np.sinh(2 * np.pi * k)))
    K1, K2 = np.meshgrid(k, k, indexing="ij")
    L4 = lg4(D, K1, K2) - loggamma(2 * D).real
    Z = np.trapz(np.exp(lmu - beta * k**2 / (2 * C)), k)
    out = []
    for t in np.atleast_1d(tau):
        f = np.exp(lmu[:, None] + lmu[None, :] - t * K1**2 / (2 * C) - (beta - t) * K2**2 / (2 * C) + L4) / (2 * C) ** (2 * D)
        out.append(np.trapz(np.trapz(f, k, axis=1), k) / Z)
    return np.array(out)


if __name__ == "__main__":
    D = 0.25
    taus = np.logspace(-3, 3, 61)
    g0 = G_T0(taus, D) / (2 * np.pi**2 * taus ** (-2 * D))
    print("T=0 ratio at tau/C = 1e-3, 1, 1e3:", g0[[0, 30, 60]])
    print("expected large-tau ratio", 4 * np.pi * np.exp(4 * loggamma(D).real - loggamma(2 * D).real) / 2 ** (2 * D) * np.sqrt(np.pi) / 4 * 2**1.5 * taus[-1] ** (2 * D - 1.5) / (2 * np.pi**2))
    out = {"tau": taus, "R0": g0}
    for beta in [0.3, 3.0, 30.0]:
        x = np.linspace(0.02, 0.5, 25) * beta
        gb = G_beta(x, beta, D) / (2 * np.pi**2 * (np.pi / (beta * np.sin(np.pi * x / beta))) ** (2 * D))
        out[f"x{beta}"] = x / beta; out[f"R{beta}"] = gb
        print(beta, np.round(gb[[0, 12, 24]], 4), flush=True)
    np.savez("../figures/data_schcorr.npz", **out)
