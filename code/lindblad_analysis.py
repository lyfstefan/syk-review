"""Analysis for the Lindbladian SYK chapter: large-N decay rate of psi from the damped Volterra equation, Liouvillian gaps from ED.
Reads ../figures/data_lindblad.npz, writes ../figures/data_lindblad_an.npz."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from scipy.optimize import brentq
from scipy.signal import argrelextrema

def volterra(mu, tmax, nt):
    """C'(t) = -mu C - 1/4 int_0^t C(t-s)^3 C(s) ds, C(0) = 1 (trapezoid + predictor-corrector)."""
    t = np.linspace(0, tmax, nt); h = t[1] - t[0]; C = np.zeros(nt); C[0] = 1.0
    w = lambda m: np.r_[0.5, np.ones(m - 1), 0.5] if m > 0 else np.zeros(1)
    for n in range(1, nt):
        def rhs(m, Cm):
            if m == 0: return -mu * Cm
            Cl = C[:m + 1].copy(); Cl[m] = Cm
            return -mu * Cm - 0.25 * h * np.sum(w(m) * Cl[m::-1] ** 3 * Cl)
        f0 = rhs(n - 1, C[n - 1]); Cp = C[n - 1] + h * f0
        for _ in range(3): Cp = C[n - 1] + 0.5 * h * (f0 + rhs(n, Cp))
        C[n] = Cp
    return t, C

def rate(t, C, t1=6.0, t2=22.0):
    """exponential decay rate: real pole if C stays positive, else envelope of |C| through its extrema"""
    sel = (t > t1) & (t < t2) & (np.abs(C) > 1e-13)
    if np.all(C[sel] > 0):
        return -np.polyfit(t[sel], np.log(C[sel]), 1)[0], 0.0
    a = np.abs(C); idx = argrelextrema(a, np.greater)[0]; idx = idx[(t[idx] > t1) & (t[idx] < t2) & (a[idx] > 1e-13)]
    p = -np.polyfit(t[idx], np.log(a[idx]), 1)[0]
    zc = t[np.where(np.diff(np.sign(C)) != 0)[0]]; zc = zc[(zc > t1) & (zc < t2)]
    om = np.pi / np.mean(np.diff(zc)) if len(zc) > 1 else 0.0
    return p, om

if __name__ == "__main__":
    out = {}
    mus = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0])
    G = []; Om = []
    for mu in mus:
        t, C = volterra(mu, 26.0, 1041); g, om = rate(t, C); G.append(g); Om.append(om)
        print(f"mu={mu:.2f}  Gamma={g:.4f}  omega={om:.4f}  mu+1/(8mu)={mu + 1/(8*mu) if mu > 0 else np.inf:.4f}", flush=True)
    out["mus"] = mus; out["Gamma"] = np.array(G); out["Omega"] = np.array(Om)
    d = np.load("../figures/data_lindblad.npz")
    for N in (8, 10, 12):
        ge, go = [], []
        for mu in (0.05, 0.1, 0.25, 0.5, 1.0):
            e0 = d[f"S{N}_{mu}_0"].reshape(-1, 2 ** (N - 1)); e1 = d[f"S{N}_{mu}_1"].reshape(-1, 2 ** (N - 1))
            r0 = np.sort(-e0.real, axis=1); r1 = np.sort(-e1.real, axis=1)
            ge.append(r0[:, 1].mean()); go.append(r1[:, 0].mean())
            print(f"N={N} mu={mu}: even gap {r0[:, 1].mean():.4f} (4mu={4*mu:.2f}), odd gap {r1[:, 0].mean():.4f} +- {r1[:, 0].std()/np.sqrt(len(r1)):.4f}, "
                  f"mean rate {np.mean(-e0.real):.4f} (mu N/2={mu*N/2:.3f}), odd gap/(mu N/2) {r1[:,0].mean()/(mu*N/2):.3f}", flush=True)
        out[f"ge{N}"] = np.array(ge); out[f"go{N}"] = np.array(go)
    out["mug"] = np.array([0.05, 0.1, 0.25, 0.5, 1.0])
    np.savez("../figures/data_lindblad_an.npz", **out)
