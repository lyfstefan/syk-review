"""Analysis of the fixed-charge exact diagonalization of complex SYK (data_csyk_sectorsA.npz, antisymmetrized H)
against the large-N predictions (data_csyk_largeN_K.npz, Luttinger relation). Prints the tables of Chapter 'Complex SYK at finite N'
and saves the reduced data to ../figures/data_csyk_finiteN.npz for the figure."""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq
from scipy.integrate import quad

D = 0.25
def theta_of_Q(Q):
    f = lambda t: -t / np.pi - (0.5 - D) * np.sin(2 * t) / np.sin(2 * np.pi * D) - Q
    return brentq(f, -np.pi * D + 1e-13, np.pi * D - 1e-13)
def twopiE(Q):
    t = theta_of_Q(Q); return np.log(np.sin(np.pi * D + t) / np.sin(np.pi * D - t))
Spp0 = -2 / np.tan(np.pi * D) / (1 / np.pi + (1 - 2 * D) / np.sin(2 * np.pi * D))

def canon(e, T):
    """canonical log Z, <E>, S per realization; e: (R, D) eigenvalues"""
    b = 1.0 / T; lz = logsumexp(-b * e, axis=1)
    p = np.exp(-b * e - lz[:, None]); Em = (p * e).sum(1)
    return lz, Em, lz + b * Em

if __name__ == "__main__":
    d = np.load("../figures/data_csyk_sectorsA.npz"); L = np.load("../figures/data_csyk_largeN_K.npz")
    out = {}
    # ---- large-N ingredients
    K_T = L["chi"] * (1 + abs(Spp0) * L["chi"] / L["betas"])
    print("S''(0) =", Spp0); print("K estimates from chi(T) (1+K|S''|T):", np.round(K_T, 4))
    K = K_T[-3:].mean(); print("K =", K)
    Q0 = L["Qs"][0]; Qs = L["Qs"] - Q0; mus = L["mus"]
    mu0 = np.array([m + twopiE(q) / 400.0 if q > 1e-9 else 0.0 for m, q in zip(mus, Qs)])
    from scipy.interpolate import CubicSpline
    mu0Q = CubicSpline(Qs, mu0)
    epsQ = lambda Q: quad(lambda x: mu0Q(abs(x)), 0, abs(Q))[0]
    Qg = np.linspace(0, 0.3, 61); out["Qg"] = Qg; out["epsg"] = np.array([epsQ(q) for q in Qg])
    out["E2g"] = np.array([twopiE(q) for q in np.linspace(-0.45, 0.45, 181)]); out["QE"] = np.linspace(-0.45, 0.45, 181)
    out["betas"] = L["betas"]; out["chiN"] = L["chi"]; out["K"] = K; out["Spp0"] = Spp0
    # ---- ground-state energies
    print("\n E0/n at half filling and eps(Q)-eps(0):")
    for n in (10, 12, 14):
        E0 = np.array([d[f"n{n}_N{k}"][:, 0] for k in range(n + 1)]); R = E0.shape[1]
        m = E0.mean(1); se = E0.std(1) / np.sqrt(R); Q = np.arange(n + 1) / n - 0.5
        out[f"Q{n}"] = Q; out[f"dE{n}"] = (m - m[n // 2]) / n
        d2 = n * (E0[2:] + E0[:-2] - 2 * E0[1:-1]).mean(1); out[f"d2_{n}"] = d2
        cen = np.abs(Q[1:-1]) < 0.22
        print(f" n={n}: E0/n(half) = {m[n//2]/n:.5f} +- {se[n//2]/n:.5f};  <n D2E0>(|Q|<0.22) = {d2[cen].mean():.3f}  (1/K = {1/K:.3f})")
        for k in range(n // 2, n + 1):
            if Q[k] <= 0.31: print(f"    Q={Q[k]:.3f}  ED {(m[k]-m[n//2])/n:.5f}   largeN {epsQ(Q[k]):.5f}")
        print("    n*D2E0 per sector:", np.round(d2, 3))
    # ---- entropy differences
    print("\n Delta S between adjacent sectors vs 2 pi E:")
    for T in (0.05, 0.1, 0.2):
        for n in (10, 12, 14):
            S = np.array([canon(d[f"n{n}_N{k}"], T)[2].mean() for k in range(n + 1)])
            dS = np.diff(S); Qm = (np.arange(n) + 0.5) / n - 0.5
            out[f"dS{n}_{T}"] = dS; out[f"Qm{n}"] = Qm
            sel = (Qm > 0) & (Qm < 0.33)
            print(f" T={T} n={n}: " + "  ".join(f"Q={q:.3f}:{s:.3f}/{twopiE(q):.3f}" for q, s in zip(Qm[sel], dS[sel])))
        print(f" T={T} half-filling S/n:", [round(canon(d[f'n{n}_N{n//2}'], T)[2].mean() / n, 4) for n in (10, 12, 14)])
    # ---- grand-canonical charge fluctuations at mu=0
    print("\n chi(T) = <dQ^2>/(n T):")
    Ts = np.array([0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5])
    for n in (10, 12, 14):
        chi = []
        for T in Ts:
            lz = np.array([canon(d[f"n{n}_N{k}"], T)[0] for k in range(n + 1)])   # (n+1, R)
            Nf = np.arange(n + 1)[:, None]
            w = np.exp(lz - logsumexp(lz, axis=0)[None, :])
            mean = (w * Nf).sum(0); var = (w * Nf**2).sum(0) - mean**2
            chi.append(np.mean(var) / (n * T))
        out[f"chi{n}"] = np.array(chi); print(f" n={n}:", np.round(chi, 3))
    out["Ts"] = Ts
    print(" large-N K/(1+K|S''|T):", np.round(K / (1 + K * abs(Spp0) * Ts), 3))
    # ---- level statistics per sector (n = 14)
    print("\n spacing ratio per sector, n=14:")
    rs = []
    for k in range(3, 12):
        e = d[f"n14_N{k}"]; r = []
        for ev in e:
            m = len(ev); s = np.diff(ev[m // 4: 3 * m // 4]); r.append(np.mean(np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])))
        rs.append(np.mean(r)); print(f"  Nf={k} dim={e.shape[1]} r={np.mean(r):.4f}")
    np.savez("../figures/data_csyk_finiteN.npz", **out)
