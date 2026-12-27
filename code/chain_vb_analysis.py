"""Butterfly velocity from data_chain_vb.npz (eps = J1^2/(3J^2) = 1/6, i.e. J1^2 = J^2/2).
Lattice factor at imaginary momentum: s(i kappa) = 1 + 2 eps (cosh kappa - 1)  [Gu-Qi-Stanford Eq. (3.21)].
Saddle: v_s = min_kappa lambda(i kappa)/kappa.  Pole (Gu-Kitaev): lambda(i kappa_1) = 2 pi T, v_1 = 2 pi T/kappa_1."""
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq, minimize_scalar
eps = 1 / 6; aK = 2.852
D = 2 * np.pi / np.sqrt(2) / aK * eps
d = np.load("../figures/data_chain_vb.npz")
s_of = lambda kap: 1 + 2 * eps * (np.cosh(kap) - 1)
if __name__ == "__main__":
    rows = []
    for T in d["Ts"]:
        l, k = d[f"lam_{T}"], d[f"k_{T}"]
        f = interp1d(np.log(k), l, kind="cubic")              # lambda as a function of log k_R
        lamL = float(f(0.0))
        kmax = np.arccosh(1 + (1 / k.min() - 1) / (2 * eps)) * 0.999
        lam = lambda kap: float(f(-np.log(s_of(kap))))
        r = minimize_scalar(lambda kap: lam(kap) / kap, bounds=(0.05, kmax), method="bounded")
        vs, kst = r.fun, r.x
        k1 = brentq(lambda kap: lam(kap) - 2 * np.pi * T, 1e-6, kmax)
        v1 = 2 * np.pi * T / k1
        kp, vp = np.sqrt(2 * np.pi * T / D), np.sqrt(2 * np.pi * D * T)
        rows.append((T, lamL, vs, kst, k1, v1, kp, vp))
        print(f"T={T}: lamL/2piT={lamL/(2*np.pi*T):.3f} vs={vs:.4f} vs/piT={vs/(np.pi*T):.3f} k*={kst:.3f} | pole k1={k1:.3f} v1={v1:.4f} | GQS kp={kp:.3f} vp={vp:.4f} | vs/v1={vs/v1:.3f}")
    np.save("../figures/data_chain_vb_an.npy", np.array(rows))
