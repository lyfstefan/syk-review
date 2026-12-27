"""Analysis of the normal-state thermodynamics of the 0d Yukawa-SYK model (data from c_ysth_normal.py).

1. Conformal prediction for the residual entropy per fermion,
       s0(r) = log 2 - 2 int_0^{(1-x)/2} pi (1/2-u) tan(pi u) du + (1/2r) int_x^{1/2} pi (1/2-u) cot(pi u) du,
   with x(r) from 2r = (1/x-2)/(1+sec(pi x)); check of the boson term against the direct regularized Matsubara sum.
2. Dimensions h of the operators in the (fermion bilinear, boson bilinear) channel: K_f(h) [1 + K_b(h)] = 1.
3. High-temperature limit, spline derivatives (S = -dF/dT, C = dE/dT), and low-temperature fits S = s0 + gamma T + c T^2.
Output: ../figures/data_c_ysth_lowT.npz and a printed table.
"""
import numpy as np
from scipy.special import gamma, gammaln, digamma
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

co = lambda a: 2j * gamma(1 - a) * np.cos(np.pi * a / 2)      # Fourier coefficient of sgn(tau)|tau|^-a
ce = lambda a: 2 * gamma(1 - a) * np.sin(np.pi * a / 2)       # Fourier coefficient of |tau|^-a


def xof(r):
    return brentq(lambda x: (1 / x - 2) / (1 + 1 / np.cos(np.pi * x)) - 2 * r, 1e-9, 0.5 - 1e-12)


def s_fermion(Delta):          # complex fermion of dimension Delta
    return np.log(2) - 2 * quad(lambda u: np.pi * (0.5 - u) * np.tan(np.pi * u), 0, Delta)[0]


def s_boson(Db):               # real boson of dimension Db
    return quad(lambda u: np.pi * (0.5 - u) / np.tan(np.pi * u), Db, 0.5)[0]


def s_boson_sum(Db, N=200000):
    """Direct check: finite part of (1/2) sum_{|n|<=N} log d_n, d_n = Gamma(|n|+Db)/Gamma(|n|+1-Db), after removing the
    terms that grow with the cutoff nu = N+1/2: (2 Db - 1)(nu log nu - nu)."""
    n = np.arange(1, N + 1)
    tot = 0.5 * (gammaln(Db) - gammaln(1 - Db)) + np.sum(gammaln(n + Db) - gammaln(n + 1 - Db))
    nu = N + 0.5
    return tot - (2 * Db - 1) * (nu * np.log(nu) - nu)


def s0_conf(r):
    x = xof(r)
    return s_fermion((1 - x) / 2) + s_boson(x) / (2 * r)


def Kf(h, x):
    return (-co(1 - x) * co(x + h) / (co(1 + x) * co(h - x))).real


def Kb(h, x):
    return -2 * ce(2 * x) * ce(1 - 2 * x + h) / (ce(2 - 2 * x) * ce(2 * x + h - 1))


def spectrum(r, hmax=4.5):
    x = xof(r); f = lambda h: Kf(h, x) * (1 + Kb(h, x)) - 1
    hs = np.linspace(1.5, hmax, 6001); v = np.array([f(h) for h in hs]); roots = []
    for i in range(len(hs) - 1):
        if np.isfinite(v[i] * v[i + 1]) and v[i] * v[i + 1] < 0 and max(abs(v[i]), abs(v[i + 1])) < 5:
            roots.append(brentq(f, hs[i], hs[i + 1]))
    return np.array(roots)


def load(r):
    d = np.load(f"../figures/data_c_ysth_normal_r{r}.npz")
    k = list(d["keys"]); a = d["rows"]
    return {q: a[:, k.index(q)] for q in k}, d["raw1"], d["raw2"]


def fits(T, S, r):
    """Least-squares fits of the entropy on windows T <= Tmax."""
    out = []
    h1 = spectrum(r); h1 = h1[h1 > 2.001][0]
    for Tmax in (1 / 512, 1 / 256, 1 / 128, 1 / 64):
        m = T <= Tmax * 1.0001
        for name, basis in (("s0+gT", [T[m]**0, T[m]]), ("s0+gT+cT2", [T[m]**0, T[m], T[m]**2]),
                            ("s0+gT+aT^(h1-1)", [T[m]**0, T[m], T[m]**(h1 - 1)])):
            A = np.array(basis).T
            c, *_ = np.linalg.lstsq(A, S[m], rcond=None)
            out.append((Tmax, name, c[0], c[1], np.max(np.abs(A @ c - S[m])), m.sum()))
    # free exponent of the third term: s0 + g T + a T^p on T <= 1/128
    m = T <= 1 / 128 * 1.0001; best = None
    for p in np.arange(1.2, 3.001, 0.01):
        A = np.array([T[m]**0, T[m], T[m]**p]).T
        c, *_ = np.linalg.lstsq(A, S[m], rcond=None); res = np.sqrt(np.mean((A @ c - S[m])**2))
        if best is None or res < best[1]:
            best = (p, res, c[0], c[1])
    return out, h1, best


if __name__ == "__main__":
    # exact checks of the conformal formulas
    print("check: fermion Delta=1/4:", s_fermion(0.25), "(2 x 0.232424);  SUSY SYK: s_M(1/6)+s_B(2/3) =",
          0.5 * s_fermion(1 / 6) + s_boson(2 / 3), " vs (1/4) log 3 =", 0.25 * np.log(3))
    for Db in (0.16, 0.3, 0.45):
        a, b = s_boson_sum(Db, 4000), s_boson_sum(Db, 16000)        # remainder is O(1/N)
        print(f"check: boson Db={Db}: integral {s_boson(Db):.6f}, regularized sum {b + (b - a) / 3:.6f}")
    xx = 0.5 - 1e-7       # r -> 0: the mixed kernel must reduce to the q=4 SYK kernel k_c(h) = -(3/2) tan[pi(h-1/2)/2]/(h-1/2)
    print("check: K_f(1+K_b) at x->1/2 vs k_c(h), h = 1.7, 2.6, 3.77354:",
          [(round(Kf(h, xx) * (1 + Kb(h, xx)), 6), round(-1.5 * np.tan(np.pi * (h - 0.5) / 2) / (h - 0.5), 6)) for h in (1.7, 2.6, 3.77354)])
    save = {}
    print("\n   r      x      Delta    h1     s0_conf  (fermion, boson part)")
    for r in (0.01, 0.04, 0.1, 0.25, 0.5, 1.0, 2.0, 10.0):
        x = xof(r); h = spectrum(r)
        print(f"{r:6.2f} {x:.5f} {(1-x)/2:.5f} {h[h>2.001][0]:.4f}  {s0_conf(r):.5f}  ({s_fermion((1-x)/2):.5f}, {s_boson(x)/(2*r):.5f})   roots {np.round(h,4)}")
    rr = np.geomspace(1e-3, 1e3, 121)
    save["r_curve"] = rr; save["s0_curve"] = np.array([s0_conf(r) for r in rr]); save["x_curve"] = np.array([xof(r) for r in rr])
    for r in (0.04, 0.1, 0.25, 0.5, 1.0, 2.0):
        try:
            d, raw1, raw2 = load(r)
        except FileNotFoundError:
            print(f"r={r}: no data"); continue
        b, T, F, E, S = d["beta"], 1 / d["beta"], d["F"], d["E"], d["S"]
        lb = np.log(b)
        S_num = b * CubicSpline(lb, F)(lb, 1)          # -dF/dT = beta dF/dln(beta)
        C = -b * CubicSpline(lb, E)(lb, 1)             # dE/dT
        C2 = -CubicSpline(lb, S)(lb, 1)                # T dS/dT
        Sfree = np.log(2) + (b / 2 / np.tanh(b / 2) - b / 2 - np.log1p(-np.exp(-b))) / (2 * r)
        Efree = 0.5 / np.tanh(b / 2) / (2 * r)
        print(f"\nr = {r}: {len(b)} temperatures, T from {T[0]:.3g} to 1/{b[-1]:.0f};  x = {xof(r):.4f}, s0_conf = {s0_conf(r):.5f}")
        for i in (0, 16, 32, 48):
            print(f"   high T: T={T[i]:6.2f}  S={S[i]:.6f}  S_free={Sfree[i]:.6f}  diff={S[i]-Sfree[i]:+.2e};  E-E_free={E[i]-Efree[i]:+.5f} (-1/8 expected)")
        inner = slice(4, -4)
        print(f"   max |S - (-dF/dT)_spline| (interior) = {np.max(np.abs(S - S_num)[inner]):.1e};  max |C - T dS/dT| = {np.max(np.abs(C - C2)[inner]):.1e}")
        print(f"   max |E - E_eom| = {np.max(np.abs(E - d['E_eom'])):.1e};  max |bF - bF_os| = {np.max(np.abs(d['bF'] - d['bF_os'])):.1e}; "
              f" Richardson shift of S at lowest T: {raw2[-1][3] - S[-1]:+.1e}")
        save[f"T_{r}"] = T; save[f"S_{r}"] = S; save[f"C_{r}"] = C; save[f"E_{r}"] = E; save[f"F_{r}"] = F; save[f"Sfree_{r}"] = Sfree
        if T.min() > 1 / 1000:
            print(f"   lowest temperature T = {T.min():.4f}: no low-temperature fit;  S(T_min) = {S[-1]:.5f}"); continue
        ft, h1, best = fits(T, S, r)
        print(f"   free exponent: s0 + g T + a T^p, T<=1/128: p = {best[0]:.2f} (rms {best[1]:.1e}), s0 = {best[2]:.5f}, gamma = {best[3]:.3f};  h1-1 = {h1-1:.3f}, 2h1-2 = {2*h1-2:.3f}")
        for Tmax, name, s0, g, resid, npts in ft:
            print(f"   fit T<=1/{1/Tmax:.0f} ({npts:2d} pts) {name:18s}: s0={s0:.5f} gamma={g:.3f} max resid={resid:.1e}")
        # same from the free energy F = E0 - s0 T - gamma T^2/2 - c T^3/3
        m = T <= 1 / 128 * 1.0001
        A = np.array([T[m]**0, -T[m], -T[m]**2 / 2, -T[m]**3 / 3]).T
        cF, *_ = np.linalg.lstsq(A, F[m], rcond=None)
        print(f"   fit of F (T<=1/128): E0={cF[0]:.7f} s0={cF[1]:.5f} gamma={cF[2]:.3f}")
        s0s = np.array([f[2] for f in ft if f[1] != "s0+gT" and f[0] <= 1 / 128 * 1.01])
        print(f"   s0 = {np.mean(s0s):.5f} +- {np.ptp(s0s)/2:.5f} (spread of 3-parameter fits, T<=1/128, 1/256, 1/512);  conformal {s0_conf(r):.5f};"
              f"  S(T_min) = {S[-1]:.5f}, C/T at T_min = {C[-3]/T[-3]:.3f}")
        save[f"T_{r}"] = T; save[f"S_{r}"] = S; save[f"C_{r}"] = C; save[f"E_{r}"] = E; save[f"F_{r}"] = F; save[f"Sfree_{r}"] = Sfree
        save[f"fit_{r}"] = np.array([[f[0], f[2], f[3], f[4]] for f in ft]); save[f"s0fit_{r}"] = np.array([np.mean(s0s), np.ptp(s0s) / 2, cF[1], cF[0], cF[2], best[0], ft[7][3], S[-1], C[-3] / T[-3]])
        save[f"m2_{r}"] = d["m2"]
    np.savez("../figures/data_c_ysth_lowT.npz", **save)
