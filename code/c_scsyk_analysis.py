"""Stage C: analysis of the table g(Delta, T) (c_scsyk_table.py) for the spinful complex SYK model with pair-hopping attraction U.
For each U:  T_n (normal-state instability, g(0,T_n) = 1/U),  T_s (upper limit of the paired solution, max_Delta g = 1/U),
T_c (first-order transition, F_s = F_n from the Maxwell construction  (F_s - F_n)/N = 2 int_0^{Delta_s} D (1/U - g(D,T)) dD ),
Delta(T) on the stable branch, the entropy jump  S_n - S_s = -2 int_0^{Delta_s} D dg/dT dD  at T_c, and the Josephson integral int F^2.
Also the weak-coupling scaling function Phi(y) = sqrt(pi) J [g(Delta,T) - g(0,T)], y = Delta^2/(J T).   Output: figures/data_c_scsyk_results.npz"""
import numpy as np
from scipy.interpolate import RectBivariateSpline, CubicSpline, PchipInterpolator
from scipy.optimize import brentq

d = np.load("../figures/data_c_scsyk_table.npz")
betas, xs, tab = d["betas"], d["xs"], d["tab"]
lb = np.log(betas); nx = len(xs)
ix = np.arange(nx, dtype=float)
gS = RectBivariateSpline(lb, ix, tab[:, :, 1], kx=3, ky=1)         # g as a function of (log beta, index of x); linear in index (exact on nodes)
ejS = RectBivariateSpline(lb, ix, tab[:, :, 3], kx=3, ky=1)
zS = RectBivariateSpline(lb, ix, tab[:, :, 2], kx=3, ky=1)

def curve(beta, n=600):
    """Delta grid and g(Delta) at inverse temperature beta (pchip in log Delta through the table nodes, Delta = 0 included)."""
    T = 1 / beta; sc = np.sqrt(T * (1 + T))
    gn = gS(np.log(beta), ix)[0]
    D = xs * sc
    p = PchipInterpolator(np.concatenate([[-40.0], np.log(D[1:])]), gn)
    Df = np.concatenate([[0.0], np.exp(np.linspace(np.log(D[1]), np.log(D[-1]), n))])
    return Df, p(np.concatenate([[-40.0], np.log(Df[1:])])), p

def chi(beta): return gS(np.log(beta), 0.0)[0, 0]

def Tn(U): return 1 / brentq(lambda b: chi(b) - 1 / U, betas[0], betas[-1], rtol=1e-12)

def gmax(beta):
    D, g, _ = curve(beta); return g.max()

def Ts(U): return 1 / brentq(lambda b: gmax(b) - 1 / U, betas[0], betas[-1], rtol=1e-12)

def branch(beta, U):
    """Stable solution Delta_s (largest root of g = 1/U) and (F_s - F_n)/N; (0, 0) if none."""
    D, g, _ = curve(beta, 3000); h = g - 1 / U
    k = np.where(h > 0)[0]
    if len(k) == 0: return 0.0, 0.0
    k = k[-1]
    if k == len(D) - 1: return np.nan, np.nan
    Ds = D[k] + h[k] * (D[k + 1] - D[k]) / (h[k] - h[k + 1])
    m = D <= D[k]
    Dm = np.concatenate([D[m], [Ds]]); hm = np.concatenate([h[m], [0.0]])
    dF = -2 * np.trapz(Dm * hm, Dm)
    return Ds, dF

def Tc(U, tn, ts):
    if ts <= tn * (1 + 1e-6): return tn
    f = lambda b: branch(b, U)[1]
    return 1 / brentq(f, 1 / ts * (1 + 1e-7), 1 / tn, rtol=1e-12)

if __name__ == "__main__":
    out = {}
    # --- tricritical point: sign of dg/dDelta^2 at Delta -> 0 along the table (first nonzero node), and whether g has an interior maximum
    tri = []
    for i, b in enumerate(betas):
        g = tab[i, :, 1]; tri.append((b, g.max() - g[0], 1 / g[0]))
    tri = np.array(tri)
    k = np.where(tri[:, 1] > 1e-12 * tri[:, 2])[0]
    # refine: smallest beta with an interior maximum
    f = lambda b: gmax(b) - chi(b) - 1e-9
    btri = None
    for i in range(len(betas) - 1):
        if f(betas[i]) <= 0 < f(betas[i + 1]): btri = brentq(f, betas[i], betas[i + 1])
    print("tricritical: beta J =", btri, " T =", None if btri is None else 1 / btri, " U =", None if btri is None else 1 / chi(btri))
    # --- scaling function at the lowest temperatures
    print("scaling function Phi(y) = sqrt(pi)[g(D,T) - g(0,T)], y = D^2/(J T):")
    for i in (-1, -6, -11, -16, -21):
        b = betas[i]; T = 1 / b; D = tab[i, 1:, 0]; y = D**2 / T; Phi = np.sqrt(np.pi) * (tab[i, 1:, 1] - tab[i, 0, 1])
        p = PchipInterpolator(np.log(y), Phi); yy = np.exp(np.linspace(np.log(y[0]), np.log(y[-2]), 20000)); P = p(np.log(yy))
        im = np.argmax(P); sel = (y > 3) & (D < 0.035); cinf = (Phi + np.log(y))[sel] if sel.sum() > 1 else np.array([np.nan, np.nan])
        # Maxwell: int_0^{y_s} (L - Phi) dy = 0 with Phi(y_s) = L on the descending branch
        def mx(L):
            kk = np.where(P > L)[0][-1]; ys = yy[kk]
            return np.trapz(L - P[:kk + 1], yy[:kk + 1]) + (L - 0.0) * yy[0], ys
        Lc = brentq(lambda L: mx(L)[0], 1e-6, P[im] * (1 - 1e-9)); ysc = mx(Lc)[1]
        print(f"  beta J = {b:8.1f}: Phi_max = {P[im]:.4f} at y = {yy[im]:.3f} -> T_s/T_n = {np.exp(P[im]):.4f};  T_c/T_n = {np.exp(Lc):.4f}, y_c = Delta_c^2/(J T_c) = {ysc:.3f}, "
              f"dS = y_c/sqrt(pi) = {ysc/np.sqrt(np.pi):.4f};  Phi + log y for y > 3, Delta < 0.035 J: {np.round(cinf, 4)}")
    out["scal_y"] = tab[-1, 1:, 0] ** 2 * betas[-1]; out["scal_Phi"] = np.sqrt(np.pi) * (tab[-1, 1:, 1] - tab[-1, 0, 1])
    out["scal_y2"] = tab[-11, 1:, 0] ** 2 * betas[-11]; out["scal_Phi2"] = np.sqrt(np.pi) * (tab[-11, 1:, 1] - tab[-11, 0, 1])
    # --- per-U results
    Us = np.array([0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0])
    rows = []; curves = {}
    for U in Us:
        tn = Tn(U); ts = Ts(U); tc = Tc(U, tn, ts)
        Dc = branch(1 / tc, U)[0] if ts > tn * (1 + 1e-6) else 0.0
        # entropy jump at T_c: d(F_s - F_n)/dT by a centered difference of the Maxwell integral
        e = 1e-3
        dS = (branch(1 / (tc * (1 + e)), U)[1] - branch(1 / (tc * (1 - e)), U)[1]) / (2 * e * tc) if Dc > 0 else 0.0
        Tl = max(0.12 * tn, 1.0 / betas[-1] * 1.001)
        D0 = branch(1 / Tl, U)[0]
        # Josephson integral and Z at the lowest temperature on the stable branch
        sc = np.sqrt(Tl * (1 + Tl)); xi = np.interp(D0 / sc, xs, ix)
        ej0 = ejS(np.log(1 / Tl), xi)[0, 0]; z0 = zS(np.log(1 / Tl), xi)[0, 0]
        rows.append((U, tn, ts, tc, D0, Dc, dS, ej0, z0, Tl))
        Tg = np.concatenate([np.linspace(Tl, 0.9 * tc, 30), np.linspace(0.9 * tc, ts * (1 - 1e-4), 60)])
        Dg = np.array([branch(1 / t, U)[0] for t in Tg]); Eg = np.array([ejS(np.log(1 / t), np.interp(D / np.sqrt(t * (1 + t)), xs, ix))[0, 0] for t, D in zip(Tg, Dg)])
        curves[f"T_{U}"] = Tg; curves[f"D_{U}"] = Dg; curves[f"EJ_{U}"] = Eg
        print(f"U={U:5.2f}: T_n={tn:.5e} T_s/T_n={ts/tn:.4f} T_c/T_n={tc/tn:.4f} Delta(0)={D0:.5f} Delta_c={Dc:.5f} 2Delta(0)/T_c={2*D0/tc:.3f} Delta0^2/(J T_n)={D0**2/tn:.3f} "
              f"dS={dS:.4f} [Delta_c^2/(sqrt(pi) J T_c)={Dc**2/(np.sqrt(np.pi)*tc):.4f}] intF2(0)={ej0:.4f} Z={z0:.3f} (T_low={Tl/tn:.2f} T_n)")
    out["rows"] = np.array(rows); out["Us"] = Us; out["btri"] = btri if btri else np.nan
    # phase diagram lines on a fine U grid
    Uf = np.exp(np.linspace(np.log(0.25), np.log(12.0), 60)); pd = []
    for U in Uf:
        tn = Tn(U); ts = Ts(U); pd.append((U, tn, ts, Tc(U, tn, ts)))
    out["pd"] = np.array(pd)
    np.savez("../figures/data_c_scsyk_results.npz", **out, **curves)
