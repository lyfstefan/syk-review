"""c_ysyksc_logmodel.py -- analytic (continuum log-model) estimates for T_c in the dirty regime, compared with the
numerical T_c of c_ysyksc_tc.py.

Low-frequency kernels (Gam > 0, v_F M << Gam), in the normalization Phi = pi T sum V Phi/|wt| of the gamma-model chapter:
  pairing  V_P(W) = lam_g log(Gam^2/(vF^2 c_d W)) + eta' lam_gp log(Lam^2/(c_d W)) = lam_P log(W_c/W) - mu,
  normal   V_N(W) = lam_N log(W_c/W) + c_N,
  lam_g = g^2/(2 pi^2 Gam), lam_gp = N0 g'^2/(4 pi), lam_P = lam_g + eta' lam_gp, lam_N = lam_g + lam_gp,
  W_c = min(Gam, Gam^2/(vF^2 c_d)), c_d = pi N0^2 g'^2 + g^2 N0/Gam, mu and c_N the constant parts at W = W_c.
Continuum gap equation with x = log(W_c/w): Phi(x) = int_0^L dx' [lam_P min(x,x') - mu] Phi(x')/z(x'), z = z0 + lam_N x,
z0 = 1 + lam_N + c_N  =>  Phi'' = -lam_P Phi/z, Phi(0) = -(mu/lam_P) Phi'(0), Phi'(L) = 0.
Solution Phi = c1 X J1(X) + c2 X Y1(X), X = 2 sqrt(lam_P z)/lam_N; L = lam_N X_L^2/(4 lam_P) - z0/lam_N with X_L the first
root of c1 J0 + c2 Y0.  Prediction: log(W_c/T_c) = L + const."""
import numpy as np
from scipy.special import j0, j1, y0, y1
from scipy.optimize import brentq


def params(g2, gp2, eta, Gam, N0=1.0, vF=1.0, Lam=10.0):
    """log-model parameters; the log regime ends at W_c = min(Gam, Gam^2/(vF^2 c_d)) (fermion and boson conditions)."""
    lg = g2 / (2 * np.pi ** 2 * Gam)
    lp = N0 * gp2 / (4 * np.pi)
    cd = np.pi * N0 ** 2 * gp2 + g2 * N0 / Gam
    Wc = min(Gam, Gam ** 2 / (vF ** 2 * cd))
    # V_P = lg log(Gam^2/(vF^2 cd W)) + eta lp log(Lam^2/(cd W)) = lamP log(Wc/W) - mu
    cg = np.log(Gam ** 2 / (vF ** 2 * cd * Wc))
    cp = np.log(Lam ** 2 / (cd * Wc))
    return dict(lamP=lg + eta * lp, lamN=lg + lp, Wc=Wc, mu=-(lg * cg + eta * lp * cp), cN=lg * cg + lp * cp)


def L_bessel(lamP, lamN, mu, z0):
    if lamP <= 0:
        return np.inf
    X0 = 2 * np.sqrt(lamP * z0) / lamN
    A = X0 * j1(X0) + 2 * mu / lamN * j0(X0)
    B = X0 * y1(X0) + 2 * mu / lamN * y0(X0)
    c1, c2 = B, -A                               # c1 A + c2 B = 0
    f = lambda X: c1 * j0(X) + c2 * y0(X)
    # first root of f above X0
    xs = np.linspace(X0 * 1.0000001, X0 + 50.0, 20001)
    fs = f(xs)
    k = np.where(np.sign(fs[1:]) != np.sign(fs[:-1]))[0][0]
    XL = brentq(f, xs[k], xs[k + 1])
    return lamN * XL ** 2 / (4 * lamP) - z0 / lamN


def predict(g2, gp2, eta, Gam):
    p = params(g2, gp2, eta, Gam)
    z0 = 1 + p["lamN"] + p["cN"]
    return p, L_bessel(p["lamP"], p["lamN"], p["mu"], z0)


if __name__ == "__main__":
    # limit checks of the Bessel solution
    lam = 1e-3
    print("check lam_N -> 0, mu = 0, z0 = 1:  L sqrt(lam) =", L_bessel(lam, 1e-7, 0.0, 1.0) * np.sqrt(lam), "  (pi/2 = 1.5708)")
    for lP in [1e-4, 1e-5, 1e-6]:
        print(f"check lam_P -> 0 (lam_N = 0.1, mu = 0): L lam_P/lam_N = {L_bessel(lP, 0.1, 0.0, 1.0) * lP / 0.1:.4f}  (j0^2/4 = 1.4458)")
    d = np.load("../figures/data_c_ysyksc_tc.npz")
    dat, kind = d["data"], d["kind"]
    print("\nGamma scan, g' = 0:   Gam  T_c  lam_g  W_c  log(W_c/T_c)  L_bessel  difference")
    rows = []
    for row, k in zip(dat, kind):
        if k == "gam":
            eta, gp2, Gam, Tc, T1 = row
            p, L = predict(1.0, gp2, eta, Gam)
            print(f"   {Gam:5.2f}  {Tc:.4e}  {p['lamP']:.4f}  {p['Wc']:.3e}  {np.log(p['Wc'] / Tc):8.3f}  {L:8.3f}  {np.log(p['Wc'] / Tc) - L:7.3f}")
            rows.append((Gam, Tc, p["lamP"]))
    rows = np.array(rows)
    big = rows[rows[:, 0] >= 2]
    if len(big) >= 2:
        s = -np.diff(np.log(big[:, 1])) / np.diff(big[:, 2] ** -0.5)
        print("   local slope dlog(1/T_c)/d lam_g^(-1/2) for Gam >= 2:", s, " (asymptotic pi/2 = 1.5708, before the W_c factor)")
        s2 = -np.diff(np.log(big[:, 1] / (big[:, 0] ** 3))) / np.diff(big[:, 2] ** -0.5)
        print("   same for T_c/W_c:", s2)
    print("\nDirty Gam = 1, eta' = -1:   g'^2  T_c  lam_P  lam_N  mu  log(W_c/T_c)  L_bessel  difference")
    for row, k in zip(dat, kind):
        if k == "dirty":
            eta, gp2, Gam, Tc, T1 = row
            p, L = predict(1.0, gp2, eta, Gam)
            print(f"   eta'={eta:+.0f} {gp2:5.2f}  {Tc:.4e}  {p['lamP']:.5f}  {p['lamN']:.4f}  {p['mu']:.4f}  {np.log(p['Wc'] / Tc):8.3f}  {L:8.3f}  {np.log(p['Wc'] / Tc) - L:7.3f}")
    print("   critical g'^2 (lam_P = 0) for eta' = -1, Gam = 1:", 2 / np.pi)
