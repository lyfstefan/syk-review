"""Zero-temperature scaling solution of the large-M random t-J model (fermionic spinons, bosonic holons).

Hopping-dominated critical metal (Delta_f > 1/4, Delta_f + Delta_b = 1/2).  Unknowns (Delta_b, theta_f, theta_b):
   theta_f/pi + (1/2 - Delta_f) sin(2 theta_f)/sin(2 pi Delta_f) = k p              (spinon Luttinger relation)
   theta_b/pi + (1/2 - Delta_b) sin(2 theta_b)/sin(2 pi Delta_b) = 1/2 + p          (holon Luttinger relation)
   k Delta_f [cos(2 pi Delta_b) - cos(2 theta_b)] = Delta_b [cos(2 theta_f) + cos(2 pi Delta_b)]   (ratio of Dyson eqs)
Asymmetries: exp(2 pi E_f) = sin(pi Delta_f + theta_f)/sin(pi Delta_f - theta_f),
             exp(2 pi E_b) = sin(theta_b + pi Delta_b)/sin(theta_b - pi Delta_b).
Amplitude product: t^2 C_f^2 C_b^2 * 2 [cosh(2 pi E_b) - cos(2 pi Delta_b)] = (1 - 2 Delta_b) sin(2 pi Delta_b)/pi.
"""
import numpy as np
from scipy.optimize import fsolve, minimize_scalar


def eqs(x, p, k):
    Db, tf, tb = x
    Df = 0.5 - Db
    s, c = np.sin(2 * np.pi * Db), np.cos(2 * np.pi * Db)
    return [tf / np.pi + Db * np.sin(2 * tf) / s - k * p,
            tb / np.pi + Df * np.sin(2 * tb) / s - 0.5 - p,
            k * Df * (c - np.cos(2 * tb)) - Db * (np.cos(2 * tf) + c)]


def solve(p, k=0.5, x0=None):
    """Returns dict with Delta_b, Delta_f, theta_f, theta_b, E_f, E_b, tCC = t C_f C_b; continuation from p -> 0."""
    x = np.array([k / (2 * (1 + k)), 0.0, np.pi / 2 - 1e-4]) if x0 is None else np.array(x0)
    if x0 is None:
        for pp in np.linspace(1e-3, p, max(2, int(p / 0.01) + 1)):
            x = fsolve(eqs, x, args=(pp, k), xtol=1e-13)
    x, info, ier, msg = fsolve(eqs, x, args=(p, k), xtol=1e-13, full_output=True)
    Db, tf, tb = x; Df = 0.5 - Db
    Ef = np.log(np.sin(np.pi * Df + tf) / np.sin(np.pi * Df - tf)) / (2 * np.pi)
    Eb = np.log(np.sin(tb + np.pi * Db) / np.sin(tb - np.pi * Db)) / (2 * np.pi)
    tCC = np.sqrt(2 * Df * np.sin(2 * np.pi * Db) / (2 * np.pi * (np.cosh(2 * np.pi * Eb) - np.cos(2 * np.pi * Db))))
    return dict(p=p, Db=Db, Df=Df, thf=tf, thb=tb, Ef=Ef, Eb=Eb, tCC=tCC, res=np.max(np.abs(info["fvec"])), x=x)


def nb_quarter(th):
    """Holon density allowed by the Luttinger relation at Delta_b = 1/4."""
    return th / np.pi - 0.5 + 0.25 * np.sin(2 * th)


if __name__ == "__main__":
    k = 0.5
    print("p -> 0 limit: Delta_b = k/(2(1+k)) =", k / (2 * (1 + k)))
    rows = []
    print("   p     Delta_b  Delta_f  theta_f  theta_b    E_f      E_b     E_c=E_f-E_b  t C_f C_b  residual")
    for p in [0.001, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]:
        r = solve(p, k)
        print(f" {p:5.3f}  {r['Db']:.5f}  {r['Df']:.5f}  {r['thf']:.5f}  {r['thb']:.5f}  {r['Ef']:.5f}  {r['Eb']:.5f}   {r['Ef']-r['Eb']:.5f}"
              f"    {r['tCC']:.5f}   {r['res']:.1e}")
    pg = np.linspace(0.002, 0.995, 400); x = None; out = []
    for p in pg:
        r = solve(p, k, x0=x); x = r["x"]
        out.append([p, r["Db"], r["Df"], r["thf"], r["thb"], r["Ef"], r["Eb"], r["tCC"]])
    np.savez("../figures/data_c_tj_exponents.npz", tab=np.array(out), k=k)
    # exchange-dominated solution Delta_f = Delta_b = 1/4: maximal doping
    r = minimize_scalar(lambda th: -nb_quarter(th), bounds=(np.pi / 4, np.pi / 2), method="bounded")
    print(f"Delta=1/4 solution: maximal holon density {-r.fun:.6f} at theta_b = {r.x:.5f}  (cos 2theta = {np.cos(2*r.x):.5f}, -2/pi = {-2/np.pi:.5f})")
    # check of the anomalous Luttinger term by direct numerical integration (fermion, Delta = 1/4, E = 0.1):
    # I2 = (1/2pi) int_0^X dx x^{a-1} { g+ [s+ E(x) + s- E(-x)] + g- [s+ E(-x) + s- E(x)] },  E(x) = int_0^1 r^{a-1} e^{i x r} dr
    from scipy.special import gamma, hyp1f1
    a, Ea = 0.5, 0.1
    bp, bm = np.exp(np.pi * Ea), np.exp(-np.pi * Ea)
    phi = np.pi / 2 * (1 - a)
    gp = -gamma(1 - a) * (bp * np.exp(1j * phi) - bm * np.exp(-1j * phi)); gm = np.conj(gp)
    kap = (1 - a) * np.sin(np.pi * a) / np.pi / (bp**2 + bm**2 + 2 * bp * bm * np.cos(np.pi * a))
    sp, sm = kap * bp, kap * bm
    E = lambda x: hyp1f1(a, a + 1, 1j * x) / a
    vals = []
    for X in (200.0, 400.0, 800.0):
        xs = np.linspace(0, X, 400001)[1:]
        f = xs**(a - 1) * (gp * (sp * E(xs) + sm * E(-xs)) + gm * (sp * E(-xs) + sm * E(xs)))
        # the integrand ~ x^{a-1} near 0: integrate the first cell analytically
        I = np.trapz(f, xs) + f[0] * xs[0] / a
        vals.append(I.real / (2 * np.pi))
    exact = -(0.5 - a / 2) * np.sinh(2 * np.pi * Ea) / (np.cosh(2 * np.pi * Ea) + np.cos(np.pi * a))
    print("anomalous term I2 by direct integration (X=200,400,800):", np.round(vals, 5), " formula:", round(exact, 5))
