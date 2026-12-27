"""Numbers quoted in the magnetotransport chapter that are derived from the saved data (exponents, Kohler ratios)."""
import numpy as np
F = "../figures/"
r = np.load(F + "data_c_magneto_lattice_Q20.npz")["rows"]; T = r[:, 0]; rho = 1 / r[:, 2]; cot = r[:, 2] / r[:, 3]
ex = lambda y, i, j: np.log(y[i] / y[j]) / np.log(T[i] / T[j])
print("exponents between T=0.002 and 0.004: rho %.3f, cot %.3f;  between T=0.2 and 0.3: rho %.3f, cot %.3f" % (ex(rho, -1, -3), ex(cot, -1, -3), ex(rho, 0, 1), ex(cot, 0, 1)))
print("full vs leading hopping expansion: T, sxx ratio, sxy ratio, R_H full, R_H expansion")
for x in r[:4]: print("   %.2f  %.4f  %.4f  %.4f  %.4f" % (x[0], x[2] / x[4], x[3] / x[5], x[3] / x[2]**2, x[5] / x[4]**2))
mr = np.load(F + "data_c_magneto_mr.npz")["rows"]; ko = np.load(F + "data_c_magneto_kohler.npz")["rows"]
print("Kohler ratio (drho/rho)/(phi sigma_xx(0))^2 at phi = 2pi/128, and drho/rho / [(1-cos phi) E_c/T]:")
for Tv in (0.2, 0.1, 0.05, 0.025, 0.017, 0.012):
    d = mr[np.isclose(mr[:, 0], Tv) & np.isclose(mr[:, 1], 2 * np.pi / 128)][0]
    print("   T=%.3f: %.2f   %.3f   tan(theta_H)=%.4f   order-t^4 formula/exact = %.3f" % (Tv, d[5] / (d[1] * d[2])**2, d[5] / ((1 - np.cos(d[1])) * 0.01 / Tv), d[4] / d[3], -d[9] * (1 - np.cos(d[1])) / d[7] / d[5]))
x0 = 0.266
print("drho/rho interpolated to phi*sigma_xx(0) = %.3f:" % x0)
allr = np.vstack([mr[:, :6], ko[:, :6]])
for Tv in (0.012, 0.008, 0.0055, 0.004):
    d = allr[np.isclose(allr[:, 0], Tv)]; xs = d[:, 1] * d[:, 2]; o = np.argsort(xs)
    xs = xs[o]; ys = d[o, 5]; xs, iu = np.unique(np.round(xs, 6), return_index=True); ys = ys[iu]
    print("   T=%.4f: %.4f   (largest drho/rho computed: %.3f at phi*sigma=%.2f)" % (Tv, np.interp(x0, xs, ys), ys[-1], xs[-1]))
