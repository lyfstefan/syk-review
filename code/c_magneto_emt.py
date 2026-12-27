"""(1) Lifetime moments for a local self-energy with -Im Sigma = Gamma_0(T) s(x), x = w/T:
       marginal Fermi liquid s = (x/2) coth(x/2);  Fermi liquid s = 1 + x^2/pi^2.
    Semiclassical (isotropic band) conductivities: sigma_xx - i sigma_xy = sigma_0 <1/(s + i beta)>, beta = omega_c tau_0,
    <.> = int dx (.)/(4 cosh^2(x/2)).
(2) Two-dimensional effective-medium theory with Hall components, in complex notation sig = sigma_xx - i sigma_xy:
       sum_i p_i (sig_i - sig_e)/(sig_i + conj(sig_e)) = 0.
    Checked against the closed form for the symmetric binary medium; solved numerically for other distributions."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import fsolve

wgt = lambda x: 1 / (4 * np.cosh(x / 2) ** 2)
s_mfl = lambda x: 1.0 if abs(x) < 1e-8 else (x / 2) / np.tanh(x / 2)
s_fl = lambda x: 1 + x * x / np.pi**2
av = lambda fn: quad(lambda x: wgt(x) * fn(x), -80, 80, limit=400)[0]


def g_of_beta(beta, s):
    """<1/(s + i beta)> (complex)."""
    return av(lambda x: s(x) / (s(x) ** 2 + beta**2)) - 1j * av(lambda x: beta / (s(x) ** 2 + beta**2))


def emt(sig, p, guess=None):
    """Root with Re sig_e > 0; unknowns scaled by the guess (default: the mean), residual checked."""
    sig = np.asarray(sig, complex); p = np.asarray(p, float) / np.sum(p)
    g0 = np.sum(p * sig) if guess is None else guess
    sc = abs(g0)
    def F(v):
        se = sc * (v[0] + 1j * v[1]); r = np.sum(p * (sig - se) / (sig + np.conj(se)))
        return [r.real, r.imag]
    v, info, ier, msg = fsolve(F, [g0.real / sc, g0.imag / sc], xtol=1e-14, full_output=True)
    assert v[0] > 0 and np.max(np.abs(info["fvec"])) < 1e-9, (v, info["fvec"])
    return sc * (v[0] + 1j * v[1])


def emt_sweep(fn, B):
    """Continuation in B: the guess is the previous root rescaled by the change of the mean conductivity."""
    out = []; prev = None
    for b in B:
        sig, p = fn(b); mean = np.sum(np.asarray(p) / np.sum(p) * sig)
        se = emt(sig, p, None if prev is None else prev[0] * abs(mean) / prev[1]); prev = (se, abs(mean)); out.append(se)
    return np.array(out)


def rho(sig):
    """rho_xx and rho_yx from sig = sigma_xx - i sigma_xy."""
    r = 1 / sig; return r.real, r.imag


if __name__ == "__main__":
    out = {}
    for name, s in (("MFL", s_mfl), ("FL", s_fl)):
        m1, m2, m3, mm1 = av(lambda x: 1 / s(x)), av(lambda x: 1 / s(x) ** 2), av(lambda x: 1 / s(x) ** 3), av(s)
        L = av(lambda x: x * x / s(x)) / m1; LH = av(lambda x: x * x / s(x) ** 2) / m2
        print("%s: m1=%.6f m2=%.6f m3=%.6f <s>=%.6f | r_H=m2/m1^2=%.5f  MR coeff m3/m1-(m2/m1)^2=%.5f  saturation m1<s>=%.5f  L=%.5f  L_H=%.5f"
              % (name, m1, m2, m3, mm1, m2 / m1**2, m3 / m1 - (m2 / m1) ** 2, m1 * mm1, L, LH))
        out["mom_" + name] = np.array([m1, m2, m3, mm1, L, LH])
    print("   checks: FL m1 = pi^2/12 = %.6f;  FL L = 12 - pi^2 = %.5f" % (np.pi**2 / 12, 12 - np.pi**2))
    # ---- EMT: symmetric binary medium against the closed form
    print("EMT, symmetric binary medium, random complex conductivities: numerical root vs closed form")
    rng = np.random.default_rng(1)
    for _ in range(3):
        s1, s2 = rng.uniform(0.2, 3, 2); h1, h2 = rng.uniform(-2, 2, 2)
        se = emt([s1 - 1j * h1, s2 - 1j * h2], [0.5, 0.5])
        sc = np.sqrt(s1 * s2 * (1 + (h1 - h2) ** 2 / (s1 + s2) ** 2)); hc = (s1 * h2 + s2 * h1) / (s1 + s2)
        print("   sigma_xx %.10f (closed %.10f)   sigma_xy %.10f (closed %.10f)" % (se.real, sc, -se.imag, hc))
    # ---- Drude patches: sig_j = n_j mu_j/(1 + i mu_j B) (e = 1)
    drude = lambda n, mu, B: n * mu / (1 + 1j * mu * B)
    B = np.concatenate([[0.0], np.logspace(-1.5, 3, 91)])
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(24)
    cases = {
        "binary density, delta=0.3": lambda b: ([drude(1.3, 1, b), drude(0.7, 1, b)], [0.5, 0.5]),
        "binary density, delta=0.3, fractions 0.3/0.7": lambda b: ([drude(1.3, 1, b), drude(0.7, 1, b)], [0.3, 0.7]),
        "Gaussian density, rms 0.3": lambda b: (drude(1 + 0.3 * gh_x, 1, b), gh_w),
        "Gaussian density, rms 0.15": lambda b: (drude(1 + 0.15 * gh_x, 1, b), gh_w),
        "binary mobility 1.5/0.5, equal density": lambda b: ([drude(1, 1.5, b), drude(1, 0.5, b)], [0.5, 0.5]),
    }
    for name, fn in cases.items():
        se = emt_sweep(fn, B); r = np.column_stack([(1 / se).real, (1 / se).imag]); rx = r[:, 0] / r[0, 0]
        i10, i100, i1000 = [np.argmin(np.abs(B - v)) for v in (10, 100, 1000)]
        print("%-46s rho(B)/rho(0) at muB=10,100,1000: %.4f %.4f %.4f   slope d(rho/rho0)/d(muB) at 100-1000: %.5f   rho_yx/B at 1000: %.5f"
              % (name, rx[i10], rx[i100], rx[i1000], (rx[i1000] - rx[i100]) / (B[i1000] - B[i100]), r[i1000, 1] / B[i1000]))
        out["drude_" + name.replace(",", "").replace(" ", "_").replace("/", "_").replace("=", "")] = np.column_stack([B, r])
    b = B[np.argmin(np.abs(B - 10))]
    print("   closed form sqrt(1+delta^2 beta^2) at muB=%.3f, delta=0.3: %.4f" % (b, np.sqrt(1 + 0.09 * b * b)))
    # ---- marginal-Fermi-liquid patches with different densities: sig_j = n_j g(beta), beta = omega_c tau_0 ~ B/T
    beta = np.concatenate([[0.0], np.logspace(-1.5, 2, 71)])
    g = np.array([g_of_beta(b, s_mfl) for b in beta])
    hom = 1 / g                                                    # rho_xx + i rho_yx of the homogeneous system (density 1)
    res = [beta, hom.real, hom.imag]
    for delta in (0.3, 0.6):
        n1, n2 = 1 + delta, 1 - delta
        num = (1 / emt_sweep(lambda i: ([n1 * g[i], n2 * g[i]], [0.5, 0.5]), range(len(g)))).real
        closed = np.sqrt(hom.real**2 + delta**2 * hom.imag**2) / np.sqrt(n1 * n2)
        print("MFL binary density delta=%.1f: max |EMT root/closed form - 1| = %.1e;  rho(beta)/rho(0) at beta=1, 10, 100: %.4f %.4f %.4f;  high-field slope/delta*m1: %.4f"
              % (delta, np.max(np.abs(num / closed - 1)), *[num[np.argmin(np.abs(beta - v))] / num[0] for v in (1, 10, 100)],
                 (num[-1] - num[-8]) / (beta[-1] - beta[-8]) / num[0] / delta / out["mom_MFL"][0]))
        res.append(num)
    out["mfl"] = np.array(res)
    print("MFL homogeneous: rho(beta)/rho(0) at beta = 0.5, 1, 2, 5, 100:", np.round([hom.real[np.argmin(np.abs(beta - v))] / hom.real[0] for v in (0.5, 1, 2, 5, 100)], 4),
          " rho_yx/(beta rho(0)) at 0.03, 100:", np.round([hom.imag[i] / beta[i] / hom.real[0] for i in (1, -1)], 4))
    np.savez("../figures/data_c_magneto_emt.npz", **out)
