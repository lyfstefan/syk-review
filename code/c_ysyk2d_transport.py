"""Real-axis quantities of the 2d Yukawa-SYK model with uniform coupling g, random coupling g' and potential disorder
(uses c_ysyk2d_lib.py): decay rates, dc resistivity, optical conductivity in the local-scattering approximation, specific heat.
Writes figures/data_c_ysyk2d_transport.npz and prints the checks quoted in the text.

  Gamma_g'(w,T) = 2 pi lam' int_0^inf dW B(W) [2 n_B(W) + f(W + w) + f(W - w)],   lam' = N0 g'^2,  B = local boson spectral function
  Re Sigma_g'(w,T) = -lam' int_0^inf dW B(W) Re[psi(1/2 + i(w + W)/2 pi T) - psi(1/2 + i(w - W)/2 pi T)]
  Gamma_g(w,T)  = 2 pi g^2 int_0^inf dW int_q B_q(W) {[n_B + f(W + w)] a_q(w + W) + [n_B + f(W - w)] a_q(w - W)},
                  a_q(e) = (1/pi) Re 1/sqrt(vF^2 q^2 + (Gam/2 - i e)^2)                      (on the Fermi surface)
  1/tau_tr = [int dw (-f') / (Gam + Gamma_g'(w,T))]^{-1}
  sigma(w) = (N0 vF^2 / 2) (i/w) int de [f(e) - f(e + w)] / (w - Sigma_R(e + w) + Sigma_R(e)^*),  Sigma_R = -i Gam/2 + Sigma_g'
  S_b(T)  = (1/pi) int_0^inf dW (d n_B / dT) int_q arg D_R(q, W)       (entropy of the damped boson; fermions contribute pi^2 N0 T / 3)"""
import numpy as np
from scipy.special import digamma
from scipy.optimize import brentq
from scipy.special import gamma as Gf, zeta
from c_ysyk2d_lib import Model, nodes

fermi = lambda x: 0.5 * (1 - np.tanh(0.5 * x))


def bose(x):
    with np.errstate(over="ignore"):
        return 1.0 / np.expm1(x)


def wgrid(T, Wmax=400.0):
    return np.unique(np.concatenate([np.geomspace(1e-10, Wmax, 2400), np.linspace(0, 40 * T, 1601)[1:]]))


def sigma_gp(mod, T, m2, w, W=None, B=None):
    """complex Sigma_R from the random coupling at real frequencies w (array)"""
    if W is None:
        W = wgrid(T); B = mod.Bloc(W, m2)
    w = np.atleast_1d(w)[:, None]
    nb = bose(W / T)[None, :]
    im = -np.pi * mod.lamp * np.trapz(B[None, :] * (2 * nb + fermi((W[None, :] + w) / T) + fermi((W[None, :] - w) / T)), W, axis=1)
    re = -mod.lamp * np.trapz(B[None, :] * (digamma(0.5 + 1j * (w + W[None, :]) / (2 * np.pi * T)) - digamma(0.5 + 1j * (w - W[None, :]) / (2 * np.pi * T))).real, W, axis=1)
    return re + 1j * im


def gamma_g(mod, T, m2, w):
    """on-shell decay rate from the uniform coupling in the presence of elastic scattering (Gam > 0)"""
    W = np.unique(np.concatenate([np.geomspace(1e-10, 400.0, 900), np.linspace(0, 40 * T, 601)[1:]]))
    ImD = mod.DR(W, m2).imag / np.pi                                   # (nW, nq)
    nb = bose(W / T)
    out = []
    vq2 = (mod.vF * mod.q[None, :])**2
    for w0 in np.atleast_1d(w):
        a1 = (1 / np.sqrt(vq2 + (mod.Gam / 2 - 1j * (w0 + W[:, None]))**2)).real / np.pi
        a2 = (1 / np.sqrt(vq2 + (mod.Gam / 2 - 1j * (w0 - W[:, None]))**2)).real / np.pi
        integrand = (ImD * ((nb + fermi((W + w0) / T))[:, None] * a1 + (nb + fermi((W - w0) / T))[:, None] * a2)) @ mod.wq
        out.append(2 * np.pi * mod.g2 * np.trapz(integrand, W))
    return np.array(out)


def transport(mod, T, m2=None):
    """returns m2, Gamma_g'(0), 1/tau_tr - Gam (harmonic average), arithmetic average of Gamma_g'"""
    m2 = mod.mass(T) if m2 is None else m2
    x = np.linspace(-16, 16, 321) * T
    G = -2 * sigma_gp(mod, T, m2, x).imag
    wgt = 1 / (4 * T * np.cosh(x / (2 * T))**2)
    return m2, G[len(x) // 2], 1 / np.trapz(wgt / (mod.Gam + G), x) - mod.Gam, np.trapz(wgt * G, x)


def optical(mod, T, m2, wT):
    """sigma(w)/(N0 vF^2/2) at w = wT*T"""
    W = wgrid(T); B = mod.Bloc(W, m2)
    emax = (wT.max() + 30) * T
    ep = np.unique(np.concatenate([np.linspace(0, 30 * T, 151), np.geomspace(30 * T, emax, 100)]))
    Sp = sigma_gp(mod, T, m2, ep, W, B) - 0.5j * mod.Gam
    SR = lambda e: np.sign(e) * np.interp(np.abs(e), ep, Sp.real) + 1j * np.interp(np.abs(e), ep, Sp.imag)
    out = []
    for w in wT * T:
        e = np.linspace(-w - 30 * T, 30 * T, int((w + 60 * T) / (T / 12)) + 1)
        out.append(1j / w * np.trapz((fermi(e / T) - fermi((e + w) / T)) / (w - SR(e + w) + np.conj(SR(e))), e))
    return np.array(out), (ep, Sp)


def entropy_b(mod, T, m2):
    W = np.unique(np.concatenate([np.geomspace(1e-9 * T, 60 * T, 500), np.linspace(0, 60 * T, 1201)[1:]]))
    dn = (W / T**2) / (4 * np.sinh(W / (2 * T))**2)
    return np.trapz(dn * mod.phase(W, m2), W) / np.pi


def spec_heat_b(mod, T, eps=0.02):
    """C_b = T dS_b/dT by a central difference in log T"""
    Sp = entropy_b(mod, T * (1 + eps), mod.mass(T * (1 + eps))); Sm = entropy_b(mod, T * (1 - eps), mod.mass(T * (1 - eps)))
    return (Sp - Sm) / (np.log(1 + eps) - np.log(1 - eps))


def delta_of(mod, T, m2):
    k, w = nodes(1, int(1e4 / (2 * np.pi * T)), 64, 0.02)
    return mod.u * 2 * T * np.sum(w * ((mod.D(2 * np.pi * T * k, m2)**2) @ mod.wq))


def Fz(z):
    y = np.geomspace(1e-12, 60, 6000)
    return np.trapz(np.arctan(z * y) / np.sinh(y), y)


if __name__ == "__main__":
    out = {}
    # ---------------------------------------------------------------- (A) g -> 0, Gam = 0: the limit of code/strange_metal.py
    print("(A) g = 0, Gam = 0, g' = 1 (c = pi), T = 0.002;  strange_metal.py gives Gamma(0)/T = 2.158, 1.721, 1.380 and hbar/(tau T) = 2.294, 1.852, 1.505")
    for u in (0.3, 1.0, 3.0):
        mod = Model(g2=0.0, gp2=1.0, u=u); T = 0.002
        m2, G0, tr, ar = transport(mod, T)
        z = mod.c * T / m2
        print(f"    u = {u}: m2/T = {m2/T:.4f}, Gamma(0)/T = {G0/T:.4f} [F(c/a)/pi = {Fz(z)/np.pi:.4f}], 1/(tau_tr T) = {tr/T:.4f}, arithmetic <Gamma>/T = {ar/T:.4f}, "
              f"(1/2)log(e c/a) = {0.5*np.log(np.e*z):.4f}, (1/2) log(2c/a) = {0.5*np.log(2*z):.4f}")
    # check: Kramers-Kronig consistency of Sigma_g' (digamma real part against the principal-value transform of the imaginary part)
    mod = Model(g2=0.0, gp2=1.0, u=1.0); T = 0.002; m2 = mod.mass(T)
    e = np.unique(np.concatenate([np.linspace(0, 40 * T, 801), np.geomspace(40 * T, 1e6, 3000)]))
    S = sigma_gp(mod, T, m2, e)
    for w0 in (0.5 * T, 5 * T, 50 * T):
        S0 = sigma_gp(mod, T, m2, np.array([w0]))[0]
        kk = 2 * w0 / np.pi * np.trapz((S.imag - S0.imag) / (e**2 - w0**2 + 1e-300) * (np.abs(e - w0) > 1e-12), e)
        print(f"    KK check at w = {w0/T:g} T: Re Sigma (digamma) = {S0.real:.6e}, from KK of Im Sigma = {kk:.6e}")
    print(f"    T = 0 forms: -2 Im Sigma(w)/w at w = 300 T: {-2*sigma_gp(mod,T,m2,np.array([300*T]))[0].imag/(300*T):.4f} (lam'/4 = 0.25)")
    # check against the Matsubara self-energy: S(w_n) = int de Gamma(e)/(2 pi) w_n/(w_n^2 + e^2)
    for n in (0, 3):
        wn = (2 * n + 1) * np.pi * T
        spec = 2 * np.trapz(-S.imag / np.pi * wn / (wn**2 + e**2), e)
        k, w = nodes(1, n, 64, 0.02) if n > 0 else (np.zeros(0, int), np.zeros(0))
        mats = np.pi * mod.lamp * T * (mod.Dloc(0.0, m2)[0] + 2 * np.sum(w * mod.Dloc(2 * np.pi * T * k, m2)))
        print(f"    Matsubara check n = {n}: S from the spectral integral = {spec:.6e}, from the Matsubara sum = {mats:.6e}")

    # ---------------------------------------------------------------- (B) resistivity rho(T) = rho_0 + A T
    Ts = np.array([0.001, 0.002, 0.004, 0.008, 0.016, 0.032])
    print("(B) transport rate versus T (Gam = 1, u = 1): columns T, m2/T, [1/tau_tr - Gam]/T, <Gamma_g'>/T")
    for (g2, gp2) in ((0.0, 1.0), (1.0, 1.0), (4.0, 1.0), (1.0, 0.25)):
        mod = Model(g2=g2, gp2=gp2, Gam=1.0, u=1.0)
        rows = np.array([(T,) + transport(mod, T) for T in Ts])
        out[f"rhoT_g2{g2:g}_gp2{gp2:g}"] = rows
        pf = np.polyfit(rows[:4, 0], rows[:4, 3] + 1.0, 1)
        print(f"    g^2 = {g2}, g'^2 = {gp2}: " + "  ".join(f"({r[0]:g}: {r[1]/r[0]:.4f}, {r[3]/r[0]:.4f}, {r[4]/r[0]:.4f})" for r in rows))
        print(f"       linear fit of 1/tau_tr for T <= 0.008: intercept {pf[1]:.5f} (Gam = 1), slope {pf[0]:.4f}")
    # ---------------------------------------------------------------- (C) slope map
    print("(C) slope alpha = [1/tau_tr - Gam]/T at T = 0.002, Gam = 1; z = c_t/a with c_t = c + g^2 N0/Gam; prediction (lam'/2) log(e z)")
    scan = []
    cases = [(0.0, gp2, 1.0) for gp2 in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)] + [(0.0, 1.0, u) for u in (0.1, 0.3, 3.0, 10.0)] + \
            [(g2, 1.0, 1.0) for g2 in (0.25, 1.0, 4.0, 16.0, 64.0)]
    for (g2, gp2, u) in cases:
        mod = Model(g2=g2, gp2=gp2, Gam=1.0, u=u); T = 0.002
        m2, G0, tr, ar = transport(mod, T)
        ct = mod.c + mod.g2 * mod.N0 / mod.Gam
        d = delta_of(mod, T, m2)
        a_law = brentq(lambda a: u / (4 * np.pi) * np.log(ct / a) - a * (1 + d), 1e-12, 1e4)
        z = ct * T / m2
        modc = Model(g2=g2, gp2=gp2, Gam=0.0, u=u)                      # no elastic scattering: harmonic average (only meaningful for g = 0)
        trc = transport(modc, T)[2] if g2 == 0 else np.nan
        scan.append((g2, gp2, u, m2 / T, a_law, z, G0 / T, tr / T, ar / T, trc / T, mod.lamp * Fz(z) / np.pi, 0.5 * mod.lamp * np.log(np.e * z)))
        print(f"    g^2 = {g2:5g}, g'^2 = {gp2:5g}, u = {u:4g}: a = {m2/T:.4f} (law {a_law:.4f}), z = {z:8.2f}, Gamma_g'(0)/T = {G0/T:.4f} [lam' F(z)/pi = {mod.lamp*Fz(z)/np.pi:.4f}], "
              f"alpha = {tr/T:.4f}, <Gamma>/T = {ar/T:.4f} [(lam'/2) log(e z) = {0.5*mod.lamp*np.log(np.e*z):.4f}], alpha(Gam=0) = {trc/T:.4f}")
    out["scan"] = np.array(scan)
    # ---------------------------------------------------------------- (D) single-particle rate with all three couplings
    print("(D) single-particle rates at w = 0 (Gam = 1, g' = 1, u = 1): Gamma_g/Gamma_g' against 2 c_g/c")
    for g2 in (0.25, 1.0, 4.0):
        mod = Model(g2=g2, gp2=1.0, Gam=1.0, u=1.0)
        for T in (0.0005, 0.002, 0.008):
            m2 = mod.mass(T)
            Gg = gamma_g(mod, T, m2, np.array([0.0]))[0]; Ggp = -2 * sigma_gp(mod, T, m2, np.array([0.0]))[0].imag
            print(f"    g^2 = {g2}, T = {T}: Gamma_g/T = {Gg/T:.4f}, Gamma_g'/T = {Ggp/T:.4f}, ratio = {Gg/Ggp:.4f}, 2 c_g/c = {2*g2/np.pi:.4f}")
    mod = Model(g2=1.0, gp2=1.0, Gam=1.0, u=1.0)
    for T in (0.002, 0.008):
        m2 = mod.mass(T); x = np.linspace(0, 20, 41) * T
        out[f"rates_T{T:g}"] = np.array([x / T, gamma_g(mod, T, m2, x) / T, -2 * sigma_gp(mod, T, m2, x).imag / T])
    # ---------------------------------------------------------------- (E) optical conductivity
    print("(E) optical conductivity, local-scattering approximation")
    wT = np.geomspace(0.02, 400, 90)
    for (Gam, tag) in ((0.0, "G0"), (1.0, "G1")):
        mod = Model(g2=0.0, gp2=1.0, Gam=Gam, u=1.0)
        for T in (0.001, 0.004, 0.016):
            m2 = mod.mass(T)
            sig, (ep, Sp) = optical(mod, T, m2, wT)
            inv = 1 / sig
            out[f"opt_{tag}_T{T:g}"] = np.array([wT, inv.real, -inv.imag / (wT * T), sig.real, sig.imag])
            m2_, G0, tr, ar = transport(mod, T, m2)
            i1 = np.argmin(np.abs(wT - 100)); i2 = np.argmin(np.abs(wT - 400))
            sl = (inv.real[i2] - inv.real[i1]) / ((wT[i2] - wT[i1]) * T)
            msl = (-inv.imag[i2] / (wT[i2] * T) + inv.imag[i1] / (wT[i1] * T)) / np.log(wT[i2] / wT[i1])
            print(f"    Gam = {Gam}, T = {T}: dc limit 1/Re sigma(0.02 T) - Gam = {(1/sig.real[0]-Gam)/T:.4f} T [1/tau_tr - Gam = {tr/T:.4f} T]; "
                  f"m*/m(w->0) = {-inv.imag[0]/(wT[0]*T):.4f} [1 - dReSigma/dw(0) = {1 - (Sp.real[1]-Sp.real[0])/(ep[1]-ep[0]):.4f}]; "
                  f"d(1/tau)/dw between 100 T and 400 T = {sl:.4f} (lam'/8 = 0.125); d(m*/m)/dlog w = {msl:.4f} (-lam'/4pi = {-1/(4*np.pi):.4f})")
    # scaling collapse: spread of [1/tau(w) - Gam]/T between T = 0.001 and 0.016 at fixed w/T
    for tag in ("G0", "G1"):
        a = out[f"opt_{tag}_T0.001"]; b = out[f"opt_{tag}_T0.016"]; G = 0.0 if tag == "G0" else 1.0
        r = ((a[1] - G) / 0.001) / ((b[1] - G) / 0.016)
        print(f"    {tag}: ratio of [1/tau - Gam]/T at T = 0.001 and 0.016: w/T = 0.02: {r[0]:.4f}, w/T = 1: {r[np.argmin(np.abs(wT-1))]:.4f}, w/T = 10: {r[np.argmin(np.abs(wT-10))]:.4f}, w/T = 100: {r[np.argmin(np.abs(wT-100))]:.4f}")
    # ---------------------------------------------------------------- (F) specific heat
    print("(F) specific heat of the damped boson, C_b = T dS_b/dT")
    Tc = np.logspace(-6, -2, 17)
    for (g2, gp2, Gam, tag) in ((0.0, 1.0, 0.0, "gp"), (1.0, 1.0, 1.0, "full"), (4.0, 0.0, 1.0, "dis")):
        mod = Model(g2=g2, gp2=gp2, Gam=Gam, u=1.0)
        ct = mod.c + (mod.g2 * mod.N0 / Gam if Gam > 0 else 0.0)
        C = np.array([spec_heat_b(mod, T) for T in Tc])
        out[f"C_{tag}"] = np.array([Tc, C])
        pf = np.polyfit(np.log(1 / Tc[:9]), C[:9] / Tc[:9], 1)
        print(f"    {tag} (g^2 = {g2}, g'^2 = {gp2}, Gam = {Gam}): C_b/T = s log(1/T) + k for T <= 1e-4: s = {pf[0]:.5f} (c_t/12 = {ct/12:.5f}), k = {pf[1]:.4f}")
    mod = Model(g2=1.0, gp2=0.0, Gam=1e-9, u=1.0)
    C = np.array([spec_heat_b(mod, T) for T in Tc])
    pred = Gf(8 / 3) * zeta(5 / 3) / (6 * np.pi) * (mod.gamma * Tc)**(2 / 3)
    out["C_clean"] = np.array([Tc, C, pred])
    print(f"    clean (g^2 = 1): C_b/[Gamma(8/3) zeta(5/3) (gamma T)^(2/3)/(6 pi)] at T = 1e-6, 1e-5, 1e-4, 1e-3: " + ", ".join(f"{C[i]/pred[i]:.4f}" for i in (0, 4, 8, 12)),
          f"; coefficient Gamma(8/3) zeta(5/3)/(6 pi) = {Gf(8/3)*zeta(5/3)/(6*np.pi):.5f}")
    np.savez("../figures/data_c_ysyk2d_transport.npz", **out)
