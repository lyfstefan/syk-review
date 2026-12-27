"""Hall response of the incoherent SYK metal from the spectral function of a single complex SYK dot (q=4) at fixed charge.
Leading order of the hopping expansion (units N e^2/hbar, a = 1, theta = e B a^2/hbar):
    sigma_xx = 2 pi t^2 L0,                 L0 = int(-f') A^2
    sigma_xy = -16 pi^2 t^4 sin(theta) H3,  H3 = int(-f') A^3 Re G
    dsigma_xx = -16 pi t^4 (1-cos theta) M2, M2 = int(-f') A^2 (Re G)^2
Conformal predictions (y = x/2pi - E, g(y) = |Gamma(1/4+iy)|^2, Re G = pi A sinh(x/2 - 2 pi E)/cosh(x/2)):
    L0 = 1/(4 sqrt(pi) J T sqrt(cosh 2piE)),  H3 = -h0 tanh(2piE)/(64 pi^7 J^2 T^2),
    M2 = (c0 cosh(2piE) - h0)/(64 pi^6 J^2 T^2 cosh(2piE)),  R_H N e/a^2 = -4 H3/L0^2 = (h0/pi^6) sinh(2piE),
with h0 = int g^4, h2 = int y^2 g^4, k1 = int y sinh(2 pi y) g^4, c0 = int cosh(2 pi y) g^4."""
import numpy as np
from scipy.special import loggamma
from scipy.integrate import quad
import c_magneto_solver as cs

g4 = lambda y: np.exp(8 * loggamma(0.25 + 1j * y).real)
h0 = quad(g4, -30, 30, limit=400)[0]
h2 = quad(lambda y: y * y * g4(y), -30, 30, limit=400)[0]
k1 = quad(lambda y: y * np.sinh(2 * np.pi * y) * g4(y), -30, 30, limit=400)[0]
c0 = quad(lambda y: np.cosh(2 * np.pi * y) * g4(y), -30, 30, limit=400)[0]
I4 = quad(lambda y: np.exp(4 * loggamma(0.25 + 1j * y).real), -40, 40, limit=400)[0]

if __name__ == "__main__":
    print("I4 = %.8f (2 pi^3 = %.8f)" % (I4, 2 * np.pi**3))
    print("h0 = %.6f  h2 = %.6f  k1 = %.6f  c0 = %.6f" % (h0, h2, k1, c0))
    print("h0/pi^6 = %.6f  h0/(4 pi^5) = %.6f  h0/(2 pi^5.5) = %.6f  (c0-h0)/(2 pi^5.5) = %.6f"
          % (h0 / np.pi**6, h0 / (4 * np.pi**5), h0 / (2 * np.pi**5.5), (c0 - h0) / (2 * np.pi**5.5)))
    print("Hall Lorenz 4 pi^2 h2/h0 = %.6f (pi^2/8 = %.6f);  k1/pi^4.5 = %.6f;  2 pi k1/h0 = %.6f"
          % (4 * np.pi**2 * h2 / h0, np.pi**2 / 8, k1 / np.pi**4.5, 2 * np.pi * k1 / h0))
    J = 1.0; rows = []
    for Q in (-0.1, -0.2):
        E = cs.E_of_Q(Q); A0 = None; mu = Q / 1.05
        for T in (0.2, 0.1, 0.05, 0.025, 0.0125):
            s = cs.solve_Q(T, Q, mu, A0=A0); A0 = s["A"]; mu = s["mu"]
            r = cs.incoherent(s, 1.0)
            L0 = r["sxx"] / (2 * np.pi); H3 = r["sxy"] / (-16 * np.pi**2); M2 = r["dsxx"] / (-16 * np.pi)
            ch = np.cosh(2 * np.pi * E)
            L0c = 1 / (4 * np.sqrt(np.pi) * J * T * np.sqrt(ch)); H3c = -h0 * np.tanh(2 * np.pi * E) / (64 * np.pi**7 * (J * T) ** 2)
            M2c = (c0 * ch - h0) / (64 * np.pi**6 * (J * T) ** 2 * ch)
            RH = -4 * H3 / L0**2; RHc = h0 / np.pi**6 * np.sinh(2 * np.pi * E)
            # thermoelectric ratios (units k_B/e): Seebeck, alpha_xy/sigma_xy, Hall Lorenz ratio
            S = r["sxx1"] / r["sxx"]; SH = r["sxy1"] / r["sxy"]
            LH = r["sxy2"] / r["sxy"] - 2 * S * SH + S**2
            SHc = 2 * np.pi * (E - k1 / (h0 * np.sinh(2 * np.pi * E)))
            # scaling form of Re G at x = -4, 0, 4
            w = s["w"]; i0 = len(w) // 2; dw = w[1] - w[0]; chk = []
            for x in (-4.0, 0.0, 4.0):
                i = i0 + int(round(x * T / dw))
                chk.append(s["G"].real[i] / (np.pi * s["A"][i]) / (np.sinh(x / 2 - 2 * np.pi * E) / np.cosh(x / 2)))
            rows.append((Q, E, T, s["mu"], L0 / L0c, H3 / H3c, M2 / M2c, RH, RHc, S, 2 * np.pi * E, SH, SHc, LH, 4 * np.pi**2 * h2 / h0))
            print("Q=%.2f E=%.4f T=%.4f mu=%.5f  L0/conf=%.4f H3/conf=%.4f M2/conf=%.4f  R_H=%.4f (conf %.4f)  S=%.4f (%.4f)  aH/sH=%.3f (%.3f)  L_H=%.4f (%.4f)  ReG form:"
                  % rows[-1], np.round(chk, 3), flush=True)
    np.savez("../figures/data_c_magneto_dot.npz", rows=np.array(rows), h0=h0, h2=h2, k1=k1, c0=c0)
