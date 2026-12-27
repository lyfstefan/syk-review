"""Analysis of the real-frequency Yukawa-SYK data: conformal amplitudes b_f, b_b from A(0) and B'(0), the IR relation
w0^3 b_f^2 b_b = x tan(pi Delta)/(2 pi), and the omega/T scaling forms."""
import numpy as np
from scipy.special import gamma as Gm
from scipy.optimize import brentq

def x_of(r):
    return brentq(lambda x: (1 / x - 2) / (1 + 1 / np.cos(np.pi * x)) - 2 * r, 1e-6, 0.5 - 1e-9)

if __name__ == "__main__":
    d = np.load("../figures/data_ysyk_realfreq.npz"); Ts = d["Ts"]
    for r in (0.5, 1.0):
        x = x_of(r); D = (1 - x) / 2; target = x * np.tan(np.pi * D) / (2 * np.pi)
        print(f"M/N={r}: x={x:.4f} Delta={D:.4f}  target w0^3 b_f^2 b_b = {target:.5f}")
        for T in Ts:
            k = f"r{r}_w_{T}"
            if k not in d: continue
            w = d[k].astype(float); A = d[f"r{r}_A_{T}"].astype(float); B = d[f"r{r}_B_{T}"].astype(float)
            i0 = np.argmin(np.abs(w)); A0 = np.interp(0.0, w, A)
            sel = (w > 0) & (w < 0.3 * T); X = np.vstack([w[sel], w[sel]**3]).T; slope = np.linalg.lstsq(X, B[sel], rcond=None)[0][0]
            bf = np.pi * A0 * (2 * np.pi * T) ** x * Gm(2 * D) / Gm(D) ** 2
            bb = np.pi * slope * 2 * T * (2 * np.pi * T) ** (1 - 2 * x) * Gm(2 * x) / Gm(x) ** 2
            Gh = d[f"r{r}_Gh_{T}"]; bfG = Gh / (np.pi * T) ** (2 * D)
            print(f"  T={T}: m2={d[f'r{r}_m2_{T}']:.5f}  b_f(A0)={bf:.4f}  b_f(G(beta/2))={bfG:.4f}  b_b={bb:.4f}  bf^2 bb={bf**2*bb:.5f}  sumA={d[f'r{r}_sumA_{T}']:.5f} sum wB={d[f'r{r}_sumwB_{T}']:.5f}")
