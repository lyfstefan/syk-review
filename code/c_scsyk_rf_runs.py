"""Stage D: real-frequency spectral functions of the spinful complex SYK model with pair hopping.
(1) U = 0.5: A(w) for temperatures across the transition (normal branch above T_c, paired branch below).
(2) low temperature, several U: quasiparticle energy E_g, residue z, continuum threshold, and the real-axis check of the gap equation.
Usage: python c_scsyk_rf_runs.py <part>   (part = 1 or 2).   Output: figures/data_c_scsyk_rf<part>.npz"""
import numpy as np, sys, time
from c_scsyk_solver import SCSYK, gap_stable, grid
from c_scsyk_realfreq import solve, matsubara_G, edge

if __name__ == "__main__":
    part = int(sys.argv[1]); R = np.load("../figures/data_c_scsyk_results.npz"); rows = R["rows"]; out = {}
    row = lambda U: rows[np.argmin(np.abs(rows[:, 0] - U))]
    if part == 1:
        U = 0.5; _, tn, ts, tc = row(U)[:4]
        Ts = [("n", 2.0 * tc), ("n", 1.02 * tc), ("s", 0.98 * tc), ("s", 0.6 * tc), ("s", 0.2 * tc)]
        for k, (br, T) in enumerate(Ts):
            if br == "s": D, s = gap_stable(1 / T, U, M=grid(1 / T, dt=0.02))
            else: D = 0.0; s = SCSYK(1 / T, M=grid(1 / T, dt=0.02)).solve_fixed(0.0)
            t0 = time.time(); r = solve(T, D, n=2**19, wmax=40.0)
            wn, g = matsubara_G(r); n0 = s.M // 2; gm = -s.wt[n0:n0 + 4] / (s.wt[n0:n0 + 4] ** 2 + D**2)
            line = f"T/T_c={T/tc:.2f} ({br}) Delta={D:.5f} it={r['it']} sum rule={r['sumrule']:.5f}  ImG(i pi T): real axis {g[0]:.5f}  Matsubara {gm[0]:.5f}"
            if D > 0:
                Eg, z = edge(r); line += f"  E_g={Eg:.5f} z={z:.4f}  U F(0)/Delta={U*r['F0']/D:.5f}"
            print(line, f"{time.time()-t0:.0f}s", flush=True)
            m = np.abs(r["w"]) < 3.0
            out[f"w{k}"] = r["w"][m][::2]; out[f"A{k}"] = r["A"][m][::2]; out[f"imS{k}"] = r["SR"].imag[m][::2]; out[f"T{k}"] = T; out[f"D{k}"] = D
        out["tc"] = tc; out["U"] = U
    else:
        res = []
        for U in (0.5, 1.0, 2.0, 5.0):          # U = 0.3: the plain mixing iteration does not converge (see c_scsyk_gapedge.py for E_g at small U)
            _, tn, ts, tc, D0 = row(U)[:5]
            T = 0.15 * tn; t0 = time.time()
            D, s = gap_stable(1 / T, U, M=grid(1 / T, dt=0.05))
            wmax = 20.0 + 8 * U; n = 2**19
            r = solve(T, D, n=n, wmax=wmax); Eg, z = edge(r)
            # the spectrum at T -> 0 is a set of lines: weight of the first line, and position/weight of the strongest line in (2 E_g, 4.5 E_g)
            w = r["w"]; dw = w[1] - w[0]; i0 = len(w) // 2; A = r["A"]; eta = r["eta"]
            z1 = np.sum(A[np.abs(w - Eg) < 30 * eta]) * dw
            m2 = (w > 2 * Eg) & (w < 4.5 * Eg); E2 = w[m2][np.argmax(A[m2])]; z2 = np.sum(A[np.abs(w - E2) < 30 * eta]) * dw
            imS2 = -r["SR"].imag[np.argmin(np.abs(w - 2 * Eg))]
            wn, g = matsubara_G(r); n0 = s.M // 2; gm = -s.wt[n0] / (s.wt[n0] ** 2 + D**2)
            res.append((U, T, D, Eg, z, z1, U * r["F0"] / D, g[0] / gm, tn, tc, r["it"], dw, E2, z2, imS2))
            print(f"U={U}: T={T:.3e} Delta={D:.5f} E_g={Eg:.5f} E_g J/Delta^2={Eg/D**2:.4f} z={z:.4f} (integrated {z1:.4f}) z J/Delta={z/D:.3f} E_2/E_g={E2/Eg:.3f} z_2={z2:.4f} "
                  f"-ImSigma(2E_g)={imS2:.1e} 2E_g/T_n={2*Eg/tn:.3f} 2E_g/T_c={2*Eg/tc:.3f} UF(0)/Delta={U*r['F0']/D:.5f} G ratio={g[0]/gm:.5f} it={r['it']} dw={dw:.1e} {time.time()-t0:.0f}s", flush=True)
            if U in (0.5, 1.0, 2.0):
                m = (w >= 0) & (w < 12 * Eg); cum = np.cumsum(A[m]) * dw; st = max(1, m.sum() // 6000)
                out[f"w_{U}"] = w[m][::st]; out[f"A_{U}"] = A[m][::st]; out[f"cum_{U}"] = cum[::st]
        out["res"] = np.array(res)
    np.savez(f"../figures/data_c_scsyk_rf{part}.npz", **out)
