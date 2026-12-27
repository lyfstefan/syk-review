"""Large-N inputs for the c_glass chapter.

1. chi(beta) = int_0^beta G(tau)^2 dtau for q=4 SYK (= static susceptibility of the bilinear O_ij = i psi_i psi_j,
   and = chi_loc/M of the large-M Sachdev-Ye magnet).  Conformal prediction: chi = log(beta J)/(sqrt(pi) J) + c0.
2. Glass temperature of the SU(M) SY magnet from (J^2/M) chi^2 = 1, solved with the numerical chi(T);
   compared with the asymptotic formula T_g = J exp(sqrt(pi) c0 J) exp(-sqrt(pi M)).
3. The same criterion for Majorana SYK, J^2 chi^2 / N = 1, with chi cut off at beta J = 2N (fixed by ED) or N^2.
4. Annealed vs quenched check: large-N log Z/N against ED (done in c_glass_analysis.py).
Output: ../figures/data_c_glass_largeN.npz
"""
import numpy as np
from sd_solver import SYKSolver

if __name__ == "__main__":
    bJs = np.array([1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 100, 150, 200, 300, 400, 800, 1600, 3200])
    chis, logZ, Es = [], [], []
    G0 = None
    for bJ in bJs:
        M = 2 ** 14 if bJ <= 400 else 2 ** 17
        s = SYKSolver(beta=bJ, q=4, J=1.0, M=M)
        s.solve(tol=1e-12)
        chis.append(np.sum(s.Gtau ** 2) * s.dtau)
        logZ.append(s.logZ()); Es.append(s.energy())
    chis = np.array(chis); logZ = np.array(logZ)
    for bJ, c, lz in zip(bJs, chis, logZ):
        print(f"beta J = {bJ:7.1f}   J chi = {c:.5f}   logZ/N = {lz:.6f}")
    # exact check: high-T limit chi -> beta/4 (G = -1/2), and conformal slope
    print("check: chi/(beta/4) at beta J = 1:", chis[0] / 0.25, "(-> 1 as beta J -> 0; O(beta J)^2 corrections)")
    sl = np.diff(chis[-4:]) / np.diff(np.log(bJs[-4:]))
    print("check: d(J chi)/d log(beta J) at large beta J:", np.round(sl, 4), " conformal 1/sqrt(pi) =", round(1 / np.sqrt(np.pi), 4))
    c0 = chis[-1] - np.log(bJs[-1]) / np.sqrt(np.pi)
    print(f"UV constant c0 J = {c0:.4f}")
    # SY magnet: (J^2/M) chi^2 = 1
    lb = np.log(bJs)
    Ms = np.array([1, 2, 3, 4, 6, 8, 12, 16])
    Tg_num, Tg_asym = [], []
    for M in Ms:
        target = np.sqrt(M)
        if target < chis[-1]:
            Tg_num.append(1 / np.exp(np.interp(target, chis, lb)))
        else:
            Tg_num.append(np.nan)
        Tg_asym.append(np.exp(np.sqrt(np.pi) * c0) * np.exp(-np.sqrt(np.pi * M)))
        print(f"SY  M = {M:3d}:  T_g/J (numerical chi) = {Tg_num[-1]:.4g}   asymptotic {Tg_asym[-1]:.4g}")
    # SYK: the bilinear criterion J^2 chi^2 / N.  chi follows the large-N curve up to a cutoff beta_sat and then saturates.
    # ED (c_glass_analysis.py) shows the saturated J_N chi_O at N=16, 24 equals the large-N chi at beta J ~ 2N;
    # we also give the much more generous cutoff beta J = N^2.
    chi_of = lambda bJ: np.interp(np.log(bJ), lb, chis) if bJ <= bJs[-1] else c0 + np.log(bJ) / np.sqrt(np.pi)
    Ns = np.array([4, 8, 16, 24, 32, 64, 100, 1e3, 1e4, 1e6])
    lam_max, lam_gen = [], []
    for N in Ns:
        lam_max.append(chi_of(2 * N) ** 2 / N); lam_gen.append(chi_of(N ** 2) ** 2 / N)
        bc = np.exp(min(np.sqrt(np.pi) * (np.sqrt(N) - c0), 700))
        print(f"SYK N = {N:9.0f}: max J^2 chi^2/N with cutoff beta J = 2N: {lam_max[-1]:.4f};  with beta J = N^2: {lam_gen[-1]:.4f};"
              f"  conformal T_c/J = {1/bc:.3g}")
    for N in (16, 24):
        bJ = np.exp(np.interp({16: 1.891, 24: 2.127}[N], chis, lb))
        print(f"ED saturation check N={N}: large-N chi reaches the ED value J_N chi_O(T->0) at beta J = {bJ:.1f} = {bJ/N:.2f} N")
    np.savez("../figures/data_c_glass_largeN.npz", bJ=bJs, chi=chis, logZ=logZ, E=np.array(Es), c0=c0,
             Ms=Ms, Tg_num=np.array(Tg_num), Tg_asym=np.array(Tg_asym), Ns=Ns, lam_max=np.array(lam_max), lam_gen=np.array(lam_gen))
