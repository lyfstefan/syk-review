"""Near-extremal thermodynamics of SYK from the ED spectra of c_bulk_ed.py:
energy above the ground state per thermal quantum, (E-E0)/T, compared with the Schwarzian (Iliesiu-Turiaci)
form 2 pi^2 C T + 3/2 and with the large-N curve plus 3/2; fits of the one-loop coefficient."""
import numpy as np
from scipy.interpolate import interp1d

aS, cJ, s0 = 0.00709, 1 / np.sqrt(2), 0.232424


def largeN():
    d = np.load("../figures/data_thermo_q4.npz")
    T = 1 / d["beta"][::-1]; E = d["E"][::-1]; S = d["S"][::-1]
    e0 = E[0]
    fe = interp1d(np.log(T), E - e0, kind="cubic"); fs = interp1d(np.log(T), S, kind="cubic")
    return (lambda t: fe(np.log(t))), (lambda t: fs(np.log(t))), e0


def thermo(spec, T):
    """quenched averages over realizations of E-E0 and S (E0 = ground state of each realization)."""
    out_e, out_s, out_e2 = [], [], []
    for E in spec:
        x = E - E[0]
        w = np.exp(-x[None, :] / T[:, None]); Z = w.sum(1)
        Em = (w * x[None, :]).sum(1) / Z
        E2 = (w * x[None, :] ** 2).sum(1) / Z
        out_e.append(Em); out_s.append(np.log(Z) + Em / T); out_e2.append(E2 - Em ** 2)
    return np.mean(out_e, 0), np.mean(out_s, 0), np.std(out_e, 0) / np.sqrt(len(spec)), np.mean(out_e2, 0)


def first_gap(E, tol=1e-9):
    """first gap above the (possibly degenerate) ground state."""
    x = E - E[0]
    return x[x > tol][0]


def fit_logZ(spec, N, fe_s, Tlo, Thi, nT=40):
    """quenched <log Z> minus the large-N extensive part N[s(T) - e(T)/T] (e measured from N e0),
    fitted to c0 + gamma log T - dE/T (Schwarzian one loop: gamma = 3/2)."""
    fe, fs, e0 = fe_s
    T = np.logspace(np.log10(Tlo), np.log10(Thi), nT)
    lz = []
    for E in spec:
        x = E - E[0]
        lz.append(-E[0] / T + np.log(np.exp(-x[None, :] / T[:, None]).sum(1)))
    lz = np.array(lz)
    R = lz.mean(0) - N * (fs(T) - (fe(T) + e0) / T)
    A = np.stack([np.ones_like(T), np.log(T), -1 / T], 1)
    coef, *_ = np.linalg.lstsq(A, R, rcond=None)
    # jackknife over realizations
    jk = []
    for r in range(len(spec)):
        Rr = np.delete(lz, r, 0).mean(0) - N * (fs(T) - (fe(T) + e0) / T)
        jk.append(np.linalg.lstsq(A, Rr, rcond=None)[0])
    jk = np.array(jk); err = np.sqrt((len(spec) - 1) * jk.var(0))
    rms = np.sqrt(np.mean((A @ coef - R) ** 2))
    c2 = np.linalg.lstsq(A[:, [0, 2]], R - 1.5 * np.log(T), rcond=None)[0]
    rms32 = np.sqrt(np.mean((A[:, [0, 2]] @ c2 - (R - 1.5 * np.log(T))) ** 2))
    fit_logZ.rms = (rms, rms32)
    return coef, err, np.mean([E[0] for E in spec]) - N * e0


if __name__ == "__main__":
    d = np.load("../figures/data_c_bulk_ed.npz")
    fes = largeN(); fe, fs, e0 = fes
    T = np.logspace(np.log10(0.002), np.log10(0.3), 90)
    res = {"T": T}
    print("check: large-N e0 =", e0, "(expected -0.04063); large-N (e-e0)/T^2 at T=0.002:", fe(0.002) / 0.002 ** 2,
          "Schwarzian 2 pi^2 alpha_S/cJ =", 2 * np.pi ** 2 * aS / cJ)
    Ns = sorted(int(k[1:]) for k in d.files)
    wins = [(0.01, 0.05), (0.02, 0.08)]
    gam = np.zeros((len(Ns), len(wins))); gerr = np.zeros_like(gam); dEf = np.zeros_like(gam); dE0 = np.zeros(len(Ns))
    for iN, N in enumerate(Ns):
        spec = d[f"E{N}"]
        C = N * aS / cJ
        Em, Sm, err, var = thermo(spec, T)
        y = Em / T
        res[f"y{N}"] = y; res[f"err{N}"] = err / T; res[f"ylN{N}"] = 1.5 + N * fe(T) / T; res[f"S{N}"] = Sm
        gaps = np.array([first_gap(E) for E in spec])
        print(f"N={N} R={len(spec)}  1/C={1/C:.3f}J  T_x={3/(4*np.pi**2*C):.3f}J  mean first gap={gaps.mean():.2e}J "
              f"(C*gap={C*gaps.mean():.1e})")
        for t in [0.005, 0.01, 0.02, 0.03, 0.05, 0.1]:
            i = np.argmin(abs(T - t))
            print(f"   T={T[i]:.4f}  (E-E0)/T={y[i]:.3f}+-{err[i]/T[i]:.3f}  largeN+3/2={res[f'ylN{N}'][i]:.3f}")
        for iw, (lo, hi) in enumerate(wins):
            c, e, de0 = fit_logZ(spec, N, fes, lo, hi)
            gam[iN, iw], gerr[iN, iw], dEf[iN, iw] = c[1], e[1], c[2]; dE0[iN] = de0
            print(f"   log Z fit {lo}<T<{hi}: gamma = {c[1]:.3f} +- {e[1]:.3f}  edge shift dE = {c[2]:.4f}  (<E0>-N e0 = {de0:.4f}); rms {fit_logZ.rms[0]:.4f}, with gamma=3/2 {fit_logZ.rms[1]:.4f}")
        print(f"   (E-E0)/T crosses 1 at T = {T[np.argmax(y > 1)]:.4f}")
        i1, i2 = np.argmin(abs(T - 0.02)), np.argmin(abs(T - 0.04))
        print(f"   peak of (E-E0)/T - N(e-e0)/T: {np.max(y - N*fe(T)/T):.3f} at T={T[np.argmax(y - N*fe(T)/T)]:.3f}")
    res.update(Ns=np.array(Ns), gam=gam, gerr=gerr, dEfit=dEf, dE0=dE0, wins=np.array(wins))
    np.savez("../figures/data_c_bulk_thermo.npz", **res)
