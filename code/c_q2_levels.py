"""q=2 chapter, part 2: many-body spectrum E_s = (1/2) sum_k s_k eps_k built from the single-particle levels.

  (a) mean spacing ratio in one parity sector, N = 8..48 (Poisson: 2 log 2 - 1 = 0.3863), and its distribution at N = 40
  (b) spacing ratio of the single-particle levels with larger statistics (GUE: 0.5996)
  (c) many-body density of states at N = 40: histogram versus the Gaussian of exact variance and versus the
      saddle-point density exp[S(E)]/sqrt(2 pi <dE^2>) of the same realization; fourth moment versus 3 - 8/N
  (d) low-energy edge: integrated number of states versus the free-fermion (Cardy / Hardy-Ramanujan) growth
Checks: number of levels 2^(N/2-1) per sector; sum of E^2 over the spectrum equals 2^(N/2) sum_k eps_k^2/4.
Writes ../figures/data_c_q2_levels.npz
"""
import numpy as np
import c_q2_lib as L

rng = np.random.default_rng(5)


def manybody(eps):
    """All many-body energies split by the parity of the number of occupied modes."""
    e = np.array([-0.5 * eps[0]]); o = np.array([0.5 * eps[0]])
    for x in eps[1:]:
        e, o = np.concatenate([e - 0.5 * x, o + 0.5 * x]), np.concatenate([o - 0.5 * x, e + 0.5 * x])
    return e, o


def ratios(E, frac=0.5):
    E = np.sort(E); n = len(E)
    E = E[int(n * (1 - frac) / 2): int(n * (1 + frac) / 2)]
    s = np.diff(E)
    return np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])


if __name__ == "__main__":
    out = {}
    # ---------------- (a) spacing ratio versus N
    print("(a) many-body spacing ratio, even sector, middle half of the levels")
    Ns = [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]
    nsamp = [4000, 2000, 1000, 400, 200, 100, 50, 24, 12, 6, 3]
    rmean, rerr, H40 = [], [], []
    for N, ns in zip(Ns, nsamp):
        means = []
        for _ in range(ns):
            eps = L.levels(N, rng)
            e, o = manybody(eps)
            assert len(e) == 2 ** (N // 2 - 1)
            rr = ratios(e); means.append(rr.mean())
            if N == 40:
                H40.append(np.histogram(rr, bins=20, range=(0, 1), density=True)[0])
        means = np.array(means)
        rmean.append(means.mean()); rerr.append(means.std() / np.sqrt(ns))
        print(f"  N={N:3d}  D_sector={2**(N//2-1):9d}  samples={ns:5d}   <r> = {means.mean():.5f} +- {means.std()/np.sqrt(ns):.5f}")
    print(f"  Poisson 2 log 2 - 1 = {2*np.log(2)-1:.5f}")
    out.update(Ns=np.array(Ns), rmean=np.array(rmean), rerr=np.array(rerr))
    # distribution at N = 40, averaged over the realizations (a single realization is not self-averaging, see text)
    H40 = np.array(H40); ed = np.linspace(0, 1, 21); c = 0.5 * (ed[1:] + ed[:-1])
    h = H40.mean(0); pois = 2 / ((1 + ed[:-1]) * (1 + ed[1:])) * 1.0
    print(f"  N=40 distribution, {len(H40)} realizations, 20 bins: max |P - Poisson| = {abs(h-pois).max():.4f}; "
          f"largest error bar {(H40.std(0)/np.sqrt(len(H40))).max():.4f}; rms scatter of one realization in the first bin {H40.std(0)[0]:.3f}")
    eps = L.levels(40, rng); e, o = manybody(eps)
    # check of the sum rule on this realization
    allE = np.concatenate([e, o])
    print(f"  sum rule: mean E^2 = {np.mean(allE**2):.10f},  sum eps^2/4 = {np.sum(eps**2)/4:.10f};  ensemble value (N-1)/8 = {39/8}")
    out.update(r40_hist=h, r40_c=c, r40_err=H40.std(0) / np.sqrt(len(H40)))

    # ---------------- (b) single-particle levels
    N = 1000; rs = []
    for _ in range(300):
        x = L.levels(N, rng); x = x[N // 8: 3 * N // 8]
        s = np.diff(x); rs.append(np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1]))
    means = np.array([r.mean() for r in rs]); rs = np.concatenate(rs)
    print(f"(b) single-particle spacing ratio, N=1000, 300 samples: <r> = {means.mean():.4f} +- {means.std()/np.sqrt(len(means)):.4f}"
          "   (GUE 0.5996, GOE 0.5307)")
    hs, eds = np.histogram(rs, bins=40, range=(0, 1), density=True)
    out.update(rsp_hist=hs, rsp_mean=means.mean(), rsp_err=means.std() / np.sqrt(len(means)))

    # ---------------- (c) density of states at N = 40
    N = 40
    var = np.sum(eps ** 2) / 4
    kurt = np.mean(allE ** 4) / np.mean(allE ** 2) ** 2
    print(f"(c) N=40 realization: m4/m2^2 = {kurt:.5f};  3 - 2 sum eps^4/(sum eps^2)^2 = {3-2*np.sum(eps**4)/np.sum(eps**2)**2:.5f};  3 - 8/N = {3-8/N:.5f}")
    Nq = np.array([8, 16, 40, 100])
    print("    ensemble formula 2 + (N^2-9N+16)/(N(N-1)) for N = 8,16,40,100:", np.round(2 + (Nq**2 - 9*Nq + 16) / (Nq * (Nq - 1)), 5), " vs 3-8/N:", np.round(3 - 8 / Nq, 5))
    E0 = -0.5 * eps.sum()
    hd, edd = np.histogram(allE, bins=160, range=(E0, -E0))
    cd = 0.5 * (edd[1:] + edd[:-1]); dens = hd / (edd[1] - edd[0])
    gauss = 2 ** (N // 2) * np.exp(-cd ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)
    beta = np.concatenate([-np.logspace(2.5, -3, 300), [0.0], np.logspace(-3, 2.5, 300)])
    x = beta[:, None] * eps[None, :] / 2
    logZ = (np.abs(x) + np.log1p(np.exp(-2 * np.abs(x)))).sum(1)
    Eb = -(0.5 * eps[None, :] * np.tanh(x)).sum(1)
    varb = (0.25 * eps[None, :] ** 2 / np.cosh(x) ** 2).sum(1)
    Sb = logZ + beta * Eb
    saddle = np.exp(Sb) / np.sqrt(2 * np.pi * varb)
    # compare at a few energies
    for frac in (0.0, 0.5, 0.8, 0.9):
        Et = frac * E0
        i = np.argmin(abs(cd - Et)); j = np.argmin(abs(Eb - cd[i]))
        print(f"    E/E0 = {cd[i]/E0:.3f}: histogram {dens[i]:.4e}   saddle {saddle[j]:.4e}   Gaussian {gauss[i]:.4e}")
    out.update(dos_E=cd, dos=dens, dos_gauss=gauss, dos_Eb=Eb, dos_saddle=saddle, dos_E0=E0, dos_var=var)

    # ---------------- (d) low-energy edge
    srt = np.sort(allE) - E0
    print("(d) N=40: lowest excitation energies (units J):", np.round(srt[1:6], 4), "  smallest eps_k:", np.round(eps[:3], 4), " pi J/N =", round(np.pi / N, 4))
    for dE in (0.5, 1.0, 2.0, 4.0):
        cnt = np.searchsorted(srt, dE)
        print(f"    states below E0 + {dE}: {cnt:8d};  log = {np.log(cnt):.3f};  sqrt(pi N dE/3) = {np.sqrt(np.pi*N*dE/3):.3f}")
    np.savez("../figures/data_c_q2_levels.npz", **out)
