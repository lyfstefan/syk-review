"""Connected spectral form factor of H = H_4 + kappa H_2 (one parity block, J = 1) at several kappa.

Each spectrum is unfolded with a polynomial fit (degree 11) to its own cumulative level count, the middle half of the levels is kept,
and K(tau) = (<|Z(tau)|^2> - |<Z(tau)>|^2) / n_lev with Z(tau) = sum_n exp(2 pi i e_n tau), tau = t / t_H.
Checks printed: K(tau) of the smallest kappa against the GUE form factor min(tau, 1); K of the largest kappa against Poisson (K = 1).
Thouless time: smallest tau_Th such that |K(tau) - min(tau,1)| < 0.1 * min(tau,1) for all tau in [tau_Th, 1].
Usage: python c_fock_sff.py N R    -> ../figures/data_c_fock_sff_N<N>.npz
"""
import sys
import parallel_utils as pu
import numpy as np

KAPS = np.array([0.5, 2.0, 4.0, 6.0, 10.0, 20.0, 200.0])
TAUS = np.concatenate([np.geomspace(0.004, 0.1, 30, endpoint=False), np.linspace(0.1, 2.0, 96)])


def unfold(E, deg=11):
    E = np.sort(E); n = np.arange(1, len(E) + 1)
    x = (E - E.mean()) / E.std()
    return np.polyval(np.polyfit(x, n, deg), x)


def one(task):
    N, seed = task
    import c_fock_lib as L
    from ed_syk import SYKED
    rng = np.random.default_rng(seed)
    ed = SYKED(N, 4)
    H4 = L.h4_block(ed, rng, 0); eps = L.sample_eps(N, rng); Ed, _ = L.fock_energies(eps, 0, N)
    D = len(Ed); idx = np.arange(D)
    Z = np.zeros((len(KAPS), len(TAUS)), dtype=complex)
    for ik, kap in enumerate(KAPS):
        H4[idx, idx] += kap * Ed
        e = unfold(np.linalg.eigvalsh(H4))
        H4[idx, idx] -= kap * Ed
        sel = e[D // 4: 3 * D // 4]
        Z[ik] = np.exp(2j * np.pi * np.outer(TAUS, sel)).sum(1)
    return Z, len(sel)


def thouless(K, tol=0.1):
    g = np.minimum(TAUS, 1.0); m = TAUS <= 1.0
    bad = np.where(m & (np.abs(K - g) > tol * g))[0]
    return TAUS[bad[-1] + 1] if len(bad) else TAUS[0]


if __name__ == "__main__":
    N, R = int(sys.argv[1]), int(sys.argv[2])
    res = pu.pmap(one, [(N, 77000 + 100 * N + s) for s in range(R)], workers=2)
    Z = np.array([r[0] for r in res]); nl = res[0][1]
    K = (np.mean(np.abs(Z) ** 2, 0) - np.abs(Z.mean(0)) ** 2) / nl
    dK = np.std(np.abs(Z) ** 2, 0) / np.sqrt(R) / nl
    tTh = np.array([thouless(k) for k in K])
    np.savez("../figures/data_c_fock_sff_N%d.npz" % N, tau=TAUS, kappa=KAPS, K=K, dK=dK, tTh=tTh, nlev=nl, R=R)
    g = np.minimum(TAUS, 1)
    sel = (TAUS > 0.2) & (TAUS < 0.9)
    print("N=%d R=%d nlev=%d" % (N, R, nl))
    for ik, kap in enumerate(KAPS):
        print(" kappa=%6.1f  mean K/GUE on [0.2,0.9] = %.3f   K(tau>1.2) = %.3f   tau_Th = %.3f"
              % (kap, np.mean(K[ik, sel] / g[sel]), K[ik, TAUS > 1.2].mean(), tTh[ik]))
    print(" checks: smallest kappa K/GUE -> 1 ; largest kappa K -> 1 (Poisson) at all tau: K(tau<0.2) = %.3f"
          % K[-1, (TAUS > 0.02) & (TAUS < 0.2)].mean())


def thouless_robust(K, dK, tol=0.2, tmax=0.9):
    """smallest tau_Th with K(tau) <= (1+tol) tau + 2 dK(tau) for all tau in [tau_Th, tmax] (excess over the GUE ramp only)"""
    m = TAUS <= tmax
    bad = np.where(m & (K > (1 + tol) * TAUS + 2 * dK))[0]
    return TAUS[bad[-1] + 1] if len(bad) else TAUS[0]


def post(N):
    """re-analyse a saved run: robust Thouless time (the first criterion is dominated by noise near tau = 1)"""
    d = np.load("../figures/data_c_fock_sff_N%d.npz" % N)
    tTh = np.array([thouless_robust(k, dk) for k, dk in zip(d["K"], d["dK"])])
    out = dict(d); out["tTh2"] = tTh
    np.savez("../figures/data_c_fock_sff_N%d.npz" % N, **out)
    for k, t in zip(d["kappa"], tTh):
        print(" kappa=%6.1f  tau_Th (K <= 1.2 tau + 2 dK up to tau=0.9) = %.3f" % (k, t))


def post_pred(N):
    """golden-rule estimate tau_Th = (2 pi / Gamma) / t_H = 1 / (Gamma rho), rho = D / (sqrt(2 pi) sigma) at the band centre,
    Gamma = 2 pi (V4^2 nu4 + V2^2 nu2) with nu_d measured in c_fock_scan (same N)"""
    import c_fock_analysis as A
    d = np.load("../figures/data_c_fock_sff_N%d.npz" % N); sc = A.dat[N]
    n, V4, V2, K2, K4, s4, s2 = A.consts(N); D = 2 ** (n - 1)
    for k, t in zip(d["kappa"], d["tTh2"]):
        G = 2 * np.pi * (V4**2 * sc["nu4_mid"].mean() + V2**2 * sc["nu2_mid"].mean()) / k
        rho = D / (np.sqrt(2 * np.pi) * np.sqrt(s2**2 * k**2 + s4))
        print(" kappa=%6.1f  tau_Th measured %.3f   1/(Gamma rho) = %.3f   Gamma/kappa = %.3f" % (k, t, 1 / (G * rho), G / k))
