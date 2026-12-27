"""Exact diagonalization of H = H_4 + kappa H_2 in the Fock basis of H_2 (one parity block, J = 1).

For every realization (independent J_ijkl and eps_k) and every kappa:
  r_mid   mean spacing ratio in the middle half of the spectrum,       r_b    the same in 16 energy-quantile bins
  S2_mid  mean of -log IPR over the middle half (typical),             lnI_b  mean log IPR per bin
  I_mid   mean IPR over the middle half,                               I_b    mean IPR per bin
  F_mid   eigenstate-to-eigenstate fluctuation of the occupations,
          F = (1/n) sum_k <(z_{a+1,k} - z_{a,k})^2> / 2,  z_{a,k} = <a| 1 - 2 n_k |a>   (1 for Fock states, 1/D for random vectors)
  M       infinite-time memory of the initial occupations averaged over all Fock states, (1/(n D)) sum_{a,k} z_{a,k}^2
  E_b     mean energy per bin;  nu4_b, nu2_b, nu4_mid, nu2_mid: density of directly coupled Fock states (kappa = 1 units)

Usage:  python c_fock_scan.py N R [vals]      (vals: eigenvalues only, for N = 28)
Output: ../figures/data_c_fock_scan_N<N>.npz
Checks printed: <r> at the smallest kappa against GUE (0.5996) and at the largest against Poisson (0.3863); D*IPR/2 -> 1 at small kappa.
"""
import sys
import parallel_utils as pu
import numpy as np

NB = 16
KAPPAS = {
    "full": np.array([0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 80, 120, 200.0]),
    26: np.array([0.1, 0.5, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 30, 40, 80.0]),
    28: np.array([6, 10, 15, 25, 40.0]),
}


def one(task):
    N, seed, kappas, vecs = task
    import c_fock_lib as L
    from ed_syk import SYKED
    rng = np.random.default_rng(seed)
    ed = SYKED(N, 4); n = N // 2
    H4 = L.h4_block(ed, rng, 0)
    eps = L.sample_eps(N, rng)
    Ed, bits = L.fock_energies(eps, 0, N)
    D = len(Ed); lo, hi = D // 4, 3 * D // 4
    S = 1 - 2 * bits
    out = {k: np.zeros(len(kappas)) for k in ("r_mid", "S2_mid", "I_mid", "F_mid", "M")}
    out.update({k: np.zeros((len(kappas), NB)) for k in ("r_b", "lnI_b", "I_b", "F_b", "E_b")})
    idx = np.arange(D)
    for ik, kap in enumerate(kappas):
        H4[idx, idx] += kap * Ed
        if vecs:
            E, V = np.linalg.eigh(H4)
        else:
            E = np.linalg.eigvalsh(H4)
        H4[idx, idx] -= kap * Ed
        r = L.ratios(E)                                   # r[i] <-> level i+1
        out["r_mid"][ik] = r[lo:hi].mean()
        for b in range(NB):
            a0, a1 = (b * D) // NB, ((b + 1) * D) // NB
            out["r_b"][ik, b] = r[max(a0 - 1, 0):min(a1 - 1, D - 2)].mean()
            out["E_b"][ik, b] = E[a0:a1].mean()
        if vecs:
            P = np.abs(V) ** 2; del V
            ipr = (P ** 2).sum(0)
            z = P.T @ S                                   # D x n
            f = 0.5 * ((z[1:] - z[:-1]) ** 2).mean(1)
            out["S2_mid"][ik] = -np.log(ipr[lo:hi]).mean(); out["I_mid"][ik] = ipr[lo:hi].mean()
            out["F_mid"][ik] = f[lo:hi].mean(); out["M"][ik] = (z ** 2).mean()
            for b in range(NB):
                a0, a1 = (b * D) // NB, ((b + 1) * D) // NB
                out["lnI_b"][ik, b] = np.log(ipr[a0:a1]).mean(); out["I_b"][ik, b] = ipr[a0:a1].mean()
                out["F_b"][ik, b] = f[a0:min(a1, D - 1)].mean()
            del P
    out["nu4_b"], out["nu4_mid"] = L.nu_coupled(eps, bits, Ed, d=4, nq=NB)
    out["nu2_b"], out["nu2_mid"] = L.nu_coupled(eps, bits, Ed, d=2, nq=NB)
    out["eps"] = eps
    return out


if __name__ == "__main__":
    N = int(sys.argv[1]); R = int(sys.argv[2]); vecs = not (len(sys.argv) > 3 and sys.argv[3] == "vals")
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    kappas = KAPPAS.get(N, KAPPAS["full"])
    tasks = [(N, 1000 * N + s, kappas, vecs) for s in range(R)]
    res = pu.pmap(one, tasks, workers=workers)
    data = {k: np.array([r[k] for r in res]) for k in res[0]}
    data["kappa"] = kappas
    np.savez("../figures/data_c_fock_scan_N%d.npz" % N, **data)
    D = 2 ** (N // 2 - 1)
    print("N=%d D=%d R=%d" % (N, D, R))
    print(" kappa  ", np.round(kappas, 2))
    print(" <r>    ", np.round(data["r_mid"].mean(0), 4))
    print(" err    ", np.round(data["r_mid"].std(0) / np.sqrt(R), 4))
    if vecs:
        print(" S2     ", np.round(data["S2_mid"].mean(0), 3), " log(D/2) = %.3f" % np.log(D / 2))
        print(" D*I/2  ", np.round(D * data["I_mid"].mean(0) / 2, 3))
        print(" F      ", np.round(data["F_mid"].mean(0), 5), " 1/D = %.5f" % (1 / D))
        print(" M      ", np.round(data["M"].mean(0), 5))
    print(" checks: <r>(kappa_min) - GUE = %+.4f, <r>(kappa_max) - Poisson = %+.4f; <eps^2> = %.4f (large N: 1)"
          % (data["r_mid"].mean(0)[0] - 0.5996, data["r_mid"].mean(0)[-1] - 0.3863, (data["eps"] ** 2).mean()))
