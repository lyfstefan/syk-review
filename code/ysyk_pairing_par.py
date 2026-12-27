"""Parallel version of ysyk_pairing.py: one annealing chain (fixed M) per core.
Usage: python ysyk_pairing_par.py [workers]"""
import parallel_utils as pu
import sys, time
import numpy as np
N = 100; MS = [4, 6, 8, 10, 12, 14]; BETAS = [4, 8, 16, 32, 64, 128, 256, 512]

def chain(Mflav):
    from ysyk_solver import YSYK
    from ysyk_pairing import lam_max
    r = Mflav / N; G = D = None; sp = None; rows = []
    for b in BETAS:
        Mg = 2**14 if b < 100 else 2**16
        s = YSYK(b, ratio=r, M=Mg)
        if G is not None:
            x0 = sp.tau / sp.beta; x1 = s.tau / s.beta; G = np.interp(x1, x0, G); D = np.interp(x1, x0, D)
        G, D = s.solve(G0=G, D0=D, x=0.3, maxiter=30000); sp = s
        ncut = int(min(Mg // 2 - 1, max(64, 4 * b)))
        rows.append((b, lam_max(s, Mflav, ncut), s.iters))
    return np.array(rows)

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else pu.ncores()
    t0 = time.time(); res = pu.pmap(chain, MS, workers=workers)
    print(f"{len(MS)} chains on {workers} workers in {time.time()-t0:.1f} s")
    for M, r in zip(MS, res): print(M, np.round(r[:, 1], 4))
    np.savez("../figures/data_ysyk_pairing_par.npz", **{f"M{M}": r for M, r in zip(MS, res)})
