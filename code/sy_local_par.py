"""Parallel version of sy_local.py: one temperature per core."""
import parallel_utils as pu
import sys, time
import numpy as np
BJS = (50, 100, 200, 400, 800, 1600, 3200)

def task(bJ):
    from sd_solver import SYKSolver
    M = 2**15 if bJ <= 800 else 2**17
    s = SYKSolver(beta=bJ, q=4, J=1.0, M=M); s.solve(tol=1e-12)
    G = s.Gtau
    return bJ, bJ * G[M // 2 - 1: M // 2 + 1].mean() ** 2, np.sum(G**2) * s.dtau

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else pu.ncores()
    t0 = time.time(); res = np.array(pu.pmap(task, BJS, workers=workers))
    print(f"{len(BJS)} temperatures on {workers} workers in {time.time()-t0:.1f} s")
    for bJ, a, c in res: print(f"beta J={bJ:5.0f}  beta J G(beta/2)^2={a:.5f}  chi0/M={c:.5f}")
    print("d chi0/d log(beta J):", np.round(np.diff(res[:, 2]) / np.diff(np.log(res[:, 0])), 4), " 1/sqrt(pi)=0.5642")
