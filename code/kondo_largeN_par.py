"""Parallel version of the kondo_largeN.py scan: each (gamma, J, beta) is solved on its own core.
Usage: python kondo_largeN_par.py [workers]"""
import parallel_utils as pu
import sys, time
import numpy as np
GAMMAS = (1.0, 1.5, 2.0, 3.0); JS = (1.0, 2.0); BETAS = (100, 200, 400, 800, 1600)

def task(args):
    from kondo_largeN import solve
    gamma, J, beta = args
    g, Gt, Gw, Bt, d, it = solve(gamma, J, beta, M=2**15)
    return -Gt[len(Gt) // 2]

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else pu.ncores()
    tasks = [(g, J, b) for g in GAMMAS for J in JS for b in BETAS]
    t0 = time.time(); res = pu.pmap(task, tasks, workers=workers)
    print(f"{len(tasks)} solutions on {workers} workers in {time.time()-t0:.1f} s")
    i = 0
    for g in GAMMAS:
        for J in JS:
            r = np.array(res[i:i + len(BETAS)]); i += len(BETAS)
            sl = np.log(r[:-1] / r[1:]) / np.log(2)
            print(f"gamma={g} J={J}  local exponents {np.round(sl, 3)}  prediction {1/(1+g):.3f}")
