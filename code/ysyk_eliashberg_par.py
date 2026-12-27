"""Parallel cold-start scan of the nonlinear Eliashberg equations (ysyk_eliashberg.py): one temperature per core.
Usage: python ysyk_eliashberg_par.py [workers]"""
import parallel_utils as pu
import sys, time
import numpy as np
TS = [0.05, 0.03, 0.02, 0.016, 0.015, 0.0145, 0.0143, 0.014, 0.0133, 0.0125, 0.0111, 0.01, 0.0083, 0.0067, 0.005, 0.0033]

def task(T):
    from ysyk_eliashberg import solve_sc
    beta = 1 / T; Mg = 2**14 if beta <= 150 else 2**16
    r = solve_sc(beta, Mg=Mg, seed=1e-4, maxiter=300000, x=0.5)
    return (T, r['gap'], r['Z0'], r['it'], r['d'])

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else pu.ncores()
    t0 = time.time(); res = pu.pmap(task, TS, workers=workers)
    print(f"{len(TS)} temperatures on {workers} workers in {time.time()-t0:.1f} s")
    for T, gap, Z, it, d in res: print(f"T={T:.4f}  Delta={gap:.4e}  Z={Z:.3f}  iters={it}  residual={d:.1e}")
