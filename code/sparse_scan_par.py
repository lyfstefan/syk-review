"""Parallel version of sparse_scan.py: every (N, k, realization) is an independent task.
Usage: python sparse_scan_par.py [workers]"""
import parallel_utils as pu
import sys, time
import numpy as np

KS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
SIZES = ((16, 200), (20, 60), (22, 30), (24, 8))
_ed = {}

def task(args):
    from ed_syk import SYKED
    from sparse_scan import rtilde
    N, k, seed = args
    if N not in _ed: _ed[N] = SYKED(N)
    ed = _ed[N]; rng = np.random.default_rng(seed); nterm = len(ed.terms)
    p = min(1.0, k * N / nterm); keep = rng.random(nterm) < p
    Js = np.where(keep, rng.normal(scale=np.sqrt(ed.var / p), size=nterm), 0.0)
    H = ed.hamiltonian_block(Js, 0); H = H.real if np.allclose(H.imag, 0) else H
    E = np.linalg.eigvalsh(H)
    if N % 8 == 4: E = E[::2]
    D = len(E)
    return rtilde(E[D // 4: 3 * D // 4])

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else pu.ncores()
    ss = np.random.SeedSequence(7)
    tasks = [(N, k, int(s.generate_state(1)[0])) for N, R in SIZES for k in KS for s in ss.spawn(R)]
    # largest problems first for load balance
    order = sorted(range(len(tasks)), key=lambda i: -tasks[i][0])
    t0 = time.time()
    res = pu.pmap(task, [tasks[i] for i in order], workers=workers)
    out = np.empty(len(tasks)); out[order] = res
    print(f"{len(tasks)} diagonalizations on {workers} workers in {time.time()-t0:.1f} s")
    i = 0; save = {}
    for N, R in SIZES:
        rows = []
        for k in KS:
            v = out[i:i + R]; i += R
            rows.append((v.mean(), v.std() / np.sqrt(R)))
            print(N, k, round(v.mean(), 4), round(v.std() / np.sqrt(R), 4))
        save[f"r{N}"] = np.array(rows)
    np.savez("../figures/data_sparse_par.npz", ks=np.array(KS), **save)
