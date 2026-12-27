"""Parallel version of nonherm_scan.py (complex spacing ratios of non-Hermitian SYK).
Usage: python nonherm_scan_par.py [workers]"""
import parallel_utils as pu
import sys, time
import numpy as np
SIZES = ((12, 60), (14, 30), (16, 16), (18, 8), (20, 4), (22, 2))
_ed = {}

def task(args):
    from ed_syk import SYKED
    from sparse_nonherm import zstats
    N, seed = args
    if N not in _ed: _ed[N] = SYKED(N)
    ed = _ed[N]; rng = np.random.default_rng(seed); n = len(ed.terms)
    Js = (rng.normal(size=n) + 1j * rng.normal(size=n)) * np.sqrt(ed.var / 2)
    lam = np.linalg.eigvals(ed.hamiltonian_block(Js, 0))
    if N % 8 == 4:                                   # remove one member of each Kramers pair
        lam = np.sort_complex(lam)[::2]
    return zstats(lam)

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else pu.ncores()
    ss = np.random.SeedSequence(3)
    tasks = [(N, int(s.generate_state(1)[0])) for N, R in SIZES for s in ss.spawn(R)]
    t0 = time.time(); res = np.array(pu.pmap(task, tasks, workers=workers))
    print(f"{len(tasks)} diagonalizations on {workers} workers in {time.time()-t0:.1f} s")
    i = 0
    for N, R in SIZES:
        print(N, N % 8, "<|z|>, <cos theta> =", np.round(res[i:i + R].mean(axis=0), 4)); i += R
