"""Spectra of complex SYK (q=4, J=1), particle-hole symmetric (antisymmetrized) form, in every charge sector, for n = 10, 12, 14 complex fermions, many realizations.
Saves ../figures/data_csyk_sectorsA.npz with the sorted eigenvalues per (n, realization, Nf)."""
import parallel_utils as pu
import sys, time
import numpy as np

SIZES = ((10, 160), (12, 48), (14, 16))

def task(args):
    from csyk_sector import couplings, sector, antisym_terms
    n, seed = args
    rng = np.random.default_rng(seed)
    pairs, Jm = couplings(n, rng); at = antisym_terms(n, pairs, Jm)
    return n, [np.linalg.eigvalsh(sector(n, Nf, pairs, Jm, at)[0]) for Nf in range(n + 1)]

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else pu.ncores()
    ss = np.random.SeedSequence(19)
    tasks = [(n, int(s.generate_state(1)[0])) for n, R in SIZES for s in ss.spawn(R)]
    tasks.sort(key=lambda t: -t[0])
    t0 = time.time(); res = pu.pmap(task, tasks, workers=workers)
    print(f"{len(tasks)} realizations in {time.time()-t0:.0f} s", flush=True)
    out = {}
    for n, R in SIZES:
        spec = [r[1] for r in res if r[0] == n]
        for Nf in range(n + 1):
            out[f"n{n}_N{Nf}"] = np.array([sp[Nf] for sp in spec])
    np.savez_compressed("../figures/data_csyk_sectorsA.npz", **out)
