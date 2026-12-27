"""Exact diagonalization of parity blocks of q=4 Majorana SYK for the chapter c_sffsyk.

usage:  python c_sffsyk_ed.py N NREAL SEED WORKERS SECTORS [k_sparse] [c64]
  SECTORS = 'even' or 'both';  k_sparse > 0 keeps each coupling with probability p = k N / C(N,4)
  (variance rescaled by 1/p so that <Tr H^2> is unchanged; Xu-Susskind-Su-Swingle sparse SYK).
Writes ../figures/data_c_sffsyk_spec_N{N}[_k{k}]_s{SEED}.npz with
  E0 (R x D, float32 sorted eigenvalues of the even block), E1 (odd block, if 'both'),
  sumJ2 (R,) = sum_I J_I^2 (so Tr_block H^2 / D = sumJ2/16 exactly for N > 8: printed check).
Each worker builds the block structure once and loops over its realizations.
"""
import parallel_utils as pu
import sys, time
import numpy as np
import scipy.linalg as sl
from math import comb


PARTS = "../runs/c_sffsyk_parts"


def run_chunk(task):
    N, seeds, sectors, k, c64, ichunk, tag = task
    import os
    os.makedirs(PARTS, exist_ok=True)
    pfn = f"{PARTS}/N{N}{tag}_chunk{ichunk}.npz"
    if os.path.exists(pfn):                       # resume: chunk already done in an interrupted run
        dd = np.load(pfn)
        return [dd[f"E{i}"] for i in range(len(sectors))], dd["sJ2"], float(dd["err"])
    from c_sffsyk_lib import SectorH
    dt = np.complex64 if c64 else np.complex128
    shs = [SectorH(N, sector=s, dtype=dt) for s in sectors]
    p = k * N / comb(N, 4) if k > 0 else 1.0
    outE = [[] for _ in sectors]; sJ2 = []; err = 0.0
    for sd in seeds:
        rng = np.random.default_rng(sd)
        if k > 0:
            mask = rng.random(shs[0].nterms) < p
            J = shs[0].draw(rng, mask=mask, scale=1 / np.sqrt(p))
        else:
            J = shs[0].draw(rng)
        sJ2.append(np.sum(J ** 2))
        for i, sh in enumerate(shs):
            H = sh.build(J)
            E = sl.eigvalsh(H, overwrite_a=True, check_finite=False, driver="evr").astype(np.float64)
            err = max(err, abs(np.mean(E ** 2) - sJ2[-1] / 16) / (sJ2[-1] / 16))
            outE[i].append(E.astype(np.float32))
            del H
    res = [np.array(e) for e in outE]
    np.savez(pfn, sJ2=np.array(sJ2), err=err, **{f"E{i}": e for i, e in enumerate(res)})
    return res, np.array(sJ2), err


if __name__ == "__main__":
    N, R, seed, W = map(int, sys.argv[1:5])
    sectors = (0, 1) if sys.argv[5] == "both" else (0,)
    k = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    c64 = len(sys.argv) > 7 and sys.argv[7] == "c64"
    seeds = [seed * 1000003 + r for r in range(R)]
    tag = (f"_k{k:g}" if k > 0 else "") + f"_s{seed}"
    nchunk = max(W, min(R, 8 * W))
    tasks = [(N, seeds[i::nchunk], sectors, k, c64, i, tag) for i in range(nchunk)]
    t0 = time.time()
    res = pu.pmap(run_chunk, tasks, workers=W)
    E = [np.concatenate([r[0][i] for r in res]) for i in range(len(sectors))]
    sJ2 = np.concatenate([r[1] for r in res])
    err = max(r[2] for r in res)
    tag = f"_k{k:g}" if k > 0 else ""
    out = {"N": N, "sumJ2": sJ2, "k": k}
    for i, s in enumerate(sectors):
        out[f"E{s}"] = E[i]
    fn = f"../figures/data_c_sffsyk_spec_N{N}{tag}_s{seed}.npz"
    np.savez(fn, **out)
    M = comb(N, 4)
    print(f"N={N} R={len(sJ2)} D={E[0].shape[1]} sectors={sectors} k={k}  time {time.time()-t0:.0f}s -> {fn}")
    print(f"  check Tr_block H^2/D = sum J^2/16: max rel. error {err:.2e}")
    var = 6.0 / N ** 3
    print(f"  <sum J^2> = {sJ2.mean():.5f}  (exact M var = {M*var:.5f});  "
          f"rel. var of sum J^2 = {sJ2.var()/sJ2.mean()**2:.3e}  (exact 2/M = {2/M:.3e}; sparse (3-p)/(pM) = "
          f"{((3-k*N/M)/(k*N) if k>0 else float('nan')):.3e})")
