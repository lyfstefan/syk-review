"""Helpers for running independent tasks on all cores.

Import this module BEFORE numpy in a script: it pins every worker's BLAS to one thread, so that
16 processes x 1 thread do not oversubscribe the machine (which is what stalls parallel ED jobs).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

def ncores():
    return os.cpu_count() or 1

def pmap(fn, tasks, workers=None, chunksize=1):
    """Ordered parallel map over a list of picklable tasks."""
    workers = workers or ncores()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        return list(ex.map(fn, tasks, chunksize=chunksize))
