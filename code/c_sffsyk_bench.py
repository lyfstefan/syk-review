"""Timing of one parity block (build + eigvalsh) for chapter c_sffsyk.  usage: python c_sffsyk_bench.py N [c64]"""
import sys, time, resource
import numpy as np
import scipy.linalg as sl
from c_sffsyk_lib import SectorH

if __name__ == "__main__":
    N = int(sys.argv[1]); dt = np.complex64 if (len(sys.argv) > 2 and sys.argv[2] == "c64") else np.complex128
    t0 = time.time(); sh = SectorH(N, sector=0, dtype=dt); t1 = time.time()
    J = sh.draw(np.random.default_rng(1)); H = sh.build(J); t2 = time.time()
    E = sl.eigvalsh(H, overwrite_a=True, check_finite=False, driver="evr"); t3 = time.time()
    print(f"N={N} D={sh.D} {dt.__name__}: setup {t1-t0:.1f}s build {t2-t1:.1f}s eigvalsh {t3-t2:.1f}s "
          f"maxRSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB; check {np.mean(E**2)/(np.sum(J**2)/16):.12f}")
