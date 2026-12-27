"""Level-spacing ratios of Majorana SYK (q=4) inside each parity sector, middle half and lowest 4% of levels.
Expected: GOE 0.5307 (N = 0 mod 8), GSE 0.6744 (N = 4 mod 8, Kramers pairs removed).  Spin models: c_glass_analysis.py.
"""
import sys
import numpy as np
from c_glass_lib import Model
from c_glass_analysis import rstat

if __name__ == "__main__":
    for n, ns in ((8, 300), (10, 100), (12, 20)):
        m = Model("syk", n, 4)
        rng = np.random.default_rng(700 + n)
        secs = m.sectors()
        rm, rl = [], []
        for s in range(ns):
            H, _ = m.hamiltonian(rng)
            for sec in secs:
                e = np.linalg.eigvalsh(H[np.ix_(sec, sec)])
                rm.append(rstat(e, 0.25, 0.75)); rl.append(rstat(e, 0.0, 0.04))
        rm, rl = np.concatenate(rm), np.concatenate(rl)
        print(f"SYK N={2*n}: <r> middle half = {rm.mean():.4f}+-{rm.std()/np.sqrt(len(rm)):.4f}   lowest 4% = {rl.mean():.4f}+-{rl.std()/np.sqrt(len(rl)):.4f}", flush=True)
