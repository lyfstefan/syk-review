import numpy as np
from scipy.optimize import brentq
from ysyk_solver import YSYK


def x_of(r):
    return brentq(lambda x: (1 / x - 2) / (1 + 1 / np.cos(np.pi * x)) - 2 * r, 1e-6, 0.5 - 1e-9)


out = {}
betas = [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
import sys
for r in [float(a) for a in sys.argv[1:]]:
    G = D = None; sp = None; rows = []
    for b in betas:
        M = 2**14 if b < 100 else (2**16 if b < 600 else 2**17)
        s = YSYK(b, ratio=r, M=M)
        if G is not None:
            x0 = sp.tau / sp.beta; x1 = s.tau / s.beta; G = np.interp(x1, x0, G); D = np.interp(x1, x0, D)
        G, D = s.solve(G0=G, D0=D, x=0.3, maxiter=30000); sp = s
        rows.append((b, G[s.M // 2], D[s.M // 2], s.mass2(), s.iters))
        print(r, rows[-1], flush=True)
    out[f"r{r}"] = np.array(rows); out[f"x{r}"] = x_of(r)
    print("x", r, x_of(r), flush=True)
np.savez("../figures/data_ysyk_%s.npz" % "_".join(sys.argv[1:]), **out)
