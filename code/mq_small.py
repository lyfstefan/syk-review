import numpy as np
from mq_solver import anneal, gap_from
out = []
for mu in [0.03, 0.02, 0.01]:
    G, s = anneal(mu, [20., 50., 100., 200., 400., 700.], M=2**16)
    out.append((mu, gap_from(G, s, 0.15, 0.3), gap_from(G, s, 0.2, 0.35), abs(G[0, 1][0])))
    print(out[-1], flush=True)
np.save("../figures/data_mq_small.npy", np.array(out))
