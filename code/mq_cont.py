import numpy as np
from mq_solver import anneal, gap_from, MQSolver, regrid
G, s = anneal(0.02, [20., 50., 100., 200., 400., 700.], M=2**16)
print(0.02, gap_from(G, s, 0.15, 0.3), flush=True)
for mu in [0.015, 0.01, 0.007]:
    s2 = MQSolver(700., mu, M=2**16); G = s2.solve(G0=G, tol=1e-9); s = s2
    print(mu, "b700", gap_from(G, s, 0.15, 0.3), gap_from(G, s, 0.2, 0.35), abs(G[0, 1][0]), flush=True)
    s2 = MQSolver(1000., mu, M=2**16); Gb = s2.solve(G0=regrid(G, s, s2), tol=1e-9)
    print(mu, "b1000", gap_from(Gb, s2, 0.15, 0.3), gap_from(Gb, s2, 0.2, 0.35), abs(Gb[0, 1][0]), flush=True)
