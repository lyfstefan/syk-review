import numpy as np, time
from kb_quench import run, energy
from kb_equil import T_of_energy
out = {}
for eps, tmax in [(1.0, 30.0), (0.5, 40.0), (0.25, 50.0)]:
    t0 = time.time()
    t, G, oe = run(eps, J=1.0, tmax=tmax, h=0.05)
    E = energy(t, G, eps)
    Ts = np.concatenate([np.linspace(2.0, 0.3, 8), np.linspace(0.28, 0.03, 26)])
    Tf, gf, rows = T_of_energy(eps, -eps / 4, Ts)
    # local G^>(t+s, t) at late time for the FDT check: store a slice
    m = len(t) - 1; sl = np.array([G[m, m - k, 0, 0] for k in range(0, min(m, 400))])
    out[f"t{eps}"] = t; out[f"oe{eps}"] = oe.real; out[f"E{eps}"] = E; out[f"Tf{eps}"] = Tf; out[f"gf{eps}"] = gf
    out[f"rows{eps}"] = rows; out[f"Gdiag{eps}"] = sl
    print("eps", eps, "Tf", Tf, "g_f", gf, "oe(end)", oe[-1].real, "E drift", E.max() - E.min(), "time", time.time() - t0, flush=True)
    np.savez("../figures/data_kb.npz", **out)
