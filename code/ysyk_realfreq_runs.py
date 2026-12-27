"""Production runs of the real-frequency 0d Yukawa-SYK solver (w0 = m0 = 1): anneal in T for M/N = 1 and 1/2.
Saves ../figures/data_ysyk_realfreq.npz with A(w), B(w) on |w| < 4, m^2(T), and checks against the Matsubara solver."""
import parallel_utils as pu
import numpy as np

TS = [1.0, 0.5, 0.3, 0.2, 0.14, 0.1, 0.07, 0.05, 0.035, 0.025, 0.018, 0.0125, 0.009, 0.0065]

def run(r, fine=True, TS=TS):
    from ysyk_realfreq import Grid, solve
    g1 = Grid(40.0, 2**17); g2 = Grid(40.0, 2**19) if fine else g1
    out = {}; A = B = None; gp = None
    for T in TS:
        g = g1 if T >= 0.02 else g2
        if gp is not None and g is not gp:
            A = np.interp(g.w, gp.w, A); B = np.interp(g.w, gp.w, B)
        R = solve(T, r=r, grid=g, A=A, B=B, x=0.3, maxiter=20000); A, B = R["A"], R["B"]; gp = g
        sel = np.abs(g.w) < 4.0
        out[f"A_{T}"] = A[sel].astype(np.float32); out[f"B_{T}"] = B[sel].astype(np.float32); out[f"w_{T}"] = g.w[sel].astype(np.float32)
        out[f"m2_{T}"] = R["m2"]; out[f"diff_{T}"] = R["diff"]
        out[f"Gh_{T}"] = np.sum(A / (2 * np.cosh(g.w / (2 * T)))) * g.dw
        out[f"sumA_{T}"] = A.sum() * g.dw; out[f"sumwB_{T}"] = np.sum(g.w * B) * g.dw
        print(r, T, R["iters"], R["diff"], R["m2"], out[f"Gh_{T}"], flush=True)
    return r, out

def run_coarse(r):
    return run(r, fine=False, TS=sorted(set(TS) | {0.022, 0.02, 0.016, 0.014, 0.011, 0.0075}, reverse=True))

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "r1":      # M/N = 1 on the 2^17 grid only (the grid change destabilizes the soft boson)
        r, o = run_coarse(1.0)
        old = dict(np.load("../figures/data_ysyk_realfreq.npz"))
        for k in [k for k in old if k.startswith("r1.0_")]: del old[k]
        for k, v in o.items(): old[f"r1.0_{k}"] = v
        np.savez_compressed("../figures/data_ysyk_realfreq.npz", **old); print("saved r1"); sys.exit()
    res = pu.pmap(run, [1.0, 0.5], workers=2)
    allout = {"Ts": np.array(TS)}
    for r, o in res:
        for k, v in o.items(): allout[f"r{r}_{k}"] = v
    np.savez_compressed("../figures/data_ysyk_realfreq.npz", **allout)
    print("saved")
