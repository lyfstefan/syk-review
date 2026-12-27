"""Production: real-frequency superconducting state of the 0d Yukawa-SYK model (Nf=100, Mf=4) at several T < T_c.
Saves ../figures/data_ysyk_sc_rf.npz: A(w), Delta(w) = phi_R w / wt_R on |w| < 0.6, Matsubara checks."""
import parallel_utils as pu
import numpy as np
TS = [0.004, 0.008, 0.011, 0.013]
def task(T):
    from ysyk_realfreq import Grid
    from ysyk_sc_realfreq import solve_sc, matsubara_phi
    from ysyk_eliashberg import solve_sc as mats
    g = Grid(40.0, 2**19); init = None
    for TT in (0.05, 0.02, T):
        if TT == T: init = (init[0], init[1], 0.05 * np.ones_like(init[2]))
        R = solve_sc(TT, grid=g, init=init); init = (R["SR"], R["PR"], R["phR"])
    w = R["w"]; sel = np.abs(w) < 0.6
    wt = w + 2j * g.dw + R["SR"]; Dl = R["phR"] * w / wt
    wn, phi, s = matsubara_phi(R, T)
    M = mats(1 / T, Mg=2**16 if T < 0.006 else 2**15); n0 = len(M["wn"]) // 2
    return T, dict(w=w[sel].astype(np.float32), A=R["A"][sel].astype(np.float32), DRe=Dl.real[sel].astype(np.float32), DIm=Dl.imag[sel].astype(np.float32),
                   phi_rf=phi, phi_m=M["phi"][n0:n0 + 4], s_rf=s, s_m=M["s"][n0:n0 + 4], m2=R["m2"], it=R["it"], d=R["d"])
if __name__ == "__main__":
    res = pu.pmap(task, TS, workers=len(TS)); out = {"Ts": np.array(TS)}
    for T, o in res:
        for k, v in o.items(): out[f"{k}_{T}"] = v
        print(T, "phi_n rf", np.round(o["phi_rf"], 5), "mats", np.round(o["phi_m"], 5), "m2", round(o["m2"], 4), flush=True)
    np.savez_compressed("../figures/data_ysyk_sc_rf.npz", **out)
