"""c_eph_tc.py -- transition temperature of the electron-phonon SYK model versus coupling g (omega_0 = 1).
For each g: anneal the normal state from high T, compute lambda_max(T) of the linearized gap equation (c_eph_lib.lin_gap),
locate lambda_max = 1 by interpolation in log T and refine with two extra solves.
Checks: cutoff/grid convergence at one coupling; strong-coupling limit against the gamma = 2 model (c_gamma_lib) with
g_gamma^2 = 3/8; weak-coupling ratio T_c/g^2.  Writes ../figures/data_c_eph_tc.npz."""
import sys, time
import numpy as np
import c_eph_lib as L


def Mgrid(beta, g):
    need = max(80.0, 10 * 16 * g * g / (3 * np.pi)) * beta / np.pi
    return int(2 ** max(13, int(np.ceil(np.log2(need)))))


def tc_scan(g, ratio=1.15, wc=60.0, verbose=True):
    Tc_est = 1.0 / (1.0 / (0.16 * g * g) + 1.0 / 0.112)
    T = max(4 * g * g, 2.0); Tlo = 0.45 * Tc_est
    prev = None; rows = []; sols = []
    while T > Tlo:
        b = 1.0 / T
        s = L.normal(b, g, M=Mgrid(b, g), prev=prev, maxiter=3000)
        lam = L.lin_phi(s, wc=wc)
        rows.append((T, lam, s.mass2(), s.iters)); sols.append(s); prev = s
        if lam > 1.0:
            break
        T /= ratio
    rows = np.array(rows)
    # interpolate log T versus lambda near 1, then refine with a secant step
    i = np.argmax(rows[:, 1] > 1.0)
    T1, T2 = rows[i - 1, 0], rows[i, 0]; l1, l2 = rows[i - 1, 1], rows[i, 1]
    for _ in range(3):
        Tn = np.exp(np.log(T1) + (1 - l1) * (np.log(T2) - np.log(T1)) / (l2 - l1))
        b = 1.0 / Tn
        s = L.normal(b, g, M=Mgrid(b, g), prev=sols[i - 1], maxiter=3000)
        ln = L.lin_phi(s, wc=wc)
        if ln > 1: T2, l2 = Tn, ln
        else: T1, l1 = Tn, ln
    Tc = np.exp(np.log(T1) + (1 - l1) * (np.log(T2) - np.log(T1)) / (l2 - l1))
    s = L.normal(1 / Tc, g, M=Mgrid(1 / Tc, g), prev=sols[i - 1], maxiter=3000)
    if verbose:
        print(f"g={g:6.3f}  Tc={Tc:.5f}  Tc/g^2={Tc/g**2:.4f}  wr2(Tc)={s.mass2():.4f}  lam(Tc)={L.lin_phi(s, wc=wc):.4f}", flush=True)
    return Tc, rows, s


def run_g(g):
    Tc, rows, s = tc_scan(g, verbose=False)
    G_half = s.Gt[s.M // 2]
    return (g, Tc, s.mass2(), G_half, rows)


if __name__ == "__main__":
    import parallel_utils as pu
    t0 = time.time()
    gs = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0]
    res = pu.pmap(run_g, gs, workers=2)
    out = {}
    print("   g      Tc        Tc/g^2    wr^2(Tc)  G(beta/2)/Tc")
    for g, Tc, wr2, Gh, rows in res:
        print(f"{g:6.3f}  {Tc:.6f}  {Tc/g**2:8.4f}  {wr2:.5f}  {Gh/Tc:.4f}", flush=True)
        out[f"rows_{g}"] = rows
    out["g"] = np.array([r[0] for r in res]); out["Tc"] = np.array([r[1] for r in res])
    out["wr2"] = np.array([r[2] for r in res])
    print(f"[{time.time()-t0:.0f}s]")
    # convergence check at g = 1 and g = 4: cutoff wc and grid size
    for g in (1.0, 4.0):
        Tc, rows, s = tc_scan(g, verbose=False)
        l60 = L.lin_phi(s, wc=60); l150 = L.lin_phi(s, wc=150)
        s2 = L.normal(s.beta, g, M=2 * s.M, prev=s)
        print(f"check g={g}: Tc={Tc:.6f}; lam(wc=60)={l60:.6f}, lam(wc=150)={l150:.6f}, lam(2M)={L.lin_phi(s2, wc=60):.6f}", flush=True)
    # strong-coupling limit: gamma = 2, N = 1 model, T_c = c g_gamma with g_gamma = sqrt(3/8) omega_0
    import c_gamma_lib as CG
    gl = CG.GammaLin(2.0, Tmin=1e-3)
    c = gl.Tc(1.0)
    print(f"gamma=2 model: Tc/g_gamma = {c:.6f};  Tc(g->inf)/omega_0 = sqrt(3/8)*{c:.6f} = {np.sqrt(3/8)*c:.6f}", flush=True)
    out["Tc_inf"] = np.sqrt(3 / 8) * c
    np.savez("../figures/data_c_eph_tc.npz", **out)
