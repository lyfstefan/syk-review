"""Condensation free energy of the 0d Yukawa-SYK superconductor (N = 100, M = 4, w0 = m0 = 1).

Two schemes (see c_ysth_lib.py):  kappa = 0  truncated equations of ysyk_eliashberg.py (F F term of Pi dropped),
                                  kappa = 1  conserving equations (stationary point of the free-energy functional).
For each scheme the superconducting branch is followed from T = 0.012 upward in small steps until it disappears, and downward
to T = 0.002; the normal branch (phi = 0) is solved at the same temperatures and on the same grids.  All quantities are
Richardson-extrapolated from two tau grids.  The normal-state instability temperature is obtained from the largest eigenvalue
of the linearized gap kernel.  Output: ../figures/data_c_ysth_sc.npz.   Usage: python c_ysth_sc.py [workers]
"""
import parallel_utils as pu
import sys, time
import numpy as np

NF, MF = 100, 4
R = MF / NF
DT = 0.004
KEYS = ["T", "bF", "F", "bF_os", "E", "E_eom", "S", "gap", "Z", "m2", "WG", "WF", "TPD", "D0", "phi0", "caus"]
T_UP = np.concatenate([np.arange(0.0120, 0.0136, 0.0002), np.arange(0.0136, 0.01421, 0.00005), np.arange(0.01422, 0.0200, 0.00002)])
T_DN = np.concatenate([np.arange(0.0118, 0.0060, -0.0004), np.arange(0.0060, 0.00199, -0.00025)])


def mgrid(beta):
    return int(2 ** max(11, np.ceil(np.log2(beta / DT))))


def rich(a, b):
    return b + (b - a) / 3.0


def both(L, beta, init1, init2, **kw):
    M1 = mgrid(beta)
    s1 = L.solve(beta, ratio=R, M=M1, Mf=MF, init=init1, maxiter=6000, **kw)
    s2 = L.solve(beta, ratio=R, M=2 * M1, Mf=MF, init=(init2 if init2 is not None else s1), maxiter=6000, **kw)
    t1, t2 = L.thermo(s1), L.thermo(s2)
    return s1, s2, np.array([rich(t1[q], t2[q]) for q in KEYS]), max(s1["res"], s2["res"]), np.array([t2[q] for q in KEYS])


def normal_anneal(L, T):
    init = None
    for b in 2.0 ** (np.arange(-16, 8 * np.log2(1 / T) - 0.5, 2) / 8):
        init = L.solve(b, ratio=R, M=mgrid(b), init=init, maxiter=3000)
    return init


def lam_max(sol, ncut=768):
    """Largest eigenvalue of K_nm = (w0^3/M) T D(w_n - w_m) |G(w_m)|^2 on 2 ncut fermionic frequencies (normal state)."""
    g = sol["g"]; n0 = g.M // 2
    idx = np.arange(n0 - ncut, n0 + ncut)
    G2 = 1.0 / (g.wf[idx] + sol["s"][idx]) ** 2
    Dw = 1.0 / (g.wb**2 + g.m0**2 + sol["P"])
    k = (idx[:, None] - idx[None, :]) + n0
    K = (g.w0**3 / MF) / g.beta * Dw[k] * G2[None, :]
    return np.max(np.linalg.eigvals(K).real)


def run_normal(Ts):
    import c_ysth_lib as L
    Ts = np.sort(np.asarray(Ts))[::-1]
    i1 = normal_anneal(L, Ts[0]); i2 = None; rows = []; lam = []
    for T in Ts:
        i1, i2, row, res, _ = both(L, 1 / T, i1, i2)
        rows.append(row)
        lam.append(lam_max(i1) if 0.0139 < T < 0.0149 else np.nan)
    return np.array(rows), np.array(lam)


def run_sc(kappa):
    import c_ysth_lib as L
    t0 = time.time()
    # physical superconducting branch at T_UP[0]: plain iteration of ysyk_eliashberg.py from the normal state with a small seed.
    # (Anderson acceleration started from a large seed converges to a second, non-causal solution with s_n sgn(w_n) < 0.)
    from ysyk_eliashberg import solve_sc
    b0 = 1 / T_UP[0]; g0 = L.Grid(b0, ratio=R, M=mgrid(b0) // 4)
    e = solve_sc(b0, Nf=NF, Mf=MF, Mg=g0.M, seed=1e-3, tol=1e-9, maxiter=100000, x=0.5)
    n0 = dict(g=g0, s=e["s"], phi=e["phi"], P=L._step(g0, e["s"], e["phi"], np.zeros(g0.M), MF, 0.0, True)[2])
    s1, s2, row, res, _ = both(L, b0, n0, None, sc=True, kappa=kappa, seed=0.0)
    print(f"kappa={kappa}: start T={T_UP[0]} gap={row[KEYS.index('gap')]:.5f} Z={row[KEYS.index('Z')]:.4f} caus={row[KEYS.index('caus')]:.3e} (plain iteration: gap {e['gap']:.5f})", flush=True)
    start = (s1, s2)
    up, dn = [], []
    i1, i2 = start
    for T in T_UP:
        i1n, i2n, row, res, raw = both(L, 1 / T, i1, i2, sc=True, kappa=kappa, seed=0.0)
        if row[KEYS.index("gap")] < 1e-5 or res > 1e-8 or row[KEYS.index("caus")] < 0:
            print(f"kappa={kappa}: superconducting branch lost at T={T:.5f} (gap {row[KEYS.index('gap')]:.2e}, res {res:.1e})", flush=True)
            break
        i1, i2 = i1n, i2n; up.append(row)
    print(f"kappa={kappa}: up-sweep done, last T={up[-1][0]:.5f} gap={up[-1][KEYS.index('gap')]:.5f}  t={time.time()-t0:.0f}s", flush=True)
    i1, i2 = start
    for T in T_DN:
        i1, i2, row, res, raw = both(L, 1 / T, i1, i2, sc=True, kappa=kappa, seed=0.0)
        dn.append(row)
        if res > 1e-8:
            print(f"kappa={kappa}: T={T} residual {res:.1e}", flush=True)
    print(f"kappa={kappa}: down-sweep done t={time.time()-t0:.0f}s", flush=True)
    return kappa, np.array(dn[::-1] + up)


def task(arg):
    if arg[0] == "n":
        return run_normal(arg[1])
    return run_sc(arg[1])


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    t0 = time.time()
    Tall = np.unique(np.round(np.concatenate([T_UP, T_DN]), 6))
    res = pu.pmap(task, [("s", 0.0), ("s", 1.0)], workers=workers)
    nres = pu.pmap(task, [("n", Tall[::2]), ("n", Tall[1::2])], workers=workers)
    nrm = np.concatenate([nres[0][0], nres[1][0]]); lam = np.concatenate([nres[0][1], nres[1][1]])
    o = np.argsort(nrm[:, 0]); nrm, lam = nrm[o], lam[o]
    out = dict(keys=np.array(KEYS), normal=nrm, lam=lam)
    for kappa, rows in res:
        out[f"sc{int(kappa)}"] = rows
    np.savez("../figures/data_c_ysth_sc.npz", **out)
    ok = np.isfinite(lam)
    j = np.where(ok)[0]; Tl, ll = nrm[j, 0], lam[j]
    Tinst = np.interp(0.0, (ll - 1)[::-1], Tl[::-1])
    print(f"normal-state instability (lambda_max = 1): T_inst = {Tinst:.6f}")
    iF, iT, ig = KEYS.index("F"), 0, KEYS.index("gap")
    for kappa, rows in res:
        Fn = np.interp(rows[:, 0], nrm[:, 0], nrm[:, iF])
        dF = rows[:, iF] - Fn
        print(f"kappa={kappa}:  T, gap, F_s-F_n")
        for T, gp, d in zip(rows[:, 0], rows[:, ig], dF):
            if T < 0.0136 and abs(T * 1e4 - round(T * 1e4)) > 1e-3 and T > 0.006: continue
            print(f"   {T:.5f} {gp:.5f} {d:+.4e}")
    print("total", time.time() - t0)
