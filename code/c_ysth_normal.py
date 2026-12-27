"""Normal-state thermodynamics of the 0d Yukawa-SYK model (w0 = m0 = 1): F, E, S on a geometric temperature grid.

For each ratio r = M/N the SD equations are annealed from T = 64 to T = 1/2048 (beta_k = 2^(k/8)/64), each temperature on two
midpoint grids (M1, 2 M1 points, dtau <= 0.004) and Richardson-extrapolated in dtau^2:  X = X(2 M1) + [X(2 M1) - X(M1)]/3.
Also: thermodynamic-consistency checks by 5-point numerical differentiation, grid-convergence table, equal-time correlators.
Output: ../figures/data_c_ysth_normal_r<r>.npz (scan) and data_c_ysth_checks.npz (checks).
Usage: python c_ysth_normal.py scan [ratios]   |   python c_ysth_normal.py checks
"""
import parallel_utils as pu
import sys, time
import numpy as np

RATIOS = [0.25, 0.5, 1.0, 0.04, 0.1, 2.0]
KMAX = 8 * 17          # beta_max = 2048
DT = 0.004
KEYS = ["beta", "F", "E", "S", "E_eom", "m2", "Gh", "D0", "WG", "bF", "bF_os"]


def mgrid(beta):
    return int(2 ** max(11, np.ceil(np.log2(beta / DT))))


def rich(a, b):
    """a: grid M1, b: grid 2 M1."""
    return b + (b - a) / 3.0


def run(r):
    import c_ysth_lib as L
    rows, raw1, raw2 = [], [], []
    i1 = i2 = None; t0 = time.time()
    for k in range(KMAX + 1):
        beta = 2.0 ** (k / 8) / 64
        M1 = mgrid(beta)
        s1 = L.solve(beta, ratio=r, M=M1, init=i1, maxiter=3000)
        s2 = L.solve(beta, ratio=r, M=2 * M1, init=(i2 if i2 is not None else s1), maxiter=3000)
        if max(s1["res"], s2["res"]) > 1e-9:
            print(f"r={r}: not converged at beta={beta:.2f} (res {s1['res']:.1e}, {s2['res']:.1e}); stopping", flush=True)
            break
        i1, i2 = s1, s2
        t1, t2 = L.thermo(s1), L.thermo(s2)
        rows.append([rich(t1[q], t2[q]) for q in KEYS] + [s2["it"]])
        raw1.append([t1[q] for q in KEYS]); raw2.append([t2[q] for q in KEYS])
        if k % 16 == 0:
            print(f"r={r} beta={beta:9.3f} M1={M1} it={s2['it']} F={rows[-1][1]:.8f} E={rows[-1][2]:.8f} S={rows[-1][3]:.6f} "
                  f"(raw {t1['S']:.6f} {t2['S']:.6f}) m2={rows[-1][5]:.5f} t={time.time()-t0:.0f}s", flush=True)
    np.savez(f"../figures/data_c_ysth_normal_r{r}.npz", keys=np.array(KEYS + ["it"]), rows=np.array(rows), raw1=np.array(raw1), raw2=np.array(raw2))
    return r


def consistency(task):
    """5-point stencil for d(beta F)/d beta and -dF/dT at beta0, versus the direct formulas (all Richardson-extrapolated)."""
    import c_ysth_lib as L
    r, beta0 = task
    eps = 0.02
    init = None
    for b in 2.0 ** (np.arange(-48, 8 * np.log2(beta0) - 0.5, 2) / 8):
        init = L.solve(b, ratio=r, M=mgrid(b), init=init, maxiter=3000)
    M1 = mgrid(beta0 * (1 + 2 * eps))
    vals = {}
    for j in (-2, -1, 0, 1, 2):
        b = beta0 * (1 + j * eps)
        s1 = L.solve(b, ratio=r, M=M1, init=init, maxiter=3000); s2 = L.solve(b, ratio=r, M=2 * M1, init=s1, maxiter=3000)
        t1, t2 = L.thermo(s1), L.thermo(s2)
        vals[j] = {q: rich(t1[q], t2[q]) for q in ("bF", "F", "E", "S")}
        if j == 0:
            et = (L.equal_time(s1), L.equal_time(s2)); sol0 = (t1, t2)
    d = lambda q: (-vals[2][q] + 8 * vals[1][q] - 8 * vals[-1][q] + vals[-2][q]) / (12 * eps * beta0)
    E_num = d("bF"); S_num = beta0**2 * d("F")
    return (r, beta0, vals[0]["E"], E_num, vals[0]["S"], S_num, sol0[0]["E"], sol0[1]["E"], sol0[0]["E_eom"], sol0[1]["E_eom"],
            *et[0], *et[1])


def convergence(task):
    import c_ysth_lib as L
    r, beta0 = task
    init = None
    for b in 2.0 ** (np.arange(-48, 8 * np.log2(beta0) + 0.5, 2) / 8):
        init = L.solve(b, ratio=r, M=mgrid(b) // 2, init=init, maxiter=3000)
    out = []
    for dt in (0.032, 0.016, 0.008, 0.004, 0.002, 0.001):
        M = int(round(beta0 / dt))
        s = L.solve(beta0, ratio=r, M=M, init=init, maxiter=3000); t = L.thermo(s)
        out.append([M, t["F"], t["E"], t["S"], t["m2"]])
    return r, beta0, np.array(out)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "scan"
    workers = 2
    t0 = time.time()
    if mode == "scan":            # python c_ysth_normal.py scan [r1 r2 ...]
        rs = [float(a) for a in sys.argv[2:]] or RATIOS
        pu.pmap(run, rs, workers=workers)
    else:                         # python c_ysth_normal.py checks
        out = {}
        cons = pu.pmap(consistency, [(r, b) for r in (0.25, 0.5, 1.0) for b in (2.0, 16.0, 128.0, 512.0)], workers=workers)
        out["consistency"] = np.array(cons)
        print("   r   beta    E(direct)      d(bF)/db     diff   |  S(direct)   -dF/dT     diff")
        for c in cons:
            print(f"{c[0]:5.2f} {c[1]:6.0f} {c[2]:13.9f} {c[3]:13.9f} {c[2]-c[3]:9.1e} | {c[4]:10.7f} {c[5]:10.7f} {c[4]-c[5]:9.1e}"
                  f" | E-E_eom (M1,2M1) {c[6]-c[8]:.1e} {c[7]-c[9]:.1e} | G'(0+) grid/SD {c[10]:.6f} {c[11]:.6f} ; {c[14]:.6f} {c[15]:.6f}"
                  f" | D''(0+) {c[12]:.6f} {c[13]:.6f} ; {c[16]:.6f} {c[17]:.6f}")
        conv = pu.pmap(convergence, [(1.0, 64.0), (1.0, 512.0), (0.25, 512.0)], workers=workers)
        for r, b, tab in conv:
            out[f"conv_r{r}_b{b:.0f}"] = tab
            print(f"convergence r={r} beta={b}")
            for i, row in enumerate(tab):
                ex = "" if i == 0 else f"   Richardson: F={rich(tab[i-1][1],row[1]):.10f} E={rich(tab[i-1][2],row[2]):.10f} S={rich(tab[i-1][3],row[3]):.7f}"
                print(f"  M={int(row[0]):8d} F={row[1]:.10f} E={row[2]:.10f} S={row[3]:.7f} m2={row[4]:.7f}" + ex)
        np.savez("../figures/data_c_ysth_checks.npz", **out)
    print("total", time.time() - t0)
