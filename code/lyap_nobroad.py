"""Lyapunov exponents from the retarded kernel with the broadening-free spectral function (c_krylovT_lib.solve_sd).
  (i)  q = 6, 8 at beta*calJ = 1, 2, 5, 10, 20 (replaces the broadened values of lyapunov_q.py);
  (ii) the single-dot kernel eigenvalue k_R(lambda) for the SYK chain (replaces chain_vb.py), using the q = 4 spectra
       stored by c_krylovT_q4.py at beta J = 1, 2, 4, 8, 16, 25, 40.
Kernel eigenvalues/exponents are Richardson-extrapolated in dt (nt = 601, 1201), as in c_krylovT_q4.py.
Outputs: ../figures/data_lyapunov_q.npz, ../figures/data_chain_vb.npz"""
import parallel_utils as pu
import numpy as np

def grid(beta):
    h = 0.02 if beta <= 10 else 0.2 / beta
    return h, min(45.0, 600.0 / (beta / 2 + 3.6))

def transforms(w, A, beta, tmax, nt):
    from c_krylovT_lib import wightman_weight
    h = w[1] - w[0]; tg = np.linspace(-tmax, tmax, nt); C = np.cos(np.outer(tg, w))
    return tg, (C @ A) * h, (C @ wightman_weight(w, A, beta)) * h

def task_q(q):
    from scipy.optimize import brentq
    from c_krylovT_lib import solve_sd
    from lyapunov import kernel_eig
    calJ = np.sqrt(q / 2 ** (q - 1)); rows = []
    # start from beta = 0 with a Gaussian of the exact second moment J^2/2^(q-1), then warm-start upward in beta
    h0, Om0 = grid(0.0); w0 = h0 * np.arange(-int(round(Om0 / h0)), int(round(Om0 / h0)) + 1); s2 = 1.0 / 2 ** (q - 1)
    w, A, _ = solve_sd(0.0, q=q, h=h0, Om=Om0, A0=np.exp(-w0**2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)); Aprev = (w, A)
    for bcJ in [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0]:
        beta = bcJ / calJ; h, Om = grid(beta)
        A0 = None
        if Aprev is not None:
            M = int(round(Om / h)); wn = h * np.arange(-M, M + 1)
            A0 = np.exp(np.interp(wn, Aprev[0], np.log(np.maximum(Aprev[1], 1e-300))))
        w, A, info = solve_sd(beta, q=q, h=h, Om=Om, A0=A0); Aprev = (w, A)
        if bcJ in (0.5, 15.0): continue
        m = np.abs(w) < 25.0; tmax = max(30.0, min(3.0 * beta, 150.0)); lams = []
        for nt in (601, 1201):
            tg, GR, Glr = transforms(w[m], A[m], beta, tmax, nt)
            hi = 2 * np.pi / beta * 1.1 if beta > 3 else 2.5
            lams.append(brentq(lambda l: kernel_eig(l, tg, GR, Glr, 1.0, q) - 1.0, 1e-3, hi, xtol=1e-7))
        lam = lams[1] + (lams[1] - lams[0]) / 3
        rows.append((bcJ, lam * beta / (2 * np.pi), info["iters"], info["sumrule"]))
        print(f"q={q} beta*calJ={bcJ} betaJ={beta:.2f} iters={info['iters']} sum={info['sumrule']:.10f} lam*beta/2pi={rows[-1][1]:.5f} (nt601 {lams[0]*beta/2/np.pi:.5f})", flush=True)
    return q, np.array(rows)

def task_chain(bJ):
    from lyapunov import kernel_eig
    d = np.load("../figures/data_c_krylovT_q4.npz")
    w, A = d[f"w_{bJ}"], d[f"A_{bJ}"]; beta = bJ; T = 1 / beta
    m = np.abs(w) < 25.0; tmax = max(30.0, min(3.0 * beta, 150.0))
    lams = np.linspace(0.0, 4 * np.pi * T + 1.0, 41); ks = []
    for nt in (601, 1201):
        tg, GR, Glr = transforms(w[m], A[m], beta, tmax, nt)
        ks.append(np.array([kernel_eig(l, tg, GR, Glr) for l in lams]))
    k = ks[1] + (ks[1] - ks[0]) / 3
    print(f"chain T={T}: k_R(0)={k[0]:.5f}", flush=True)
    return T, lams, k

def run(task):
    kind, arg = task
    r = (kind,) + (task_q(arg) if kind == "q" else task_chain(arg))
    np.save(f"../figures/tmp_lyapnb_{kind}_{arg}.npy", np.array(r[1:], dtype=object), allow_pickle=True)
    return r

if __name__ == "__main__":
    tasks = [("q", 6), ("q", 8)] + [("c", b) for b in [1.0, 2.0, 4.0, 8.0, 16.0, 25.0, 40.0]]
    res = pu.pmap(run, tasks, workers=9)
    outq, outc = {}, {"Ts": np.array([1.0, 0.5, 0.25, 0.125, 0.0625, 0.04, 0.025])}
    for r in res:
        if r[0] == "q": outq[f"q{r[1]}"] = r[2]
        else: outc[f"lam_{r[1]}"] = r[2]; outc[f"k_{r[1]}"] = r[3]
    np.savez("../figures/data_lyapunov_q.npz", **outq)
    np.savez("../figures/data_chain_vb.npz", **outc)
