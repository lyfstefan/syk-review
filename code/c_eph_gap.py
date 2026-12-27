"""c_eph_gap.py -- superconducting state of the electron-phonon SYK model (omega_0 = 1) from the nonlinear Nambu-Eliashberg
equations on the Matsubara axis (c_eph_lib.eliashberg, Pi including the F F term).
For g = 0.5, 1, 2, 4, 8: follow the solution from 0.95 T_c down to 0.1 T_c; record Delta(pi T) = pi T phi/wt, Z(pi T),
omega_r^2 in the superconductor and in the normal state at the same T.
Checks: (a) Delta^2(pi T) -> 0 linearly at the T_c of the linearized equation; (b) strong coupling against the gamma = 2
model (c_gamma_lib nonlinear solver, g_gamma = sqrt(3/8)); (c) Pade estimate of the spectroscopic gap from Delta(i w_n).
Writes ../figures/data_c_eph_gap.npz."""
import time
import numpy as np
import c_eph_lib as L
from c_eph_tc import Mgrid


def spectro_gap(res, npts):
    n0 = len(res['wn']) // 2
    wn = res['wn'][n0:n0 + npts]; wt = wn + res['s'][n0:n0 + npts]
    Dl = wn * res['phi'][n0:n0 + npts] / wt
    import mpmath as mp
    mp.mp.dps = 60
    z = [mp.mpc(0, x) for x in wn]; u = [mp.mpf(x) for x in Dl]
    n = len(z); g = [[mp.mpc(0)] * n for _ in range(n)]; g[0] = list(u)
    for i in range(1, n):
        for j in range(i, n):
            g[i][j] = (g[i - 1][i - 1] - g[i - 1][j]) / ((z[j] - z[i - 1]) * g[i - 1][j])
    a = [g[i][i] for i in range(n)]
    def ev(w):
        A0, A1, B0, B1 = mp.mpc(0), a[0], mp.mpc(1), mp.mpc(1)
        for i in range(1, n):
            A2 = A1 + (w - z[i - 1]) * a[i] * A0; B2 = B1 + (w - z[i - 1]) * a[i] * B0
            A0, A1, B0, B1 = A1, A2, B1, B2
        return complex(A1 / B1)
    ws = np.linspace(0.01, 3.0, 600)
    D = np.array([ev(mp.mpc(w, 1e-4)) for w in ws])
    f = ws - D.real
    i = np.argmax(f > 0)
    return np.interp(0, f[i - 1:i + 1], ws[i - 1:i + 1]), ws, D


def follow(g, Tc, xs):
    """Follow the nodeless superconducting solution down in temperature by continuation: each temperature starts from
    the previous solution interpolated in frequency. If a solve fails, intermediate temperatures are inserted (up to
    three halvings of the step). The first temperature starts from the normal state with a large seed. Solutions whose
    gap function changes sign at low frequency are rejected."""
    rows = []
    b = 1.0 / (xs[0] * Tc)
    sN = L.anneal(g, list(np.geomspace(max(4 * g * g, 2.0), xs[0] * Tc, 16)), M=Mgrid(b, g))[-1]
    wt = L.wtilde(sN)
    prev = L.eliashberg(b, g, M=sN.M, s0=wt - sN.wf, phi0=np.abs(wt / sN.wf) * 3 * Tc / (1 + (sN.wf / 2) ** 2),
                        P0=sN.Pw.real, maxiter=3000)

    def ok(res):
        n0 = len(res['wn']) // 2; ph = res['phi'][n0:n0 + 50]
        return res['d'] < 1e-8 and res['gap'] > 1e-6 and np.all(ph > 0)

    def step(prev, T):
        b = 1.0 / T; M = Mgrid(b, g)
        sp, pp, P0 = L.interp_sol(prev, b, M)
        return L.eliashberg(b, g, M=M, s0=sp, phi0=pp, P0=P0, maxiter=1500)

    Tprev = xs[0] * Tc
    for x in xs:
        T = x * Tc
        if x != xs[0]:
            res = step(prev, T); k = 0
            while not ok(res) and k < 3:
                k += 1; nsub = 2 ** k; cur = prev; good = True
                for Ti in np.geomspace(Tprev, T, nsub + 1)[1:]:
                    cur = step(cur, Ti)
                    if not ok(cur): good = False; break
                res = cur
                if good: break
        else:
            res = prev
        sN = L.normal(1.0 / T, g, M=Mgrid(1.0 / T, g), prev=sN, maxiter=3000)
        rows.append((x, T, res['gap'], res['Z0'], res['wr2'], sN.mass2(), res['it'], res['d']))
        print(f"g={g} T/Tc={x:.3f} Delta(piT)={res['gap']:.5f} Z={res['Z0']:.3f} wr2_sc={res['wr2']:.5f} wr2_n={sN.mass2():.5f} it={res['it']} d={res['d']:.1e} ok={ok(res)}", flush=True)
        if ok(res):
            prev = res; Tprev = T
    return np.array(rows), prev


if __name__ == "__main__":
    t0 = time.time()
    d = np.load("../figures/data_c_eph_tc.npz")
    Tcs = dict(zip(np.round(d["g"], 3), d["Tc"]))
    xs = [0.98, 0.97, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05]
    out = {}
    for g in (0.5, 1.0, 2.0, 4.0, 8.0):
        Tc = Tcs[g]
        rows, last = follow(g, Tc, xs)
        out[f"rows_{g}"] = rows
        n0 = len(last['wn']) // 2
        out[f"gapfun_{g}"] = np.array([last['wn'][n0:n0 + 400], (last['wn'] * last['phi'] / (last['wn'] + last['s']))[n0:n0 + 400]])
        x = rows[:, 0]; D2 = rows[:, 2] ** 2
        p = np.polyfit(D2[:3], x[:3], 1)
        print(f"== g={g}: Tc={Tc:.5f}; Delta^2 -> 0 at T/Tc={p[1]:.4f}; 2Delta(pi T)/Tc at 0.1Tc = {2*rows[-1,2]/Tc:.3f} [{time.time()-t0:.0f}s]", flush=True)
        if g >= 2:
            for npts in (40, 60):
                try:
                    D0, ws, Dw = spectro_gap(last, npts)
                    print(f"   Pade ({npts} pts): spectroscopic gap Delta_0 = {D0:.4f}, 2Delta_0/Tc = {2*D0/Tc:.3f}", flush=True)
                    out[f"pade_{g}_{npts}"] = np.array([ws, Dw.real, Dw.imag])
                except Exception as e:
                    print("   Pade failed", e)
    # gamma = 2 limit (units g_gamma = 1), nonlinear gap at the same T/Tc
    import c_gamma_gap as CGG
    Tc2 = 0.18272625
    grid, res = CGG.run(2.0, 1.0, Tc2, xs, wmax=1e4)
    dd = np.array([q[3][0] * np.pi * q[1] for q in res])
    print("gamma=2 model: Delta(pi T)/g_gamma at T/Tc =", list(zip(xs, np.round(dd, 5))))
    print(f"gamma=2: 2Delta(pi T)/Tc at 0.1 Tc = {2*dd[-1]/Tc2:.3f}; Delta(pi T)/omega_0 = sqrt(3/8)*Delta = {np.sqrt(3/8)*dd[-1]:.5f}")
    out["gamma2"] = np.array([xs, dd])
    np.savez("../figures/data_c_eph_gap.npz", **out)
    print(f"[{time.time()-t0:.0f}s]")
