"""Scans for the quantum-dot chapter (run from code/):  python c_dot_scan.py
 (A) isolated complex SYK dot at fixed charge Q, T from 4J down to J/400: mu(T), transport moments for a metallic lead
     [weight (-f')A] and for an SYK-SYK junction [weight (-f')A^2], tunneling conductance G(v)=int A(w)(-f'(w - vT)).
     The real-frequency solution is annealed downward in T (the plain iteration started cold at low T can fall onto the
     polarized branch).  Cross-check at every point: charge and G(beta/2) from an independent Matsubara solution.
 (B) dot + wide-band leads (level width Gam), T through the coherence scale Gam^2/J: A(0), moments, quasiparticle weight.
Output: ../figures/data_c_dot_scan.npz
"""
import parallel_utils as pu
import numpy as np
from c_dot_solver import solve_rf, charge_rf, gtau_rf, moments, DotMats

VGRID = np.linspace(-40, 40, 161)


def qcorr(s):
    sm = np.sum(s["A"]) * s["dw"]
    return charge_rf(s) + (0.5 * (1 - sm) if s["Gam"] == 0 else 0.0)


def solve_fixed_Q(T, Q, mu0, A0, Gam=0.0, **kw):
    """Secant iteration on mu for the target charge, warm-started."""
    if Q == 0:
        return solve_rf(T, 0.0, Gam, A0=A0, **kw)
    mus = [mu0, mu0 * 1.05 + 1e-3]; qs = []; s = None
    for k in range(12):
        s = solve_rf(T, mus[k], Gam, A0=A0 if s is None else s["A"], **kw)
        qs.append(qcorr(s))
        if abs(qs[-1] - Q) < 2e-7: break
        if k >= 1:
            mus.append(mus[k] + (Q - qs[k]) * (mus[k] - mus[k - 1]) / (qs[k] - qs[k - 1]))
    return s


def gv(s):
    w, A, T, dw = s["w"], s["A"], s["T"], s["dw"]
    out = []
    for v in VGRID:
        out.append(np.sum(A / (4 * T * np.cosh(np.clip((w - v * T) / (2 * T), -350, 350)) ** 2)) * dw)
    return np.array(out)


def task_fixQ(Q):
    Ts = [4, 2, 1.5, 1, 0.7, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.005, 0.0025]
    rows = []; G = []; A0 = None; mu = Ts[0] * np.log((1 + 2 * Q) / (1 - 2 * Q))
    for T in Ts:
        s = solve_fixed_Q(T, Q, mu, A0, eta=1e-5, x=0.3, maxiter=2000)
        A0 = s["A"]; mu = s["mu"]
        m = DotMats(1 / T, M=2**16); m.solve_d(mu)
        m2 = DotMats(1 / T, M=2**17); m2.solve_d(mu)
        qm = 2 * m2.charge() - m.charge()
        L = moments(s, "metal"); L2 = moments(s, "syk")
        rows.append([Q, T, mu, qcorr(s), qm, gtau_rf(s, 0.5 / T), m2.ghalf(), *L, *L2, s["A"][len(s["w"]) // 2], s["it"], s["res"]])
        G.append(gv(s))
        print("fixQ", np.round(rows[-1][:7], 6), "S_metal", L[1] / (T * L[0]), "S_syk", L2[1] / (T * L2[0]), flush=True)
    return np.array(rows), np.array(G)


def task_lead(arg):
    Gam, Q, n = arg
    Ec = Gam**2
    Ts = [T for T in Ec * np.logspace(2.5, -1.5, 17) if T <= 0.6]
    rows = []; spec = []; A0 = None; mu = 0.0 if Q == 0 else 0.6 * np.log((1 + 2 * Q) / (1 - 2 * Q))
    for T in Ts:
        s = solve_fixed_Q(T, Q, mu, A0, Gam=Gam, n=n, wmax=10.0, x=0.4, maxiter=2000)
        A0 = s["A"]; mu = s["mu"]; w = s["w"]; i0 = len(w) // 2
        L = moments(s, "metal")
        k = max(2, int(0.05 * Ec / s["dw"]))
        dre = (s["reS"][i0 + k] - s["reS"][i0 - k]) / (2 * k * s["dw"])
        dlnA = (np.log(s["A"][i0 + k]) - np.log(s["A"][i0 - k])) / (2 * k * s["dw"])
        mut = mu - s["reS"][i0]
        rows.append([Gam, Q, T, mu, qcorr(s), s["A"][i0], *L, 1 / (1 - dre), s["imS"][i0], dlnA, mut, s["it"], s["res"]])
        sel = (np.abs(w) < 0.6)
        st = max(1, int(sel.sum() // 4000))
        spec.append(np.interp(np.linspace(-0.6, 0.6, 4001), w[sel][::st], s["A"][sel][::st]))
        print("lead", np.round(rows[-1][:6], 6), "piGamA0", np.pi * Gam * rows[-1][5], "x", L[1] / (T * L[0]), "Z", rows[-1][9], flush=True)
    return np.array(rows), np.array(spec)


def run(t):
    return task_fixQ(t[1]) if t[0] == "fixQ" else task_lead(t[1])


if __name__ == "__main__":
    tasks = [("lead", (0.05, 0.0, 2**20)), ("lead", (0.1, 0.0, 2**19)), ("lead", (0.2, 0.0, 2**19)), ("lead", (0.1, 0.1, 2**19)),
             ("lead", (0.1, 0.2, 2**19)), ("fixQ", 0.0), ("fixQ", 0.05), ("fixQ", 0.1), ("fixQ", 0.2)]
    res = pu.pmap(run, tasks, workers=2)
    out = {"vgrid": VGRID, "wspec": np.linspace(-0.6, 0.6, 4001)}
    for t, r in zip(tasks, res):
        key = ("lead_G%g_Q%g" % (t[1][0], t[1][1])) if t[0] == "lead" else ("fixQ_%g" % t[1])
        out[key] = r[0]; out[key + ("_spec" if t[0] == "lead" else "_Gv")] = r[1]
    np.savez("../figures/data_c_dot_scan.npz", **out)
    print("saved")
