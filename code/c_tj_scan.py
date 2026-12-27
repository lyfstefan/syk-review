"""Doping and temperature scan of the large-M random t-J saddle point (c_tj_solver.TJSolver), k = 1/2, t = J = 1.
For each doping the solution is annealed from beta = 10 to beta = 2560.  Stored per (p, beta):
G_f(beta/2), G_b(beta/2), -G_b(i v = 0), E_f, E_b (from G(beta/4)/G(3beta/4)), mu_f, mu_b, chi(i w = 0) = int chi(tau),
G_c(beta/2), iterations, convergence flag; and G_f, G_b on a coarse tau grid at every temperature.
Comparison with the T = 0 scaling solution of c_tj_exponents.py is printed."""
import sys, time
import numpy as np
from c_tj_solver import TJSolver
import c_tj_exponents as ex

PS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
BETAS = [10, 20, 40, 80, 160, 320, 640, 1280, 2560]
NS = 512


def Mof(beta):
    return 2**14 if beta <= 160 else (2**16 if beta <= 640 else 2**18)


def run(p, k=0.5, t=1.0, J=1.0, betas=BETAS, verbose=True):
    Gf = Gb = None; rows = []; prof = []
    for beta in betas:
        M = Mof(beta)
        s = TJSolver(float(beta), p, k=k, t=t, J=J, M=M)
        if Gf is not None and len(Gf) != M:
            xo = (np.arange(len(Gf)) + 0.5) / len(Gf); xn = (np.arange(M) + 0.5) / M
            Gf, Gb = np.interp(xn, xo, Gf), np.interp(xn, xo, Gb)
        s.solve(Gf=Gf, Gb=Gb, tol=1e-10, maxiter=8000)
        Gf, Gb = s.Gf, s.Gb
        rows.append([beta, s.mid(s.Gf), s.mid(s.Gb), 1 / s.m, s.asym(s.Gf), s.asym(s.Gb), s.muf, s.mub, s.chi0(),
                     s.mid(s.Gc()), s.iters, float(s.converged)])
        st = M // NS
        prof.append(np.array([s.Gf.reshape(NS, st).mean(1), s.Gb.reshape(NS, st).mean(1)]))
        if verbose:
            print(f"  p={p} beta={beta} it={s.iters} conv={s.converged} err={s.err:.1e}", flush=True)
    return np.array(rows), np.array(prof)


if __name__ == "__main__":
    t0 = time.time(); R, P = [], []
    for p in PS:
        r, pr = run(p, verbose=False); R.append(r); P.append(pr)
        th = ex.solve(p)
        l2 = np.log(2)
        ef = np.log(r[:-1, 1] / r[1:, 1]) / l2; eb = np.log(r[:-1, 2] / r[1:, 2]) / l2; e0 = 1 - np.log(r[1:, 3] / r[:-1, 3]) / l2
        print(f"p={p}: all converged={bool(r[:, 11].all())}, max iterations={int(r[:, 10].max())}  [{time.time()-t0:.0f}s]")
        print("   local 2Delta_f from G_f(beta/2):", np.round(ef, 4), " theory", round(2 * th["Df"], 4))
        print("   local 2Delta_b from G_b(beta/2):", np.round(eb, 4), " theory", round(2 * th["Db"], 4))
        print("   local 2Delta_b from G_b(iv=0):  ", np.round(e0, 4))
        print("   E_f:", np.round(r[:, 4], 4), " theory", round(th["Ef"], 4))
        print("   E_b:", np.round(r[:, 5], 4), " theory", round(th["Eb"], 4))
        print("   -beta G_c(beta/2)/pi:", np.round(-r[:, 0] * r[:, 9] / np.pi, 4), " theory t C_f C_b =", round(th["tCC"], 4))
        print("   T|G_b(0)|:", np.round(r[:, 3] / r[:, 0], 4), flush=True)
    np.savez("../figures/data_c_tj_scan.npz", ps=np.array(PS), betas=np.array(BETAS), R=np.array(R), prof=np.array(P),
             cols="beta Gf_mid Gb_mid mGb0 Ef Eb muf mub chi0 Gc_mid iters conv")
