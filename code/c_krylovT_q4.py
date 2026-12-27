"""Thermal (Wightman) Lanczos coefficients of psi in q=4 SYK at large N, and comparison with the Lyapunov exponent.

For each beta J:
  1. broadening-free real-frequency SD solution (c_krylovT_lib.solve_sd), checked against the sum rule, the Matsubara
     solver (G(beta/2) and b_1^2 = G''(beta/2)/G(beta/2)) and realfreq_solver.solve (peak height);
  2. f_W = A/(2 cosh(beta w/2)); Lanczos coefficients by the Stieltjes procedure on the frequency grid; stability against
     truncation of the frequency window (0.85 Om) and against doubling the grid step (independent SD solution);
  3. tail of the spectral function A ~ c exp(-gamma_A |w|): gamma_A, c, and alpha_tail = pi/(beta + 2 gamma_A);
  4. Lyapunov exponent from the retarded kernel (lyapunov.kernel_eig) with the same A, Richardson-extrapolated in dt.
Output: ../figures/data_c_krylovT_q4.npz
Usage: python c_krylovT_q4.py [solve|lyap|all]
"""
import sys, time
import numpy as np
from scipy.optimize import brentq
from c_krylovT_lib import solve_sd, wightman_weight, stieltjes, stieltjes_mp, lanczos_from_moments
from sd_solver import SYKSolver
from lyapunov import kernel_eig
import realfreq_solver

BETAS = [0.0, 0.5, 1.0, 2.0, 4.0, 5.0, 8.0, 10.0, 16.0, 20.0, 25.0, 40.0, 50.0, 100.0]
OUT = "../figures/data_c_krylovT_q4.npz"


def grid(beta):
    h = 0.02 if beta <= 10 else 0.2 / beta
    Om = min(45.0, 600.0 / (beta / 2 + 3.6))
    return h, Om


def tail(w, A, w0):
    """local decay rate and prefactor of A at w0 (window +-0.5)"""
    h = w[1] - w[0]; i = np.searchsorted(w, w0); k = int(round(0.5 / h))
    g = -(np.log(A[i + k]) - np.log(A[i - k])) / (2 * k * h)
    return g, A[i] * np.exp(g * w[i])


def euclid(beta, M=2**15):
    """-G(beta/2) and b_1^2 = G''(beta/2)/G(beta/2) from the Matsubara solver (midpoint grid, O(dtau^2))."""
    s = SYKSolver(beta, 4, 1.0, M); G = s.solve(); d = s.dtau; m = M // 2
    g0 = 0.5 * (G[m - 1] + G[m]) - (G[m + 1] - G[m] - G[m - 1] + G[m - 2]) / 16.0     # midpoint average minus d^2 G''/8
    g2 = (G[m + 1] - G[m] - G[m - 1] + G[m - 2]) / (2 * d * d)
    return -g0, g2 / g0


def do_solve():
    res = {}; Aprev = None
    for beta in BETAS:
        h, Om = grid(beta); t0 = time.time()
        if Aprev is not None:
            wp, Ap = Aprev
            M = int(round(Om / h)); wn = h * np.arange(-M, M + 1)
            A0 = np.exp(np.interp(wn, wp, np.log(np.maximum(Ap, 1e-300))))
        else:
            A0 = None
        w, A, info = solve_sd(beta, h=h, Om=Om, A0=A0)
        Aprev = (w, A)
        fw = wightman_weight(w, A, beta)
        mu0 = np.sum(fw) * h
        gA, c = tail(w, A, 0.75 * Om)
        gA2, _ = tail(w, A, 0.5 * Om)
        alpha_tail = np.pi / (beta + 2 * gA)
        nmax = min(200, int(0.42 * Om / alpha_tail))
        b = stieltjes(w, fw, nmax)
        m = np.abs(w) < 0.85 * Om
        bt = stieltjes(w[m], fw[m], nmax)
        bad = np.where(np.abs(bt / b - 1) > 1e-8)[0]
        nok = int(bad[0]) if len(bad) else nmax
        # independent solution with doubled step
        M2 = int(round(Om / (2 * h))); wc = 2 * h * np.arange(-M2, M2 + 1)
        w2, A2, info2 = solve_sd(beta, h=2 * h, Om=Om, A0=np.exp(np.interp(wc, w, np.log(np.maximum(A, 1e-300)))))
        b2 = stieltjes(w2, wightman_weight(w2, A2, beta), nok)
        dh = np.max(np.abs(b2 / b[:nok] - 1))
        d = np.diff(b[:nok]); alpha_b = np.mean(d[-10:]); spread = np.ptp(d[-10:])
        line = (f"beta={beta:6.1f} h={h:.4f} Om={Om:.1f} iters={info['iters']} sum={info['sumrule']:.12f} mu0={mu0:.8f} "
                f"nok={nok}/{nmax} dh={dh:.1e} gammaA={gA:.6f} ({gA2:.6f}) c={c:.5f} alpha_tail={alpha_tail:.7f} "
                f"alpha_b={alpha_b:.7f} (spread {spread:.1e}) [{time.time()-t0:.0f}s]")
        print(line, flush=True)
        if beta > 0:
            e0, e2 = euclid(beta)
            wr, Ar, _, _ = realfreq_solver.solve(1.0 / beta)
            print(f"      Euclid: -G(beta/2)={e0:.8f} (rel diff {mu0/e0-1:.1e});  b1^2={e2:.8f} vs {b[0]**2:.8f} (rel diff {b[0]**2/e2-1:.1e});"
                  f"  A(0)={A[len(w)//2]:.5f} vs broadened solver {Ar[len(wr)//2]:.5f}", flush=True)
            res[f"eu_{beta}"] = np.array([e0, e2, Ar[len(wr) // 2]])
        k = f"{beta}"
        res["w_" + k] = w; res["A_" + k] = A; res["b_" + k] = b[:nok]
        res["par_" + k] = np.array([beta, h, Om, mu0, nok, dh, gA, c, alpha_tail, alpha_b, spread])
    # multiprecision check of the Stieltjes recurrence, and the moment route, at beta J = 10
    for beta in [1.0, 10.0]:
        k = f"{beta}"; w, A = res["w_" + k], res["A_" + k]; b = res["b_" + k]; fw = wightman_weight(w, A, beta)
        n1 = min(len(b), 60)
        bm = stieltjes_mp(w[::2], fw[::2], n1, dps=50)
        print(f"beta={beta}: multiprecision Stieltjes (every 2nd node, 50 digits) vs double: max rel diff over n<={n1}: {np.max(np.abs(bm/b[:n1]-1)):.1e}")
        import mpmath as mp
        mp.mp.dps = 80
        X = [mp.mpf(float(x)) for x in w]; F = [mp.mpf(float(x)) for x in fw]
        mu = [mp.fsum(f * x ** (2 * j) for x, f in zip(X, F)) for j in range(42)]
        b2m = lanczos_from_moments(mu, 20, zero=mp.mpf(0))
        bmom = np.array([float(mp.sqrt(x)) for x in b2m])
        mud = [float(m_) for m_ in mu]
        b2d = lanczos_from_moments(mud, 20, zero=0.0)
        bd = np.sqrt(np.abs(np.array(b2d)))
        print(f"   moments (80 digits) -> b_n: max rel diff vs Stieltjes n<=20: {np.max(np.abs(bmom/b[:20]-1)):.1e};"
              f" same recursion in double precision: rel error at n=6,8,10,12,14 = "
              + ", ".join(f"{abs(bd[j-1]/b[j-1]-1):.1e}" for j in [6, 8, 10, 12, 14]))
    np.savez(OUT, betas=np.array(BETAS), **res)


def lyap_one(w, A, beta, tmax, nt):
    h = w[1] - w[0]
    tg = np.linspace(-tmax, tmax, nt)
    C = np.cos(np.outer(tg, w))
    GR = (C @ A) * h
    Glr = (C @ wightman_weight(w, A, beta)) * h
    f = lambda lam: kernel_eig(lam, tg, GR, Glr, 1.0, 4) - 1.0
    hi = 2 * np.pi / beta * 1.1 if beta > 3 else 1.5
    return brentq(f, 1e-3, hi, xtol=1e-7)


def do_lyap():
    d = dict(np.load(OUT))
    for beta in BETAS:
        k = f"{beta}"; w, A = d["w_" + k], d["A_" + k]; t0 = time.time()
        # coarsen the frequency grid for the cosine transforms (the kernel only needs |w| < ~20)
        m = np.abs(w) < 25.0
        tmax = max(30.0, min(3.0 * beta, 150.0))
        l1 = lyap_one(w[m], A[m], beta, tmax, 601)
        l2 = lyap_one(w[m], A[m], beta, tmax, 1201)
        lam = l2 + (l2 - l1) / 3.0
        l3 = lyap_one(w[m], A[m], beta, 0.7 * tmax, 841)       # same dt as l2, shorter window
        par = d["par_" + k]; a = par[8]
        print(f"beta={beta:6.1f} lam(nt=601)={l1:.6f} lam(1201)={l2:.6f} extrap={lam:.6f} window check={l3:.6f} | "
              f"2alpha={2*a:.6f} lam/2alpha={lam/(2*a):.5f}" + (f" lam*beta/2pi={lam*beta/(2*np.pi):.5f} 2alpha*beta/2pi={a*beta/np.pi:.5f}" if beta > 0 else "")
              + f" [{time.time()-t0:.0f}s]", flush=True)
        d["lam_" + k] = np.array([l1, l2, lam, l3])
    np.savez(OUT, **d)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("solve", "all"):
        do_solve()
    if mode in ("lyap", "all"):
        do_lyap()
