"""c_jtmm_mm.py -- spectral form factor of a random-matrix ensemble with the JT density of states.

Construction: eigenvalues of an N x N Gaussian beta-ensemble (Dumitriu-Edelman tridiagonal model; beta_D = 2 is
exactly the GUE, beta_D = 1 the GOE) are mapped by the monotone function E = F_JT^{-1}(F_sc(lambda)), where F_sc is the
counting function of the semicircle and F_JT(E) = e^{S0} int_0^E rho_hat, rho_hat = sinh(2 pi sqrt E)/(4 pi^2),
normalized so that F_JT(E_top) = N.  The map is smooth (both counting functions vanish as x^{3/2} at the lower edge),
so local level statistics (sine kernel in the bulk, Airy at the edge) are preserved and the mean density is
e^{S0} rho_hat(E) on [0, E_top].  Levels outside the semicircle (Airy tail) are mapped linearly.

Outputs figures/data_c_jtmm_mm.npz with <Z(beta+it)>, <|Z(beta+it)|^2>, <Z(2beta)> for beta_D = 2 and 1, and
the predictions: |Z_disk|^2, double trumpet, tau-scaled min formula (exact) and its genus series.
Run (from code/):  python c_jtmm_mm.py > c_jtmm_mm.log
Scaling runs:      JTMM_N=2350 JTMM_TAG=_N2350 JTMM_CLASSES=2 python c_jtmm_mm.py > c_jtmm_mm_N2350.log  (and N=4700)
"""
import parallel_utils as pu
import numpy as np
import time

BETA = 12.0          # inverse temperature of the SFF
import os
N = int(os.environ.get("JTMM_N", "9400"))   # matrix size (env JTMM_N for the e^{S0} scaling runs)
TAG = os.environ.get("JTMM_TAG", "")
CLASSES = tuple(int(c) for c in os.environ.get("JTMM_CLASSES", "2,1").split(","))
E_TOP = 1.5          # upper end of the mapped spectrum
TGRID = np.geomspace(0.3, 3000.0, 260)
NSAMP = {2: 2000, 1: 1000}   # per symmetry class
CHUNK = 100

def I_hat(E):
    """int_0^E rho_hat(E') dE', rho_hat = sinh(2 pi sqrt E)/(4 pi^2)."""
    k = np.sqrt(np.maximum(E, 0.0))
    return (k * np.cosh(2 * np.pi * k) / (2 * np.pi) - np.sinh(2 * np.pi * k) / (4 * np.pi ** 2)) / (2 * np.pi ** 2)

ES0 = N / I_hat(E_TOP)

def make_map(bD):
    r = np.sqrt(2 * bD * N)
    kk = np.linspace(0, np.sqrt(E_TOP), 40001)
    cnt = ES0 * I_hat(kk ** 2)
    c13 = np.cbrt(cnt)
    slope_lo = (4 * N * np.sqrt(2 * r) / (r ** 2 * ES0)) ** (2.0 / 3.0)   # dE/dlambda at the lower edge

    def Fsc(lam):
        x = np.clip(lam / r, -1, 1)
        return 0.5 + (x * np.sqrt(1 - x ** 2) + np.arcsin(x)) / np.pi

    def emap(lam):
        u = N * Fsc(lam)
        E = np.interp(np.cbrt(u), c13, kk) ** 2
        lo = lam < -r
        E[lo] = slope_lo * (lam[lo] + r)
        return E
    return emap, r, slope_lo

def task(args):
    seed, nsamp, bD = args
    from scipy.linalg import eigvalsh_tridiagonal
    rng = np.random.default_rng(seed)
    emap, r, _ = make_map(bD)
    sZ = np.zeros(len(TGRID), complex)
    sZ2 = np.zeros(len(TGRID))
    sZ2b = 0.0
    sZb = 0.0
    hist = np.zeros(60)
    edges = np.linspace(0, E_TOP, 61)
    for _ in range(nsamp):
        d = rng.normal(0, np.sqrt(2), N) / np.sqrt(2)
        e = np.sqrt(rng.chisquare(bD * np.arange(N - 1, 0, -1))) / np.sqrt(2)
        lam = eigvalsh_tridiagonal(d, e, lapack_driver="sterf")
        E = emap(lam)
        w = np.exp(-BETA * E)
        Z = np.exp(-1j * np.outer(TGRID, E)) @ w
        sZ += Z
        sZ2 += np.abs(Z) ** 2
        sZ2b += np.sum(np.exp(-2 * BETA * E))
        sZb += np.sum(w)
        hist += np.histogram(E, edges)[0]
    return sZ, sZ2, sZ2b, sZb, hist, nsamp

def predictions():
    from scipy.special import erf
    from math import asinh, pi, sqrt
    b = BETA
    bc = b + 1j * TGRID
    Zd = ES0 * np.exp(np.pi ** 2 / bc) / (4 * np.sqrt(np.pi) * bc ** 1.5)
    disc = np.abs(Zd) ** 2
    ramp = np.sqrt(b ** 2 + TGRID ** 2) / (4 * np.pi * b)
    tau = TGRID / ES0
    ks = np.arcsinh(2 * np.pi * tau) / (2 * np.pi)
    A = np.pi / np.sqrt(2 * b)
    Kt = np.exp(np.pi ** 2 / (2 * b)) / (16 * np.sqrt(2 * np.pi) * b ** 1.5) * (
        erf(np.sqrt(2 * b) * ks + A) + erf(np.sqrt(2 * b) * ks - A))
    conn_min = ES0 * Kt
    # genus series coefficients (from c_jtmm_wp.py): tau/(4 pi b) - tau^3/(6 pi) + ... up to g = 4
    c = [1 / (4 * pi * b), -1 / (6 * pi), b / (10 * pi) + 2 * pi / 15,
         -(15 * b ** 2 + 60 * pi ** 2 * b + 64 * pi ** 4) / (315 * pi),
         (35 * b ** 3 + 280 * pi ** 2 * b ** 2 + 784 * pi ** 4 * b + 768 * pi ** 6) / (1890 * pi)]
    series = np.array([ES0 * np.cumsum([c[g] * tau ** (2 * g + 1) for g in range(5)], axis=0)[G] for G in range(5)])
    Z2b = ES0 * np.exp(np.pi ** 2 / (2 * b)) / (4 * np.sqrt(np.pi) * (2 * b) ** 1.5)
    # truncated-density versions (numerical), to quantify the effect of E_TOP
    EE = np.linspace(0, E_TOP, 200001)
    rho = ES0 * np.sinh(2 * np.pi * np.sqrt(EE)) / (4 * np.pi ** 2)
    Zd_tr = np.array([np.trapz(rho * np.exp(-bc_ * EE), EE) for bc_ in bc])
    conn_tr = np.array([np.trapz(np.exp(-2 * b * EE) * np.minimum(t / (2 * np.pi), rho), EE) for t in TGRID])
    return dict(disc=disc, ramp=ramp, conn_min=conn_min, series=series, Z2b=Z2b, Zd=Zd,
                disc_tr=np.abs(Zd_tr) ** 2, conn_tr=conn_tr, Z2b_tr=np.trapz(rho * np.exp(-2 * b * EE), EE))

if __name__ == "__main__":
    t0 = time.time()
    print("N=%d  E_top=%.2f  e^S0=%.2f  S0=%.3f  beta=%.1f" % (N, E_TOP, ES0, np.log(ES0), BETA))
    for bD in (2, 1):
        emap, r, sl = make_map(bD)
        print("beta_D=%d: semicircle radius %.2f, edge slope dE/dlambda = %.4e" % (bD, r, sl))
    P = predictions()
    print("truncation check: max |disc_trunc/disc - 1| = %.2e, max |conn_trunc/conn_min - 1| = %.2e, Z(2beta) trunc/exact - 1 = %.2e"
          % (np.max(np.abs(P["disc_tr"] / P["disc"] - 1)), np.max(np.abs(P["conn_tr"] / P["conn_min"] - 1)), P["Z2b_tr"] / P["Z2b"] - 1))
    out = dict(t=TGRID, beta=BETA, N=N, E_top=E_TOP, eS0=ES0, **{k: v for k, v in P.items()})
    for bD in CLASSES:
        tasks = [(1000 * bD + i, CHUNK, bD) for i in range(NSAMP[bD] // CHUNK)]
        res = pu.pmap(task, tasks, workers=3)
        ns = sum(x[5] for x in res)
        mZ = sum(x[0] for x in res) / ns
        mZ2 = sum(x[1] for x in res) / ns
        # standard error of <|Z|^2> from chunk-to-chunk scatter
        chunks = np.array([x[1] / x[5] for x in res])
        err = chunks.std(axis=0, ddof=1) / np.sqrt(len(res))
        mZ2b = sum(x[2] for x in res) / ns
        mZb = sum(x[3] for x in res) / ns
        hist = sum(x[4] for x in res) / ns
        conn = mZ2 - np.abs(mZ) ** 2
        out.update({"mZ_%d" % bD: mZ, "mZ2_%d" % bD: mZ2, "err_%d" % bD: err, "conn_%d" % bD: conn,
                    "Z2b_%d" % bD: mZ2b, "Zb_%d" % bD: mZb, "hist_%d" % bD: hist})
        Zb_pred = ES0 * np.exp(np.pi ** 2 / BETA) / (4 * np.sqrt(np.pi) * BETA ** 1.5)
        print("beta_D=%d: %d samples, %.0fs" % (bD, ns, time.time() - t0))
        print("  <Z(beta)> = %.5f   disk prediction %.5f  (ratio-1 = %.2e)" % (mZb, Zb_pred, mZb / Zb_pred - 1))
        print("  <Z(2beta)> = %.5f  disk prediction %.5f  (ratio-1 = %.2e)" % (mZ2b, P["Z2b"], mZ2b / P["Z2b"] - 1))
        for tv in (1, 10, 30, 60, 100, 150, 250, 400, 1000, 3000):
            i = np.argmin(np.abs(TGRID - tv))
            print("  t=%7.1f tau=%.4f  <|Z|^2>=%.4e +- %.1e  disc=%.4e  conn=%.4e  min-formula=%.4e  ramp=%.4e"
                  % (TGRID[i], TGRID[i] / ES0, mZ2[i], err[i], P["disc"][i], conn[i], P["conn_min"][i], P["ramp"][i]))
    np.savez("../figures/data_c_jtmm_mm%s.npz" % TAG, **out)
    print("total %.0fs" % (time.time() - t0))
