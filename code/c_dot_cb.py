"""Coulomb blockade of an SYK dot in the sequential-tunneling regime.
 (1) Conformal large-N formula, G/G_inf = sum_Q P_Q e^{-d_Q/2} |Gamma(a+i(E+d_Q/2pi))|^2/|Gamma(a+iE)|^2, a = Delta+1/2,
     d_Q = 2 E_C (Q - n_g + 1/2)/T, P_Q ~ exp(-E_C (Q-n_g)^2/T); first harmonic of the oscillations at high T versus the
     pole formula  2|c_1| = (4 pi^2 Gamma(2a)/Gamma(a)^2) sqrt(T/(pi E_C)) e^{-E_C/4T} exp(-a(2-a) pi^2 T/E_C)  (a<1).
 (2) Exact diagonalization test (n = 12 orbitals, antisymmetrized complex SYK, plus E_Cg (N-n_g)^2):
     g_ED = (1/(n T)) sum_Q sum_{a in Q, b in Q+1} P_{Q,a} |<b|c_i^+|a>|^2 f(E_b - E_a + U_Q)
     versus the large-N sector formula g = (1/T) sum_Q P_Q int de f(e)[1-f(e-D_Q)] A(e-D_Q; Q_mid),
     D_Q = mu(T, Q_mid) + U_Q, P_{Q+1}/P_Q = e^{-D_Q/T}, with A and mu from the real-frequency saddle.
Output: ../figures/data_c_dot_cb.npz
"""
import numpy as np
from scipy.special import gamma, polygamma
from c_dot_solver import absG2, moments, solve_rf
from csyk_sector import couplings, sector, antisym_terms


def ratio_conf(ng, t, a=0.75, E=0.0, Qr=40):
    """G/G_inf at gate charge ng and t = T/E_C (conformal, sequential tunneling)."""
    Q = np.arange(-Qr, Qr + 1)[:, None]; ng = np.atleast_1d(ng)[None, :]
    lw = -(Q - ng) ** 2 / t; lw -= lw.max(axis=0); P = np.exp(lw); P /= P.sum(axis=0)
    dl = 2 * (Q - ng + 0.5) / t
    return np.sum(P * np.exp(-dl / 2) * absG2(a, E + dl / (2 * np.pi)) / absG2(a, E), axis=0)


def cdag_matrix(n, i, st_lo, st_hi):
    """Matrix of c_i^+ from the sector with states st_lo to the sector with one more particle."""
    idx = {int(s): k for k, s in enumerate(st_hi)}
    M = np.zeros((len(st_hi), len(st_lo)))
    for col, s in enumerate(st_lo):
        s = int(s)
        if (s >> i) & 1: continue
        M[idx[s | (1 << i)], col] = (-1.0) ** bin(s & ((1 << i) - 1)).count("1")
    return M


def ed_realization(n, seed, Qs):
    rng = np.random.default_rng(seed)
    pairs, Jm = couplings(n, rng); anti = antisym_terms(n, pairs, Jm)
    ev = {}; st = {}; U = {}
    for Q in Qs:
        H, s = sector(n, Q, pairs, Jm, antisym=anti)
        e, u = np.linalg.eigh(H); ev[Q] = e; st[Q] = s; U[Q] = u
    W = {}
    for Q in Qs[:-1]:
        w = np.zeros((len(ev[Q + 1]), len(ev[Q])))
        for i in range(n):
            w += np.abs(U[Q + 1].conj().T @ (cdag_matrix(n, i, st[Q], st[Q + 1]) @ U[Q])) ** 2
        W[Q] = w / n
    return ev, W


def g_ed(ev, W, Qs, T, EC, ng):
    f = lambda x: 0.5 * (1 - np.tanh(np.clip(x / (2 * T), -300, 300)))
    Emin = min(ev[Q].min() + EC * (Q - ng) ** 2 for Q in Qs)
    Z = sum(np.sum(np.exp(-(ev[Q] + EC * (Q - ng) ** 2 - Emin) / T)) for Q in Qs)
    g = 0.0
    for Q in Qs[:-1]:
        p = np.exp(-(ev[Q] + EC * (Q - ng) ** 2 - Emin) / T) / Z
        om = ev[Q + 1][:, None] - ev[Q][None, :] + EC * (2 * (Q - ng) + 1)
        g += np.sum(W[Q] * f(om) * p[None, :])
    return g / T


def g_largeN(sols, mus, Qs, T, EC, ng):
    """sols[Q], mus[Q]: real-frequency solution and chemical potential at the midpoint charge of the transition Q -> Q+1."""
    D = {Q: mus[Q] + EC * (2 * (Q - ng) + 1) for Q in Qs[:-1]}
    lp = {Qs[0]: 0.0}
    for Q in Qs[:-1]: lp[Q + 1] = lp[Q] - D[Q] / T
    m = max(lp.values()); Z = sum(np.exp(v - m) for v in lp.values())
    g = 0.0
    for Q in Qs[:-1]:
        s = sols[Q]; w, A, dw = s["w"], s["A"], s["dw"]      # e - D = w
        f = lambda x: 0.5 * (1 - np.tanh(np.clip(x / (2 * T), -300, 300)))
        g += np.exp(lp[Q] - m) / Z * np.sum(f(w + D[Q]) * (1 - f(w)) * A) * dw
    return g / T


if __name__ == "__main__":
    # ---------------- (1) conformal curves and the high-T harmonic
    ng = np.linspace(0, 1, 401)[:-1]
    print("(1) conformal formula: peak value, valley value, first harmonic 2|c1| vs pole formula (SYK) / saddle estimate")
    for a, name in ((0.75, "SYK q=4"), (1.0, "Fermi liquid")):
        for t in (0.1, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0, 30.0):
            r = ratio_conf(ng, t, a)
            c1 = 2 * abs(np.mean(r * np.exp(-2j * np.pi * ng)))
            if a < 1:
                pole = 4 * np.pi**2 * gamma(2 * a) / gamma(a) ** 2 * np.sqrt(t / np.pi) * np.exp(-0.25 / t) * np.exp(-a * (2 - a) * np.pi**2 * t)
            else:
                pole = np.nan
            hi = 1 - (0.25 + float(polygamma(1, a)) / (2 * np.pi**2)) / t
            print(f"  {name:13s} T/E_C={t:<4}: mean={r.mean():.6f} [1-c/t={hi:.6f}] peak={r.max():.5f} valley={r.min():.3e} 2|c1|={c1:.4e} pole formula={pole:.4e} ratio={c1/pole:.4f}")
    from scipy.optimize import brentq
    for a, name in ((0.75, "SYK q=4"), (1.0, "Fermi liquid")):
        sh = lambda z: absG2(a, z / (2 * np.pi)) / (absG2(a, 0) * np.cosh(z / 2))
        print(f"  {name}: FWHM of the two-state peak (E=0) = {2*brentq(lambda z: sh(z)-0.5, 0.1, 10):.4f} T")
    # ---------------- (2) ED test
    n = 12; Qs = list(range(3, 10)); Ts = (0.05, 0.1, 0.2); ECs = (0.0, 0.25); ngs = np.linspace(5.5, 6.5, 21)
    nreal = 16
    ged = np.zeros((nreal, len(Ts), len(ECs), len(ngs)))
    for r in range(nreal):
        ev, W = ed_realization(n, 1000 + r, Qs)
        for a, T in enumerate(Ts):
            for b, EC in enumerate(ECs):
                ged[r, a, b] = [g_ed(ev, W, Qs, T, EC, x) for x in ngs]
        print("realization", r, "done; ground energies of sectors 5,6,7:", [round(float(ev[Q][0]), 4) for Q in (5, 6, 7)], flush=True)
    # large N: A(w; Q_mid) and mu(T, Q_mid)
    from c_dot_scan import solve_fixed_Q
    gln = np.zeros((len(Ts), len(ECs), len(ngs))); L0 = []
    for a, T in enumerate(Ts):
        sols = {}; mus = {}
        for Qm, Qa in ((1 / 24, 6), (3 / 24, 7), (5 / 24, 8)):
            A0 = None; mu = 0.3 * np.log((1 + 2 * Qm) / (1 - 2 * Qm)); s = None
            for Tx in [tx for tx in (0.3, 0.2, 0.1, 0.05) if tx >= T]:       # anneal downward in T
                s = solve_fixed_Q(Tx, Qm, mu, A0, eta=1e-5, x=0.3, maxiter=2000); A0 = s["A"]; mu = s["mu"]
            sols[Qa] = s; mus[Qa] = s["mu"]
            sm = dict(s); sm["A"] = s["A"][::-1].copy(); sm["w"] = -s["w"][::-1]      # particle-hole image: A(w; -Q) = A(-w; Q)
            sols[11 - Qa] = sm; mus[11 - Qa] = -s["mu"]
        s0 = solve_rf(T, 0.0, eta=1e-5); L0.append(moments(s0)[0])
        for b, EC in enumerate(ECs):
            gln[a, b] = [g_largeN(sols, mus, Qs, T, EC, x) for x in ngs]
        print(f"T={T}: mu(T,Q_mid) = {[round(mus[Q],4) for Q in (6,7,8)]}  L0(Q=0) = {L0[-1]:.4f}")
    gm = ged.mean(axis=0); ge = ged.std(axis=0) / np.sqrt(nreal)
    for a, T in enumerate(Ts):
        for b, EC in enumerate(ECs):
            print(f"T={T} E_Cg={EC}:  n_g, g_ED (mean +- err), g_largeN, ratio | blockade ratio g(E_Cg)/g(0): ED, large N")
            for k in range(0, len(ngs), 5):
                print(f"    {ngs[k]:.2f}  {gm[a,b,k]:.4f} +- {ge[a,b,k]:.4f}   {gln[a,b,k]:.4f}   {gm[a,b,k]/gln[a,b,k]:.3f} | {gm[a,b,k]/gm[a,0,k]:.4f}  {gln[a,b,k]/gln[a,0,k]:.4f}")
    np.savez("../figures/data_c_dot_cb.npz", ngs=ngs, Ts=np.array(Ts), ECs=np.array(ECs), ged=ged, gln=gln, L0=np.array(L0))
    print("saved")
