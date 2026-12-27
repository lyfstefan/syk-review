"""Kadanoff-Baym evolution of a q = 4 Majorana SYK system suddenly coupled to a large bath (large N, M >> N).

    i d/dt1 G^>(t1,t2) = int ds Sigma_R(t1,s) G^>(s,t2) + int ds Sigma^>(t1,s) G_A(s,t2),
    Sigma^>(t1,t2) = -J^2 [G^>(t1,t2)]^3 + lam(t1) lam(t2) Sigma_B^>(t1-t2),      Sigma_B^>(t) = s_p V^2 [G_chi^>(t)]^p,
with G^>(t1,t2) = -i <psi(t1) psi(t2)>, G^<(t1,t2) = conj(G^>(t1,t2)), G^>(t2,t1) = -conj(G^>(t1,t2)), G^>(t,t) = -i/2.
The bath function G_chi^> is the equilibrium function at T_B and is not updated.  lam(t) = theta(t).

The initial state is the equilibrium state of the isolated system at T_i: the grid t_k = -t_mem + k h is filled with the
equilibrium G^>(t1 - t2) for t1, t2 <= 0 (from c_bath_eq.solve), and the memory integrals start at -t_mem.  Since Sigma decays
as exp(-3 pi T t / 2) the truncation error is exp(-3 pi T t_mem / 2).  Trapezoidal predictor-corrector, as in kb_quench.py,
with both memory integrals done as matrix-vector products (cost O(n^3) in total, memory 2 x 16 n^2 bytes).
"""
import numpy as np


def table(g, Xt, h, n):
    """Values X(k h), k = 0..n-1, from a function on the FFT time grid of c_bath_eq.RGrid (h must be a multiple of g.dt)."""
    r = h / g.dt
    assert abs(r - round(r)) < 1e-9, "h must be a multiple of the RGrid time step"
    r = int(round(r))
    assert (n - 1) * r < g.n // 2
    return Xt[: (n - 1) * r + 1 : r].copy()


def run(Geq, SigB, h, tmem, tmax, J=1.0, ncorr=3, verbose=False):
    """Geq[k] = G^>_eq(k h) of the isolated system; SigB[k] = Sigma_B^>(k h) (already including V^2 and the sign s_p).
    Returns t, G (full n x n matrix G^>(t_i,t_j)), k0 (index of t = 0)."""
    k0 = int(round(tmem / h))
    n = k0 + int(round(tmax / h)) + 1
    assert len(Geq) >= n and len(SigB) >= n
    t = (np.arange(n) - k0) * h
    idx = np.arange(n)
    G = np.zeros((n, n), complex)
    GAw = np.zeros((n, n), complex)          # GAw[s,j] = w(s;j) G_A(t_s,t_j) for s <= j, trapezoid weights of int_{t_0}^{t_j}
    lam = (idx >= k0) * 1.0
    lam[k0] = 0.5                             # trapezoid end point of the integrals over [0, t]: sudden switch-on at t = 0

    def eq_fill(m):                           # row m (m <= k0) from the equilibrium function
        d = m - idx[: m + 1]
        G[m, : m + 1] = Geq[d]
        G[: m + 1, m] = -np.conj(Geq[d])

    def set_GA_col(j):                        # column j of GAw from G[s, j], s <= j
        col = -(G[: j + 1, j] - np.conj(G[: j + 1, j])) * h          # G_A(s,j) = -(G^> - G^<)(s,j)
        col[0] *= 0.5; col[j] *= 0.5
        if j == 0: col[:] = 0
        GAw[: j + 1, j] = col

    def sigma_row(m):                         # Sigma^>(t_m, t_s), s = 0..m
        row = G[m, : m + 1]
        return -J**2 * row**3 + lam[m] * lam[: m + 1] * SigB[m - idx[: m + 1]]

    def rhs_row(m):                           # F[m,j] = d/dt1 G^>(t_m,t_j), j = 0..m
        Sg = sigma_row(m)
        SR = Sg - np.conj(Sg)
        w = np.full(m + 1, h); w[0] = w[m] = h / 2
        I1 = (w * SR) @ G[: m + 1, : m + 1]
        I2 = Sg @ GAw[: m + 1, : m + 1]
        return -1j * (I1 + I2)

    for m in range(k0 + 1):
        eq_fill(m)
    for j in range(k0 + 1):
        set_GA_col(j)
    Fold = rhs_row(k0)
    Fold2 = None
    for m in range(k0 + 1, n):
        # predictor (Adams-Bashforth 2 where available, Euler otherwise)
        if Fold2 is not None:
            G[m, : m - 1] = G[m - 1, : m - 1] + h * (1.5 * Fold[: m - 1] - 0.5 * Fold2[: m - 1])
            G[m, m - 1] = G[m - 1, m - 1] + h * Fold[m - 1]
        else:
            G[m, :m] = G[m - 1, :m] + h * Fold[:m]
        G[m, m] = -0.5j
        G[:m, m] = -np.conj(G[m, :m])
        set_GA_col(m)
        for _ in range(ncorr):
            Fm = rhs_row(m)
            G[m, :m] = G[m - 1, :m] + 0.5 * h * (Fold[:m] + Fm[:m])
            G[:m, m] = -np.conj(G[m, :m])
            set_GA_col(m)
        Fold2 = Fold
        Fold = rhs_row(m)
        if verbose and m % 500 == 0:
            print("  row", m, "of", n, flush=True)
    return t, G, k0


def observables(t, G, k0, SigB, J=1.0):
    """E_S/N = -(1/2) int_0^inf du Im[Sigma_J^>(t,t-u) G^>(t,t-u)],   E_int/N = -2 int Im[Sigma_B^> G^>]  (derived in the chapter),
    and the energy current into the system,  dE_S/dt / N = Re i int ds [Sigma_B^>(t,s) d_t G^<(s,t) - Sigma_B^<(t,s) d_t G^>(s,t)],
    evaluated with a centred difference for d_t."""
    n = len(t); h = t[1] - t[0]; idx = np.arange(n)
    ES = np.zeros(n); EI = np.zeros(n); P = np.full(n, np.nan)
    for m in range(1, n):
        w = np.full(m + 1, h); w[0] = w[m] = h / 2
        row = G[m, : m + 1]
        ES[m] = -0.5 * np.sum(w * (-J**2 * row**4).imag)
        if m >= k0:
            sb = np.zeros(m + 1, complex); sb[k0:] = SigB[m - idx[k0 : m + 1]]; sb[k0] *= 0.5
            EI[m] = -2.0 * np.sum(w * (sb * row).imag)
            if k0 < m < n - 1:
                # d/dt G^<(s,t) at t = t_m, s <= m:  G^<(s,t) = conj(G^>(s,t)) = -G^>(t,s)
                dGl = -(G[m + 1, : m + 1] - G[m - 1, : m + 1]) / (2 * h)       # d_t G^<(s,t) = -d_t G^>(t,s)
                dGg = np.conj(dGl)                                               # d_t G^>(s,t) = conj(d_t G^<(s,t))
                P[m] = (1j * np.sum(w * (sb * dGl - np.conj(sb) * dGg))).real
    ES[0] = ES[1]
    return ES, EI, P


def teff_fdt(t, G, ic, smax, tail=True):
    """Effective temperature from the fluctuation-dissipation ratio of the Wigner transform at centre time t[ic], omega -> 0:
        g(s) = G^>(T + s/2, T - s/2),   1/(2 T_eff) = int_0^inf s Re g ds / int_0^inf Im g ds.
    The integrals are cut at smax; if tail, the tail of an exponential fitted to |g| on the last quarter of the window is added."""
    h = t[1] - t[0]
    K = int(round(smax / (2 * h)))
    k = np.arange(K + 1)
    g = G[ic + k, ic - k]
    s = 2 * h * k
    w = np.full(K + 1, 2 * h); w[0] = w[-1] = h
    num = np.sum(w * s * g.real); den = np.sum(w * g.imag)
    if tail:
        q0 = 3 * K // 4
        kap = -np.polyfit(s[q0:], np.log(np.abs(g[q0:]) + 1e-300), 1)[0]     # |g| ~ e^{-kappa s} at late times
        if kap > 0:
            num += g.real[-1] * (s[-1] / kap + 1 / kap**2)
            den += g.imag[-1] / kap
    return den / (2 * num)


if __name__ == "__main__":
    import time
    import c_bath_eq as eq
    g = eq.RGrid()
    # check 1: V = 0. The equilibrium state must be stationary: energy and T_eff constant.
    for h in [0.1, 0.05]:
        T = 0.2
        s = eq.solve(g, T)
        tmem, tmax = 30.0, 30.0
        n = int(round((tmem + tmax) / h)) + 1
        Geq = table(g, s["Gg"], h, n)
        t0 = time.time()
        t, G, k0 = run(Geq, 0 * Geq, h, tmem, tmax)
        ES, EI, P = observables(t, G, k0, 0 * Geq)
        dev = np.abs(G[-1, k0:] - Geq[(len(t) - 1) - np.arange(k0, len(t))]).max()
        ic = (len(t) - 1) // 2
        print("V=0, h=%.2f: E_S(0)=%.6f (eq %.6f)  drift of E_S over t=%g: %.2e   max|G(t_end,.)-G_eq|=%.2e   T_eff=%.5f (T=%.2f)  %.1fs"
              % (h, ES[k0], eq.energies(g, s)[0], tmax, ES[-1] - ES[k0], dev, teff_fdt(t, G, ic, 50.0), T, time.time() - t0))
