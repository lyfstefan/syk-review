"""c_gamma_lib.py -- Eliashberg theory of the gamma model, V(W) = (g/|W|)^gamma, on the Matsubara axis.

Model (chapter "Pairing at a quantum critical point: the gamma model"):
    Phi(w_m)  = (pi T / N) sum_{m' != m} V(w_m - w_m') Phi(w_m') / sqrt(St(w_m')^2 + Phi(w_m')^2)
    St(w_m)   = w_m + pi T sum_{m' != m} V(w_m - w_m') St(w_m') / sqrt(St(w_m')^2 + Phi(w_m')^2)
with Delta = Phi w / St.  The m' = m (thermal) term cancels in the equation for Delta and is excluded.

Dimensionless form used here, for m >= 0 and even Delta, with nu_m = 2m+1, D_m = Delta_m/(pi T),
f(k) = V(2 pi T k) (for the power law f(k) = K k^-gamma, K = (g / 2 pi T)^gamma):
    D_m [1 + X_m / nu_m] = (1/N) sum_{m'>=0} (S-_{mm'} + S+_{mm'}) D_m' / sqrt(nu_m'^2 + D_m'^2),
    X_m = sum_{m'>=0} (S-_{mm'} - S+_{mm'}) nu_m' / sqrt(nu_m'^2 + D_m'^2),
    S-_{mm'} = f(|m-m'|) (1 - delta_mm'),   S+_{mm'} = f(m+m'+1).
In the normal state X_m = 2 sum_{k=1}^m f(k).

Compressed Matsubara grid: all m < n0 are kept; beyond n0 the indices are grouped into blocks [a_j, a_j + w_j) of
odd width w_j ~ (r-1) a_j with a representative m_j at the centre.  The unknown is taken constant on a block and the
kernel is summed over the block exactly (Euler-Maclaurin for sums of f), so the integrable singularity at m' = m and
the slowly convergent high-frequency tail are both treated without truncation error in the kernel.

Functions: Jg, Ncr, eps_beta, beta_of_N (T = 0 analytics); PowerKernel, LogKernel; make_grid; build; lin_eigs;
Tc_of_N; solve_gap.
"""
import numpy as np
from scipy import special, linalg, optimize


# ----------------------------------------------------------------------------------------------------------------
# T = 0 analytics
# ----------------------------------------------------------------------------------------------------------------
def Jg(gam, y):
    """J_gamma(y) = int_0^inf du u^(gamma-1-y) [ |1-u|^-gamma + (1+u)^-gamma ],  0 < Re y < gamma."""
    G = special.gamma
    return G(1 - gam) * (G(gam - y) / G(1 - y) + G(y) / G(1 - gam + y)) + G(gam - y) * G(y) / G(gam)


def Ncr(gam):
    """Critical N: N_cr = (1-gamma)/2 * J_gamma(gamma/2)."""
    return float(np.real((1 - gam) / 2 * Jg(gam, gam / 2)))


def Ncr_closed(gam):
    """Equivalent closed form (1-gamma)/2 Gamma(gamma/2)^2/Gamma(gamma) (1 + 1/cos(pi gamma/2))."""
    G = special.gamma
    return (1 - gam) / 2 * G(gam / 2) ** 2 / G(gam) * (1 + 1 / np.cos(np.pi * gam / 2))


def eps_beta(gam, beta):
    """epsilon(beta) = (1-gamma)/2 J_gamma(gamma/2 + i beta): the value of N at which Delta ~ |w|^(gamma/2 +- i beta)."""
    return np.real((1 - gam) / 2 * Jg(gam, gam / 2 + 1j * np.asarray(beta, float)))


def beta_of_N(gam, N, bmax=40.0):
    """Solve eps_beta(gam, beta) = N for beta > 0.  Returns 0 for N >= N_cr and nan if beta would exceed bmax."""
    if N >= Ncr(gam):
        return 0.0
    if not eps_beta(gam, bmax) < N:
        return float("nan")
    return optimize.brentq(lambda b: eps_beta(gam, b) - N, 0.0, bmax, xtol=1e-14, rtol=1e-13)


# ----------------------------------------------------------------------------------------------------------------
# kernels: f(k) = V(2 pi T k) with exact block sums
# ----------------------------------------------------------------------------------------------------------------
class _Kernel:
    kt = 64

    def _init_tab(self):
        k = np.arange(1, self.kt + 1, dtype=float)
        self.tab = np.concatenate([[0.0], np.cumsum(self.f(k))])

    def _em(self, A, w):
        """sum_{k=A+1/2}^{A+w-1/2} f(k) for A + 1/2 > kt (midpoint Euler-Maclaurin)."""
        B = A + w
        return (self.integ(A, w) - (self.fp(B) - self.fp(A)) / 24.0
                + 7.0 / 5760.0 * (self.fppp(B) - self.fppp(A)))

    def cum(self, k):
        """sum_{j=1}^k f(j) for k >= 0 (integer if k <= kt)."""
        k = np.atleast_1d(np.asarray(k, float))
        out = np.empty_like(k)
        sm = k <= self.kt
        out[sm] = self.tab[np.rint(k[sm]).astype(int)]
        kb = k[~sm]
        out[~sm] = self.tab[self.kt] + self._em(np.full_like(kb, self.kt + 0.5), kb - self.kt)
        return out

    def blocksum(self, k1, w):
        """sum_{k=k1}^{k1+w-1} f(k), k1 >= 1."""
        k1, w = np.broadcast_arrays(np.asarray(k1, float), np.asarray(w, float))
        out = np.empty(k1.shape)
        big = k1 > self.kt
        out[big] = self._em(k1[big] - 0.5, w[big])
        sm = ~big
        out[sm] = self.cum(k1[sm] + w[sm] - 1) - self.tab[np.rint(k1[sm] - 1).astype(int)]
        return out


class PowerKernel(_Kernel):
    """f(k) = k^-gamma (the prefactor K = (g/2 pi T)^gamma is applied by the caller)."""

    def __init__(self, gam):
        self.gam = float(gam)
        self._init_tab()

    def f(self, k):
        return k ** (-self.gam)

    def fp(self, k):
        return -self.gam * k ** (-self.gam - 1)

    def fppp(self, k):
        g = self.gam
        return -g * (g + 1) * (g + 2) * k ** (-g - 3)

    def integ(self, A, w):
        g = self.gam
        L = np.log1p(w / A)
        if abs(1 - g) < 1e-12:
            return L
        return A ** (1 - g) * np.expm1((1 - g) * L) / (1 - g)


class LogKernel(_Kernel):
    """f(k) = (lam/2) log(1 + (c/k)^2),  c = Lambda/(2 pi T):  V(W) = (lam/2) log(1 + Lambda^2/W^2)."""

    def __init__(self, lam, c):
        self.lam, self.c = float(lam), float(c)
        self._init_tab()

    def f(self, k):
        return 0.5 * self.lam * np.log1p((self.c / k) ** 2)

    def fp(self, k):
        c2 = self.c ** 2
        return -self.lam * c2 / (k * (k * k + c2))

    def fppp(self, k):
        # third derivative of (lam/2)[log(k^2+c^2) - 2 log k]
        c2 = self.c ** 2
        s = k * k + c2
        return self.lam * ((2 * k ** 3 - 6 * k * c2) / s ** 3 - 2 / k ** 3)

    def integ(self, A, w):
        # int_A^B f dk with F(k) = (lam/2)[k log(1+c^2/k^2) + 2 c arctan(k/c)]; the arctan difference is combined
        # analytically so that neither k << c nor k >> c loses precision.
        c = self.c
        B = A + w
        out = 0.5 * self.lam * (B * np.log1p((c / B) ** 2) - A * np.log1p((c / A) ** 2)
                                + 2 * c * np.arctan(w * c / (c * c + A * B)))
        thin = w < 1e-5 * A
        if np.any(thin):
            km = A[thin] + 0.5 * w[thin]
            out[thin] = w[thin] * self.f(km)
        return out


# ----------------------------------------------------------------------------------------------------------------
# grid and matrices
# ----------------------------------------------------------------------------------------------------------------
def make_grid(n0, r, mmax):
    """Blocks [a_j, a_j + w_j): unit blocks for a < n0, then odd widths w ~ (r-1) a up to mmax.
    Returns a, w, m (floats; exact integers below 2^50)."""
    a, w = [], []
    cur = 0
    while cur < n0:
        a.append(float(cur)); w.append(1.0); cur += 1
    cur_f = float(cur)
    while cur_f < mmax:
        if cur_f < 2.0 ** 50:
            ww = int((r - 1) * cur_f)
            if ww % 2 == 0:
                ww += 1
            ww = float(max(ww, 1))
        else:
            ww = (r - 1) * cur_f
        a.append(cur_f); w.append(ww); cur_f += ww
    a = np.array(a); w = np.array(w)
    return a, w, a + 0.5 * (w - 1)


def build(kern, grid):
    """Block-summed kernels Sm[i,j] = sum_{m' in block j, m' != m_i} f(|m_i-m'|), Sp[i,j] = sum_{m' in block j} f(m_i+m'+1),
    and H[i] = sum_{k=1}^{m_i} f(k)."""
    a, w, m = grid
    n = len(m)
    mi = m[:, None]
    aj = a[None, :]
    wj = np.broadcast_to(w[None, :], (n, n))
    Sm = np.empty((n, n))
    iu = np.triu_indices(n, 1)
    il = np.tril_indices(n, -1)
    k1u = (aj - mi)[iu]
    Sm[iu] = kern.blocksum(k1u, wj[iu])
    k1l = (mi - aj - wj + 1.0)[il]
    Sm[il] = kern.blocksum(k1l, wj[il])
    Sm[np.diag_indices(n)] = 2.0 * kern.cum(0.5 * (w - 1))
    Sp = kern.blocksum((mi + aj + 1.0).ravel(), wj.ravel()).reshape(n, n)
    H = kern.cum(m)
    return Sm, Sp, H


def lin_eigs(K, grid, mats, nev=4, vec=False, sym=True):
    """Largest eigenvalues N_k of the linearized gap equation at fixed K = (g/2 pi T)^gamma:
    A_i D_i = (1/N) sum_j K (Sm+Sp)_ij D_j / nu_j,  A_i = 1 + 2 K H_i / nu_i.  T is a pairing onset temperature for N = N_k.
    For kernels with the coupling inside f (LogKernel) call with K = 1."""
    a, w, m = grid
    Sm, Sp, H = mats
    nu = 2 * m + 1
    A = 1 + 2 * K * H / nu
    S = K * (Sm + Sp)
    n = len(m)
    if sym:
        St = w[:, None] * S
        St = 0.5 * (St + St.T)
        d = np.sqrt(1.0 / (nu * w * A))
        Hs = St * d[:, None] * d[None, :]
        if vec:
            ev, U = linalg.eigh(Hs, subset_by_index=[n - nev, n - 1])
            return ev[::-1], (U * (d * nu)[:, None])[:, ::-1]      # D_j = nu_j d_j u_j
        ev = linalg.eigh(Hs, eigvals_only=True, subset_by_index=[n - nev, n - 1])
        return ev[::-1]
    Mx = S / nu[None, :] / A[:, None]
    ev = linalg.eigvals(Mx)
    ev = ev[np.argsort(-ev.real)]
    return ev[:nev]


def lin_eigs_deflated(K, grid, mats, nev=4):
    """Same eigenvalues as lin_eigs, for K >> 1, where N_0 ~ K exceeds the others by many orders of magnitude.
    The m = 0 component is eliminated exactly (Schur complement): with H = [[H00, h^T], [h, Hr]],
        N_0 - H00 = h^T (N_0 - Hr)^-1 h,      N_k = eig_k[ Hr - h h^T / (H00 - N_k) ],  k >= 1.
    Returns (N_0 - K, array of N_1 .. N_{nev-1}); both are free of the cancellation that limits lin_eigs."""
    a, w, m = grid
    Sm, Sp, H = mats
    nu = 2 * m + 1
    A = 1 + 2 * K * H / nu
    St = w[:, None] * (K * (Sm + Sp))
    St = 0.5 * (St + St.T)
    d = np.sqrt(1.0 / (nu * w * A))
    Hs = St * d[:, None] * d[None, :]
    H00 = Hs[0, 0]
    h = Hs[1:, 0]
    Hr = Hs[1:, 1:]
    n = len(h)
    x = 0.0
    for _ in range(6):
        x = h @ linalg.solve((H00 + x) * np.eye(n) - Hr, h, assume_a="sym")
    C = Hr - np.outer(h, h) / H00
    ev, U = linalg.eigh(C, subset_by_index=[n - (nev - 1), n - 1])
    ev = ev[::-1]; U = U[:, ::-1]
    # first-order correction for 1/(H00 - N) - 1/H00
    ev = ev - (U.T @ h) ** 2 * (1.0 / (H00 - ev) - 1.0 / H00)
    return x + (H00 - K), ev


def grid_for(gam, T, n0=64, r=1.05, wmax=None):
    """Grid reaching w_max/g = 10^(4/gamma) (at least 10^6) at temperature T (in units of g)."""
    if wmax is None:
        wmax = 10.0 ** max(6.0, 4.0 / gam)
    return make_grid(n0, r, wmax / (2 * np.pi * T))


class GammaLin:
    """Linearized gap equation of the gamma model on one compressed grid that covers T >= Tmin (units g = 1)."""

    def __init__(self, gam, Tmin=1e-6, n0=64, r=1.05, wmax=None):
        self.gam = gam
        self.grid = grid_for(gam, Tmin, n0, r, wmax)
        self.wmax = 10.0 ** max(6.0, 4.0 / gam) if wmax is None else wmax
        self.kern = PowerKernel(gam)
        self.mats = build(self.kern, self.grid)
        self.n = len(self.grid[2])

    def _cut(self, T):
        mmax = self.wmax / (2 * np.pi * T)
        n = int(np.searchsorted(self.grid[2], mmax)) + 1
        n = min(n, self.n)
        g = tuple(x[:n] for x in self.grid)
        Sm, Sp, H = self.mats
        return g, (Sm[:n, :n], Sp[:n, :n], H[:n])

    def eigs(self, T, nev=4, vec=False):
        g, mats = self._cut(T)
        K = (1.0 / (2 * np.pi * T)) ** self.gam
        return lin_eigs(K, g, mats, nev=nev, vec=vec)

    def eigs_split(self, T, nev=4):
        """(N_0 - K, [N_1, ...]) with the deflated solver when K > 10^3."""
        g, mats = self._cut(T)
        K = (1.0 / (2 * np.pi * T)) ** self.gam
        if K > 1e3:
            return lin_eigs_deflated(K, g, mats, nev=nev)
        ev = lin_eigs(K, g, mats, nev=nev)
        return ev[0] - K, ev[1:]

    def Tc(self, N, k=0, lo=None, hi=None):
        """Temperature at which the k-th eigenvalue equals N (root in log T)."""
        fun = lambda lt: self.eigs(np.exp(lt), nev=k + 1)[k] - N
        lo = np.log(lo if lo else 2 * np.pi * 0 + 1e-5)
        hi = np.log(hi if hi else 10.0)
        return float(np.exp(optimize.brentq(fun, lo, hi, xtol=1e-11, rtol=1e-12)))


# ----------------------------------------------------------------------------------------------------------------
# nonlinear gap equation
# ----------------------------------------------------------------------------------------------------------------
def gap_residual(D, K, N, grid, mats):
    a, w, m = grid
    Sm, Sp, H = mats
    nu = 2 * m + 1
    R = np.sqrt(nu ** 2 + D ** 2)
    one_minus_h = D ** 2 / (R * (R + nu))            # 1 - nu/R without cancellation
    X = 2 * K * H - K * ((Sm - Sp) @ one_minus_h)
    rhs = (K / N) * ((Sm + Sp) @ (D / R))
    return rhs / (1 + X / nu) - D, X


def solve_gap(K, N, grid, mats, D0, tol=1e-11, maxit=200, verbose=False, **unused):
    """Damped Newton iteration for D_m = Delta(w_m)/(pi T), with the analytic Jacobian of
    G_i(D) = D_i (1 + X_i/nu_i) - (K/N) sum_j (Sm+Sp)_ij D_j/R_j.   Returns D, X, iterations, relative residual."""
    a, w, m = grid
    Sm, Sp, H = mats
    nu = 2 * m + 1
    Sd = K * (Sm - Sp)
    Ss = (K / N) * (Sm + Sp)

    def G(D):
        R = np.sqrt(nu ** 2 + D ** 2)
        X = 2 * K * H - Sd @ (D ** 2 / (R * (R + nu)))
        return D * (1 + X / nu) - Ss @ (D / R), X, R

    D = np.abs(D0).copy()
    g, X, R = G(D)
    for it in range(maxit):
        scale = max(np.max(np.abs(D)), 1e-300)
        err = np.max(np.abs(g)) / scale
        if err < tol:
            break
        J = -(D / nu)[:, None] * Sd * (nu * D / R ** 3)[None, :] - Ss * (nu ** 2 / R ** 3)[None, :]
        J[np.diag_indices(len(D))] += 1 + X / nu
        step = linalg.solve(J, -g)
        t = 1.0
        while True:
            Dn = D + t * step
            if np.all(Dn > 0):
                gn, Xn, Rn = G(Dn)
                if np.max(np.abs(gn)) < (1 - 0.3 * t) * np.max(np.abs(g)) or t < 1e-6:
                    break
            t *= 0.5
            if t < 1e-12:
                Dn = np.abs(Dn); gn, Xn, Rn = G(Dn)
                break
        D, g, X, R = Dn, gn, Xn, Rn
    if verbose:
        print("   solve_gap: it=%d err=%.2e D0=%.6g" % (it, err, D[0]))
    return D, X, it, err
