"""Tools for thermal (Wightman) Lanczos coefficients of the Majorana SYK model.

Conventions of the review: {psi_i, psi_j} = delta_ij, A(w) = -Im G_R(w)/pi, int A = 1.
Wightman function  G_W(t) = <psi(t - i beta/2) psi(0)> = int dw f_W(w) cos(w t),
f_W(w) = A(w) / (2 cosh(beta w/2)).  The Lanczos coefficients b_n of psi for the inner product
(A|B) = Tr[rho^{1/2} A^+ rho^{1/2} B] are the recurrence coefficients of the polynomials orthogonal with respect to f_W.

1. solve_sd: real-frequency Schwinger-Dyson solver WITHOUT broadening and with relative accuracy in the tails.
   With g(w) = A(w)/(1+e^{-beta w}) >= 0 (so that <psi(t)psi(0)> = int dw g(w) e^{-i w t}),
       sigma(w) = J^2 (g*g*...*g)(w)  (q-1 factors, ordinary convolution),
       rho_Sigma(w) = -Im Sigma_R/pi = sigma(w) + sigma(-w),
       Re Sigma_R(w) = P int dw' rho_Sigma(w')/(w - w'),
       A(w) = rho_Sigma / [(w - Re Sigma_R)^2 + (pi rho_Sigma)^2].
   The convolutions are direct sums of positive terms (np.convolve), so sigma keeps relative precision
   1e-15 arbitrarily far in the tails; an FFT would leave an absolute floor 1e-16 and the broadening eta of
   realfreq_solver.py a tail eta/(pi w^2).  Both would dominate f_W at large w and fake a slope pi T.
2. stieltjes: recurrence coefficients of a discrete symmetric measure (double precision), and an mpmath version.
3. lanczos_from_moments: exact (Fraction or mpf) recursion from the moments.
"""
import numpy as np
from scipy.special import expit


def hilbert_odd(rho, h):
    """P int dw' rho(w')/(w_i - w') on a uniform grid by the alternating-point rule (weights 2h on points with i-j odd)."""
    n = len(rho); M2 = n - 1
    m = np.arange(-M2, M2 + 1)
    K = np.where(m % 2 != 0, 2.0 / np.where(m == 0, 1, m), 0.0)
    full = np.convolve(rho, K)
    return full[M2:M2 + n]


def conv_power(g, h, p):
    """(g * g * ... * g)(w) with p factors on the same symmetric grid (direct positive sums)."""
    n = len(g); M = (n - 1) // 2
    c = g.copy(); half = M
    for _ in range(p - 1):
        c = np.convolve(c, g) * h; half += M
    return c[half - M:half + M + 1]


def solve_sd(beta, q=4, J=1.0, h=0.02, Om=30.0, tol=1e-12, mix=0.5, A0=None, maxiter=4000, verbose=False):
    """Returns w, A, info.  beta may be 0."""
    M = int(round(Om / h)); w = h * np.arange(-M, M + 1)
    nplus = expit(beta * w)
    if A0 is None:
        s = 0.6 * J
        A = np.exp(-w**2 / (2 * s**2)) / np.sqrt(2 * np.pi * s**2)
    else:
        A = A0.copy()
    err = np.inf
    for it in range(maxiter):
        g = A * nplus
        sig = J**2 * conv_power(g, h, q - 1)
        rho = sig + sig[::-1]
        re = hilbert_odd(rho, h)
        An = rho / ((w - re)**2 + (np.pi * rho)**2)
        An = 0.5 * (An + An[::-1])
        ok = (A > 1e-280) & (An > 1e-280)
        err = np.max(np.abs(np.log(An[ok] / A[ok]))) if it > 3 else np.inf
        A = np.exp((1 - mix) * np.log(np.maximum(A, 1e-300)) + mix * np.log(np.maximum(An, 1e-300))) if it > 3 else An
        if verbose and it % 20 == 0:
            print(it, err, np.sum(A) * h, flush=True)
        if err < tol:
            break
    return w, A, dict(iters=it, err=err, sumrule=np.sum(A) * h)


def wightman_weight(w, A, beta):
    """f_W(w) = A(w)/(2 cosh(beta w/2)), evaluated without overflow."""
    x = 0.5 * beta * np.abs(w)
    return A * np.exp(-x) / (1.0 + np.exp(-2 * x))


def stieltjes(x, wt, nmax):
    """b_1..b_nmax of the symmetric discrete measure sum_j wt_j delta(w - x_j) (a_n = 0 imposed).
    Componentwise three-term recurrence v_{n+1} = (x v_n - b_n v_{n-1})/b_{n+1}, v_0 = sqrt(wt/sum wt)."""
    v = np.sqrt(wt / np.sum(wt)); vm = np.zeros_like(v); b = 0.0; out = []
    for n in range(nmax):
        u = x * v - b * vm
        b = np.sqrt(np.dot(u, u)); out.append(b)
        vm, v = v, u / b
    return np.array(out)


def stieltjes_mp(x, wt, nmax, dps=60):
    """Same as stieltjes in multiprecision (gmpy2 if available, else mpmath)."""
    try:
        import gmpy2
        ctx = gmpy2.get_context(); ctx.precision = int(dps * 3.33)
        mpf, sqrt = gmpy2.mpfr, gmpy2.sqrt
    except ImportError:
        import mpmath as mp
        mp.mp.dps = dps; mpf, sqrt = mp.mpf, mp.sqrt
    X = [mpf(float(a)) for a in x]; W = [mpf(float(a)) for a in wt]
    tot = sum(W); v = [sqrt(a / tot) for a in W]; vm = [mpf(0)] * len(v); b = mpf(0); out = []
    for n in range(nmax):
        u = [xi * vi - b * vmi for xi, vi, vmi in zip(X, v, vm)]
        b = sqrt(sum(ui * ui for ui in u)); out.append(float(b))
        vm, v = v, [ui / b for ui in u]
    return np.array(out)


def lanczos_from_moments(mu, nmax, zero=0, sqrt=None):
    """b_n^2 (n = 1..nmax) from even moments mu[k] = mu_{2k} (any exact or multiprecision number type),
    via the monic orthogonal polynomials P_{n+1} = x P_n - b_n^2 P_{n-1}, b_n^2 = (P_n,P_n)/(P_{n-1},P_{n-1})."""
    def ip(p, r):                      # p, r: dict degree -> coefficient
        s = zero
        for i, pi in p.items():
            for j, rj in r.items():
                if (i + j) % 2 == 0:
                    s = s + pi * rj * mu[(i + j) // 2]
        return s
    one = mu[0] / mu[0]
    Pm, P = {}, {0: one}; nP = ip(P, P); out = []; b2 = zero
    for n in range(nmax):
        Q = {i + 1: c for i, c in P.items()}
        for i, c in Pm.items():
            Q[i] = Q.get(i, zero) - b2 * c
        nQ = ip(Q, Q); b2 = nQ / nP; out.append(b2)
        Pm, P, nP = P, Q, nQ
    return out


def chain_evolve(b, times, nkeep=None):
    """Krylov chain d phi_n/dt = b_n phi_{n-1} - b_{n+1} phi_{n+1}, phi_n(0) = delta_{n0}; b = [b_1, b_2, ...].
    Uses the eigen-decomposition of the symmetric tridiagonal L (zero diagonal, off-diagonal b):
    i^n phi_n(t) = (n| e^{i L t} |0).  Returns phi[t, n] (real)."""
    from scipy.linalg import eigh_tridiagonal
    N = len(b) + 1
    lam, V = eigh_tridiagonal(np.zeros(N), np.asarray(b))
    nk = N if nkeep is None else nkeep
    ph = np.exp(1j * np.outer(times, lam))                       # t, k
    amp = (ph * V[0][None, :]) @ V[:nk].T                         # t, n
    return (amp * ((-1j) ** np.arange(nk))[None, :]).real


if __name__ == "__main__":
    # exact check: beta = 0, q = 4 against the exact rational Lanczos coefficients of krylov_largeN.py
    exact = np.array([0.5, 0.8660254, 1.3228757, 1.7627, 2.2042, 2.6451])
    w, A, info = solve_sd(0.0, h=0.02, Om=30.0)
    b = stieltjes(w, wightman_weight(w, A, 0.0), 25)
    print("beta=0:", info, "\n b_n", np.round(b[:8], 5), "\n exact", exact)
    print(" differences", np.round(np.diff(b), 4))
