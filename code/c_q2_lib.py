"""Common tools for the q=2 chapter (prefix c_q2).

Model: H = i sum_{i<j} J_ij psi_i psi_j,  {psi_i,psi_j} = delta_ij,  E J_ij^2 = J^2/N  (J = 1 below).
h = iJ is Hermitian with eigenvalues +-eps_k (k = 1..N/2); H = sum_k eps_k (c_k^+ c_k - 1/2).

Functions
  sample_J(N, rng)            real antisymmetric coupling matrix
  levels(N, rng)              the N/2 non-negative single-particle energies eps_k (sorted)
  modes(Jm)                   eps_k and the real orthogonal O with J = O [eps_k i sigma_y blocks] O^T
  hermite_table(nmax, xi)     normalized oscillator functions phi_k(xi), k < nmax (scaled recurrence, no overflow)
  density_exact(N, eps)       exact mean density of the positive levels of the antisymmetric (class D) ensemble
  oscillator_nodes(nbig)      Golub-Welsch nodes and eigenvectors of the truncated position operator
  sff_det(N, t, beta, ...)    exact disorder-averaged |Z(beta+it)|^2 as an N/2 x N/2 determinant
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal


def sample_J(N, rng, J=1.0):
    A = rng.normal(size=(N, N)) * (J / np.sqrt(N))
    A = np.triu(A, 1)
    return A - A.T


def levels(N, rng, J=1.0):
    """Non-negative single-particle energies eps_1 <= ... <= eps_{N/2} of h = iJ."""
    Jm = sample_J(N, rng, J)
    lam = np.linalg.eigvalsh(1j * Jm)
    return lam[N // 2:]


def modes(Jm):
    """Return eps (N/2,) >= 0 and real orthogonal O (N,N) with columns (x_1, y_1, x_2, y_2, ...) such that
    Jm = O B O^T,  B = direct sum of eps_k [[0,1],[-1,0]].  Then H = i sum_k eps_k chi_{2k-1} chi_{2k}, chi = O^T psi."""
    N = Jm.shape[0]
    lam, V = np.linalg.eigh(1j * Jm)            # h v = lam v
    eps = lam[N // 2:]
    v = V[:, N // 2:]                           # eigenvectors with +eps
    # h (x + i y)/sqrt2 = eps (x + i y)/sqrt2  <=>  J x = eps y... fixed by the check below
    x = np.sqrt(2) * v.real
    y = np.sqrt(2) * v.imag
    O = np.empty((N, N))
    O[:, 0::2] = x
    O[:, 1::2] = -y
    return eps, O


def hermite_table(nmax, xi):
    """phi_k(xi) for k = 0..nmax-1 (shape (nmax, len(xi))), orthonormal on the real line.
    Uses the three-term recurrence with a running logarithmic scale to avoid under/overflow."""
    xi = np.asarray(xi, float)
    out = np.empty((nmax, xi.size))
    logs = -0.5 * xi ** 2 - 0.25 * np.log(np.pi)
    pm1 = np.zeros_like(xi)
    p = np.ones_like(xi)
    out[0] = p * np.exp(logs)
    for k in range(nmax - 1):
        pn = np.sqrt(2.0 / (k + 1)) * xi * p - np.sqrt(k / (k + 1.0)) * pm1
        pm1, p = p, pn
        s = np.maximum(np.abs(p), 1e-300)
        big = s > 1e100
        if big.any():
            p[big] /= s[big]; pm1[big] /= s[big]; logs[big] += np.log(s[big])
        out[k + 1] = p * np.exp(logs)
    return out


def density_exact(N, eps, J=1.0):
    """Exact mean density of the N/2 positive levels, rho(eps) = sum_k <delta(eps-eps_k)>, eps > 0.
    In xi = eps sqrt(N/2)/J the joint law is that of class D, and rho = 2 sum_{k<N/2} phi_{2k}(xi)^2 dxi/deps."""
    sc = np.sqrt(N / 2.0) / J
    ph = hermite_table(N, np.asarray(eps) * sc)
    return 2.0 * (ph[0::2] ** 2).sum(0) * sc


def oscillator_nodes(nbig):
    """Eigenvalues x_a and eigenvectors V[k, a] = <k|x_a> of the position operator truncated to nbig levels."""
    off = np.sqrt(np.arange(1, nbig) / 2.0)
    x, V = eigh_tridiagonal(np.zeros(nbig), off)
    return x, V


class SFFDet:
    """Exact average of |Z(beta+it)|^2 = prod_k [2cosh(beta eps_k) + 2cos(t eps_k)] over the antisymmetric ensemble.

    The positive levels form a determinantal process with kernel 2 sum_{k<N/2} phi_{2k} phi_{2k}, so that
        <prod_k w(eps_k)> = det_{j,k<N/2} <2j| w(eps(x)) |2k>,   eps = x J sqrt(2/N).
    The matrix elements are evaluated with the truncated position operator (nbig levels); the truncation is
    checked by doubling nbig."""

    def __init__(self, N, J=1.0, nbig=None):
        self.N, self.J = N, J
        self.nbig = nbig or 24 * N
        x, V = oscillator_nodes(self.nbig)
        self.eps = x * J * np.sqrt(2.0 / N)
        self.Ve = V[0:N:2, :]                   # rows 0,2,...,N-2

    def logavg(self, w):
        """log <prod_k w(eps_k)> and its sign, for a weight array w evaluated at self.eps."""
        M = (self.Ve * w) @ self.Ve.T
        s, ld = np.linalg.slogdet(M)
        return s, ld

    def log_sff(self, t, beta=0.0):
        w = 2 * np.cosh(beta * self.eps) + 2 * np.cos(t * self.eps)
        if beta > 0:                             # nodes far outside the band carry zero weight in the first N levels
            w = np.where(np.abs(self.eps) < 6 * self.J, w, 0.0)
        return self.logavg(w)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # check 1: normal-mode decomposition
    Jm = sample_J(10, rng); eps, O = modes(Jm)
    B = np.zeros((10, 10))
    for k in range(5):
        B[2 * k, 2 * k + 1] = eps[k]; B[2 * k + 1, 2 * k] = -eps[k]
    print("modes: |O B O^T - J| =", abs(O @ B @ O.T - Jm).max(), " |O^T O - 1| =", abs(O.T @ O - np.eye(10)).max())
    # check 2: exact density is normalized and has second moment J^2 (N-1)/2
    for N in (8, 64, 512):
        e = np.linspace(0, 3.2, 400001)
        r = density_exact(N, e)
        print(f"N={N}: int rho = {np.trapz(r, e):.10f} (N/2 = {N/2}),  int eps^2 rho = {np.trapz(r*e*e, e):.8f} (exact {(N-1)/2})")
    # check 3: determinant formula against direct sampling at small N
    N = 8; S = SFFDet(N)
    E = np.array([levels(N, rng) for _ in range(400000)])
    for t in (0.5, 2.0, 5.0, 12.0):
        mc = np.prod(2 + 2 * np.cos(t * E), axis=1)
        s, ld = S.log_sff(t)
        print(f"N=8 t={t}: det {s*np.exp(ld):.4f}   MC {mc.mean():.4f} +- {mc.std()/np.sqrt(len(mc)):.4f}")
