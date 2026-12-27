"""q=2 chapter, part 1: single-particle spectrum of the antisymmetric ensemble and the ground-state energy.

Checks printed:
  (a) exact mean ground-state energy E_0 = -(1/2) sum_k eps_k from the exact density, versus -2JN/(3 pi) and the 1/N correction
  (b) Monte Carlo mean and variance of E_0 (prediction: Var E_0 -> J^2/(2 pi^2))
  (c) largest level: E eps_max versus 2J + J N^(-2/3) <chi_TW2>,  <chi_TW2> = -1.7711
  (d) density at the origin: rho(eps) = (N/(pi J)) [1 + sin(2 N eps/J)/(2 N eps/J)]
  (e) spacing ratio of the single-particle levels (GUE 0.5996, GOE 0.5307)
  (f) thermodynamics from sampled levels: log Z/N at beta J = 20 versus the large-N value 4.25721, and C/(N T) -> pi/(6J)
Writes ../figures/data_c_q2_spectrum.npz
"""
import numpy as np
import c_q2_lib as L

J = 1.0
rng = np.random.default_rng(11)


def density_even_sum(N, xi):
    """2 sum_{k<N/2} phi_{2k}(xi)^2 without storing the table."""
    logs = -0.5 * xi ** 2 - 0.25 * np.log(np.pi)
    pm1 = np.zeros_like(xi); p = np.ones_like(xi)
    acc = (p * np.exp(logs)) ** 2
    for k in range(N - 2):
        pn = np.sqrt(2.0 / (k + 1)) * xi * p - np.sqrt(k / (k + 1.0)) * pm1
        pm1, p = p, pn
        s = np.maximum(np.abs(p), 1e-300); big = s > 1e100
        if big.any():
            p[big] /= s[big]; pm1[big] /= s[big]; logs[big] += np.log(s[big])
        if k % 2 == 1:
            acc += (p * np.exp(logs)) ** 2
    return 2 * acc


def E0_exact(N):
    """Exact E[E_0] = -(1/2) int_0^inf eps rho(eps) d eps by composite Gauss-Legendre quadrature in xi."""
    xmax = np.sqrt(2.0 * N) + 12.0
    npan = max(8, int(N))                     # ~N/2 oscillations of the density; 16 points per panel
    xg, wg = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(0, xmax, npan + 1)
    mid = 0.5 * (edges[1:] + edges[:-1]); half = 0.5 * (edges[1:] - edges[:-1])
    x = (mid[:, None] + half[:, None] * xg[None, :]).ravel()
    w = (half[:, None] * wg[None, :]).ravel()
    rho = density_even_sum(N, x)
    norm = (w * rho).sum()
    m1 = (w * rho * x).sum() * J * np.sqrt(2.0 / N)
    m2 = (w * rho * x * x).sum() * J ** 2 * 2.0 / N
    return -0.5 * m1, norm, m2


if __name__ == "__main__":
    out = {}
    # ---------------- (a) exact ground-state energy
    print("(a) exact mean ground-state energy")
    print("   N      E0/N            N^2 (E0/N + 2/(3pi))    [norm - N/2]   [m2 - (N-1)/2]")
    Ns = np.array([4, 8, 16, 32, 64, 128, 256, 512, 1024])
    e0 = []
    for N in Ns:
        e, nrm, m2 = E0_exact(int(N))
        e0.append(e)
        print(f"{N:5d}  {e/N:.12f}  {N*N*(e/N + 2/(3*np.pi)):+.6f}              {nrm-N/2:+.1e}       {m2-(N-1)/2:+.1e}")
    e0 = np.array(e0)
    print(f"   prediction for the last column but two: -5/(48 pi) = {-5/(48*np.pi):.6f};  -2/(3 pi) = {-2/(3*np.pi):.10f}")
    out.update(Ns=Ns, E0exact=e0)

    # ---------------- (b),(c) Monte Carlo
    print("(b,c) Monte Carlo: E0 mean/variance, largest level")
    mcN = [16, 64, 256, 512]; mcS = [40000, 10000, 2000, 600]
    res = []
    for N, ns in zip(mcN, mcS):
        E = np.array([L.levels(N, rng) for _ in range(ns)])
        E0 = -0.5 * E.sum(1); emax = E[:, -1]
        ex = E0_exact(N)[0]
        res.append((N, E0.mean(), E0.std() / np.sqrt(ns), E0.var(), emax.mean(), emax.std() / np.sqrt(ns)))
        print(f"  N={N:4d} ({ns} samples): <E0> = {E0.mean():.4f} +- {E0.std()/np.sqrt(ns):.4f} (exact {ex:.4f});  Var E0 = {E0.var():.4f} "
              f"+- {E0.var()*np.sqrt(2/ns):.4f} (1/(2pi^2) = {1/(2*np.pi**2):.4f});  <eps_max> = {emax.mean():.4f} +- {emax.std()/np.sqrt(ns):.4f} "
              f"(2 - 1.7711 N^-2/3 = {2-1.7711*N**(-2/3):.4f})")
    out.update(mc=np.array(res))

    # ---------------- (d) density near the origin and over the band (N = 16 for the figure)
    N = 16
    eps = np.linspace(1e-6, 2.6, 1301)
    rho = L.density_exact(N, eps)
    a = 2 * N * eps / J
    local = N / (np.pi * J) * (1 + np.sin(a) / a)
    semi = N * np.sqrt(np.clip(4 * J * J - eps ** 2, 0, None)) / (2 * np.pi * J * J)
    print(f"(d) N=16: rho(0) = {rho[0]:.5f}, 2N/(pi J) = {2*N/np.pi:.5f};  max |rho - local formula| for eps < 0.3: {abs(rho-local)[eps<0.3].max():.4f}")
    for N2 in (64, 256):
        e2 = np.linspace(1e-6, 20 * np.pi / (2 * N2), 400); a2 = 2 * N2 * e2
        r2 = L.density_exact(N2, e2); l2 = N2 / np.pi * (1 + np.sin(a2) / a2)
        print(f"    N={N2}: rho(0)/(N/pi) = {r2[0]/(N2/np.pi):.6f};  max relative deviation from the local formula over 10 spacings: {abs(r2/l2-1).max():.2e}")
    Esamp = np.concatenate([L.levels(16, rng) for _ in range(40000)])
    hist, edges = np.histogram(Esamp, bins=130, range=(0, 2.6))
    hist = hist / 40000 / (edges[1] - edges[0])
    out.update(eps16=eps, rho16=rho, semi16=semi, local16=local, hist16=hist, edges16=edges)

    # ---------------- (e) spacing ratio of single-particle levels
    N = 1000; rs = []
    for _ in range(60):
        e = L.levels(N, rng); e = e[N // 8: 3 * N // 8]          # central part of the positive band
        s = np.diff(e); r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1]); rs.append(r)
    rs = np.concatenate(rs)
    print(f"(e) single-particle spacing ratio, N=1000, {len(rs)} ratios: <r> = {rs.mean():.4f} +- {rs.std()/np.sqrt(len(rs)):.4f}  (GUE 0.5996, GOE 0.5307, Poisson 0.3863)")
    out.update(r_sp=rs)

    # ---------------- (f) thermodynamics from sampled levels
    N = 2000
    E = np.array([L.levels(N, rng) for _ in range(8)])
    def logZ(beta):
        x = beta * E / 2
        return (np.log(2 * np.cosh(np.minimum(x, 300))) + np.maximum(x - 300, 0)).sum(1).mean() / N
    def energy(beta):
        return (-0.5 * E * np.tanh(beta * E / 2)).sum(1).mean() / N
    th = np.linspace(0, np.pi, 200001)
    lz_inf = np.trapz(np.cos(th) ** 2 * np.log(2 * np.cosh(20 * np.sin(th))), th) / np.pi
    print(f"(f) N=2000: log Z/N at beta J = 20: {logZ(20.0):.5f}; large N: {lz_inf:.5f} (review: 4.25721)")
    for T in (0.02, 0.05, 0.1):
        dT = 0.05 * T
        C = (energy(1 / (T + dT)) - energy(1 / (T - dT))) / (2 * dT)
        print(f"    T={T}: C/(N T) = {C/T:.4f}   (pi/6 = {np.pi/6:.4f})")
    print(f"    E0/N of the 8 samples: {(-0.5*E.sum(1)/N).mean():.6f} (-2/(3pi) = {-2/(3*np.pi):.6f})")
    np.savez("../figures/data_c_q2_spectrum.npz", **out)
