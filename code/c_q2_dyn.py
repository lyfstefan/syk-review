"""q=2 chapter, part 4: real-time dynamics.  psi_i(t) = sum_j U_ij(t) psi_j,  U(t) = exp(J t)  (J_ij the coupling matrix).

  (a) infinite-temperature autocorrelation C(t) = (1/N) Tr U(t): large N J_1(2Jt)/(Jt); exact finite-N average and the
      1/N term [Theta(2N/J - t) - J_0(2Jt)]/(2N); sample-to-sample variance versus sum_k k J_2k(2Jt)^2 (4/N^2)
  (b) finite temperature G^>(t) = int A(w) e^{-iwt}/(1+e^{-beta w}) dw: Fermi-edge term -iT/(J sinh(pi T t)) and band-edge t^(-3/2) terms
  (c) squared anticommutator N E U_ij(t)^2 (i != j) versus 1 - C(t)^2; late-time value
  (d) exact-diagonalization check at N = 8 of {psi_i(t),psi_j} = U_ij, of the OTOC formula and of the operator size 1
  (e) Lanczos coefficients of the semicircle (b_n = J) and Krylov complexity K(t) -> 16 J t/(3 pi)
Writes ../figures/data_c_q2_dyn.npz
"""
import numpy as np
from scipy.special import j0, j1, jv
from scipy.linalg import expm
import c_q2_lib as L

rng = np.random.default_rng(21)

if __name__ == "__main__":
    out = {}
    # ---------------- (a) autocorrelation at infinite temperature
    N = 64
    x, V = L.oscillator_nodes(64 * N); eps_nodes = x * np.sqrt(2.0 / N)
    wts = (V[0:N:2] ** 2).sum(0)                                   # exact density of positive levels on the nodes (x>0 and x<0 together)
    t = np.geomspace(0.1, 400, 600)
    Cex = np.array([(2.0 / N) * np.sum(wts * np.cos(tt * eps_nodes)) for tt in t])
    Cinf = j1(2 * t) / t
    C1 = Cinf + ((t < 2 * N) - j0(2 * t)) / (2 * N)
    print("(a) N=64 disorder-averaged C(t): exact,  J1(2t)/t,  with 1/N term")
    for tt in (1.0, 5.0, 20.0, 60.0, 120.0, 127.0, 129.0, 140.0, 200.0):
        ce = (2.0 / N) * np.sum(wts * np.cos(tt * eps_nodes))
        print(f"   Jt={tt:6.1f}:  {ce:+.6f}   {j1(2*tt)/tt:+.6f}   {j1(2*tt)/tt + ((tt < 2*N) - j0(2*tt))/(2*N):+.6f}")
    E = np.array([L.levels(N, rng) for _ in range(20000)])
    print("    sample variance of C(t) at N=64 (20000 samples) vs (4/N^2) sum_k k J_2k(2t)^2 and its limits (4/N^2) t/(2 pi), 1/N")
    k = np.arange(1, 400)
    for tt in (2.0, 10.0, 40.0, 100.0, 200.0):
        c = (2.0 / N) * np.cos(tt * E).sum(1)
        print(f"   Jt={tt:6.1f}:  MC {c.var():.3e}  mean {c.mean():+.5f} | formula {4/N**2*np.sum(k*jv(2*k, 2*tt)**2):.3e}   ramp {4/N**2*tt/(2*np.pi):.3e}   plateau {1/N:.3e}")
    one = L.levels(400, rng); C400 = np.array([(2.0 / 400) * np.cos(tt * one).sum() for tt in t])
    out.update(t=t, C64=Cex, Cinf=Cinf, C64_1=C1, C400=C400)

    # ---------------- (b) finite temperature
    ng = 400000
    th = (np.arange(ng) + 0.5) * np.pi / ng - np.pi / 2; w = 2 * np.sin(th); wt = (2 / np.pi) * np.cos(th) ** 2 * np.pi / ng
    tb = np.geomspace(0.3, 300, 400)
    Gs = {}
    print("(b) G^>(t) at large N: numerical integral vs asymptotic form (Fermi edge + band edges)")
    for T in (0.0, 0.05, 0.2):
        nF = (w > 0).astype(float) if T == 0 else 1 / (1 + np.exp(-w / T))
        G = np.array([np.sum(wt * nF * np.exp(-1j * w * tt)) for tt in tb])
        Gs[T] = G
        n2 = 1.0 if T == 0 else 1 / (1 + np.exp(-2 / T))
        for tt in (10.0, 40.0, 150.0):
            g = np.sum(wt * nF * np.exp(-1j * w * tt))
            fermi = -1j / (np.pi * tt) if T == 0 else -1j * T / np.sinh(np.pi * T * tt)
            edge = (n2 * np.exp(-1j * (2 * tt - 0.75 * np.pi)) + (1 - n2) * np.exp(1j * (2 * tt - 0.75 * np.pi))) / (2 * np.sqrt(np.pi) * tt ** 1.5)
            print(f"   T={T:4.2f} Jt={tt:5.0f}: G = {g.real:+.3e}{g.imag:+.3e}i   asymptotic {(fermi+edge).real:+.3e}{(fermi+edge).imag:+.3e}i"
                  f"   |Fermi| = {abs(fermi):.2e}, |edge| ~ {1/(2*np.sqrt(np.pi)*tt**1.5):.2e}")
    out.update(tb=tb, G0=Gs[0.0], G005=Gs[0.05], G02=Gs[0.2])

    # ---------------- (c) squared anticommutator
    print("(c) N E U_ij^2 (i != j), E U_ii^2, versus 1 - C(t)^2 with C = J1(2t)/t")
    tc = np.concatenate([np.linspace(0.0, 6, 61), np.geomspace(6.5, 2000, 40)])
    res = {}
    for N, ns in ((32, 200), (128, 40)):
        off = np.zeros(len(tc)); dia = np.zeros(len(tc))
        for _ in range(ns):
            Jm = L.sample_J(N, rng); lam, W = np.linalg.eigh(1j * Jm)
            for a, tt in enumerate(tc):
                U = ((W * np.exp(-1j * lam * tt)) @ W.conj().T).real
                d2 = np.sum(np.diag(U) ** 2); dia[a] += d2 / N; off[a] += (np.sum(U ** 2) - d2) / (N * (N - 1))
        off /= ns; dia /= ns; res[N] = (off, dia)
        for tt in (0.5, 1.0, 2.0, 5.0, 2000.0):
            a = np.argmin(abs(tc - tt)); c = j1(2 * tc[a]) / tc[a]
            print(f"   N={N:4d} Jt={tc[a]:7.1f}:  N E U_ij^2 = {N*off[a]:.4f}   1 - C^2 = {1-c*c:.4f}   E U_ii^2 = {dia[a]:.5f}  (C^2 = {c*c:.5f}; 2/N = {2/N:.5f})")
    out.update(tc=tc, off32=res[32][0], off128=res[128][0], dia32=res[32][1], dia128=res[128][1])

    # ---------------- (d) exact diagonalization check, N = 8
    N = 8; n = N // 2
    X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0 + 0j, -1]); I2 = np.eye(2)
    def kron(ops):
        m = np.array([[1.0 + 0j]])
        for o in ops: m = np.kron(m, o)
        return m
    psi = []
    for a in range(n):
        psi.append(kron([Z] * a + [X] + [I2] * (n - a - 1)) / np.sqrt(2)); psi.append(kron([Z] * a + [Y] + [I2] * (n - a - 1)) / np.sqrt(2))
    Jm = L.sample_J(N, rng)
    H = sum(1j * Jm[i, j] * psi[i] @ psi[j] for i in range(N) for j in range(i + 1, N))
    eps = np.linalg.eigvalsh(1j * Jm)[n:]
    Emb = np.linalg.eigvalsh(H)
    Epred = np.sort([0.5 * np.sum(eps * np.array(s)) for s in np.ndindex(*(2,) * n) for s in [2 * np.array(s) - 1]])
    print(f"(d) N=8 ED: max |E_ED - (1/2) sum s_k eps_k| = {abs(Emb-Epred).max():.2e}")
    tt = 1.7; beta = 1.3
    Ut = expm(1j * H * tt); p0t = Ut @ psi[0] @ Ut.conj().T
    U = expm(Jm * tt)
    acomm = p0t @ psi[3] + psi[3] @ p0t
    rho = expm(-beta * H); rho /= np.trace(rho)
    F = np.trace(rho @ p0t @ psi[3] @ p0t @ psi[3])
    G = np.trace(rho @ p0t @ psi[3])
    X0 = p0t; size = N / 2 + np.trace(X0.conj().T @ sum(p @ X0 @ p for p in psi)) / np.trace(X0.conj().T @ X0)
    print(f"    |{{psi_1(t),psi_4}} - U_14| = {abs(acomm - U[0,3]*np.eye(2**n)).max():.2e};  OTOC {F:.6f} vs U_14 <psi_1(t)psi_4> - 1/4 = {U[0,3]*G-0.25:.6f};  size of psi_1(t) = {size.real:.10f}")

    # ---------------- (e) Lanczos coefficients and Krylov complexity
    ng = 20000; th = (np.arange(ng) + 0.5) * np.pi / ng; xw = 2 * np.cos(th); ww = (2 / np.pi) * np.sin(th) ** 2 * np.pi / ng
    v = np.sqrt(ww); vprev = np.zeros(ng); b = []; bprev = 0.0
    for _ in range(10):
        u = xw * v - bprev * vprev; u -= (u @ v) * v
        bn = np.linalg.norm(u); b.append(bn); vprev, v, bprev = v, u / bn, bn
    print("(e) Lanczos coefficients b_1..b_10 of the semicircle (units J):", np.round(b, 8))
    nn = np.arange(0, 400)
    for tt in (10.0, 40.0, 100.0):
        phi = (nn + 1) * jv(nn + 1, 2 * tt) / tt
        print(f"    Jt={tt:5.0f}: sum phi_n^2 = {np.sum(phi**2):.8f};  K(t)/(Jt) = {np.sum(nn*phi**2)/tt:.4f}   (16/(3 pi) = {16/(3*np.pi):.4f})")
    np.savez("../figures/data_c_q2_dyn.npz", **out)
