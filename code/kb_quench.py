"""Thermalization of SYK from a pure product state, by the Kadanoff-Baym equations at large N.

Majoranas are paired, H = H_SYK4(J) + H_0,  H_0 = i eps sum_k psi_{2k-1} psi_{2k}.  The initial state is the ground state of
H_0 (a product state, independent of the random couplings), so the Kadanoff-Baym equations need no Matsubara branch.
At large N the self-energy is flavor diagonal: Sigma^>_{aa}(t,t') = -J^2 [G^>_{aa}(t,t')]^3  (q=4), Sigma_{oe} = O(1/N).
Conventions: G^>_{ab}(t1,t2) = -i <psi_a(t1) psi_b(t2)>,  G^< = conj(G^>) elementwise,  G^>(t2,t1) = -G^>(t1,t2)^dagger.
"""
import numpy as np


def run(eps, J=1.0, tmax=20.0, h=0.05, ncorr=3):
    n = int(round(tmax / h)) + 1
    hm = np.array([[0, 1j * eps], [-1j * eps, 0]])
    G = np.zeros((n, n, 2, 2), complex)          # G[i,j] = G^>(t_i, t_j) for i >= j (lower triangle incl. diagonal)
    F = np.zeros((n, n, 2, 2), complex)          # F[i,j] = d/dt1 G^>(t_i,t_j)
    G[0, 0] = np.array([[-0.5j, 0.5], [-0.5, -0.5j]])

    def full(i, j):                               # G^>(t_i,t_j) for any i,j <= current
        return G[i, j] if i >= j else -G[j, i].conj().T

    def sig_gt(g):                                # g: (...,2,2) -> Sigma^> diagonal
        s = np.zeros_like(g); s[..., 0, 0] = -J**2 * g[..., 0, 0]**3; s[..., 1, 1] = -J**2 * g[..., 1, 1]**3
        return s

    def rhs_row(m):
        """F[m, j] for all j <= m, given row m of G (and all earlier rows)."""
        row = np.array([full(m, s) for s in range(m + 1)])         # G^>(t_m, t_s)
        Sg = sig_gt(row); Sl = sig_gt(row.conj())                    # Sigma^>, Sigma^< (t_m, t_s)
        SR = Sg - Sl                                                  # retarded (t_m > t_s)
        w = np.full(m + 1, h); w[0] = w[-1] = h / 2
        if m == 0: w[:] = 0
        # matrix of G^>(t_s, t_j) for s, j <= m
        Gsj = np.empty((m + 1, m + 1, 2, 2), complex)
        for s in range(m + 1):
            Gsj[s, :s + 1] = G[s, :s + 1]
            Gsj[s, s + 1:] = -np.conj(np.transpose(G[s + 1:m + 1, s], (0, 2, 1)))
        I1 = np.einsum('s,sab,sjbc->jac', w, SR, Gsj)
        # I2(j) = int_0^{t_j} Sigma^>(t_m,s) G_A(s,t_j) ds, G_A(s,t_j) = -(G^>(s,j) - G^<(s,j)) for s < t_j
        GA = -(Gsj - Gsj.conj())                                      # G^<(s,j) = conj(G^>(s,j))
        I2 = np.zeros((m + 1, 2, 2), complex)
        for j in range(1, m + 1):
            wj = np.full(j + 1, h); wj[0] = wj[-1] = h / 2
            I2[j] = np.einsum('s,sab,sbc->ac', wj, Sg[:j + 1], GA[:j + 1, j])
        Fm = -1j * (np.einsum('ab,jbc->jac', hm, row) + I1 + I2)
        return Fm

    F[0, :1] = rhs_row(0)
    E0 = []
    for m in range(1, n):
        # predictor
        G[m, :m] = G[m - 1, :m] + h * F[m - 1, :m]
        D = G[m - 1, m - 1] + h * (F[m - 1, m - 1] - F[m - 1, m - 1].conj().T)
        D[0, 0] = D[1, 1] = -0.5j; G[m, m] = D
        for _ in range(ncorr):
            Fm = rhs_row(m)
            G[m, :m] = G[m - 1, :m] + 0.5 * h * (F[m - 1, :m] + Fm[:m])
            D = G[m - 1, m - 1] + 0.5 * h * ((F[m - 1, m - 1] - F[m - 1, m - 1].conj().T) + (Fm[m] - Fm[m].conj().T))
            D[0, 0] = D[1, 1] = -0.5j; G[m, m] = D
        F[m, :m + 1] = rhs_row(m)
    t = np.arange(n) * h
    oe = np.array([G[i, i, 0, 1] for i in range(n)])      # G^>_{oe}(t,t) = -i <psi_o psi_e>
    return t, G, oe


def energy(t, G, eps, J=1.0, q=4):
    """E/N = <H_0>/N + <H_4>/N;  <H_0>/N = -(eps/2) G^>_oe(t,t);
    <H_4>/N = -(i/q) int_0^t dt' [Sigma^>(t,t') G^<(t',t) - Sigma^<(t,t') G^>(t',t)]_aa (flavor average)."""
    h = t[1] - t[0]; out = []
    for m in range(len(t)):
        e0 = -(eps / 2) * G[m, m, 0, 1]
        if m == 0:
            out.append(e0.real); continue
        acc = 0.0
        w = np.full(m + 1, h); w[0] = w[-1] = h / 2
        for a in range(2):
            gtt = np.array([G[m, s, a, a] for s in range(m + 1)])          # G^>(t_m, t_s)
            Sg = -J**2 * gtt**3; Sl = -J**2 * np.conj(gtt)**3
            gst = -np.conj(gtt)                                              # G^>(t_s, t_m) = -conj(G^>(t_m,t_s)) (diag)
            gls = np.conj(gst)                                               # G^<(t_s, t_m)
            acc += np.sum(w * (Sg * gls - Sl * gst))
        out.append((e0 + (-1j / q) * acc / 2).real)
    return np.array(out)


if __name__ == "__main__":
    import sys, time
    # free check: J = 0 -> exact precession is trivial (initial state is an eigenstate of H_0)
    t0 = time.time()
    t, G, oe = run(0.5, J=0.0, tmax=2.0, h=0.05)
    print("free: oe(t) const?", np.abs(oe - oe[0]).max(), "G(t,0) oe phase check", G[-1, 0, 0, 1], time.time() - t0)
    t0 = time.time()
    t, G, oe = run(0.5, J=1.0, tmax=6.0, h=0.05)
    E = energy(t, G, 0.5)
    print("interacting: oe", oe[[0, 20, 60, 120]], "E", E[[0, 20, 60, 120]], time.time() - t0)
