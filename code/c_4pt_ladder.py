"""Finite-coupling ladder sum for the SYK four-point function (chapter c_4pt).

Method.  Times live on the grid tau_j = j*dtau, j=0..M-1, dtau=beta/M.  The 2D trapezoid discretisation of
    (K f)(t1,t2) = -J^2 (q-1) int dt5 dt6 G(t15) G(t26) G(t56)^(q-2) f(t5,t6)
with G(0) := 0 (average of the jump +-1/2) for the rails and G(0)^(q-2) := 2^(2-q) for the rung commutes with the
discrete centre-of-mass translation, so it splits exactly into M sectors n (Omega_n = 2 pi n / beta):
    f(t1,t2) = (1/beta) sum_n e^{-i Omega_n t2} g_n(t1-t2),
    (K_n g)(t) = -J^2 (q-1) dtau sum_t' P_n(t-t') G(t')^(q-2) g(t'),
    P_n(u)   = dtau sum_s G(u+s) G(s) e^{i Omega_n s}            (antiperiodic in u).
K_n is a skew-circulant times a diagonal, so a matvec costs O(M log M).  We
  (a) compute the top eigenvalues of K_n (n = 2..5) and compare with k(2,n) = 1 - alpha_K |n| / (beta cJ);
  (b) solve (1-K_n) x_n = b_n for the zero-rung function of a fixed pair (t3,t4), reassemble F(t1,t2;t3,t4) on the
      whole grid and compare with F_big + F_{h!=2}.
G comes from the Matsubara solver sd_solver.SYKSolver on a midpoint grid r times finer, averaged to the integer grid.

Run: OMP_NUM_THREADS=2 python c_4pt_ladder.py [eig|F]   (writes ../figures/data_c_4pt_*.npz)
"""
import sys, time
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs, gmres
from sd_solver import SYKSolver


def G_on_grid(beta, M, q=4, r=32, Ms_min=2**14):
    """G(j dtau), j=0..M-1, with G(0)=0, from a midpoint-grid SD solution with Ms = M*r points."""
    while M * r < Ms_min:
        r *= 2
    s = SYKSolver(beta, q=q, M=M * r)
    s.solve(tol=1e-12)
    Gs = s.Gtau
    G = np.zeros(M)
    j = np.arange(1, M)
    G[1:] = 0.5 * (Gs[j * r - 1] + Gs[j * r])
    G[0] = 0.0
    return G, s


class Sectors:
    def __init__(self, G, beta, q=4, J=1.0, allP=True):
        self.G, self.beta, self.q, self.J = G, beta, q, J
        M = len(G); self.M = M; self.dt = beta / M
        W = G ** (q - 2); W[0] = 0.5 ** (q - 2)
        self.W = W
        self.c = -J ** 2 * (q - 1) * self.dt
        k = np.arange(M)
        self.twist = np.exp(1j * np.pi * k / M)
        if not allP:
            self.P = None
            return
        # P_n(u_i) for all n:  P[n, i] = dt sum_k G(u_i + s_k) G(s_k) e^{2 pi i n k / M}
        idx = (k[None, :] + k[:, None])            # i + k
        sign = np.where(idx >= M, -1.0, 1.0)
        Gik = sign * G[idx % M]                    # G(u_i + s_k) with antiperiodic wrap  [i, k]
        A = Gik * G[None, :]                       # [i, k]
        # sum_k A[i,k] e^{2 pi i n k/M} = M * ifft over k
        self.P = (np.fft.ifft(A, axis=1) * M * self.dt).T.copy()   # [n, i]

    def Pn(self, n):
        """P_n(u_i) for one sector by FFT correlation (no M x M storage)."""
        if self.P is not None:
            return self.P[n % self.M]
        M, G, tw = self.M, self.G, self.twist
        Ghat = G * np.conj(tw)                       # periodic part of the antiperiodic G
        y = G * np.exp(2j * np.pi * n * np.arange(M) / M) * tw
        # corr(i) = sum_k Ghat(i+k) y_k
        corr = np.fft.ifft(np.fft.fft(Ghat) * np.fft.fft(y[(-np.arange(M)) % M]))
        return tw * corr * self.dt

    def matvec_factory(self, n):
        M = self.M
        d = self.Pn(n) * np.conj(self.twist)    # circulant symbol entries d_m = P_m e^{-i pi m/M}
        fd = np.fft.fft(d)
        tw = self.twist; c = self.c; W = self.W
        def mv(g):
            x = np.conj(tw) * (W * g)
            y = np.fft.ifft(fd * np.fft.fft(x))
            return c * tw * y
        return mv

    def antisym(self, n):
        """projector on antisymmetric bilocals f(t1,t2)=-f(t2,t1) within sector n:
        (A g)(t_j) = [g(t_j) + e^{-i Omega_n t_j} g(t_{M-j})]/2, (A g)(0) = 0."""
        M = self.M
        j = np.arange(M)
        ph = np.exp(-2j * np.pi * n * j / M)
        def A(g):
            out = 0.5 * (g + ph * g[(-j) % M])
            out[0] = 0.0
            return out
        return A

    def dense(self, n):
        M = self.M
        i = np.arange(M)
        m = (i[:, None] - i[None, :])
        sgn = np.where(m < 0, -1.0, 1.0)
        return self.c * sgn * self.Pn(n)[m % M] * self.W[None, :]

    def top_eigs(self, n, k=3):
        mv = self.matvec_factory(n); A = self.antisym(n)
        op = LinearOperator((self.M, self.M), matvec=lambda g: mv(A(g)), dtype=complex)
        vals = eigs(op, k=k, which='LR', return_eigenvectors=False, tol=1e-13, maxiter=5000, ncv=min(self.M - 2, 60))
        return np.sort(vals.real)[::-1], np.max(np.abs(vals.imag))

    def solve_F(self, j3, j4, rtol=1e-11):
        """F(t1,t2; t3,t4) on the full grid for t3=j3*dt, t4=j4*dt.  Returns F (M x M, index [i1,i2]) and F0."""
        M, G = self.M, self.G
        def Gd(a):   # G((a) dt) for integer array a in (-M, M)
            return np.where(a < 0, -1.0, 1.0) * G[a % M]
        i = np.arange(M)
        F0 = -np.outer(Gd(i - j3), Gd(i - j4)) + np.outer(Gd(i - j4), Gd(i - j3))     # [i1, i2]
        # sector components b_n(t_j) = dt sum_k e^{2 pi i n k/M} F0(k+j, k)  (antiperiodic wrap of k+j)
        jj, kk = np.meshgrid(i, i, indexing='ij')                                    # [j, k]
        i1 = jj + kk
        sgn = np.where(i1 >= M, -1.0, 1.0)
        B = sgn * F0[i1 % M, kk]                                                     # [j, k]
        b = (np.fft.ifft(B, axis=1) * M * self.dt).T                                 # [n, j]
        X = np.zeros_like(b)
        iters = 0
        for n in range(M // 2 + 1):
            mv = self.matvec_factory(n); A = self.antisym(n)
            op = LinearOperator((M, M), matvec=lambda g, mv=mv, A=A: g - mv(A(g)), dtype=complex)
            info_it = [0]
            def cb(_):
                info_it[0] += 1
            x, info = gmres(op, b[n], rtol=rtol, atol=0, restart=300, maxiter=50, callback=cb, callback_type='pr_norm')
            if info != 0:
                print("  gmres info", info, "sector", n)
            X[n] = x; iters += info_it[0]
            if 0 < n < M // 2:
                X[M - n] = np.conj(x)   # real problem: x_{-n} = conj(x_n)
        # reassemble F(t_k + t_j, t_k) = (1/beta) sum_n e^{-2 pi i n k/M} x_n(t_j)
        Fjk = (np.fft.fft(X, axis=0) / self.beta).T.real                            # [j, k]
        F = np.zeros((M, M))
        F[i1 % M, kk] = sgn * Fjk
        return F, F0, iters


def check_sector_decomposition(beta=8.0, M=96):
    """Exact check: sector solution == brute-force 2D solve on a small grid."""
    G, _ = G_on_grid(beta, M)
    S = Sectors(G, beta)
    j3, j4 = M // 2 + M // 8, M // 2 - M // 8
    F, F0, _ = S.solve_F(j3, j4, rtol=1e-13)
    # brute force 2D:  K[(1,2),(5,6)] = c dt G15 G26 W56
    def Gd(a):
        return np.where(a < 0, -1.0, 1.0) * G[a % M]
    i = np.arange(M)
    G2 = Gd(i[:, None] - i[None, :])                  # G(t_a - t_b)
    W2 = np.array([[S.W[(a - b) % M] for b in i] for a in i])
    K4 = S.c * S.dt * np.einsum('ac,bd,cd->abcd', G2, G2, W2).reshape(M * M, M * M)
    Fb = np.linalg.solve(np.eye(M * M) - K4, F0.reshape(-1)).reshape(M, M)
    return np.max(np.abs(F - Fb)), np.max(np.abs(Fb))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "eig"
    if mode == "test":
        err, scale = check_sector_decomposition()
        print(f"sector decomposition vs brute-force 2D solve (M=96, beta J=8): max|diff|={err:.2e}, max|F|={scale:.3f}")
        # dense vs FFT matvec
        G, _ = G_on_grid(20.0, 256)
        S = Sectors(G, 20.0)
        for n in (0, 2, 5):
            g = np.random.randn(256) + 1j * np.random.randn(256)
            print(f"n={n}: dense vs fft matvec {np.max(np.abs(S.dense(n) @ g - S.matvec_factory(n)(g))):.2e}")
        # free-fermion-like sanity: largest eigenvalue of K_0 should be < 1 and k for G's own symmetry
        for n in (0, 1, 2, 3):
            ev = np.linalg.eigvals(S.dense(n))
            ev = ev[np.argsort(-ev.real)]
            print(f"n={n}: top eigenvalues (dense) {np.round(ev[:4].real, 6)}  max|Im|={np.max(np.abs(ev[:4].imag)):.1e}")

    if mode == "eig":
        # top eigenvalues of the antisymmetric sector kernels K_n, n=2..6, versus beta J
        res = {}
        for q, alphaK, cJ in ((4, 4 * (np.pi + 2 / 3) * 0.1872, np.sqrt(4 / 2 ** 3)),
                              (6, 6 * 2.728 * 0.1737, np.sqrt(6 / 2 ** 5))):
            bcJs = [7.07, 14.1, 28.3, 56.6, 113.1, 226.3, 452.5]
            rows = []
            for bcJ in bcJs:
                bJ = bcJ / cJ
                M = int(2 ** np.ceil(np.log2(12.8 * bJ)))
                t0 = time.time()
                G, s = G_on_grid(bJ, M, q=q)
                for MM, GG in ((M, G),) + (((M // 2, G_on_grid(bJ, M // 2, q=q)[0]),) if bcJ < 300 else ()):
                    S = Sectors(GG, bJ, q=q, allP=False)
                    row = [bcJ, MM]
                    for n in range(2, 7):
                        ev, im = S.top_eigs(n, k=1 if n < 4 else 2)
                        row += [ev[0], ev[1] if len(ev) > 1 else np.nan]
                    rows.append(row)
                    r = np.array(row)
                    ks = r[2::2]
                    print(f"q={q} bcJ={bcJ:7.2f} M={MM:5d} E/N={s.energy():.6f}  k(2,n)=" +
                          " ".join(f"{k:.6f}" for k in ks) +
                          "  (1-k)bcJ/n=" + " ".join(f"{(1-k)*bcJ/n:.4f}" for k, n in zip(ks, range(2, 7))) +
                          "  2nd(n=4..6)=" + " ".join(f"{x:.4f}" for x in r[7::2]) + f"  [{time.time()-t0:.1f}s]", flush=True)
            res[f"q{q}"] = np.array(rows)
            res[f"alphaK_q{q}"] = alphaK
        np.savez("../figures/data_c_4pt_eig.npz", **res)

    if mode == "F":
        # full ladder sum for q=4: pair (3,4) centred at beta/2 with width w34, pair (1,2) anywhere
        q = 4
        res = {}
        for bJ in (10.0, 20.0, 40.0, 80.0, 160.0, 320.0):
            M0 = int(2 ** np.ceil(np.log2(12.8 * bJ)))
            for M in (M0, M0 // 2):
                t0 = time.time()
                G, s = G_on_grid(bJ, M, q=q)
                S = Sectors(G, bJ, q=q)
                def Gd(a):
                    return np.where(a < 0, -1.0, 1.0) * G[a % M]
                for w34frac in (0.5, 0.25):
                    i34 = int(round(w34frac * M)); j3 = M // 2 + i34 // 2; j4 = M // 2 - i34 // 2
                    F, F0, its = S.solve_F(j3, j4)
                    # ratio R(c, w12) = F/(G12 G34) on paths: pair (1,2) centred at c with width w12
                    wl = [M // 8, M // 4, 3 * M // 8, M // 2]
                    ic = np.arange(M)
                    R = np.zeros((len(wl), M)); R0 = np.zeros((len(wl), M)); CHI = np.zeros((len(wl), M))
                    for a, iw in enumerate(wl):
                        i1 = (ic + iw // 2) % M; i2 = (ic - iw // 2) % M
                        den = Gd(i1 - i2) * Gd(np.array(j3 - j4))
                        R[a] = F[i1, i2] / den; R0[a] = F0[i1, i2] / den
                        th = lambda x: 2 * np.pi * x / M
                        t1 = ic + iw / 2; t2 = ic - iw / 2
                        CHI[a] = np.abs(np.sin(th(t1 - t2) / 2) * np.sin(th(j3 - j4) / 2) /
                                        (np.sin(th(t1 - j3) / 2) * np.sin(th(t2 - j4) / 2) + 1e-300))
                    key = f"bJ{int(bJ)}_M{M}_w{int(w34frac*100)}"
                    res[key + "_R"] = R; res[key + "_R0"] = R0; res[key + "_chi"] = CHI
                    res[key + "_w12"] = np.array(wl) / M
                    # antipodal profile: centre c = 0 (opposite to the (3,4) pair), all widths w12 < beta - w34
                    iw = np.arange(2, M - i34 - 1, 2)
                    i1 = (iw // 2) % M; i2 = (-iw // 2) % M
                    res[key + "_prof_w"] = iw / M
                    res[key + "_prof_R"] = F[i1, i2] / (Gd(i1 - i2) * Gd(np.array(j3 - j4)))
                    print(f"bJ={bJ} M={M} w34={w34frac}: gmres iters {its}, antisym err {np.max(np.abs(F+F.T)):.1e}, "
                          f"R(antipodal, w12=w34)={R[[M//8,M//4,3*M//8,M//2].index(i34) if i34 in wl else 1][0]:.6f}  [{time.time()-t0:.1f}s]", flush=True)
                res[f"bJ{int(bJ)}_M{M}_G"] = G
                res[f"bJ{int(bJ)}_M{M}_E"] = s.energy()
        np.savez("../figures/data_c_4pt_F.npz", **res)
