"""c_ysyksc_lib.py -- superconducting state of the 2d Yukawa-SYK model on the Matsubara axis (Fermi-surface Eliashberg).

Model: chapter c_ysyk2d (uniform coupling g, random coupling g', potential disorder Gam = 2 pi N0 v^2, quartic u, thermal
mass m^2(T)), with spin-1/2 fermions.  Pairing weights: uniform g real (weight 1), potential disorder real (weight 1),
random coupling g' = g'_1 + i g'_2 with <g'_1^2> = (1 - alpha/2) g'^2, <g'_2^2> = (alpha/2) g'^2, pairing weight
eta' = 1 - alpha in [-1, 1].  Units N0 = vF = 1, Lam = 10 (boson momentum cutoff), as in c_ysyk2d.

Nambu Eliashberg equations on the Fermi surface (E = sqrt(wt^2 + Phi^2)):
    wt_n  = w_n + T sum_m [g^2 K(W_nm, E_m) + pi N0 g'^2 Dloc(W_nm)]       wt_m / E_m + (Gam/2) wt_n / E_n
    Phi_n =       T sum_m [g^2 K(W_nm, E_m) + eta' pi N0 g'^2 Dloc(W_nm)] Phi_m / E_m + (Gam/2) Phi_n / E_n
    K(W, E) = int q dq/2pi D(W, q) / sqrt(vF^2 q^2 + E^2)
With Delta = w Phi / wt, R = sqrt(w^2 + Delta^2) the m = n terms of g and Gam cancel:
    Delta_n [1 + (1/w_n) sum_{m!=n} T V^S_nm w_m/R_m + (1 - eta') S'_T / R_n] = sum_{m!=n} T V^P_nm Delta_m / R_m,
    S'_T = pi N0 g'^2 T Dloc(0).
The boson propagator is the normal-state one of c_ysyk2d_lib (bubble with elastic broadening) at all T.

Compressed Matsubara grid (blocks of odd width ~ (r-1) m beyond n0, as in c_gamma_lib); block sums of the kernel are
done with an exact table for |k| <= kt and, beyond, with a Hermite-interpolated antiderivative in log k plus the
midpoint Euler-Maclaurin correction.  The E dependence of K is kept column by column.

Superfluid stiffness (forward g ladder, local g' and Gam give no vertex correction; conserving form with K' = dK/dE):
    a_n = 1 + T sum_m g^2 [K (Phi^2 a - wt Phi b)/E^3 + K' wt (wt a + Phi b)/E^2]_m,
    b_n =     T sum_m g^2 [K (wt^2 b - wt Phi a)/E^3 + K' Phi (wt a + Phi b)/E^2]_m,
    rho_s / (n/m) = 2 pi T sum_{n>=0} (Phi^2 a - wt Phi b)_n / E_n^3.
Gap equation below T_c: solve_gap_newton (Newton at fixed kernels, outer loop over E); solve_gap (damped iteration) and
solve_gap_amp (amplitude bisection) are kept for comparison.  Differences of same-sign and opposite-sign block sums
(the normal self-energy) are taken from a Taylor expansion for far blocks (block_mats, Dm), which keeps them accurate
when w_n << int V dW (T below ~1e-12).
"""
import os
import sys
import numpy as np
from scipy import linalg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_ysyk2d_lib import Model  # noqa: E402


# --------------------------------------------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------------------------------------------
def make_grid(n0, r, mmax):
    a, w = [], []
    cur = 0
    while cur < n0:
        a.append(float(cur)); w.append(1.0); cur += 1
    cur = float(cur)
    while cur < mmax:
        ww = int((r - 1) * cur)
        if ww % 2 == 0:
            ww += 1
        ww = float(max(ww, 1))
        a.append(cur); w.append(ww); cur += ww
    a = np.array(a); w = np.array(w)
    return a, w, a + 0.5 * (w - 1)


GLX, GLW = np.polynomial.legendre.leggauss(4)


def gl_sub(uu):
    """u values of the 4 Gauss-Legendre nodes inside each interval of the uniform grid uu, shape (nu-1, 4)."""
    h = uu[1] - uu[0]
    return 0.5 * (uu[:-1, None] + uu[1:, None]) + 0.5 * h * GLX[None, :]


def kernel_from_function(f, uu, kt):
    """ColKernel (one column) for a vectorized f(k)."""
    us = gl_sub(uu)
    return ColKernel(f(np.arange(1, kt + 1.0))[:, None], (np.exp(uu) * f(np.exp(uu)))[:, None], uu[0], uu[1] - uu[0],
                     (np.exp(us) * f(np.exp(us)))[:, :, None])


# --------------------------------------------------------------------------------------------------------------
# tabulated kernels f_j(k) = F_j(2 pi T k), one column per E value
# --------------------------------------------------------------------------------------------------------------
class ColKernel:
    """Holds, for nc columns, f(k) at k = 1..kt (cumulative table) and, for k > kt + 1/2, an antiderivative
    F(u) = int_{kt+1/2}^{e^u} f dk on a uniform grid in u = log k (Hermite interpolation with dF/du = k f)."""

    def __init__(self, fsmall, gu, u0, h, gsub=None):
        # fsmall: (kt, nc) values f(1..kt); gu: (nu, nc) values k f(k) at u_i = u0 + i h;
        # gsub: (nu-1, 4, nc) values of k f(k) at the 4-point Gauss-Legendre nodes of each interval (optional)
        self.kt = fsmall.shape[0]
        self.tab = np.vstack([np.zeros((1, fsmall.shape[1])), np.cumsum(fsmall, axis=0)])
        self.g = gu
        self.u0, self.h = u0, h
        gp = np.gradient(gu, h, axis=0, edge_order=2)
        self.gp = gp
        self.gpp = np.gradient(gp, h, axis=0, edge_order=2)
        if gsub is None:
            inc = 0.5 * h * (gu[1:] + gu[:-1]) + h * h / 12.0 * (gp[:-1] - gp[1:])
        else:
            inc = 0.5 * h * np.einsum("k,ikc->ic", GLW, gsub)
        self.F = np.vstack([np.zeros((1, gu.shape[1])), np.cumsum(inc, axis=0)])

    def _interp(self, k, col):
        """F, f, f' at real k > kt (arrays of equal shape), column indices col."""
        u = np.log(k)
        x = (u - self.u0) / self.h
        i = np.clip(np.floor(x).astype(np.int64), 0, self.g.shape[0] - 2)
        t = x - i
        h = self.h
        F0, F1 = self.F[i, col], self.F[i + 1, col]
        g0, g1 = self.g[i, col], self.g[i + 1, col]
        t2, t3 = t * t, t * t * t
        Fv = (2 * t3 - 3 * t2 + 1) * F0 + (t3 - 2 * t2 + t) * h * g0 + (-2 * t3 + 3 * t2) * F1 + (t3 - t2) * h * g1
        gv = (1 - t) * g0 + t * g1
        gpv = (1 - t) * self.gp[i, col] + t * self.gp[i + 1, col]
        fp = (gpv - gv) / k ** 2
        return Fv, fp

    def fderivs(self, k, col):
        """f, f', f'' at real k > kt (Hermite interpolation of g = k f and g' in u = log k)."""
        u = np.log(k)
        x = (u - self.u0) / self.h
        i = np.clip(np.floor(x).astype(np.int64), 0, self.g.shape[0] - 2)
        t = x - i
        h = self.h
        g0, g1 = self.g[i, col], self.g[i + 1, col]
        p0, p1 = self.gp[i, col], self.gp[i + 1, col]
        q0, q1 = self.gpp[i, col], self.gpp[i + 1, col]
        t2, t3 = t * t, t * t * t
        h00, h10, h01, h11 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2
        g = h00 * g0 + h10 * h * p0 + h01 * g1 + h11 * h * p1
        gu = h00 * p0 + h10 * h * q0 + h01 * p1 + h11 * h * q1
        guu = (1 - t) * q0 + t * q1
        return g / k, (gu - g) / k ** 2, (guu - 3 * gu + 2 * g) / k ** 3

    def cum(self, k, col):
        """sum_{j=1}^{k} f(j), k >= 0 integer-valued floats."""
        k = np.asarray(k, float); col = np.asarray(col)
        out = np.empty(k.shape)
        sm = k <= self.kt
        out[sm] = self.tab[np.rint(k[sm]).astype(np.int64), col[sm]]
        if np.any(~sm):
            kb, cb = k[~sm], col[~sm]
            F1, fp1 = self._interp(kb + 0.5, cb)
            F0, fp0 = self._interp(np.full(kb.shape, self.kt + 0.5), cb)
            out[~sm] = self.tab[self.kt, cb] + (F1 - F0) - (fp1 - fp0) / 24.0
        return out

    def blocksum(self, k1, w, col):
        """sum_{k=k1}^{k1+w-1} f(k), k1 >= 1."""
        k1, w, col = np.broadcast_arrays(np.asarray(k1, float), np.asarray(w, float), np.asarray(col))
        out = np.empty(k1.shape)
        big = k1 > self.kt + 0.5
        if np.any(big):
            A, B, c = k1[big] - 0.5, k1[big] + w[big] - 0.5, col[big]
            FB, fpB = self._interp(B, c)
            FA, fpA = self._interp(A, c)
            out[big] = (FB - FA) - (fpB - fpA) / 24.0
        sm = ~big
        if np.any(sm):
            out[sm] = self.cum(k1[sm] + w[sm] - 1, col[sm]) - self.cum(k1[sm] - 1, col[sm])
        return out


def block_mats(ker, grid, cols, far=30.0):
    """Sm[i,j] = sum_{m' in block j, m' != m_i} f_cj(|m_i - m'|), Sp[i,j] = sum_{m' in block j} f_cj(m_i + m' + 1), and
    Dm = Sm - Sp.  For blocks far to the right (a_j > far (m_i + 1)) Dm is evaluated from the Taylor expansion
    f(c - h) - f(c + h) = -2h f1(c) - h^3 f3(c)/3 (c = m' + 1/2, h = m_i + 1/2, fk = k-th derivative) summed over the
    block, which avoids the cancellation between two large block sums (needed when w_n << int V dW)."""
    a, w, m = grid
    n = len(m)
    cols = np.asarray(cols)
    Sm = np.empty((n, n)); Sp = np.empty((n, n))
    for r0 in range(0, n, 96):                      # row chunks keep the temporaries small
        r1 = min(n, r0 + 96)
        mi = m[r0:r1, None] * np.ones((1, n)); aj = np.ones((r1 - r0, 1)) * a[None, :]
        wj = np.ones((r1 - r0, 1)) * w[None, :]; cj = np.ones((r1 - r0, 1), dtype=np.int64) * cols[None, :]
        right = aj > mi
        left = (aj + wj - 1.0) < mi
        blk = np.zeros(mi.shape)
        blk[right] = ker.blocksum((aj - mi)[right], wj[right], cj[right])
        blk[left] = ker.blocksum((mi - aj - wj + 1.0)[left], wj[left], cj[left])
        Sm[r0:r1] = blk
        Sp[r0:r1] = ker.blocksum((mi + aj + 1.0).ravel(), wj.ravel(), cj.ravel()).reshape(mi.shape)
    dg = np.arange(n)
    Sm[dg, dg] = 2.0 * ker.cum(0.5 * (w - 1), cols)
    Dm = Sm - Sp
    for r0 in range(0, n, 96):
        r1 = min(n, r0 + 96)
        mi = m[r0:r1, None] * np.ones((1, n)); aj = np.ones((r1 - r0, 1)) * a[None, :]
        wj = np.ones((r1 - r0, 1)) * w[None, :]; cj = np.ones((r1 - r0, 1), dtype=np.int64) * cols[None, :]
        fr = (aj > far * (mi + 1.0)) & (aj > ker.kt + 2.0)
        if not np.any(fr):
            continue
        A, B, c, hh = aj[fr], aj[fr] + wj[fr], cj[fr], 2 * mi[fr] + 1.0
        fA, _, f2A = ker.fderivs(A, c)
        fB, _, f2B = ker.fderivs(B, c)
        blk = Dm[r0:r1]
        blk[fr] = -hh * (fB - fA - (f2B - f2A) / 24.0) - hh ** 3 / 24.0 * (f2B - f2A)
        Dm[r0:r1] = blk
    return Sm, Sp, Dm


# --------------------------------------------------------------------------------------------------------------
# the problem at one temperature
# --------------------------------------------------------------------------------------------------------------
class SCProblem:
    def __init__(self, g2=1.0, gp2=0.0, eta=-1.0, Gam=0.0, u=1.0, T=1e-3, n0=48, r=1.08, wmax=3e3, kt=48,
                 hu=1.0 / 20, qmin=None, m2=None, model=None):
        self.g2, self.gp2, self.eta, self.Gam, self.T = g2, gp2, eta, Gam, T
        qmin = qmin or min(1e-11, 1e-3 * np.sqrt(T))
        self.mod = model or Model(g2=g2, gp2=gp2, Gam=Gam, u=u, qmin=qmin)
        self.m2 = self.mod.mass(T) if m2 is None else m2
        mmax = wmax / (2 * np.pi * T)
        self.grid = make_grid(n0, r, mmax)
        a, wd, m = self.grid
        self.n = len(m)
        self.w = (2 * m + 1) * np.pi * T
        self.kt = kt
        self.hu = hu
        kmax = 2 * (a[-1] + wd[-1]) + 4
        self.u0 = np.log(kt + 0.5) - 2 * hu
        nu = int(np.ceil((np.log(kmax) - self.u0) / hu)) + 3
        self.uu = self.u0 + hu * np.arange(nu)
        T2 = 2 * np.pi * T
        q, wq = self.mod.q, self.mod.wq
        # boson propagator on the u grid and at small k
        self.Du = self.mod.D(T2 * np.exp(self.uu), self.m2)               # (nu, nq)
        self.Ds = self.mod.D(T2 * np.arange(1, kt + 1), self.m2)          # (kt, nq)
        self.us = gl_sub(self.uu)
        self.Dus = self.mod.D(T2 * np.exp(self.us.ravel()), self.m2)       # (4(nu-1), nq)
        self.D0 = self.mod.D(0.0, self.m2)[0]                             # (nq,)
        self.Dloc0 = self.D0 @ wq
        # local kernel (E independent): pi N0 g'^2 Dloc
        cl = np.pi * self.mod.N0 * gp2
        gs = (np.exp(self.us.ravel()) * (self.Dus @ wq)).reshape(self.us.shape)[:, :, None] * cl
        self.kerL = ColKernel((self.Ds @ wq)[:, None] * cl, (np.exp(self.uu) * (self.Du @ wq))[:, None] * cl, self.u0, hu, gs)
        self.STp = cl * T * self.Dloc0                                     # S'_T
        self.SmL, self.SpL, self.DmL = block_mats(self.kerL, self.grid, np.zeros(self.n, dtype=np.int64))

    # ---- uniform-coupling kernel with column-dependent E ----
    def build_g(self, E):
        q, wq = self.mod.q, self.mod.wq
        Gm = wq[:, None] / np.sqrt((self.mod.vF * q[:, None]) ** 2 + E[None, :] ** 2)   # (nq, n)
        gs = (self.g2 * np.exp(self.us.ravel())[:, None] * (self.Dus @ Gm)).reshape(self.us.shape + (self.n,))
        ker = ColKernel(self.g2 * (self.Ds @ Gm), self.g2 * np.exp(self.uu)[:, None] * (self.Du @ Gm), self.u0, self.hu, gs)
        Sm, Sp, Dm = block_mats(ker, self.grid, np.arange(self.n))
        K0 = self.g2 * (self.D0 @ Gm)                                       # static g^2 K(0, E_n)
        return Sm, Sp, K0, Dm

    def build_gE(self, E):
        """block sums of g^2 dK/dE (Omega, E_m) and the static g^2 dK/dE(0, E_n)."""
        q, wq = self.mod.q, self.mod.wq
        Gm = -wq[:, None] * E[None, :] / ((self.mod.vF * q[:, None]) ** 2 + E[None, :] ** 2) ** 1.5
        gs = (self.g2 * np.exp(self.us.ravel())[:, None] * (self.Dus @ Gm)).reshape(self.us.shape + (self.n,))
        ker = ColKernel(self.g2 * (self.Ds @ Gm), self.g2 * np.exp(self.uu)[:, None] * (self.Du @ Gm), self.u0, self.hu, gs)
        Sm, Sp, Dm = block_mats(ker, self.grid, np.arange(self.n))
        return Sm, Sp, self.g2 * (self.D0 @ Gm), Dm

    # ---- normal state ----
    def normal(self, tol=1e-10, maxit=60, verbose=False):
        """|wt_n| on the grid (normal state), returns wt and the g matrices at the converged E."""
        T, w = self.T, self.w
        SL = self.DmL
        wt = w + 0.5 * self.Gam + self.STp + T * SL @ np.ones(self.n)
        for it in range(maxit):
            if self.g2 == 0:
                Sm = Sp = Dm = np.zeros((self.n, self.n)); K0 = np.zeros(self.n)
                self.gm = (Sm, Sp, K0, Dm); self.wtN = wt
                return wt
            Sm, Sp, K0, Dm = self.build_g(wt)
            new = w + 0.5 * self.Gam + self.STp + T * K0 + T * (Dm + SL) @ np.ones(self.n)
            err = np.max(np.abs(new - wt) / new)
            wt = new
            if verbose:
                print(f"  normal it {it}: {err:.2e}", flush=True)
            if err < tol:
                break
        self.gm = self.build_g(wt)
        self.wtN = wt
        return wt

    # ---- linearized gap equation ----
    def lin_matrix(self):
        T, w = self.T, self.w
        wt = self.wtN
        Sm, Sp, K0, Dm = self.gm
        A = 1 + (T * (Dm + self.DmL) @ np.ones(self.n) + (1 - self.eta) * self.STp) / w
        WP = T * ((Sm + Sp) + self.eta * (self.SmL + self.SpL)) / w[None, :]
        return A, WP

    def lam_max(self, nev=1):
        A, WP = self.lin_matrix()
        M = WP / A[:, None]
        ev = linalg.eigvals(M)
        ev = ev[np.argsort(-ev.real)]
        return ev[:nev].real if nev > 1 else float(ev[0].real)

    def lin_vector(self):
        A, WP = self.lin_matrix()
        M = WP / A[:, None]
        ev, vr = linalg.eig(M)
        k = np.argmax(ev.real)
        v = vr[:, k].real
        return float(ev[k].real), v / v[0]

    def one_freq(self):
        """diagonal (m = 0) element of the symmetrized linear problem: the first-Matsubara bound quantity."""
        A, WP = self.lin_matrix()
        return WP[0, 0] / A[0]

    # ---- nonlinear gap equation ----
    def solve_gap(self, D0, wt0=None, tol=1e-9, maxit=400, mix=0.6, rebuild=5, verbose=False):
        T, w = self.T, self.w
        D = np.array(D0, float)
        wt = self.wtN.copy() if wt0 is None else np.array(wt0, float)
        SL_m, SL_p, SL_d = self.SmL, self.SpL, self.DmL
        err = 1.0
        for it in range(maxit):
            if it % rebuild == 0:
                R = np.sqrt(w ** 2 + D ** 2)
                E = wt * R / w
                if self.g2 > 0:
                    Sm, Sp, K0, Dm = self.build_g(E)
                else:
                    Sm = Sp = Dm = np.zeros((self.n, self.n)); K0 = np.zeros(self.n)
                MS = T * (Dm + SL_d)
                MP = T * (Sm + Sp + self.eta * (SL_m + SL_p))
            R = np.sqrt(w ** 2 + D ** 2)
            lhs = 1 + (MS @ (w / R)) / w + (1 - self.eta) * self.STp / R
            Dn = (MP @ (D / R)) / lhs
            wt = w + MS @ (w / R) + (T * K0 + self.STp + 0.5 * self.Gam) * w / R
            err = np.max(np.abs(Dn - D)) / max(np.max(np.abs(Dn)), 1e-300)
            D = mix * Dn + (1 - mix) * D
            if verbose and it % 20 == 0:
                print(f"  gap it {it}: err {err:.2e}  D0/piT {D[0] / (np.pi * T):.5f}", flush=True)
            if err < tol and it % rebuild != 0:
                break
        self.D, self.wt = D, wt
        R = np.sqrt(w ** 2 + D ** 2)
        self.E = wt * R / w
        self.Phi = wt * D / w
        self.gm_sc = (Sm, Sp, K0, Dm)
        return D, wt, err, it

    def solve_gap_newton(self, D0, tol=1e-10, maxouter=40, verbose=False):
        """Newton iteration for Delta at fixed kernels, outer loop updating the E dependence of K and wt."""
        T, w, n = self.T, self.w, self.n
        D = np.array(D0, float)
        # consistent starting wt for the given Delta (normal-state kernels): E = wt R / w enters K ~ 1/E
        R = np.sqrt(w ** 2 + D ** 2)
        _, _, K0n, Dmn = self.gm
        wt = w + T * (Dmn + self.DmL) @ (w / R) + (T * K0n + self.STp + 0.5 * self.Gam) * w / R
        SL_d = self.DmL
        SL_p = self.SmL + self.SpL
        cpb = (1 - self.eta) * self.STp
        for outer in range(maxouter):
            R = np.sqrt(w ** 2 + D ** 2)
            E = wt * R / w
            if self.g2 > 0:
                Sm, Sp, K0, Dm = self.build_g(E)
            else:
                Sm = Sp = Dm = np.zeros((n, n)); K0 = np.zeros(n)
            MS = T * (Dm + SL_d)
            MP = T * (Sm + Sp + self.eta * SL_p)
            for it in range(60):
                R = np.sqrt(w ** 2 + D ** 2)
                s1 = MS @ (w / R)
                lhs = 1 + s1 / w + cpb / R
                F = D * lhs - MP @ (D / R)
                J = np.diag(lhs - cpb * D ** 2 / R ** 3) - (D / w)[:, None] * MS * (w * D / R ** 3)[None, :] \
                    - MP * (w ** 2 / R ** 3)[None, :]
                dD = linalg.solve(J, -F)
                lam = 1.0
                while np.max(np.abs(lam * dD)) > 0.5 * np.max(np.abs(D)) and lam > 1e-3:
                    lam *= 0.5
                D = D + lam * dD
                if np.max(np.abs(dD)) < tol * np.max(np.abs(D)):
                    break
            R = np.sqrt(w ** 2 + D ** 2)
            wt_new = w + MS @ (w / R) + (T * K0 + self.STp + 0.5 * self.Gam) * w / R
            Enew = wt_new * R / w
            chg = np.max(np.abs(Enew - E) / E)
            wt = wt_new
            if verbose:
                print(f"   outer {outer}: newton its {it}, dE/E {chg:.2e}, D0/piT {D[0] / (np.pi * T):.6f}", flush=True)
            if chg < 1e-9:
                break
        self.D, self.wt = D, wt
        R = np.sqrt(w ** 2 + D ** 2)
        self.E = wt * R / w
        self.Phi = wt * D / w
        resid = np.max(np.abs(F)) / np.max(np.abs(D))
        return D, wt, max(chg, resid), outer

    def solve_gap_amp(self, u0=None, Amax=None, tol=1e-10, verbose=False):
        """Gap equation as a nonlinear eigenvalue problem: Delta = A u with u_0 = 1.  For fixed A the coefficients
        (R, E, wt) are evaluated with Delta = A u and u is the leading eigenvector; lambda(A) = 1 is found by bisection
        in log A.  Avoids the trivial solution Delta = 0 near T_c.  Finishes with solve_gap_newton."""
        T, w, n = self.T, self.w, self.n
        SL_d, SL_p = self.DmL, self.SmL + self.SpL
        cpb = (1 - self.eta) * self.STp
        state = {"u": np.ones(n) if u0 is None else np.array(u0, float) / u0[0]}

        def lam_of(A):
            u = state["u"].copy()
            wt = self.wtN.copy()
            for outer in range(4):
                D = A * u
                R = np.sqrt(w ** 2 + D ** 2)
                if self.g2 > 0:
                    Sm, Sp, K0, Dm = self.build_g(wt * R / w)
                else:
                    Sm = Sp = Dm = np.zeros((n, n)); K0 = np.zeros(n)
                MS = T * (Dm + SL_d); MP = T * (Sm + Sp + self.eta * SL_p)
                for it in range(40):
                    D = A * u
                    R = np.sqrt(w ** 2 + D ** 2)
                    lhs = 1 + (MS @ (w / R)) / w + cpb / R
                    M = MP / R[None, :] / lhs[:, None]
                    ev, vr = linalg.eig(M)
                    k = np.argmax(ev.real)
                    un = vr[:, k].real; un = un / un[0]
                    chg = np.max(np.abs(un - u))
                    u = un
                    if chg < 1e-9:
                        break
                wt_new = w + MS @ (w / R) + (T * K0 + self.STp + 0.5 * self.Gam) * w / R
                d = np.max(np.abs(wt_new - wt) / wt_new)
                wt = wt_new
                if d < 1e-6:
                    break
            state["u"] = u
            return float(ev[k].real)
        lam0 = lam_of(1e-12 * T)
        if lam0 <= 1:
            return None
        lo, hi = 1e-12 * T, (Amax or 10 * T)
        while lam_of(hi) > 1:
            lo, hi = hi, hi * 4
        xl, xh = np.log(lo), np.log(hi)
        while xh - xl > 1e-7:
            xm = 0.5 * (xl + xh)
            if lam_of(np.exp(xm)) > 1:
                xl = xm
            else:
                xh = xm
        A = np.exp(0.5 * (xl + xh))
        lam_of(A)
        if verbose:
            print(f"   amplitude A/T = {A / T:.6f}", flush=True)
        return self.solve_gap_newton(A * state["u"], tol=tol, verbose=verbose)

    # ---- superfluid stiffness ----
    def stiffness(self, vertex=True, conserving=True):
        """rho_s / (n/m) with the forward-scattering (uniform g) ladder; vertex=False gives the bubble with local
        self-energies only.  Uses the last solve_gap result."""
        T = self.T
        a_, wd, m = self.grid
        wt, Phi, E = self.wt, self.Phi, self.E
        E3 = E ** 3
        if not vertex or self.g2 == 0:
            return 2 * np.pi * T * np.sum(wd * Phi ** 2 / E3)
        Sm, Sp, K0, Dm = self.build_g(E)
        n = self.n
        Vp = T * (Sm + Sp) + np.diag(T * K0)
        Vm = T * Dm + np.diag(T * K0)
        # unknowns x = (a, b):  a = 1 + Vp (P2 a - Q b) + Up X,  b = Vm (W2 b - Q a) + Um Y
        # with the variation of E inside K (conserving form): X = wt (wt a + Phi b)/E^2, Y = Phi (wt a + Phi b)/E^2
        P2, Q, W2 = Phi ** 2 / E3, wt * Phi / E3, wt ** 2 / E3
        M = np.zeros((2 * n, 2 * n))
        M[:n, :n] = np.eye(n) - Vp * P2[None, :]
        M[:n, n:] = Vp * Q[None, :]
        M[n:, :n] = Vm * Q[None, :]
        M[n:, n:] = np.eye(n) - Vm * W2[None, :]
        if conserving:
            Sm1, Sp1, K1, Dm1 = self.build_gE(E)
            Up = T * (Sm1 + Sp1) + np.diag(T * K1)   # X = wt (wt a + Phi b)/E^2 is even in w
            Um = T * Dm1 + np.diag(T * K1)           # Y = Phi (wt a + Phi b)/E^2 is odd in w
            E2 = E ** 2
            M[:n, :n] -= Up * (wt * wt / E2)[None, :]
            M[:n, n:] -= Up * (wt * Phi / E2)[None, :]
            M[n:, :n] -= Um * (Phi * wt / E2)[None, :]
            M[n:, n:] -= Um * (Phi * Phi / E2)[None, :]
        rhs = np.concatenate([np.ones(n), np.zeros(n)])
        x = linalg.solve(M, rhs)
        a, b = x[:n], x[n:]
        self.va, self.vb = a, b
        return 2 * np.pi * T * np.sum(wd * (Phi ** 2 * a - wt * Phi * b) / E3)


def Tc_search(make, Tlo, Thi, tol=1e-4, verbose=False):
    """T_c where lam_max(T) = 1 by bisection/secant in log T; make(T) returns a prepared SCProblem (normal() done)."""
    def f(T):
        p = make(T)
        lm = p.lam_max()
        if verbose:
            print(f"    T={T:.6e} lam={lm:.6f}", flush=True)
        return np.log(lm)
    fl, fh = f(Tlo), f(Thi)
    if fl < 0 or fh > 0:
        return np.nan, (fl, fh)
    xl, xh = np.log(Tlo), np.log(Thi)
    for _ in range(60):
        # Illinois-type false position in log T
        xm = xh - fh * (xh - xl) / (fh - fl)
        if not (min(xl, xh) < xm < max(xl, xh)):
            xm = 0.5 * (xl + xh)
        fm = f(np.exp(xm))
        if fm > 0:
            xl, fl = xm, fm
            fh *= 0.5
        else:
            xh, fh = xm, fm
            fl *= 0.5
        if abs(xh - xl) < tol or abs(fm) < 1e-9:
            break
    return float(np.exp(xm)), (fl, fh)


if __name__ == "__main__":
    import time
    # check 1: block sums of a pure power law against direct summation
    T = 1e-3
    p = SCProblem(g2=1.0, T=T, gp2=0.0)
    kt, u0, h = 48, p.u0, p.hu
    f = lambda k: k ** (-1 / 3)
    ker = kernel_from_function(f, p.uu, kt)
    for k1, w in [(10, 7), (60, 1), (100, 31), (5000, 401), (123457, 9999)]:
        ex = np.sum(f(np.arange(k1, k1 + w, dtype=float)))
        print(f"blocksum k1={k1} w={w}: rel.err {ker.blocksum(np.array([k1]), np.array([w]), np.array([0]))[0] / ex - 1:.2e}")
    t0 = time.time()
    wt = p.normal(verbose=True)
    print("n grid", p.n, "normal time", time.time() - t0)
    print("lam_max at T=1e-3:", p.lam_max(), "time", time.time() - t0)
