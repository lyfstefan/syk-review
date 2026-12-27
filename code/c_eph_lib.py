"""Electron-phonon SYK model (Esterlis-Schmalian 2019), large-N equations on the Matsubara axis.

Units omega_0 = 1, dimensionless coupling g^2 = gbar^2/omega_0^3, M = N phonons, spin-1/2 electrons.
Sign conventions of ysyk_solver.py (Yukawa-SYK chapters):
    G(tau) = <T c(tau) c^+>,  G(i w) = -1/(i w + Sigma) = i/wt,  wt_n = w_n + s_n,  Sigma(i w_n) = i s_n,
    D(i nu) = 1/(nu^2 + 1 + P(i nu)),   P = -Pi_ES  (so omega_r^2 = 1 + P(0)),
    Sigma(tau) = g^2 D(tau) G(tau),   phi(tau) = g^2 D(tau) F(tau)   (pairing weight 1),
    P(tau) = -2 g^2 [G(tau) G(beta - tau) + F(tau)^2].
The normal state is identical to the 0d Yukawa-SYK model of ysyk_solver.py with M/N = 1, w0^3 = g^2, m0 = 1,
so we reuse its transforms and its normal-state iteration.
"""
import numpy as np
from ysyk_solver import YSYK


def anderson(f, x0, tol=1e-11, maxiter=5000, m=6, beta_mix=0.3, xmin=None):
    """Anderson acceleration for the fixed point x = f(x) (real vectors), with a safeguard: if the residual grows
    by a factor 3 above the best one, the history is cleared, the iterate is reset to the best one and the mixing
    is halved. xmin: optional positivity guard applied to the iterate (callable)."""
    x = x0.copy(); X, F = [], []
    best, xbest = np.inf, x0.copy(); bm = beta_mix
    for it in range(maxiter):
        fx = f(x); r = fx - x
        err = np.sqrt(np.mean(r ** 2))
        if not np.isfinite(err) or err > 3 * best:
            X, F = [], []; x = xbest.copy(); bm = max(bm / 2, 1e-3)
            continue
        if err < best:
            best, xbest = err, x.copy()
        if err < tol:
            return fx, it, err
        X.append(x.copy()); F.append(r.copy())
        if len(X) > m: X.pop(0); F.pop(0)
        if len(X) > 1:
            dF = np.array([F[i + 1] - F[i] for i in range(len(F) - 1)]).T
            dX = np.array([X[i + 1] - X[i] for i in range(len(X) - 1)]).T
            gam = np.linalg.lstsq(dF, r, rcond=None)[0]
            xn = x + bm * r - (dX + bm * dF) @ gam
        else:
            xn = x + bm * r
        x = xmin(xn) if xmin is not None else xn
    return xbest, it, best


def normal(beta, g, M=2**14, prev=None, tol=1e-11, maxiter=5000, **unused):
    """Normal state by Anderson-accelerated iteration of (s_n, P_m) on n, m >= 0 (s odd, P even).
    Returns a YSYK object with Gt, Dt, Gw, Dw, Pw, iters filled in."""
    s = YSYK(beta, ratio=1.0, w0=g ** (2.0 / 3.0), m0=1.0, M=M)
    g2 = g * g; n0 = M // 2
    wn = s.wf; W2 = s.wb ** 2
    Dref = np.cosh(beta / 2 - s.tau) / (2 * np.sinh(beta / 2))

    def unpack(x):
        sp, Pp = x[:n0], x[n0:]
        sf = np.concatenate([-sp[::-1], sp])                        # s_{-n-1} = -s_n
        Pf = np.concatenate([Pp[1:n0 + 1][::-1], Pp[:n0]])          # P_{-m} = P_m ; length M
        return sf, Pf

    def fmap(x, full=False):
        sf, Pf = unpack(x)
        wt = wn + sf
        Gw = 1j / wt
        Gt = (0.5 + s.w2t(Gw + 1.0 / (1j * wn), True)).real
        Dw = 1.0 / np.maximum(W2 + 1.0 + Pf, 1e-10 + W2)
        Dt = (Dref + s.w2t(Dw - 1.0 / (W2 + 1.0), False)).real
        sn = s.t2w(g2 * Dt * Gt, True).imag
        Pn = s.t2w(-2 * g2 * Gt * Gt[::-1], False).real
        if full:
            return Gt, Dt, Gw, Dw, Pf
        return np.concatenate([sn[n0:], Pn[n0:], [Pn[0]]])

    def guard(x):
        P = x[n0:]; x = x.copy(); x[n0:] = np.maximum(P, -1.0 + 1e-9)
        return x

    if prev is not None and prev.M // 2 >= 1:
        wp = prev.wf[prev.M // 2:]; sp0 = 1.0 / prev.Gw.imag[prev.M // 2:] - wp
        Pp = prev.Pw.real[prev.M // 2:]; Wp = prev.wb[prev.M // 2:]
        spn = np.interp(wn[n0:], wp, sp0, right=sp0[-1] * wp[-1] / wn[n0:][-1] if True else None)
        Ppn = np.interp(np.concatenate([s.wb[n0:], [s.wb[0] * -1]]), Wp, Pp)
        x0 = np.concatenate([spn, Ppn])
        # bubble at the new temperature is softer: start from the previous P (annealing)
    else:
        x0 = np.concatenate([np.zeros(n0), np.zeros(n0 + 1)])
    x0 = guard(x0)
    x, it, err = anderson(fmap, x0, tol=tol, maxiter=min(maxiter, 400), xmin=guard)
    if err > tol:
        # stiff soft-phonon direction: Newton-Krylov on the residual, started from the best Anderson iterate
        from scipy.optimize import newton_krylov
        try:
            x = newton_krylov(lambda y: fmap(guard(y)) - guard(y), x, f_tol=tol, maxiter=200,
                              method="lgmres", inner_maxiter=40)
            x = guard(x); r = fmap(x) - x; err = np.sqrt(np.mean(r ** 2)); it = -1
        except Exception:
            pass
    s.Gt, s.Dt, s.Gw, s.Dw, s.Pw = fmap(x, full=True)
    s.iters, s.err, s.g = it, err, g
    return s


def anneal(g, Tlist, M=2**14, verbose=False, **kw):
    """Anneal the normal state down a decreasing list of temperatures; returns list of solutions."""
    out = []; prev = None
    for T in Tlist:
        s = normal(1.0 / T, g, M=M, prev=prev, **kw)
        out.append(s); prev = s
        if verbose:
            print(f"g={g} T={T:.5g} wr2={s.mass2():.6g} it={s.iters}", flush=True)
    return out


def wtilde(s):
    """wt_n = 1/Im G(i w_n) on the full fermionic grid."""
    return 1.0 / s.Gw.imag


def lin_phi(s, wc=60.0, nmin=32):
    """Largest eigenvalue of the linearized gap equation in the Phi form (static term kept, positive kernel):
       Phi_n = sum_m g^2 T D(w_n - w_m) Phi_m / wt_m^2. Symmetrized with sqrt(1/wt^2); lambda_max = 1 at T_c,
       the same T_c as the Delta form (the two differ only by moving the static term to the left-hand side)."""
    Mg = s.M; n0 = Mg // 2; T = 1.0 / s.beta; g2 = s.g ** 2
    nc = int(max(nmin, min(Mg // 4, np.ceil(wc * s.beta / (2 * np.pi)))))
    m = np.arange(nc)
    wt = wtilde(s)[n0:n0 + nc]
    Dw = s.Dw.real
    Dmat = Dw[(m[:, None] - m[None, :]) + n0] + Dw[(m[:, None] + m[None, :] + 1) + n0]
    H = g2 * T * Dmat / (wt[:, None] * wt[None, :])
    return np.linalg.eigvalsh(H)[-1]


def lin_gap(s, wc=60.0, nmin=32):
    """Largest eigenvalue of the linearized gap equation in the Delta form (static phonon term removed):
       A_n Delta_n = sum_{m != n} g^2 T D(w_n - w_m) Delta_m / (eps_m wt_m),  A_n = (wt_n - s^stat_n)/eps_n,
       s^stat_n = g^2 T D(0)/wt_n. Delta even: fold onto m >= 0. lambda_max = 1 at T_c."""
    Mg = s.M; n0 = Mg // 2; T = 1.0 / s.beta; g2 = s.g ** 2
    nc = int(max(nmin, min(Mg // 4, np.ceil(wc * s.beta / (2 * np.pi)))))
    idx = np.arange(n0, n0 + nc)                     # m >= 0
    eps = s.wf[idx]; wt = wtilde(s)[idx]
    Dw = s.Dw.real
    D0 = Dw[n0]
    sstat = g2 * T * D0 / wt
    A = (wt - sstat) / eps
    m = np.arange(nc)
    k1 = m[:, None] - m[None, :]                    # w_n - w_m
    k2 = m[:, None] + m[None, :] + 1                # w_n + w_m  (from m' = -m-1)
    Dmat = Dw[(k1 + n0)] + Dw[(k2 + n0)]
    np.fill_diagonal(Dmat, Dw[n0 + 2 * m + 1])      # remove the static (k=0) term, keep w_n + w_n
    Dmat = g2 * T * Dmat
    W = 1.0 / (eps * wt)
    B = A / W                                       # generalized problem Dmat v = lam B v, v = W Delta
    Bh = 1.0 / np.sqrt(B)
    H = Bh[:, None] * Dmat * Bh[None, :]
    return np.linalg.eigvalsh(H)[-1]


def eliashberg(beta, g, M=2**14, s0=None, phi0=None, P0=None, tol=1e-10, maxiter=3000, ff=True, **unused):
    """Nonlinear Nambu-Eliashberg equations, unknowns (s_n, phi_n, P_m) on n, m >= 0, solved by Anderson acceleration
    followed by Newton-Krylov if needed. Returns dict with wn, s, phi, Dw, P, gap Delta(pi T) = pi T phi/wt."""
    S = YSYK(beta, ratio=1.0, w0=1.0, m0=1.0, M=M)
    g2 = g ** 2; n0 = M // 2
    wn = S.wf; W2 = S.wb ** 2
    Dref = np.cosh(beta / 2 - S.tau) / (2 * np.sinh(beta / 2))

    def unpack(x):
        sp, pp, Pp = x[:n0], x[n0:2 * n0], x[2 * n0:]
        return (np.concatenate([-sp[::-1], sp]), np.concatenate([pp[::-1], pp]),
                np.concatenate([Pp[1:n0 + 1][::-1], Pp[:n0]]))

    def fmap(x, full=False):
        sf, pf, Pf = unpack(x)
        wt = wn + sf; den = wt ** 2 + pf ** 2
        Gw = 1j * wt / den; Fw = pf / den
        Gt = (0.5 + S.w2t(Gw + 1.0 / (1j * wn), True)).real
        Ft = S.w2t(Fw, True).real
        Dw = 1.0 / np.maximum(W2 + 1.0 + Pf, 1e-10 + W2)
        Dt = (Dref + S.w2t(Dw - 1.0 / (W2 + 1.0), False)).real
        if full:
            return dict(Gt=Gt, Ft=Ft, Dt=Dt, Dw=Dw, P=Pf, s=sf, phi=pf)
        sn = S.t2w(g2 * Dt * Gt, True).imag
        pn = S.t2w(g2 * Dt * Ft, True).real
        Pn = S.t2w(-2 * g2 * (Gt * Gt[::-1] + (Ft ** 2 if ff else 0.0)), False).real
        return np.concatenate([sn[n0:], pn[n0:], Pn[n0:], [Pn[0]]])

    def guard(x):
        x = x.copy(); x[2 * n0:] = np.maximum(x[2 * n0:], -1.0 + 1e-9)
        return x

    s0 = np.sign(wn) * 0.5 * g if s0 is None else s0
    phi0 = 1e-2 * np.ones(M) if phi0 is None else phi0
    if P0 is None:
        P0 = np.zeros(M)
    x0 = guard(np.concatenate([s0[n0:], phi0[n0:], P0[n0:], [P0[0]]]))
    x, it, err = anderson(fmap, x0, tol=tol, maxiter=min(maxiter, 600), xmin=guard)
    if err > tol:
        from scipy.optimize import newton_krylov
        try:
            x = newton_krylov(lambda y: fmap(guard(y)) - guard(y), x, f_tol=tol, maxiter=300,
                              method="lgmres", inner_maxiter=40)
            x = guard(x); r = fmap(x) - x; err = np.sqrt(np.mean(r ** 2)); it = -1
        except Exception as e:
            print("   newton_krylov failed:", type(e).__name__, flush=True)
    out = fmap(x, full=True)
    wt = wn + out['s']
    out.update(beta=beta, g=g, wn=wn, it=it, d=err, wr2=1.0 / out['Dw'][n0],
               gap=out['phi'][n0] * wn[n0] / wt[n0], Z0=wt[n0] / wn[n0], S=S)
    return out


def interp_sol(res, beta_new, M):
    """Interpolate an Eliashberg solution (s, phi) to a new temperature grid."""
    wn = (2 * np.arange(-M // 2, M // 2) + 1) * np.pi / beta_new
    a = np.abs(res['wn'])
    s0 = np.sign(wn) * np.interp(np.abs(wn), a[res['wn'] > 0], np.abs(res['s'][res['wn'] > 0]))
    phi0 = np.interp(np.abs(wn), a[res['wn'] > 0], res['phi'][res['wn'] > 0])
    nu = 2 * np.pi * np.arange(-M // 2, M // 2) / beta_new
    nup = 2 * np.pi * np.arange(-len(res['wn']) // 2, len(res['wn']) // 2) / res['beta']
    P0 = np.interp(np.abs(nu), np.abs(nup[len(nup) // 2:]), res['P'][len(nup) // 2:])
    return s0, phi0, P0


if __name__ == "__main__":
    # quick self-test: free limit and one strong-coupling normal state
    sol = anneal(4.0, [16, 8, 4, 2, 1, 0.5], verbose=True)
    print("lambda_max at T=0.5:", lin_gap(sol[-1]))
