"""Thermodynamics of the zero-dimensional Yukawa-SYK model: solver and free-energy functional.

Extends ysyk_solver.py (same grid, same transforms, same conventions):
    G(tau) = <T c(tau) c^+>,  G(i w) = -1/(i w + Sigma),  D(i W) = 1/(W^2 + m0^2 + Pi),
    Sigma(tau) = w0^3 D G,    Pi(tau) = -2 w0^3 r [ G(tau) G(beta-tau) + kappa F(tau)^2 / Mf ],   r = Mf/Nf,
    Phi(tau) = (w0^3/Mf) D(tau) F(tau)        (anomalous self-energy, called phi in ysyk_eliashberg.py),
    Sigma(i w_n) = i s_n,  wt_n = w_n + s_n,  G_n = i wt_n/(wt_n^2 + phi_n^2),  F_n = phi_n/(wt_n^2 + phi_n^2).
kappa = 0: truncation of Section "nonlinear Eliashberg equations" (F F term of Pi dropped; ysyk_eliashberg.py).
kappa = 1: conserving equations = stationarity conditions of the functional below.

Free energy per fermion (N M complex fermions, N(N-1)/2 ~ N^2/2 real bosons, i.e. 1/(2 r) oscillators per fermion):
    beta F = - log 2 + log(2 sinh(beta m0/2))/(2 r)
             + sum_n { -1/2 log[(wt_n^2 + phi_n^2)/w_n^2] - Sigma_n G_n + phi_n F_n }
             + (1/4r) sum_m { log[1 + Pi_m/(W_m^2 + m0^2)] - Pi_m D_m }
             + W_G - W_F,
    W_G = (w0^3/2) beta int_0^beta D(tau) G(tau) G(-tau),   W_F = (w0^3/(2 Mf)) beta int_0^beta D(tau) F(tau)^2.
Energy: beta E = 3 (W_G - W_F) + beta m0^2 D(tau=0)/(2 r)   (from d(beta F)/d beta at the stationary point).

The fixed point is found by Anderson acceleration on (s_n, phi_n, Pi_m).
"""
import numpy as np
from ysyk_solver import YSYK


class Grid(YSYK):
    """Midpoint tau grid of ysyk_solver.YSYK with a faster forward transform."""

    def __init__(self, beta, ratio=1.0, w0=1.0, m0=1.0, M=2**14):
        super().__init__(beta, ratio=ratio, w0=w0, m0=m0, M=M)
        m = np.arange(-M // 2, M // 2)
        self._idx = m % M
        self._ph = np.exp(1j * np.pi * m / M) * self.dt
        self._phi = np.exp(-1j * np.pi * m / M)
        self.Dref = (np.exp(-m0 * self.tau) + np.exp(-m0 * (beta - self.tau))) / (2 * m0 * (1 - np.exp(-m0 * beta)))   # free oscillator
        self.D0w = 1.0 / (self.wb**2 + m0**2)

    def t2w(self, f, ferm):
        g = f * (self.phf if ferm else 1.0)
        F = np.fft.ifft(g) * self.M                  # sum_k g_k e^{+2 pi i m k/M}
        return F[self._idx] * self._ph

    def w2t(self, F, ferm):
        A = np.zeros(self.M, dtype=complex); A[self._idx] = F * self._phi
        X = np.fft.fft(A)
        if ferm:
            X = X * np.conj(self.phf)
        return X / self.beta


def _props(g, s, phi, P):
    """Propagators from the self-energies."""
    wt = g.wf + s
    den = wt**2 + phi**2
    Gw = 1j * wt / den
    Fw = phi / den
    Dw = 1.0 / np.maximum(g.wb**2 + g.m0**2 + P, 1e-6 * g.m0**2 + g.wb**2)
    Gt = (0.5 + g.w2t(Gw + 1.0 / (1j * g.wf), True)).real
    Ft = g.w2t(Fw, True).real
    Dt = (g.Dref + g.w2t(Dw - g.D0w, False)).real
    return wt, den, Gw, Fw, Dw, Gt, Ft, Dt


def _step(g, s, phi, P, Mf, kappa, sc):
    """One application of the self-consistency map (s, phi, P) -> (s', phi', P')."""
    wt, den, Gw, Fw, Dw, Gt, Ft, Dt = _props(g, s, phi, P)
    w3 = g.w0**3
    s_new = g.t2w(w3 * Dt * Gt, True).imag
    Pt = -2 * w3 * g.r * Gt * Gt[::-1]
    if sc:
        phi_new = g.t2w((w3 / Mf) * Dt * Ft, True).real
        if kappa:
            Pt = Pt - 2 * w3 * g.r * kappa * Ft**2 / Mf
    else:
        phi_new = phi
    P_new = g.t2w(Pt, False).real
    return s_new, phi_new, P_new


def solve(beta, ratio=1.0, M=2**14, Mf=None, kappa=0.0, sc=False, init=None, seed=1e-3,
          tol=1e-11, maxiter=20000, mix=0.3, hist=8, w0=1.0, m0=1.0, verbose=False):
    """Solve the Schwinger-Dyson (sc=False) or Nambu-Eliashberg (sc=True) equations at inverse temperature beta.
    init: dict from a previous solve (any beta, any grid); it is interpolated in frequency.
    Returns a dict with the grid g, s, phi, P, the residual and the iteration count."""
    g = Grid(beta, ratio=ratio, w0=w0, m0=m0, M=M)
    n = M
    if init is None:
        s = np.sign(g.wf) * 0.5 * w0**3 / (2 * m0) / np.maximum(np.abs(g.wf), 1.0)
        P = np.zeros(n)
        phi = seed * np.ones(n) if sc else np.zeros(n)
    else:
        gi = init["g"]
        aw = np.abs(g.wf); o = np.argsort(np.abs(gi.wf))
        s = np.sign(g.wf) * np.interp(aw, np.abs(gi.wf)[o], np.abs(init["s"])[o])
        phi = np.interp(aw, np.abs(gi.wf)[o], init["phi"][o]) if sc else np.zeros(n)
        ob = np.argsort(np.abs(gi.wb))
        P = np.interp(np.abs(g.wb), np.abs(gi.wb)[ob], init["P"][ob])
        # beyond the old Nyquist frequency use the 1/W^2 tail of Pi
        wmax = np.abs(gi.wb).max()
        big = np.abs(g.wb) > wmax
        if big.any():
            P[big] = init["P"][np.argmax(np.abs(gi.wb))] * wmax**2 / g.wb[big]**2
            bigf = np.abs(g.wf) > np.abs(gi.wf).max()
            s[bigf] = np.sign(g.wf[bigf]) * np.abs(init["s"][np.argmax(np.abs(gi.wf))]) * np.abs(gi.wf).max() / np.abs(g.wf[bigf])
        if sc and init.get("phi") is not None and np.max(np.abs(phi)) < seed:
            phi = phi + seed

    def pack(s, phi, P):
        return np.concatenate([s, phi, P]) if sc else np.concatenate([s, P])

    def unpack(v):
        if sc:
            return v[:n], v[n:2 * n], v[2 * n:]
        return v[:n], np.zeros(n), v[n:]

    def resid(v):
        s, phi, P = unpack(v)
        return pack(*_step(g, s, phi, P, Mf, kappa, sc)) - v

    def ok(v):
        return np.all(np.isfinite(v)) and np.min(g.wb**2 + g.m0**2 + unpack(v)[2]) > 0

    v = pack(s, phi, P)
    V, Fh = [], []
    f = resid(v); res = np.max(np.abs(f)); best = res; vbest, fbest = v.copy(), f.copy()
    it = 0; x = mix; plain = 0
    for it in range(1, maxiter + 1):
        res = np.max(np.abs(f))
        if verbose and it % 50 == 0:
            print(it, res, x, flush=True)
        if res < tol:
            break
        if not np.isfinite(res) or res > 20 * best:     # step went wrong: back to the best point, plain mixing for a while
            v, f = vbest.copy(), fbest.copy(); V, Fh = [], []; x = max(0.5 * x, 0.02); plain = 20
            res = best
        elif res < best:
            best = res; vbest, fbest = v.copy(), f.copy()
        V.append(v.copy()); Fh.append(f.copy())
        if len(V) > hist + 1:
            V.pop(0); Fh.pop(0)
        vn = None
        if len(V) > 1 and plain == 0:
            dF = np.array([Fh[i + 1] - Fh[i] for i in range(len(V) - 1)]).T
            dV = np.array([V[i + 1] - V[i] for i in range(len(V) - 1)]).T
            gam = np.linalg.lstsq(dF, f, rcond=1e-10)[0]
            vn = v + x * f - (dV + x * dF) @ gam
            if not ok(vn):
                vn = None; V, Fh = [], []
        if vn is None:
            vn = v + x * f
            plain = max(plain - 1, 0)
            if plain == 0 and len(V) > 2:
                V, Fh = V[-2:], Fh[-2:]
        v = vn
        f = resid(v)
    s, phi, P = unpack(v)
    return dict(g=g, s=s, phi=phi, P=P, res=res, it=it, beta=beta, Mf=Mf, kappa=kappa, sc=sc)


def thermo(sol):
    """Free energy, energy and entropy per fermion from a converged solution, with the individual pieces."""
    g, s, phi, P = sol["g"], sol["s"], sol["phi"], sol["P"]
    b, r, w3, m0, M = g.beta, g.r, g.w0**3, g.m0, g.M
    Mf, kappa, sc = sol["Mf"], sol["kappa"], sol["sc"]
    wt, den, Gw, Fw, Dw, Gt, Ft, Dt = _props(g, s, phi, P)
    # fermion sector: -1/2 log[(wt^2+phi^2)/w^2] - Sigma_n G_n + phi_n F_n, combined so that the sum converges as 1/w^4
    SG_n = -s * wt / den                    # Sigma_n G_n = (i s)(i wt/den)
    PF_n = phi**2 / den
    LF = np.sum(-0.5 * np.log(den / g.wf**2) - SG_n + PF_n)
    # boson sector
    LB = np.sum(np.log1p(P * g.D0w)); TPD = np.sum(P * Dw)
    WG = -0.5 * w3 * b * np.sum(Dt * Gt * Gt[::-1]) * g.dt
    WF = 0.5 * (w3 / Mf) * b * np.sum(Dt * Ft**2) * g.dt if sc else 0.0
    f0 = -np.log(2.0) + (b * m0 / 2 + np.log1p(-np.exp(-b * m0))) / (2 * r)
    # full functional; on a stationary solution  sum SG_n = 2 WG, sum PF_n = 2 WF, TPD/(4r) = WG - WF
    bF = f0 + LF + (LB - TPD) / (4 * r) + WG - WF
    # "on-shell" form valid only at a stationary point
    bF_os = f0 + LF + LB / (4 * r)
    D0 = 1.0 / np.tanh(b * m0 / 2) / (2 * m0) + np.sum(Dw - g.D0w) / b
    E = 3 * (WG - WF) / b + m0**2 * D0 / (2 * r)                    # from d(beta F)/d beta
    E_eom = (2 * WG - 2 * WF) / b + (m0**2 * D0 + 0.5 * TPD / b) / (2 * r)   # <H_int> + <H_b> from equal-time correlators
    n0 = M // 2
    out = dict(beta=b, T=1 / b, bF=bF, F=bF / b, bF_os=bF_os, E=E, E_eom=E_eom, S=b * E - bF, WG=WG, WF=WF,
               TPD=TPD, LF=LF, LB=LB, D0=D0, m2=g.wb[n0]**2 + m0**2 + P[n0], Gh=0.5 * (Gt[M // 2 - 1] + Gt[M // 2]),
               gap=phi[n0] * g.wf[n0] / wt[n0], Z=wt[n0] / g.wf[n0], phi0=phi[n0], res=sol["res"], it=sol["it"],
               caus=np.min(s * np.sign(g.wf)))      # causality requires s_n sgn(w_n) >= 0
    return out


def equal_time(sol):
    """Independent evaluation of the equal-time correlators that enter <H>:
    G'(0+) and D''(0+) from the tau grid (polynomial extrapolation to tau = 0), versus their Matsubara expressions."""
    g, s, phi, P = sol["g"], sol["s"], sol["phi"], sol["P"]
    wt, den, Gw, Fw, Dw, Gt, Ft, Dt = _props(g, s, phi, P)
    b, w3 = g.beta, g.w0**3
    k = 6
    t = g.tau[:k]
    pG = np.polyfit(t, Gt[:k], 4); dG0 = np.polyval(np.polyder(pG), 0.0)
    pD = np.polyfit(t, Dt[:k], 4); ddD0 = np.polyval(np.polyder(pD, 2), 0.0)
    dG0_sd = -w3 * np.sum(Dt * Gt * Gt[::-1]) * g.dt                    # T sum_n Sigma_n G_n = int Sigma(tau) G(-tau)
    ddD0_sd = np.sum((g.m0**2 + P) * Dw - g.m0**2 * g.D0w) / b + g.m0 / (2 * np.tanh(b * g.m0 / 2))
    return dG0, dG0_sd, ddD0, ddD0_sd


if __name__ == "__main__":
    # exact checks: (1) free limit w0 -> 0 reproduces the free fermion and oscillator; (2) agreement with ysyk_solver.YSYK
    sol = solve(8.0, ratio=1.0, M=2**12, w0=1e-4)
    th = thermo(sol); b = 8.0
    Sfree = np.log(2) + 0.5 * (b / 2 / np.tanh(b / 2) - np.log(2 * np.sinh(b / 2)))
    print("free limit: S =", th["S"], " exact", Sfree, " E =", th["E"], " exact", 0.25 / np.tanh(b / 2))
    from ysyk_solver import anneal
    so = anneal([1, 2, 4, 8, 16], ratio=0.5, M=2**12)
    init = None
    for bb in [1, 2, 4, 8, 16]:
        init = solve(bb, ratio=0.5, M=2**12, init=init)
    th = thermo(init)
    print("m^2 (this solver, ysyk_solver):", th["m2"], so.mass2(), " G(beta/2):", th["Gh"], so.Gt[so.M // 2], " iters", init["it"])
    print("stationarity: sum Sigma G - 2 W_G =", -np.sum(init["s"] * (init["g"].wf + init["s"]) / (init["g"].wf + init["s"])**2) - 2 * th["WG"],
          " (1/w^2 tail, not zero);  TPD/4r - W_G =", th["TPD"] / (4 * 0.5) - th["WG"], "  bF - bF_os =", th["bF"] - th["bF_os"])
    print("equal-time: G'(0+) grid, SD; D''(0+) grid, SD:", equal_time(init))
