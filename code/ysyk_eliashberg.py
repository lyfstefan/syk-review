"""Nonlinear Eliashberg equations of the 0d Yukawa-SYK model below T_c (Nambu form, large N, M).
Normal self-energy Sigma(i w_n) = i s_n (s_n real, odd), anomalous phi_n (real, even):
    G_n = i wt_n / (wt_n^2 + phi_n^2),  F_n = phi_n / (wt_n^2 + phi_n^2),  wt_n = w_n + s_n,
    Sigma(tau) = w0^3 D(tau) G(tau),    phi(tau) = (w0^3/M) D(tau) F(tau),
    Pi(tau) = -2 w0^3 (M/N) G(tau) G(beta - tau)   (the F F term is down by 1/M and dropped),
    D(i W) = 1/(W^2 + m0^2 + Pi(i W)).
For phi -> 0 this reduces to the normal state of ysyk_solver.py and the linearized kernel of ysyk_pairing.py."""
import numpy as np
from ysyk_solver import YSYK

def solve_sc(beta, Nf=100, Mf=4, Mg=2**14, phi0=None, s0=None, tol=1e-11, maxiter=40000, x=0.3, seed=1e-3):
    S = YSYK(beta, ratio=Mf / Nf, M=Mg)
    w0, m0, r = S.w0, S.m0, S.r
    wn = S.wf; W2 = S.wb ** 2
    s = (np.sign(wn) * 0.5 if s0 is None else s0.copy())
    phi = (seed * np.ones_like(wn) if phi0 is None else phi0.copy())
    Dref = np.cosh(m0 * (beta / 2 - S.tau)) / (2 * m0 * np.sinh(m0 * beta / 2))
    old = np.inf
    for it in range(maxiter):
        wt = wn + s
        den = wt ** 2 + phi ** 2
        Gw = 1j * wt / den; Fw = phi / den
        Gt = (0.5 + S.w2t(Gw + 1.0 / (1j * wn), True)).real
        Ft = S.w2t(Fw, True).real
        Pt = -2 * w0 ** 3 * r * Gt * Gt[::-1]
        Pw = S.t2w(Pt, False).real
        Dw = 1.0 / np.maximum(W2 + m0 ** 2 + Pw, 1e-6 * m0 ** 2 + W2)
        Dt = (Dref + S.w2t(Dw - 1.0 / (W2 + m0 ** 2), False)).real
        s_new = S.t2w(w0 ** 3 * Dt * Gt, True).imag
        phi_new = S.t2w((w0 ** 3 / Mf) * Dt * Ft, True).real
        d = np.sqrt(np.mean((s_new - s) ** 2 + (phi_new - phi) ** 2))
        if d > old: x = max(0.7 * x, 0.02)
        old = d
        s = (1 - x) * s + x * s_new; phi = (1 - x) * phi + x * phi_new
        if d < tol: break
    n0 = Mg // 2
    return dict(beta=beta, wn=wn, s=s, phi=phi, gap=phi[n0] * wn[n0] / (wn[n0] + s[n0]), it=it, d=d,
                Z0=(wn[n0] + s[n0]) / wn[n0], Gt=Gt, Dt=Dt)

if __name__ == "__main__":
    rows = []; prev = None
    for beta in (20, 30, 40, 50, 60, 65, 70, 75, 80, 90, 100, 120, 150, 200, 300, 400, 600):
        Mg = 2 ** 14 if beta <= 150 else 2 ** 16
        phi0 = s0 = None
        if prev is not None:   # interpolate previous solution in frequency
            phi0 = np.interp(np.abs(S_wn := (2 * (np.arange(-Mg // 2, Mg // 2)) + 1) * np.pi / beta), np.abs(prev['wn']), prev['phi'])
            s0 = np.sign(S_wn) * np.interp(np.abs(S_wn), np.abs(prev['wn']), np.abs(prev['s']))
            phi0 = np.maximum(phi0, 1e-3)
        res = solve_sc(beta, Mg=Mg, phi0=phi0, s0=s0)
        prev = res
        rows.append((1 / beta, res['gap'], res['phi'][Mg // 2], res['Z0'], res['it'], res['d']))
        print(f"T={1/beta:.5f}  Delta(pi T)={res['gap']:.5e}  phi_0={res['phi'][Mg//2]:.4e}  Z={res['Z0']:.3f}  it={res['it']} d={res['d']:.1e}", flush=True)
    np.save("../figures/data_ysyk_eliashberg.npy", np.array(rows))
