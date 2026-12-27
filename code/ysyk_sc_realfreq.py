"""Real-frequency Nambu-Eliashberg solution of the 0d Yukawa-SYK model below T_c (large N, M; Nf = 100, Mf = 4 as in ysyk_eliashberg.py).

ysyk conventions: every fermionic X(tau) = int dw rho_X(w) e^{-w tau}(1-f) (0<tau<beta) has X(i w_n) = -int rho_X/(i w_n - w), X_R = -int rho_X/(w - w' + i0),
so rho_X = Im X_R / pi. With wt_R = w + Sigma_R (ysyk sign), phi_R the continuation of phi_n:
   G_R = -wt_R / (wt_R^2 - phi_R^2),  F_R = -phi_R / (wt_R^2 - phi_R^2),  A = Im G_R/pi,  rho_F = Im F_R/pi,
   s>(t) = w0^3 d>(t) g>(t), s<(t) = w0^3 d<(t) g<(t),       rho_Sigma = (s> + s<)/2pi,   Im Sigma_R = +pi rho_Sigma,
   p>(t) = (w0^3/M) d>(t) f>(t), p<(t) = (w0^3/M) d<(t) f<(t),  rho_phi = (p> + p<)/2pi,   Im phi_R = +pi rho_phi,
   g> <-> 2 pi A (1-f), g< <-> 2 pi A f, f> <-> 2 pi rho_F (1-f), f< <-> 2 pi rho_F f; boson as in ysyk_realfreq.py."""
import numpy as np
from ysyk_realfreq import Grid, hilbert_re

def solve_sc(T, Nf=100, Mf=4, w0=1.0, m0=1.0, grid=None, init=None, seed=0.02, tol=1e-8, maxiter=20000, x=0.2, verbose=False):
    g = grid or Grid(); w = g.w; dw = g.dw; r = Mf / Nf; eta = 2 * dw; i0 = g.n // 2
    f = 0.5 * (1 - np.tanh(w / (2 * T))); nb = 0.5 / np.tanh(w / (2 * T)) - 0.5
    if init is None:
        SR = 0.5j * np.ones_like(w); PR = np.zeros_like(w, dtype=complex); phR = seed * np.ones_like(w, dtype=complex)
    else:
        SR, PR, phR = init
    dold = np.inf
    for it in range(maxiter):
        wt = w + 1j * eta + SR
        den = wt**2 - phR**2
        GR = -wt / den; FR = -phR / den
        A = GR.imag / np.pi; rF = FR.imag / np.pi
        DR = 1.0 / (w**2 - m0**2 - PR); B = -DR.imag / np.pi
        gg = g.w2t(2 * np.pi * A * (1 - f)); gl = g.w2t(2 * np.pi * A * f)
        fg = g.w2t(2 * np.pi * rF * (1 - f)); fl = g.w2t(2 * np.pi * rF * f)
        dg = g.w2t(2 * np.pi * B * (1 + nb)); dl = g.w2t(2 * np.pi * B * nb)
        rS = (g.t2w(w0**3 * dg * gg) + g.t2w(w0**3 * dl * gl)).real / (2 * np.pi)
        rP = (g.t2w(w0**3 / Mf * dg * fg) + g.t2w(w0**3 / Mf * dl * fl)).real / (2 * np.pi)
        pg = -2 * w0**3 * r * gg * g.rev(gl); rPi = (g.t2w(pg) - g.t2w(g.rev(pg))).real / (2 * np.pi)
        SRn = hilbert_re(np.pi * rS) + 1j * np.pi * rS
        phn = hilbert_re(np.pi * rP) + 1j * np.pi * rP
        PRn = hilbert_re(np.pi * rPi) + 1j * np.pi * rPi
        d = (np.sum(np.abs(SRn - SR)) + np.sum(np.abs(phn - phR)) + np.sum(np.abs(PRn - PR))) * dw
        if d > dold: x = max(0.6 * x, 0.01)
        else: x = min(1.05 * x, 0.4)
        dold = d
        while True:
            PRm = (1 - x) * PR + x * PRn
            if m0**2 + PRm[i0].real > 0 or x < 1e-4: break
            x *= 0.3
        SR = (1 - x) * SR + x * SRn; phR = (1 - x) * phR + x * phn; PR = PRm
        if verbose and it % 100 == 0: print(it, d, x, phR[i0].real, flush=True)
        if d < tol: break
    wt = w + 1j * eta + SR; den = wt**2 - phR**2
    return dict(w=w, SR=SR, PR=PR, phR=phR, A=(-wt / den).imag / np.pi, it=it, d=d, T=T, m2=m0**2 + PR[i0].real)

def matsubara_phi(res, T, nmax=4):
    """phi(i w_n) and s_n reconstructed from the real-axis spectral functions (check against ysyk_eliashberg.py)."""
    w = res["w"]; dw = w[1] - w[0]; wn = (2 * np.arange(nmax) + 1) * np.pi * T
    rphi = res["phR"].imag / np.pi; rS = res["SR"].imag / np.pi
    phi = np.array([np.sum(-rphi / (1j * x - w)).real * dw for x in wn])
    s = np.array([np.sum(-rS / (1j * x - w)).imag * dw for x in wn])
    return wn, phi, s

if __name__ == "__main__":
    import sys, time
    from ysyk_eliashberg import solve_sc as mats
    T = float(sys.argv[1]) if len(sys.argv) > 1 else 0.008
    g = Grid(40.0, int(sys.argv[2]) if len(sys.argv) > 2 else 2**17); t0 = time.time()
    # anneal: normal-ish start at high T then cool with a seed
    init = None
    for TT in (0.05, 0.03, 0.02, T):
        if TT == T: init = (init[0], init[1], 0.05 * np.ones_like(init[2]))       # re-seed the gap below T_c
        R = solve_sc(TT, grid=g, init=init, verbose=False); init = (R["SR"], R["PR"], R["phR"])
        print(f"T={TT}: it={R['it']} d={R['d']:.1e} m2={R['m2']:.4f} phi_R(0)={R['phR'][g.n//2].real:.4e}  {time.time()-t0:.0f}s", flush=True)
    wn, phi, s = matsubara_phi(R, T)
    M = mats(1 / T, Mg=2**15)
    n0 = len(M["wn"]) // 2
    print("Matsubara phi_n (real axis):", np.round(phi, 5)); print("Matsubara phi_n (direct):   ", np.round(M["phi"][n0:n0 + 4], 5))
    print("s_n (real axis):", np.round(s, 5), " direct:", np.round(M["s"][n0:n0 + 4], 5))
