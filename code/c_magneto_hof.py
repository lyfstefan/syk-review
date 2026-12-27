"""Exact conductivity tensor of the square lattice at flux theta = 2 pi p/q per plaquette for a local self-energy:
G(w) = (z(w) - H_B)^{-1}, H_B = Hofstadter Hamiltonian (Landau gauge, magnetic unit cell of q sites), no vertex corrections.
Kubo-Bastin formula split into Fermi-surface and Fermi-sea parts (units N e^2/hbar, a = 1):
    sigma_xx  = pi int(-f') Tr[v_x Ahat v_x Ahat]/V
    sigma_xy  = (1/2pi) int(-f') X_a(w) - (1/2pi) int f Re[z'(w) D(z)],
    X_a = (1/2)(Tr[v_x G^R v_y G^A] - Tr[v_x G^A v_y G^R])/V,   D = Tr[v_x G' v_y G - v_x G v_y G']/V,  G' = dG/dz.
Used to check the weak-field band formula, the plaquette (hopping-expansion) formulas and the magnetoresistance."""
import numpy as np


def hof_blocks(t, p, q, nkx, nky):
    """Yield E_n(k), Wxx_nm = |<n|v_x|m>|^2, Wi_nm = Im[<n|v_x|m><m|v_y|n>] on a grid of the magnetic zone."""
    th = 2 * np.pi * p / q; x = np.arange(q)
    for kx in (np.arange(nkx) + 0.5) * 2 * np.pi / (q * nkx):
        for ky in (np.arange(nky) + 0.5) * 2 * np.pi / (nky if p == 0 else q * nky):   # at p = 0 the ky period is 2 pi
            H = np.zeros((q, q), complex); vx = np.zeros((q, q), complex)
            for i in range(q):
                j = (i + 1) % q
                H[j, i] += -t * np.exp(-1j * kx); H[i, j] += -t * np.exp(1j * kx)
                vx[j, i] += 1j * t * np.exp(-1j * kx); vx[i, j] += -1j * t * np.exp(1j * kx)
            H += np.diag(-2 * t * np.cos(ky - th * x)); vy = np.diag(2 * t * np.sin(ky - th * x)).astype(complex)
            E, U = np.linalg.eigh(H)
            Vx = U.conj().T @ vx @ U; Vy = U.conj().T @ vy @ U
            yield E, np.abs(Vx) ** 2, (Vx * Vy.T).imag


def sea_grid(w, T, wfine=0.6, step=16):
    """Indices and trapezoid weights: every point for |w| < wfine, every `step`-th point outside."""
    i0 = np.where(np.abs(w) < wfine)[0]
    lo = np.arange(0, i0[0], step); hi = np.arange(i0[-1] + 1, len(w), step)
    idx = np.concatenate([lo, i0, hi]); ww = w[idx]
    wt = np.zeros(len(idx)); wt[1:] += 0.5 * np.diff(ww); wt[:-1] += 0.5 * np.diff(ww)
    return idx, wt


def hof_sigma(w, z, T, t, p, q, nkx=None, nky=None, cut=45.0, sea=True, wfine=0.6):
    nkx = nkx or max(4, 96 // q); nky = nky or (nkx * q if p == 0 else nkx)
    dw = w[1] - w[0]
    st = max(1, int(T / 40 / dw))                               # thermal window, spacing at most T/40
    m = np.where(np.abs(w) < cut * T)[0][::st]; mf = 1 / (4 * T * np.cosh(w[m] / (2 * T)) ** 2) * dw * st; zs = z[m]
    idx, wt = sea_grid(w, T, wfine); zz = z[idx]; zp = np.gradient(z, dw)[idx]
    fz = 0.5 * (1 - np.tanh(np.clip(w[idx] / (2 * T), -300, 300))) * wt * zp
    sxx = 0.0; sI = 0.0; sII = 0.0; nb = 0
    for E, Wxx, Wi in hof_blocks(t, p, q, nkx, nky):
        R = 1 / (zs[:, None] - E[None, :]); a = -R.imag / np.pi
        sxx += np.pi * np.sum(mf * ((a @ Wxx) * a).sum(1))
        sI += np.sum(mf * (-(R * (R.conj() @ Wi)).sum(1).imag)) / (2 * np.pi)
        if sea:
            for i0 in range(0, len(zz), 4000):
                g = 1 / (zz[i0:i0 + 4000, None] - E[None, :])
                D = 2j * ((g * g) @ Wi * g).sum(1)
                sII += -np.sum((fz[i0:i0 + 4000] * D).real) / (2 * np.pi)
        nb += 1
    norm = nb * q
    return sxx / norm, (sI + sII) / norm, sI / norm, sII / norm


def refine(w, z, fac=8, W=2.0):
    """Cubic-spline interpolation of z(w) onto a uniform grid `fac` times finer on |w| < W (needed when Im z is below the grid step of Re z)."""
    from scipy.interpolate import CubicSpline
    wf = np.arange(-W, W, (w[1] - w[0]) / fac)
    return wf, CubicSpline(w, z)(wf)


if __name__ == "__main__":
    import c_magneto_solver as cs
    out = {}
    # ---- test 1: constant damping near the band bottom: sign, Drude limit and the weak-field band formula
    t = 1.0; T = 0.02; Gam = 0.5; mu = -3.4
    w = np.linspace(-12, 12, 2**15, endpoint=False); z = w + mu + 1j * Gam
    tf = cs.transport_functions(t); s = dict(w=w, z=z, T=T, t=t)
    wf = cs.weak_field(s, tf); r1 = []
    print("test 1 (constant Gamma=0.5t, mu=-3.4t, T=0.02t): band formulas sigma_xx=%.6f sigma_xy/theta=%.6f" % (wf["sxx"], wf["sxy"]))
    for (p, q) in ((0, 4), (1, 128), (1, 96), (1, 64), (1, 48)):
        th = 2 * np.pi * p / q
        sxx, sxy, sI, sII = hof_sigma(w, z, T, t, p, q, nkx=24 if p == 0 else None)
        r1.append((th, sxx, sxy))
        if p == 0: print("   zero flux: exact k-sum sigma_xx=%.6f, sigma_xy=%.1e" % (sxx, sxy)); continue
        print("   flux %d/%d: exact sigma_xx=%.6f  sigma_xy/theta=%.6f (surface %.5f, sea %.5f)  ratio to weak-field formula %.5f" % (p, q, sxx, sxy / th, sI / th, sII / th, sxy / th / wf["sxy"]), flush=True)
    r1 = np.array(r1); a, b = r1[1], r1[3]                      # Richardson in theta^2 from 1/128 and 1/64
    ext = (a[2] / a[0] * b[0]**2 - b[2] / b[0] * a[0]**2) / (b[0]**2 - a[0]**2)
    print("   theta -> 0 extrapolation of sigma_xy/theta: %.6f, ratio to weak-field formula %.5f" % (ext, ext / wf["sxy"]))
    out["drude"] = r1
    # ---- test 2: hopping expansion with the local functions of a dot (small hopping), all flux
    J = 1.0; Q = -0.2; Td = 0.05
    d = cs.solve_Q(Td, Q, -0.2027, J, 0.0, wmax=10.0, n=2**16)
    for th_ in (0.02, 0.01):
        inc = cs.incoherent(d, th_); rows = []
        s0 = hof_sigma(d["w"], d["z"], Td, th_, 0, 4, nkx=12)
        print("test 2 (dot self-energy, Q=-0.2, T=0.05J, hopping %.2fJ): sigma_xx(0) exact %.6e, order t^2 %.6e, ratio %.4f" % (th_, s0[0], inc["sxx"], s0[0] / inc["sxx"]))
        for (p, q) in ((1, 24), (1, 12), (1, 8), (1, 6), (1, 4), (1, 3), (3, 8)):
            th = 2 * np.pi * p / q
            sxx, sxy, sI, sII = hof_sigma(d["w"], d["z"], Td, th_, p, q, nkx=max(4, 48 // q))
            rows.append((th, sxx, sxy, inc["sxy"] * np.sin(th), sxx - s0[0], inc["dsxx"] * (1 - np.cos(th))))
            print("   theta=%.4f: sigma_xy exact %.5e, plaquette formula %.5e, ratio %.4f | sigma_xx(theta)-sigma_xx(0) exact %.5e, formula %.5e, ratio %.4f"
                  % (th, sxy, rows[-1][3], sxy / rows[-1][3], rows[-1][4], rows[-1][5], rows[-1][4] / rows[-1][5]), flush=True)
        out["plaq_t%03d" % round(1000 * th_)] = np.array(rows)
    np.savez("../figures/data_c_magneto_hof_tests.npz", **out)
