"""Matsubara-axis solution of the 2d Yukawa-SYK model (uses c_ysyk2d_lib.py): clean critical Fermi surface (z = 3) and the
same model with potential disorder (z = 2).  Writes figures/data_c_ysyk2d_matsubara.npz and prints the checks quoted in the text.

Checks printed:
  (1) thermal mass against m^2 (1 + delta) = (u T / 4 pi) log((gamma T)^{2/3} / m^2), delta = u T sum_{n != 0} int_q D^2
  (2) quantum part of the self-energy against c_f (2/3)(2 pi T)^{2/3} H_{1/3}(n), and the exponent/prefactor fit at T -> 0
  (3) thermal part against the closed form (g^2 T / 2 pi) arccos(A/v m) / sqrt(v^2 m^2 - A^2)
  (4) feedback of the self-energy on the Landau damping
  (5) disordered case: S(w_n) against (g^2 T / 2 pi Gam) sum_{|m|<=n} log[Gam^2 / (vF^2 (c_d |W_m| + m^2))]"""
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import zeta
from c_ysyk2d_lib import Model, solve_fermion, pi_feedback, nodes


def H13(n):
    n = np.asarray(n)
    out = np.zeros(len(n))
    for i, k in enumerate(n):
        out[i] = np.sum(np.arange(1, k + 1)**(-1 / 3)) if k < 4000 else zeta(1 / 3) + 1.5 * (k + 0.5)**(2 / 3)
    return out


def delta_of(mod, T, m2):
    k, w = nodes(1, int(1e4 / (2 * np.pi * T)), 64, 0.02)
    return mod.u * 2 * T * np.sum(w * ((mod.D(2 * np.pi * T * k, m2)**2) @ mod.wq))


def sq_feedback(mod, T, sol, m2, n, nd=48, r=0.03):
    """SQ(n) recomputed once with the damping that contains the full self-energy (one-shot, S fixed); returns (with, without)"""
    from c_ysyk2d_lib import nodes2
    F, S = sol["n"], sol["S"]; xF = np.log(F + 0.5)
    A = lambda l: (2 * l + 1) * np.pi * T + np.interp(np.log(np.minimum(l, F[-1]) + 0.5), xF, S)
    k1, w1 = nodes2(1, n, nd, r); k2, w2 = nodes(n + 1, int(30 / (2 * np.pi * T)), nd, r)
    res = []
    for fb in (True, False):
        def K(k, Aarr):
            o = np.zeros(len(k))
            for j, m in enumerate(k):
                W = 2 * np.pi * T * m
                dmp = pi_feedback(mod, T, sol, int(m)) if fb else mod.damp(W, mod.q)
                o[j] = np.sum(mod.wq / (mod.q**2 + W**2 + m2 + dmp) / np.sqrt((mod.vF * mod.q)**2 + Aarr[j]**2))
            return o
        acc = np.sum(w1 * (K(k1, A(n + k1)) + K(k1, A(n - k1)))) + np.sum(w2 * (K(k2, A(n + k2)) - K(k2, A(k2 - n - 1))))
        res.append(mod.g2 * T * acc)
    return res


if __name__ == "__main__":
    out = {}
    # ------------------------------------------------------------------ clean critical point
    mod = Model(g2=1.0, u=1.0)
    cf = mod.g2 / (2 * np.sqrt(3) * np.pi * mod.gamma**(1 / 3) * mod.vF)
    print(f"clean model: gamma = {mod.gamma}, c_f = {cf:.6f}, Lam = {mod.Lam}, u = {mod.u}")
    Ts = np.logspace(-9, -2, 29)
    rows = []
    for T in Ts:
        m2 = mod.mass(T)
        d = delta_of(mod, T, m2)
        law0 = brentq(lambda x: mod.u / (4 * np.pi) * np.log((mod.gamma * T)**(2 / 3) / (x * T)) - x, 1e-9, 1e3)
        law1 = brentq(lambda x: mod.u / (4 * np.pi) * np.log((mod.gamma * T)**(2 / 3) / (x * T)) - x * (1 + d), 1e-9, 1e3)
        # thermal self-energy at the first Matsubara frequency: h = g^2 T K(0, pi T + h)
        h = brentq(lambda h: mod.g2 * T * mod.K(np.zeros(1), np.array([np.pi * T + h]), m2)[0] - h, 0.0, 1.0)
        rows.append((T, m2, law0 * T, law1 * T, d, h, mod.g2 * T / (4 * mod.vF * np.sqrt(m2))))
    rows = np.array(rows); out["mass"] = rows
    print("(1) thermal mass   T, m2/T, law (delta=0), law with delta, delta, h/(v m), h/[g2 T/4 v m]")
    for r in rows[::4]:
        print(f"   {r[0]:.1e}  {r[1]/r[0]:.5f}  {r[2]/r[0]:.5f}  {r[3]/r[0]:.5f}  {r[4]:.4f}  {r[5]/np.sqrt(r[1]):.4f}  {r[5]/r[6]:.4f}")
    print(f"   max |m2/law1 - 1| = {np.max(np.abs(rows[:,1]/rows[:,3]-1)):.2e};  max |m2/law0 - 1| = {np.max(np.abs(rows[:,1]/rows[:,2]-1)):.3f}")
    # local slope d(m2/T)/d log(1/T) against u/(12 pi (1+delta)) (leading log)
    x = rows[:, 1] / rows[:, 0]; sl = -np.gradient(x, np.log(rows[:, 0]))
    print(f"   d(m2/T)/dlog(1/T) at T=1e-8: {np.interp(-8, np.log10(rows[:,0]), sl):.5f};  u/(12 pi (1+delta)(1+u/(4 pi x (1+delta)))) = "
          f"{mod.u/(12*np.pi*(1+rows[4,4]))/(1+mod.u/(4*np.pi*x[4]*(1+rows[4,4]))):.5f}")

    sols = {}
    for T in (1e-8, 1e-6, 1e-4):
        m2 = mod.mass(T); M = int(30 / (2 * np.pi * T))
        s = solve_fermion(mod, T, m2, M, nmax=int(3e-2 / (2 * np.pi * T)), r=0.03)
        pred = cf * (2 / 3) * (2 * np.pi * T)**(2 / 3) * H13(s["n"])
        sols[T] = (s, pred, m2)
        out[f"clean_T{T:g}"] = np.array([s["n"], s["w"], s["S"], s["ST"], s["SQ"], pred])
        A0 = s["w"][0] + s["S"][0]; vm = mod.vF * np.sqrt(m2)
        cl = mod.g2 * T / (2 * np.pi) * (np.arccos(A0 / vm) / np.sqrt(vm**2 - A0**2) if A0 < vm else np.arccosh(A0 / vm) / np.sqrt(A0**2 - vm**2))
        print(f"(2,3) T = {T:g}: {s['it']} iterations, err {s['err']:.1e}; SQ(n=0)/ST(n=0) = {s['SQ'][0]/s['ST'][0]:.2e}; "
              f"ST(0) = {s['ST'][0]:.6e}, closed form {cl:.6e}, leading g2 T/(4 v m) = {mod.g2*T/(4*vm):.6e}")
        for i in (1, 5, 20):
            print(f"      n = {s['n'][i]}: SQ/[c_f (2/3)(2 pi T)^(2/3) H_1/3(n)] = {s['SQ'][i]/pred[i]:.5f}")
    # T -> 0 fits at the lowest temperature
    s, pred, m2 = sols[1e-8]; T = 1e-8
    w, SQ = s["w"], s["SQ"]
    sel = (w > 60 * np.pi * T) & (w < 1e-3)
    ratio = SQ[sel] / pred[sel]
    A = np.vstack([np.ones(sel.sum()), w[sel]**(1 / 3), w[sel]**(2 / 3)]).T
    co = np.linalg.lstsq(A, ratio, rcond=None)[0]
    print(f"(2) prefactor: SQ/prediction = a0 + a1 w^(1/3) + a2 w^(2/3) for {w[sel].min():.1e} < w < {w[sel].max():.1e}: a0 = {co[0]:.5f}, a1 = {co[1]:.4f}, a2 = {co[2]:.4f}")
    shift = cf * (2 / 3) * zeta(1 / 3) * (2 * np.pi * T)**(2 / 3)        # finite-T offset of the harmonic number, removed before the power-law fit
    f = lambda p: (p[0] * w[sel]**p[1] * (1 + p[2] * w[sel]**(1 / 3)) - (SQ[sel] - shift)) / (SQ[sel] - shift)
    fit = least_squares(f, [cf, 0.66, -0.5], x_scale=[0.01, 0.01, 0.1])
    J = fit.jac; cov = np.linalg.inv(J.T @ J) * np.sum(fit.fun**2) / (sel.sum() - 3)
    print(f"(2) exponent: SQ - offset = a w^p (1 + b w^(1/3)): p = {fit.x[1]:.5f} +- {np.sqrt(cov[1,1]):.5f}, a/c_f = {fit.x[0]/cf:.5f} +- {np.sqrt(cov[0,0])/cf:.5f}, b = {fit.x[2]:.4f}")
    out["fit_clean"] = np.array([co[0], co[1], co[2], fit.x[0] / cf, fit.x[1], fit.x[2]])
    # local exponent
    lw = np.log(w[sel]); loc = np.gradient(np.log(SQ[sel] - shift), lw)
    print(f"    local exponent dlog(SQ-offset)/dlog w at w = {w[sel][3]:.1e}: {loc[3]:.4f};  at w = {w[sel][-3]:.1e}: {loc[-3]:.4f}")
    # (4) feedback of the self-energy on the damping
    print("(4) feedback: Pi_g[with S]/Pi_g[S = 0] at q = (gamma W_m)^(1/3) and at q = m (thermal momentum)")
    for T in (1e-8, 1e-4):
        s, pred, m2 = sols[T]
        for m in (1, 10, 1000):
            W = 2 * np.pi * T * m
            fb = pi_feedback(mod, T, s, m) / mod.damp(W, mod.q)
            print(f"    T = {T:g}, m = {m}: {np.interp((mod.gamma*W)**(1/3), mod.q, fb):.5f}   {np.interp(np.sqrt(m2), mod.q, fb):.4f}")
    for T in (1e-8, 1e-4):
        s, pred, m2 = sols[T]
        a, b = sq_feedback(mod, T, s, m2, 5)
        print(f"    T = {T:g}: SQ(n=5) with feedback / without = {a/b:.5f}  (without, from the solver: {s['SQ'][5]:.6e}, here {b:.6e})")
    # ------------------------------------------------------------------ potential disorder, uniform coupling only
    for Gam in (1.0, 0.1):
        md = Model(g2=1.0, Gam=Gam, u=1.0)
        cd = md.g2 * md.N0 / Gam
        T = 1e-8
        m2 = md.mass(T)
        d = delta_of(md, T, m2)
        a_law = brentq(lambda a: md.u / (4 * np.pi) * np.log(cd / a) - a * (1 + d), 1e-9, 1e3)
        s = solve_fermion(md, T, m2, int(30 / (2 * np.pi * T)), nmax=int(3e-2 / (2 * np.pi * T)), r=0.03)
        n = s["n"]
        cum = np.array([np.sum(np.log(Gam**2 / (md.vF**2 * T * (2 * np.pi * cd * np.arange(1, k + 1) + m2 / T)))) if k < 4000 else np.nan for k in n])
        cl = md.g2 * T / (2 * np.pi * Gam) * (np.log(Gam**2 / (md.vF**2 * m2)) + 2 * cum)
        Sin = s["S"] - Gam / 2
        T0 = md.g2 / (2 * np.pi**2 * Gam) * s["w"] * np.log(np.e * Gam**2 / (md.vF**2 * cd * s["w"]))
        wdis = Gam**3 / (md.vF**2 * md.g2 * md.N0)
        print(f"(5) Gam = {Gam}: c_d = {cd}, w_dis = {wdis:g}; m2/T = {m2/T:.5f}, law a(1+delta) = (u/4pi) log(c_d/a) gives {a_law:.5f} (delta = {d:.4f})")
        b = (cl[0] - Sin[0]) / s["w"][0]            # analytic (non-logarithmic) term -b w_n, fixed at n = 0
        print(f"      (S - Gam/2)/closed form at n = 0: {Sin[0]/cl[0]:.5f};  linear term b = {b:.5f}")
        from c_ysyk2d_lib import gl_log
        xW, wW = gl_log(1e-12, 1e3, per_efold=8, order=10); hA = 1e-5 * Gam
        dK = (md.K(xW, xW + Gam / 2 + hA, m2) - md.K(xW, xW + Gam / 2 - hA, m2)) / (2 * hA)
        print(f"      b from -(g2/pi) int dW dK/dA at A = W + Gam/2: {-md.g2/np.pi*np.sum(wW*dK):.5f}")
        for i in (1, 10, 47):
            print(f"      n = {n[i]}: (S - Gam/2 + b w_n)/closed form = {(Sin[i] + b*s['w'][i])/cl[i]:.5f}")
        sel = (s["w"] > 1e-6) & (s["w"] < 0.03 * min(wdis, Gam))
        y = (Sin[sel] + b * s["w"][sel]) * 2 * np.pi**2 * Gam / (md.g2 * s["w"][sel])
        pf = np.polyfit(np.log(1 / s["w"][sel]), y, 1)
        print(f"      fit (S - Gam/2 + b w) 2 pi^2 Gam/(g2 w) = s log(1/w) + k over {s['w'][sel].min():.1e} < w < {s['w'][sel].max():.1e}: s = {pf[0]:.4f}, "
              f"k = {pf[1]:.4f}  (prediction s = 1, k = log(e Gam^2/(v^2 c_d)) = {np.log(np.e*Gam**2/(md.vF**2*cd)):.4f})")
        for wt in (1e-6, 1e-4, 1e-2):
            i = np.argmin(np.abs(s["w"] - wt))
            print(f"      w = {s['w'][i]:.2e}: (S - Gam/2 - ST)/[g2 w log(e Gam^2/(v^2 c_d w))/(2 pi^2 Gam)] = {(Sin[i]-s['ST'][i])/T0[i]:.4f};"
                  f"  /[c_f w^(2/3)] = {(Sin[i]-s['ST'][i])/(cf*s['w'][i]**(2/3)):.4f}")
        out[f"dis_G{Gam:g}"] = np.array([n, s["w"], s["S"], s["ST"], s["SQ"], cl, T0])
    np.savez("../figures/data_c_ysyk2d_matsubara.npz", **out)
