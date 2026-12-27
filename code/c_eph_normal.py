"""c_eph_normal.py -- normal state of the electron-phonon SYK model (omega_0 = 1): phonon softening omega_r^2(T) = 1 + P(0)
and G(beta/2) for several couplings, annealed from high temperature.
Checks printed:
 (1) high T: omega_r^2 = 1 - g^2/(2T) + g^4/(12 T^2) + ...  (free-fermion bubble plus static self-energy);
 (2) impurity regime (g >> 1, 1/g^2 << T << g^2): omega_r^2 = u_imp(T) = [(sqrt(b^2+4)-b)/2]^2, b = 8 g/(3 pi sqrt T),
     and G(beta/2) = 2T/Omega_0, Omega_0 = 2 g sqrt(T/u);
 (3) weak coupling: omega_r^2 and G(beta/2)/g^... depend on T/g^2 only (collapse), local exponents -> 1-2x, 1-x with x = 0.1593.
Writes ../figures/data_c_eph_normal.npz."""
import time
import numpy as np
import c_eph_lib as L


def Mgrid(beta, g):
    need = max(80.0, 10 * 16 * g * g / (3 * np.pi)) * beta / np.pi
    return int(2 ** max(13, int(np.ceil(np.log2(need)))))


def u_imp(T, g):
    b = 8 * g / (3 * np.pi * np.sqrt(T))
    return ((np.sqrt(b * b + 4) - b) / 2) ** 2


def run_g(g, Tlo=0.004, ratio=1.2):
    T = max(4 * g * g, 4.0); prev = None; rows = []
    while T > Tlo:
        b = 1.0 / T
        s = L.normal(b, g, M=Mgrid(b, g), prev=prev, maxiter=5000)
        rows.append((T, s.mass2(), s.Gt[s.M // 2 - 1:s.M // 2 + 1].mean(), s.iters, s.M))
        prev = s; T /= ratio
    return g, np.array(rows)


if __name__ == "__main__":
    import parallel_utils as pu
    t0 = time.time()
    gs = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    res = pu.pmap(run_g, gs, workers=1)
    out = {}
    for g, rows in res:
        out[f"g{g}"] = rows
        print(f"== g={g}: {len(rows)} temperatures, max iterations {int(rows[:,3].max())}, T_min={rows[-1,0]:.4g} [{time.time()-t0:.0f}s]")
    # (1) high-T
    print("(1) high T: wr2 vs 1 - g^2/(2T) + g^4/(12 T^2)")
    for g, rows in res:
        for T, wr2, Gh, it, M in rows[:2]:
            p1 = 1 - g * g / (2 * T); p2 = p1 + g ** 4 / (12 * T * T)
            print(f"   g={g} T={T:.3f} wr2={wr2:.6f}  1st order={p1:.6f} (diff {wr2-p1:.2e})  2nd order={p2:.6f} (diff {wr2-p2:.2e})")
    # (2) impurity regime
    print("(2) impurity regime: wr2 vs u_imp, G(beta/2) vs 2T/Omega0")
    for g, rows in res:
        if g < 2: continue
        for T, wr2, Gh, it, M in rows:
            if 0.3 / g ** 2 < T < 0.3 * g ** 2 and abs(np.log(T) - np.round(np.log(T) / np.log(4)) * np.log(4)) < 0.1:
                u = u_imp(T, g); Om = 2 * g * np.sqrt(T / u)
                print(f"   g={g} T={T:.4f} wr2={wr2:.5f} u_imp={u:.5f} ({wr2/u-1:+.3f})  G(b/2)={Gh:.5f} 2T/Om0={2*T/Om:.5f} ({Gh/(2*T/Om)-1:+.3f})")
    # (3) weak coupling collapse and exponents
    print("(3) weak coupling: local exponents of wr2 and G(beta/2) at the lowest temperatures")
    for g, rows in res:
        T = rows[:, 0]; w = rows[:, 1]; Gh = rows[:, 2]
        e1 = np.log(w[-1] / w[-4]) / np.log(T[-1] / T[-4]); e2 = np.log(Gh[-1] / Gh[-4]) / np.log(T[-1] / T[-4])
        print(f"   g={g}: T/g^2={T[-1]/g**2:.4g}  d ln wr2/d ln T={e1:.4f} (1-2x=0.6814)  d ln G(b/2)/d ln T={e2:.4f} (1-x=0.8407)")
    for tt in (3.0, 1.0, 0.3, 0.164, 0.1):
        vals = []
        for g in (0.125, 0.25, 0.5):
            r = out[f"g{g}"]
            vals.append(np.interp(np.log(tt), np.log(r[::-1, 0] / g ** 2), r[::-1, 1]))
        ext = vals[0] - (vals[1] - vals[0]) / 3          # linear extrapolation in g^2 to g = 0
        print(f"   collapse T/g^2={tt}: wr2 at g=0.125, 0.25, 0.5: {vals[0]:.5f} {vals[1]:.5f} {vals[2]:.5f};  g->0 (linear in g^2): {ext:.5f}")
    np.savez("../figures/data_c_eph_normal.npz", **out)
    print(f"[{time.time()-t0:.0f}s]")
