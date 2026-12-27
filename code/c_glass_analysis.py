"""Analysis of the c_glass ED data (run after c_glass_ed.py and c_glass_largeN.py).

Prints: ground-state energies, quenched vs annealed free energies with the exact tensor-product bound,
Edwards-Anderson-type plateaus, the replica stability parameters lambda_2 (q=2 spins) and lambda_SYK,
level-spacing ratios (spin models), and the comparison of the N=24 quenched free energy with the large-N solution.
Energy unit eps: (1/D) E Tr H^2 = n eps^2.
"""
import os
from math import comb, log
import numpy as np

DATA = "../figures"
MODELS = [("syk", 4), ("spin", 2), ("spin", 3), ("spin", 4)]
SIZES = [8, 10, 12]


def load(kind, q, n):
    fn = f"{DATA}/data_c_glass_ed_{kind}_q{q}_n{n}.npz"
    return dict(np.load(fn)) if os.path.exists(fn) else None


def lme(x, axis=0):
    """log of the sample mean of exp(x)."""
    m = x.max(axis=axis)
    return m + np.log(np.mean(np.exp(x - m), axis=axis))


def bound_rate(kind, q, n):
    """exact v_phi/n for the product (spin) or Fock (SYK) basis: (1/n) log E Z >= log2 + beta^2 v/(2n)."""
    if kind == "spin":
        return 1.0 / 3 ** q
    N = 2 * n
    return comb(N // 2, q // 2) / comb(N, q)      # C(N/2,q/2) * (n 2^q/C(N,q)) * 2^-q / n


def stats(kind, q, n):
    d = load(kind, q, n)
    if d is None or d["logZ"].shape[0] < 3:
        return None
    T, b = d["T"], d["betas"]
    lz = d["logZ"]; M = lz.shape[0]
    Elz = lz.mean(0) / n
    dElz = lz.std(0) / np.sqrt(M) / n
    lEz = lme(lz) / n
    # jackknife error of the sampled annealed estimate
    jk = np.array([lme(np.delete(lz, k, 0)) / n for k in range(M)])
    dlEz = np.sqrt((M - 1) * np.mean((jk - jk.mean(0)) ** 2, 0))
    v = bound_rate(kind, q, n)
    bnd = np.log(2) + b ** 2 * v / 2
    return dict(d=d, T=T, b=b, M=M, Elz=Elz, dElz=dElz, lEz=lEz, dlEz=dlEz, bnd=bnd, v=v,
                gap=lEz - Elz, cert=bnd - Elz, varhalf=lz.var(0) / (2 * n),
                e0=np.mean(d["E0"]) / n, de0=np.std(d["E0"]) / np.sqrt(M) / n)


def crossing(T, c):
    """highest T at which c(T) changes sign from + (low T) to - (high T); linear in log T; nan if none."""
    idx = np.where((c[:-1] > 0) & (c[1:] <= 0))[0]
    if not len(idx):
        return np.nan
    i = idx[-1]
    x0, x1 = np.log(T[i]), np.log(T[i + 1])
    return float(np.exp(x0 + (0 - c[i]) * (x1 - x0) / (c[i + 1] - c[i])))


def rstat(E, lo=None, hi=None):
    E = np.sort(np.asarray(E, float))
    D = len(E)
    seg = E[int(lo * D): int(hi * D)]
    s = np.diff(seg); s = s[s > 1e-9]
    r = np.minimum(s[1:], s[:-1]) / np.maximum(s[1:], s[:-1])
    return r


if __name__ == "__main__":
    S = {}
    for kind, q in MODELS:
        for n in SIZES:
            st = stats(kind, q, n)
            if st is not None:
                S[(kind, q, n)] = st
    lab = lambda k: ("SYK N=%d" % (2 * k[2])) if k[0] == "syk" else ("spin q=%d n=%d" % (k[1], k[2]))

    print("=== ground-state energy per qubit e0 = E E0/n  [eps]")
    for k, st in S.items():
        extra = ""
        if k[0] == "syk":
            JN = float(st["d"]["J_N"])
            extra = f"   E0/(N J_N) = {st['e0']/2/JN:.5f}  (large N: -0.04063)"
        E0 = np.asarray(st["d"]["E0"]); sk = np.mean((E0 - E0.mean()) ** 3) / E0.std() ** 3
        print(f"{lab(k):18s} samples={st['M']:4d}  e0 = {st['e0']:.4f} +- {st['de0']:.4f}   std(E0) = {E0.std():.3f}  skew = {sk:+.2f}{extra}")

    print("\n=== T_* = eps^2 v/(2|e0|) below which the exact bound forces f != f_ann (v = 3^-q spins, Fock rate for SYK)")
    for k, st in S.items():
        print(f"{lab(k):18s} v = {st['v']:.5f}   T_* = {st['v']/(2*abs(st['e0'])):.4f}")

    Tshow = [1.0, 0.3, 0.1, 0.05, 0.03, 0.02, 0.01]
    print("\n=== quenched vs annealed, per qubit: E logZ/n, sampled log(mean Z)/n - E logZ/n, Var(logZ)/2n, certified gap = bound - E logZ/n")
    for k, st in S.items():
        print(lab(k))
        for Tv in Tshow:
            i = np.argmin(abs(st["T"] - Tv))
            print(f"   T={st['T'][i]:.3f}  ElogZ/n={st['Elz'][i]:9.4f}+-{st['dElz'][i]:.4f}  gap={st['gap'][i]:.5f}+-{st['dlEz'][i]:.5f}"
                  f"  Var/2n={st['varhalf'][i]:.5f}  cert={st['cert'][i]:+.4f}")
    print("\n=== crossing temperature T_x where the exact annealed bound exceeds E log Z (certified f != f_ann below T_x)")
    for k, st in S.items():
        Tx = crossing(st["T"], st["cert"])
        print(f"{lab(k):18s} T_x = {Tx:.4f}   (T_* = {st['v']/(2*abs(st['e0'])):.4f})")

    print("\n=== Edwards-Anderson-type plateau q(t_w) (t_w = 30, 300) and infinite-time value, normalized")
    for k, st in S.items():
        d = st["d"]
        for key in [kk[4:] for kk in d if kk.startswith("chi_")]:
            qtw = d["qtw_" + key]; qinf = d["qinf_" + key]
            for Tv in (0.5, 0.2, 0.1, 0.05, 0.02):
                i = np.argmin(abs(st["T"] - Tv))
                M = qtw.shape[0]
                print(f"{lab(k):18s} {key:4s} T={st['T'][i]:.3f}  q(30)={qtw[:,0,i].mean():.4f}+-{qtw[:,0,i].std()/np.sqrt(M):.4f}"
                      f"  q(300)={qtw[:,1,i].mean():.4f}+-{qtw[:,1,i].std()/np.sqrt(M):.4f}  q(inf)={qinf[:,i].mean():.2e}")

    print("\n=== late-time autocorrelation C(t) (mean over samples) at T_sel")
    for k, st in S.items():
        d = st["d"]
        for key in [kk[2:] for kk in d if kk.startswith("C_")]:
            C = d["C_" + key].mean(0)
            ts = d["ts"]
            for it, Tv in enumerate(d["Tsel"]):
                sel = [np.argmin(abs(ts - x)) for x in (1, 10, 100, 1000)]
                late = C[it, (ts > 300)].mean()
                print(f"{lab(k):18s} {key:4s} T={Tv:.2f}  C(1,10,100,1000) = " + " ".join(f"{C[it,j]:.4f}" for j in sel) + f"   mean C(t>300) = {late:.4f}")

    print("\n=== replica stability parameters")
    for n in SIZES:
        st = S.get(("spin", 2, n))
        if st is None:
            continue
        chi = st["d"]["chi_sig"].mean(0)
        lam = 2 * n / (3 * (n - 1)) * chi ** 2
        T = st["T"]
        i = np.where(lam > 1)[0]
        Tx = crossing(T, lam - 1)
        print(f"spin q=2 n={n}: lambda_2 = (2n/3(n-1)) chi^2 crosses 1 at T = {Tx:.4f};  lambda_2 at T=1,0.5,0.3,0.1:",
              " ".join(f"{np.interp(np.log(x), np.log(T), lam):.3f}" for x in (1, 0.5, 0.3, 0.1)),
              "  chi*T at T=0.05:", f"{np.interp(np.log(0.05), np.log(T), chi*T):.3f}")
    for n in SIZES:
        st = S.get(("syk", 4, n))
        if st is None:
            continue
        N = 2 * n; JN = float(st["d"]["J_N"])
        chiO = st["d"]["chi_bil"].mean(0) / 4.0
        lam = JN ** 2 * chiO ** 2 / N
        chip = st["d"]["chi_psi"].mean(0) / 2.0
        print(f"SYK N={N}: max_T J_N^2 chi_O^2/N = {lam.max():.4f} (at T={st['T'][np.argmax(lam)]:.3f});"
              f"  J_N chi_O at T=0.01 = {JN*chiO[0]:.3f};  lambda at T=0.2,0.05,0.01: " + " ".join(f"{np.interp(np.log(x), np.log(st['T']), lam):.4f}" for x in (0.2, 0.05, 0.01)))
    if os.path.exists(f"{DATA}/data_c_glass_largeN.npz"):
        L = np.load(f"{DATA}/data_c_glass_largeN.npz")
        for n in SIZES:
            st = S.get(("syk", 4, n))
            if st is None:
                continue
            N = 2 * n; JN = float(st["d"]["J_N"])
            chiO = st["d"]["chi_bil"].mean(0) / 4.0
            print(f"  N={N}: ED J_N chi_O vs large-N J chi at the same beta J_N:")
            for bJ in (2, 4, 8, 16, 32):
                Tv = JN / bJ
                if Tv < st["T"].min() or Tv > st["T"].max():
                    continue
                ed = JN * np.interp(np.log(Tv), np.log(st["T"]), chiO)
                ln = np.interp(np.log(bJ), np.log(L["bJ"]), L["chi"])
                print(f"     beta J_N = {bJ:3d}:  ED {ed:.4f}   large N {ln:.4f}   ratio {ed/ln:.3f}")
            print(f"  N={N}: quenched log Z/N (ED) vs large-N log Z/N at the same beta J_N:")
            for bJ in (1, 2, 4, 8, 16, 32):
                Tv = JN / bJ
                if Tv > st["T"].max():
                    continue
                ed = np.interp(np.log(Tv), np.log(st["T"]), st["Elz"]) / 2   # per Majorana
                ln = np.interp(np.log(bJ), np.log(L["bJ"]), L["logZ"])
                print(f"     beta J_N = {bJ:3d}:  ED {ed:.4f}   large N {ln:.4f}   diff {ed-ln:+.4f}")

    print("\n=== level-spacing ratio <r> of spin models (GOE 0.5307, GUE 0.5996, Poisson 0.3863)")
    for (kind, q, n), st in S.items():
        if kind != "spin":
            continue
        Es = st["d"]["E"]
        rm = np.concatenate([rstat(E, 0.25, 0.75) for E in Es])
        rl = np.concatenate([rstat(E, 0.0, 0.04) for E in Es])
        print(f"spin q={q} n={n}: <r> middle half = {rm.mean():.4f}+-{rm.std()/np.sqrt(len(rm)):.4f}   lowest 4% = {rl.mean():.4f}+-{rl.std()/np.sqrt(len(rl)):.4f}")
