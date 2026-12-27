"""Exact diagonalization of the SU(2) random t-J model on N sites (no double occupancy),

    H = -(1/sqrt N) sum_{i != j} t_ij P c^+_{i s} c_{j s} P + (1/sqrt N) sum_{i<j} J_ij S_i . S_j ,

t_ij = t_ji real Gaussian with variance t^2, J_ij real Gaussian with variance J^2 (t = J = 1).
Fixed number of holes N_h (doping p = N_h/N, N - N_h even) and S_z = 0.  For each disorder sample:
  * ground state |0> of the (N_h, S_z = 0) sector by full diagonalization of the sector,
  * local spin spectral weights w_n = (1/N) sum_i |<n|S^z_i|0>|^2 at energies E_n - E_0 (same sector), from which
    chi''_loc(omega), the imaginary-time correlator C(tau) = sum_n w_n exp(-(E_n - E_0) tau), and the weight below omega_c,
  * electron addition/removal weights |<m|c^+_{i up}|0>|^2, |<m|c_{i up}|0>|^2 in the sectors N_h -+ 1 (full diagonalization),
    measured from mu = [E_0(N_e + 1) - E_0(N_e - 1)]/2,
  * total spin of the ground state and the equal-time glass parameter q = sqrt(mean_{i != j} <S^z_i S^z_j>^2).
Exact checks printed: sum rules sum_n w_n = (1 - p)/4 and int A_c = (1 + p)/2, and <S_tot^2> = S(S+1).
Memory: the largest sector at N = 10 has 4200 states (dense real matrix 0.14 GB)."""
import parallel_utils as pu
import sys, time, itertools
import numpy as np

WS = np.linspace(0.0, 6.0, 301)            # bins for the spin spectrum (width 0.02)
WE = np.linspace(-6.0, 6.0, 241)           # bins for the electron spectrum (width 0.05)
TAUS = np.logspace(-1, 2, 61)
WC = (0.05, 0.1, 0.2)


def sector(N, Nh, nup):
    """Basis of the sector: arrays (up, dn) of bit masks, sorted by code = up + (dn << N)."""
    ups, dns = [], []
    full = (1 << N) - 1
    for holes in itertools.combinations(range(N), Nh):
        occ = [i for i in range(N) if i not in holes]
        for u in itertools.combinations(occ, nup):
            um = sum(1 << i for i in u)
            om = sum(1 << i for i in occ)
            ups.append(um); dns.append(om ^ um)
    up, dn = np.array(ups, dtype=np.int64), np.array(dns, dtype=np.int64)
    o = np.argsort(up + (dn << N))
    return up[o], dn[o]


def build_H(N, up, dn, tm, Jm):
    D = len(up); code = up + (dn << N); occ = up | dn
    pc = np.array([bin(x).count("1") for x in range(1 << N)], dtype=np.int64)
    H = np.zeros((D, D))
    idx = np.arange(D)
    sN = np.sqrt(N)
    for i in range(N):
        for j in range(N):
            if i == j: continue
            lo, hi = min(i, j), max(i, j)
            mb = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
            emp = ((occ >> i) & 1) == 0
            for s, o, sh in ((up, dn, 0), (dn, up, N)):
                sel = emp & (((s >> j) & 1) == 1)
                if not sel.any(): continue
                new = code[sel] ^ ((1 << (i + sh)) | (1 << (j + sh)))
                sg = 1 - 2 * (pc[occ[sel] & mb] & 1)
                H[np.searchsorted(code, new), idx[sel]] += -tm[i, j] / sN * sg
            if i < j:
                ui, uj, di, dj = (up >> i) & 1, (up >> j) & 1, (dn >> i) & 1, (dn >> j) & 1
                H[idx, idx] += Jm[i, j] / sN * 0.25 * ((ui - di) * (uj - dj))
                for sel in ((ui == 1) & (dj == 1), (di == 1) & (uj == 1)):
                    if not sel.any(): continue
                    new = code[sel] ^ ((1 << i) | (1 << j) | (1 << (i + N)) | (1 << (j + N)))
                    H[np.searchsorted(code, new), idx[sel]] += Jm[i, j] / sN * 0.5
    return H


def add_remove(N, up, dn, v, upT, dnT, add):
    """Matrix Phi[:, i] = c^+_{i up}|v> (add) or c_{i up}|v> expressed in the target sector basis."""
    pc = np.array([bin(x).count("1") for x in range(1 << N)], dtype=np.int64)
    code, codeT, occ = up + (dn << N), upT + (dnT << N), up | dn
    Phi = np.zeros((len(upT), N))
    for i in range(N):
        sel = (((occ >> i) & 1) == 0) if add else (((up >> i) & 1) == 1)
        if not sel.any(): continue
        sg = 1 - 2 * (pc[occ[sel] & ((1 << i) - 1)] & 1)
        np.add.at(Phi[:, i], np.searchsorted(codeT, code[sel] ^ (1 << i)), sg * v[sel])
    return Phi


def one_sample(task):
    N, seed, Nhs, do_el = task
    rng = np.random.default_rng(1000 * N + seed)
    tm = rng.normal(size=(N, N)); tm = np.triu(tm, 1); tm = tm + tm.T
    Jm = rng.normal(size=(N, N)); Jm = np.triu(Jm, 1); Jm = Jm + Jm.T
    cache = {}

    def eig(Nh, nup):
        if (Nh, nup) not in cache:
            up, dn = sector(N, Nh, nup)
            E, V = np.linalg.eigh(build_H(N, up, dn, tm, Jm))
            cache[(Nh, nup)] = (up, dn, E, V)
        return cache[(Nh, nup)]

    out = {}
    for Nh in Nhs:
        Ne = N - Nh; nup = Ne // 2
        up, dn, E, V = eig(Nh, nup)
        v0, E0 = V[:, 0], E[0]
        sz = np.array([0.5 * (((up >> i) & 1) - ((dn >> i) & 1)) for i in range(N)], dtype=float)   # (N, D)
        me = V.T @ (sz * v0).T                       # (D, N): <n|S^z_i|0>
        w = (me**2).sum(1) / N
        dE = E - E0
        hs = np.histogram(dE, bins=WS, weights=w)[0]
        Ct = (w[None, :] * np.exp(-np.outer(TAUS, dE))).sum(1)
        Wc = [w[dE < wc].sum() for wc in WC]
        zz = (sz * v0) @ (sz * v0).T if False else np.einsum("id,jd,d->ij", sz, sz, v0**2)
        off = zz[~np.eye(N, dtype=bool)]
        q = np.sqrt(np.mean(off**2))
        # total spin from S_tot^2 = (N_e 3/4) + 2 sum_{i<j} S_i.S_j, built as an exchange Hamiltonian with J_ij = 2 sqrt(N)
        S2 = (build_H(N, up, dn, np.zeros((N, N)), 2 * np.sqrt(N) * np.ones((N, N))) @ v0) @ v0 + 0.75 * Ne
        he = np.zeros(len(WE) - 1); mu = np.nan; wadd = wrem = 0.0
        if do_el and 0 < Nh < N:
            upA, dnA, EA, VA = eig(Nh - 1, nup + 1)
            upR, dnR, ER, VR = eig(Nh + 1, nup - 1) if nup >= 1 else (None, None, None, None)
            mu = 0.5 * ((EA[0] - E0) - (ER[0] - E0)) if ER is not None else np.nan
            a = ((VA.T @ add_remove(N, up, dn, v0, upA, dnA, True))**2).sum(1) / N
            r = ((VR.T @ add_remove(N, up, dn, v0, upR, dnR, False))**2).sum(1) / N
            wadd, wrem = a.sum(), r.sum()
            he = np.histogram(EA - E0 - mu, bins=WE, weights=a)[0] + np.histogram(-(ER - E0) - mu, bins=WE, weights=r)[0]
        out[Nh] = dict(hs=hs, Ct=Ct, Wc=np.array(Wc), wsum=w.sum(), q=q, S2=S2, he=he, mu=mu, wadd=wadd, wrem=wrem,
                       gap=dE[1], E0=E0)
    return out


if __name__ == "__main__":
    N = int(sys.argv[1]); ns = int(sys.argv[2])
    Nhs = [h for h in range(0, N - 1, 2)]
    t0 = time.time()
    res = pu.pmap(one_sample, [(N, s, Nhs, True) for s in range(ns)], workers=2)
    print(f"N={N}, {ns} samples, {time.time()-t0:.0f}s")
    data = {"N": N, "ns": ns, "Nhs": np.array(Nhs), "WS": WS, "WE": WE, "TAUS": TAUS, "WC": np.array(WC)}
    for Nh in Nhs:
        g = lambda key: np.array([r[Nh][key] for r in res])
        p = Nh / N
        S2 = g("S2"); Sg = 0.5 * (-1 + np.sqrt(1 + 4 * np.abs(S2)))
        Ct = g("Ct"); Wc = g("Wc")
        print(f" N_h={Nh} (p={p:.3f}): sum rule sum_n w_n = {g('wsum').mean():.6f} (exact {(1-p)/4:.6f});"
              f" ground-state spin S: mean {Sg.mean():.3f}, fraction S=0: {(Sg < 0.01).mean():.2f}, max deviation of S from integer {np.abs(Sg - np.round(Sg)).max():.1e}")
        if 0 < Nh:
            print(f"     electron sum rule: add {g('wadd').mean():.6f} (exact {p:.6f}), remove {g('wrem').mean():.6f} (exact {(1-p)/2:.6f})")
        print(f"     C(tau=10)/C(0) = {(Ct[:, 40] / g('wsum')).mean():.4f} +- {(Ct[:, 40] / g('wsum')).std() / np.sqrt(ns):.4f};"
              f"  weight fraction below omega_c=0.1: {(Wc[:, 1] / g('wsum')).mean():.4f};  q = {g('q').mean():.4f}; mean first gap {g('gap').mean():.4f}")
        for key in ("hs", "Ct", "Wc", "wsum", "q", "S2", "he", "mu", "gap"):
            data[f"{key}_{Nh}"] = g(key)
    np.savez(f"../figures/data_c_tj_ed_N{N}.npz", **data)
