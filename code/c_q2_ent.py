"""q=2 chapter, part 5: eigenstate entanglement from the correlation matrix.

Eigenstate |s>, s_k = +-1 (occupied/empty normal modes):  <psi_i psi_j> = (delta_ij + i Gamma_ij)/2,
Gamma = -O [sum_k s_k i sigma_y] O^T (real antisymmetric).  For a set A of N_A Majoranas the block Gamma_A has
eigenvalues +- i nu_l and  S_A = sum_l h(nu_l),  h(nu) = -(1+nu)/2 log((1+nu)/2) - (1-nu)/2 log((1-nu)/2).

  (a) check against a brute-force reduced density matrix (N = 8, 12 Jordan-Wigner)
  (b) averages for N = 32, 128, 512: ground state and random eigenstates, versus
      S = (N_A/2) [log 2 - 1 - ((1-f)/f) log(1-f)]  (f = N_A/N <= 1/2)  and the exact finite-N formula of Bianchi, Hackl, Kieburg
  (c) density of the nu_l versus sqrt(nu_m^2 - nu^2)/(2 pi f (1 - nu^2)),  nu_m = 2 sqrt(f(1-f))
  (d) the integral that gives the closed formula
  (e) complex model (GUE hopping, half filling), V = 256
Writes ../figures/data_c_q2_ent.npz
"""
import numpy as np
from scipy.special import digamma
from scipy.integrate import quad
import c_q2_lib as L

rng = np.random.default_rng(8)


def hfun(nu):
    nu = np.clip(np.abs(nu), 0, 1)
    p = 0.5 * (1 + nu); q = 0.5 * (1 - nu)
    return -(p * np.log(p) + np.where(q > 1e-300, q * np.log(np.maximum(q, 1e-300)), 0.0))


def gamma_matrix(O, s):
    N = O.shape[0]
    x = O[:, 0::2]; y = O[:, 1::2]
    return -((x * s) @ y.T - (y * s) @ x.T)


def S_block(G, NA):
    nu = np.linalg.eigvalsh(1j * G[:NA, :NA])[NA // 2:]
    return hfun(nu).sum(), nu


def s_inf(f):
    f = np.minimum(f, 1 - f)
    return np.log(2) - 1 - (1 - f) / f * np.log1p(-f)


def bhk(n, nA):
    """Exact average over fermionic Gaussian states of n modes, subsystem of nA <= n/2 modes (formula of Bianchi, Hackl, Kieburg as we recall it; tested below)."""
    nA = min(nA, n - nA)
    return (n - 0.5) * digamma(2 * n) + (0.25 - nA) * digamma(n) + (0.5 + nA - n) * digamma(2 * n - 2 * nA) - 0.25 * digamma(n - nA) - nA


if __name__ == "__main__":
    out = {}
    # ---------------- (a) brute force
    for N in (8, 12):
        n = N // 2
        X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0 + 0j, -1]); I2 = np.eye(2)
        def kron(ops):
            m = np.array([[1.0 + 0j]])
            for o in ops: m = np.kron(m, o)
            return m
        psi = []
        for a in range(n):
            psi.append(kron([Z] * a + [X] + [I2] * (n - a - 1)) / np.sqrt(2)); psi.append(kron([Z] * a + [Y] + [I2] * (n - a - 1)) / np.sqrt(2))
        Jm = L.sample_J(N, rng)
        H = sum(1j * Jm[i, j] * psi[i] @ psi[j] for i in range(N) for j in range(i + 1, N))
        E, W = np.linalg.eigh(H)
        eps, O = L.modes(Jm)
        for lab, vec, s in (("ground state", W[:, 0], -np.ones(n)),):
            G = gamma_matrix(O, s)
            C = np.array([[vec.conj() @ psi[i] @ psi[j] @ vec for j in range(N)] for i in range(N)])
            errC = abs(C - 0.5 * (np.eye(N) + 1j * G)).max()
            for nA in range(1, n):
                M = vec.reshape(2 ** nA, 2 ** (n - nA)); p = np.linalg.svd(M, compute_uv=False) ** 2; p = p[p > 1e-14]
                Sbf = -(p * np.log(p)).sum()
                print(f"(a) N={N} {lab}, N_A={2*nA}: brute force {Sbf:.10f}   correlation matrix {S_block(G, 2*nA)[0]:.10f}   (|C - (1+iGamma)/2| = {errC:.1e})")

    # ---------------- (b) averages
    print("(b) average S_A;  columns: N, N_A, ground state, random eigenstate, large-N formula, BHK exact, Page (N_A/2) log2 - 2^(N_A-N/2-1)")
    tab = []
    for N, ns in ((32, 400), (128, 60), (512, 6)):
        NAs = np.arange(2, N // 2 + 1, 2) if N == 32 else np.arange(N // 16, N // 2 + 1, N // 16)
        Sg = np.zeros((ns, len(NAs))); Sr = np.zeros((ns, len(NAs)))
        for a in range(ns):
            eps, O = L.modes(L.sample_J(N, rng))
            Gg = gamma_matrix(O, -np.ones(N // 2)); Gr = gamma_matrix(O, rng.choice([-1.0, 1.0], N // 2))
            for b, NA in enumerate(NAs):
                Sg[a, b] = S_block(Gg, NA)[0]; Sr[a, b] = S_block(Gr, NA)[0]
        for b, NA in enumerate(NAs):
            f = NA / N
            row = (N, NA, Sg[:, b].mean(), Sg[:, b].std() / np.sqrt(ns), Sr[:, b].mean(), Sr[:, b].std() / np.sqrt(ns), NA / 2 * s_inf(f), bhk(N // 2, NA // 2),
                   NA / 2 * np.log(2) - 2.0 ** (NA - N / 2 - 1), Sr[:, b].std())
            tab.append(row)
            if N == 32 and NA % 8 and NA != 2: continue
            print(f"  {N:4d} {NA:4d}   {row[2]:9.4f} +- {row[3]:.4f}   {row[4]:9.4f} +- {row[5]:.4f}   {row[6]:9.4f}   {row[7]:9.4f}   {row[8]:9.4f}   (sd of one state {row[9]:.3f})")
    tab = np.array(tab); out.update(tab=tab)
    # N = 24 for the comparison with the q=4 table of the review
    N = 24; vals = {10: [], 12: []}
    for _ in range(3000):
        eps, O = L.modes(L.sample_J(N, rng)); G = gamma_matrix(O, rng.choice([-1.0, 1.0], N // 2))
        for NA in vals: vals[NA].append(S_block(G, NA)[0])
    for NA in vals:
        v = np.array(vals[NA])
        print(f"  N=24, N_A={NA}: q=2 eigenstates {v.mean():.4f} +- {v.std()/np.sqrt(len(v)):.4f}; BHK {bhk(12, NA//2):.4f}; large-N formula {NA/2*s_inf(NA/N):.4f}; maximal {NA/2*np.log(2):.4f}")

    # ---------------- (c) spectrum of Gamma_A
    N = 512; nus = {0.25: [], 0.5: []}
    for _ in range(40):
        eps, O = L.modes(L.sample_J(N, rng)); G = gamma_matrix(O, rng.choice([-1.0, 1.0], N // 2))
        for f in nus: nus[f].append(S_block(G, int(f * N))[1])
    for f in nus:
        nu = np.concatenate(nus[f]); num = 2 * np.sqrt(f * (1 - f))
        hh, ed = np.histogram(nu, bins=20, range=(0, 1), density=True); c = 0.5 * (ed[1:] + ed[:-1])
        dens = np.where(c < num, 2 * np.sqrt(np.clip(num ** 2 - c ** 2, 0, None)) / (2 * np.pi * f * (1 - c ** 2)), 0)
        msk = c < 0.9 * num
        print(f"(c) N=512, f={f}: largest nu = {nu.max():.4f} (nu_m = {num:.4f});  max |histogram - density| for nu < 0.9 nu_m: {abs(hh-dens)[msk].max():.3f} (density ~ {dens[0]:.2f})")
        out.update({f"nu_hist_{int(f*100)}": hh, "nu_c": c})

    # ---------------- (d) the integral
    for f in (0.1, 0.25, 0.4, 0.5):
        a2 = 4 * f * (1 - f)
        val = quad(lambda x: (np.sqrt(1 - a2 * x * x) - 1 + 2 * f * x * x) / (x * x * (1 + x)) if x > 1e-8 else (2 * f - a2 / 2), 0, 1)[0] / (2 * f)
        num = np.sqrt(a2)
        direct = quad(lambda v: np.sqrt(num ** 2 - v ** 2) / (2 * np.pi * f * (1 - v ** 2)) * hfun(v), -num, num)[0]
        print(f"(d) f={f}: Phi(1) = {val:.10f}, 1 + ((1-f)/f) log(1-f) = {1+(1-f)/f*np.log(1-f):.10f};  int rho h = {direct:.10f}, log2 - Phi(1) = {np.log(2)-val:.10f}")

    # ---------------- (e) complex fermions, GUE hopping, half filling
    V = 256; res = []
    for _ in range(40):
        A = (rng.normal(size=(V, V)) + 1j * rng.normal(size=(V, V))) / np.sqrt(2 * V); h = (A + A.conj().T) / np.sqrt(2)
        w, U = np.linalg.eigh(h); C = U[:, :V // 2] @ U[:, :V // 2].conj().T
        row = []
        for VA in (32, 64, 128):
            lam = np.clip(np.linalg.eigvalsh(C[:VA, :VA]), 1e-15, 1 - 1e-15)
            row.append(-(lam * np.log(lam) + (1 - lam) * np.log(1 - lam)).sum())
        res.append(row)
    res = np.array(res)
    for i, VA in enumerate((32, 64, 128)):
        print(f"(e) complex model V=256, ground state at half filling, V_A={VA}: S = {res[:, i].mean():.4f} +- {res[:, i].std()/np.sqrt(40):.4f};  V_A s(f) = {VA*s_inf(VA/V):.4f}")
    np.savez("../figures/data_c_q2_ent.npz", **out)
