"""Production runs for the Lindbladian SYK chapter.
(1) Autocorrelation C(t) = 2<psi_1(t) psi_1> from operator-space evolution, N = 12, 14, 16, several mu; couplings rescaled
    so that sum_{I contains 1} E J_I^2 = 1 exactly (the large-N normalization, removing the trivial 1/N effect).
(2) Large-N prediction: C'(t) = -mu C(t) - (1/4) int_0^t C(t-s)^3 C(s) ds  (damped Volterra equation).
(3) Spectrum of L for N = 8, 10, 12 (dense), its gap and the slowest modes."""
import parallel_utils as pu
import itertools, sys, time
import numpy as np

MUS = [0.0, 0.1, 0.25, 0.5, 1.0]

def couplings_exact(N, rng):
    var = 1.0 / (len(list(itertools.combinations(range(N - 1), 3))))
    return {I: rng.normal(scale=np.sqrt(var)) for I in itertools.combinations(range(N), 4)}

def task_C(args):
    from lindblad_syk import liouvillian
    from scipy.sparse.linalg import expm_multiply
    N, seed, tmax, nt = args
    rng = np.random.default_rng(seed); J4 = couplings_exact(N, rng); out = []
    for mu in MUS:
        L, st, idx = liouvillian(N, J4, mu)
        v = np.zeros(len(st), complex); v[idx[1]] = 1.0
        C = expm_multiply(L, v, start=0, stop=tmax, num=nt)[:, idx[1]].real
        out.append(C)
    return N, np.array(out)

def task_spec(args):
    from lindblad_syk import liouvillian
    N, seed, mu = args
    rng = np.random.default_rng(seed); J4 = couplings_exact(N, rng); res = {}
    for par in (0, 1):
        L, st, idx = liouvillian(N, J4, mu, parity=par)
        res[par] = np.linalg.eigvals(L.toarray())
    return N, mu, res

def volterra(mu, tmax, nt):
    t = np.linspace(0, tmax, nt); h = t[1] - t[0]; C = np.zeros(nt); C[0] = 1.0
    for n in range(1, nt):
        # predictor-corrector on C' = -mu C - 1/4 int_0^t C(t-s)^3 C(s) ds (trapezoid)
        def rhs(m, Cm):
            if m == 0: return -mu * Cm
            w = np.ones(m + 1); w[0] = w[-1] = 0.5
            Cl = C[:m + 1].copy(); Cl[m] = Cm
            I = h * np.sum(w * Cl[m::-1] ** 3 * Cl)
            return -mu * Cm - 0.25 * I
        f0 = rhs(n - 1, C[n - 1]); Cp = C[n - 1] + h * f0
        for _ in range(3):
            Cp = C[n - 1] + 0.5 * h * (f0 + rhs(n, Cp))
        C[n] = Cp
    return t, C

if __name__ == "__main__":
    tmax, nt = 12.0, 241
    ss = np.random.SeedSequence(23)
    tasksC = [(N, int(s.generate_state(1)[0]), tmax, nt) for N, R in ((12, 16), (14, 8), (16, 4)) for s in ss.spawn(R)]
    tasksS = [(N, int(s.generate_state(1)[0]), mu) for N, R in ((8, 8), (10, 4), (12, 1)) for s in ss.spawn(R) for mu in (0.05, 0.1, 0.25, 0.5, 1.0)]
    t0 = time.time()
    resC = pu.pmap(task_C, sorted(tasksC, key=lambda x: -x[0]))
    print("C(t) done", time.time() - t0, flush=True)
    resS = pu.pmap(task_spec, sorted(tasksS, key=lambda x: -x[0]))
    print("spectra done", time.time() - t0, flush=True)
    out = {}
    for N in (12, 14, 16):
        out[f"C{N}"] = np.mean([r[1] for r in resC if r[0] == N], axis=0)
    for mu in MUS:
        t, Cv = volterra(mu, tmax, nt); out[f"V{mu}"] = Cv
    out["t"] = np.linspace(0, tmax, nt)
    for N, mu, res in resS:
        for par in (0, 1):
            key = f"S{N}_{mu}_{par}"
            out[key] = np.concatenate([out[key], res[par]]) if key in out else res[par]
    np.savez_compressed("../figures/data_lindblad.npz", **out)
    print("saved")
