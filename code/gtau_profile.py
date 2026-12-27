"""Full tau dependence of the finite-N propagator versus large N dressed by the exact Schwarzian (no free parameters)."""
import numpy as np
from math import comb
from ed_syk import SYKED
from sd_solver import SYKSolver, conformal_G
from schwarzian_corr import G_beta

if __name__ == "__main__":
    N, R = 24, 6; aS = 0.00709; cJ = 1 / np.sqrt(2); C = N * aS / cJ; f = comb(N, 4) * 24 / N**4
    out = {}
    rng = np.random.default_rng(12); ed = SYKED(N, 4)
    data = []
    for r in range(R):
        Js = rng.normal(scale=np.sqrt(ed.var), size=len(ed.terms))
        E, V = [], []
        for s in (0, 1):
            e, v = np.linalg.eigh(ed.hamiltonian_block(Js, s)); E.append(e); V.append(v)
        idx0, idx1 = ed.sectors
        P = np.zeros((len(idx1), len(idx0))); P[ed.pos[idx0 ^ 1], np.arange(len(idx0))] = 1 / np.sqrt(2)
        data.append((E, np.abs(V[1].conj().T @ P @ V[0]) ** 2))
    for beta in [10.0, 40.0]:
        x = np.linspace(0.05, 0.5, 10); taus = x * beta
        Ged = np.zeros(len(taus))
        for E, A2 in data:
            e0 = min(E[0].min(), E[1].min())
            for k, t in enumerate(taus):
                # <psi(tau) psi> = (1/Z) sum e^{-(beta - tau) E_m} e^{-tau E_n} |psi_mn|^2, both sector orderings
                a0 = np.exp(-(beta - t) * (E[0] - e0)); b1 = np.exp(-t * (E[1] - e0))
                a1 = np.exp(-(beta - t) * (E[1] - e0)); b0 = np.exp(-t * (E[0] - e0))
                Z = np.exp(-beta * (E[0] - e0)).sum() + np.exp(-beta * (E[1] - e0)).sum()
                Ged[k] += ((a0[None, :] * A2 * b1[:, None]).sum() + (a1[:, None] * A2 * b0[None, :]).sum()) / Z
        Ged /= R
        s = SYKSolver(beta, M=2**15); s.solve(); Ginf = -np.interp(taus, s.tau, s.Gtau)
        Rs = G_beta(taus, beta, D=0.25, C=C, kmax=12.0, n=2400) / (2 * np.pi**2 * (np.pi / (beta * np.sin(np.pi * taus / beta))) ** 0.5)
        out[f"x{int(beta)}"] = x; out[f"ed{int(beta)}"] = Ged / (Ginf * f**-0.25); out[f"sch{int(beta)}"] = Rs
        print(beta, np.round(Ged / (Ginf * f**-0.25), 3), np.round(Rs, 3), flush=True)
    np.savez("../figures/data_gtau_profile.npz", **out)
