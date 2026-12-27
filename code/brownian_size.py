"""Exact master equation for the operator-size distribution in Brownian SYK.

dp_P/dt = 4 sigma^2 sum_{A: |A cap P| odd} (p_{P xor A} - p_P), sigma^2 = (q-1)! J_B / N^{q-1}.
For the size n=|P|: rate n -> n + q - 2k equals 4 sigma^2 C(n,k) C(N-n,q-k) for each odd k.
Time in units of 1/J_B.
"""
import numpy as np
from math import comb, factorial
from scipy.integrate import solve_ivp
import scipy.sparse as sp


def generator(N, q):
    s2 = factorial(q - 1) / N ** (q - 1)
    rows, cols, vals = [], [], []
    out = np.zeros(N + 1)
    for n in range(N + 1):
        for k in range(1, q + 1, 2):
            if k > n or q - k > N - n: continue
            r = 4 * s2 * comb(n, k) * comb(N - n, q - k)
            m = n + q - 2 * k
            rows.append(m); cols.append(n); vals.append(r); out[n] += r
    W = sp.csr_matrix((vals, (rows, cols)), shape=(N + 1, N + 1)) - sp.diags(out)
    return W


def evolve(N, q, ts):
    W = generator(N, q)
    p0 = np.zeros(N + 1); p0[1] = 1.0
    sol = solve_ivp(lambda t, p: W @ p, (0, ts[-1]), p0, t_eval=ts, method="BDF", jac=W, rtol=1e-9, atol=1e-12)
    return sol.y


if __name__ == "__main__":
    q = 4; out = {}
    ts = np.linspace(0, 8, 801)
    for N in [100, 400, 1600]:
        P = evolve(N, q, ts); n = np.arange(N + 1)
        mean = (n[:, None] * P).sum(0)
        out[f"mean{N}"] = mean; out[f"P{N}"] = P[:, ::50]
        m = (mean > 3) & (mean < 0.05 * N + 3.5)
        early = np.polyfit(ts[m], np.log(mean[m] - 1 + 2 / (q - 2) * 0), 1)[0]
        print(N, "early growth rate", early, "final mean/N", mean[-1] / N, flush=True)
    out["t"] = ts
    np.savez("../figures/data_brownian.npz", **out)
