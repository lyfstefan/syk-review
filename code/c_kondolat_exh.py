"""J = 0 limit (standard large-M Kondo lattice): coherence scale versus the single-ion Kondo temperature (chapter c_kondolat).

For each (J_K, n_c): T_K^0 from the free-spin instability J_K chi_K(T) = 1; the lattice saddle at T = T_K^0/100 and T_K^0/200
(Matsubara, no T=0 assumption) gives lambda = T*.  Compared with the closed form derived in the text,
    T*/T_K^0 = sqrt(A/B) (pi / 2 e^gamma) exp[(R_L - R_I)/rho(mu)],  A = D+mu, B = D-mu,
    R_L = int_{-D}^{eps_L} (rho-rho_mu)/|e-mu|,  R_I = (1/2) int_{-D}^{D} (rho-rho_mu)/|e-mu|,  N(eps_L) = n_c + n_f.
Also checks the Luttinger count N(mu + v/lambda) = n_c + n_f.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from c_kondolat_lib import make, rho0, Nint, eF_of_n, D


def chi_free(T, nc):
    m = brentq(lambda mm: quad(lambda e: rho0(e) / (1 + np.exp(np.clip((e - mm) / T, -700, 700))), -D, D,
                               limit=400, points=[mm])[0] - nc, -3 * D, 3 * D)
    f = lambda e: rho0(e) * (np.tanh((e - m) / (2 * T)) / (2 * (e - m)) if abs(e - m) > 1e-14 else 1 / (4 * T))
    return quad(f, -D, D, limit=400, points=[m])[0]


if __name__ == "__main__":
    gE = np.euler_gamma
    rows = []
    for JK in (0.3, 0.35):
        for nc in (0.1, 0.2, 0.3, 0.35, 0.4):
            TK0 = brentq(lambda T: JK * chi_free(T, nc) - 1, 1e-6, 0.2)
            mu0 = eF_of_n(nc)
            r = rho0(mu0)
            eL = eF_of_n(nc + 0.5)
            RL = quad(lambda e: (rho0(e) - r) / abs(e - mu0), -D, eL, limit=400, points=[mu0])[0]
            RI = 0.5 * quad(lambda e: (rho0(e) - r) / abs(e - mu0), -D, D, limit=400, points=[mu0])[0]
            pred = np.sqrt((D + mu0) / (D - mu0)) * np.pi / (2 * np.exp(gE)) * np.exp((RL - RI) / r)
            res = []
            for fac in (100, 200):
                L = make(TK0 / fac, 0.0, JK, nc)
                L.x = np.array([1e-3, 1e-3, mu0])
                L.solve()
                v, lam, mu = L.x
                res.append((lam / TK0, Nint(mu + v / lam), v, mu))
            rows.append((JK, nc, TK0, pred, res[0][0], res[1][0], res[1][1], res[1][2], res[1][3]))
            print(f"J_K={JK:.2f} n_c={nc:.2f} T_K0={TK0:.3e}  T*/T_K0: T=TK0/100 {res[0][0]:.4f}, TK0/200 {res[1][0]:.4f}, "
                  f"formula {pred:.4f};  Luttinger volume {res[1][1]:.5f} (n_c+n_f={nc+0.5:.2f}); v={res[1][2]:.3e} mu={res[1][3]:.4f} mu0={mu0:.4f}",
                  flush=True)
    np.savez("../figures/data_c_kondolat_exh.npz", rows=np.array(rows))
