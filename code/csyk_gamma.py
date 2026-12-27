"""Specific-heat coefficient of complex SYK (q=4, J=1) as a function of charge: E_int(Q,T) at fixed Q from the Schwinger-Dyson solution,
fit E_int = E0 + gamma T^2/2 + c T^3 at low T. E_int/N = -(J^2/2) int_0^beta [G(tau) G(beta-tau)]^2 d tau (Section on E0(Q)).
At fixed Q, d<H_int>/dT = T dS/dT, so gamma is the coefficient of the linear-in-T entropy. Saves ../figures/data_csyk_gamma.npz."""
import parallel_utils as pu
import numpy as np

def task(args):
    from csyk_solver import CSYK
    from scipy.optimize import brentq
    Q, beta = args; Es = []
    for M in (2**16, 2**17):                       # the fixed-charge energy has an O(dtau) error: Richardson-extrapolate in M
        def sol(mu):
            s = CSYK(beta, M=M); s.solve_c(mu, tol=1e-12); return s
        q0 = sol(0.0).charge()
        mu = 0.0 if Q == 0 else brentq(lambda m: sol(m).charge() - q0 - Q, 0.0, 0.3, xtol=1e-12)
        G = sol(mu).Gt; Es.append(-0.5 * np.sum((G * G[::-1])**2) * beta / M)
    return Q, beta, mu, 2 * Es[1] - Es[0]

if __name__ == "__main__":
    Qs = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]; betas = [20.0, 25.0, 33.0, 40.0, 50.0, 66.0, 80.0, 100.0]
    res = np.array(pu.pmap(task, [(Q, b) for Q in Qs for b in betas], workers=12))
    np.savez("../figures/data_csyk_gamma.npz", res=res)
    for Q in Qs:
        r = res[res[:, 0] == Q]; T = 1 / r[:, 1]; E = r[:, 3]
        p = np.polyfit(T, E, 3)          # E0 + a T + (gamma/2) T^2 + c T^3 ; a should vanish
        A = np.vstack([np.ones_like(T), T**2, T**3]).T; c = np.linalg.lstsq(A, E, rcond=None)[0]
        print("Q=%.2f  free fit: E0=%.7f a=%.5f gamma=%.4f | no linear term: E0=%.7f gamma=%.4f" % (Q, p[3], p[2], 2 * p[1], c[0], 2 * c[1]), flush=True)
