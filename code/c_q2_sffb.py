"""q=2 chapter, part 3b: spectral form factor at finite temperature, beta J = 2.

  log[<|Z(beta+it)|^2>/<Z(2 beta)>] from the exact determinant (N = 200, 400) versus the asymptotic formula
      N int_0^{2J} A [log(1 + lam cos(t eps)) - log r_+ + tau <log D_M(lam)>] d eps,   lam = 1/cosh(beta eps),
  and the local slope of the ramp versus the N -> infinity rate -(1/2 pi) int_0^{2J} log(1 - exp(-2 beta eps)) d eps ~ pi/(24 beta).
Check: truncation of the oscillator basis (nbig = 16N versus 24N).  Writes ../figures/data_c_q2_sffb.npz
"""
import numpy as np
import c_q2_lib as L
from c_q2_sff import mean_part, conn

if __name__ == "__main__":
    beta = 2.0; out = {}
    e = np.linspace(1e-9, 2, 400001)
    rate = -np.trapz(np.log1p(-np.exp(-2 * beta * e)), e) / (2 * np.pi)
    print(f"N=infinity ramp rate at beta J = 2: {rate:.5f} J;  pi/(24 beta) = {np.pi/(24*beta):.5f}")
    for N in (200, 400):
        S = L.SFFDet(N, nbig=16 * N)
        if N == 200:
            S2 = L.SFFDet(N, nbig=24 * N)
            print(f"truncation check N=200: {max(abs(S.log_sff(tt, beta)[1]-S2.log_sff(tt, beta)[1]) for tt in (5.0, 100.0, 400.0)):.2e}"); del S2
        logZ2b = S.logavg(2 * np.cosh(beta * S.eps))[1]
        th = (np.arange(200000) + 0.5) * (np.pi / 2) / 200000
        lz_inf = N * np.sum(2 * np.cos(th) * (np.pi / 2) / 200000 * np.sqrt(4 - 4 * np.sin(th) ** 2) / (2 * np.pi) * np.log(2 * np.cosh(2 * beta * np.sin(th))))
        print(f"N={N}: log<Z(2 beta)> exact {logZ2b:.4f}; large-N value {lz_inf:.4f}")
        t = np.linspace(1.0, 2.4 * N, 120) if N == 200 else np.array([10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 160.0, 320.0, 600.0])
        ex = np.array([S.log_sff(tt, beta)[1] for tt in t]) - logZ2b
        pr = mean_part(t, N, beta) + conn(t, N, beta)
        out.update({f"t{N}": t, f"ex{N}": ex, f"pr{N}": pr})
        tl = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0, 400.0, 440.0) if N == 200 else t
        print("     Jt     exact      formula")
        for tt in tl:
            i = np.argmin(abs(t - tt)); print(f"   {t[i]:6.1f}  {ex[i]:9.4f}  {pr[i]:9.4f}")
        if N == 400:
            mp = mean_part(t, N, beta)
            for a, b in ((1, 3), (3, 5)):
                print(f"   local slope between Jt={t[a]:.0f} and {t[b]:.0f}: exact {(ex[b]-ex[a])/(t[b]-t[a]):.4f}, formula {(pr[b]-pr[a])/(t[b]-t[a]):.4f}; "
                      f"after subtracting the mean-density part: exact {(ex[b]-mp[b]-ex[a]+mp[a])/(t[b]-t[a]):.4f}, formula {(pr[b]-mp[b]-pr[a]+mp[a])/(t[b]-t[a]):.4f}; N=infinity rate {rate:.4f}")
        del S
    print("slope of the connected part N int A [tau <log D_M> - log r_+] between Jt = 40 and 80 (approach to the N = infinity rate):")
    for N in (400, 4000, 40000, 400000):
        v = conn(np.array([40.0, 80.0]), N, beta, ng=200000)
        print(f"   N={N:7d}: {(v[1]-v[0])/40:.4f}")
    np.savez("../figures/data_c_q2_sffb.npz", **out)
