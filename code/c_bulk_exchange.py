"""Partial-fraction (exchange) form of the SYK ladder sum:
k_c(h)/(1-k_c(h)) = sum_{n>=0} R_n/(C - m_n^2),  C = h(h-1), m_n^2 = h_n(h_n-1), R_n = (2h_n-1)/(-k_c'(h_n)),
and the factorization c_n^2 = R_n v(h_n). Writes figures/data_c_bulk_exchange.npz."""
import numpy as np
import mpmath as mp
import c_bulk_lib as L

mp.mp.dps = 20

if __name__ == "__main__":
    q = 4; nmax = 2000
    hs = [mp.mpf(2)]
    for n in range(1, nmax):
        hs.append(L.hn(n, q))
    R = [(2 * h - 1) / (-mp.diff(lambda x: L.kc(x, q), h)) for h in hs]
    m2 = [h * (h - 1) for h in hs]
    print("R_n:", [mp.nstr(r, 6) for r in R[:8]], "R_100", mp.nstr(R[100], 6), "R_1999", mp.nstr(R[-1], 6))
    a0 = L.alpha0(q)
    for n in range(1, 6):
        v = -a0 * mp.gamma(hs[n]) ** 2 / (2 * mp.pi * mp.tan(mp.pi * hs[n] / 2) * mp.gamma(2 * hs[n]))
        print(f"n={n} h={mp.nstr(hs[n],8)} m2={mp.nstr(m2[n],7)} R={mp.nstr(R[n],6)} v={mp.nstr(v,6)} R*v={mp.nstr(R[n]*v,6)} c_n^2={mp.nstr(L.cn2(hs[n],q),6)}")

    def rhs(h, N):
        C = h * (h - 1)
        return sum(R[n] / (C - m2[n]) for n in range(N))
    tests = [mp.mpf(0), mp.mpf("0.3"), mp.mpf("1.2"), mp.mpf("2.9"), mp.mpf("0.5") + 2j, mp.mpf("0.5") + 10j]
    for h in tests:
        lhs = L.kc(h, q) / (1 - L.kc(h, q))
        r1, r2 = rhs(h, nmax // 2), rhs(h, nmax)
        rich = 2 * r2 - r1          # tail ~ 1/N
        print("h=", mp.nstr(h, 4), "lhs", mp.nstr(mp.re(lhs), 10), "sum N=1000", mp.nstr(mp.re(r1), 10), "N=2000", mp.nstr(mp.re(r2), 10),
              "Richardson", mp.nstr(mp.re(rich), 10), "diff", mp.nstr(abs(rich - lhs), 3))
    # free part: k_c(C) itself is a sum over GFF double traces h = 2n+3/2 with residue 6/pi (q=4)
    print("R_0 =", mp.nstr(R[0], 10), "analytic 3/(pi+2/3) =", mp.nstr(3 / (mp.pi + mp.mpf(2) / 3), 10),
          "; R_1999 =", mp.nstr(R[-1], 8), "-> 6/pi =", mp.nstr(6 / mp.pi, 8))
    mdt = [(2 * n + mp.mpf(3) / 2) * (2 * n + mp.mpf(1) / 2) for n in range(200000)]
    for h in [mp.mpf(0), mp.mpf("0.3"), mp.mpf("0.5") + 2j]:
        C = h * (h - 1)
        s1 = 6 / mp.pi * mp.fsum(1 / (C - m) for m in mdt[:100000]); s2 = 6 / mp.pi * mp.fsum(1 / (C - m) for m in mdt)
        print("k_c check h=", mp.nstr(h, 3), "k_c", mp.nstr(mp.re(L.kc(h, q)), 10), "6/pi sum (Richardson)", mp.nstr(mp.re(2 * s2 - s1), 10))
    # curves for the figure: principal series s in [0,6] and real h in [-1.5, 6.5]
    s = np.linspace(0, 6, 61)
    lp = [float(mp.re(L.kc(0.5 + 1j * x, q) / (1 - L.kc(0.5 + 1j * x, q)))) for x in s]
    rp = [float(mp.re(2 * rhs(0.5 + 1j * x, nmax) - rhs(0.5 + 1j * x, nmax // 2))) for x in s]
    r40 = [float(mp.re(rhs(0.5 + 1j * x, 4))) for x in s]
    np.savez("../figures/data_c_bulk_exchange.npz", R=np.array([float(r) for r in R]), h=np.array([float(h) for h in hs]),
             s=s, lhs=np.array(lp), rhs=np.array(rp), rhs4=np.array(r40))
