"""Three-point coefficients c_nmk of SYK bilinears (contact + planar) and the AdS2 cubic couplings lambda_nmk.
Writes figures/data_c_bulk_threept.npz and prints the tables used in chapter c_bulk."""
import itertools
import numpy as np
import mpmath as mp
import c_bulk_lib as L
from c_bulk_gff import corr, dcoef

mp.mp.dps = 30


def gff_data(D, Js):
    """direct Wick contraction: OPE coefficients and 3-pt coefficients of GFF double traces (sign: c_J>0)."""
    norm, cJ = {}, {}
    for J in Js:
        h = 2 * D + J
        n1 = corr([("op", 0, J), ("op", 1, J)], D); norm[J] = n1
        t1, t2, t3 = mp.mpf("0.3"), mp.mpf("-0.2"), mp.mpf("2.1")
        v = corr([("pair", t1, t2), ("op", t3, J)], D) / mp.sqrt(abs(n1))
        cJ[J] = v / (mp.sign(t1 - t2) * abs(t1 - t2) ** (h - 2 * D) / (abs(t1 - t3) ** h * abs(t2 - t3) ** h))
    def c3(trip):
        t = [mp.mpf(0), mp.mpf(1), mp.mpf("3.3")]
        hs = [2 * D + J for J in trip]
        v = corr([("op", t[i], trip[i]) for i in range(3)], D)
        for J in trip:
            v *= mp.sign(cJ[J]) / mp.sqrt(abs(norm[J]))
        h1, h2, h3 = hs
        return v * abs(t[0] - t[1]) ** (h1 + h2 - h3) * abs(t[1] - t[2]) ** (h2 + h3 - h1) * abs(t[0] - t[2]) ** (h1 + h3 - h2)
    return {J: abs(c) for J, c in cJ.items()}, c3


if __name__ == "__main__":
    q = 4; D = mp.mpf(1) / q
    nmax = 3
    h = {n: L.hn(n, q) for n in range(1, 9)}
    c = {n: mp.sqrt(L.cn2(h[n], q)) for n in h}
    Nn = {n: L.Nnorm(h[n]) for n in h}
    print("q=4 operator data")
    for n in range(1, 6):
        print(f"  n={n} h={mp.nstr(h[n], 8)} c_n={mp.nstr(c[n], 6)} m^2={mp.nstr(h[n]*(h[n]-1), 6)} N_n={mp.nstr(Nn[n], 6)} xi={mp.nstr(L.xi(h[n], D), 6)}")
    cg, c3g = gff_data(D, [2 * n + 1 for n in range(1, nmax + 1)])
    rows = []
    print("\n n m k |  contact   planar    total   | GFF c(J) | a_nmk    lambda")
    for (n, m, k) in itertools.combinations_with_replacement(range(1, nmax + 1), 3):
        tot, con, pla = L.c3((h[n], h[m], h[k]), (c[n], c[m], c[k]), q)
        a = L.a_witten(h[n], h[m], h[k])
        lam = -tot * Nn[n] * Nn[m] * Nn[k] / a
        g = c3g((2 * n + 1, 2 * m + 1, 2 * k + 1))
        lam1 = -con * Nn[n] * Nn[m] * Nn[k] / a
        rows.append([n, m, k, float(con), float(pla), float(tot), float(g), float(a), float(lam), float(lam1)])
        print("    lambda^(1) =", mp.nstr(lam1, 5))
        print(f" {n} {m} {k} | {mp.nstr(con, 5):>9} {mp.nstr(pla, 5):>9} {mp.nstr(tot, 5):>9} | {mp.nstr(g, 5):>8} | {mp.nstr(a, 5):>8} {mp.nstr(lam, 5):>9}")
    # diagonal couplings at larger n, and (1,1,k)
    diag = []
    cgd, c3gd = gff_data(D, [2 * n + 1 for n in range(1, 6)])
    for n in range(1, 9):
        tot, con, pla = L.c3((h[n], h[n], h[n]), (c[n], c[n], c[n]), q)
        a = L.a_witten(h[n], h[n], h[n])
        g = c3gd((2 * n + 1,) * 3) if n <= 5 else mp.nan
        diag.append([n, float(con), float(pla), float(tot), float(-tot * Nn[n] ** 3 / a), float(c[n]),
                     float(-con * Nn[n] ** 3 / a), float(-pla * Nn[n] ** 3 / a), float(g)])
        print("diag", n, mp.nstr(con, 5), mp.nstr(pla, 5), mp.nstr(tot, 5), "lambda", mp.nstr(-tot * Nn[n] ** 3 / a, 5),
              "lam1", mp.nstr(-con * Nn[n] ** 3 / a, 5), "GFF", mp.nstr(g, 6), "planar/GFF", mp.nstr(pla / g, 5))
    ones = []
    for k in range(1, 9):
        tot, con, pla = L.c3((h[1], h[1], h[k]), (c[1], c[1], c[k]), q)
        a = L.a_witten(h[1], h[1], h[k])
        ones.append([k, float(con), float(pla), float(tot), float(-tot * Nn[1] ** 2 * Nn[k] / a)])
        print("11k", k, mp.nstr(con, 5), mp.nstr(pla, 5), mp.nstr(tot, 5), "lambda", mp.nstr(-tot * Nn[1] ** 2 * Nn[k] / a, 5))
    np.savez("../figures/data_c_bulk_threept.npz", rows=np.array(rows), diag=np.array(diag), ones=np.array(ones),
             h=np.array([float(h[n]) for n in range(1, 9)]))
