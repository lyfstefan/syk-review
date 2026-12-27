"""c_gamma_edge.py -- discrete eigenvalues of the linearized gap equation above N_cr at T -> 0 (units g = 1).
For K = (g/2 pi T)^gamma -> infinity the m = 0 component decouples (N_0 = K + c1).  The remaining eigenvalues N_k,
k >= 1, either accumulate at N_cr from below (continuum, infinite-order law) or converge to discrete values above
N_cr (states localized at the lowest Matsubara frequencies).  This script lists N_1..N_3 at T = 1e-20 and 1e-30 for
several gamma, with a grid-resolution check and an independent uniform-grid check.
Writes ../figures/data_c_gamma_edge.npz."""
import numpy as np
import c_gamma_lib as L

if __name__ == "__main__":
    gl = [1 / 3, 0.5, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    rows = []
    for gam in gl:
        S = L.GammaLin(gam, Tmin=1e-30, n0=64, r=1.05, wmax=1e6 if gam > 0.6 else None)
        e20 = S.eigs_split(1e-20, nev=4)[1]
        e30 = S.eigs_split(1e-30, nev=4)[1]
        rows.append([gam, L.Ncr(gam), *e20, *e30])
        print("gamma=%.4f Ncr=%.5f | T=1e-20: %.5f %.5f %.5f | T=1e-30: %.5f %.5f %.5f" % tuple(rows[-1]))
    # checks at gamma = 0.9
    gam = 0.9
    S2 = L.GammaLin(gam, Tmin=1e-20, n0=128, r=1.025, wmax=1e6)
    print("gamma=0.9, r=1.025, n0=128 (n=%d), T=1e-20: N_1..3 =" % S2.n, S2.eigs_split(1e-20, nev=4)[1])
    for M in (500, 2000):
        kern = L.PowerKernel(gam); grid = L.make_grid(M, 1.05, M); mats = L.build(kern, grid)
        K = (1 / (2 * np.pi * 1e-20)) ** gam
        print("gamma=0.9, uniform grid M=%d (truncated far below w ~ g), T=1e-20: N_1..3 =" % M, L.lin_eigs_deflated(K, grid, mats, nev=4)[1])
    np.savez("../figures/data_c_gamma_edge.npz", rows=np.array(rows))
