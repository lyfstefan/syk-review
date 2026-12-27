"""Real-time OTOC of double-scaled SYK from chords (dssyk_otoc.py) for several lambda and beta calJ.
F(t) = Tr[y O1(t) y O2 y O1(t) y O2]/(G(beta/2)^2 Z), y = e^{-beta H/4}; saves ../figures/data_dssyk_otoc.npz."""
import parallel_utils as pu
import numpy as np
NMAX = {0.4: 45, 0.2: 85, 0.1: 160}
TS = np.arange(0, 10.01, 0.25)
def task(args):
    from dssyk_otoc import Chords
    lam, bJ = args; out = {}
    for nm in (int(0.8 * NMAX[lam]), NMAX[lam]):
        c = Chords(lam, 0.25, nm); Z = c.Z(bJ); g = c.two_point(bJ, bJ / 2).real
        F = np.array([(c.crossed(bJ / 4 + 1j * t, bJ / 4 - 1j * t, bJ / 4 + 1j * t, bJ / 4 - 1j * t) / Z / g**2).real for t in TS])
        out[nm] = F
    return lam, bJ, out
if __name__ == "__main__":
    tasks = [(lam, bJ) for lam in (0.1, 0.2, 0.4) for bJ in (2.0, 6.0, 15.0)]
    res = pu.pmap(task, tasks, workers=len(tasks))
    sv = {"t": TS}
    for lam, bJ, o in res:
        (n1, F1), (n2, F2) = sorted(o.items())
        sv[f"F_{lam}_{bJ}"] = F2; sv[f"Fc_{lam}_{bJ}"] = F1
        print(lam, bJ, "max |dF| between nmax", n1, n2, ":", np.abs(F2 - F1).max(), flush=True)
    np.savez("../figures/data_dssyk_otoc.npz", **sv)
