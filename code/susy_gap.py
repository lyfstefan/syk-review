"""BPS gap of N=2 SYK (hat q = 3) versus n, built sector by sector (susy_n2_sector.py).
For each realization: number of BPS states, and the smallest positive energy in the sector with the most BPS states.
Memory: the largest dense sector (n=16, F=8) is 12870^2 complex = 2.6 GB, so n=16 runs with 3 workers.
Saves ../figures/data_susy_gap.npz."""
import parallel_utils as pu
import numpy as np
SIZES = {6: 40, 7: 40, 8: 40, 9: 40, 10: 32, 11: 32, 12: 24, 13: 24, 14: 16, 15: 12, 16: 6}
def task(args):
    from susy_n2_sector import n2_spectra
    n, seed = args; counts, gaps = n2_spectra(n, np.random.default_rng(seed))
    Fm = max(counts, key=counts.get)
    return n, sum(counts.values()), gaps[Fm], Fm
if __name__ == "__main__":
    ss = np.random.SeedSequence(31)
    tasks = [(n, int(s.generate_state(1)[0])) for n, R in SIZES.items() for s in ss.spawn(R)]
    res = []
    for sizes, w in ((tuple(range(6, 15)), 8), ((15,), 4), ((16,), 2)):     # n=16: ~7 GB per worker
        res += pu.pmap(task, [t for t in tasks if t[0] in sizes], workers=w)
        np.save("../figures/data_susy_gap_partial.npy", np.array([(x[0], x[1], x[2], x[3]) for x in res]))
    out = {}
    for n in SIZES:
        r = [x for x in res if x[0] == n]; g = np.array([x[2] for x in r]); D = np.array([x[1] for x in r])
        out[f"g{n}"] = g; out[f"D{n}"] = D
        print(n, "BPS", np.unique(D), "F*", sorted({x[3] for x in r}), "gap mean %.5f +- %.5f  median %.5f  n*gap %.4f" % (g.mean(), g.std() / np.sqrt(len(g)), np.median(g), n * g.mean()), flush=True)
    np.savez("../figures/data_susy_gap.npz", **out)
