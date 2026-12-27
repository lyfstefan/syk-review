import numpy as np
from ed_syk import SYKED
from dssyk_check import eta_exact
d = dict(np.load("../figures/data_dssyk.npz"))
ed = SYKED(24, 4); rng = np.random.default_rng(11); Es = []
for r in range(8):
    E = np.concatenate(ed.spectrum(rng)); Es.append(E / np.sqrt(np.mean(E**2))); print(r, flush=True)
d["E_24_4"] = np.concatenate(Es); d["eta_24_4"] = eta_exact(24, 4)
np.savez("../figures/data_dssyk.npz", **d)
E = d["E_24_4"]; print("m4", np.mean(E**4), "m6", np.mean(E**6), "min", E.min())
