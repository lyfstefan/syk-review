"""Complex spacing ratios of non-Hermitian SYK (complex Gaussian couplings), even-parity sector.
Exactly degenerate pairs (N = 4 mod 8) are reduced to one member before the statistics."""
import numpy as np
from ed_syk import SYKED
from sparse_nonherm import zstats
rng = np.random.default_rng(3)
out = {}
for N, R in ((12, 60), (14, 30), (16, 16), (18, 8), (20, 4), (22, 2)):
    ed = SYKED(N); st = []; deg = []
    for _ in range(R):
        Js = (rng.normal(size=len(ed.terms)) + 1j * rng.normal(size=len(ed.terms))) * np.sqrt(ed.var / 2)
        lam = np.linalg.eigvals(ed.hamiltonian_block(Js, 0))
        lam = lam[np.argsort(lam.real + 1e-3 * lam.imag)]
        # detect exact degeneracy
        d = np.min(np.abs(lam[:, None] - lam[None, :]) + np.eye(len(lam)) * 1e9, axis=1)
        frac = np.mean(d < 1e-9); deg.append(frac)
        if frac > 0.5:
            keep = []; used = np.zeros(len(lam), bool)
            for i in range(len(lam)):
                if used[i]: continue
                j = np.argmin(np.abs(lam - lam[i]) + used * 1e9 + (np.arange(len(lam)) == i) * 1e9)
                used[i] = True; used[j] = True; keep.append(lam[i])
            lam = np.array(keep)
        st.append(zstats(lam))
    out[N] = np.mean(st, axis=0)
    print(N, N % 8, "degenerate fraction %.2f" % np.mean(deg), "<|z|>, <cos theta> =", np.round(out[N], 4), flush=True)
