"""Hysteresis of complex SYK (q=4) in the chemical potential at several temperatures: spinodals of the first-order transition."""
import numpy as np
from csyk_solver import CSYK

if __name__ == "__main__":
    mus = np.round(np.arange(0.0, 0.50001, 0.01), 3); out = {"mu": mus}
    for beta in [25.0, 50.0, 100.0, 200.0, 400.0]:
        M = int(2**15 * beta / 200) if beta >= 100 else 2**14
        up, dn = [], []; G = None
        for mu in mus:
            s = CSYK(beta, M=M); G = s.solve_c(mu, G0=None if G is None else G.astype(complex)); up.append(s.charge())
        G = None
        for mu in mus[::-1]:
            s = CSYK(beta, M=M)
            if G is None:
                G0 = (-0.5 * np.ones(M)).astype(complex); G0 = -np.exp(-mu * 0) * 0.0 + G0
                G = s.solve_c(mu)            # start from the free solution at large mu (nearly filled)
            else:
                G = s.solve_c(mu, G0=G.astype(complex))
            dn.append(s.charge())
        out[f"up{int(beta)}"] = np.array(up); out[f"dn{int(beta)}"] = np.array(dn[::-1])
        jump_up = mus[np.argmax(np.diff(up)) + 1]; jump_dn = mus[np.argmax(np.diff(dn[::-1])) + 1]
        print(beta, "max dQ up at mu", jump_up, "max dQ down at mu", jump_dn, "max |up-dn|", np.max(np.abs(np.array(up) - np.array(dn[::-1]))), flush=True)
    np.savez("../figures/data_csyk_phase.npz", **out)
