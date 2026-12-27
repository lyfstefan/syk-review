"""Compare finite-q large-N numerics with the large-q solution (Chapter on large q).

Saves data_largeq.npz with g(tau)=q log(2|G|) at beta*calJ=10 and the energy
q^2 E/(N calJ) versus beta*calJ for q = 4, 8, 16.
"""
import numpy as np
from scipy.optimize import brentq
from sd_solver import SYKSolver


def J_of(calJ, q):          # calJ^2 = q J^2 / 2^{q-1}
    return np.sqrt(2.0 ** (q - 1) / q) * calJ


def v_of(bJ):               # beta calJ = pi v / cos(pi v / 2)
    return brentq(lambda v: np.pi * v / np.cos(np.pi * v / 2) - bJ, 1e-12, 1 - 1e-14)


def g_largeq(tau, beta, bJ):
    v = v_of(bJ)
    return 2 * np.log(np.cos(np.pi * v / 2) / np.cos(np.pi * v * (0.5 - tau / beta)))


def E_largeq(bJ):           # q^2 E/(N calJ)
    v = v_of(bJ)
    return -np.pi * v / bJ * np.tan(np.pi * v / 2)


if __name__ == "__main__":
    qs = [4, 8, 16]
    out = {}
    for q in qs:
        s = SYKSolver(10.0, q=q, J=J_of(1.0, q), M=2**15); s.solve()
        out[f"tau_{q}"] = s.tau; out[f"g_{q}"] = q * np.log(2 * np.abs(s.Gtau))
        bJs = np.array([0.5, 1, 2, 5, 10, 20, 40, 80])
        Es = []
        G0 = None
        for bJ in bJs:
            s = SYKSolver(bJ, q=q, J=J_of(1.0, q), M=2**15)
            s.solve(); Es.append(q**2 * s.energy())
        out[f"bJ_{q}"] = bJs; out[f"E_{q}"] = np.array(Es)
        print(q, np.round(Es, 4), flush=True)
    print("large q", [round(E_largeq(b), 4) for b in bJs])
    np.savez("data_largeq.npz", **out)
