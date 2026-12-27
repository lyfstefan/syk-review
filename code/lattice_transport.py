"""Resistivity of an SYK lattice with random inter-dot hopping (local large-N self-energy):
Sigma = J^2 G^3 + t^2 G (Majorana form, equivalent to complex fermions at half filling).
Bond conductance per fermion, in units of e^2/hbar:  sigma = 2 pi t^2 int dw (-df/dw) A(w)^2."""
import numpy as np
from realfreq_solver import hilbert_re


def solve_lat(T, J=1.0, t=0.1, wmax=8.0, n=2**16, tol=1e-9, maxiter=4000, x=0.3, A0=None):
    w = np.linspace(-wmax, wmax, n, endpoint=False); dw = w[1] - w[0]
    tt = np.fft.fftfreq(n, d=dw) * 2 * np.pi
    f = 0.5 * (1 - np.tanh(w / (2 * T)))
    A = np.where(np.abs(w) < 2 * J, np.sqrt(np.clip(4 * J**2 - w**2, 0, None)) / (2 * np.pi * J**2), 0) if A0 is None else A0.copy()
    eta = 2 * dw
    to_t = lambda X: np.fft.fft(X) * dw / (2 * np.pi) * np.exp(-1j * w[0] * tt)
    to_w = lambda X: np.fft.ifft(X * np.exp(1j * w[0] * tt)) * n * (2 * np.pi / (n * dw))
    for it in range(maxiter):
        Gg = to_t(-2j * np.pi * A * (1 - f)); Gl = to_t(2j * np.pi * A * f)
        Sg = to_w(-J**2 * Gg**3 + t**2 * Gg); Sl = to_w(-J**2 * Gl**3 + t**2 * Gl)
        imS = np.minimum((-0.5j * (Sg - Sl)).real, 0.0)
        reS = hilbert_re(imS, dw)
        An = -(1.0 / (w + 1j * eta - reS - 1j * imS)).imag / np.pi
        d = np.sum(np.abs(An - A)) * dw
        A = (1 - x) * A + x * An
        if d < tol: break
    return w, A, it, d


def conductance(w, A, T, t):
    mf = 1 / (4 * T * np.cosh(np.clip(w / (2 * T), -300, 300)) ** 2)
    return 2 * np.pi * t**2 * np.sum(mf * A**2) * (w[1] - w[0])


if __name__ == "__main__":
    t = 0.1; J = 1.0; rows = []; A = None
    for T in [0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.015, 0.01, 0.007, 0.005, 0.003, 0.002]:
        w, A, it, d = solve_lat(T, J, t, A0=A)
        s = conductance(w, A, T, t)
        rows.append((T, s, 1 / s, A[len(w) // 2], it, d))
        print(T, "sigma", s, "rho", 1 / s, "A(0)", A[len(w) // 2], it, d, "incoh pred rho", 2 / np.sqrt(np.pi) * J * T / t**2, flush=True)
    np.save("../figures/data_lattice_rho.npy", np.array(rows))
