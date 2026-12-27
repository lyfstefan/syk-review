"""Real-frequency Schwinger-Dyson solver for the Majorana SYK model.

Conventions: G^>(t) = -i <psi(t) psi(0)>,  A(w) = -Im G_R(w)/pi,
G^>(w) = -2 pi i A(w) [1 - f(w)],  Sigma^>(t) = -(-1)^{q/2} J^2 [G^>(t)]^{q-1},
Im Sigma_R(w) = -(i/2)[Sigma^>(w) - Sigma^<(w)] (same formula for Sigma^< with G^<),  Re Sigma_R from Kramers-Kronig,
G_R(w) = 1 / (w + i eta - Sigma_R(w)).
"""
import numpy as np


def hilbert_re(im, dw):
    """Real part of a retarded function from its imaginary part (Kramers-Kronig) via FFT."""
    n = len(im)
    pad = np.zeros(2 * n); pad[:n] = im
    F = np.fft.fft(pad)
    freqs = np.fft.fftfreq(2 * n)
    h = -1j * np.sign(freqs)          # Hilbert transform multiplier
    out = np.fft.ifft(F * h).real[:n]
    return -out                        # Re X = -H[Im X] for retarded X


def solve(T, q=4, J=1.0, wmax=40.0, n=2**16, tol=1e-9, maxiter=3000, x=0.3, A0=None):
    w = np.linspace(-wmax, wmax, n, endpoint=False)
    dw = w[1] - w[0]
    t = np.fft.fftfreq(n, d=dw) * 2 * np.pi          # conjugate times
    f = 0.5 * (1 - np.tanh(w / (2 * T)))
    if A0 is None:  # semicircle start
        A = np.where(np.abs(w) < 2 * J, np.sqrt(np.clip(4 * J**2 - w**2, 0, None)) / (2 * np.pi * J**2), 0)
    else:
        A = A0.copy()
    eta = 2 * dw
    for it in range(maxiter):
        def to_t(Xw):
            return np.fft.fft(Xw) * dw / (2 * np.pi) * np.exp(-1j * w[0] * t)
        def to_w(Xt):
            return np.fft.ifft(Xt * np.exp(1j * w[0] * t)) * n * (2 * np.pi / (n * dw))
        sgn = -((-1) ** (q // 2)) * J**2
        Gg_t = to_t(-2j * np.pi * A * (1 - f))     # G^>(t)
        Gl_t = to_t(2j * np.pi * A * f)            # G^<(t)
        Sg_w = to_w(sgn * Gg_t ** (q - 1))
        Sl_w = to_w(sgn * Gl_t ** (q - 1))
        imS = (-0.5j * (Sg_w - Sl_w)).real         # Im Sigma_R = -(i/2)(S^> - S^<)
        imS = np.minimum(imS, 0.0)
        reS = hilbert_re(imS, dw)
        GR = 1.0 / (w + 1j * eta - (reS + 1j * imS))
        Anew = -GR.imag / np.pi
        diff = np.sum(np.abs(Anew - A)) * dw
        A = (1 - x) * A + x * Anew
        if diff < tol:
            break
    return w, A, it, diff


if __name__ == "__main__":
    for T in [1.0, 0.2, 0.05]:
        w, A, it, d = solve(T)
        dw = w[1] - w[0]
        print(f"T={T}: iters={it} diff={d:.1e} sum rule={np.sum(A)*dw:.4f} A(0)={A[len(w)//2]:.4f}")
