"""Real-frequency Nambu solution of the spinful complex SYK model with pair-hopping attraction (half filling, independent complex couplings).

    W(w) = w + i eta - Sigma_R(w),   G_R = W/(W^2 - Delta^2),   F_R = -Delta/(W^2 - Delta^2),   A = -Im G_R/pi,  rho_F = -Im F_R/pi,
    n>(t) = int dw A (1-f) e^{-i w t},  n<(t) = int dw A f e^{-i w t},
    rho_Sigma(w) = (J^2/2 pi) int dt e^{i w t} [ n>(t)^2 n<(t)^* + n<(t)^2 n>(t)^* ],   Im Sigma_R = -pi rho_Sigma,  Re Sigma_R by Kramers-Kronig,
which is the continuation of Sigma(tau) = J^2 G(tau)^2 G(beta - tau).  Delta (a constant) is an input, taken from the Matsubara solution;
the gap equation is then checked on the real axis:  Delta/U = F(tau=0) = -(1/2) int dw rho_F(w) tanh(w/2T)."""
import numpy as np
from realfreq_solver import hilbert_re


def solve(T, Delta, J=1.0, wmax=40.0, n=2**18, tol=1e-9, maxiter=4000, x=0.4, S0=None, eta_fac=2.0):
    w = np.linspace(-wmax, wmax, n, endpoint=False); dw = w[1] - w[0]
    t = np.fft.fftfreq(n, d=dw) * 2 * np.pi
    f = 0.5 * (1 - np.tanh(w / (2 * T)))
    ph = np.exp(-1j * w[0] * t)
    to_t = lambda X: np.fft.fft(X) * dw * ph                          # int dw X e^{-i w t}
    to_w = lambda X: np.fft.ifft(X * np.conj(ph)) * (2 * np.pi / dw)  # int dt X e^{+i w t}
    eta = eta_fac * dw
    SR = (-0.5j * np.ones(n)) if S0 is None else S0.copy()
    dold = np.inf
    for it in range(maxiter):
        W = w + 1j * eta - SR
        GR = W / (W**2 - Delta**2)
        A = -GR.imag / np.pi
        ng = to_t(A * (1 - f)); nl = to_t(A * f)
        rho = (J**2 / (2 * np.pi)) * to_w(ng**2 * np.conj(nl) + nl**2 * np.conj(ng)).real
        rho = np.maximum(rho, 0.0)
        im = -np.pi * rho
        Sn = hilbert_re(im, dw) + 1j * im
        d = np.sum(np.abs(Sn - SR)) * dw
        if d > dold: x = max(0.7 * x, 0.05)
        dold = d
        SR = (1 - x) * SR + x * Sn
        if d < tol: break
    W = w + 1j * eta - SR; GR = W / (W**2 - Delta**2); FR = -Delta / (W**2 - Delta**2)
    A = -GR.imag / np.pi; rF = -FR.imag / np.pi
    F0 = -0.5 * np.sum(rF * np.tanh(w / (2 * T))) * dw
    return dict(w=w, A=A, rF=rF, SR=SR, W=W, F0=F0, it=it, d=d, T=T, Delta=Delta, eta=eta, sumrule=np.sum(A) * dw)


def matsubara_G(res, nmax=4):
    """Im G(i w_n) from the spectral function, G(i w_n) = int dw A(w)/(i w_n - w)."""
    w = res["w"]; dw = w[1] - w[0]; wn = (2 * np.arange(nmax) + 1) * np.pi * res["T"]
    return wn, np.array([np.sum(res["A"] / (1j * x - w)).imag * dw for x in wn])


def edge(res):
    """Quasiparticle energy E_g (Re W(E_g) = Delta), its residue z = 1/(2 dW/dw) per peak, and the continuum threshold 3 E_g."""
    w, W = res["w"], res["W"].real; i0 = len(w) // 2
    k = i0 + np.argmax(W[i0:] > res["Delta"])
    Eg = w[k - 1] + (res["Delta"] - W[k - 1]) * (w[k] - w[k - 1]) / (W[k] - W[k - 1])
    z = 0.5 / ((W[k] - W[k - 1]) / (w[k] - w[k - 1]))
    return Eg, z


if __name__ == "__main__":
    # check: normal state at T = 0.05 J against the Matsubara solver
    from c_scsyk_solver import SCSYK
    T = 0.05
    r = solve(T, 0.0, n=2**16)
    wn, g = matsubara_G(r)
    s = SCSYK(1 / T, M=2**14).solve_fixed(0.0); n0 = s.M // 2
    gm = -1.0 / s.wt[n0:n0 + 4]
    print("normal state T=0.05: sum rule", r["sumrule"], "it", r["it"])
    print("Im G(i w_n) real axis:", np.round(g, 5), " Matsubara:", np.round(gm, 5))
