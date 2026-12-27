"""Large-N overscreened SU(N) Kondo impurity with K = gamma N channels (Parcollet-Georges equations).

    G_f(iw) = 1/(iw - Sigma_f(iw)),        Sigma_f(tau) = gamma * B(tau) * G_c(tau)
    B(inu)  = 1/(1/J + Pi(inu)),           Pi(tau)      = G_f(tau) * G_c(-tau)
with G = -<T f fbar>, B = <T b bbar>, a flat conduction band of half-width D (density of states nu = 1/2D),
at the particle-hole symmetric point (lambda = 0).  At low T the solution is conformal with
2 Delta_f = 1/(1+gamma), so G_f(beta/2) ~ T^{1/(1+gamma)}.
FFT transforms on the midpoint grid tau_k = (k+1/2) beta/M, as in sd_solver.py.
"""
import numpy as np

class Grid:
    def __init__(self, beta, M):
        self.beta, self.M = beta, M
        self.dt = beta / M
        self.k = np.arange(M)
        self.tau = (self.k + 0.5) * self.dt
        n = np.arange(-M // 2, M // 2)
        self.n = n
        self.wf = (2 * n + 1) * np.pi / beta
        self.wb = 2 * n * np.pi / beta
    # fermionic
    def t2w_f(self, f):
        M = self.M
        g = f * np.exp(1j * np.pi * (self.k + 0.5) / M)
        out = np.fft.fftshift(np.fft.ifft(g) * M) * np.exp(1j * np.pi * self.n / M)
        return out * self.dt
    def w2t_f(self, F):
        M = self.M
        h = np.fft.ifftshift(F * np.exp(-1j * np.pi * self.n / M))
        return (np.fft.fft(h) * np.exp(-1j * np.pi * (self.k + 0.5) / M)).real / self.beta
    # bosonic: e^{i nu_n tau_k} = e^{2 pi i n (k+1/2)/M}
    def t2w_b(self, f):
        M = self.M
        out = np.fft.fftshift(np.fft.ifft(f) * M) * np.exp(1j * np.pi * self.n / M)
        return out * self.dt
    def w2t_b(self, F):
        M = self.M
        h = np.fft.ifftshift(F * np.exp(-1j * np.pi * self.n / M))
        return np.fft.fft(h).real / self.beta

def solve(gamma, J, beta, M=2**14, D=1.0, tol=1e-12, maxiter=20000, mix=0.5, Gf_w=None):
    g = Grid(beta, M)
    nu = 1 / (2 * D)
    Gc_w = -1j * nu * 2 * np.arctan(D / g.wf)
    Gc_t = -0.5 + g.w2t_f(Gc_w - 1 / (1j * g.wf))
    Gc_mt = -Gc_t[::-1]                         # G_c(-tau) = -G_c(beta - tau)
    if Gf_w is None:
        Gf_w = 1 / (1j * g.wf)
    old = np.inf
    for it in range(maxiter):
        Gf_t = -0.5 + g.w2t_f(Gf_w - 1 / (1j * g.wf))
        Pi_w = g.t2w_b(Gf_t * Gc_mt)
        B_w = 1 / (1 / J + Pi_w)
        B_t = g.w2t_b(B_w - J)                  # drop the J delta(tau) piece (no contribution at p-h symmetry)
        Sf_w = g.t2w_f(gamma * B_t * Gc_t)
        new = 1 / (1j * g.wf - Sf_w)
        diff = np.sqrt(np.mean(np.abs(new - Gf_w) ** 2))
        if diff > old: mix *= 0.7
        old = diff
        Gf_w = (1 - mix) * Gf_w + mix * new
        if diff < tol: break
    Gf_t = -0.5 + g.w2t_f(Gf_w - 1 / (1j * g.wf))
    return g, Gf_t, Gf_w, B_t, diff, it

if __name__ == "__main__":
    print("gamma  J    G_f(beta/2) for beta = 100,200,400,800,1600    local exponents     prediction 1/(1+gamma)")
    for gamma in (0.5, 1.0, 2.0):
        for J in (1.0, 2.0):
            res = []; Gw = None
            for beta in (100, 200, 400, 800, 1600):
                g, Gt, Gw_, Bt, d, it = solve(gamma, J, beta, M=2**15)
                res.append(-Gt[len(Gt) // 2])
            sl = [np.log(res[i] / res[i + 1]) / np.log(2) for i in range(len(res) - 1)]
            print(f"{gamma:4.1f} {J:4.1f}  {np.round(res, 5)}  {np.round(sl, 3)}   {1/(1+gamma):.3f}", flush=True)
