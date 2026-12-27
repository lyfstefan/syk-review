"""Second Renyi entropy of a subsystem A (fraction gamma of the Majoranas) in the thermal state of q=4 SYK at large N.

Replica geometry on tau in [0, 2 beta): A-fermions live on one circle of length 2 beta, B-fermions on two circles of length beta.
G_tot = gamma G_A + (1-gamma) G_B,  Sigma = J^2 G_tot^3 (all tau, tau' in [0, 2 beta)),
G_X = (1 - dtau^2 G0_X Sigma)^{-1} G0_X with G0_A = sgn/2 on the 2beta circle, G0_B = sgn/2 within each beta block and 0 between blocks.
I/N = -(1/2)[gamma logdet(1 - dtau^2 G0_A Sigma) + (1-gamma) logdet(1 - dtau^2 G0_B Sigma)] + (3/8) J^2 dtau^2 sum G_tot^4  (q=4),
log Z/N = (free part) - I/N;  S_2/N = (gamma/2) log 2 + I_2/N - 2 I_1/N."""
import numpy as np

def g0(n, dt, blocks):
    tau = (np.arange(n) + 0.5) * dt
    G = 0.5 * np.sign(tau[:, None] - tau[None, :])
    if blocks:
        h = n // 2; G[:h, h:] = 0; G[h:, :h] = 0
    return G

def action(G0s, ws, Gt, dt, J=1.0):
    S = J**2 * Gt**3; n = len(Gt); I = 0.0
    for G0, w in zip(G0s, ws):
        if w == 0: continue
        sgn, ld = np.linalg.slogdet(np.eye(n) - dt**2 * G0 @ S)
        I += -0.5 * w * ld
    return I + 3 / 8 * J**2 * dt**2 * np.sum(Gt**4)

def solve(beta, gamma, M=200, J=1.0, tol=1e-9, maxiter=5000, x=0.1, G=None):
    """two-replica problem: 2M points on [0, 2 beta)"""
    n = 2 * M; dt = beta / M
    GA0 = g0(n, dt, False); GB0 = g0(n, dt, True)
    Gt = 0.5 * GA0 if G is None else G.copy()          # crude start: half-free
    I = np.eye(n); dold = np.inf
    for it in range(maxiter):
        S = J**2 * Gt**3
        GA = np.linalg.solve(I - dt**2 * GA0 @ S, GA0)
        GB = np.linalg.solve(I - dt**2 * GB0 @ S, GB0)
        Gn = gamma * GA + (1 - gamma) * GB
        d = np.max(np.abs(Gn - Gt))
        if d > dold: x = max(0.5 * x, 0.05)
        dold = d; Gt = (1 - x) * Gt + x * Gn
        if d < tol: break
    return Gt, action([GA0, GB0], [gamma, 1 - gamma], Gt, dt, J), it, d

def single(beta, M=200, J=1.0, return_G=False):
    """one replica, annealed in beta: G(tau, tau') on M points; returns I/N (and G)."""
    Gt = None
    for frac in (0.125, 0.25, 0.5, 1.0):
        b = beta * frac
        if b < 1.0 and frac < 1.0: continue
        n = M; dt = b / M; G0 = g0(n, dt, False); I = np.eye(n); x = 0.5; dold = np.inf
        if Gt is None: Gt = 0.5 * G0
        for it in range(5000):
            S = J**2 * Gt**3; Gn = np.linalg.solve(I - dt**2 * G0 @ S, G0); d = np.max(np.abs(Gn - Gt))
            if d > dold: x = max(0.5 * x, 0.05)
            dold = d; Gt = (1 - x) * Gt + x * Gn
            if d < 1e-11: break
    A = action([G0], [1.0], Gt, dt, J)
    return (A, Gt) if return_G else A

def block_start(Gs):
    """two-replica initial condition: the single-replica solution in each beta block, zero between blocks"""
    M = len(Gs); G = np.zeros((2 * M, 2 * M)); G[:M, :M] = Gs; G[M:, M:] = Gs
    return G


if __name__ == "__main__":
    th = np.load("../figures/data_thermo_q4.npz"); lZ = lambda b: np.interp(np.log(b), np.log(th["beta"]), th["S"] - th["beta"] * th["E"])
    for beta in (2.0, 5.0):
        for M in (100, 200, 400):
            I1 = single(beta, M); I2 = single(2 * beta, 2 * M)
            exact = -(lZ(2 * beta) - 2 * lZ(beta))
            print(f"beta={beta} M={M}: S2(gamma=1) = {0.5*np.log(2) + I2 - 2*I1:.6f}  thermo {exact:.6f};  -logZ/N - (-1/2 log2) = {I1:.6f} vs {-(lZ(beta)-0.5*np.log(2)):.6f}", flush=True)
