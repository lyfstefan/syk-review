"""Disorder-averaged exact diagonalization for the c_glass chapter.

usage:  python c_glass_ed.py kind n q nsamp seed
   kind = syk (N = 2n Majoranas, q = 4) or spin (q-local Pauli strings on n qubits)

For every sample: full spectrum, log Z(beta), and for local operators O
(spin: sigma^z on sites 0 and 1; SYK: psi_0 and O_01 = i psi_0 psi_1)
  chi(beta)      = int_0^beta <O(tau) O(0)> dtau / <O^2>
  qinf(beta)     = infinite-time average of <O(t) O(0)>_beta / <O^2>  (exact degeneracies)
  qtw(beta)      = same, Gaussian time window t_w (frequency resolution 1/t_w)
  C(t; beta_sel) = Re <O(t) O(0)>_beta / <O^2>
Energy unit eps: (1/D) E Tr H^2 = n eps^2 exactly (see c_glass_lib).
Output: ../figures/data_c_glass_ed_<kind>_q<q>_n<n>.npz
"""
import sys, time
import numpy as np
import scipy.linalg as sl
from c_glass_lib import Model, op_stats, autocorr_t

T_GRID = np.geomspace(0.01, 10.0, 46)
BETAS = 1.0 / T_GRID
TWS = [np.inf, 30.0, 300.0]
T_SEL = [0.05, 0.2]
TS = np.concatenate([[0.0], np.geomspace(0.05, 3000.0, 50)])


def run(kind, n, q, nsamp, seed):
    m = Model(kind, n, q)
    rng = np.random.default_rng(seed)
    keys = list(m.ops.keys())
    res = {"logZ": [], "E": [], "E0": []}
    for k in keys:
        res["chi_" + k], res["qinf_" + k], res["qtw_" + k], res["C_" + k] = [], [], [], []
    t0 = time.time()
    for s in range(nsamp):
        H, _ = m.hamiltonian(rng)
        if kind == "syk":
            E, blocks, order = m.eig_blocks(H)
            E = E[order]; V = None
        elif np.iscomplexobj(H) and m.D >= 2048:
            E, V = sl.eigh(H, driver="evr", overwrite_a=True, check_finite=False)
        else:
            E, V = np.linalg.eigh(H)
        del H
        Es = E - E[0]
        res["E"].append(E.astype(np.float32) if m.D > 1024 else E)
        res["E0"].append(E[0])
        lz = np.array([-b * E[0] + np.log(np.sum(np.exp(-b * Es))) for b in BETAS])
        res["logZ"].append(lz)
        for k in keys:
            chi = np.zeros(len(BETAS)); qinf = np.zeros(len(BETAS)); qtw = np.zeros((len(TWS) - 1, len(BETAS)))
            Ct = np.zeros((len(T_SEL), len(TS)))
            for i in range(len(m.ops[k])):
                W = m.op_eig_blocks(k, i, blocks, order) if kind == "syk" else m.op_eig(k, i, V)
                c, qq = op_stats(E, W, BETAS, TWS)
                chi += c; qinf += qq[0]; qtw += qq[1:]
                for it, T in enumerate(T_SEL):
                    Ct[it] += autocorr_t(E, W, 1.0 / T, TS)
                del W
            no = len(m.ops[k])
            res["chi_" + k].append(chi / no); res["qinf_" + k].append(qinf / no)
            res["qtw_" + k].append(qtw / no); res["C_" + k].append(Ct / no)
        del V
        if s == 0 or (s + 1) % 10 == 0:
            print(f"{kind} q={q} n={n}: sample {s+1}/{nsamp}  {time.time()-t0:.1f}s  E0/n={E[0]/n:.4f}", flush=True)
    out = {k: np.array(v) for k, v in res.items()}
    out.update(T=T_GRID, betas=BETAS, tws=np.array(TWS[1:]), Tsel=np.array(T_SEL), ts=TS,
               var=m.var, n=n, q=q, J_N=getattr(m, "J", np.nan), nterms=len(m.terms))
    fn = f"../figures/data_c_glass_ed_{kind}_q{q}_n{n}.npz"
    np.savez_compressed(fn, **out)
    # exact checks printed for the log
    mE2 = np.mean([np.mean(np.asarray(e, float) ** 2) for e in res["E"]]) / n
    print(f"check: (1/nD) E Tr H^2 = {mE2:.4f} (exact 1);  C(t=0) = {np.mean(out['C_'+keys[0]][:, :, 0]):.6f} (exact 1)")
    print(f"check: high-T chi/beta at T=10: {np.mean(out['chi_'+keys[0]][:, -1])*T_GRID[-1]:.4f} (-> 1 as T->inf)")
    print("wrote", fn, f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    kind, n, q, nsamp, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    run(kind, n, q, nsamp, seed)
