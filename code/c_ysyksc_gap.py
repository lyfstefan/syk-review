"""c_ysyksc_gap.py -- below T_c: nonlinear Eliashberg solutions, gap Delta(pi T), superfluid stiffness, BKT estimate.
Cases: clean (Gam = 0) and dirty (Gam = 1) with pair-breaking random coupling (eta' = -1), g = u = 1.
For every T/T_c the gap equation is solved by Newton iteration (c_ysyksc_lib.SCProblem.solve_gap_newton), continuing from the
previous temperature.  rho_s/(n/m) with the conserving forward (uniform-g) ladder, with the ladder without the variation of E in K (rho_patch),
and without vertex corrections.  The dc conductivity at T_c in the
local-scattering approximation, 1/tau_tr = Gam + <Gamma_g'>, is computed with c_ysyk2d_transport.transport.
Output ../figures/data_c_ysyksc_gap.npz; log c_ysyksc_gap.log."""
import parallel_utils as pu
import numpy as np

TS = [0.97, 0.94, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.12, 0.06]


def run_case(args):
    g2, gp2, eta, Gam, Tc = args
    import c_ysyksc_lib as L
    from c_ysyk2d_transport import transport
    out = dict(t=[], D0=[], Z0=[], rv=[], rp=[], rn=[], err=[], wD=[], Dw=[])
    Dprev = None
    for t in TS:
        T = t * Tc
        p = L.SCProblem(g2=g2, gp2=gp2, eta=eta, Gam=Gam, T=T)
        p.normal()
        if Dprev is None:
            lm, v = p.lin_vector()
            D0 = v * 3.06 * Tc * np.sqrt(1 - t)
        else:
            D0 = np.interp(np.log(p.w), np.log(wprev), Dprev)
        D, wt, err, it = p.solve_gap_newton(D0)
        rv = p.stiffness(vertex=True)
        rp = p.stiffness(vertex=True, conserving=False)
        rn = p.stiffness(vertex=False)
        out["rp"].append(rp)
        out["t"].append(t); out["D0"].append(D[0]); out["Z0"].append(wt[0] / p.w[0])
        out["rv"].append(rv); out["rn"].append(rn); out["err"].append(err)
        print(f"  g'^2={gp2} Gam={Gam} T/Tc={t:.2f}: D(piT)/Tc={D[0] / Tc:.5f} Z0={wt[0] / p.w[0]:.4f} rho_v={rv:.5e} "
              f"rho_nv={rn:.5e} rho_patch={rp:.5e} err={err:.1e} it={it}", flush=True)
        Dprev, wprev = D, p.w
    out["wD"], out["Dw"] = p.w, D
    mod = p.mod
    m2, G0, rtr, _ = transport(mod, Tc)
    out["Gtr"] = Gam + rtr
    return {k: np.array(v) for k, v in out.items()}


if __name__ == "__main__":
    import sys
    d = np.load("../figures/data_c_ysyksc_tc.npz")
    dat, kind = d["data"], d["kind"]

    def Tc_of(k, eta, gp2, Gam):
        for row, kk in zip(dat, kind):
            if kk == k and row[0] == eta and abs(row[1] - gp2) < 1e-9 and abs(row[2] - Gam) < 1e-9:
                return row[3]
        raise KeyError((k, eta, gp2, Gam))
    cases = []
    for gp2 in [0.0, 0.5, 1.0, 2.0, 4.0]:
        cases.append((1.0, gp2, -1.0, 0.0, Tc_of("clean", -1.0, gp2, 0.0)))
    for gp2 in [0.0, 0.1, 0.2, 0.3, 0.4]:
        Tc = Tc_of("gam", -1.0, 0.0, 1.0) if gp2 == 0 else Tc_of("dirty", -1.0, gp2, 1.0)
        cases.append((1.0, gp2, -1.0, 1.0, Tc))
    for Gam in [2.0, 4.0]:
        cases.append((1.0, 0.0, -1.0, Gam, Tc_of("gam", -1.0, 0.0, Gam)))
    res = pu.pmap(run_case, cases, workers=2)
    save = {}
    for i, (c, r) in enumerate(zip(cases, res)):
        save[f"case{i}"] = np.array(c)
        for k, v in r.items():
            save[f"{k}{i}"] = v
        print("case", c, " Gamma_tr(T_c) =", r["Gtr"])
    save["ncase"] = len(cases)
    np.savez("../figures/data_c_ysyksc_gap.npz", **save)
