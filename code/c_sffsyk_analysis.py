"""Analysis of the SFF accumulators of c_sffsyk_sff.py: every number quoted in the chapter c_sffsyk.

usage: python c_sffsyk_analysis.py N1 N2 ...      (writes ../figures/data_c_sffsyk_summary.npz and prints a log)
"""
import sys
import numpy as np
from c_sffsyk_lib import K_rmt, rmt_class, logbin

E0_LARGEN = 0.04063   # |E_0|/N J at N = infinity (q = 4)


def load(N, tag=""):
    d = dict(np.load(f"../figures/data_c_sffsyk_sff_N{N}{tag}.npz"))
    R = d["R"]
    for k in list(d):
        if k.startswith(("Z", "Y")) and k not in ("Zb_beta", "Zb_2beta", "Zfull_beta", "Zfull_2beta"):
            d[k] = d[k] / R
    for k in ("Zb_beta", "Zb_2beta", "Zfull_beta", "Zfull_2beta"):
        d[k] = d[k] / R
    return d


def density(d, v=0):
    """Mean density of distinct levels (per realization) from the histogram of treatment v."""
    he = d["hedges"]; h = d["hist"][v] / d["R"]
    Ec = 0.5 * (he[1:] + he[:-1]); dE = he[1] - he[0]
    return Ec, h / dE


def kpred(t, Ec, rho, cls, weight, dfac=1, wwin=None):
    """sum over energy bins of rho w K(t / 2 pi rho) * dfac^2  [Eq. (Kloc)], weight = e^{-2 beta E} or f^2.
    For a Gaussian window f = exp(-E^2/2 wwin^2), f(E1) f(E2) = f(Ebar)^2 exp(-omega^2/4 wwin^2) exactly, which
    convolves K(|t|) with a normalized Gaussian of standard deviation 1/(sqrt2 wwin) in t (Gauss-Hermite quadrature)."""
    dE = Ec[1] - Ec[0]
    s = rho > 0
    out = np.zeros(len(t))
    if wwin is None:
        xs, ws = np.array([0.0]), np.array([np.sqrt(np.pi)])
    else:
        xs, ws = np.polynomial.hermite.hermgauss(60)
    for E, r, wgt in zip(Ec[s], rho[s], weight[s]):
        acc = np.zeros(len(t))
        for x, wq in zip(xs, ws):
            u = 0.0 if wwin is None else x / wwin
            acc += wq * K_rmt(np.abs(t - u) / (2 * np.pi * r), cls)
        out += r * wgt * acc / np.sqrt(np.pi) * dE
    return out * dfac ** 2


def tth_gauss(Dd, M, sigma, w, betaD, eps=0.1):
    """Thouless time from the scale mode for a Gaussian density of width sigma and Dd distinct levels:
    (Dd^2 a^2 / 2M) (1 - a^2 + a^2 u^2)^2 exp(-u^2) = eps (2/betaD) sqrt(pi) w u / (2 pi ws),  u = ws t,
    ws^-2 = w^-2 + sigma^-2, a = ws/sigma.  Returns the largest root t."""
    ws = 1 / np.sqrt(1 / w ** 2 + 1 / sigma ** 2); a = ws / sigma
    u = np.linspace(0.05, 12, 200000)
    f = Dd ** 2 * a ** 2 / (2 * M) * (1 - a ** 2 + a ** 2 * u ** 2) ** 2 * np.exp(-u ** 2) \
        - eps * (2 / betaD) * np.sqrt(np.pi) * w * u / (2 * np.pi * ws)
    i = np.where(f > 0)[0]
    return u[i[-1]] / ws if len(i) else np.nan


def crossing(t, y, level):
    """First t where y crosses level (log-linear interpolation)."""
    i = np.where(y >= level)[0]
    if len(i) == 0 or i[0] == 0:
        return np.nan
    i = i[0]
    lt = np.interp(level, [y[i - 1], y[i]], [np.log(t[i - 1]), np.log(t[i])])
    return float(np.exp(lt))


def first_time_within(t, ratio, err, eps, tmax, tlo=0.0):
    """Earliest t >= tlo such that |ratio-1| <= eps + 2 err for all later t <= tmax (log-interpolated crossing).
    Returns -tlo if the ratio is within the band on the whole range [tlo, tmax] (t_Th <= tlo)."""
    dev = np.abs(ratio - 1) - (eps + 2 * err)
    bad = np.where((dev > 0) & (t <= tmax) & (t >= tlo))[0]
    if len(bad) == 0:
        return -tlo
    i = bad[-1]
    if i + 1 >= len(t):
        return np.nan
    lt = np.interp(0.0, [dev[i + 1], dev[i]], [np.log(t[i + 1]), np.log(t[i])])
    return float(np.exp(lt))


if __name__ == "__main__":
    Ns = sys.argv[1:]                     # e.g. 24  or  22_k4 (sparse)
    summ = {}
    T1, T2, T3 = [], [], []
    print("=" * 100)
    for Nt in Ns:
        N = int(Nt.split("_")[0]); tag = Nt[len(str(N)):]
        d = load(N, tag)
        cls, dfac = rmt_class(N)
        R, D, M = int(d["R"]), int(d["D"]), int(d["M"])
        tg = d["tg"]
        Ec, rho = density(d, 0)                       # distinct levels, raw
        rho_max = rho.max()
        dEm = d["dE"].mean()
        print(f"N={N}  class {cls}  R={R}  D={D}  M={M}  sigma={d['sigma']:.4f}  <Delta E>={dEm:.4f} "
              f"(large-N 2|E0| = {2*E0_LARGEN*N:.4f})  var(s)*2M = {np.var(d['s'])*2*M:.3f} (exact 1)")
        # ---------------- beta = 0, block
        g = d["Z0sq"] / D ** 2
        disc = np.abs(d["Z0"]) ** 2 / D ** 2
        conn = d["Z0sq"] - np.abs(d["Z0"]) ** 2
        connF = d["ZF0sq"] - np.abs(d["ZF0"]) ** 2
        plat = dfac * D / D ** 2                        # Kramers: sum d_E^2 = 2 D
        tb, gb = logbin(tg, g, nb=200)
        idip = np.argmin(gb[(tb > 1)]) + np.sum(tb <= 1)
        tdip, gdip = tb[idip], gb[idip]
        # crossing time: last time at which the (binned) disconnected part exceeds the connected part
        tbx, dbx = logbin(tg, disc, nb=400); _, cbx = logbin(tg, conn / D ** 2, nb=400)
        ix = np.where((dbx > cbx) & (tbx > 1))[0]; tx = tbx[ix[-1]]
        # ramp: random-matrix prediction (Eq. Kloc) with the raw density of distinct levels
        Kp = kpred(tg, Ec, rho, cls, np.ones_like(Ec), dfac)
        cN = {"GOE": 2, "GUE": 1, "GSE": 2}[cls]
        lin = cN * tg * dEm / (2 * np.pi)
        tH = 2 * np.pi * rho_max
        # plateau time: where the smoothed connected SFF reaches 90% of its late value, data vs prediction
        tcb, ccb = logbin(tg, connF / (plat * D ** 2), nb=300)
        t90 = crossing(tcb, ccb, 0.9); t90p = crossing(tg, Kp / (plat * D ** 2), 0.9)
        t50 = crossing(tcb, ccb, 0.5); t50p = crossing(tg, Kp / (plat * D ** 2), 0.5)
        # ramp coefficient in the window [3 t_dip, 0.15 t_H]
        win = (tg > 3 * tdip) & (tg < 0.15 * tH)
        a_data = np.sum(connF[win] * tg[win]) / np.sum(tg[win] ** 2)
        r_lin = np.mean(connF[win] / lin[win]); r_pred = np.mean(connF[win] / Kp[win])
        print(f"  beta=0 block: t_x(disc=conn)={tx:.1f}  t_dip={tdip:.1f}  g_dip={gdip:.3e}  g_dip*D={gdip*D:.3f}  plateau g*D={g[-100:].mean()*D:.4f} (exact {dfac})")
        print(f"    t_H=2 pi rho_max={tH:.1f}; t(conn=0.9 plateau): data {t90:.1f}, prediction {t90p:.1f};  t90/tH={t90/tH:.3f}; "
              f"t(0.5 plateau): data {t50:.1f} pred {t50p:.1f}")
        print(f"    ramp window [{3*tdip:.0f},{0.15*tH:.0f}]: slope data {a_data:.4f}, c_N dE/2pi = {cN*dEm/(2*np.pi):.4f} "
              f"(c_N={cN}); <conn_F/linear>={r_lin:.3f}, <conn_F/Kloc>={r_pred:.3f}")
        # scale mode: conn - connF vs var(s) t^2 |<Z_F>'|^2
        dZF = -1j * d["ZF1"]
        sm = np.var(d["s"]) * tg ** 2 * np.abs(dZF) ** 2
        ws_ = (tg > 0.5 * tdip) & (tg < 2 * tdip)
        tb2, xb = logbin(tg[ws_], (conn - connF)[ws_], nb=10); _, yb = logbin(tg[ws_], sm[ws_], nb=10)
        print(f"    scale mode near the dip: <(conn-connF)>/<var(s) t^2|Z_F'|^2> = {np.sum(xb)/np.sum(yb):.3f};  "
              f"relative size vs ramp at t_dip: {np.interp(tdip, tg, sm)/np.interp(tdip, tg, Kp):.3f}")
        # Gaussian statistics of a single realization: <|Z|^4>/<|Z|^2>^2
        q4 = d["Z0q"] / d["Z0sq"] ** 2
        late = tg > 3 * tdip
        zb_ = np.abs(d["Z0"]) ** 2
        gauss = (zb_ ** 2 + 4 * zb_ * conn + 2 * conn ** 2) / d["Z0sq"] ** 2
        print(f"    single realization: <|Z|^4>/<|Z|^2>^2 for t>3t_dip: mean {q4[late].mean():.3f} (Gaussian 2), "
              f"at t>3 t_H: {q4[tg > 3 * tH].mean():.4f} (2-1/D^ = {2 - 1 / (D / dfac):.4f} for random phases)")
        # ---------------- full space at beta = 0
        Lfull = 2 * D
        if str(d.get("full_mode", "both")) != "none":
            connfull = d["Zfull0sq"] - np.abs(d["Zfull0"]) ** 2
            r_full = np.mean(connfull[win] / (4 * tg[win] * dEm / (2 * np.pi)))
            nfac = 4 if N % 8 in (2, 6) else 2
            r_full2 = np.mean(connfull[win] / (nfac * Kp[win]))
            print(f"    full space: <conn/(4 t dE/2pi)> on window = {r_full:.3f}   [G-Sigma double cone: 1];  "
                  f"<conn/({nfac} x block Kloc)> = {r_full2:.3f}")
        else:
            r_full = r_full2 = np.nan
        # ---------------- beta = beta1
        b1 = float(d["beta1"])
        gb1 = d["Zbsq"] / d["Zb_beta"] ** 2
        platb = dfac * d["Zb_2beta"] / d["Zb_beta"] ** 2
        connb = d["Zbsq"] - np.abs(d["Zb"]) ** 2
        tbb, gbb = logbin(tg, gb1, nb=200)
        idb = np.argmin(gbb[(tbb > 0.5)]) + np.sum(tbb <= 0.5)
        tdipb = tbb[idb]
        Kpb = kpred(tg, Ec, rho, cls, np.exp(-2 * b1 * Ec), dfac)
        tcb2, ccb2 = logbin(tg, connb / (platb * d["Zb_beta"] ** 2), nb=300)
        t90b = crossing(tcb2, ccb2, 0.9); t90bp = crossing(tg, Kpb / (platb * d["Zb_beta"] ** 2), 0.9)
        winb = (tg > 2 * tdipb) & (tg < 0.5 * t90bp)
        rb = np.mean(connb[winb] / Kpb[winb]) if winb.sum() else np.nan
        print(f"  beta={b1:g} block: t_dip={tdipb:.1f}  g_dip={gbb[idb]:.3e}  plateau={platb:.3e} data {gb1[-100:].mean():.3e}; "
              f"t(0.9 plateau) data {t90b:.1f} pred {t90bp:.1f}; <conn/Kloc> on [{2*tdipb:.0f},{0.5*t90bp:.0f}] = {rb:.3f}")
        # ---------------- windowed SFF and the Thouless time
        tw = d["tw"]; ws = d["ws"]
        names = ["raw", "scale-fixed", "m1-4 fixed", "m1-6 fixed"]
        tth = np.zeros((4, len(ws)))
        for iw, w in enumerate(ws):
            line = f"  window w={w/d['sigma']:.2f} sigma: "
            for v in range(4):
                Ecv, rhov = density(d, v)
                f2 = np.exp(-Ecv ** 2 / w ** 2)
                Kw = kpred(tw, Ecv, rhov, cls, f2, 1, wwin=w)
                Y = d["Y"][v, iw]; Ysq = d["Ysq"][v, iw]
                cw = Ysq - np.abs(Y) ** 2
                tb3, rb3 = logbin(tw, cw / Kw, nb=80)
                # statistical error of the ratio: |Y|^2 is ~exponential -> rel. error 1/sqrt(R n_ind), n_ind ~ (bin width) w/pi
                edges = np.logspace(np.log10(tw[0]), np.log10(tw[-1]), 81)
                nind = np.maximum(1.0, np.diff(edges)[:len(tb3)] * w / np.pi)
                err = rb3 / np.sqrt(R * nind)
                tmax = 0.2 * 2 * np.pi * rhov.max()
                tth[v, iw] = first_time_within(tb3, rb3, err, 0.1, tmax, tlo=2 / d["sigma"])
                line += f"{names[v]} t_Th={'<=' if tth[v, iw] < 0 else ''}{abs(tth[v, iw]):.2f}  "
            print(line)
            # scale-mode prediction for raw - fixed (windowed)
            YF = d["Y"][1, iw]; dY = d["YF_Efp"][iw] - 1j * tw * d["YF_Ef"][iw]
            pr = np.var(d["s"]) * np.abs(dY) ** 2
            diff = (d["Ysq"][0, iw] - np.abs(d["Y"][0, iw]) ** 2) - (d["Ysq"][1, iw] - np.abs(YF) ** 2)
            sel = (tw > 1.0 / w) & (pr > 0.05 * Kw)
            if sel.any():                      # first contiguous run only (late-time noise floor of <Y_F'> excluded)
                i0 = np.argmax(sel); i1 = i0 + (np.argmin(sel[i0:]) if not sel[i0:].all() else len(sel) - i0)
                sel = np.zeros_like(sel); sel[i0:i1] = True
            if sel.sum() > 3:
                print(f"     scale-mode check (raw-fixed)/prediction where it matters: {np.sum(diff[sel])/np.sum(pr[sel]):.3f} "
                      f"over t in [{tw[sel].min():.1f},{tw[sel].max():.1f}]")
            # predicted Thouless time from the scale mode alone (10% of the ramp)
            Kw1 = kpred(tw, *density(d, 1), cls, np.exp(-density(d, 1)[0] ** 2 / w ** 2), 1, wwin=w)
            bigm = pr > 0.1 * Kw1
            i0 = np.argmax(tw > 0.5 / w)                     # last time of the first contiguous run after t ~ 1/w
            run = np.where(~bigm[i0:])[0]
            tpred = tw[i0 + run[0] - 1] if (len(run) and run[0] > 0) else np.nan
            Meff = M if not tag else 2 / np.var(d["s"] ** 2)      # sparse: var(s^2) = (3-p)/(pM)
            tgm = tth_gauss(D // dfac, Meff, d['sigma'], w, {'GOE': 1, 'GUE': 2, 'GSE': 4}[cls])
            print(f"     predicted t_Th(scale mode = 10% of ramp) = {tpred:.2f};  Gaussian-density model: {tgm:.2f}")
            fmt = lambda x: (f"$\\le{abs(x):.1f}$" if x < 0 else f"${x:.1f}$")
            T3.append(f"{Nt} & {w/d['sigma']:.2f} & " + " & ".join(fmt(x) for x in tth[:3, iw]) + f" & ${tpred:.1f}$ & ${tgm:.1f}$\\\\")
        T1.append(f"{Nt} & {cls} & {R} & ${dEm:.3f}$ & ${tx:.1f}$ & ${tdip:.1f}$ & ${gdip*D:.3f}$ & ${t50:.0f}$ & ${t50p:.0f}$ & ${t90:.0f}$ & ${t90p:.0f}$ & "
                  f"${tH:.0f}$ & ${r_lin:.3f}$ & ${r_pred:.3f}$ & ${r_full:.3f}$\\\\")
        T2.append(f"{Nt} & ${tdipb:.1f}$ & ${gbb[idb]/platb:.3f}$ & ${t90b:.0f}$ & ${t90bp:.0f}$ & ${rb:.3f}$\\\\")
        summ[Nt] = dict(tx=tx, tdip=tdip, gdip=gdip, t90=t90, t90p=t90p, tH=tH, a=a_data, cN=cN, dE=dEm, r_lin=r_lin,
                       r_pred=r_pred, r_full=r_full, r_full2=r_full2, tdipb=tdipb, t90b=t90b, t90bp=t90bp, rb=rb, tth=tth)
        print("-" * 100)
    print("TABLE 1 (beta=0): N & class & R & dE & t_dip & g_dip D & t50 data & t50 pred & t90 data & t90 pred & 2 pi rho_max & conn/lin & conn/Kloc & full/(4 t dE/2pi)")
    print("\n".join(T1))
    print("TABLE 2 (beta=5): N & t_dip & g_dip/plateau & t90 data & t90 pred & conn/Kloc")
    print("\n".join(T2))
    print("TABLE 3 (Thouless): N & w/sigma & raw & fixed & m1-4 & scale-mode pred & Gaussian model")
    print("\n".join(T3))
    np.savez("../figures/data_c_sffsyk_summary.npz", **{f"N{N}_{k}": v for N in summ for k, v in summ[N].items()})
