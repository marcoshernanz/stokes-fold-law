"""Part T, derivatives: z_a = d_l theta_a for all a <= a_ref (paper, Section 3.3 and the proof of Theorem 1).

    (1 - D_a) z_a = KK[F_a b_a],   b = a/A - (1 - cos u) + (1/A) int_0^u sin(theta) (1 - cos u') du'.

Z_tau := z_0(l + tau) (l <= lc - tau), 0 (neck), z_0(l) (l >= lc), z_0 the derivative of the reference wave.
Result:  |z_a - Z_tau| <= delta_z om_tau.

    python rig/deriv.py N weights     adds the column weights zin, zout, zLs to data/colw_N.pkl
    python rig/rowsum.py N 0,0.6
    python rig/deriv.py N final
"""
import json, math, os, pickle, sys
import numpy as np
from flint import arb, ctx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rowsum as rs
import tube as tb
from tube import up, lo, fl_up, P1, P2

HERE = os.path.dirname(os.path.abspath(__file__))


def apriori(M, TC):
    """Crude bounds valid for the reference wave and for every solution in the tube:
    Z0 >= sup |z|, G0 >= sup |d_l F|, Z1 >= sup |d_l z|;  and the Landau bound for e' = z_0 - d_l thetabar."""
    T, N = M.T, M.N
    pi = arb.pi()
    lips, eta_t, nu_t, dF_t = tb.tube_lip(M, 2 * tb.ex(tb.DELTA))
    Fm = M.Fmax1 + dF_t
    Cm = M.C1 * (1 + nu_t)
    Z0 = pi / 6 * arb('2.001') * Fm / (1 - arb(TC['kappa_sup']))
    G0 = Cm * Z0 + (1 + Fm) * Fm
    LC = Cm * (1 + Fm) + Fm * Z0
    L3 = (1 + G0) * Fm + (1 + Fm) * G0
    k1 = ((arb(1).exp() + 1) / (arb(1).exp() - 1)).log()                 # k(1) = log coth(1/2)
    cz = 4 * (arb(2).log() + 1 + arb('1.0871')) / (3 * pi)              # 1.1812
    Z1 = (2 * G0 * k1 + cz * Cm * G0 + 2 * (Z0 * LC + L3)) / (3 * pi)
    einf = max(up(T.eth[j]) for j in range(N))
    zllmax = max(up(abs(T.zll[j])) for j in range(N))
    ep = up((2 * einf * (Z1 + zllmax)).sqrt())
    return dict(Z0=up(Z0), G0=up(G0), Z1=up(Z1), einf=einf, zllmax=zllmax, ep=ep, Fm=up(Fm), Cm=up(Cm))


def z_majorants(M, AP):
    T, N, jc = M.T, M.N, M.jc
    E = T.E
    zc = [up(abs(T.zl[j])) + AP['ep'] for j in range(N)]                 # |z_0| on the cells
    p1 = tb.ex(P1); p2 = tb.ex(P2)
    zin = [arb(0)] * N; zout = [arb(0)] * N; zLs = [arb(0)] * N
    m = arb(0)
    for j in range(jc, N):
        m = max(m, zc[j]); zin[j] = 2 * m
    m = arb(0)
    for j in range(jc - 1, -1, -1):
        m = max(m, zc[j]); zout[j] = 2 * m
    # z_L#(m0) = sup_{m0 <= m' <= lc} |z_0(m')| exp(p1 (m' - m0))
    Mx = arb(0)
    for j in range(jc - 1, 0, -1):
        Mx = max(Mx, up(zc[j] * E[j + 1] ** p1))
        zLs[j] = up(Mx / E[j] ** p1)
    Mx = max(Mx, up(zc[0] * E[1] ** p1))
    zLs[0] = up(Mx / E[1] ** p1 * (1 + E[1] ** 2) / (1 - p1))
    ZRb = max(up(zc[j] * (M.Ec / E[j]) ** p2) for j in range(jc, N))
    ZLb = max(up(zc[j] * (E[j + 1] / M.Ec) ** p1) for j in range(0, jc))
    return dict(zc=zc, zin=zin, zout=zout, zLs=zLs, ZRb=ZRb, ZLb=ZLb, Z0p=max(zc))


if __name__ == '__main__':
    N = int(sys.argv[1]); mode = sys.argv[2]
    M = tb.Majorants(N)
    T = M.T; jc = M.jc
    pr = tb.fl_up
    col = tb.load_cols(N)
    TC = tb.tube_constants(M, col, verbose=False)
    AP = apriori(M, TC)
    ZM = z_majorants(M, AP)
    print('a priori: sup|z| <= %.3f, sup|d_l F| <= %.3f, sup|d_l z| <= %.2f;  sup|theta0 - thetabar| <= %.2e, sup|d_l^2 thetabar| <= %.3f' % tuple(pr(AP[k]) for k in ('Z0', 'G0', 'Z1', 'einf', 'zllmax')))
    print('|z_0 - d_l thetabar| <= %.3e (Landau);  sup|z_0| <= %.5f;  ZRb = %.3e, ZLb = %.3e' % (pr(AP['ep']), pr(ZM['Z0p']), pr(ZM['ZRb']), pr(ZM['ZLb'])))
    path = os.path.join(HERE, '..', 'data', 'colw_%d.pkl' % N)
    if mode == 'weights':
        with open(path, 'rb') as f:
            cw = pickle.load(f)
        for k in ('zin', 'zout', 'zLs'):
            cw[k] = [fl_up(x) for x in ZM[k]]
        with open(path, 'wb') as f:
            pickle.dump(cw, f)
        print('column weights zin, zout, zLs added')
        sys.exit(0)
    # ---- final
    pi3 = 3 * arb.pi()
    rw = float(tb.jup(TC['radius']).upper())
    FL = 1 + 1e-12            # covers the rounding of the few float operations below (all terms are positive)
    lips_d, eta_d, nu_t, dF_t = tb.tube_lip(M, 2 * rw)
    Fm = M.Fmax1 + dF_t
    E = T.E
    Z0p = ZM['Z0p']
    sig = [up(T.a / lo(T.A[j])) for j in range(N)]                       # a0/A0 on the cells
    sigc = up(T.a / M.Ac) * (1 + 3 * M.beta)
    sigb = [sig[j] if j < jc else sigc for j in range(N)]
    e2 = [up(min(2 * E[j + 1] ** 2, arb(2))) if j < N - 1 else arb(2) for j in range(N)]
    capb = arb('4.01') * Fm
    nu_o = 1.01 * M.beta + nu_t
    db_o = 2.01 * sigc + 2 * nu_o + 4 * arb(rw) * M.cA + 2 * M.Ec2 * M.cA
    psi = {}
    for name in ('in', 'neck', 'out'):
        c = M.cls[name]
        out = []
        for j in range(N):
            ph = c['phi'][j] + dF_t
            if name == 'in' and j < jc:
                v = ph * (sig[j] + e2[j]) + Fm * (sig[j] * (c['nu'][j] + nu_t * (1 + c['nu'][j])) + 4 * e2[j])
            elif name == 'out' and j >= jc:
                v = ph * 2.01 + Fm * db_o
            else:
                v = ph * (sigb[j] + e2[j]) + Fm * (2.01 * sigb[j] + 4 * e2[j])
            out.append(up(min(v, capb)))
        psi[name] = out
    # inner and outer rows
    worst = {}
    for name, case in (('in', tb.CASES[0]), ('out', tb.CASES[5])):
        rows = tb.case_rows(M, col, *case[1:])
        ks = M.ksum(psi[name], 0.0)
        zcol = col[(0.0, 'zin' if name == 'in' else 'zout')]
        best = (0, None)
        for i in tb.rows_of(M, name):
            t0, t1, far, t2, loc = rows[i]
            dD = t1 + 2 * far + t2 + loc + eta_d * (t0 + t1 + far + t2 + loc) + max(lips_d)
            extra = (psi['out'][N - 1] * arb.pi() ** 2 / 2) if name == 'out' else arb(0)
            sb = pr((tb.at(M, ks, i, extra, psi[name]) + 3.58 * M.window_sup(psi[name], i)) / pi3)
            tot = sb + zcol[i] + 3 * pr(Z0p) * dD
            if tot > best[0]:
                best = (tot, (i, sb, zcol[i], dD))
        worst[name] = best
        print('%-5s rows: |src| <= %.3e at row %d (KK[beta] %.2e, column term %.2e, int|D_a - D_0| %.2e)' % ((name, best[0]) + best[1]))
    # neck rows
    bL = [Fm * (sig[j] * (1 + nu_t + 3 * M.Ec2) + 4 * M.Ec2) for j in range(N)]
    bR = [Fm * min(arb(2), 1.01 * sigc + e2[j]) for j in range(N)]
    eLb, eRb = tb.neck_decay(M, bL, arb(0), bR, arb(0))
    eLb = (eLb + 1.01 * 6.82 * Fm * sigc) / pi3
    eRb = (eRb + 72 * M.Ec2 * Fm) / pi3
    rows = tb.case_rows(M, col, *tb.CASES[1][1:])
    dDW = 0.0
    for i in (jc - 1, jc):
        t0, t1, far, t2, loc = rows[i]
        dDW = max(dDW, t1 + 2 * far + t2 + loc + eta_d * (t0 + t1 + far + t2 + loc) + lips_d[1])
    czL = max(col[(0.0, 'zLs')][jc - 1], col[(0.0, 'zLs')][jc])
    lips, eta_t, _, _ = tb.tube_lip(M, 2 * tb.ex(tb.DELTA))
    kon = (1 + eta_t) * TC['cases'][tb.CASES[4][0]] + max(lips)
    nL = pr(eLb) + czL + pr(ZM['ZLb']) * dDW
    nR = pr(eRb) + pr(ZM['ZRb']) * kon
    print('neck  rows: |src| <= %.3e exp(-%g t) + %.3e exp(-%g t\')   (KK[beta]: %.2e, %.2e;  D Z: %.2e + %.2e, %.2e)' % (nL, P1, nR, P2, pr(eLb), pr(eRb), czL, pr(ZM['ZLb']) * dDW, pr(ZM['ZRb']) * kon))
    eps_z = max(worst['in'][0], worst['out'][0], nL, nR) * FL
    dz = eps_z / (1 - float(tb.jup(TC['kappa_w']).upper())) * FL
    print('|z_a - Z_tau| <= delta_z om_tau,  delta_z = %.3e / (1 - %.6f) = %.3e' % (eps_z, TC['kappa_w'], dz))
    # ---- w_a = a d(theta)/da + d_l theta:  (1 - D_a) w = rho,  |rho| <= cr min(E, 1)^P2,  weight min(E, 1)^P2
    rows7 = tb.case_rows(M, col, 'out', P2, (P2, None), (P2, 'out'), False)
    k7 = max(sum(v) for v in rows7.values())
    khat = ((1 + eta_t) * max(TC['cases'][tb.CASES[3][0]], TC['cases'][tb.CASES[4][0]], k7) + max(lips)) * FL
    p2 = tb.ex(P2)
    cr = pr(max(arb('2.002') * AP['Fm'] * (arb.pi() / p2) * (arb.pi() * p2 / 2).tan() / pi3, arb.pi() / 6 * arb('2.002') * AP['Fm']))
    Cw = cr / (1 - khat) * FL
    print('weight min(E,1)^%g: outer rows %.6f, norm of D_a <= %.6f;  |rho_a| <= %.4f min(E,1)^%g;  |w_a| <= %.3f min(E,1)^%g' % (P2, k7, khat, cr, P2, Cw, P2))
    # ---- v_a = a d(theta)/da:  (1 - D_a) v = r = -KK[a F/A],  norm with the weight om_in alone
    kin = ((1 + eta_t) * max(TC['cases'][tb.CASES[k][0]] for k in (0, 1, 2)) + max(lips)) * FL
    sv = [AP['Fm'] * sig[j] * (1 + nu_t + 3 * M.Ec2) for j in range(N)]
    eLr, _ = tb.neck_decay(M, sv, arb(0), [arb(0)] * N, arb(0))
    eLr = pr((eLr + 1.01 * 6.82 * AP['Fm'] * sigc + arb.pi() ** 2 / 2 * 1.01 * AP['Fm'] * sigc) / pi3)
    rin = pr(arb.pi() / 6 * 1.001 * AP['Fm'])
    Cv = max(rin, eLr) / (1 - kin) * FL
    print('weight om_in: norm of D_a <= %.6f;  |r_a| <= %.4f (inner rows), %.3e om_in (neck and outer rows);  |v_a| <= %.3f om_in' % (kin, rin, eLr, Cv))
    # ---- maximum of theta_a and of the limit of theta_a(l - tau): within the radius of the maximum of theta0
    # |theta_a - P_tau| <= rw om_tau, and om_tau <= 1 + (E/Ec)^P2 on the inner part (reference coordinates), <= 2 elsewhere
    def omj(j):
        return (1 + (E[j + 1] / M.Ec) ** tb.ex(P2)) if j < M.jc else arb(2)
    jmax = max(range(N), key=lambda j: float(lo(T.th[j]).lower()))
    tmax_hi = max(up(T.th[j] + rw * omj(j)) for j in range(N))
    tmax_lo = lo(T.th[jmax] - rw * omj(jmax))
    deg = 180 / arb.pi()
    print('max theta0 in [%.9f, %.9f] rad;  max of theta_a, a <= a_ref (and of the inner solution): [%.7f, %.7f] degrees' % (
        float(lo(max(lo(T.th[j]) for j in range(N))).lower()), pr(max(up(T.th[j]) for j in range(N))), float((tmax_lo * deg).lower()), pr(tmax_hi * deg)))
    with open(os.path.join(HERE, '..', 'data', 'deriv_%d.json' % N), 'w') as f:
        json.dump(dict(N=N, Z0=pr(AP['Z0']), Z1=pr(AP['Z1']), ep=pr(AP['ep']), einf=pr(AP['einf']), zllmax=pr(AP['zllmax']), Z0p=pr(Z0p), eps_z=eps_z, delta_z=dz, radius=rw, kappa_hat=khat, Cw=Cw,
                       kappa_in=kin, Cv=Cv, theta_max_deg=[tb.fl_lo(tmax_lo * deg), pr(tmax_hi * deg)]), f, indent=1)
