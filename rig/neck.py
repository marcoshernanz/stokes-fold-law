"""Part H, the neck  A = {xi0 < xi < xi1}  (paper, Section 5.3 and Appendix A).

hper = a eta + G+ * F on (0, inf) (Mellin convolution), F = eps hper + lam s rhot - a (s|D|eta - c0 eta),
eps = V sin u - c0 = C/3 - z - c0.  For xi in A the sources in A and in B = {xi > xi1} are bounded with the monotone
majorant of G+,

    g(r) = sum_k c_k r^(P_k)  (r < 1),      2/omega + sum_k c_k r^(-P_k)  (r > 1),

and those of the conjugate kernel Gc by (c0/P_1) sum_k c_k r^(+-P_k) and 2 c0/(omega kappa) (r > 1).  All sums are
taken over the cells of the reference wave with |eps| inflated by the radii of the tube; for a < a_ref the neck is
longer: the rows and sources on the two sides of the neck point are farther apart (the majorant is monotone),
and the flat part of the neck adds the terms `flat`.

The same sums with varrho = q cos(theta) sin(u) in place of |eps| give the constants k of the source lam varrho.

    python rig/neck.py N R0 u1 [tag]
"""
import json, math, os, sys
import numpy as np
from flint import arb, ctx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rowsum as rs
import tube as tu
import mellin as ml
from tube import up, lo, P1, P2

HERE = os.path.dirname(os.path.abspath(__file__))


def neck(N, R0, u1, verbose=True):
    M = tu.Majorants(N)
    T = M.T
    pr = tu.fl_up
    TC = json.load(open(os.path.join(HERE, '..', 'data', 'tube_%d.json' % N)))
    DC = json.load(open(os.path.join(HERE, '..', 'data', 'deriv_%d.json' % N)))
    rw = tu.jup(TC['radius']); dz = tu.jup(DC['delta_z']); ep = tu.jup(DC['ep'])
    a = T.a; E = T.E; jc = M.jc
    c0 = 1 / arb(3).sqrt()
    J1 = max(j for j in range(1, jc) if (T.u[j] / a).upper() <= R0)
    j1 = min(j for j in range(jc, N) if T.u[j].lower() >= u1)
    MM = ml.Mellin()
    K = MM.J
    om = MM.omega; kap = MM.kappa
    # ---- |eps| on the cells J1 .. N-1, for all a <= a_ref
    dth2 = up(2.002 * rw); dzz2 = up(2.002 * dz + ep); nuA2 = up(1.01 * M.cA * dth2)
    assert nuA2 < arb('1e-6') and up((M.thmax + 2 * tu.ex(tu.DELTA)).tan()) + dth2 < arb('0.6')     # transfer lemma
    epsu = [arb(0)] * N
    for j in range(J1, N):
        Cj = T.C[j] * (1 + arb(0, (0.6 * dth2 + 1.01 * nuA2).upper()))
        ez = T.zl[j] + arb(0, dzz2.upper())
        epsu[j] = up(abs(Cj / 3 - ez - c0))
    l = [None] + [E[j].log() for j in range(1, N)]
    dl = T.dl
    rowsA = list(range(J1, j1))
    lmid = l[jc]
    tailk = up(MM.tail_c_over_P)
    ScP = up(MM.sum_c_over_P)
    Ge = MM.Gp_small((-arb(1)).exp())
    P1r = lo(MM.P[0])
    ep_all = []; em_all = []
    for k in range(K):
        P = MM.P[k]
        ep_ = [None] * (N + 1); em_ = [None] * (N + 1)
        for j in range(J1, N):
            ep_[j] = (P * (l[j] - lmid)).exp(); em_[j] = 1 / ep_[j]
        em_[N] = arb(0)
        ep_all.append(ep_); em_all.append(em_)

    def consts(epsu):
        """Row sums of the majorants against the cell weights epsu (cells J1 .. N-1)."""
        Lflat = [arb(0)] * (N + 1)
        acc = arb(0)
        for j in range(J1, N - 1):
            acc += epsu[j] * dl[j]
            Lflat[j] = acc
        Rexp_A = {i: arb(0) for i in rowsA}; Rexp_B = {i: arb(0) for i in rowsA}; Lexp = {i: arb(0) for i in rowsA}
        for k in range(K):
            P = MM.P[k]; ck = MM.c[k] / P
            ep_ = ep_all[k]; em_ = em_all[k]
            suf = [arb(0)] * (N + 2); sufB = [arb(0)] * (N + 2)
            for j in range(N - 1, J1 - 1, -1):
                t = epsu[j] * (em_[j] - em_[j + 1])
                suf[j] = suf[j + 1] + (t if j < j1 else 0)
                sufB[j] = sufB[j + 1] + (t if j >= j1 else 0)
            pre = [arb(0)] * (N + 2)
            for j in range(J1, j1 + 2):
                pre[j] = (pre[j - 1] if j > J1 else arb(0)) + epsu[j] * (ep_[j + 1] - ep_[j])
            for i in rowsA:
                if i + 2 <= N - 1:
                    Rexp_A[i] += ck * ep_[i + 1] * suf[i + 2]
                    Rexp_B[i] += ck * ep_[i + 1] * sufB[i + 2]
                if i - 2 >= J1:
                    Lexp[i] += ck * em_[i] * pre[i - 2]
        eps_supA = max(epsu[j] for j in range(J1, j1 + 2)); eps_supB = max(epsu[j] for j in range(j1, N))
        best = dict(gA=arb(0), gAB=arb(0), gcA=arb(0), gcAB=arb(0))
        rowv = {}
        for i in rowsA:
            near_cells = [j for j in (i - 1, i, i + 1) if J1 <= j <= N - 1]
            W = sum((dl[j] for j in near_cells if j < N - 1), arb(0))
            en = max(epsu[j] for j in near_cells)
            nearexp = up(en * 2 * MM.int_exp(arb(0), W))
            nearflat = up(en * W)
            Lf = (Lflat[i - 2] if i - 2 >= J1 else arb(0))
            Le = up(Lexp[i] + eps_supA * tailk); ReA = up(Rexp_A[i] + eps_supA * tailk); ReB = up(Rexp_B[i] + eps_supB * tailk)
            nearB = nearexp if i + 1 >= j1 else arb(0)
            gA = 2 / om * (Lf + nearflat) + Le + ReA + nearexp
            gAB = ReB + nearB
            gcA = 2 * c0 / (om * kap) * (Lf + nearflat) + c0 / P1r * (Le + ReA + nearexp)
            gcAB = c0 / P1r * (ReB + nearB)
            rowv[i] = (up(2 / om * (Lf + nearflat) + Le + nearexp), up(ReA + nearexp), up(gA), up(gAB), up(gcA), up(gcAB),
                       up(2 * c0 / (om * kap) * (Lf + nearflat) + c0 / P1r * (Le + nearexp)), up(c0 / P1r * (ReA + nearexp)))
            for key, v in (('gA', gA), ('gAB', gAB), ('gcA', gcA), ('gcAB', gcAB)):
                best[key] = max(best[key], up(v))
        return best, rowv, Lflat, eps_supA, eps_supB

    best, rowv, Lflat, eps_supA, eps_supB = consts(epsu)
    # ---- the flat part of the neck (a < a_ref): rows there see the inner tail as the row jc does and the outer part
    # as the row jc - 1 does;  |eps| <= sup_flat there, with int |eps| dl <= L1_flat
    d_flat = up(1.001 * (dz + 6.5 * rw))
    sup_flat = up(2 * d_flat + 0.59 * (M.beta1 + 2 * M.Ec2))
    L1_flat = up(d_flat * (1 / tu.ex(P1) + 1 / tu.ex(P2)) + 0.59 * (M.beta1 + M.Ec2))
    flat_g = up(sup_flat * 2 * ScP + (2 / om + Ge) * L1_flat)
    flat_gc = up(c0 / P1r * sup_flat * 2 * ScP + (2 * c0 / (om * kap) + c0 / P1r * Ge) * L1_flat)
    gA_flat = up(rowv[jc][0] + rowv[jc - 1][1]); gAB_flat = rowv[jc - 1][3]
    gA = up(max(best['gA'], up(gA_flat)) + flat_g); gAB = max(best['gAB'], gAB_flat)
    gcA = up(max(best['gcA'], up(rowv[jc][6] + rowv[jc - 1][7])) + flat_gc); gcAB = max(best['gcAB'], rowv[jc - 1][5])
    L1A = up(Lflat[j1 - 1] + L1_flat)
    # ---- the source lam * varrho, varrho = q cos(theta) sin u  (smaller for a < a_ref at the same inner position)
    rhou = [arb(0)] * N
    for j in range(J1, N):
        rhou[j] = up((T.A[j] * (1 + arb(0, nuA2.upper()))) ** (arb(1) / 3) * abs((T.th[j] + arb(0, dth2.upper())).cos()) * rs.hull(T.u[j], T.u[j + 1]).sin())
    bestr, rowr, Lr, r_supA, r_supB = consts(rhou)
    rho_c = up(2 * (T.Ae[jc] * (1 + nuA2)) ** (arb(1) / 3) * 2 * M.Ec)            # varrho on the flat part and its integral there
    rho_I = up((T.Ae[J1] * (1 + nuA2)) ** (arb(1) / 3) * T.u[J1])                # int_I varrho dl
    assert rho_c < 1e-12 and rho_I < 1e-12
    small = up((2 / om + 2 * ScP + Ge) * (2 * rho_c + rho_I))
    kA = up(max(bestr['gA'], up(rowr[jc][0] + rowr[jc - 1][1])) + small); kAB = max(bestr['gAB'], rowr[jc - 1][3])
    kcA = up(max(bestr['gcA'], up(rowr[jc][6] + rowr[jc - 1][7])) + small); kcAB = max(bestr['gcAB'], rowr[jc - 1][5])
    intA_rho = up(Lr[j1 - 1])
    res = dict(N=N, R0=R0, u1=u1, J1=J1, j1=j1, u1_actual=float(T.u[j1].mid()), u1_lo=tu.fl_lo(T.u[j1]), gamma_A=pr(gA), gamma_AB=pr(gAB), gammac_A=pr(gcA), gammac_AB=pr(gcAB),
               k_A=pr(kA), k_AB=pr(kAB), kc_A=pr(kcA), kc_AB=pr(kcAB), int_A_rho=pr(intA_rho),
               L1_eps_in=pr(Lflat[jc - 1]), sup_eps_in=pr(max(epsu[j] for j in range(J1, jc + 1))), jc=jc,
               row_c=[pr(rowv[jc][0]), pr(rowv[jc][1]), pr(rowv[jc][3])], rowr_c=[pr(rowr[jc][0]), pr(rowr[jc][1]), pr(rowr[jc][3])],
               rho_small=pr(2 * rho_c + rho_I),
               L1_eps_A=pr(L1A), sup_eps_A=pr(eps_supA), sup_eps_B=pr(eps_supB), flat_g=pr(flat_g), flat_gc=pr(flat_gc), L1_flat=pr(L1_flat), sup_flat=pr(sup_flat),
               two_over_omega=pr(2 / om), amp_c=pr(2 * c0 / (om * kap)), sum_c_over_P=pr(ScP), P1=float(P1r.mid()))
    if verbose:
        print('neck: cells %d .. %d (u from %.4g a to %.4f);  int_A |eps| dl <= %.5f, sup_A |eps| <= %.5f, sup_B |eps| <= %.4f' % (
            J1, j1 - 1, float((T.u[J1] / a).mid()), res['u1_actual'], pr(L1A), pr(eps_supA), pr(eps_supB)))
        print('flat part (a < a_ref): sup |eps| <= %.3e, int |eps| dl <= %.3e, contributes <= %.3e' % (pr(sup_flat), pr(L1_flat), pr(flat_g)))
        print('gamma_A <= %.5f   gamma_AB <= %.5f   (conjugate kernel: %.5f, %.5f)' % (pr(gA), pr(gAB), pr(gcA), pr(gcAB)))
        print('source varrho:  k_A <= %.5f   k_AB <= %.5f   (conjugate kernel: %.5f, %.5f);  int_A varrho dl <= %.5f' % (pr(kA), pr(kAB), pr(kcA), pr(kcAB), pr(intA_rho)))
    return res


if __name__ == '__main__':
    N = int(sys.argv[1]); R0 = float(sys.argv[2]); u1 = float(sys.argv[3])
    tag = '_' + sys.argv[4] if len(sys.argv) > 4 else ''
    ctx.prec = rs.PREC
    res = neck(N, R0, u1)
    with open(os.path.join(HERE, '..', 'data', 'neck_%d%s.json' % (N, tag)), 'w') as f:
        json.dump(res, f, indent=1)
