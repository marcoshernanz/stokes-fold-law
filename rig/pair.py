"""Part L: Green's identity for two waves a, b <= a_ref (paper, Section 6.1).

With lamh_a = Ldot_a / (2 pi a), q_a = (1/a) int_0^pi rho_a hper_a du and the cut at the neck point l_c:

    lamh_a q_b - lamh_b q_a = (2/omega) |m_a| |m_b| sin(kappa log(a/b) + phi_b - phi_a) + err(a, b),     |err| <= e0,

where m_a = |m_a| exp(i phi_a) = (a/a_ref)^(i kappa) M_a(l_c)/a is the moment of the source of the neck representation
below the cut.  This script computes, for all a, b <= a_ref:

    the set of the moments:  m_a in (box of rig/inner.py) + disc(n_A),
    e0 = e_W + e_theta + e_C + e_lam:
        e_W      higher modes of the Wronskian on the half circle and the part of eta,
        e_theta  int_{l > l_c} (z_b - z_a) hper_a hper_b dl after one integration by parts
                 (total variation of hper on dyadic blocks, from hper' = -H[V hper + lam rho]),
        e_C      int_{l > l_c} (C_b - C_a)/3 hper_a hper_b dl,
        e_lam    the differences of varrho in the two fluxes,
    and the consequences: s0 = e0 omega / (2 min|m|^2), alpha0 = arcsin(s0), the width of the phases of m, and
    the interval of kappa log(a_n / a_{n+1}) for consecutive folds.

    python rig/pair.py N
"""
import json, math, os, sys
from flint import arb, ctx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rowsum as rs
import tube as tu
import mellin as ml
import inner as inn
from tube import up, lo

HERE = os.path.dirname(os.path.abspath(__file__))


def pair(N, verbose=True):
    M = tu.Majorants(N)
    T = M.T
    pr = tu.fl_up
    ld = lambda name: json.load(open(os.path.join(HERE, '..', 'data', name % N)))
    RI = inn.finest(N); NK = ld('neck_%d_border.json'); OU = ld('outer_%d_border.json'); GE = ld('general_%d.json')
    TC = ld('tube_%d.json'); DC = ld('deriv_%d.json')
    rw = tu.jup(TC['radius'])
    MM = ml.Mellin()
    om = MM.omega; kap = MM.kappa; c1m = lo(MM.c[0]); ScP = up(MM.sum_c_over_P)
    c0 = 1 / arb(3).sqrt(); pi = arb.pi()
    jc = M.jc; j1 = NK['j1']; J1 = NK['J1']
    assert NK['jc'] == jc and OU['j1'] == j1
    XD = tu.jup(GE['X_D']); XB = tu.jup(GE['X_B']); Yh = tu.jup(GE['Yh']); Lam = tu.jup(GE['Lam'])
    RBhi = tu.jup(OU['R_B'][1]); mass = tu.jup(OU['mass'])
    rr0 = tu.jlo(RI['xi0_over_a'][0])
    c_tail = up((1 + c0 / rr0) / rr0)
    tiny = arb(1e-10)
    rho_small = tu.jup(NK['rho_small']); u1lo = tu.jlo(NK['u1_lo'])
    assert XB >= XD          # a block that straddles u1 is bounded with XB
    assert Lam * rho_small < tiny / 4 and Lam < 1e6
    dth2 = up(2.002 * rw); nuA2 = up(1.01 * M.cA * dth2)

    # ---- the moments below the cut
    nA = up(XD * (tu.jup(NK['L1_eps_in']) + tu.jup(NK['L1_flat'])) + c_tail + tiny)
    re = rs.hull(tu.jlo(RI['M_re'][0]), tu.jup(RI['M_re'][1])) + arb(0, nA.upper())
    im = rs.hull(tu.jlo(RI['M_im'][0]), tu.jup(RI['M_im'][1])) + arb(0, nA.upper())
    assert re > 0 and im > 0
    relo = lo(re); rehi = up(re); imlo = lo(im); imhi = up(im)
    m_lo = lo((relo ** 2 + imlo ** 2).sqrt()); m_hi = up((rehi ** 2 + imhi ** 2).sqrt())
    ph_lo = lo((imlo / rehi).atan()); ph_hi = up((imhi / relo).atan())
    dphi = up(ph_hi - ph_lo)

    # ---- e_W: modes j >= 1 at the cut.  rowexp >= (1/a) int g(xi_c/s) |F_a| ds/s  (the full row sum is used)
    rc = NK['row_c']; rrc = NK['rowr_c']
    rowexp = up(XD * (tu.jup(rc[0]) + tu.jup(rc[1]) + tu.jup(NK['flat_g'])) + XB * tu.jup(rc[2]) + Lam * (tu.jup(rrc[0]) + tu.jup(rrc[1]) + tu.jup(rrc[2]))
                + tu.jup(RI['RemI']) + (2 / om + 2 * ScP) * c_tail + tiny)
    Fsup = up((XB + XD) * (c0 + M.Cmax / 3 + tu.jup(DC['Z0'])) + Lam * 2 + 2)                         # sup |F|/a, crude
    # eta on the half circle of radius xi_c >= rr0 a (in fact much larger): |eta|, |d_t eta| <= 1.01 a / xi_c
    eta_c = up(1.27 * T.a / M.Ec)                                                                  # sqrt(pi/2) sup, L2 on the quarter circle
    n_psi = up(((2 / (om * kap)) * m_hi ** 2).sqrt() + (rowexp ** 2 / c1m).sqrt() + 2 * eta_c)        # L2 norm of hper/a on the half circle
    n_dpsi = up(((2 * kap / om) * m_hi ** 2).sqrt() + (Fsup * rowexp).sqrt() + 2 * eta_c)             # and of its t-derivative
    eW = up(rowexp ** 2 / c1m + 2 * 2 * eta_c * (n_psi + n_dpsi))

    # ---- cells beyond the cut: |w|, varrho, V
    L = tu.jup(OU['L']); what = tu.jup(OU['what'])
    dzz2 = up(2.002 * tu.jup(DC['delta_z']) + tu.jup(DC['ep']))
    relC = up((0.6 * dth2 + 1.01 * nuA2) * 1.001)
    Xc = lambda j: XD if j < j1 else XB
    f2 = [arb(0)] * N           # sup of ((|V| X + Lam rho) )^2 on the cell, times du
    eC = arb(0)
    rho_int = arb(0)            # int over the cells of varrho |hper|/a dl
    for j in range(jc, N):
        ucell = rs.hull(T.u[j], T.u[j + 1])
        qj = up((T.A[j] * (1 + arb(0, nuA2.upper()))) ** (arb(1) / 3))
        if j < N - 1 and not (T.E[j].log().lower() >= L + 1e-9):
            wj = up(abs(T.C[j] * (1 + arb(0, relC.upper())) / 3 - (T.zl[j] + arb(0, dzz2.upper()))))
            Vj = up(wj / lo(ucell.sin()))
        else:
            Vj = up(what * (1 + 1 / lo(T.E[j]) ** 2) / 2)
        f2[j] = up((Vj * Xc(j) + Lam * qj) ** 2 * T.du[j])
        rho_int += qj * Xc(j) * T.du[j]
        if j < N - 1:
            eC += 2 * up(abs(T.C[j])) * relC / 3 * Xc(j) ** 2 * T.dl[j]
        else:
            eC += 2 * (2 / (lo(T.A[j]) * (1 - nuA2) * lo(T.E[j]))) * relC / 3 * XB ** 2 * 1.01
    eC = up(eC)
    Sf = [arb(0)] * (N + 1)
    for j in range(N - 1, jc - 1, -1):
        Sf[j] = Sf[j + 1] + f2[j]
    # below the cut, down to u_c/2 (neck of the wave a):  |V| <= (c0 + sup |eps|)/sin u
    uc = T.u[jc]
    Vlow = up((XD * (c0 + tu.jup(NK['sup_eps_A'])) * 1.001 + tiny) ** 2 * (2 / uc - 1 / uc))
    YB = up(Yh + XB * mass + Lam * RBhi)                                       # sup_B |Y|/a
    # ---- total variation of hper/a on the blocks [p, 2p], p = u_c 2^k
    tv_sum = arb(0); blocks = []
    p = uc; k = 0
    while p < pi:
        top = min(2 * p, pi) if 2 * p < 3 else pi
        rho = p / 2
        cand = [j for j in range(jc, N) if T.u[j] <= rho]
        jr = max(cand) if cand else jc                                             # cells from jr on cover u > rho (rho = u_c for k = 1)
        assert k <= 1 or cand
        S2 = up(Sf[jr] + (Vlow if k == 0 else arb(0)))
        Ysup = Yh if up(rho) <= u1lo else YB
        rmax = up((rho / 2).sin() / (p / 2).sin())
        I1 = up(Ysup / pi * (1 + rmax ** 2) / (1 - rmax ** 2) * 2 * ((top / 2).sin() / (p / 2).sin()).log())
        tv = up(I1 + ((top - p) * 2 * S2).sqrt())
        Xk = XD if up(top) <= u1lo else XB
        tv_sum += 2 * Xk * tv
        blocks.append((float(p.mid()), pr(tv)))
        if up(top) >= pi.lower():
            break
        p = top; k += 1
    assert tu.jup(RI['XY']) <= Yh and tu.jup(RI['XI']) <= XD
    eth = up(2 * dth2 * (XD ** 2 + tv_sum))                 # |theta_a - theta_b| <= 2 dth2 beyond the cut
    # ---- e_lam
    relr = up(1.01 * (nuA2 / 3 + 0.6 * dth2))
    elam = up(2 * Lam * (2 * relr * rho_int + XD * rho_small))
    e0 = up(eW + eth + eC + elam)
    s0 = up(e0 * om / (2 * m_lo ** 2))
    assert s0 < 0.7
    al0 = up(s0.asin())
    d0 = up(al0 + dphi)
    res = dict(N=N, nA=pr(nA), m_abs=[tu.fl_lo(m_lo), pr(m_hi)], phase=[tu.fl_lo(ph_lo), pr(ph_hi)], dphi=pr(dphi),
               c_abs=[tu.fl_lo(2 / om * m_lo), pr(2 / om * m_hi)],
               rowexp=pr(rowexp), eW=pr(eW), eth=pr(eth), eC=pr(eC), elam=pr(elam), e0=pr(e0), tv_sum=pr(tv_sum), nblocks=len(blocks),
               amp=[tu.fl_lo(2 / om * m_lo ** 2), pr(2 / om * m_hi ** 2)], s0=pr(s0), alpha0=pr(al0), delta0=pr(d0),
               ratio=[tu.fl_lo(((pi - d0) / kap).exp()), pr(((pi + d0) / kap).exp())], ratio_limit=float(((pi / kap).exp()).mid()))
    if verbose:
        print('moments below the cut: |m| in [%.5f, %.5f], phase in [%.4f, %.4f]  (neck part <= %.2e);  |c^| in [%.4f, %.4f]' % (
            res['m_abs'][0], res['m_abs'][1], res['phase'][0], res['phase'][1], pr(nA), res['c_abs'][0], res['c_abs'][1]))
        print('errors: Wronskian %.2e, theta %.2e (%d blocks, sum X TV = %.1f), C %.2e, lam %.2e;  e0 = %.3e' % (
            pr(eW), pr(eth), len(blocks), pr(tv_sum), pr(eC), pr(elam), pr(e0)))
        print('(2/omega)|m|^2 in [%.4f, %.4f];  s0 = %.4f, alpha0 = %.4f, phase width %.4f, delta0 = %.4f' % (
            res['amp'][0], res['amp'][1], pr(s0), pr(al0), pr(dphi), pr(d0)))
        print('consecutive folds below a_ref:  a_n / a_(n+1) in [%.3f, %.3f]   (exp(pi/kappa) = %.4f)' % (res['ratio'][0], res['ratio'][1], res['ratio_limit']))
    return res


if __name__ == '__main__':
    N = int(sys.argv[1])
    ctx.prec = rs.PREC
    res = pair(N)
    with open(os.path.join(HERE, '..', 'data', 'pair_%d.json' % N), 'w') as f:
        json.dump(res, f, indent=1)
