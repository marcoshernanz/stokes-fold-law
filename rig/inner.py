"""Parts H and F, inner zone  I = {u <= R1 a}  (paper, Section 5.2 and Appendix A).

For a solution theta_a of the tube, with q = A^(1/3), y = (3/2) q^2, x = int_0^u cos(theta)/q:

    Ys := (2/3) q e^{i theta} (x - i y),    Yn := Ys - sin u  (= Y1 - i h up to the term E),
    d_l Yn = (F/3 + i z) Yn + sin u ((F - 1)/3 + 1 - cos u + i z),
    Y1 - i h = Yn + q conj(E e^{-i theta}),
    |E(u)| <= cE1 u^(p2 + 2/3) + cE2 u^(8/3)     (from |w_a| <= Cw tan(u/2)^p2).

At the reference wave Ys is evaluated at the edges of the table from the certificate; for a < a_ref the
functions of l + log(a_ref/a), divided by a, lie in the same enclosures after an inflation by the radii of the
tube.  Output (for all a <= a_ref):

    M_I   = int_I s^(-i kappa) Fsrc(s) ds/s / a,   Fsrc = eps hper - a (s|D|eta - c0 eta)   (modulus),
    the weighted integrals of |Fsrc| which bound the non-oscillating response of the inner zone,
    sup_I |h|/a, sup_I |Y1|/a,
    I_inner/a^2 = 2 int_I [ -g C h^2/3 + v F h^2/3 - 2 v h z (Y1 + sin u) + 2 v h w sin u ] dl / a^2.

    python rig/inner.py N R1 [Nc]      (Nc: table of the tube constants, if different from N)
"""
import json, math, os, pickle, sys
from flint import arb, acb, ctx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rowsum as rs
import table as tbl
import tube as tu
import mellin as ml
from tube import up, lo, P2

HERE = os.path.dirname(os.path.abspath(__file__))


def pm(x):
    return arb(0, abs(arb(x)).upper())


def disc(r):
    """A complex ball containing the disc of radius r."""
    return acb(pm(r), pm(r))


def cabs_up(z):
    return up(abs(z))


def inner(N, R1, verbose=True, full=False, Nc=None):
    """Nc: the table with which the tube and the derivative lemma were computed (their constants do not depend on the table)."""
    Nc = Nc or N
    M = tu.Majorants(N)
    T = M.T
    pr = tu.fl_up
    TC = json.load(open(os.path.join(HERE, '..', 'data', 'tube_%d.json' % Nc)))
    DC = json.load(open(os.path.join(HERE, '..', 'data', 'deriv_%d.json' % Nc)))
    rw = tu.jup(TC['radius']); dz = tu.jup(DC['delta_z']); ep = tu.jup(DC['ep']); Cw = tu.jup(DC['Cw']); Z0 = tu.jup(DC['Z0'])
    with open(os.path.join(HERE, '..', 'data', 'table_%d.pkl' % N), 'rb') as f:
        raw = pickle.load(f)
    x = [tbl.unser(e['x']) for e in raw['edges']]
    a = T.a
    E = T.E
    jc = M.jc
    pi = arb.pi()
    c0 = 1 / arb(3).sqrt()
    c1 = 2 / (1 - arb(-2).exp())
    p2 = tu.ex(P2)
    J1 = max(j for j in range(1, jc) if (T.u[j] / a).upper() <= R1)
    # ---- inflation for a < a_ref (reference coordinates, functions divided by a)
    wfac = 1 + up((E[J1] / M.Ec) ** p2)
    dth = up(1.001 * rw * wfac)
    dzz = up(1.001 * dz * wfac + ep)
    nuA = up(1.01 * M.cA * dth)
    # hypotheses of the transfer lemma (Appendix A): delta_A <= 1e-6, and tan of the angle at most 0.6 - delta_theta, so that
    # |cos(theta + d)/cos(theta) - 1| <= 0.6 |d| for |d| <= delta_theta
    assert nuA < arb('1e-6') and up((M.thmax + 2 * tu.ex(tu.DELTA)).tan()) + dth < arb('0.6')
    nux = up((dth + 0.34 * nuA) / M.cosmin)
    relY = up(1.01 * (1.01 * nuA / 3 + dth + max(nux, 0.68 * nuA)))
    cA1 = up(1.01 * M.cA1)
    cE1 = up(1.001 * Cw * (1 + cA1 / 3) * cA1 ** (arb(1) / 3) * arb(2) ** (-p2) / (p2 + arb(2) / 3))
    cE2 = up(0.2525 * cA1 ** (arb(1) / 3))
    third = arb(1) / 3

    def eterm(j):
        q = up(T.Ae[j]) ** third
        u = up(T.u[j])
        return up(1.01 * q * (cE1 * u ** (p2 + arb(2) / 3) + cE2 * u ** (arb(8) / 3)) / lo(a))

    # ---- edge values at the reference wave:  Ys/a and Yn := (Ys - sin u)/a = (Y1 - i h)/a
    Ys = []; Yn = []
    for j in range(J1 + 1):
        q = T.Ae[j] ** third
        y = 1.5 * q * q
        Ys.append(acb(2) / 3 * q * acb(0, T.the[j]).exp() * acb(x[j], -y) / a)
        Yn.append(Ys[-1] - acb(T.u[j].sin() / a))
    # ---- cell enclosures for all a <= a_ref.   d_l Yn = (F/3 + i z) Yn + (sin u/a) ((F - 1)/3 + 1 - cos u + i z)
    Fc = [None] * J1; Cc = [None] * J1; zc = [None] * J1; Yc = [None] * J1; Sh = [None] * J1
    # sin(s u)/(s sin u) lies in [1, u/sin u] for 0 < s <= 1, and u/sin u <= 1 + u^2/5 for u <= 1
    shrel = up(T.u[J1] ** 2 / 5)
    assert T.u[J1] < 1
    ok_edges = 0
    for j in range(1, J1):
        Cup = up(abs(T.C[j])) / M.cosmin
        Fc[j] = T.F[j] + pm(Cup * (dth + 1.01 * nuA))
        Cc[j] = T.C[j] * (1 + pm(0.6 * dth + 1.01 * nuA))
        zc[j] = T.zl[j] + pm(dzz)
        ucell = rs.hull(T.u[j], T.u[j + 1])
        Sh[j] = ucell.sin() / a * (1 + pm(shrel))         # also covers the wave a < a_ref on the scaled cell
        dl = T.dl[j]
        # reference wave on the cell: crude ball, then the derivative
        z0 = T.zl[j] + pm(ep)
        src = acb(Sh[j]) * acb((T.F[j] - 1) / 3 + (1 - ucell.cos()), z0)
        rate = up(abs(T.F[j]) / 3 + abs(z0))
        sup_src = cabs_up(src)
        Mj = up((cabs_up(Yn[j]) + sup_src * dl) * (rate * dl).exp())
        Y0 = Yn[j] + disc(up(dl * (rate * Mj + sup_src)))
        D = acb(T.F[j] / 3, z0) * Y0 + src
        Yref = Yn[j] + acb(rs.hull(arb(0), dl)) * D
        if Yref.overlaps(Yn[j + 1]):
            ok_edges += 1
        Yc[j] = Yref + disc(up(relY * (cabs_up(Yref) + up(Sh[j])) + eterm(j + 1)))
    assert ok_edges == J1 - 1, 'cell enclosures of Ys do not contain the next edge value'
    # ---- the first cell (0, u_1]: bounds for z, TV(theta), Ys + i
    E1a = up(E[1] / a) * (1 + arb(1e-9))
    jb = min(j for j in range(1, J1) if (E[j] / E[1]).lower() >= math.e + 1e-9)
    betab = up((E[jb] / E[1]).log() - 1)
    zetab = max([up(abs(T.zl[0] + pm(dzz)))] + [up(abs(zc[j])) for j in range(1, jb)])
    thetab = max(up(abs(T.th[j])) for j in range(0, jb)) + dth
    g1b = up((zetab + 1.01 * thetab) * 1.001 / (1 - arb(1e-6)))
    assert 2 * up(E[jb] / a) * thetab < 0.01
    assert M.Cmax * 1.001 <= 2.2 and M.Fmax1 * (1 + M.Fmax1) <= 2.3          # |d_l F| = |C z + F (cos u - F)| <= G0
    G0 = up(2.2 * Z0 + 2.3)
    dth2 = up(2.002 * rw); dzz2 = up(2.002 * dz + ep); nuA2 = up(1.01 * M.cA * dth2)
    assert nuA2 < arb('1e-6') and up((M.thmax + 2 * tu.ex(tu.DELTA)).tan()) + dth2 < arb('0.6')
    Sg = arb(0)
    for j in range(jb, jc):
        Cup = up(abs(T.C[j])) / M.cosmin
        Fj = T.F[j] + pm(Cup * (dth2 + 1.01 * nuA2))
        Cj = up(abs(T.C[j]) * (1 + 0.6 * dth2 + 1.01 * nuA2))
        zj = up(abs(T.zl[j]) + dzz2)
        e2 = up(2 * E[j + 1] ** 2)
        gj = up(Cj * zj + abs(Fj) * (abs(1 - Fj) + e2))
        Sg += gj * up(E[1] / E[j] - E[1] / E[j + 1])
    Sg = up(Sg + G0 * E[1] / M.Ec)
    al1 = up(2 * g1b * E1a * c1 / (3 * pi))
    al0 = up((2 * g1b * E1a * (arb('9.61') + c1 * betab) + c1 * Sg) / (3 * pi))
    assert al0 >= al1
    TV0 = up(al0 + al1); zeta0 = al0; ITV0 = up(al0 + 2 * al1)
    dY0 = up(1.01 * TV0 + E1a * (arb('1.34') + 0.68 * thetab) + eterm(1))
    IdY0 = up(1.01 * ITV0 + E1a * (arb('1.34') + 0.68 * thetab) + eterm(1))
    assert dY0 < 0.01
    # ---- the source of the neck representation on I and its moments
    MM = ml.Mellin()
    kap = MM.kappa
    Mi = acb(0); absF = arb(0)
    Fsup = [None] * J1
    for j in range(1, J1):
        rho = rs.hull(E[j], E[j + 1]) / a
        eta = 1 / (1 + rho * rho)
        Deta = rho * (1 - rho * rho) / (1 + rho * rho) ** 2
        eps = Cc[j] / 3 - zc[j] - c0
        h = -Yc[j].imag
        Fs = eps * h - (Deta - c0 * eta)
        lcell = rs.hull(E[j].log(), E[j + 1].log())
        Mi += acb(0, -kap * lcell).exp() * acb(Fs) * T.dl[j]
        Fsup[j] = up(abs(Fs))
        absF += Fsup[j] * T.dl[j]
    M0 = up((2 * E1a * 1.001 / 3 + TV0) * (1 + dY0) + c0 * (IdY0 + E1a ** 2 / 2) + E1a)
    Mi += disc(M0); absF = up(absF + M0)
    Mabs = cabs_up(Mi)
    # non-oscillating response:  sum_j c_j int_I (s/xi0)^P_j |Fsrc| ds/s <= int_I G+(s/xi0) |Fsrc| ds/s
    xi0 = E[J1]
    near = arb(0); far = arb(0)
    Ge = MM.Gp_small((-arb(1)).exp())
    P1r = lo(MM.P[0])
    for j in range(1, J1):
        if not ((E[j + 1] / xi0) * arb(1).exp() < 1):
            near = max(near, Fsup[j])
        else:
            far += Fsup[j] * up((arb(1).exp() * E[j + 1] / xi0)) ** P1r * T.dl[j]
    RemI = up(near * up(MM.sum_c_over_P) + Ge * (far + M0 * up(arb(1).exp() * E[1] / xi0) ** P1r))
    # ---- sup norms on I
    XI = max([1 + dY0] + [up(abs(Yc[j].imag)) for j in range(1, J1)])
    XY = max([dY0 + up(E[1] / a) * 2] + [up(abs(Yc[j].real)) for j in range(1, J1)])
    # ---- the inner part of I(a)
    Iin = arb(0); Iabs = arb(0)
    for j in range(1, J1):
        h = -Yc[j].imag; Yt = Yc[j].real + Sh[j]
        wbd = up(Cw * up(E[j + 1]) ** p2)
        e2 = up(2 * E[j + 1] ** 2)
        g = 1 - Fc[j] + pm(1.001 * e2 + cA1 * wbd)
        v = -zc[j] + pm(wbd)
        term = -g * Cc[j] * h * h / 3 + v * Fc[j] * h * h / 3 - 2 * v * h * zc[j] * Yt + pm(2 * abs(v) * abs(h) * wbd * up(Sh[j]))
        Iin += 2 * term * T.dl[j]
        Iabs += 2 * up(abs(term)) * T.dl[j]
    assert 17.5 * up(E[1]) ** p2 <= 2.002 * TV0          # the term 2.002 (mu_0 + mu_1) replaces 17.5 E_1^p2
    I0 = up(2 * ((2 * E1a * 1.001) * 1.01 * (1 + dY0) ** 2 / 3 + (zeta0 + Cw * up(E[1]) ** p2) * (2 * E1a * thetab) * (1 + dY0) ** 2 / 3
                 + 2 * TV0 * (zeta0 + Cw * up(E[1]) ** p2) * (1 + dY0) * (dY0 + 2 * E1a * 1.001)))
    Iin += pm(I0)
    res = dict(N=N, R1=R1, J1=J1, R1_actual=float((T.u[J1] / a).mid()), xi0_over_a=[tu.fl_lo(xi0 / a), tu.fl_up(xi0 / a)],
               Mabs=pr(Mabs), M_re=[tu.fl_lo(Mi.real), pr(Mi.real)], M_im=[tu.fl_lo(Mi.imag), pr(Mi.imag)],
               absF=pr(absF), RemI=pr(RemI), XI=pr(XI), XY=pr(XY), M0=pr(M0), TV0=pr(TV0),
               I_inner=[tu.fl_lo(Iin), pr(Iin)], I_abs=pr(Iabs), I0=pr(I0), relY=pr(relY), dth=pr(dth), dzz=pr(dzz),
               eterm=pr(eterm(J1)), kappa=float(kap.mid()), omega=float(MM.omega.mid()))
    if verbose:
        print('inner zone: u <= %.4g a (edge %d, l = %.3f);  inflation: theta %.2e, z %.2e, Ys %.2e (relative), E-term at the edge %.2e' % (
            res['R1_actual'], J1, float(xi0.log().mid()), pr(dth), pr(dzz), pr(relY), res['eterm']))
        print('first cell: E_1/a = %.3e, TV(theta) <= %.3e, |Ys/a + i| <= %.3e, source moment <= %.3e' % (pr(E1a), pr(TV0), pr(dY0), pr(M0)))
        print('M_I/a = (%s) + i (%s),  |M_I|/a <= %.5f,  (2/omega)|M_I|/a <= %.5f;  int_I |Fsrc| ds/s <= %.4f a;  non-oscillating part <= %.3e a' % (
            Mi.real.str(6), Mi.imag.str(6), pr(Mabs), pr(2 / MM.omega * Mabs), pr(absF), pr(RemI)))
        print('sup_I |h|/a <= %.5f,  sup_I |Y1|/a <= %.5f' % (pr(XI), pr(XY)))
        print('I_inner/a^2 in [%.5f, %.5f]   (int |integrand| = %.4f, first cell +- %.2e)' % (res['I_inner'][0], res['I_inner'][1], pr(Iabs), pr(I0)))
    if full:
        return res, dict(M=M, Yc=Yc, Fc=Fc, Cc=Cc, zc=zc, Sh=Sh, MM=MM)
    return res


def finest(N, verbose=False):
    """The output of this script for the finest table on which it was run with the same inner zone as for the table N."""
    base = json.load(open(os.path.join(HERE, '..', 'data', 'inner_%d.json' % N)))
    for Nf in (16 * N, 4 * N):
        fn = os.path.join(HERE, '..', 'data', 'inner_%d.json' % Nf)
        if os.path.exists(fn):
            fine = json.load(open(fn))
            if fine['R1_actual'] == base['R1_actual'] and fine['J1'] * N == base['J1'] * Nf:
                if verbose:
                    print('inner zone: constants of the table %d' % Nf)
                fine = dict(fine); fine['J1'] = base['J1']; fine['N_fine'] = Nf
                return fine
    return base


if __name__ == '__main__':
    N = int(sys.argv[1]); R1 = float(sys.argv[2])
    res = inner(N, R1, Nc=int(sys.argv[3]) if len(sys.argv) > 3 else None)
    with open(os.path.join(HERE, '..', 'data', 'inner_%d.json' % N), 'w') as f:
        json.dump(res, f, indent=1)
