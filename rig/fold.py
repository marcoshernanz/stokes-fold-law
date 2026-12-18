"""Part F: the sign of the fold integral for every fold with a <= a_ref (paper, Section 5.6 and Appendix A).

At a fold (Ldot = 0) the function h = hper is bounded, even and harmonic, and with X_R := sup_R |h|/a,
Y_R := sup_R |Y1|/a on the inner zone I = {u <= R1 a}, the neck A and the outer region B = {u >= u1}:

    X_A <= d1 + gamma_A X_A + gamma_AB X_B,      X_B <= zeta max(X_I, X_A),
    Y_A <= d1c + gammac_A X_A + gammac_AB X_B,   Y_B <= max(Y_I, Y_A) + X_B int_B |w| dl,

with d1, d1c from the inner zone (rig/inner.py), the gammas from rig/neck.py and zeta from rig/outer.py.
The part of I(a) = int (a dV/da) h^2 du outside the inner zone is

    int_{|u| > R1 a} [ -g cos(theta) h^2/(3A) + 2 h h'^2 - 3 p h^2 h' + p^2 h^3 + 2 Y1 theta' h h' - p Y1 theta' h^2 ] du,
    p = sin(theta)/(3A),   A g = h cos(theta) + Y1 sin(theta),   h' = -H[V h]   (periodic Hilbert transform),

and int_{|u| > 2 rho} h'^2 <= ( sqrt(P1) + sqrt(P2) )^2 with
    P1 = (8 J / pi^2) sup_{[0, rho]} Y1^2 / rho,  J = 11/6 - log 3   (sources in |u| < rho, by parts with Y1' = -V h),
    P2 = 2 int_rho^pi V^2 h^2 du                                       (sources in |u| > rho, H is an L^2 contraction).

    python rig/fold.py N R1
"""
import json, math, os, sys
from flint import arb, ctx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rowsum as rs
import tube as tu
import inner as inn
from tube import up, lo

HERE = os.path.dirname(os.path.abspath(__file__))


def pm(x):
    return arb(0, abs(arb(x)).upper())


def fold(N, R1, verbose=True):
    pr = tu.fl_up
    RI, CI = inn.inner(N, R1, verbose=verbose, full=True)
    RF = inn.finest(N, verbose=verbose)
    assert RF['R1_actual'] == RI['R1_actual']
    RI = dict(RI); RI.update({k: RF[k] for k in ('Mabs', 'RemI', 'XI', 'XY', 'I_inner')})
    M = CI['M']; T = M.T; MM = CI['MM']
    NK = json.load(open(os.path.join(HERE, '..', 'data', 'neck_%d.json' % N)))
    OU = json.load(open(os.path.join(HERE, '..', 'data', 'outer_%d.json' % N)))
    TC = json.load(open(os.path.join(HERE, '..', 'data', 'tube_%d.json' % N)))
    DC = json.load(open(os.path.join(HERE, '..', 'data', 'deriv_%d.json' % N)))
    rw = tu.jup(TC['radius']); dz = tu.jup(DC['delta_z']); ep = tu.jup(DC['ep'])
    J1 = RI['J1']; j1 = NK['j1']
    assert NK['J1'] == J1 and OU['j1'] == j1 and OU['N'] == N
    a = T.a; E = T.E; jc = M.jc
    pi = arb.pi()
    c0 = 1 / arb(3).sqrt()
    om = MM.omega; kap = MM.kappa; ScP = up(MM.sum_c_over_P); P1r = lo(MM.P[0])
    # ---- closing of the sup norms at a fold
    rho0 = lo(E[J1] / a)
    Mabs = tu.jup(RI['Mabs']); RemI = tu.jup(RI['RemI']); XI = tu.jup(RI['XI']); YI = tu.jup(RI['XY'])
    amp = up(2 / om); ampc = up(2 * c0 / (om * kap))
    c_eta = up((amp + 2 * ScP) * (1 + c0 / rho0) / rho0)
    c_etac = up((ampc + 2 * c0 / P1r * ScP) * (1 + c0 / rho0) / rho0)
    d1 = up(1 / (1 + rho0 ** 2) + amp * Mabs + RemI + c_eta)
    d1c = up(1 / rho0 + ampc * Mabs + c0 / P1r * RemI + c_etac)
    gA = tu.jup(NK['gamma_A']); gAB = tu.jup(NK['gamma_AB']); gcA = tu.jup(NK['gammac_A']); gcAB = tu.jup(NK['gammac_AB'])
    zeta = tu.jup(OU['zeta']); mass = tu.jup(OU['mass'])
    den = lo(1 - gA - gAB * zeta)
    assert den > 0
    XA = max(XI, up(d1 / den))
    XB = up(zeta * XA)
    YA = max(YI, up(d1c + gcA * XA + gcAB * XB))
    YB = up(YA + XB * mass)
    if verbose:
        print('closing: d1 = %.5f, 1 - gamma_A - gamma_AB zeta >= %.4f;  sup |h|/a <= %.4f (neck), %.4f (outer);  sup |Y1|/a <= %.4f (inner zone and neck), %.4f (outer)' % (
            pr(d1), float(den.mid()), pr(XA), pr(XB), pr(YA), pr(YB)))
    # ---- the L^2 norm of h' outside the inner zone
    assert T.u[J1] < 1e-13
    Jr = max(j for j in range(1, J1) if (2 * T.u[j]).upper() <= T.u[J1].lower())
    rho_hat = lo(T.u[Jr] / a)
    Jc = arb(11) / 6 - arb(3).log()
    P1h = up(arb('1.0001') * 8 * Jc / pi ** 2 * YI ** 2 / rho_hat)
    QVI = arb(0)
    for j in range(Jr, J1):
        w = CI['Cc'][j] / 3 - CI['zc'][j]
        h = CI['Yc'][j].imag
        QVI += up(w * w * h * h / lo(CI['Sh'][j])) * T.dl[j]
    dth2 = up(2.002 * rw); dzz2 = up(2.002 * dz + ep); nuA2 = up(1.01 * M.cA * dth2)
    QVA = arb(0); Qp = arb(0); Qth = arb(0); Qcc = arb(0); Qcf = arb(0); Qpth = arb(0)
    for j in range(J1, j1):
        Cup = up(abs(T.C[j])) / M.cosmin
        Fj = up(abs(T.F[j]) + Cup * (dth2 + 1.01 * nuA2))
        Cj = up(abs(T.C[j]) * (1 + 0.6 * dth2 + 1.01 * nuA2))
        zj = up(abs(T.zl[j]) + dzz2)
        wj = up(abs(T.C[j] * (1 + pm(0.6 * dth2 + 1.01 * nuA2)) / 3 - (T.zl[j] + pm(dzz2))))
        aS = up(a / lo(rs.hull(T.u[j], T.u[j + 1]).sin())) * T.dl[j]
        QVA += wj * wj * aS; Qp += Fj * Fj / 9 * aS; Qth += zj * zj * aS
        Qcc += Cj * Cj / 3 * aS; Qcf += Cj * Fj / 3 * aS; Qpth += Fj * zj / 3 * aS
    # the flat part of the neck (a < a_ref):  int f (a/S) dl <= sup f * a_ref (1 + Ec^2) / (2 Ec)
    assert M.beta1 < 0.01
    flat = up(a * (1 + M.Ec ** 2) / (2 * M.Ec))
    Ff = arb('1.1'); Cf = arb('1.91'); wf = arb('0.7'); zf = arb('0.01')
    # on the flat part F_tau = C_tau/sqrt3 with |F_tau - 1| <= sqrt3 * 0.59 (beta1 + 2 Ec^2) (fact (ii) of the proof of Theorem 8),
    # and the waves of the tube differ from the template as in the transfer lemma; |z_a| <= 2 delta_z + ep
    Ftau = 1 + arb('1.03') * (M.beta1 + 2 * M.Ec2)
    assert up(Ftau * (1 + 2.2 * (dth2 + 1.01 * nuA2))) < Ff and up(arb(3).sqrt() * Ftau * (1 + 0.6 * dth2 + 1.01 * nuA2)) < Cf
    assert dzz2 < zf and Cf / 3 + zf < wf
    QVA = up(QVA + wf * wf * flat); Qp = up(Qp + Ff * Ff / 9 * flat); Qth = up(Qth + zf * zf * flat)
    Qcc = up(Qcc + Cf * Cf / 3 * flat); Qcf = up(Qcf + Cf * Ff / 3 * flat); Qpth = up(Qpth + Ff * zf / 3 * flat)
    # the outer region, crudely: everything there is of order a^3
    jh = max(j for j in range(jc, j1) if (2 * T.u[j]).upper() <= T.u[j1].lower())
    A1 = lo(T.Ae[j1]) * (1 - arb(1e-6)); Ah = lo(T.Ae[jh]) * (1 - arb(1e-6))
    assert T.E[N - 1].log() > tu.jup(OU['L'])           # the last cell lies where |theta'| <= Z^* (l >= L)
    Theta = tu.jup(OU['Zs'])
    for j in range(jh, N - 1):
        Theta = max(Theta, up((abs(T.zl[j]) + dzz2) / lo(rs.hull(T.u[j], T.u[j + 1]).sin())))
    Vsup = up(1 / (3 * Ah) + Theta)
    P2h = up(2 * (QVI + XA ** 2 * QVA + XB ** 2 * a * pi * Vsup ** 2))
    Hh = up((P1h.sqrt() + P2h.sqrt()) ** 2)
    rB = (T.u[jh] / 2).sin() / (T.u[j1] / 2).sin()
    kr = up((1 + rB ** 2) / (1 - rB ** 2))
    u1 = lo(T.u[j1])
    H2B = up(((YA ** 2 * kr ** 2 * 8 / (pi ** 2 * u1)).sqrt() + (2 * pi * Vsup ** 2 * XB ** 2).sqrt()) ** 2)
    KB = up(2 * pi * (XB + YB) * XB ** 2 / (3 * A1 ** 2) + 2 * XB * H2B + XB ** 2 / A1 * (2 * pi * H2B).sqrt()
            + 2 * pi * XB ** 3 / (9 * A1 ** 2) + 2 * YB * XB * Theta * (2 * pi * H2B).sqrt() + 2 * pi * YB * XB ** 2 * Theta / (3 * A1))
    terms = dict(g=up(2 * XA ** 2 * (XA * Qcc + YA * Qcf)), hh2=up(2 * XA * Hh), ph2h=up(3 * XA ** 2 * (2 * Qp * Hh).sqrt()),
                 p2h3=up(2 * XA ** 3 * Qp), Yth=up(2 * YA * XA * (2 * Qth * Hh).sqrt()), pYth=up(2 * YA * XA ** 2 * Qpth), outer=up(a * KB))
    tail = up(sum(terms.values(), arb(0)))
    Iup = up(tu.jup(RI['I_inner'][1]) + tail); Ilo = lo(tu.jlo(RI['I_inner'][0]) - tail)
    res = dict(N=N, R1=R1, J1=J1, j1=j1, d1=pr(d1), d1c=pr(d1c), den=tu.fl_lo(den), XI=pr(XI), XA=pr(XA), XB=pr(XB), YI=pr(YI), YA=pr(YA), YB=pr(YB),
               zeta=pr(zeta), gamma_A=pr(gA), gamma_AB=pr(gAB), rho_hat=float(rho_hat.mid()), P1h=pr(P1h), P2h=pr(P2h), Hh=pr(Hh),
               QVI=pr(QVI), QVA=pr(QVA), Qp=pr(Qp), Qth=pr(Qth), Qcc=pr(Qcc), Qcf=pr(Qcf), Qpth=pr(Qpth), Theta=pr(Theta), Vsup=pr(Vsup), H2B=pr(H2B), KB=pr(KB),
               terms={k: pr(v) for k, v in terms.items()}, tail=pr(tail), I_inner=RI['I_inner'], I=[tu.fl_lo(Ilo), pr(Iup)])
    if verbose:
        R1a = RI['R1_actual']
        print('int_{|u| > R1 a} h\'^2 du <= %.4f a/R1   (sources below R1 a/2: %.4f, beyond: %.4f)' % (pr(Hh) * R1a, pr(P1h) * R1a, pr(P2h) * R1a))
        print('tail of I/a^2 (times R1):  ' + ',  '.join('%s %.3f' % (k, v * R1a) for k, v in res['terms'].items() if k != 'outer') + ';  outer region %.2e' % res['terms']['outer'])
        print('I(a)/a^2 in [%.5f, %.5f]   at every fold with a <= a_ref   (inner part [%.5f, %.5f], the rest <= %.2e)' % (
            res['I'][0], res['I'][1], RI['I_inner'][0], RI['I_inner'][1], pr(tail)))
    assert Iup < 0
    return res


if __name__ == '__main__':
    N = int(sys.argv[1]); R1 = float(sys.argv[2])
    ctx.prec = rs.PREC
    res = fold(N, R1)
    with open(os.path.join(HERE, '..', 'data', 'fold_%d.json' % N), 'w') as f:
        json.dump(res, f, indent=1)
