"""Part H for a general wave: sup |hper_a| <= C a and |Ldot_a| <= C a for all a <= a_ref (paper, Section 5.5).

Unknowns (all divided by a):  X_D = sup_{I u A} |hper|,  Yh = sup_A |Y|,  X_B = sup_B |hper|,  Lam = |lam| = |Ldot|/(2 pi).
With the constants of rig/inner.py, rig/neck.py (tag `border`) and rig/outer.py (`border`):

    X_D <= max(X_I, d1) + gamma_A X_D + gamma_AB X_B + k Lam            (neck, source eps hper + lam varrho)
    Yh  <= d1c + gammac_A X_D + gammac_AB X_B + kc Lam                  (conjugate function in the neck)
    X_B <= zeta' X_D + zeta_nu Yh                                       (bordered mixed problem)
    Lam <= (Yh + X_B int_B |w| dl) / R_B                                (flux over half a period)

A vector xb with b + M xb < xb componentwise bounds every solution of x <= b + M x (M >= 0).

    python rig/general.py N
"""
import json, os, sys
import numpy as np
from flint import arb, ctx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rowsum as rs
import tube as tu
import mellin as ml
import inner as inn
from tube import up, lo

HERE = os.path.dirname(os.path.abspath(__file__))


def general(N, verbose=True):
    pr = tu.fl_up
    ld = lambda name: json.load(open(os.path.join(HERE, '..', 'data', name % N)))
    RI = inn.finest(N); NK = ld('neck_%d_border.json'); OU = ld('outer_%d_border.json')
    assert NK['J1'] == RI['J1'] and NK['j1'] == OU['j1'] and OU['border']
    MM = ml.Mellin()
    c0 = 1 / arb(3).sqrt()
    om = MM.omega; kap = MM.kappa; ScP = up(MM.sum_c_over_P); P1r = lo(MM.P[0])
    rho0 = tu.jlo(RI['xi0_over_a'][0])
    Mabs = tu.jup(RI['Mabs']); RemI = tu.jup(RI['RemI']); XI = tu.jup(RI['XI'])
    amp = up(2 / om); ampc = up(2 * c0 / (om * kap))
    c_eta = up((amp + 2 * ScP) * (1 + c0 / rho0) / rho0)
    c_etac = up((ampc + 2 * c0 / P1r * ScP) * (1 + c0 / rho0) / rho0)
    d1 = up(1 / (1 + rho0 ** 2) + amp * Mabs + RemI + c_eta)
    d1c = up(1 / rho0 + ampc * Mabs + c0 / P1r * RemI + c_etac)
    tiny = arb(1e-10)                                  # sources lam varrho and eps (hper - h) on the inner zone
    gA = tu.jup(NK['gamma_A']); gAB = tu.jup(NK['gamma_AB']); gcA = tu.jup(NK['gammac_A']); gcAB = tu.jup(NK['gammac_AB'])
    k = up(tu.jup(NK['k_A']) + tu.jup(NK['k_AB']) + tiny); kc = up(tu.jup(NK['kc_A']) + tu.jup(NK['kc_AB']) + tiny)
    zeta = tu.jup(OU['zeta']); znu = tu.jup(OU['zeta_nu']); mass = tu.jup(OU['mass']); RB = tu.jlo(OU['R_B'][0])
    b = [max(up(XI + tiny), d1), d1c, arb(0), arb(0)]
    Mx = [[gA, arb(0), gAB, k],
          [gcA, arb(0), gcAB, kc],
          [zeta, znu, arb(0), arb(0)],
          [arb(0), 1 / RB, mass / RB, arb(0)]]
    Mf = np.array([[float(x.mid()) for x in row] for row in Mx]); bf = np.array([float(x.mid()) for x in b])
    rho = max(abs(np.linalg.eigvals(Mf)))
    xf = np.linalg.solve(np.eye(4) - Mf, bf + 1e-7)           # a strict supersolution
    xb = [arb(float(v)) for v in xf]
    for i in range(4):
        rhs = b[i] + sum((Mx[i][j] * xb[j] for j in range(4)), arb(0))
        assert rhs < xb[i], (i, rhs, xb[i])
    assert xb[3] < 1e8                                   # a redundant check: the loop above proves the bounds
    res = dict(N=N, d1=pr(d1), d1c=pr(d1c), k=pr(k), kc=pr(kc), zeta=pr(zeta), zeta_nu=pr(znu), R_B=tu.fl_lo(RB), spectral_radius=float(rho),
               X_D=pr(xb[0]), Yh=pr(xb[1]), X_B=pr(xb[2]), Lam=pr(xb[3]), Ldot_over_a=float(2 * np.pi * xf[3] * (1 + 1e-12)))
    if verbose:
        print('general wave, a <= a_ref (cut at u1 = %.4f): spectral radius of the system %.4f' % (NK['u1_actual'], rho))
        print('sup_{u < u1} |hper| <= %.4f a,   sup_{u > u1} |hper| <= %.4f a,   sup_neck |Y| <= %.4f a,   |Ldot| <= %.4f a' % (
            res['X_D'], res['X_B'], res['Yh'], res['Ldot_over_a']))
    return res


if __name__ == '__main__':
    N = int(sys.argv[1])
    ctx.prec = rs.PREC
    res = general(N)
    with open(os.path.join(HERE, '..', 'data', 'general_%d.json' % N), 'w') as f:
        json.dump(res, f, indent=1)
