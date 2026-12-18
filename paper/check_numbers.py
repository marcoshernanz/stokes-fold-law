# Recomputes the numbers quoted in the paper from the results in data/ and checks the direction of the rounding.
# Run from the repository root:  python paper/check_numbers.py
# Each entry: (file, the string as it is printed in the file, the number it stands for, the value from the results, kind).
# kind 'ub': the quoted number is an upper bound and must be >= the value;  'lb': a lower bound, <= the value;
# 'eq': the value rounded to the printed digits;  'tr': the value truncated to the printed digits.
import json, math, os, sys
import numpy as np
from flint import arb, ctx

ctx.prec = 128
HERE = os.path.dirname(os.path.abspath(__file__))
ld = lambda n: json.load(open(os.path.join(HERE, '..', 'data', n)))
TU, DE = ld('tube_6600.json'), ld('deriv_6600.json')
IN, N2, N5 = ld('inner_105600.json'), ld('neck_6600.json'), ld('neck_6600_border.json')
O2, O5 = ld('outer_6600.json'), ld('outer_6600_border.json')
FO, GE, PA, FL = ld('fold_6600.json'), ld('general_6600.json'), ld('pair_6600.json'), ld('float_law.json')
I66 = ld('inner_6600.json')

# constants of the corner flow
c0 = 1 / arb(3).sqrt()
def root(f, lo, hi):
    lo, hi = arb(lo), arb(hi)
    for _ in range(200):
        mid = (lo + hi) / 2
        if (f(lo) * f(mid)) < 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2
kap = root(lambda k: k * (arb.pi() * k / 2).tanh() - c0, 0.5, 1)
om = (arb.pi() / 2 * (kap ** 2 - c0 ** 2) + c0) / kap
sig = lambda P: P * (arb.pi() * P / 2).tan() + c0
P1 = root(sig, 1.5, 1.99); P2 = root(sig, 3.5, 3.99)
kapf, omf = float(kap.mid()), float(om.mid())
ratio_lim = math.exp(math.pi / kapf)

# floating point fits (a < 1e-4), as in make_figures.py
a = np.array(FL['a']); keep = a > 3e-10
a, lh, qq, dE = a[keep], np.array(FL['lamh'])[keep], np.array(FL['qq'])[keep], np.array(FL['dE'])[keep]
m = a < 1e-4
X = np.c_[np.cos(kapf * np.log(a[m])), np.sin(kapf * np.log(a[m]))]
cl = np.linalg.lstsq(X, lh[m], rcond=None)[0]; cq = np.linalg.lstsq(X, qq[m], rcond=None)[0]
A0 = float(np.hypot(*cl)); Aq = float(np.hypot(*cq)); PQ = float(cl[0] * cq[1] - cq[0] * cl[1])
# lambda(H_10) of the earlier paper, in the place of lambda*: the two differ by less than 1e-18
lam_star = 1.19308662736569; L_star = 2 * math.pi * (3 / lam_star) ** (1 / 3)
fac = 6 * math.pi * lam_star / L_star; s1k = math.sqrt(1 + kapf ** 2)
Alam = fac * A0 / s1k
phi0 = math.atan2(cl[1], cl[0])                       # lamh = A0 cos(kappa log a - phi0)
phil = math.pi - phi0 - math.atan(kapf)
phil = (phil + math.pi) % (2 * math.pi) - math.pi
supq = GE['X_D'] * (N5['int_A_rho'] + 1e-9) + GE['X_B'] * O5['R_B'][1]
Alo = PA['amp'][0] / 69.2 * fac / s1k; Ahi = 48.48 * fac / s1k

# the folds of the floating point branch (linear interpolation in log a of the zeros of lamh), and the implication
# |kappa log(a_n/a_{n+1}) - pi| <= 0.08217  =>  72.46 <= a_n/a_{n+1} <= 91.21
af = np.array(FL['a']); o = np.argsort(af); xs, ys = np.log(af[o]), np.array(FL['lamh'])[o]
zf = [math.exp(xs[i] - ys[i] * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])) for i in range(len(xs) - 1)
      if ys[i] * ys[i + 1] < 0 and 1e-9 < af[o][i] < 1e-4][::-1]
assert all(80 <= zf[i] / zf[i + 1] <= 82 for i in range(2))
assert math.exp((math.pi - 0.08217) / kapf) >= 72.46 and math.exp((math.pi + 0.08217) / kapf) <= 91.21
# the printed parts of e0 (Section 6.1) add up to at most the printed e0, and sqrt(2 |e| (Z1 + max|d^2 thetabar|))
# with the printed numbers of the Landau step is at most the printed 1.93e-8
assert 4.645e-3 + 3.003e-3 + 3.173e-3 + 1.5706e-2 <= 0.02653
assert math.sqrt(2 * 5.86e-18 * (31.56 + 0.12)) <= 1.93e-8
# the bound 2.2322 for the bordered operator, from the unrounded values (the printed ones give more)
assert O5['phi_n'] * (1 + O5['zeta'] * O5['e_n']) <= 2.2322
# r_theta and delta_z from the printed numbers of Section 3 (with 0.810424, not with the rounded 0.8105)
assert 9.87e-9 / (1 - 0.810424) <= 5.21e-8 and 9.913e-6 / (1 - 0.810424) <= 5.23e-5

E = [
 # the nonlinear problem
 ('sec_nonlinear.tex', '0.810270', 0.810270, TU['kappa_template'], 'ub'),
 ('sec_nonlinear.tex', '0.810424', 0.810424, TU['kappa_w'], 'ub'),
 ('sec_nonlinear.tex', '0.80497', 0.80497, TU['kappa_sup'], 'ub'),
 ('sec_nonlinear.tex', '0.805', 0.805, TU['kappa_sup'], 'ub'),
 ('sec_nonlinear.tex', r'9.87\cdot10^{-9}', 9.87e-9, TU['residual'], 'ub'),
 ('sec_nonlinear.tex', r'5.21\cdot10^{-8}', 5.21e-8, TU['radius'], 'ub'),
 ('sec_nonlinear.tex', '25.9996', -25.9996, TU['lc'], 'eq'),
 ('sec_nonlinear.tex', '5.81', 5.81, DE['Z0'], 'ub'),
 ('sec_nonlinear.tex', '31.6', 31.6, DE['Z1'], 'ub'),
 ('sec_nonlinear.tex', '31.56', 31.56, DE['Z1'], 'ub'),
 ('sec_nonlinear.tex', r'5.23\cdot10^{-5}', 5.23e-5, DE['delta_z'], 'ub'),
 ('sec_nonlinear.tex', r'1.93\cdot10^{-8}', 1.93e-8, DE['ep'], 'ub'),
 ('sec_nonlinear.tex', r'9.913\cdot10^{-6}', 9.913e-6, DE['eps_z'], 'ub'),
 ('sec_nonlinear.tex', '8.74', 8.74, DE['Cw'], 'ub'),
 ('sec_nonlinear.tex', '2.91', 2.91, DE['Cv'], 'ub'),
 ('sec_nonlinear.tex', '0.8105', 0.8105, TU['kappa_w'], 'ub'),
 ('sec_intro.tex', '0.8105', 0.8105, TU['kappa_w'], 'ub'),
 ('sec_intro.tex', r'5.21\cdot10^{-8}', 5.21e-8, TU['radius'], 'ub'),
 ('sec_results.tex', '30.3786878', 30.3786878, DE['theta_max_deg'][0], 'lb'),
 ('sec_results.tex', '30.3787142', 30.3787142, DE['theta_max_deg'][1], 'ub'),
 ('sec_results.tex', '14.6', 14.6, 8.74 / 0.6, 'ub'),
 # constants of the corner flow
 ('sec_bounds.tex', r'0.714302316\ldots', 0.714302316, kapf, 'tr'),
 ('sec_bounds.tex', r'1.19727379\ldots', 1.19727379, omf, 'tr'),
 ('sec_bounds.tex', r'1.80267907\ldots', 1.80267907, float(P1.mid()), 'tr'),
 ('sec_bounds.tex', r'3.90659\ldots', 3.90659, float(P2.mid()), 'tr'),
 ('sec_results.tex', r'0.7143023\ldots', 0.7143023, kapf, 'tr'),
 ('sec_results.tex', r'81.29849\ldots', 81.29849, ratio_lim, 'tr'),
 # the appendix
 ('sec_appendix.tex', r'2.9\cdot10^{-7}', 2.9e-7, IN['relY'], 'ub'),
 ('sec_appendix.tex', r'5.23\cdot10^{-8}', 5.23e-8, IN['dth'], 'ub'),
 ('sec_appendix.tex', r'1.05\cdot10^{-3}', 1.05e-3, IN['eterm'], 'ub'),
 ('sec_appendix.tex', r'3.59\cdot10^{-4}', 3.59e-4, IN['M0'], 'ub'),
 ('sec_appendix.tex', r'1.65\cdot10^{-4}', 1.65e-4, IN['I0'], 'ub'),
 ('sec_appendix.tex', r'1.13\cdot10^{-3}', 1.13e-3, N2['flat_g'], 'ub'),
 ('sec_bounds.tex', r'1.1\cdot10^{-4}', 1.1e-4, N2['sup_flat'], 'ub'),
 ('sec_bounds.tex', r'6.2\cdot10^{-4}', 6.2e-4, N2['L1_flat'], 'ub'),
 # the inner zone
 ('sec_bounds.tex', '1.01186', 1.01186, IN['XI'], 'ub'),
 ('sec_bounds.tex', '0.83977', 0.83977, IN['XY'], 'ub'),
 ('sec_bounds.tex', '0.4893', 0.4893, IN['M_re'][0], 'lb'),
 ('sec_bounds.tex', '0.4943', 0.4943, IN['M_re'][1], 'ub'),
 ('sec_bounds.tex', '0.3482', 0.3482, IN['M_im'][0], 'lb'),
 ('sec_bounds.tex', '0.3538', 0.3538, IN['M_im'][1], 'ub'),
 ('sec_bounds.tex', r'2.917\cdot10^{-5}', 2.917e-5, IN['RemI'], 'ub'),
 ('sec_bounds.tex', '-0.87483', -0.87483, IN['I_inner'][0], 'lb'),
 ('sec_bounds.tex', '-0.867469', -0.867469, IN['I_inner'][1], 'ub'),
 ('sec_bounds.tex', '0.607827', 0.607827, IN['Mabs'], 'ub'),
 ('sec_bounds.tex', r'1.05\cdot10^{-3}', 1.05e-3, IN['eterm'], 'ub'),
 # the neck
 ('sec_bounds.tex', '1.01543', 1.01543, FO['d1'], 'ub'),
 ('sec_bounds.tex', '0.82074', 0.82074, FO['d1c'], 'ub'),
 ('sec_bounds.tex', '0.24178', 0.24178, N2['gamma_A'], 'ub'),
 ('sec_bounds.tex', '0.04454', 0.04454, N2['gamma_AB'], 'ub'),
 ('sec_bounds.tex', '0.18206', 0.18206, N2['gammac_A'], 'ub'),
 ('sec_bounds.tex', '0.01427', 0.01427, N2['gammac_AB'], 'ub'),
 ('sec_bounds.tex', '0.08443', 0.08443, N5['gamma_A'], 'ub'),
 ('sec_bounds.tex', '0.01685', 0.01685, N5['gamma_AB'], 'ub'),
 ('sec_bounds.tex', '0.06374', 0.06374, N5['gammac_A'], 'ub'),
 ('sec_bounds.tex', '0.00540', 0.00540, N5['gammac_AB'], 'ub'),
 ('sec_bounds.tex', '0.02997', 0.02997, GE['k'], 'ub'),
 ('sec_bounds.tex', '0.01749', 0.01749, GE['kc'], 'ub'),
 ('sec_bounds.tex', r'1.1\cdot10^{-4}', 1.1e-4, N5['sup_flat'], 'ub'),
 ('sec_bounds.tex', r'6.2\cdot10^{-4}', 6.2e-4, N5['L1_flat'], 'ub'),
 # the outer region
 ('sec_bounds.tex', '4.3840', 4.3840, O2['zeta'], 'ub'),
 ('sec_bounds.tex', '2.7667', 2.7667, O2['mass'], 'ub'),
 ('sec_bounds.tex', '7.8292', 7.8292, O5['zeta'], 'ub'),
 ('sec_bounds.tex', '2.2322', 2.2322, O5['zeta_nu'], 'ub'),
 ('sec_bounds.tex', '1.8485', 1.8485, O5['phi_n'], 'ub'),
 ('sec_bounds.tex', '2.30055', 2.30055, O5['R_B'][0], 'lb'),
 ('sec_bounds.tex', '2.30090', 2.30090, O5['R_B'][1], 'ub'),
 ('sec_bounds.tex', '3.6535', 3.6535, O5['mass'], 'ub'),
 ('sec_bounds.tex', '$1503$', 1503, O2['n'] - 1, 'eq0'),
 ('sec_bounds.tex', '$1862$', 1862, O5['n'] - 1, 'eq0'),
 ('sec_bounds.tex', '0.0181', 0.0181, O2['q'], 'ub'),
 ('sec_bounds.tex', '4.207', 4.207, O2['zeta_n'], 'ub'),
 ('sec_bounds.tex', '0.0097', 0.0097, O2['e_n'], 'ub'),
 ('sec_bounds.tex', '0.0673', 0.0673, O5['q'], 'ub'),
 ('sec_bounds.tex', '6.484', 6.484, O5['zeta_n'], 'ub'),
 ('sec_bounds.tex', '0.0266', 0.0266, O5['e_n'], 'ub'),
 ('sec_bounds.tex', '0.58', 0.58, O2['Zs'], 'ub'),
 ('sec_bounds.tex', '1.50', 1.50, O2['what'], 'ub'),
 ('sec_bounds.tex', '3.51', 3.51, O2['L'], 'ub'),
 # closing
 ('sec_bounds.tex', '3.2467', 3.2467, GE['X_D'], 'ub'),
 ('sec_bounds.tex', '29.966', 29.966, GE['X_B'], 'ub'),
 ('sec_bounds.tex', '2.0369', 2.0369, GE['Yh'], 'ub'),
 ('sec_bounds.tex', '48.473', 48.473, GE['Lam'], 'ub'),
 ('sec_bounds.tex', '0.857', 0.857, GE['spectral_radius'], 'eq'),
 ('sec_bounds.tex', '1.8037', 1.8037, FO['XA'], 'ub'),
 ('sec_bounds.tex', '7.9070', 7.9070, FO['XB'], 'ub'),
 ('sec_bounds.tex', '1.2619', 1.2619, FO['YA'], 'ub'),
 ('sec_bounds.tex', '23.14', 23.14, FO['YB'], 'ub'),
 ('sec_bounds.tex', '0.5629', 0.5629, FO['den'], 'lb'),
 ('sec_bounds.tex', '5.768', 5.768, FO['Hh'] * IN['R1_actual'], 'ub'),
 ('sec_bounds.tex', r'99979.4\ldots', 99979.4, IN['R1_actual'], 'tr'),
 ('sec_bounds.tex', r'4.974\cdot10^{-4}', 4.974e-4, FO['tail'], 'ub'),
 ('sec_bounds.tex', '-0.87533', -0.87533, FO['I'][0], 'lb'),
 ('sec_bounds.tex', '-0.86697', -0.86697, FO['I'][1], 'ub'),
 ('sec_computations.tex', '-0.87533', -0.87533, FO['I'][0], 'lb'),
 ('sec_computations.tex', '-0.86697', -0.86697, FO['I'][1], 'ub'),
 ('sec_computations.tex', '0.5629', 0.5629, FO['den'], 'lb'),
 ('sec_computations.tex', '29.97', 29.97, GE['X_B'], 'ub'),
 ('sec_intro.tex', '3.25', 3.25, GE['X_D'], 'ub'),
 # two waves
 ('sec_appendix.tex', r'1.054\cdot10^{-4}', 1.054e-4, N2['sup_flat'], 'ub'),
 ('sec_appendix.tex', r'6.15\cdot10^{-4}', 6.15e-4, N2['L1_flat'], 'ub'),
 ('sec_appendix.tex', r'8.64\cdot10^{-4}', 8.64e-4, N2['flat_gc'], 'ub'),
 ('sec_nonlinear.tex', r'5.86\cdot10^{-18}', 5.86e-18, DE['einf'], 'ub'),
 ('sec_nonlinear.tex', '31.56+0.12', 0.12, DE['zllmax'], 'ub'),
 ('sec_pair.tex', '0.02653', 0.02653, PA['e0'], 'ub'),
 ('sec_pair.tex', '0.59309', 0.59309, PA['m_abs'][0], 'lb'),
 ('sec_pair.tex', '0.61533', 0.61533, PA['m_abs'][1], 'ub'),
 ('sec_pair.tex', '0.6014', 0.6014, PA['phase'][0], 'lb'),
 ('sec_pair.tex', '0.6385', 0.6385, PA['phase'][1], 'ub'),
 ('sec_pair.tex', '0.03701', 0.03701, PA['dphi'], 'ub'),
 ('sec_pair.tex', '0.04515', 0.04515, PA['s0'], 'ub'),
 ('sec_pair.tex', '0.04516', 0.04516, PA['alpha0'], 'ub'),
 ('sec_pair.tex', '0.08217', 0.08217, PA['delta0'], 'ub'),
 ('sec_pair.tex', r'4.645\cdot10^{-3}', 4.645e-3, PA['eW'], 'ub'),
 ('sec_pair.tex', r'3.003\cdot10^{-3}', 3.003e-3, PA['elam'], 'ub'),
 ('sec_pair.tex', r'3.173\cdot10^{-3}', 3.173e-3, PA['eC'], 'ub'),
 ('sec_pair.tex', r'1.5706\cdot10^{-2}', 1.5706e-2, PA['eth'], 'ub'),
 ('sec_pair.tex', r'5.38\cdot10^{-3}', 5.38e-3, PA['nA'], 'ub'),
 ('sec_pair.tex', '$39$', 39, PA['nblocks'], 'eq0'),
 ('sec_pair.tex', '0.5875', 0.5875, PA['amp'][0], 'lb'),
 ('sec_pair.tex', '48.48', 48.48, GE['Lam'], 'ub'),
 ('sec_pair.tex', '69.2', 69.2, supq, 'ub'),
 ('sec_pair.tex', '2.632', 2.632, fac, 'eq'),
 ('sec_pair.tex', '1.2289', 1.2289, s1k, 'eq'),
 ('sec_pair.tex', '0.018', 0.018, Alo, 'lb'),
 ('sec_pair.tex', '104', 104, Ahi, 'ub'),
 ('sec_results.tex', '0.018', 0.018, Alo, 'lb'),
 ('sec_results.tex', '104', 104, Ahi, 'ub'),
 ('sec_results.tex', '0.08217', 0.08217, PA['delta0'], 'ub'),
 ('sec_results.tex', '72.46', 72.46, PA['ratio'][0], 'lb'),
 ('sec_results.tex', '91.21', 91.21, PA['ratio'][1], 'ub'),
 ('sec_intro.tex', '72.46', 72.46, PA['ratio'][0], 'lb'),
 ('sec_intro.tex', '91.21', 91.21, PA['ratio'][1], 'ub'),
 ('main.tex', '72.46', 72.46, PA['ratio'][0], 'lb'),
 ('main.tex', '91.21', 91.21, PA['ratio'][1], 'ub'),
 ('sec_intro.tex', '0.02653', 0.02653, PA['e0'], 'ub'),
 ('sec_intro.tex', '0.593', 0.593, PA['m_abs'][0], 'lb'),
 ('sec_intro.tex', '0.616', 0.616, PA['m_abs'][1], 'ub'),
 ('sec_intro.tex', '0.038', 0.038, PA['dphi'], 'ub'),
 # floating point values
 ('sec_pair.tex', '0.64', 0.64, A0, 'eq'),
 ('sec_pair.tex', '2.30', 2.30, Aq, 'eq'),
 ('sec_pair.tex', '-0.61', -0.61, PQ, 'eq'),
 ('sec_pair.tex', '1.37', 1.37, Alam, 'eq'),
 ('sec_results.tex', '1.37', 1.37, Alam, 'eq'),
 ('sec_results.tex', '-0.83', -0.83, phil, 'eq'),
 ('sec_computations.tex', r'2.26\cdot10^{-5}', 2.26e-5, zf[0], 'eq'),
 ('sec_computations.tex', r'2.76\cdot10^{-7}', 2.76e-7, zf[1], 'eq'),
 ('sec_computations.tex', r'3.45\cdot10^{-9}', 3.45e-9, zf[2], 'eq'),
]

bad = 0
for f, s, q, v, kind in E:
    txt = open(os.path.join(HERE, f)).read()
    here = s in txt
    digits = len(s.split('\\')[0].strip('$').split('.')[1]) if '.' in s.split('\\')[0] else 0
    scale = 10.0 ** (math.floor(math.log10(abs(q))) if (('cdot' in s) and q) else 0)
    unit = scale * 10.0 ** (-digits)
    if kind == 'ub':
        ok = q >= v and q - v <= max(2 * unit, 0.02 * abs(v))
    elif kind == 'lb':
        ok = q <= v and v - q <= max(2 * unit, 0.02 * abs(v))
    elif kind == 'eq':
        ok = abs(q - v) <= 0.5 * unit * 1.0000001
    elif kind == 'eq0':
        ok = q == v
    elif kind == 'tr':
        ok = 0 <= v - q < unit
    if not (ok and here):
        bad += 1
        print('FAIL' if here else 'MISSING', f, s, 'quoted', q, 'value', v, kind)

# inequalities between explicit constants used in the sections on waves of larger period and on perturbations of
# twice the period (sec_consequences.tex), in ball arithmetic
pi = arb.pi()
lat = sum(2 / (2 * pi * m - 2) ** 2 for m in range(1, 2001)) + 2 / (2 * pi * (2 * pi * 2000 - 2))   # sum and tail
x0 = pi * kap / 2
slope = pi / 2 * (x0.tanh() / (2 * x0) + (1 / x0.cosh() ** 2) / 2)      # derivative of sqrt(s) tanh(pi sqrt(s)/2) at kappa^2
Q = [
 ('lattice sum over m of (2 pi |m| - 2)^-2, divided by pi, at most 1/20', lat / pi < arb(1) / 20),
 ('1/sin 1 <= 6/5', 1 / arb(1).sin() < arb(6) / 5),
 ('value c0 of the multiplier at kappa', abs(kap * (pi * kap / 2).tanh() - c0) < arb(10) ** -30),
 ('slope omega/(2 kappa) of the tangent', abs(slope - om / (2 * kap)) < arb(10) ** -30),
 ('2/pi > c0', 2 / pi > c0),
 ('delta_0 = 1 - (pi/2)(c0 + 1/50) > 1/20', 1 - pi / 2 * (c0 + arb(1) / 50) > arb(1) / 20),
 ('8/pi <= 3', 8 / pi < 3),
 ('cos 31 degrees >= 1/2', (31 * pi / 180).cos() > arb(1) / 2),
 ('tan 31 degrees <= 1', (31 * pi / 180).tan() < 1),
]
for name, ok in Q:
    if not ok:
        bad += 1
        print('FAIL', name)
print('%d inequalities of the last two subsections checked' % len(Q))
print('%d entries checked, %d failures' % (len(E), bad))
print('floating point: A0 = %.4f, amplitude of q = %.4f, P^Q = %.4f, A_lambda = %.4f, phi_lambda = %.4f' % (A0, Aq, PQ, Alam, phil))
print('bounds for A_lambda: [%.5f, %.3f];  sup |q| <= %.3f;  6 pi lam/L = %.4f' % (Alo, Ahi, supq, fac))
sys.exit(1 if bad else 0)
