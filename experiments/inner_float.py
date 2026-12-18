# Inner (Longuet-Higgins-Fox / McLeod) problem on (0, T) in floating point (not used in any proof), with analytic
# tail closure for s > T (sin th = 1/2, A = s/2 + E beyond T, first order in E/s).
# The stored file data/float/inner_m20.npz was made from the repository root with
#     python experiments/inner_float.py 1.015 20 m20
import numpy as np, sys, time
from scipy.special import spence
sys.path.insert(0, 'num')
from nek import *

r = float(sys.argv[1]); logT = float(sys.argv[2]); tag = sys.argv[3]
T = 10.0 ** logT
# geometric mesh t_j = r^j (j >= jmin), plus 0, matching the full-problem nodes x_k / a when a is a node
jmin = int(np.floor(np.log(1e-5) / np.log(r)))
jmax = int(np.ceil(np.log(T) / np.log(r)))
t = np.concatenate([[0.0], r ** np.arange(jmin, jmax + 1)])
T = t[-1]


def chi2(z):
    return 0.5 * (spence(1 - z) - spence(1 + z))


def g(z):
    with np.errstate(divide='ignore', invalid='ignore'):
        v = (1 + z) * np.log1p(z) + np.where(z < 1, (1 - z) * np.log1p(-z), 0.0)
    return v


def tail(x, AT):
    E = AT - T / 2
    z = x / T
    with np.errstate(divide='ignore', invalid='ignore'):
        v = (2 * chi2(z) - np.where(x > 0, 2 * E * g(z) / np.maximum(x, 1e-300), 0.0)) / (3 * np.pi)
    v[0] = 0.0
    return v


t0 = time.time()
P = Problem(t, 'inner', tail=tail)
print('N', len(t), 'T', T, 'assembly', round(time.time() - t0, 1), flush=True)
# initial guess: from the full problem at the smallest a if available, else a smooth profile
try:
    S = np.load(sys.argv[4])
    a = S['a'][-1]; x = S['x']; th0 = np.interp(t * a, x, S['TH'][-1], right=np.pi / 6)
except Exception:
    th0 = (np.pi / 6) * t / (1 + t)
th, nr = P.solve(th0, 1.0, tol=1e-13, maxit=40, verbose=True)
A = P.A(th, 1.0)
np.savez('data/float/inner_%s.npz' % tag, t=t, th=th, A=A, res=nr, r=r, T=T)
print('max theta deg', np.degrees(th.max()), 'at t', t[np.argmax(th)], 'res', nr, 'time', round(time.time() - t0, 1))
# linearization row norm (L infinity) at the inner solution, excluding t = 0
J = np.eye(len(t)) - P.jac(th, 1.0)
idx = np.arange(1, len(t))
rows = np.sum(np.abs(J[np.ix_(idx, idx)]), axis=1)
print('inner ||DT||_inf (max row sum) = %.4f at t = %.3g' % (rows.max(), t[1:][np.argmax(rows)]))
