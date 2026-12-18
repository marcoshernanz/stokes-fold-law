# Z_a = a dV_a/da + d/du (V_a sin u): sign over (0, pi)?  and I(a) = int Z_a h^2 at folds.
import numpy as np
from scipy.interpolate import CubicSpline
R = np.load('scratch/robin_R.npy', allow_pickle=True).item()
S = np.load('data/float/sweep2_m.npz'); x = S['x']; h_ = np.diff(x)
lx = np.log(x[1:])
def deriv(f):
    cs = CubicSpline(lx, f[1:]); d = np.zeros_like(f); d[1:] = cs(lx, 1) / x[1:]; d[0] = f[1] / x[1]; return d
def integ(f): return 2 * np.sum(0.5 * h_ * (f[1:] + f[:-1]))
for i in sorted(R):
    r = R[i]; a = r['a']; th = r['th']; A = r['A']; v = r['v']; g = r['g']; V = r['V']
    aVa = -np.sin(th) * v / (3 * A) - np.cos(th) * g / (3 * A) - deriv(v)
    Z = aVa + deriv(V * np.sin(x))
    uZ = x * Z
    pos = uZ > 0
    print('a=%.3e  max u Z=%.3e min u Z=%.3e ; positive on u in: %s' % (a, uZ[1:-1].max(), uZ[1:-1].min(),
          ('[%.3g, %.3g] (in units of a: %.3g..%.3g), count %d' % (x[pos].min(), x[pos].max(), x[pos].min()/a, x[pos].max()/a, pos.sum())) if pos.any() else 'nowhere'))
    for uu in [0.1*a, a, 10*a, 1e3*a, 1e-3, 1e-2, 0.1, 0.5, 1, 2, 3]:
        k = np.argmin(np.abs(x - uu)); print('     u=%.3e (t=%.2e)  u*Z=%.4e   u*V=%.5f' % (x[k], x[k]/a, uZ[k], x[k]*V[k]))
    print('   int Z h^2 / a^2 = %.6f' % (integ(Z * r['hper']**2) / a**2))
    if i >= 12: break
