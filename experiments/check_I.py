import numpy as np, sys
from scipy.interpolate import CubicSpline
R = np.load('scratch/robin_R.npy', allow_pickle=True).item()
S = np.load('data/float/sweep2_m.npz'); x = S['x']; h_ = np.diff(x)
lx = np.log(x[1:])
def deriv(f):
    cs = CubicSpline(lx, f[1:]); d = np.zeros_like(f); d[1:] = cs(lx, 1) / x[1:]; d[0] = f[1] / x[1]; return d
def integ(f): return 2 * np.sum(0.5 * h_ * (f[1:] + f[:-1]))
for i in sorted(R):
    r = R[i]; a = r['a']; th = r['th']; A = r['A']; v = r['v']; g = r['g']
    aVa = -np.sin(th) * v / (3 * A) - np.cos(th) * g / (3 * A) - deriv(v)
    I = integ(aVa * r['hper'] ** 2); I2 = integ(aVa * r['h'] ** 2)
    # split by region
    m = x < 1e4 * a
    f = aVa * r['hper'] ** 2
    Iin = 2 * np.sum((0.5 * h_ * (f[1:] + f[:-1]))[m[1:]])
    print('a=%.3e  I/a^2=%.6f (with h: %.6f)  inner part(u<1e4 a)=%.6f   <rho,hper>/a=%.5f  Ldot/a=%.5f' % (a, I / a**2, I2 / a**2, Iin / a**2, integ(r['rho'] * r['hper']) / a, r['Ldot'] / a))
