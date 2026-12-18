import numpy as np, sys
sys.path.insert(0, 'num'); sys.path.insert(0, 'experiments')
from nek import *
import dtilde as dt
x = dt.x; sp = dt.sp; sw = dt.sw
i = 24
d = np.load('scratch/dtilde_%d.npy' % i, allow_pickle=True).item()
a = d['a']; rowidx = d['rowidx']; K = np.abs(d['K'].astype(float))
ur = x[rowidx]
print('a', a)
def wnorm(wfun, l1, label):
    m = sp > l1; r = ur > l1
    rs = (K[r][:, m] * (wfun(sp[m]) * sw[m])[None, :]).sum(1) / wfun(ur[r])
    k = np.argmax(rs)
    print('%-28s l1=%.0e  max=%.4f at u=%.3g ; rows: ' % (label, l1, rs[k], ur[r][k]), ' '.join('%.3f' % rs[np.argmin(np.abs(ur[r]-uu))] for uu in [1.5*l1, 3*l1, 10*l1, 100*l1, 0.1, 0.5, 1, 2, 3]))
for l1 in [1e-4, 1e-2]:
    for p in [0, -0.1, -0.2, -0.3, 0.2]:
        wnorm(lambda s: s**p, l1, 'u^%g' % p)
    for p, c in [(-0.2, 0.3), (-0.3, 0.3), (-0.2, 0.6), (-0.3, 0.6), (-0.3, 1.0), (-0.25, 0.45)]:
        wnorm(lambda s: s**p * np.exp(c*s), l1, 'u^%g exp(%g u)' % (p, c))
    for p, c in [(-0.2, 0.5), (-0.3, 0.5), (-0.3, 1.0), (-0.3, 2.0)]:
        wnorm(lambda s: s**p * (1 + c*(1-np.cos(s))), l1, 'u^%g (1+%g(1-cos))' % (p, c))
# theta-form D, from the discrete Jacobian
P = dt.P
th, nr = P.solve(dt.TH[i].copy(), a, tol=1e-13)
D = np.eye(len(x)) - P.jac(th, a)
D = np.abs(D[1:-1, 1:-1]); xi = x[1:-1]
def wnormD(wfun, l1, label):
    m = xi > l1
    rs = (D[m][:, m] * wfun(xi[m])[None, :]).sum(1) / wfun(xi[m])
    k = np.argmax(rs)
    print('D %-26s l1=%.0e  max=%.4f at u=%.3g ; rows: ' % (label, l1, rs[k], xi[m][k]), ' '.join('%.3f' % rs[np.argmin(np.abs(xi[m]-uu))] for uu in [1.5*l1, 3*l1, 10*l1, 100*l1, 0.1, 0.5, 1, 2, 3]))
for l1 in [0, 1e-4, 1e-2]:
    for p in [0, -0.1, -0.2, -0.3, 0.3, 0.6]:
        wnormD(lambda s: s**p, l1, 'u^%g' % p)
