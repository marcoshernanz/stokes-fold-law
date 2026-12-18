# Row sums of the linearisation in the variable log A:
#   Dt(u,s) = -(1/(3 pi A(u))) [cos th(u) Lam(u,s) - Lam(0,s) - int_0^u (cos th)'(sig) Lam(sig,s) dsig],
#   Lam(sig,s) = log|sin((sig+s)/2) sin((sig-s)/2)|
import numpy as np, sys
sys.path.insert(0, 'num')
from nek import *
S = np.load('data/float/sweep2_m.npz')
x = S['x']; A_ = S['a']; TH = S['TH']
P = Problem(x, 'full')
hh = np.diff(x)
gx, gw = np.polynomial.legendre.leggauss(8)
p, q = x[:-1], x[1:]
sp = (0.5*(p+q))[:, None] + 0.5*hh[:, None]*gx[None, :]
sw = 0.5*hh[:, None]*gw[None, :]
sp = sp.ravel(); sw = sw.ravel()
def F0(y):
    ay = np.abs(y)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(ay == 0, 0.0, y*np.log(ay) - y)
def panel_int_Lam(s):
    # int over each panel [p,q] of Lam(sig, s) dsig, for an array of s (shape M) -> (P, M)
    # Lam = log|sig+s| + log|sig-s| + smooth(sig+s) + smooth(sig-s) - 2 log 2, smooth(y) = log|sin(y/2)/(y/2)|
    out = np.empty((len(p), len(s)))
    for sgn in (+1, -1):
        c = -sgn*s[None, :]
        t = F0(q[:, None] - c) - F0(p[:, None] - c)
        if sgn == 1: out[:] = t
        else: out += t
    mid = 0.5*(p+q)[:, None]
    def sm(y):
        y = np.abs(y)
        # handle y near 2 pi: sin(y/2) -> small; log|sin(y/2)| - log(y/2)
        with np.errstate(divide='ignore'):
            return np.log(np.abs(np.sin(0.5*y))) - np.log(0.5*y)
    # 3-point Gauss for the smooth part
    g3x, g3w = np.polynomial.legendre.leggauss(3)
    for xx, ww in zip(g3x, g3w):
        sg = mid + 0.5*hh[:, None]*xx
        out += 0.5*hh[:, None]*ww*(sm(sg + s[None, :]) + sm(sg - s[None, :]) - 2*np.log(2.0))
    return out
def Lam(u, s):
    with np.errstate(divide='ignore'):
        return np.log(np.abs(np.sin(0.5*(u+s)))) + np.log(np.abs(np.sin(0.5*(u-s))))
def rows(i, rowidx, chunk=600):
    a = A_[i]; th = TH[i].copy()
    th, nr = P.solve(th, a, tol=1e-13)
    A = P.A(th, a); ct = np.cos(th)
    dct = np.diff(ct)/hh       # (cos th)' on panels
    K = np.empty((len(rowidx), len(sp)))
    for j0 in range(0, len(sp), chunk):
        s = sp[j0:j0+chunk]
        PI = panel_int_Lam(s) * dct[:, None]
        cum = np.concatenate([np.zeros((1, len(s))), np.cumsum(PI, axis=0)], axis=0)   # int_0^{x_k}
        for r, k in enumerate(rowidx):
            K[r, j0:j0+chunk] = -(ct[k]*Lam(x[k], s) - Lam(0.0, s) - cum[k])/(3*np.pi*A[k])
    return a, th, A, K
if __name__ == '__main__':
    for i in [0, 12, 24, 36, 47]:
        rowidx = np.arange(1, len(x)-1, 12)
        a, th, A, K = rows(i, rowidx)
        rs = np.abs(K) @ sw
        k = np.argmax(rs)
        print('a=%.3e  max row sum Dt = %.4f at u=%.3e (u/a=%.3g);  D (theta form) = %.4f' % (a, rs[k], x[rowidx[k]], x[rowidx[k]]/a, P.dT_norm(th, a)))
        # profile of row sums
        for uu in [0.3*a, a, 3*a, 10*a, 100*a, 1e4*a, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1, 2, 3]:
            r = np.argmin(np.abs(x[rowidx]-uu)); print('   u=%.2e u/a=%.2e rs=%.4f' % (x[rowidx[r]], x[rowidx[r]]/a, rs[r]), end='')
        print()
        np.save('scratch/dtilde_%d.npy' % i, dict(a=a, rowidx=rowidx, K=K.astype(np.float32)), allow_pickle=True)
