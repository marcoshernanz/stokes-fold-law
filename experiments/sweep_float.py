# Floating point waves (not used in any proof): Newton's method for Nekrasov's equation on a geometric mesh, for 48
# values a = xref*r**j that are nodes of the mesh.
# The stored file data/float/sweep2_m.npz was made from the repository root with
#     python experiments/sweep_float.py 1.015 0.005 m 34
# Output: data/float/sweep2_<tag>.npz.
import numpy as np, time, sys
sys.path.insert(0, 'num')
from nek import *
r = float(sys.argv[1]); hmax = float(sys.argv[2]); tag = sys.argv[3]; stride = int(sys.argv[4])
xref = 1e-17
x, j0 = mesh2(xref, 0, r, hmax)
N = len(x); t0 = time.time()
P = Problem(x, 'full')
print('N', N, 'assembly', round(time.time() - t0, 1), flush=True)
jmax = int(np.floor(np.log(10 ** -2.5 / xref) / np.log(r)))
jlo = int(np.ceil(np.log(1e4)/np.log(r)))
js = np.arange(jmax, jlo - 1, -stride)
ks = js + 1  # node index of xref*r**j is j+1 (node 0 is 0)
assert np.allclose(x[ks], xref * r ** js, rtol=0, atol=0)
print('n a', len(ks), x[ks[0]], x[ks[-1]], flush=True)
th = 0.3 * np.sin(x); th, nr = P.solve(th, 0.25)
for mu in np.exp(np.linspace(np.log(4), np.log(1 / x[ks[0]]), 30)):
    th, nr = P.solve(th, 1 / mu)
TH = []; LAM = []; ML = []; RES = []
for i, k in enumerate(ks):
    a = x[k]
    if i >= 2:
        th = TH[-1] + (TH[-1] - TH[-2]) * (np.log(a / x[ks[i - 1]]) / np.log(x[ks[i - 1]] / x[ks[i - 2]]))
    th, nr = P.solve(th, a)
    lam, m = P.lam(th, a)
    TH.append(th.copy()); LAM.append(lam); ML.append(m); RES.append(nr)
    print(i, 'a=%.4e lam=%.16f res=%.1e' % (a, lam, nr), round(time.time() - t0), flush=True)
np.savez('data/float/sweep2_%s.npz' % tag, x=x, ks=ks, a=x[ks], TH=np.array(TH), lam=np.array(LAM), meanlog=np.array(ML), res=np.array(RES), r=r)
