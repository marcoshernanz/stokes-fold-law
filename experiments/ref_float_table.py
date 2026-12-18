# float tables of the reference wave on a cell-centred grid in z (edges z_e, centres z_c)
import sys, time, numpy as np
sys.path.insert(0, 'rig')
from flint import arb, acb, ctx
import refwave as rw
ctx.prec = 320
N = int(sys.argv[1]) if len(sys.argv) > 1 else 6600
c = rw.load(); v, lam, h, H = c['v'], c['lam'], c['h'], c['H']; M = len(v) - 1
d = [arb(0)] + [k * (h * k).tanh() for k in range(1, M + 1)]
pi = arb.pi()
def ev(z):
    s = v[0]; s1 = arb(0); sd = arb(0)
    for k in range(1, M + 1):
        sk, ck = (k * z).sin_cos()
        s += 2 * v[k] * ck; s1 -= 2 * k * v[k] * sk; sd += 2 * d[k] * v[k] * ck
    return s, s1, sd
def point(z):
    s, s1, sd = ev(z)
    r, u = rw.r_and_u(z, h)
    w = H * s
    A = (lam - 2 * w) ** 1.5 / (3 * lam.sqrt())
    X = r + H * sd; Y = -H * s1
    th = arb.atan2(Y, X)
    l = (u / 2).tan().log() if z > 0 else arb(-1e300)
    return float(l), float(u), float(th), float(A), float(r)
t0 = time.time()
ze = [pi * j / N for j in range(N + 1)]
zc = [pi * (j + arb(1) / 2) / N for j in range(N)]
E = np.array([point(z) for z in ze[:-1]] + [(1e300, np.pi, 0.0, float('nan'), float('nan'))])
C = np.array([point(z) for z in zc])
a = E[0, 3]
print('a_ref = %.15e' % a, 'time', time.time() - t0)
np.savez('scratch/ref_%d.npz' % N, le=E[:, 0], ue=E[:, 1], the=E[:, 2], Ae=E[:, 3], l=C[:, 0], u=C[:, 1], th=C[:, 2], A=C[:, 3], r=C[:, 4], a=a, lam=float(lam), H=float(H))
