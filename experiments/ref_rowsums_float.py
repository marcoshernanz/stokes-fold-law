import sys, numpy as np
sys.path.insert(0, 'num')
import lker
d = np.load('scratch/ref_6600.npz')
W = lker.Wave(d['l'], d['le'], d['th'], d['A'], float(d['a']))
res = W.residual()
print('n', len(W.l), 'dl range', W.dl[1:-1].min(), W.dl[1:-1].max(), ' first/last', W.dl[0], W.dl[-1])
print('max residual', np.abs(res).max(), 'at l=', W.l[np.abs(res).argmax()])
for lo, hi in [(-1e9, -60), (-60, -50), (-50, -45), (-45, -30), (-30, -10), (-10, 0), (0, 5), (5, 1e9)]:
    m = (W.l > lo) & (W.l <= hi)
    if m.any(): print('  l in (%g,%g]: max |res| %.2e   max|theta-pi/6| %.3e  max C %.4f  n=%d' % (lo, hi, np.abs(res[m]).max(), np.abs(W.th[m] - np.pi / 6).max(), W.C[m].max(), m.sum()))
# check A consistency: A = a + int S sin(theta)
Acum = W.a + np.cumsum(np.sin(W.th) * W.du) - 0.5 * np.sin(W.th) * W.du
print('max rel err A vs a + int S sin theta: %.2e' % np.abs(Acum / W.A - 1).max())
D = W.Dmat()
R = np.abs(D).sum(1)
print('max row sum |D| = %.4f at l = %.3f (u=%.3e)' % (R.max(), W.l[R.argmax()], 2 * np.arctan(np.exp(W.l[R.argmax()]))))
la = np.log(W.a)
for x in [-8, -4, -2, -1, 0, 1, 2, 3, 5, 8, 12, 20, 30, 40, 44, 46, 47, 48, 50, 52]:
    i = np.argmin(np.abs(W.l - (la + x)))
    print('   l - log a = %5.1f  u = %.2e  R = %.4f   theta = %.6f  C = %.4f  KK[C] = %.4f' % (x, 2 * np.arctan(np.exp(W.l[i])), R[i], W.th[i], W.C[i], (W.KK @ W.C)[i]))
print('sup C = %.4f, (pi/6) sup C = %.4f, sup KK[C] = %.4f' % (W.C.max(), np.pi / 6 * W.C.max(), (W.KK @ W.C).max()))
for p in [0.6, 0.3, -0.1, -0.2]:
    wgt = np.minimum(np.exp(W.l), 1.0) ** p if p > 0 else np.exp(p * W.l)
    Rw = (np.abs(D) * wgt[None, :]).sum(1) / wgt
    print('weight e^{%g l}%s: max weighted row sum %.4f at l=%.2f' % (p, ' (capped at 1)' if p > 0 else '', Rw.max(), W.l[Rw.argmax()]))
np.save('scratch/ref_D_6600.npy', D)
