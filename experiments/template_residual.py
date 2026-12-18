# Floating point check of the residual bound of the template (rig/tube.py, Section 3.2 of the paper):
# the template is built with a neck point lc much closer to the crest, where its residual is far above the
# discretisation error, and P - T P is compared with the rigorous bound computed for the same lc.
import sys, numpy as np
sys.path.insert(0, 'num')
import lker
d = np.load('scratch/ref_6600.npz'); a0 = float(d['a'])
l0, le0, th0, A0 = d['l'], d['le'], d['th'], d['A']
LC = float(sys.argv[1]); ntau = int(sys.argv[2])
jc = int(np.argmin(np.abs(le0[1:-1] - LC))) + 1          # edge index
lc = le0[jc]; dl = le0[jc + 1] - le0[jc]; tau = ntau * dl
W0 = lker.Wave(l0, le0, th0, A0, a0)
res0 = W0.residual()
u = lambda x: 2 * np.arctan(np.exp(x))
# reference values at the edge lc
Ac = np.exp(np.interp(lc, l0[1:-1], np.log(A0[1:-1])))
# template grid
le = np.concatenate([le0[:jc + 1] - tau, lc - tau + dl * np.arange(1, ntau + 1), le0[jc + 1:]])
lcen = np.concatenate([l0[:jc] - tau, lc - tau + dl * (np.arange(ntau) + 0.5), l0[jc:]])
th = np.concatenate([th0[:jc], np.full(ntau, np.pi / 6), th0[jc:]])
An = np.exp(-tau) * Ac + 0.5 * (u(lcen[jc:jc + ntau]) - u(lc - tau))
Alc = np.exp(-tau) * Ac + 0.5 * (u(lc) - u(lc - tau))
A = np.concatenate([np.exp(-tau) * A0[:jc], An, A0[jc:] + (Alc - Ac)])
W = lker.Wave(lcen, le, th, A, a0 * np.exp(-tau))
res = W.residual()
ref = np.concatenate([res0[:jc], np.zeros(ntau), res0[jc:]])          # discretisation error of the reference rows
r = res - ref
t = lcen[jc:jc + ntau] - (lc - tau); tp = lc - lcen[jc:jc + ntau]
print('lc = %.3f, tau = %.3f (a = %.3e); discretisation residual of the reference: %.2e' % (lc, tau, a0 * np.exp(-tau), np.abs(res0).max()))
print('template residual: inner rows max %.3e, outer rows max %.3e' % (np.abs(r[:jc]).max(), np.abs(r[jc + ntau:]).max()))
print('neck rows: max |res| = %.3e; ' % np.abs(r[jc:jc + ntau]).max(), ' '.join('t=%.1f: %.2e' % (t[k], abs(r[jc + k])) for k in range(0, ntau, max(1, ntau // 8))))
import json
np.save('scratch/template_res_neck.npy', np.column_stack([t, tp, r[jc:jc + ntau]]))
