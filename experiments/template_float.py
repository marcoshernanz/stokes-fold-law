# template P_tau from the reference wave: inner part shifted by -tau, flat neck, outer part unchanged
import sys, numpy as np
sys.path.insert(0, 'num')
import lker
d = np.load('scratch/ref_6600.npz')
l0, le0, th0, A0, a0 = d['l'], d['le'], d['th'], d['A'], float(d['a'])
W0 = lker.Wave(l0, le0, th0, A0, a0)
res0 = W0.residual()
z0 = np.gradient(th0, l0)
def template(tau, lc):
    jc = np.searchsorted(le0, lc)          # edge index: le0[jc] >= lc
    lc = le0[jc]
    nn = max(int(round(tau / 0.015)), 1)
    le = np.concatenate([le0[:jc] - tau, np.linspace(lc - tau, lc, nn + 1), le0[jc + 1:]])
    thc = 0.5 * (th0[jc - 1] + th0[jc])
    th = np.concatenate([th0[:jc], np.full(nn, thc), th0[jc:]])
    lcen = np.concatenate([l0[:jc] - tau, 0.5 * (le[jc:jc + nn] + le[jc + 1:jc + nn + 1]), l0[jc:]])
    a = a0 * np.exp(-tau)
    du = np.diff(2 * np.arctan(np.exp(np.clip(le, -700, 700))))
    A = a + np.cumsum(np.sin(th) * du) - 0.5 * np.sin(th) * du
    return lker.Wave(lcen, le, th, A, a), jc, nn
lc = float(sys.argv[2]) if len(sys.argv) > 2 else -24.0
for tau in [float(t) for t in sys.argv[1].split(',')]:
    W, jc, nn = template(tau, lc)
    res = W.residual()
    # compare with the discretisation residual of the reference on the same cells
    ref = np.concatenate([res0[:jc], np.full(nn, np.nan), res0[jc:]])
    dres = res - ref
    print('tau = %g  a = %.3e  n = %d  neck cells %d  theta_c - pi/6 = %.3e' % (tau, W.a, len(W.l), nn, W.th[jc] - np.pi / 6))
    print('   max |res - res_ref| inner %.3e  outer %.3e ; neck max |res| %.3e' % (np.abs(dres[:jc]).max(), np.abs(dres[jc + nn:]).max(), np.abs(res[jc:jc + nn]).max()))
    k = np.nanargmax(np.abs(dres)); print('   location of max: l - lc = %.2f (shifted inner coordinates if negative)' % ((W.l[k] - le0[jc]) if k >= jc + nn else W.l[k] + tau - le0[jc]))
    D = W.Dmat(); R = np.abs(D).sum(1)
    Rref = np.abs(W0.Dmat()).sum(1) if tau == float(sys.argv[1].split(',')[0]) else Rref
    refR = np.concatenate([Rref[:jc], np.full(nn, np.nan), Rref[jc:]])
    print('   max row sum %.5f ; max |R - R_ref| inner %.2e outer %.2e ; neck rows: min %.5f max %.5f' % (R.max(), np.abs(R - refR)[:jc].max(), np.abs(R - refR)[jc + nn:].max(), R[jc:jc + nn].min(), R[jc:jc + nn].max()))
    wgt = np.minimum(np.exp(W.l), 1.0) ** 0.6
    Rw = (np.abs(D) * wgt[None, :]).sum(1) / wgt
    print('   weighted (u^0.6) max row sum %.5f' % Rw.max())
