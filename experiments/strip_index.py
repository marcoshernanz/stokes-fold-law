# Floating-point check of the indices on functions of the period and of twice the period (paper, Sections 7.5 and 7.6).
# Usage, from the root of the repository: python experiments/strip_index.py 0,5,10,20,40,80 [hl] [ny]
# tau = 0 is the reference wave; tau > 0 shifts its inner part by tau (a template, not a solved wave).
# Count nonpositive eigenvalues of the form Q[Phi] = int_Sigma |grad Phi|^2 - int W(l) Phi(l,0)^2 dl
# on the strip Sigma = R x (0, pi/2), for the four symmetry classes (BC on theta = pi/2):
#   odd anti (DN): Dirichlet l<0, Neumann l>0      even anti (ND): Neumann l<0, Dirichlet l>0
#   even per  (NN)                                  odd per  (DD)
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, 'num')
import lker
d = np.load('scratch/ref_6600.npz')
l0, le0, th0, A0, a0 = d['l'], d['le'], d['th'], d['A'], float(d['a'])

def template(tau, lc=-24.0):
    if tau == 0:
        return lker.Wave(l0, le0, th0, A0, a0)
    jc = np.searchsorted(le0, lc); lc = le0[jc]
    nn = max(int(round(tau / 0.015)), 1)
    le = np.concatenate([le0[:jc] - tau, np.linspace(lc - tau, lc, nn + 1), le0[jc + 1:]])
    thc = 0.5 * (th0[jc - 1] + th0[jc])
    th = np.concatenate([th0[:jc], np.full(nn, thc), th0[jc:]])
    lcen = np.concatenate([l0[:jc] - tau, 0.5 * (le[jc:jc + nn] + le[jc + 1:jc + nn + 1]), l0[jc:]])
    a = a0 * np.exp(-tau)
    du = np.diff(2 * np.arctan(np.exp(np.clip(le, -700, 700))))
    A = a + np.cumsum(np.sin(th) * du) - 0.5 * np.sin(th) * du
    return lker.Wave(lcen, le, th, A, a)

def Wfun(wave):
    l, th, A = wave.l, wave.th, wave.A
    C = np.cosh(l) ** -1 * np.cos(th) / A
    z = np.gradient(th, l)
    W = C / 3 - z
    def f(x):
        y = np.interp(x, l, W)
        # tails: left W ~ exp(l - l[0]) decay (crest), right ~ exp(-(l - l[-1]))
        y = np.where(x < l[0], W[0] * np.exp(x - l[0]), y)
        y = np.where(x > l[-1], W[-1] * np.exp(-(x - l[-1])), y)
        return y
    return f, W

def p1(x):
    h = np.diff(x); n = len(x)
    K = sp.diags([np.r_[1 / h, 0] + np.r_[0, 1 / h], -1 / h, -1 / h], [0, 1, -1], shape=(n, n))
    M = sp.diags([np.r_[h / 3, 0] + np.r_[0, h / 3], h / 6, h / 6], [0, 1, -1], shape=(n, n))
    return K.tocsr(), M.tocsr()

def count(wave, bc, hl=0.05, ny=16, Lpad=(14.0, 12.0), k=40, verbose=False):
    Wf, _ = Wfun(wave)
    la = np.log(wave.a)
    x = np.arange(la - Lpad[0], Lpad[1] + 1e-9, hl)
    x = np.unique(np.r_[x, 0.0])
    y = np.linspace(0, np.pi / 2, ny + 1)
    Kx, Mx = p1(x); Ky, My = p1(y)
    K = sp.kron(Kx, My) + sp.kron(Mx, Ky)
    M = sp.kron(Mx, My).tocsr()
    # bottom (y=0) weighted 1D mass: int W phi_i phi_j, by 3-point Gauss-free lumping with W at nodes (trapezoid)
    hx = np.diff(x)
    wn = Wf(x) * (np.r_[hx, 0] + np.r_[0, hx]) / 2
    e0 = sp.csr_matrix(([1.0], ([0], [0])), shape=(ny + 1, ny + 1))
    B = sp.kron(sp.diags(wn), e0)
    Q = (K - B).tocsr()
    # boundary conditions on y = pi/2 (index ny)
    nx = len(x)
    I, J = np.meshgrid(np.arange(nx), np.arange(ny + 1), indexing='ij')
    top = (J == ny)
    if bc == 'DN':   drop = top & (x[I] <= 0)
    elif bc == 'ND': drop = top & (x[I] >= 0)
    elif bc == 'DD': drop = top
    else:            drop = np.zeros_like(top)
    keep = np.flatnonzero(~drop.ravel())
    Q = Q[keep][:, keep]; M = M[keep][:, keep]
    vals = sla.eigsh(Q, k=k, M=M, sigma=-2.0, which='LM', return_eigenvectors=False)
    vals = np.sort(vals)
    return vals

if __name__ == '__main__':
    taus = [float(t) for t in sys.argv[1].split(',')]
    hl = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    ny = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    for tau in taus:
        w = template(tau)
        out = []
        for bc in ['DN', 'ND', 'NN', 'DD']:
            v = count(w, bc, hl, ny)
            neg = int((v < 0).sum())
            small = v[(v > -0.02) & (v < 0.02)]
            out.append('%s: neg %2d (of %d found, max found %.3f) near0 %s' % (bc, neg, len(v), v.max(), np.array2string(small, precision=4)))
        print('tau %5.1f  a %.3e  log(1/a) %.1f  (kappa/pi)log(1/a) %.2f' % (tau, w.a, -np.log(w.a), 0.7143 / np.pi * -np.log(w.a)))
        for s in out: print('   ', s)
        sys.stdout.flush()
