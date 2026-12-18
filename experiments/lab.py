# Laboratory for the a priori bound of h: neck operator T = G[eps .] and the mixed (Dirichlet on |xi|<l,
# Robin on |xi|>l) problem on the trough side.  Float only.
import numpy as np, sys
sys.path.insert(0, 'num'); sys.path.insert(0, 'experiments')
import green as gr
import check_robin as cr
from scipy.interpolate import CubicSpline
c0 = gr.c0
i = int(sys.argv[1]) if len(sys.argv) > 1 else 24
r = cr.lin(i); a = r['a']; u = cr.x
xi = np.tan(u/2)
eps_u = r['V']*np.sin(u) - c0
# uniform grid in L = log xi
dL = 0.02
Lg = np.arange(np.log(a*0.05), np.log(300.0), dL)
ug = 2*np.arctan(np.exp(Lg))
lxu = np.log(xi[1:-1])
def tog(f):
    return CubicSpline(lxu, f[1:-1])(Lg)
eps = tog(eps_u); hg = tog(r['hper']); rho = tog(r['rho']); Vg = tog(r['V'])
n = len(Lg)
# kernel matrix K[i,j] = int G+(exp(L_i - z)) phi_j(z) dz  (phi_j hat functions)
gx, gw = np.polynomial.legendre.leggauss(6)
def kernel_matrix(kfun, singular=True):
    K = np.zeros((n, n))
    # offsets m = i - j ; panel [L_j, L_j+dL] relative to L_i:  lam = L_i - z in [ (i-j-1) dL, (i-j) dL ]
    ms = np.arange(-(n-1), n)
    left = np.zeros(len(ms)); right = np.zeros(len(ms))   # weights of the panel [j, j+1] on nodes j and j+1, as function of m = i-j
    for k, m in enumerate(ms):
        lo, hi = (m-1)*dL, m*dL          # lam range; z = L_i - lam ; node j at lam = m dL, node j+1 at lam = (m-1) dL
        if singular and (m == 0 or m == 1 or m == 2 or m == -1):
            # graded quadrature towards lam = 0
            if m >= 1: edges = lo + (hi-lo)*np.concatenate([[0.0], 2.0**-np.arange(40, -1, -1.0)]) if m == 1 else np.linspace(lo, hi, 9)
            else: edges = hi - (hi-lo)*np.concatenate([[0.0], 2.0**-np.arange(40, -1, -1.0)]) if m == 0 else np.linspace(lo, hi, 9)
            edges = np.sort(edges)
        else:
            edges = np.array([lo, hi])
        wl = wr = 0.0
        for e0, e1 in zip(edges[:-1], edges[1:]):
            lam = 0.5*(e0+e1) + 0.5*(e1-e0)*gx
            kv = kfun(np.exp(lam)) * 0.5*(e1-e0)*gw
            wl += np.sum(kv*(lam-lo)/dL)      # weight on node j (lam = m dL = hi)
            wr += np.sum(kv*(hi-lam)/dL)      # weight on node j+1
        left[k] = wl; right[k] = wr
    for ii in range(n):
        m = ii - np.arange(n-1)              # panels j = 0..n-2
        k = m + (n-1)
        K[ii, :-1] += left[k]
        K[ii, 1:] += right[k]
    return K
KG = kernel_matrix(gr.Gp)
T = KG * eps[None, :]
rs = np.abs(KG) @ np.abs(eps)        # crude (nodal) row sums of |G+| |eps|
print('a = %.3e, grid %d' % (a, n))
def idx(uu): return np.argmin(np.abs(ug-uu))
for R0 in [30, 100, 300, 1000]:
    for u2 in [0.1, 0.3, 0.5, 1.0, 1.5, 2.0]:
        j0, j1 = idx(R0*a), idx(u2)
        g = (np.abs(KG[:, j0:j1+1]) * np.abs(eps[None, j0:j1+1])).sum(1)
        gin = g[j0:j1+1].max()
        print('R0=%5d u2=%.1f  gamma_n = %.3f (rows inside), int|eps|ds/s = %.3f' % (R0, u2, gin, np.sum(np.abs(eps[j0:j1+1]))*dL), end='')
        # true inverse norm of 1 - T restricted to [j0, j1]
        M = np.eye(j1-j0+1) - T[j0:j1+1, j0:j1+1]
        inv = np.linalg.inv(M)
        print('   ||(1-T)^-1||_inf = %.3f' % np.abs(inv).sum(1).max())
np.save('scratch/lab_%d.npy' % i, dict(a=a, Lg=Lg, ug=ug, eps=eps, h=hg, rho=rho, V=Vg, KG=KG.astype(np.float32)), allow_pickle=True)
# mixed problem on xi > l
def mixed(l_u):
    l = np.tan(l_u/2); j0 = idx(l_u) + 1
    s = np.exp(Lg[j0:]); om = s/l + np.sqrt((s/l)**2 - 1)
    Vt = 2*Vg[j0:]/(1+s**2)
    m = len(s)
    N = np.zeros((m, m))
    with np.errstate(divide='ignore'):
        O1, O2 = np.meshgrid(om, om, indexing='ij')
        N = (1/np.pi)*np.log(np.abs(O1**2*O2**2 - 1)/np.abs(O1**2 - O2**2))
    # diagonal: integrate the log singularity: local average over the cell in s: -(1/pi) log|s_i - s| avg + regular
    wq = s*dL                                  # ds = s dL
    for k in range(m):
        # regular part at the diagonal: N + (1/pi) log|xi - s|
        dd = (1/np.pi)*np.log(np.abs(om[k]**4 - 1)/np.abs(2*om[k]*(1 + om[k]**2)/ (om[k]**2+1)))   # placeholder, replaced below
        # use symmetric limit numerically
        e = 1e-6*s[k]
        o2 = (s[k]+e)/l + np.sqrt(((s[k]+e)/l)**2 - 1)
        reg = (1/np.pi)*np.log(np.abs(om[k]**2*o2**2 - 1)/np.abs(om[k]**2 - o2**2)) + (1/np.pi)*np.log(e)
        hcell = wq[k]
        N[k, k] = reg - (1/np.pi)*(np.log(hcell/2) - 1)
    Top = N * (Vt*wq)[None, :]
    nn = np.abs(Top).sum(1).max()
    inv = np.linalg.inv(np.eye(m) - Top)
    resn = np.abs(inv).sum(1).max()
    # response to the source rho (Ldot term) and flux quantities
    rt = 2*rho[j0:]/(1+s**2)
    Nrho = N @ (rt*wq)
    return nn, resn, np.sum(Vt*wq), np.sum(rt*wq), Nrho.max()
for l_u in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0]:
    nn, resn, iV, irho, nr = mixed(l_u)
    print('mixed: l(u)=%.2f  n = %.3f   ||(1 - N V)^-1||_inf = %.3f   int V = %.3f  int rho = %.3f  max N[rho] = %.3f' % (l_u, nn, resn, iV, irho, nr))
