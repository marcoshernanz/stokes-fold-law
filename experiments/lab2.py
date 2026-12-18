# Outer bordered mixed problem and the loop constants (float).
import numpy as np, sys
sys.path.insert(0, 'num'); sys.path.insert(0, 'experiments')
import green as gr
c0 = gr.c0
i = int(sys.argv[1]) if len(sys.argv) > 1 else 24
d = np.load('scratch/lab_%d.npy' % i, allow_pickle=True).item()
a = d['a']; Lg = d['Lg']; ug = d['ug']; eps = d['eps']; h = d['h']; rho = d['rho']; V = d['V']; KG = d['KG'].astype(float)
dL = Lg[1]-Lg[0]; s = np.exp(Lg); n = len(s)
Vt = 2*V/(1+s**2); rt = 2*rho/(1+s**2)
# Ldot from the full solution
import check_robin as cr
r = cr.lin(i); lam = r['Ldot']/(2*np.pi)
# Y1 = - int_0^xi (Vt h + lam rt) ds  (start: small xi where Vt h ~ h(0) V(0) * 2)
integrand = (Vt*h + lam*rt)*s
Y1 = -(np.cumsum(integrand) - 0.5*integrand)*dL - (Vt[0]*h[0]+lam*rt[0])*s[0]
print('a=%.3e lam=%.4e  Y1 at trough end = %.3e (should be 0), max|Y1|/a = %.3f, max|h|/a = %.3f' % (a, lam, Y1[-1], np.abs(Y1).max()/a, np.abs(h).max()/a))
def idx(uu): return np.argmin(np.abs(ug-uu))
def outer(l_u, verbose=True):
    j0 = idx(l_u); l = s[j0]
    so = s[j0+1:]; om = so/l + np.sqrt((so/l)**2 - 1); m = len(so)
    wq = so*dL
    O1, O2 = np.meshgrid(om, om, indexing='ij')
    with np.errstate(divide='ignore'):
        N = (1/np.pi)*np.log(np.abs(O1**2*O2**2 - 1)/np.abs(O1**2 - O2**2))
    for k in range(m):
        e = 1e-6*so[k]
        o2 = (so[k]+e)/l + np.sqrt(((so[k]+e)/l)**2 - 1)
        reg = (1/np.pi)*np.log(np.abs(om[k]**2*o2**2 - 1)/np.abs(om[k]**2 - o2**2)) + (1/np.pi)*np.log(e)
        N[k, k] = reg - (1/np.pi)*(np.log(wq[k]/2) - 1)
    # Dirichlet data: Poisson kernel, h_D(l cos phi), phi in (0, pi)
    ph = (np.arange(4000)+0.5)*np.pi/4000
    sD = l*np.abs(np.cos(ph))
    hD = np.interp(np.log(np.maximum(sD, s[0])), Lg, h)
    Pk = (om[:, None]**2 - 1)/(om[:, None]**2 - 2*om[:, None]*np.cos(ph)[None, :] + 1)/np.pi*(np.pi/4000)
    PhD = Pk @ hD
    # bordered system
    M = np.zeros((m+1, m+1))
    M[:m, :m] = np.eye(m) - N*(Vt[j0+1:]*wq)[None, :]
    M[:m, m] = -(N @ (rt[j0+1:]*wq))
    M[m, :m] = Vt[j0+1:]*wq
    M[m, m] = np.sum(rt[j0+1:]*wq)
    rhs = np.concatenate([PhD, [Y1[j0]]])
    sol = np.linalg.solve(M, rhs)
    if verbose:
        print('l(u)=%.3f: lam solved = %.4e (true %.4e);  max|h_> - true|/a = %.3e' % (l_u, sol[m], lam, np.abs(sol[:m]-h[j0+1:]).max()/a))
    Minv = np.linalg.inv(M)
    # norms: data (g0 in sup norm, f) -> (h sup norm, lam)
    hh_g = np.abs(Minv[:m, :m]).sum(1).max(); hh_f = np.abs(Minv[:m, m]).max()
    ll_g = np.abs(Minv[m, :m]).sum(); ll_f = abs(Minv[m, m])
    return j0, (hh_g, hh_f, ll_g, ll_f)
for l_u in [0.03, 0.05, 0.1, 0.2, 0.3]:
    j0, (hh_g, hh_f, ll_g, ll_f) = outer(l_u)
    # loop constants
    A = slice(idx(100*a), j0+1); B = slice(j0+1, n)
    absK = np.abs(KG)
    gam_A = (absK[A, A]*np.abs(eps[None, A])).sum(1).max()
    gam_AB = (absK[A, B]*np.abs(eps[None, B])).sum(1).max()
    kA = np.abs(KG[A, :] @ (rho*np.sin(ug))).max()          # response of the neck to the source  xi St / lam = rho sin u
    # conjugate kernel (bounded): crude sup|Gc| int |F| ds/s bounds
    Gcmax = 1 + 2*c0/(gr.om*gr.kap) + 2*c0*np.sum(gr.cj/gr.Pj)
    gc_A = Gcmax*np.sum(np.abs(eps[A]))*dL
    gc_AB = c0*np.sum(gr.cj/gr.Pj)*np.abs(eps[B]).max()
    kc = Gcmax*np.sum((rho*np.sin(ug))[A])*dL + c0*np.sum(gr.cj/gr.Pj)*1.0
    print('   bordered inverse: h<-g %.3f  h<-f %.3f  lam<-g %.3f  lam<-f %.3f' % (hh_g, hh_f, ll_g, ll_f))
    print('   neck: gam_A %.3f gam_AB %.4f kA %.4f | conj: sup|Gc| %.3f gc_A %.3f gc_AB %.3f kc %.3f' % (gam_A, gam_AB, kA, Gcmax, gc_A, gc_AB, kc))
    # inequalities in (hA, y, hB, lam):  x <= c + Mx
    Mx = np.zeros((4, 4))
    Mx[0, 0] = gam_A; Mx[0, 2] = gam_AB; Mx[0, 3] = kA
    Mx[1, 0] = gc_A; Mx[1, 2] = gc_AB; Mx[1, 3] = kc
    Mx[2, 0] = hh_g; Mx[2, 1] = hh_f
    Mx[3, 0] = ll_g; Mx[3, 1] = ll_f
    ev = np.abs(np.linalg.eigvals(Mx)).max()
    print('   spectral radius of the comparison matrix: %.3f' % ev, '   solution for c = (1, 1, 0, 0):', np.linalg.solve(np.eye(4)-Mx, [1, 1, 0, 0]) if ev < 1 else None)
