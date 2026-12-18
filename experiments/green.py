# Green's function of |xi||D| - c0 on even functions (causal: vanishing at 0), and a check of
#   h = a eta + G[F],  F = (V sin u - c0) h + (Ldot/2pi) rho sin u - a (xi |D| eta - c0 eta),   xi = tan(u/2)
import numpy as np, sys, mpmath as mp
sys.path.insert(0, 'num'); sys.path.insert(0, 'experiments')
c0 = 1/np.sqrt(3)
sig = lambda P: -(P*mp.tan(mp.pi*P/2) + c0)
dsig = lambda P: -(mp.tan(mp.pi*P/2) + (mp.pi*P/2)/mp.cos(mp.pi*P/2)**2)
kap = float(mp.findroot(lambda k: k*mp.tanh(mp.pi*k/2) - c0, 0.7))
om = abs(complex(dsig(1j*kap)))
NR = 400
Pj = []
for j in range(1, NR+1):
    Pj.append(float(mp.findroot(sig, 2*j - c0/(np.pi*j))))
Pj = np.array(Pj); cj = np.array([float(-1/dsig(P)) for P in Pj])
print('kappa', kap, 'omega', om, 'P1..3', Pj[:3], 'c1..3', cj[:3], 'sum 2cj/Pj', np.sum(2*cj/Pj))
jj = np.arange(1, NR+1)
def Gp(rho):
    """G_+(rho) for an array rho > 0 (rho != 1)."""
    rho = np.asarray(rho, float)
    out = np.zeros_like(rho)
    big = rho > 1
    r = np.where(big, 1/rho, rho)                       # r < 1
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        lr = np.log(r)
        ser = -(1/np.pi)*np.log1p(-r**2)
        rem = np.zeros_like(r)
        for P, c, j in zip(Pj, cj, jj):
            rem += c*np.exp(P*lr) - np.exp(2*j*lr)/(np.pi*j)
    out = ser + rem
    out = out - np.where(big, (2/om)*np.sin(kap*np.log(rho)), 0.0)
    return out
def Gc(rho):
    """conjugate kernel: Y1 = Gc[F];  Gc(rho) = -c0 int_0^rho G_+ dr/r - 1_{rho>1}."""
    rho = np.asarray(rho, float)
    big = rho > 1
    r = np.where(big, 1/rho, rho)
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        lr = np.log(r)
        s = np.zeros_like(r)
        for P, c in zip(Pj, cj):
            s += (c/P)*np.exp(P*lr)
    tot = np.sum(cj/Pj)
    small = -c0*s                                         # rho<1: int_0^rho sum c r^P dr/r
    # rho>1: int_0^1 + int_1^rho [ -(2/om) sin(kap log r) + sum c r^-P ] dr/r
    lg = np.log(np.where(big, rho, 1.0))
    largev = -c0*(tot + (2/(om*kap))*(np.cos(kap*lg) - 1) + (tot - s)) - 1.0
    return np.where(big, largev, small)
if __name__ == '__main__':
    print('check: 2 c0 sum cj/Pj + 1 - 2 c0/(om kap) =', 2*c0*np.sum(cj/Pj) + 1 - 2*c0/(om*kap), ' (0 if Gc has no constant at infinity)')
    import check_robin as cr
    x = cr.x; hh = np.diff(x)
    for i in [24]:
        r = cr.lin(i); a = r['a']
        u = x; xi = np.tan(u/2); xi[-1] = 1e30
        eps = r['V']*np.sin(u) - c0
        s0 = a
        eta = 1/(1 + (xi/s0)**2); Deta = s0*(s0**2 - xi**2)/(xi**2 + s0**2)**2
        F = eps*r['hper'] + (r['Ldot']/(2*np.pi))*r['rho']*np.sin(u) - a*(xi*Deta - c0*eta)
        # quadrature in log xi over panels of the mesh (skip u=0 and u=pi nodes), 8-pt Gauss per panel with F interpolated linearly in log xi
        lx = np.log(xi[1:-1]); Fm = F[1:-1]
        gx, gw = np.polynomial.legendre.leggauss(16)
        def conv(kfun, xt):
            tot = 0.0
            lt = np.log(xt)
            for k in range(len(lx)-1):
                p, q = lx[k], lx[k+1]
                if abs(p-lt) < 1e-12 or abs(q-lt) < 1e-12 or (p < lt < q):
                    # split at the singularity
                    pts = [p, lt, q] if p < lt < q else [p, q]
                else:
                    pts = [p, q]
                for aa, bb in zip(pts[:-1], pts[1:]):
                    if bb - aa < 1e-14: continue
                    # graded sub-panels towards lt to resolve the log singularity
                    sub = [aa, bb]
                    if abs(aa-lt) < 1e-12: sub = [aa] + [aa + (bb-aa)*2.0**(-m) for m in range(30, -1, -1)]
                    if abs(bb-lt) < 1e-12: sub = [bb - (bb-aa)*2.0**(-m) for m in range(0, 31)] + [bb]
                    for a2, b2 in zip(sub[:-1], sub[1:]):
                        z = 0.5*(a2+b2) + 0.5*(b2-a2)*gx
                        Fz = Fm[k] + (Fm[k+1]-Fm[k])*(z-p)/(q-p)
                        tot += np.sum(0.5*(b2-a2)*gw*kfun(np.exp(lt - z))*Fz)
            # tails: s < xi[1] (F ~ F[1]*(s/xi1)^2 negligible) ; s > xi[-2]: F -> const = F[-2]
            Finf = Fm[-1]; rr = xt/xi[-2]
            if kfun is Gp:
                tot += Finf*np.sum(cj/Pj*rr**Pj) if rr < 1 else 0.0
            return tot
        print('a=%.3e' % a)
        for uu in [0.3*a, a, 3*a, 30*a, 1e3*a, 1e5*a, 1e-2, 0.1, 0.5, 1.0, 2.0, 3.0]:
            k = np.argmin(np.abs(u-uu)); xt = xi[k]
            hrep = a*eta[k] + conv(Gp, xt)
            print('  u=%.3e  h/a=%+.6f  rep/a=%+.6f   eps=%+.4f' % (u[k], r['hper'][k]/a, hrep/a, eps[k]))
