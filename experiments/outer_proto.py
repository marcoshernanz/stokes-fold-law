# outer bordered problem on B = (u1, pi) in the variable tau, xi = l1 cosh(tau): collocation with step functions
#   h = Ktil h + P h_D + n_rho Y,   Ktil(tau, s) = [N(tau, s) - n_rho(tau)] V(s) du_s,   lam = (Y - int V h)/int rho
import sys, numpy as np
from scipy.special import spence
d = np.load('scratch/lin_ref.npz')
l, u, eps, rho, a = d['l'], d['u'], d['eps'], d['rho'], float(d['a'])
hper, Y1per, lam_true = d['hper'], d['Y1per'], float(d['lam'])
c0 = 1 / np.sqrt(3)
def Lams(x):      # int_0^x log(2 sinh t) dt, x >= 0
    return x * x / 2 - np.pi ** 2 / 12 + 0.5 * spence(1 - np.exp(-2 * x))
def Nint(t, s1, s2):
    """int_{s1}^{s2} (1/pi) log( sinh(t+s)/|sinh(t-s)| ) ds  for arrays (rows t, columns cells)."""
    T = t[:, None]
    up = Lams(T + s2[None, :]) - Lams(T + s1[None, :])
    def G(x):     # antiderivative in s of log(2|sinh(s - t)|): sign(x) Lams(|x|), x = s - t
        return np.sign(x) * Lams(np.abs(x))
    lo = G(s2[None, :] - T) - G(s1[None, :] - T)
    return (up - lo) / np.pi
def setup(u1, delta, umax=np.pi - 2e-3):
    l1 = np.log(np.tan(u1 / 2)); lmax = np.log(np.tan(umax / 2))
    tmax = np.arccosh(np.exp(lmax - l1))
    n = int(np.ceil(tmax / delta))
    te = np.linspace(0, tmax, n + 1); tc = 0.5 * (te[1:] + te[:-1])
    lc = l1 + np.log(np.cosh(tc)); le = l1 + np.log(np.cosh(te))
    ue = 2 * np.arctan(np.exp(le)); du = np.diff(ue)
    f = lambda y: np.interp(lc, l, y)
    V = (c0 + f(eps)) / np.sin(2 * np.arctan(np.exp(lc)))        # V = (c0+eps)/sin u
    Vdu = (c0 + f(eps)) * np.diff(le)                             # V du = (c0+eps) dl
    rdu = f(rho) * du
    NI = Nint(tc, te[:-1], te[1:])                                # cell integrals in tau
    dsig = np.diff(te)
    Kmat = NI * (Vdu / dsig)[None, :]                             # int_cell N V du
    Nrho = NI @ (rdu / dsig)
    # the last piece (umax, pi): N(tau, inf) = 2 tau/pi
    m = l > lmax
    Vtail = np.sum((c0 + eps[m]) * np.gradient(l)[m]); rtail = np.sum(rho[m] * np.gradient(u)[m])
    Ninf = 2 * tc / np.pi
    return dict(l1=l1, tc=tc, te=te, lc=lc, Vdu=Vdu, rdu=rdu, Kmat=Kmat, Nrho=Nrho, Ninf=Ninf, Vtail=Vtail, rtail=rtail, n=n, du=du)
def poisson(S, nphi=200000):
    """P h_D at the collocation points, h_D = hper on |xi| < l1 (even)."""
    x = (np.arange(nphi) + 0.5) / nphi            # phi = pi/2 * (1 - (1-x)^3)-type grading towards pi/2
    phi = (np.pi / 2) * (1 - (1 - x) ** 4); w = (np.pi / 2) * 4 * (1 - x) ** 3 / nphi
    xi = np.exp(S['l1']) * np.cos(phi)
    hD = np.interp(np.log(xi), l, hper, left=a)
    om = np.exp(S['tc'])[:, None]
    ker = lambda c: (om ** 2 - 1) / (om ** 2 - 2 * om * c + 1) / np.pi
    return (ker(np.cos(phi)[None, :]) + ker(-np.cos(phi)[None, :])) @ (w * hD)
for u1, delta in [(0.05, 0.02), (0.05, 0.01), (0.05, 0.005), (0.03, 0.01), (0.1, 0.01), (0.2, 0.01)]:
    S = setup(u1, delta); n = S['n']
    irho = S['rdu'].sum() + S['rtail']
    # tail cell treated as one extra unknown value? h near the trough is smooth: extend h by its last value
    K = S['Kmat'].copy(); K[:, -1] += S['Ninf'] * S['Vtail']
    nr = (S['Nrho'] + S['Ninf'] * S['rtail']) / irho
    Vfun = S['Vdu'].copy(); Vfun[-1] += S['Vtail']                 # functional int V h du
    Kt = K - nr[:, None] * Vfun[None, :]
    Z = np.linalg.inv(np.eye(n) - Kt)
    # validation against the true solution
    PhD = poisson(S)
    i1 = np.argmin(np.abs(l - S['l1'])); Y = np.interp(S['l1'], l, Y1per)
    hs = Z @ (PhD + nr * Y)
    lam = (Y - Vfun @ hs) / irho
    htrue = np.interp(S['lc'], l, hper)
    print('u1=%.2f delta=%.3f n=%d: lam/a solved %.5f true %.5f ; max|h - true|/a %.2e (max|h|/a %.3f)' % (u1, delta, n, lam / a, lam_true / a, np.abs(hs - htrue).max() / a, np.abs(htrue).max() / a))
    R = Z @ Kt                                                    # resolvent kernel (cell integrals)
    print('    ||Ktil|| = %.3f  ||(1-Ktil)^-1|| ~ 1 + %.3f   |Z n_rho| = %.3f  lam<-hD: %.3f  lam<-Y: %.3f  ||Z||_inf = %.3f' % (np.abs(Kt).sum(1).max(), np.abs(R).sum(1).max(), np.abs(Z @ nr).max(), np.abs(Vfun @ Z).sum() / irho, abs(1 - Vfun @ Z @ nr) / irho, np.abs(Z).sum(1).max()))
print('--- residual checks with the true solution')
for u1, delta in [(0.05, 0.01), (0.2, 0.01), (1.0, 0.01)]:
    S = setup(u1, delta); n = S['n']
    irho = S['rdu'].sum() + S['rtail']
    K = S['Kmat'].copy(); K[:, -1] += S['Ninf'] * S['Vtail']
    Nr = S['Nrho'] + S['Ninf'] * S['rtail']
    Vfun = S['Vdu'].copy(); Vfun[-1] += S['Vtail']
    htrue = np.interp(S['lc'], l, hper); Y = np.interp(S['l1'], l, Y1per)
    PhD = poisson(S)
    flux = lam_true * irho + Vfun @ htrue
    # direct check of the flux identity on the original grid
    m = l > S['l1']
    flux2 = lam_true * np.sum(rho[m] * np.gradient(u)[m]) + np.sum((c0 + eps[m]) * hper[m] * np.gradient(l)[m])
    print('u1=%.2f: flux %.5f (direct %.5f)  vs Y1per(l1)/a %.5f ;  int rho = %.4f, int V h/a = %.4f' % (u1, flux / a, flux2 / a, Y / a, irho, (Vfun @ htrue) / a))
    res = htrue - (K @ htrue + lam_true * Nr + PhD)
    print('   residual of the integral equation /a: max %.3e ; at tau=0.01,0.5,1,2,4: ' % (np.abs(res).max() / a), ' '.join('%+.3f' % (res[np.argmin(np.abs(S['tc'] - t))] / a) for t in [0.01, 0.5, 1, 2, 4]),
          ' PhD/a:', ' '.join('%+.3f' % (PhD[np.argmin(np.abs(S['tc'] - t))] / a) for t in [0.01, 0.5, 1, 2, 4]), ' h/a:', ' '.join('%+.3f' % (htrue[np.argmin(np.abs(S['tc'] - t))] / a) for t in [0.01, 0.5, 1, 2, 4]))
