# Check of the Robin (Schrodinger) form of the linearised problem and of the bilinear identity
#   Ldot_a <rho_a, h_b> - Ldot_b <rho_b, h_a> = 2 pi int (V_b - V_a) h_a h_b du   (integrals over one period)
import numpy as np, sys
sys.path.insert(0, 'num')
from nek import *
from scipy.interpolate import CubicSpline
S = np.load('data/float/sweep2_m.npz')
x = S['x']; A_ = S['a']; TH = S['TH']
P = Problem(x, 'full')
h_ = np.diff(x)
def ctrap(f):
    return np.concatenate([[0.0], np.cumsum(0.5 * h_ * (f[1:] + f[:-1]))])
def deriv(f):
    # derivative via cubic spline in log u on the geometric part
    lx = np.log(x[1:]); cs = CubicSpline(lx, f[1:])
    d = np.zeros_like(f); d[1:] = cs(lx, 1) / x[1:]; d[0] = f[1] / x[1]
    return d
def lin(i):
    a = A_[i]; th = TH[i].copy()
    th, nr = P.solve(th, a, tol=1e-14)
    A = P.A(th, a); st, ct = np.sin(th), np.cos(th)
    J = P.jac(th, a)
    rhs = -a * (P.W @ (st / A**2))
    idx = np.arange(1, len(x) - 1)
    v = np.zeros_like(th); v[idx] = np.linalg.solve(J[np.ix_(idx, idx)], rhs[idx])
    g = (a + ctrap(ct * v)) / A
    q = A ** (1 / 3)
    xdot = -ctrap(((g / 3) * ct + v * st) / q)
    h = A * g * ct - q * st * xdot
    Ldot = 2 * xdot[-1]            # increment of xdot over a full period
    hper = h + (Ldot / (2 * np.pi)) * x * q * st
    V = ct / (3 * A) - deriv(th)
    rho = q * ct
    F = np.sum(0.5 * h_ * (g[1:] + g[:-1]))
    L = 2 * np.sum(0.5 * h_ * ((ct / q)[1:] + (ct / q)[:-1]))
    return dict(a=a, th=th, A=A, v=v, g=g, h=h, hper=hper, V=V, rho=rho, Ldot=Ldot, F=F, L=L, nr=nr)
def integ(f):
    return 2 * np.sum(0.5 * h_ * (f[1:] + f[:-1]))
R = {}
for i in [0, 6, 12, 18, 24, 30, 36]:
    R[i] = lin(i)
    r = R[i]
    print('a=%.3e  F=a Phi\'=%.6e  Ldot=%.6e  -L F/(3pi)=%.6e  hper(0)/a=%.4f hper(pi)=%.3e' % (r['a'], r['F'], r['Ldot'], -r['L'] * r['F'] / (3 * np.pi), r['hper'][0] / r['a'], r['hper'][-1]))
ks = sorted(R)
for i in ks:
    for j in ks:
        if j <= i: continue
        ra, rb = R[i], R[j]
        lhs = ra['Ldot'] * integ(ra['rho'] * rb['hper']) - rb['Ldot'] * integ(rb['rho'] * ra['hper'])
        rhs = 2 * np.pi * integ((rb['V'] - ra['V']) * ra['hper'] * rb['hper'])
        print('a=%.2e b=%.2e  lhs=%.6e rhs=%.6e  ratio=%.5f' % (ra['a'], rb['a'], lhs, rhs, lhs / rhs))
np.save('scratch/robin_R.npy', R, allow_pickle=True)
