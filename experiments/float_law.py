# Floating-point data for the figures of the paper (not used in any proof): for the 48 waves of the sweep,
# the scaled wavelength derivative lamh = Ldot/(2 pi a), the pairing qq = (1/a) int_0^pi rho hper du, the
# wavelength L, dS/da and dE/da (Babenko units) from the identities of Section 7 of the paper; and a few profiles theta_a(u).
# Output: data/float_law.json.   Run: python experiments/float_law.py
import numpy as np, sys, json
sys.path.insert(0, 'num')
from nek import *
S = np.load('data/float/sweep2_m.npz')
x = S['x']; A_ = S['a']; TH = S['TH']
P = Problem(x, 'full')
h_ = np.diff(x)
def ctrap(f): return np.concatenate([[0.0], np.cumsum(0.5 * h_ * (f[1:] + f[:-1]))])
def half(f): return np.sum(0.5 * h_ * (f[1:] + f[:-1]))
out = dict(a=[], lamh=[], qq=[], L=[], dS=[], dE=[], prof={})
for i in range(len(A_)):
    a = A_[i]; th, nr = P.solve(TH[i].copy(), a, tol=1e-14)
    A = P.A(th, a); st, ct = np.sin(th), np.cos(th); q = A ** (1 / 3)
    J = P.jac(th, a); rhs = -a * (P.W @ (st / A**2))
    idx = np.arange(1, len(x) - 1)
    v = np.zeros_like(th); v[idx] = np.linalg.solve(J[np.ix_(idx, idx)], rhs[idx])
    g = (a + ctrap(ct * v)) / A
    xdot = -ctrap(((g / 3) * ct + v * st) / q)
    h = A * g * ct - q * st * xdot
    Ldot = 2 * xdot[-1]; lam = Ldot / (2 * np.pi)
    hper = h + lam * x * q * st
    rho = q * ct; L = 2 * half(ct / q)
    X = ctrap(ct / q) - L / (2 * np.pi) * x
    hd = 1.5 * A * ct - q * X * st
    Q = half(q * q) / np.pi; k = 2 * np.pi / L
    qq = half(rho * hper) / a; lamh = lam / a
    cS = -(2 / 3) * half(hd * rho) / np.pi + 1.5 * k * k * (3 * k * k - Q)
    out['a'].append(float(a)); out['lamh'].append(float(lamh)); out['qq'].append(float(qq)); out['L'].append(float(L))
    Sb = 1.5 * (k * Q - k**3)
    dS = L / (3 * np.pi**2) * qq + cS * lamh
    out['dS'].append(float(dS)); out['dE'].append(float(3 * k**3 * (dS - 3 * np.pi * Sb / L * lamh)))
    if i in (6, 18, 30, 42):
        sel = np.arange(1, len(x) - 1, 6)
        out['prof']['%.3e' % a] = dict(u=[float(t) for t in x[sel]], th=[float(t) for t in th[sel]])
    print(i, '%.3e' % a, '%.5f %.5f %.6f' % (lamh, qq, L), nr, flush=True)
json.dump(out, open('data/float_law.json', 'w'))
