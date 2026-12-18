# Float check of the identities behind the derivative of S = <w, |D| w> (Babenko units) along the curve:
#   (1)  a dQ/da = (L / 3 pi) mean(hper),            Q = mean of q^2 over a period (Nekrasov units)
#   (2)  mean(hper) = (2/3) [ (L / 2 pi) mean(rho hper) - (Ldot / 2 pi) mean(hd rho) ],
#        hd = (3/2) q^3 cos(theta) - q X sin(theta),  X = x - (L / 2 pi) u   (Lop hd = (L / 2 pi) rho - 3/2)
#   (3)  S = (3/2) [ (2 pi / L) Q - (2 pi / L)^3 ]  against the finite differences of the sweep.
# Uses the linearisations stored by check_robin.py.
import numpy as np
R = np.load('scratch/robin_R.npy', allow_pickle=True).item()
S = np.load('data/float/sweep2_m.npz'); x = S['x']
h_ = np.diff(x)
def half(f): return np.sum(0.5 * h_ * (f[1:] + f[:-1]))
def ctrap(f): return np.concatenate([[0.0], np.cumsum(0.5 * h_ * (f[1:] + f[:-1]))])
for i in sorted(R):
    r = R[i]; a = r['a']; A = r['A']; th = r['th']; q = A ** (1 / 3); L = r['L']; lam = r['Ldot'] / (2 * np.pi)
    aQp = half((2 / 3) * q * q * r['g']) / np.pi
    m_h = half(r['hper']) / np.pi
    X = ctrap(np.cos(th) / q) - L / (2 * np.pi) * x
    hd = 1.5 * A * np.cos(th) - q * X * np.sin(th)
    rhs2 = (2 / 3) * (L / (2 * np.pi) * half(r['rho'] * r['hper']) / np.pi - lam * half(hd * r['rho']) / np.pi)
    print('a=%.2e  aQ\'/a=%.6f  (L/3pi) mean(hper)/a=%.6f   mean(hper)/a=%.6f  rhs(2)/a=%.6f' % (a, aQp / a, L / (3 * np.pi) * m_h / a, m_h / a, rhs2 / a))
