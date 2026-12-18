# Inner solution: h^ = A cos(th) - (2/3) A^(1/3) sin(th) int_0^t cos(th) A^(-1/3),  V^ = cos(th)/(3A) - th'
# C^ = int_0^inf (t V^)' h^2 dt ; and the full problem: I(a) = int_{-pi}^{pi} (a dV_a/da) h_a^2 du  ~ -2 a^2 C^
import numpy as np, sys
from scipy.interpolate import CubicSpline
KAP = 0.71430231616647916
I = np.load('data/float/inner_m20.npz'); t = I['t']; th = I['th']; A = I['A']
h_ = np.diff(t)
def ctrap(f): return np.concatenate([[0.0], np.cumsum(0.5 * h_ * (f[1:] + f[:-1]))])
lt = np.log(t[1:])
def dlog(f):
    cs = CubicSpline(lt, f[1:]); d = np.zeros_like(f); d[1:] = cs(lt, 1); return d   # t f'(t)
st, ct = np.sin(th), np.cos(th); q = A ** (1 / 3)
xh = ctrap(ct / q)
hh = A * ct - (2 / 3) * q * st * xh
tth = dlog(th)                       # t th'
tV = t * ct / (3 * A) - tth          # t V^
dtV = dlog(tV)                       # t (tV^)'
print('t V^ at t = 1e2..1e8:', [float(np.interp(np.log(T), lt, tV[1:])) for T in [1e2, 1e4, 1e6, 1e8]], ' 1/sqrt3 =', 1 / np.sqrt(3))
print('h^ at 0:', hh[0], ' sample of h^:', [float(np.interp(np.log(T), lt, hh[1:])) for T in [1, 10, 1e2, 1e3, 1e4, 1e5, 1e6]])
# amplitude of h^ far field: fit h^ = P cos(kap ln t) + Q sin(kap ln t)
for (lo, hi) in [(1e4, 1e6), (1e6, 1e8), (1e8, 1e10)]:
    m = (t > lo) & (t < hi)
    M = np.stack([np.cos(KAP * np.log(t[m])), np.sin(KAP * np.log(t[m]))], 1)
    c, res, *_ = np.linalg.lstsq(M, hh[m], rcond=None)
    print('fit on (%g, %g): P=%.6f Q=%.6f amp=%.6f  max resid %.2e' % (lo, hi, c[0], c[1], np.hypot(*c), np.max(np.abs(M @ c - hh[m]))))
# C^(R) = int_0^R (tV^)' h^2 dt = int (t(tV^)') h^2 dlog t
integrand = dtV * hh ** 2            # per d log t
cum = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(lt) * (integrand[2:] + integrand[1:-1]))])
for R in [1e1, 1e2, 1e3, 1e4, 1e6, 1e8, 1e10, 1e15]:
    print('C^(R=%g) = %.8f' % (R, np.interp(np.log(R), lt, cum)))
amp = np.hypot(*c)
print('kappa*amp^2 =', KAP * amp ** 2, ' kappa*amp^2/2 =', KAP * amp ** 2 / 2)
R = np.load('scratch/robin_R.npy', allow_pickle=True).item()
