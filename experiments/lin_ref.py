# linearised quantities at the reference wave (floating point): v, g, h, Y1, lambda, eps, rho
import sys, numpy as np
sys.path.insert(0, 'num')
import lker
d = np.load('scratch/ref_6600.npz')
W = lker.Wave(d['l'], d['le'], d['th'], d['A'], float(d['a']))
D = np.load('scratch/ref_D_6600.npy')
n = len(W.l); a = W.a
r = -W.KK @ (a * W.F / W.A)
# scaled solve: unknown v * w with w = max(1, e^(l - l_a)) (v decays like a/u; an unscaled solve loses it)
wsc = np.maximum(1.0, np.exp(W.l - np.log(a)))
v = np.linalg.solve(np.eye(n) - D * wsc[:, None] / wsc[None, :], r * wsc) / wsc
ct, st = np.cos(W.th), np.sin(W.th)
cumh = np.cumsum(ct * v * W.du) - 0.5 * ct * v * W.du
g = (a + cumh) / W.A
q = W.A ** (1 / 3)
# stable evaluation: ydot = A g / q; xdot(pi) = Ldot/2 = -L F/(6 pi), xdot integrated backwards from the trough
u = 2 * np.arctan(np.exp(W.l))
Fa = np.sum(g * W.du)
L = 2 * np.sum(ct / q * W.du)
xdot_pi = -L * Fa / (6 * np.pi)
ref = (-ct * g / 3 - st * v) / q
back = np.cumsum((ref * W.du)[::-1])[::-1] - 0.5 * ref * W.du         # int_u^pi
xdot = xdot_pi - back
ydot = W.A * g / q
Y1 = q * (xdot * ct + ydot * st); h = q * (ydot * ct - xdot * st)
lam = xdot_pi / np.pi
# forward value of xdot(pi) for comparison (ill conditioned)
xdot_fwd = np.sum(ref * W.du)
hper = h + lam * u * q * st
Y1per = Y1 - lam * u * q * ct
z = np.gradient(W.th, W.l)
eps = W.C / 3 - z - 1 / np.sqrt(3)
rho = q * ct
np.savez('scratch/lin_ref.npz', l=W.l, le=W.le, u=u, th=W.th, A=W.A, v=v, g=g, h=h, Y1=Y1, hper=hper, Y1per=Y1per, lam=lam, eps=eps, rho=rho, z=z, a=a, F=W.F, C=W.C)
if __name__ == '__main__':
    print('a = %.6e  lam/a = %.6f  F(a)/a = %.6f  L = %.6f  xdot(pi)/a: from F %.5f, forward integral %.5f, Y1(0)/a = %.2e' % (a, lam / a, Fa / a, L, xdot_pi / a, xdot_fwd / a, Y1[0] / a))
    print('max|h|/a = %.4f  max|Y1|/a = %.4f  max |hper|/a %.4f max|Y1per|/a %.4f' % (np.abs(h).max() / a, np.abs(Y1).max() / a, np.abs(hper).max() / a, np.abs(Y1per).max() / a))
    la = np.log(a)
    for x in [-5, 0, 2, 5, 10, 20, 30, 40, 44, 46, 48, 50]:
        i = np.argmin(np.abs(W.l - la - x))
        print('  l-la=%5.1f u=%.2e  h/a=%+.5f  Y1/a=%+.5f hper/a=%+.5f Y1per/a=%+.5f v=%+.3e  g=%+.3e eps=%+.2e' % (x, u[i], h[i] / a, Y1[i] / a, hper[i] / a, Y1per[i] / a, v[i], g[i], eps[i]))
    # check: A g = h cos + Y1 sin
    print('max |A g - h cos - Y1 sin|/a = %.2e' % (np.abs(W.A * g - h * ct - Y1 * st).max() / a))
