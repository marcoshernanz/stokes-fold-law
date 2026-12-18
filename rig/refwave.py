"""The reference wave: the solution at the centre of the last disc of the certified curve.

The certificate gives a trigonometric polynomial vbar(z) = c_0 + 2 sum_k c_k cos(kz) and a number lam;
the true solution v of the strip-mapped Babenko system satisfies sum_k max(1,|k|) |v_k - vbar_k| <= r
(two-sided coefficients), with r in the bound file.  Here u = u_h(z), r(z) = u_h'(z),

    r(z) = (pi/h) sum_n sech(pi (z - (2n+1) pi) / (2h)),

w = H v,  w_u = H v'/r,  |D|w = H (D v)/r with D of symbol k tanh(hk),

    theta = atan2(-H v', r + H Dv),   A = (lam - 2w)^(3/2) / (3 sqrt(lam)),   a = A(0).
"""
import gzip, json, os
from flint import arb, ctx, fmpz

HERE = os.path.dirname(os.path.abspath(__file__))
CERT = os.path.join(HERE, '..', 'data', 'disc_0142.json.gz')
BOUND = os.path.join(HERE, '..', 'data', 'bounds_disc_0142.json')


def load():
    with gzip.open(CERT, 'rt') as f:
        c = json.load(f)
    with open(BOUND) as f:
        b = json.load(f)
    B = c['B']
    sc = arb(2) ** (-B)
    v = [arb(fmpz(int(n))) * sc for n in c['v'][0]]
    lam = arb(fmpz(int(c['lam'][0]))) * sc
    h = arb(float.fromhex(c['h']))
    H = arb(float.fromhex(c['Hc']))
    return dict(v=v, lam=lam, h=h, H=H, r=b['r_min'] if 'r_min' in b else None, b=b)


def r_and_u(z, h, nterms=6):
    """r(z) = u_h'(z) and u_h(z) for 0 <= z <= pi by the dual series (midpoint use; tails ~ exp(-pi^2 n/h))."""
    pi = arb.pi()
    r = arb(0)
    u = arb(0)
    for n in range(-nterms, nterms):
        x = pi * (z - (2 * n + 1) * pi) / (2 * h)
        r += 1 / x.cosh()
        # 2*gd(x) = 4 atan(tanh(x/2)); antiderivative of (pi/h) sech(pi(z-c)/(2h)) is 2 gd(x)
        u += 4 * (x / 2).tanh().atan() - 4 * ((pi * (-(2 * n + 1) * pi) / (2 * h)) / 2).tanh().atan()
    return r * pi / h, u
