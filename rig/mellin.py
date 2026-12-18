"""Constants of the corner flow (Part H): the symbol sigma(P) = -(P tan(pi P/2) + c0), c0 = 1/sqrt3, of
xi |D| - c0 on even functions of xi, and its causal Green's function

    G+(r) = sum_j c_j r^(P_j)  (r < 1),    -(2/omega) sin(kappa log r) + sum_j c_j r^(-P_j)  (r > 1).

kappa: the positive root of kappa tanh(pi kappa/2) = c0;  omega = tanh(pi kappa/2) + (pi kappa/2) sech^2(pi kappa/2);
P_j: the root of P tan(pi P/2) = -c0 in (2j - 1, 2j);  c_j = -1/sigma'(P_j) = P_j / ((pi/2)(P_j^2 + c0^2) - c0).
P -> P tan(pi P/2) is increasing between its poles for P > 1/pi, and x -> x tanh(pi x/2) is increasing, so the
roots are unique; they are enclosed by bisection with certified signs.
"""
from flint import arb, ctx

J = 300


def up(x):
    return arb(arb(x).upper())


def lo(x):
    return arb(arb(x).lower())


def bisect(f, a, b, n=110):
    """A root of the continuous function f in [a, b] (f(a) < 0 < f(b) certified), as a ball."""
    a = arb(a); b = arb(b)
    assert f(a) < 0 and f(b) > 0
    for _ in range(n):
        m = (a + b) / 2
        m = arb(m.mid())
        v = f(m)
        if v < 0:
            a = m
        elif v > 0:
            b = m
        else:
            break
    return a.union(b)


class Mellin:
    def __init__(self, nroots=J):
        pi = arb.pi()
        c0 = 1 / arb(3).sqrt()
        self.c0 = c0
        self.kappa = bisect(lambda x: x * (pi * x / 2).tanh() - c0, 0.5, 1.0)
        k = self.kappa
        th = (pi * k / 2).tanh()
        self.omega = th + (pi * k / 2) * (1 - th * th)
        # f(P) = P sin(pi P/2) + c0 cos(pi P/2) has the sign (-1)^j ... at 2j-1: sin = (-1)^(j+1), cos = 0
        self.P = []; self.c = []
        for j in range(1, nroots + 1):
            sgn = 1 if j % 2 == 0 else -1
            f = lambda P, sgn=sgn: sgn * (P * (pi * P / 2).sin() + c0 * (pi * P / 2).cos())
            # at 2j-1: f = sgn (2j-1)(-1)^(j+1) = -(2j-1) < 0;  at 2j: f = sgn c0 (-1)^j = c0 > 0
            P = bisect(f, 2 * j - 1, 2 * j)
            self.P.append(P)
            self.c.append(P / ((pi / 2) * (P * P + c0 * c0) - c0))
        self.J = nroots
        # tails, j > J:  P_j > 2j - 1,  c_j <= 1.01 (2/pi)/P_j
        Jn = arb(nroots)
        self.tail_c_over_P = 1.01 * (2 / pi) / (2 * (2 * Jn - 1))          # sum_{j>J} c_j/P_j <= sum 1.01 (2/pi)/(2j-1)^2
        self.sum_c_over_P = sum((c / P for c, P in zip(self.c, self.P)), arb(0)) + arb(0, self.tail_c_over_P.upper())

    def Gp_small(self, r):
        """Upper bound of G+(r) = sum c_j r^P_j for a ball 0 <= r < 1 (increasing in r)."""
        r = up(r)
        assert r < 1
        lr = r.log()
        s = arb(0)
        for c, P in zip(self.c, self.P):
            s += c * (P * lr).exp()
        # tail: sum_{j>J} c_j r^P_j <= 1.01 (2/pi) sum r^(2j-1)/(2j-1) <= 1.01 (2/pi) r^(2J+1) / ((2J+1)(1 - r^2))
        t = 1.01 * (2 / arb.pi()) * r ** (2 * self.J + 1) / ((2 * self.J + 1) * (1 - r * r))
        return up(s + t)

    def int_exp(self, x1, x2):
        """Upper bound of int_{x1}^{x2} sum_j c_j exp(-P_j x) dx for 0 <= x1 <= x2 (x2 may be None for infinity)."""
        s = arb(0)
        x1 = lo(x1)
        for c, P in zip(self.c, self.P):
            t = (-(P * x1)).exp()
            if x2 is not None:
                t = t - (-(P * up(x2))).exp()
            s += up((c / P) * t)
        return up(s + self.tail_c_over_P)


if __name__ == '__main__':
    ctx.prec = 128
    M = Mellin()
    print('kappa =', M.kappa.str(25), ' omega =', M.omega.str(25), ' 2/omega =', (2 / M.omega).str(12))
    print('P_1..3 =', [P.str(15) for P in M.P[:3]], ' c_1..3 =', [c.str(12) for c in M.c[:3]])
    print('sum c_j/P_j =', M.sum_c_over_P.str(10), ' G+(1/e) <=', M.Gp_small((-arb(1)).exp()).str(10))
    k = M.kappa; c0 = M.c0
    print('2 c0 sum c_j/P_j + 1 - 2 c0/(omega kappa) =', (2 * c0 * M.sum_c_over_P + 1 - 2 * c0 / (M.omega * k)).str(10))
