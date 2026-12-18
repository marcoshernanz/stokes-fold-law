"""Nekrasov's operator in the variable l = log tan(u/2) on a cell-centred grid (floating point).

k(x) = log coth(|x|/2),  K1(x) = int_0^x k = sign(x) (pi^2/4 - 2 chi_2(exp(-|x|))),
chi_2(y) = sum_{n odd} y^n / n^2 = (Li_2(y) - Li_2(-y))/2.
(KK f)(l) = (1/3pi) int k(l - l') f(l') dl'.
"""
import numpy as np
from scipy.special import spence


def chi2(y):
    """chi_2(y) = sum_{n odd} y^n/n^2 for 0 <= y <= 1, with full relative accuracy for small y."""
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    small = y < 0.2
    ys = y[small]; y2 = ys * ys
    acc = np.zeros_like(ys)
    for n in range(41, 0, -2):
        acc = acc * y2 + 1.0 / (n * n)
    out[small] = ys * acc
    yb = y[~small]
    out[~small] = 0.5 * (spence(1 - yb) - spence(1 + yb))      # Li2(y) = spence(1 - y)
    return out


def Kc(x):
    """int_{|x|}^inf k = 2 chi_2(exp(-|x|))."""
    return 2 * chi2(np.exp(-np.abs(x)))


def K1(x):
    ax = np.abs(x)
    return np.sign(x) * (np.pi ** 2 / 4 - Kc(ax))


def kk_matrix(l, le):
    """Matrix of KK on piecewise constant functions: rows l_i (centres), columns cells [le_j, le_{j+1}].
    The cell integrals of k are computed without cancellation far from the diagonal."""
    X = np.clip(le[None, :] - l[:, None], -700, 700)
    C = Kc(X)
    x1, x2 = X[:, :-1], X[:, 1:]
    c1, c2 = C[:, :-1], C[:, 1:]
    P = np.where(x1 >= 0, c1 - c2, np.where(x2 <= 0, c2 - c1, np.pi ** 2 / 2 - c1 - c2))
    return P / (3 * np.pi)


class Wave:
    def __init__(self, l, le, th, A, a):
        """l: cell centres, le: cell edges (le[0] = -inf, le[-1] = +inf allowed), th, A at the centres."""
        self.l, self.le, self.th, self.A, self.a = l, le, th, A, a
        self.du = np.diff(2 * np.arctan(np.exp(np.clip(le, -700, 700))))      # exact u-length of the cells
        self.S = 1 / np.cosh(l)
        self.dl = np.diff(np.clip(le, -700, 700))
        self.F = self.S * np.sin(th) / A
        self.C = self.S * np.cos(th) / A
        self.KK = kk_matrix(l, le)

    def residual(self):
        return self.th - self.KK @ self.F

    def Dmat(self):
        n = len(self.l)
        sc = np.cos(self.th) * self.du
        cum = np.tril(np.ones((n, n)), -1) + 0.5 * np.eye(n)        # int_{-inf}^{l_j} (midpoint, half cell at j)
        J = (cum * sc[None, :]) / self.A[:, None]
        return self.KK @ (np.diag(self.C) - self.F[:, None] * J)
