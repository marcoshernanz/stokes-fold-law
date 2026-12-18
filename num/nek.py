# Nystrom solver for Nekrasov's equation and for the Longuet-Higgins-Fox / McLeod inner equation.
#   full:  theta(u) = (1/3pi) int_0^pi log|sin((u+s)/2)/sin((u-s)/2)| sin th(s)/(a + int_0^s sin th) ds,  a = 1/mu
#   inner: th(t)    = (1/3pi) int_0^inf log|(t+s)/(t-s)| sin th(s)/(1 + int_0^s sin th) ds
# f = sin th / A piecewise linear on the mesh (product integration, exact log moments on near panels,
# Gauss-Legendre elsewhere); A by the cumulative trapezoid rule; lam = c^2 = 3 exp(mean log A) (SSE Lemma 4.2).
import numpy as np

GX, GW = np.polynomial.legendre.leggauss(12)


def mesh(xmin, r, hmax, L=np.pi):
    x = [0.0, xmin]
    while True:
        h = min(x[-1] * (r - 1), hmax)
        if x[-1] + h >= L - 0.5 * h:
            break
        x.append(x[-1] + h)
        if h == hmax:
            break
    if x[-1] < L:
        n = int(np.ceil((L - x[-1]) / hmax))
        x += list(np.linspace(x[-1], L, n + 1)[1:])
    x = np.array(x)
    x[-1] = L
    return x


def _F0(y):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(y == 0, 0.0, y * np.log(np.abs(y)) - y)


def _F1(y):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(y == 0, 0.0, 0.5 * y * y * np.log(np.abs(y)) - 0.25 * y * y)


def _logmom(p, q, c):
    """int_p^q log|s-c| (q-s)/(q-p) ds and int_p^q log|s-c| (s-p)/(q-p) ds (exact)."""
    h = q - p
    yp, yq = p - c, q - c
    I0 = _F0(yq) - _F0(yp)
    I1 = _F1(yq) - _F1(yp)  # int (s-c) log|s-c|
    left = ((q - c) * I0 - I1) / h
    right = (I1 - (p - c) * I0) / h
    return left, right


def kernel(u, s, kind):
    if kind == 'full':
        return np.log(np.abs(np.sin(0.5 * (u + s)))) - np.log(np.abs(np.sin(0.5 * (u - s))))
    return np.log(np.abs(u + s)) - np.log(np.abs(u - s))


def assemble(x, targets, kind, near=3.0, chunk=200):
    """W[i, j] = int K(targets_i, s) phi_j(s) ds, phi_j the hat functions of mesh x."""
    N = len(x)
    p, q = x[:-1], x[1:]
    h = q - p
    mid = 0.5 * (p + q)
    sg = mid[:, None] + 0.5 * h[:, None] * GX[None, :]  # (P, G)
    wl = 0.5 * h[:, None] * GW[None, :] * (q[:, None] - sg) / h[:, None]
    wr = 0.5 * h[:, None] * GW[None, :] * (sg - p[:, None]) / h[:, None]
    W = np.zeros((len(targets), N))
    sings = [(-1.0, lambda u: u)]  # -log|s-u|
    if kind == 'full':
        sings += [(+1.0, lambda u: -u), (+1.0, lambda u: 2 * np.pi - u)]
    else:
        sings += [(+1.0, lambda u: -u)]
    for i0 in range(0, len(targets), chunk):
        u = targets[i0:i0 + chunk][:, None, None]
        Kv = kernel(u, sg[None], kind)  # (C, P, G)
        corr = np.zeros((u.shape[0], len(p)))
        corrL = np.zeros_like(corr)
        corrR = np.zeros_like(corr)
        for sgn, cfun in sings:
            c = cfun(u[:, :, 0])  # (C,1)
            dist = np.maximum(np.maximum(p[None] - c, c - q[None]), 0.0)
            isnear = dist < near * h[None]
            if not isnear.any():
                continue
            ii, kk = np.nonzero(isnear)
            # subtract singular log at Gauss points of near panels
            cc = c[ii, 0]
            Kv[ii, kk, :] -= sgn * np.log(np.abs(sg[kk] - cc[:, None]))
            L, R = _logmom(p[kk], q[kk], cc)
            corrL[ii, kk] += sgn * L
            corrR[ii, kk] += sgn * R
        Kv = np.where(np.isfinite(Kv), Kv, 0.0)
        Lw = np.einsum('cpg,pg->cp', Kv, wl) + corrL
        Rw = np.einsum('cpg,pg->cp', Kv, wr) + corrR
        Wc = np.zeros((u.shape[0], N))
        Wc[:, :-1] += Lw
        Wc[:, 1:] += Rw
        W[i0:i0 + chunk] = Wc
    return W


def cumtrap(x):
    """matrix C with (C v)_j = int_0^{x_j} v (trapezoid, v at nodes)."""
    N = len(x)
    h = np.diff(x)
    C = np.zeros((N, N))
    for j in range(1, N):
        C[j] = C[j - 1]
        C[j, j - 1] += 0.5 * h[j - 1]
        C[j, j] += 0.5 * h[j - 1]
    return C


class Problem:
    def __init__(self, x, kind='full', tail=None):
        self.x = x
        self.kind = kind
        self.W = assemble(x, x, kind) / (3 * np.pi)
        self.h = np.diff(x)
        self.tail = tail  # for inner: function giving extra rhs from s > x[-1]

    def A(self, th, a):
        st = np.sin(th)
        cs = np.concatenate([[0.0], np.cumsum(0.5 * self.h * (st[1:] + st[:-1]))])
        return a + cs

    def residual(self, th, a):
        A = self.A(th, a)
        r = th - self.W @ (np.sin(th) / A)
        if self.tail is not None:
            r -= self.tail(self.x, A[-1])
        return r

    def jac(self, th, a):
        A = self.A(th, a)
        st, ct = np.sin(th), np.cos(th)
        N = len(th)
        # dA_j/dth_l = C_jl cos th_l ; C cumulative trapezoid
        # J = I - W [diag(ct/A) - diag(st/A^2) C diag(ct)]
        WD = self.W * (st / A**2)[None, :]  # W diag(st/A^2)
        # (WD @ C) computed via reverse cumsum: (M C)_{il} = sum_{j} M_ij C_jl
        # C_jl = 0.5 h_{l-1} [l<=j, l>=1] + 0.5 h_l [l<j] ...  use explicit trapezoid structure:
        # C_jl = w_l^{(j)}: for l<j: 0.5(h_{l-1}+h_l) (h_{-1}=0), for l=j: 0.5 h_{j-1}, l>j: 0
        rc = np.cumsum(WD[:, ::-1], axis=1)[:, ::-1]  # rc[:, l] = sum_{j>=l} WD[:, j]
        hl = np.concatenate([[0.0], self.h])  # h_{l-1}
        hr = np.concatenate([self.h, [0.0]])  # h_l
        rc_gt = np.concatenate([rc[:, 1:], np.zeros((N, 1))], axis=1)  # sum_{j>l}
        MC = 0.5 * hl[None, :] * rc + 0.5 * hr[None, :] * rc_gt
        J = np.eye(N) - self.W * (ct / A)[None, :] + MC * ct[None, :]
        if self.tail is not None:
            # tail depends on A[-1]; dA[-1]/dth_l = C_{N-1,l} ct_l
            eps = 1e-7 * max(1.0, abs(A[-1]))
            dT = (self.tail(self.x, A[-1] + eps) - self.tail(self.x, A[-1] - eps)) / (2 * eps)
            cl = 0.5 * (hl + hr) * ct
            cl[-1] = 0.5 * hl[-1] * ct[-1]
            J -= np.outer(dT, cl)
        return J

    def solve(self, th, a, tol=1e-14, maxit=30, verbose=False, fix_ends=True):
        idx = np.arange(len(th))
        if fix_ends:
            idx = idx[1:-1] if self.kind == 'full' else idx[1:]
        for it in range(maxit):
            r = self.residual(th, a)
            nr = np.max(np.abs(r[idx]))
            if verbose:
                print(it, nr)
            if nr < tol:
                break
            J = self.jac(th, a)
            d = np.linalg.solve(J[np.ix_(idx, idx)], -r[idx])
            th = th.copy()
            th[idx] += d
            if np.max(np.abs(d)) < 1e-15:
                break
        return th, nr

    def lam(self, th, a):
        A = self.A(th, a)
        la = np.log(A)
        m = np.sum(0.5 * self.h * (la[1:] + la[:-1])) / np.pi
        return 3 * np.exp(m), m

    def dT_norm(self, th, a):
        idx = np.arange(1, len(th) - 1)
        J = np.eye(len(th)) - self.jac(th, a)
        return np.max(np.sum(np.abs(J[np.ix_(idx, idx)]), axis=1))


def mesh2(xref, jmin, r, hmax, L=np.pi):
    """0, then xref*r**j for j >= jmin while the step is below hmax, then uniform to L (exact powers)."""
    xs = [0.0]
    j = jmin
    while True:
        v = xref * r ** j
        xs.append(v)
        if v * (r - 1) >= hmax or v >= L:
            break
        j += 1
    n = int(np.ceil((L - xs[-1]) / hmax))
    xs += list(np.linspace(xs[-1], L, n + 1)[1:])
    x = np.array(xs)
    x[-1] = L
    return x, jmin
