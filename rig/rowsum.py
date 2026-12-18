"""Rigorous upper bounds for the (weighted) absolute row sums of the linearised Nekrasov operator at the
reference wave,

    R_w(l) = (1/w(l)) int |D(l, l'')| w(l'') dl'',    D(l, l'') = (1/3pi) S(l'') cos(theta(l'')) G_l(l''),
    G_l(l'') = PV int_{l''}^inf dl' / (sinh(l' - l) A(l')),

for all rows l in a cell, in ball arithmetic (paper, Section 3.1, the lemma on the row sums and its proof).  With E = exp(l),
B = E/A and kappa(x) = 2/(exp(2x) - 1):   E_l G_l(l'') = g_l(l'') = PV int_{l''}^inf B(l') kappa(l' - l) dl'.

Run:  python rig/rowsum.py N p [nproc]      weight w = min(E, 1)^p
"""
import os, pickle, sys, time
from multiprocessing import Pool
from flint import arb, ctx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table as tb

PREC = 128
_T = None


def hull(a, b):
    return arb(a).union(arb(b))


def up(x):
    return arb(arb(x).upper())


def ex(p):
    """The decimal number that the float p stands for (0.1, 0.6, 1e-6, ...) as a ball.  The exponents and radii of
    the paper are these decimal numbers, not the nearest binary doubles."""
    return arb(repr(float(p)))


def absup(x):
    return arb(abs(arb(x)).upper())


class Tab:
    """Derived cell quantities of the reference wave."""

    def __init__(self, N, first=0):
        """first > 0: only the cells and edges with index >= first are loaded (the others are None)."""
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'table_%d.pkl' % N)
        with open(path, 'rb') as f:
            T = pickle.load(f)
        self.N = N
        ed, ce = T['edges'], T['cells']
        del T
        un = lambda lst, key: [tb.unser(e[key]) if j >= first else None for j, e in enumerate(lst)]
        self.u = un(ed, 'u')
        self.E = [tb.unser(e['E']) if (e['E'] is not None and j >= first) else None for j, e in enumerate(ed)]          # E[N] = inf
        self.Ae = un(ed, 'A')
        self.the = un(ed, 'th')
        self.th = un(ce, 'th')
        self.A = un(ce, 'A')
        self.zl = un(ce, 'zl')
        self.zll = un(ce, 'zll')
        self.eth = un(ce, 'eth')
        self.thc = un(ce, 'th_c'); self.zlc = un(ce, 'zl_c')          # values at the cell centres
        self.uc = [tb.unser(c['u_c']) if (j >= first and 0 < j < N - 1) else None for j, c in enumerate(ce)]
        self.Ac = [tb.unser(c['A_c']) if (j >= first and 0 < j < N - 1) else None for j, c in enumerate(ce)]
        self.a = tb.unser(ed[0]['A'])
        self.du = [self.u[j + 1] - self.u[j] if j >= first else None for j in range(N)]
        self.ct = [t.cos() if t is not None else None for t in self.th]
        self.st = [t.sin() if t is not None else None for t in self.th]
        # cell enclosures of E, s~ = 2/(1+E^2), S = sin u
        self.B = [None] * N; self.F = [None] * N; self.Bp = [None] * N; self.st2 = [None] * N
        self.dl = [None] * N; self.C = [None] * N; self.lc = [None] * N
        for j in range(first, N):
            ucell = hull(self.u[j], self.u[j + 1])
            S = ucell.sin() if j not in (0, N - 1) else hull(arb(0), hull(self.u[j].sin(), self.u[j + 1].sin()))
            if 0 < j < N - 1:
                uc = tb.unser(ce[j]['u_c'])
                Ec = (uc / 2).tan()
                Ac = tb.unser(ce[j]['A_c'])
                Fcr = S * self.st[j] / self.A[j]                         # crude F on the cell
                d = hull((self.E[j + 1] / Ec).log(), (Ec / self.E[j]).log())
                d = arb(0, d.upper())
                self.dl[j] = (self.E[j + 1] / self.E[j]).log()
                self.lc[j] = Ec.log()
                self.B[j] = (Ec / Ac) * (d * (1 - Fcr)).exp()
                if ce[j].get('B') is not None:
                    self.B[j] = self.B[j].intersection(tb.unser(ce[j]['B']))
                self.st2[j] = hull(2 / (1 + self.E[j + 1] ** 2), 2 / (1 + self.E[j] ** 2))
                self.F[j] = self.st2[j] * self.B[j] * self.st[j]
                self.F[j] = hull(max(self.F[j].lower(), Fcr.lower()), min(self.F[j].upper(), Fcr.upper())) if self.F[j].overlaps(Fcr) else self.F[j]
                self.C[j] = self.st2[j] * self.B[j] * self.ct[j]
                self.Bp[j] = self.B[j] * (1 - self.F[j])
            else:
                self.F[j] = S * self.st[j] / self.A[j]
                self.C[j] = S * self.ct[j] / self.A[j]


def get_tab(N):
    global _T, CW
    if _T is None or _T.N != N:
        ctx.prec = PREC
        _T = Tab(N)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'colw_%d.pkl' % N)
        CW = {}
        if os.path.exists(path):
            with open(path, 'rb') as f:
                CW = {k: [arb(x) for x in v] for k, v in pickle.load(f).items()}
    return _T


CW = {}          # optional column weights (upper bounds on the cells), see rig/tube.py


def spec_list(ps):
    """Weights (p, key): row weight min(E,1)^p; key = None for the row sum itself, or the name of a column
    weight eta in CW, for  int |D(l, l'')| w(l'') eta(l'') dl'' / w(l)."""
    out = [(p, None) for p in ps]
    for key in sorted(CW):
        out += [(p, key) for p in ps]
    return out


def lam_row(T, t):
    """Lambda_j = log|1 - E_t^2 / E_j^2| for the edges j = 1..N-1, j != t."""
    N = T.N
    Et2 = T.E[t] ** 2
    out = [None] * (N + 1)
    for j in range(1, N):
        if j == t:
            continue
        q = Et2 / (T.E[j] ** 2)
        out[j] = (q - 1).log() if j < t else (-q).log1p()
    return out


def fx(x):
    """2x/(exp(2x)-1)."""
    x = arb(x)
    if x.contains(0):
        return arb(1) + arb(0, 4 * abs(x).upper())
    return 2 * x / (2 * x).expm1()


def psi(r):
    """Antiderivative of log|1 - rho^-2|."""
    r = arb(r)
    return (r - 1) * abs(r - 1).log() + (r + 1) * (r + 1).log() - 2 * r * r.log()


_cache = {}


def row_bound(args):
    N, i, ps = args
    T = get_tab(N)
    ctx.prec = PREC
    E, B, W, du = T.E, T.B, T.ct, T.du
    pi3 = 3 * arb.pi()
    if i not in _cache:
        _cache.clear()
        _cache[i] = lam_row(T, i)
    lo = _cache[i]
    hi = lam_row(T, i + 1)
    _cache[i + 1] = hi
    del _cache[i]
    El = hull(E[i], E[i + 1])
    Bi = B[i]
    # ---- h~_l(e_m) = int_{e_m}^inf (B(l') - B(l)) kappa(l' - l) dl'  at the edges, for all l in the row cell
    def gl(Ex):          # E_l * (-log tanh((e_{N-1} - l)/2)) at exp(l) = Ex
        return Ex * (-((E[N - 1] - Ex) / (E[N - 1] + Ex)).log())
    glast = (1 / T.A[N - 1]) * hull(gl(E[i]), gl(E[i + 1]))
    Hh = [None] * (N + 1)
    Hh[N - 1] = glast + Bi * hull(lo[N - 1], hi[N - 1])
    for m in range(N - 2, i + 1, -1):
        Hh[m] = Hh[m + 1] + (B[m] - Bi) * hull(lo[m + 1] - lo[m], hi[m + 1] - hi[m])
    Bph = hull(hull(T.Bp[i - 1], T.Bp[i]), T.Bp[i + 1])
    xmax = (E[i + 2] / E[i]).log(); xmin = (E[i - 1] / E[i + 1]).log()
    lnear = (E[i + 2] / E[i - 1]).log()
    IX = lnear * hull(fx(xmax), fx(xmin))
    Hh[i - 1] = Hh[i + 2] + Bph * IX
    for m in range(i - 2, 0, -1):
        Hh[m] = Hh[m + 1] + (B[m] - Bi) * hull(lo[m + 1] - lo[m], hi[m + 1] - hi[m])
    g = [None] * (N + 1)
    g[N] = arb(0)
    for m in range(1, N):
        if m != i and m != i + 1:
            g[m] = Hh[m] - Bi * hull(lo[m], hi[m])
    lt = hull(((E[i] - E[1]) / (E[i] + E[1])).log(), ((E[i + 1] - E[1]) / (E[i + 1] + E[1])).log())
    g[0] = g[1] + El * (1 / T.A[0]) * lt
    hR = Hh[i + 2]
    # ---- column sums
    out = []
    hnear = absup(hR) + absup(Bph) * lnear * up(fx(xmin))
    # int |log|1 - rho^-2|| drho over [E_{i-1}/E_{i+1}, E_{i+2}/E_i]; the logarithm is positive below 1/sqrt 2
    rmin = E[i - 1] / E[i + 1]; rmax = E[i + 2] / E[i]; rs2 = 1 / arb(2).sqrt()
    assert rmax > 1
    if rmin > rs2:
        dpsi = -(psi(rmax) - psi(rmin))
    else:
        dpsi = arb(max(float((-(psi(rmax) - psi(rmin))).upper()), float((2 * psi(rs2) - psi(rmin) - psi(rmax)).upper())))
    Wn = up(hull(hull(W[i - 1], W[i]), W[i + 1]))
    stn = up(T.st2[i - 1])
    near0 = Wn * (up(Bi) * stn * dpsi + hnear * (T.u[i + 2] - T.u[i - 1]) / E[i])
    far = list(range(i + 2, N)) + list(range(0, i - 1))
    col = {j: up(W[j]) * du[j] * max(absup(g[j]), absup(g[j + 1])) for j in far}
    for p, key in spec_list(ps):
        assert 0 <= p < 1
        def om_hi(j):        # sup of the weight min(E, 1)^p on the cell j
            e = E[j + 1]
            return arb(1) if (p == 0 or e is None or not (e < 1)) else e ** ex(p)
        om_lo = arb(1) if (p == 0 or E[i] > 1) else E[i] ** ex(p)
        cw = CW[key] if key is not None else None
        s = arb(0)
        for j in far:
            if cw is None:
                s += col[j] * om_hi(j)
            elif cw[j] != 0:
                s += col[j] * om_hi(j) * cw[j]
        near = near0 * om_hi(i + 1)
        if cw is not None:
            near = near * max(cw[i - 1], cw[i], cw[i + 1])
        R = (s / E[i] + near) / (pi3 * om_lo)
        out.append(float(R.upper()))
    return i, out


_ctil = {}


def ctil_list(T, key):
    """Upper bounds on the cells of  C eta + (F/A) int_0^u cos(theta) eta du'  for the column weight eta = CW[key]
    (eta = 1 for key = None: C + F u/A).  With this function, int |D(l, l'')| eta(l'') dl'' <= KK[ctil](l)."""
    if key not in _ctil:
        N = T.N
        cw = CW[key] if key is not None else [arb(1)] * N
        out = []
        cum = arb(0)
        for j in range(N):
            cum = up(cum + cw[j] * T.du[j])
            out.append(up(T.C[j]) * cw[j] + up(T.F[j]) * cum / arb(T.A[j].lower()))
        _ctil[key] = out
    return _ctil[key]


def crude_bound(args):
    """Rows near the two ends.  |D(l, l'')| dl'' <= (1/3pi) k(l - l') (C + F u/A)(l') dl' after exchanging the
    integrals, and k(x) <= CK exp(-x) for x >= 1, int k = pi^2/2.  Weight w = min(E, 1)^p, 0 <= p < 1."""
    N, i, ps = args
    T = get_tab(N)
    ctx.prec = PREC
    E = T.E
    pi = arb.pi()
    CK = 2 / (1 - arb(-1).exp())
    out = []
    for pf, key in spec_list(ps):
        assert 0 <= pf < 1
        p = ex(pf)
        ct_ = ctil_list(T, key)
        cwl = CW[key][N - 1] if key is not None else arb(1)
        if i < 2:
            # all rows l <= e_2
            lim = E[2] * arb(1).exp()
            near = arb(0); far = arb(0)
            for j in range(N):
                c = ct_[j]
                if j == 0 or E[j] < lim:
                    near = max(near, c)
                elif j < N - 1:
                    far += c * E[j] ** (p - 1) * (E[j + 1] / E[j]).log()
                else:
                    Al = arb(T.A[j].lower())
                    far += max(cwl, arb(1) if key is None else max(CW[key])) * (1 / Al) * (1 + pi / Al) * 2 * E[j] ** (p - 2) / (2 - p)
            R = ((arb(p).exp() + 1) * pi * pi / 2 * near + CK / (1 - p) * near + CK * E[2] ** (1 - p) * far) / (3 * pi)
        else:
            # all rows l >= e_i (i close to N); the weight is at most 1 and equal to 1 for E >= 1
            assert E[i] > 1
            lim = E[i] / arb(1).exp()
            near = arb(0); far = arb(0)
            for j in range(N):
                c = ct_[j]
                if j == N - 1 or E[j + 1] > lim:
                    near = max(near, c)
                else:
                    far += c * (E[j + 1] - E[j])
            R = (pi * pi / 2 * near + CK * far / E[i]) / (3 * pi)
        out.append(float(R.upper()))
    return i, out


def job(args):
    N, i, ps = args
    if i < 2 or i > N - 3:
        return crude_bound(args)
    r = row_bound(args)
    if i > N - 60:
        c = crude_bound(args)
        return i, [min(x, y) for x, y in zip(r[1], c[1])]
    return r


if __name__ == '__main__':
    N = int(sys.argv[1])
    ps = [float(x) for x in sys.argv[2].split(',')]
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    t0 = time.time()
    rows = list(range(0, N, step))
    with Pool(nproc) as pool:
        res = dict(pool.imap(job, [(N, i, ps) for i in rows], chunksize=max(1, len(rows) // (nproc * 8))))
    import numpy as np
    R = np.array([res[i] for i in rows])
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'rowsum_%d.npy' % N), np.column_stack([rows, R]))
    get_tab(N)
    specs = spec_list(ps)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'rowsum_%d.json' % N), 'w') as f:
        import json
        json.dump(dict(N=N, specs=[[p, key] for p, key in specs]), f)
    for k, (p, key) in enumerate(specs):
        col = R[:, k]
        print('p = %g, column weight %s: max %.5g at row %d   (time %.0f s)' % (p, key, np.nanmax(col), rows[int(np.nanargmax(col))], time.time() - t0))
