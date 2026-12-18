"""Rigorous tables of the reference wave on a grid of cells.

The interval 0 <= z <= pi of the strip variable is cut into N cells of equal length.  For the exact
solution (v, lam) of the certified disc centre we enclose, in ball arithmetic,

  at the edges z_j = pi j / N:   u, E = tan(u/2) = exp(l), A, theta, x (horizontal coordinate);
  on every cell:                 theta, d(theta)/dl of the certified polynomial, A, u, E.

The trigonometric polynomials vbar, vbar', D vbar and their derivatives are enclosed on a cell by their
Taylor polynomials of degree NT - 1 at the cell centre with the Lagrange remainder; the certificate error
|v - vbar|, |v' - vbar'|, |D v - D vbar| <= r_min and |lam - lambar| <= 4 r_min is added to the values.

Run:  python rig/table.py N [nproc]      (writes data/table_N.pkl)
"""
import os, pickle, sys, time
from multiprocessing import Pool
from flint import arb, arb_mat, arb_series, ctx, fmpz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refwave as rw

PREC = 384
NT = 20
KT = 10         # order of the Taylor models of theta, B on a cell


def pm(x):
    """The ball [-|x|, |x|]."""
    return arb(0, abs(arb(x)).upper())


def hull(a, b):
    return arb(a).union(arb(b))


def ser(b):
    """A ball as (mid mantissa, mid exponent, radius mantissa, radius exponent), exactly."""
    b = arb(b)
    m, e = b.mid().man_exp()
    rm, re = b.rad().man_exp()
    return (int(m), int(e), int(rm), int(re))


def unser(t):
    m = arb(fmpz(t[0])) * arb(2) ** t[1]
    r = arb(fmpz(t[2])) * arb(2) ** t[3]
    return m + arb(0, r.upper()) if t[2] else m


# ---------------------------------------------------------------------------------------------
# the conformal map of the strip
# ---------------------------------------------------------------------------------------------
NSER = 5          # images n = -NSER .. NSER-1 of the dual series


def r_derivs(z, h):
    """Enclosures of r, r', r'' at the ball z (0 <= z <= pi), r = u_h'."""
    pi = arb.pi()
    q = pi / (2 * h)
    r0 = arb(0); r1 = arb(0); r2 = arb(0)
    for n in range(-NSER, NSER):
        x = q * (z - (2 * n + 1) * pi)
        sech = 1 / x.cosh()
        th = x.tanh()
        r0 += sech
        r1 -= sech * th
        r2 += sech * (1 - 2 * sech * sech)
    # neglected images: |x| >= q (2 NSER - 1) pi... each term and its derivatives is at most 2 exp(-|x|) * 3
    tail = 12 * (-(q * (2 * NSER - 1) * pi)).exp() / (1 - (-(2 * q * pi)).exp())
    c = 2 * q
    return c * (r0 + pm(tail)), c * q * (r1 + pm(tail)), c * q * q * (r2 + pm(tail))


def u_of(z, h):
    """Enclosure of u_h(z) = int_0^z r for a ball 0 <= z <= pi."""
    pi = arb.pi()
    q = pi / (2 * h)
    u = arb(0)
    for n in range(-NSER, NSER):
        c = (2 * n + 1) * pi
        # 2 gd(x) = 4 atan(tanh(x/2))
        u += 4 * ((q * (z - c) / 2).tanh().atan() + (q * c / 2).tanh().atan())
    # neglected images: |2 gd(q(z-c)) + 2 gd(qc)| <= 2 * 2 exp(-q(|c| - pi)) * q * pi (mean value), summed
    tail = 8 * q * pi * (-(q * (2 * NSER - 1) * pi)).exp() / (1 - (-(2 * q * pi)).exp())
    return u + pm(tail)


def r_series(zb, hh, h):
    """Taylor series in s (z = zb + hh s, |s| <= 1) of r = u_h' at the ball zb, as an arb_series of length cap."""
    pi = arb.pi()
    q = pi / (2 * h)
    out = arb_series([arb(0)])
    for n in range(-NSER, NSER):
        x = arb_series([q * (zb - (2 * n + 1) * pi), q * hh])
        e = x.exp()
        out = out + 2 / (e + 1 / e)
    # neglected images: sech is analytic in |Im x| < pi/2; by Cauchy on a circle of radius 1 each Taylor
    # coefficient in x is at most 4 e exp(-|x0|), and q hh < 1
    X = q * (2 * NSER - 1) * pi - 1
    tail = 8 * arb(1).exp() * (-X).exp() / (1 - (-(2 * q * pi)).exp())
    out = out + arb_series([pm(tail)] * ctx.cap)
    return 2 * q * out


def shift_poly(P, s0, K):
    """Coefficients 0..K of P(s0 + t) in t."""
    out = []
    Q = list(P)
    f = arb(1)
    for n in range(K + 1):
        if n > 0:
            f = f * n
        out.append(horner(Q, s0) / f)
        Q = deriv(Q) if len(Q) > 1 else [arb(0)]
    return out


def tm_encl(cen, bal, K):
    """Enclosure on |s| <= 1 of a function with Taylor coefficients cen[0..K-1] at s = 0 and K-th Taylor
    coefficient enclosed by bal[K] at every point of the cell."""
    c = cen.coeffs(); b = bal.coeffs()
    c = c + [arb(0)] * (K + 1 - len(c)); b = b + [arb(0)] * (K + 1 - len(b))
    rad = arb(0)
    for k in range(1, K):
        rad += abs(c[k])
    rad += abs(b[K])
    return c[0] + pm(rad)


# ---------------------------------------------------------------------------------------------
# the certified data
# ---------------------------------------------------------------------------------------------
class Cert:
    def __init__(self):
        c = rw.load()
        self.v = c['v']
        self.M = len(self.v) - 1
        self.lam0 = c['lam']
        self.h = c['h']
        self.H = c['H']
        self.rmin = arb(c['b']['r_min'])
        self.lam = self.lam0 + pm(4 * self.rmin)
        self.d = [arb(0)] + [k * (self.h * k).tanh() for k in range(1, self.M + 1)]

    def point(self, z):
        """Enclosures at the exact solution of (w, X, Y) at a ball z:  X = r + H Dv, Y = -H v'."""
        v, d = self.v, self.d
        s = v[0]; s1 = arb(0); sd = arb(0)
        for k in range(1, self.M + 1):
            sk, ck = (k * z).sin_cos()
            s += 2 * v[k] * ck; s1 -= 2 * k * v[k] * sk; sd += 2 * d[k] * v[k] * ck
        e = pm(self.rmin)
        r = r_derivs(z, self.h)[0]
        return self.H * (s + e), r + self.H * (sd + e), -self.H * (s1 + e), r

    def A_of_w(self, w):
        return (self.lam - 2 * w) ** arb(1.5) / (3 * self.lam.sqrt())

    def xN(self, z, u):
        """Enclosure of the horizontal coordinate x = int_0^u cos(theta)/q du' of the exact solution at a ball z
        (u = u_h(z)):  x = (3/lam)^(1/3) (u + H vtilde(z)),  vtilde = 2 sum_k tanh(h k) v_k sin(k z)  the conjugate
        function in the strip (vtilde' = D v), and |D v - D vbar| <= r_min."""
        s = arb(0)
        for k in range(1, self.M + 1):
            s += 2 * (self.d[k] / k) * self.v[k] * (k * z).sin()
        xb = u + self.H * (s + pm(self.rmin * abs(z).upper()))
        return (3 / self.lam) ** (arb(1) / 3) * xb


def edge_job(args):
    j, N = args
    ctx.prec = PREC
    C = Cert()
    pi = arb.pi()
    if j == 0:
        w, X, Y, r = C.point(arb(0))
        return j, dict(u=ser(0), E=ser(0), A=ser(C.A_of_w(w)), th=ser(0), r=ser(r), XY=ser((X * X + Y * Y).sqrt()), x=ser(0))
    z = pi * j / N
    w, X, Y, r = C.point(z)
    if j == N:
        return j, dict(u=ser(pi), E=None, A=ser(C.A_of_w(w)), th=ser(0), r=ser(r), XY=ser((X * X + Y * Y).sqrt()),
                       x=ser(C.xN(z, pi)))
    u = u_of(z, C.h)
    return j, dict(u=ser(u), E=ser((u / 2).tan()), A=ser(C.A_of_w(w)), th=ser(arb.atan2(Y, X)), r=ser(r),
                   XY=ser((X * X + Y * Y).sqrt()), x=ser(C.xN(z, u)))


def horner(P, s):
    out = arb(0)
    for c in reversed(P):
        out = out * s + c
    return out


def deriv(P):
    return [n * P[n] for n in range(1, len(P))]


def cell_chunk(args):
    j0, j1, N = args
    ctx.prec = PREC
    C = Cert()
    pi = arb.pi()
    M = C.M
    hh = pi / (2 * N)                       # half length of a cell in z
    # weights w[k][n] = c_k (k hh)^n / n!,  and the same with d_k c_k
    Wc = arb_mat(M, NT, 0); Wd = arb_mat(M, NT, 0)
    for k in range(1, M + 1):
        t = arb(1)
        for n in range(NT):
            Wc[k - 1, n] = C.v[k] * t
            Wd[k - 1, n] = C.d[k] * C.v[k] * t
            t = t * (k * hh) / (n + 1)
    # remainders of the j-th z-derivative: 2 sum_k |c_k| k^j (k hh)^(NT-j) / (NT-j)!
    def rem(coef, jd):
        s = arb(0)
        f = arb(1)
        for n in range(1, NT - jd + 1):
            f *= n
        for k in range(1, M + 1):
            s += abs(coef[k]) * arb(k) ** jd * (k * hh) ** (NT - jd) / f
        return 2 * s
    dc = [C.d[k] * C.v[k] for k in range(M + 1)]
    remc = [rem(C.v, jd) for jd in range(4)]
    remd = [rem(dc, jd) for jd in range(4)]
    def remT(coef, n):
        # |n-th Taylor coefficient in s of the part of degree >= NT| <= 2 sum_k |c_k| (k hh)^NT / (n! (NT-n)!)
        f = arb(1)
        for i in range(1, n + 1):
            f *= i
        for i in range(1, NT - n + 1):
            f *= i
        s = arb(0)
        for k in range(1, M + 1):
            s += abs(coef[k]) * (k * hh) ** NT
        return 2 * s / f
    remT_c = [remT(C.v, n) for n in range(KT + 3)]
    remT_d = [remT(dc, n) for n in range(KT + 3)]
    nc = j1 - j0
    Cm = arb_mat(nc, M, 0); Sm = arb_mat(nc, M, 0)
    for a in range(nc):
        z0 = pi * (2 * (j0 + a) + 1) / (2 * N)
        for k in range(1, M + 1):
            sk, ck = (k * z0).sin_cos()
            Cm[a, k - 1] = ck; Sm[a, k - 1] = sk
    MCc = Cm * Wc; MSc = Sm * Wc; MCd = Cm * Wd; MSd = Sm * Wd
    out = []
    sball = arb(0, 1)
    e = pm(C.rmin)
    for a in range(nc):
        j = j0 + a
        z0 = pi * (2 * j + 1) / (2 * N)
        zb = z0 + hh * sball
        def taylor(MC, MS, c0):
            P = []
            for n in range(NT):
                if n % 2 == 0:
                    P.append((2 if (n // 2) % 2 == 0 else -2) * MC[a, n])
                else:
                    P.append((-2 if ((n - 1) // 2) % 2 == 0 else 2) * MS[a, n])
            P[0] = P[0] + c0
            return P
        P1 = taylor(MCc, MSc, C.v[0])          # vbar
        P3 = taylor(MCd, MSd, arb(0))          # D vbar
        # derivatives in z: polynomials in s divided by powers of hh
        def ders(P, rems):
            cen, cel = [], []
            Q = P
            for jd in range(4):
                sc = hh ** jd
                cen.append(Q[0] / sc)
                cel.append((horner(Q, sball) + pm(rems[jd] * sc)) / sc)
                Q = deriv(Q)
            return cen, cel
        v_c, v_cell = ders(P1, remc)
        d_c, d_cell = ders(P3, remd)
        H = C.H
        r_c = r_derivs(z0, C.h)
        r_cell = r_derivs(zb, C.h)
        # r''' on the cell is not needed; X = r + H Dv, Y = -H v'
        Xc = r_c[0] + H * (d_c[0] + e); Yc = -H * (v_c[1] + e)
        X1c = r_c[1] + H * d_c[1]; Y1c = -H * v_c[2]              # derivatives of the certified polynomial
        Xl = r_cell[0] + H * (d_cell[0] + e); Yl = -H * (v_cell[1] + e)
        X1l = r_cell[1] + H * d_cell[1]; Y1l = -H * v_cell[2]
        X2l = r_cell[2] + H * d_cell[2]; Y2l = -H * v_cell[3]
        # the polynomial versions (no certificate error) for the derivatives of thetabar
        Xbc = r_c[0] + H * d_c[0]; Ybc = -H * v_c[1]
        Xbl = r_cell[0] + H * d_cell[0]; Ybl = -H * v_cell[1]
        n2c = Xbc * Xbc + Ybc * Ybc
        n2l = Xbl * Xbl + Ybl * Ybl
        tb1c = (Xbc * Y1c - Ybc * X1c) / n2c                      # thetabar'(z0)
        tb1l = (Xbl * Y1l - Ybl * X1l) / n2l                      # thetabar' on the cell (crude)
        tb2l = (Xbl * Y2l - Ybl * X2l) / n2l - 2 * (Xbl * Y1l - Ybl * X1l) * (Xbl * X1l + Ybl * Y1l) / (n2l * n2l)
        # theta of the exact solution on the cell: value at the centre, mean value theorem for thetabar,
        # and the certificate error at both ends
        th_c = arb.atan2(Yc, Xc)                                  # encloses theta(z0)
        thb_c = arb.atan2(Ybc, Xbc)
        err_th = (th_c - thb_c)                                   # not used: the error is bounded directly
        # |theta - thetabar| <= |(dX, dY)| / (|(X,Y)| - |(dX,dY)|)  with |(dX, dY)| <= sqrt2 H rmin
        dxy = (arb(2).sqrt() * H * C.rmin)
        eth = dxy / (n2l.sqrt() - dxy)
        th_cell = thb_c + hh * sball * tb1l + pm(eth)
        # u, E, vartheta = sin(u)/r = dz/dl
        u_c = u_of(z0, C.h)
        u_lo = u_of(z0 - hh, C.h) if j > 0 else arb(0)
        u_hi = u_of(z0 + hh, C.h) if j < N - 1 else pi
        vt_c = u_c.sin() / r_c[0]
        u_cell = hull(u_lo, u_hi)
        vt1l = u_cell.cos() - (u_cell.sin() / r_cell[0]) * r_cell[1] / r_cell[0]      # d(vartheta)/dz (crude)
        vt_cell = vt_c + hh * sball * vt1l
        # z0 := d(thetabar)/dl = vartheta thetabar'
        zl_c = vt_c * tb1c
        dz1 = vt1l * tb1l + vt_cell * tb2l                         # d/dz (vartheta thetabar') on the cell
        zl_cell = zl_c + hh * sball * dz1
        # second derivative in l of thetabar: vartheta d/dz (vartheta thetabar')
        zll_cell = vt_cell * dz1
        # A on the cell from w = H v
        w_cell = H * (v_cell[0] + e)
        A_cell = C.A_of_w(w_cell)
        A_c = C.A_of_w(H * (v_c[0] + e))
        # ---- Taylor models of order KT in s of thetabar, d_l thetabar, d_l^2 thetabar and Bbar = E/Abar
        K = KT
        ctx.cap = K + 1
        tms = []
        for base in (arb(0), sball):
            zb_ = z0 + hh * base
            if base is sball:
                # K-th derivative remainders of the truncated Taylor polynomials: 2 sum |c_k| (k hh)^NT / (NT-n)!
                pv = shift_poly(P1, base, K + 1); pd = shift_poly(P3, base, K)
                pv = [c + pm(remT_c[n]) for n, c in enumerate(pv)]
                pd = [c + pm(remT_d[n]) for n, c in enumerate(pd)]
            else:
                pv = P1[:K + 2]; pd = P3[:K + 1]
            vs = arb_series(pv[:K + 1])                                       # vbar
            v1s = arb_series([(n + 1) * pv[n + 1] / hh for n in range(K + 1)])   # vbar' (in z)
            ds = arb_series(pd[:K + 1])                                       # D vbar
            rs = r_series(zb_, hh, C.h)
            us = (hh * rs).integral() + (u_c if base is not sball else u_cell)
            Xs = rs + H * ds; Ys = -H * v1s
            ths = (Ys / Xs).atan()
            dl = us.sin() / (hh * rs)                                         # ds/dl
            zls = ths.derivative() * dl
            zlls = zls.derivative() * dl
            if j < N - 1:
                Es = (us / 2).tan()
                q2 = C.lam0 - 2 * H * vs
                Bs = Es * 3 * C.lam0.sqrt() / (q2 * q2.sqrt())
            else:
                Bs = None
            tms.append((ths, zls, zlls, Bs))
        thb_cell = tm_encl(tms[0][0], tms[1][0], K)
        zl_tm = tm_encl(tms[0][1], tms[1][1], K - 1)
        zll_tm = tm_encl(tms[0][2], tms[1][2], K - 2)
        th_tm = thb_cell + pm(eth)
        # relative error of A: (lam - 2w)^(3/2)/sqrt(lam) against the certified centre
        q2min = C.lam0 - 2 * w_cell.upper() - 8 * C.rmin
        epsA = 1.5 * (8 * C.rmin + 2 * H * C.rmin) / q2min * 1.01 + 2.02 * C.rmin / C.lam0
        if j < N - 1:
            B_tm = tm_encl(tms[0][3], tms[1][3], K) * (1 + pm(epsA)) / (1 - pm(epsA))
            B_c = tms[0][3].coeffs()[0] * (1 + pm(epsA)) / (1 - pm(epsA))
        out.append((j, dict(th=ser(th_tm.intersection(th_cell)), th_c=ser(th_c), zl=ser(zl_tm.intersection(zl_cell)), zl_c=ser(zl_c),
                            zll=ser(zll_tm.intersection(zll_cell)),
                            A=ser(A_cell), A_c=ser(A_c), u_c=ser(u_c), vt=ser(vt_cell), eth=ser(eth),
                            XY=ser(n2l.sqrt()), B=(ser(B_tm) if j < N - 1 else None), B_c=(ser(B_c) if j < N - 1 else None),
                            epsA=ser(epsA))))
    return out


def build(N, nproc=8):
    t0 = time.time()
    with Pool(nproc) as p:
        edges = dict(p.imap_unordered(edge_job, [(j, N) for j in range(N + 1)], chunksize=16))
        print('edges done', time.time() - t0, flush=True)
        step = 40
        cells = {}
        for res in p.imap_unordered(cell_chunk, [(j, min(j + step, N), N) for j in range(0, N, step)]):
            for j, dct in res:
                cells[j] = dct
    print('cells done', time.time() - t0, flush=True)
    return dict(N=N, edges=[edges[j] for j in range(N + 1)], cells=[cells[j] for j in range(N)], prec=PREC, NT=NT)


if __name__ == '__main__':
    N = int(sys.argv[1])
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    T = build(N, nproc)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'table_%d.pkl' % N)
    with open(path, 'wb') as f:
        pickle.dump(T, f)
    print('written', path)
