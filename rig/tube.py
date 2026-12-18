"""Part T: the template P_tau and the tube, for all tau >= 0 (a = a_ref exp(-tau)).

    P_tau(l) = theta0(l + tau)  (l <= lc - tau),   pi/6  (lc - tau < l < lc),   theta0(l)  (l >= lc).

Weighted norm  ||phi||_tau = sup |phi| / om_tau,   om_tau = om_in + om_out,
    om_in  = 1 (l <= lc - tau),  exp(-P1 (l - lc + tau)) (neck),  exp(-P1 tau) (l >= lc),
    om_out = exp(P2 (l - lc)) (l <= lc),  1 (l >= lc).

Every row l of the template is compared with a row l0 of the reference wave after a shift s (paper, Section 3.2, proof of the theorem on the tube):
    inner rows  l <= lc - tau:        l0 = l + tau,  s = tau;
    neck rows   lc - tau <= l <= lc:  l0 = lc,       s = lc - l;
    outer rows  l >= lc:              l0 = l,        s = 0.
The differences between the shifted template and the reference are bounded by majorants which do not depend on
tau and s; they are computed here from the table of the reference wave.

    python rig/tube.py N weights      writes data/colw_N.pkl  (column weights for rig/rowsum.py)
    python rig/rowsum.py N 0,0.6      row sums and weighted column sums of the reference wave
    python rig/tube.py N final        the constants of the tube
"""
import json, math, os, pickle, sys
import numpy as np
from flint import arb, ctx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rowsum as rs

HERE = os.path.dirname(os.path.abspath(__file__))
LC = float(os.environ.get("TUBE_LC", -26.0))          # the neck point lc (moved to the nearest edge)
XCUT = 16.0         # m* = lc + XCUT: columns beyond m* are treated by the crude far bound (inner, neck rows)
DELTA = 1e-6        # radius used for the tube (the fixed point lies in a smaller one)
P1 = 0.1            # decay of om_in into the neck
P2 = 0.6            # decay of om_out into the neck
# The floats DELTA, P1, P2 are labels (keys of the column sums, printing); every computation uses the decimal
# numbers 1e-6, 0.1, 0.6 themselves through ex().
ex = rs.ex


def up(x):
    return arb(arb(x).upper())


def lo(x):
    return arb(arb(x).lower())


def fl_up(x):
    return float(np.nextafter(float(arb(x).upper()), np.inf))


def fl_lo(x):
    return float(np.nextafter(float(arb(x).lower()), -np.inf))


def jup(v):
    """A stored upper bound, read back: one unit in the last place is added for the rounding of the conversion."""
    return arb(float(np.nextafter(float(v), np.inf)))


def jlo(v):
    return arb(float(np.nextafter(float(v), -np.inf)))


class Majorants:
    def __init__(self, N):
        ctx.prec = rs.PREC
        T = rs.get_tab(N)
        self.T = T; self.N = N
        E = T.E
        lfl = [float(E[j].log().mid()) for j in range(1, N)]
        jc = 1 + int(np.argmin(np.abs(np.array(lfl) - LC)))
        js = 1 + int(np.argmin(np.abs(np.array(lfl) - (lfl[jc - 1] + XCUT))))
        self.jc, self.js = jc, js
        self.lfl = [-math.inf] + lfl + [math.inf]
        Ec = E[jc]; Ac = T.Ae[jc]
        self.Ec, self.Ac = Ec, Ac
        Ec2 = up(Ec * Ec)
        self.Ec2 = Ec2
        Es2 = up(E[js] * E[js])
        self.Es2 = Es2
        bh = up(abs(Ac / Ec - 1))                                      # |rho' - 1|, rho' = Ac/Ec
        self.betahat = bh
        self.beta1 = up(bh + 2 * Ec2)
        self.beta = up((bh + 4 * Ec2) / (1 - bh - 4 * Ec2))            # beta'
        pi6 = arb.pi() / 6
        # ---- global constants of the reference wave
        Fmax = arb(0); Cmax = arb(0); cS = arb(0); cA = arb(0); thmax = arb(0)
        for j in range(N):
            Fmax = max(Fmax, up(T.F[j])); Cmax = max(Cmax, up(abs(T.C[j])))
            thmax = max(thmax, up(T.th[j]))
            Al = lo(T.A[j])
            cA = max(cA, up(T.u[j + 1] / Al))
            if 0 < j < N - 1:
                cS = max(cS, up(T.st2[j] * T.B[j]))
            else:
                cS = max(cS, up(rs.hull(T.u[j].sin(), T.u[j + 1].sin()) / Al), up(1 / Al) if j == N - 1 else arb(0))
        assert Fmax < 1.1 and thmax < 0.6
        self.Fmax, self.Cmax, self.cS, self.cA, self.thmax = Fmax, Cmax, cS, cA, thmax
        self.cosmin = lo((thmax + 2 * ex(DELTA)).cos())
        # ---- sign of theta0: negative parts of sin(theta0) only in the two end cells
        neg = [arb(0)] * N
        for j in range(N):
            sl = T.st[j].lower()
            if sl < 0:
                neg[j] = up(-sl)
        assert all(neg[j] == 0 for j in range(1, N - 1)), 'sin(theta0) not positive on an interior cell'
        self.eps_m = up(neg[0] * T.du[0] / (T.a - neg[0] * T.du[0]) + neg[N - 1] * T.du[N - 1] / lo(T.Ae[N - 1]))
        # tube members: sin(theta) >= sin(P) - 2 delta, negative only where theta0 < 2 delta
        j1 = 0
        while not (T.th[j1].lower() > 2 * ex(DELTA)):
            j1 += 1
        assert all(T.th[j].lower() > 2 * ex(DELTA) for j in range(j1, N - 1)) and j1 < 5
        self.eps_tube = up(1.01 * ((2 * ex(DELTA) + neg[0]) * T.u[j1] / T.a + (2 * ex(DELTA) + neg[N - 1]) * T.du[N - 1] / lo(T.Ae[N - 1])))
        self.qm = up(1 / (1 - max(self.eps_m, self.eps_tube)))       # factor 1/(1 - eps_-)
        # constants of the template (the neck has sin = 1/2)
        self.cA1 = up(1.001 * max(cA, arb(2)))                       # sup u/A
        self.C1 = up(1.001 * max(cS, arb(2)))                        # sup S/A
        self.Fmax1 = up(max(Fmax * 1.001, 1 + self.beta))
        # ---- cell majorants around lc (deviation from the corner flow)
        self.dth = [up(abs(T.th[j] - pi6)) for j in range(N)]
        self.dF = [up(abs(T.F[j] - 1)) for j in range(N)]
        Th = [None] * N; Ph = [None] * N
        m1 = arb(0); m2 = arb(0)
        for j in range(jc, N):
            m1 = max(m1, self.dth[j]); m2 = max(m2, self.dF[j]); Th[j] = m1; Ph[j] = m2
        m1 = arb(0); m2 = arb(0)
        for j in range(jc - 1, -1, -1):
            m1 = max(m1, self.dth[j]); m2 = max(m2, self.dF[j]); Th[j] = m1; Ph[j] = m2
        self.Th, self.Ph = Th, Ph
        b = self.beta
        # phi*(cell) = 2 Phi + 1.2 beta';  N(cell) = int_{lc}^{far edge} phi*;  nu* = exp(N)/(1 - beta') - 1
        phis = [up(2 * Ph[j] + 1.2 * b) for j in range(N)]
        nus = [None] * N
        acc = arb(0)
        for j in range(jc, N - 1):
            acc = acc + phis[j] * T.dl[j]
            nus[j] = up(acc.exp() / (1 - b) - 1) if float(acc.upper()) < 50 else arb(1e30)
        nus[N - 1] = arb(1e30)
        acc = arb(0)
        for j in range(jc - 1, 0, -1):
            acc = acc + phis[j] * T.dl[j]
            nus[j] = up(acc.exp() / (1 - b) - 1) if float(acc.upper()) < 50 else arb(1e30)
        nus[0] = arb(1e30)
        tiny_in = up(3 * Ec2)
        self.cls = {}
        for name in ('in', 'neck', 'out'):
            eta = [arb(0)] * N; phi = [None] * N; nu = [None] * N
            for j in range(N):
                left = j < jc
                active = (name == 'neck') or (name == 'in' and not left) or (name == 'out' and left)
                if active:
                    phi[j] = phis[j]; nu[j] = nus[j]
                    if name == 'out':
                        eta[j] = up(2 * Th[j] / self.cosmin)
                    elif j < js:
                        e2 = up(E[j + 1] ** 2)
                        eta[j] = up(e2 + (1 + Es2) * 2 * Th[j] / self.cosmin)
                elif name == 'in':
                    phi[j] = tiny_in; nu[j] = Ec2; eta[j] = Ec2
                else:
                    phi[j] = up(1.2 * b); nu[j] = up(1.01 * b)
            cap = (1 + Es2) * cA + self.cA1 if name != 'out' else cA + self.cA1
            pre = (1 + Es2) * cA if name != 'out' else cA
            nuh = [up(min(pre * nu[j], cap) * self.qm) for j in range(N)]
            fcap = self.Fmax + self.Fmax1
            phih = [up(min(phi[j], fcap)) for j in range(N)]
            self.cls[name] = dict(eta=eta, phi=phi, nu=nu, nuh=nuh, phih=phih)
        # ---- the weight W_in = max(1, (Ec/E)^P1): sup on the cells; on the cell 0 the factor such that
        # int_{cell 0} S W_in dl <= W_0 du_0
        p1 = ex(P1)
        Win = [arb(1)] * N
        for j in range(1, jc):
            Win[j] = up((Ec / E[j]) ** p1)
        Win[0] = up((Ec / E[1]) ** p1 * (1 + E[1] ** 2) / (1 - p1))
        self.Win = Win

    # ---- kernel sums with prefix sums:  sum_j f_j int_{cell j} c1 exp(-(1-p) x^+ - |x^-|) dx  for rows in the cell i
    def ksum(self, f, p):
        T, N = self.T, self.N
        E = T.E
        q = arb(1) - ex(p)
        c1 = 2 / (1 - arb(-2).exp())
        RS = [arb(0)] * (N + 2)          # RS[m] = sum_{j >= m} f_j (E_j^-q - E_{j+1}^-q)
        for j in range(N - 1, 0, -1):
            hiE = E[j + 1] ** (-q) if j < N - 1 else arb(0)
            RS[j] = RS[j + 1] + f[j] * (E[j] ** (-q) - hiE)
        LS = [arb(0)] * (N + 2)          # LS[m] = sum_{j < m} f_j (E_{j+1} - E_j)
        for j in range(0, N - 1):
            LS[j + 1] = LS[j] + f[j] * (E[j + 1] - E[j])
        out = [None] * N
        for i in range(2, N - 2):
            span = T.dl[i - 1] + T.dl[i] + T.dl[i + 1]
            near = sum((f[j] * T.dl[j] for j in (i - 1, i, i + 1)), arb(0)) * (ex(p) * span).exp()
            out[i] = up(c1 * (E[i + 1] ** q * RS[i + 2] / q + LS[i - 1] / E[i] + near))
        return out

    def window_sup(self, g, i):
        """sup of the cell values g over the cells meeting [e_i - 1, e_{i+1} + 1] (one extra cell on each side)."""
        l = self.lfl
        a = l[i] - 1.0; b = l[i + 1] + 1.0
        j0 = max(0, int(np.searchsorted(l, a)) - 2); j1 = min(self.N - 1, int(np.searchsorted(l, b)) + 1)
        return max(g[j0:j1 + 1])


def rows_of(M, name):
    return list(range(0, M.jc)) if name == 'in' else (list(range(M.jc, M.N)) if name == 'out' else [M.jc - 1, M.jc])


def at(M, arr, i, extra=arb(0), f=None):
    """Kernel sums (from ksum) for the rows in the end cells.  Cells 0, 1: the columns to the right of the cell 2
    are bounded by the value of the row 2 (the kernel is monotone), those to the left by
    c1 e^-1 max(f_0, f_1, f_2).  Cells N-2, N-1: the same with the row N-3; the part of the majorant to the right
    of lc is a constant for the outer class (extra)."""
    N = M.N
    if i < 2:
        return arr[2] + (2 / (1 - arb(-2).exp()) * arb(-1).exp() * max(f[0], f[1], f[2]) if f is not None else 0)
    return arr[N - 3] + extra if i > N - 3 else arr[i]


def load_cols(N):
    R = np.load(os.path.join(HERE, '..', 'data', 'rowsum_%d.npy' % N))
    specs = json.load(open(os.path.join(HERE, '..', 'data', 'rowsum_%d.json' % N)))['specs']
    assert R.shape[0] == N
    return {(p, key): R[:, 1 + k] + 1e-12 for k, (p, key) in enumerate(specs)}


def gamma_dec(M):
    """Factor for the decreasing weight W_in:  int_{l'' < m} |c1| W_in <= gamma U(m) W_in(m).  By parts the left side
    is W_in(m) [U(m) + p1 int U(l'') exp(p1 (m - l'')) dl''], and U(l'') <= u(l'') (1 + Ec^2),
    U(m) >= cosmin u(m), u(l'') <= u(m) exp(l'' - m) (1 + Ec^2) below lc."""
    p1 = ex(P1)
    return up((1 + p1 / ((1 - p1) * M.cosmin)) * (1 + M.Ec2) ** 2)


def case_rows(M, col, name, p, base, colterm, wdec):
    """Lemma R for the rows of the class `name`: for each row (reference row sum with the weight, column term,
    far term, kernel term, local term).  p: exponent of the increasing weight exp(p x^+); wdec: weight W_in."""
    T, N, js = M.T, M.N, M.js
    pr = fl_up
    pi3 = 3 * arb.pi()
    c1 = 2 / (1 - arb(-2).exp())
    p1 = ex(P1)
    c = M.cls[name]
    q = 1 - ex(p)
    f = [x * y for x, y in zip(c['nuh'], M.Win)] if wdec else c['nuh']
    K = M.ksum(f, p)
    fac = gamma_dec(M) if wdec else arb(1)
    ep = (p1.exp() if wdec else ex(p).exp())
    out = {}
    for i in rows_of(M, name):
        t0 = col[base][i]; t1 = col[colterm][i]
        far = 0.0
        if name != 'out':
            far = pr(M.C1 * M.qm * 2.04 * (T.E[i + 1] / T.E[js]) ** q / (q * pi3))
        t2 = pr(fac * at(M, K, i, 1.01 * M.beta * M.cA * M.qm * c1 * (arb(-1).exp() + (-arb(q)).exp() / q), f) / pi3)
        sn = M.window_sup(c['nu'], i); sp = M.window_sup(c['phi'], i)
        assert sn < 0.5
        # the last term carries the factor (1 + nu)/(1 - nu) of the comparison of the two profiles on the window
        loc = pr(fac * (1 + M.Es2) * M.qm * (2 * M.Fmax1.exp() * M.cA1 * ((1 + sn) * sp + M.Fmax1 * sn)
                                             + 2 * M.C1 * (2 * M.Fmax1).exp() * ep * sn * (1 + sn) / (1 - sn)) / pi3)
        out[i] = (t0, t1, far, t2, loc)
    return out


CASES = [('om_in,  inner rows:', 'in', 0.0, (0.0, None), (0.0, 'in'), False),
         ('om_in,  neck rows:', 'neck', 0.0, (0.0, 'win'), (0.0, 'win_neck'), True),
         ('om_in,  outer rows:', 'out', 0.0, (0.0, 'win'), (0.0, 'win_out'), True),
         ('om_out, inner rows:', 'in', P2, (P2, None), (P2, 'in'), False),
         ('om_out, neck rows:', 'neck', P2, (P2, None), (P2, 'neck'), False),
         ('om_out, outer rows:', 'out', 0.0, (0.0, None), (0.0, 'out'), False)]


def tube_lip(M, d):
    """Lemma R for theta with |theta - P| <= d against the template: the additive terms (kernel and local) for
    the increasing weight exp(P2 x^+) and for the decreasing weight; and eta = d/cosmin."""
    pr = fl_up
    pi3 = 3 * arb.pi()
    c1 = 2 / (1 - arb(-2).exp())
    p1 = ex(P1)
    d = arb(d)
    nu = up(d * M.cA1 / (1 - d * M.cA1))
    dF = M.C1 * d * (1 + nu) + M.Fmax1 * nu
    out = []
    for q, fac, ep, kint in ((1 - ex(P2), arb(1), ex(P2).exp(), arb(-1).exp() + (-(1 - ex(P2))).exp() / (1 - ex(P2))),
                             (1.0, gamma_dec(M), p1.exp(), arb(-1).exp() + (-(1 - p1)).exp() / (1 - p1))):
        kern = M.cA1 * nu * M.qm * c1 * kint
        local = 2 * M.Fmax1.exp() * M.cA1 * ((1 + nu) * dF + M.Fmax1 * nu) + 2 * M.C1 * (2 * M.Fmax1).exp() * ep * nu
        out.append(pr(fac * (kern + local * M.qm) / pi3))
    return out, pr(d / M.cosmin), nu, dF


def neck_decay(M, fL, addL, fR, addR, capR=None):
    """Neck rows, t = l - lc + tau, t' = lc - l.  For sources bounded by fL(lc - x) (+ addL) on the inner part of
    the template, by fR(lc + x) (+ addR) on the outer part (cell arrays of the reference), the function
    int k(l - m) |source|(m) dm  is at most  eL exp(-P1 t) + eR exp(-P2 t')  (the factor 1/3pi is not included)."""
    T, N, jc = M.T, M.N, M.jc
    E = T.E; Ec = M.Ec
    c1 = 2 / (1 - arb(-2).exp())
    sL = arb(0)
    for j in range(0, jc):
        sL += (fL[j] + addL) * (E[j + 1] - E[j]) / Ec
    PhL = max(fL[j] for j in range(jc - 1, 0, -1) if M.lfl[j + 1] >= M.lfl[jc] - 1.0) + addL
    eL = ex(P1).exp() * 1.79 * PhL + c1 * sL
    sR = arb(0)
    for j in range(jc, N):
        hiE = 1 / E[j + 1] if j < N - 1 else arb(0)
        v = fR[j] if capR is None else min(fR[j], capR)
        sR += (v + addR) * Ec * (1 / E[j] - hiE)
    PhR = max(fR[j] for j in range(jc, N) if M.lfl[j] <= M.lfl[jc] + 1.0) + addR
    eR = ex(P2).exp() * 1.79 * PhR + c1 * sR
    return eL, eR


def tube_constants(M, col, verbose=True):
    T, N, jc, js = M.T, M.N, M.jc, M.js
    pr = fl_up
    pi3 = 3 * arb.pi()
    # ---- residual of the template: inner and outer rows in the sup norm (om_tau >= 1 there)
    eres = 0.0
    for name in ('in', 'out'):
        ks = M.ksum(M.cls[name]['phih'], 0.0)
        for i in rows_of(M, name):
            e = (at(M, ks, i, 1.2 * M.beta * arb.pi() ** 2 / 2, M.cls[name]['phih']) + 3.58 * M.window_sup(M.cls[name]['phih'], i)) / pi3
            eres = max(eres, pr(e))
    # neck rows:  residual <= eL exp(-P1 t) + eR exp(-P2 t')
    eL, eR = neck_decay(M, M.dF, 3 * M.Ec2, M.dF, 1.2 * M.beta, capR=M.Fmax + 1)
    eL = (eL + 1.01 * 6.82 * M.beta1) / pi3
    eR = (eR + 36 * M.Ec2) / pi3
    eps_w = max(eres, pr(eL), pr(eR))
    if verbose:
        print('residual of the template: inner and outer rows (sup) <= %.3e;  neck rows: %.3e exp(-%g t) + %.3e exp(-%g t\')' % (eres, pr(eL), P1, pr(eR), P2))
    # ---- weighted row sums of the template, six cases
    kc = {}
    for label, name, p, base, colterm, wdec in CASES:
        rows = case_rows(M, col, name, p, base, colterm, wdec)
        sums = {r: fl_up(sum((arb(x) for x in v), arb(0))) for r, v in rows.items()}
        i = max(sums, key=sums.get)
        kc[label] = sums[i]
        if verbose:
            print('%-22s sup <= %.6f at row %d (reference %.6f, column term %.2e, far %.2e, kernel term %.2e, local %.2e)' % ((label, kc[label], i) + rows[i]))
    kP = max(kc.values())
    lips, eta_t, _, _ = tube_lip(M, 2 * ex(DELTA))
    LII = max(lips)
    kappa = fl_up((1 + arb(eta_t)) * kP + LII)
    # the sup norm: unweighted rows of the classes in and out, and the neck rows with the weight W_in >= 1
    ksup = fl_up((1 + arb(eta_t)) * max(kc[CASES[0][0]], kc[CASES[1][0]], kc[CASES[5][0]]) + LII)
    dw = fl_up(arb(eps_w) / (1 - arb(kappa)))
    assert dw <= DELTA                       # the hypothesis of the fixed-point theorem (DELTA < 1e-6 as a double)
    if verbose:
        print('template: ||D[P_tau]||_tau <= %.6f for all tau;  tube (delta = %g): + %.2e  ->  kappa_w = %.6f  (sup norm: %.6f)' % (kP, DELTA, LII, kappa, ksup))
        print('weighted residual <= %.3e;  radius of the fixed point: residual/(1 - kappa_w) = %.3e  %s  delta = %g' % (eps_w, dw, '<=' if dw <= DELTA else '>', DELTA))
    return dict(kappa_template=kP, kappa_w=kappa, kappa_sup=ksup, residual=eps_w, radius=dw, cases=kc)


if __name__ == '__main__':
    N = int(sys.argv[1]); mode = sys.argv[2]
    M = Majorants(N)
    T = M.T
    jc, js = M.jc, M.js
    pr = fl_up
    print('lc = %.4f (edge %d), u = %.3e;  m* = lc + %.3f (edge %d), E*^2 = %.2e' % (M.lfl[jc], jc, pr(T.u[jc]), M.lfl[js] - M.lfl[jc], js, pr(M.Es2)))
    print('theta0(lc) - pi/6 = %s,  |Ac/Ec - 1| <= %.3e,  beta\' = %.3e' % ((T.the[jc] - arb.pi() / 6).str(8), pr(M.betahat), pr(M.beta)))
    print('Fmax %.5f  Cmax %.5f  cS %.5f  cA %.5f  theta_max %.6f  cos_min %.6f' % tuple(pr(x) for x in (M.Fmax, M.Cmax, M.cS, M.cA, M.thmax, M.cosmin)))
    print('eps_- (reference) %.2e   eps_- (tube) %.2e' % (pr(M.eps_m), pr(M.eps_tube)))
    for x in (-20, -15, -10, -5, -1, 1, 5, 10, 15, 20):
        j = int(np.argmin(np.abs(np.array(M.lfl[1:-1]) - (M.lfl[jc] + x)))) + 1
        print('   lc %+3d: Theta %.3e  Phi %.3e  nu* %.3e' % (x, pr(M.Th[j]), pr(M.Ph[j]), pr(min(M.cls['neck']['nu'][j], arb(1e30)))))
    if mode == 'weights':
        cw = {name: [fl_up(x) for x in M.cls[name]['eta']] for name in M.cls}
        cw['win'] = [fl_up(x) for x in M.Win]
        for name in ('neck', 'out'):
            cw['win_' + name] = [fl_up(x * y) for x, y in zip(M.Win, M.cls[name]['eta'])]
        with open(os.path.join(HERE, '..', 'data', 'colw_%d.pkl' % N), 'wb') as f:
            pickle.dump(cw, f)
        print('column weights written')
        sys.exit(0)
    res = tube_constants(M, load_cols(N))
    res.update(N=N, lc=M.lfl[jc], jc=jc, P1=P1, P2=P2, delta=DELTA)
    with open(os.path.join(HERE, '..', 'data', 'tube_%d.json' % N), 'w') as f:
        json.dump(res, f, indent=1)
