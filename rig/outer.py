"""Part H, the outer region  B = {xi > xi1}  (paper, Section 5.4).

xi = xi1 cosh(tau).  For a bounded even harmonic function h in the half plane with -h_y = f on |xi| > xi1:

    h(tau) = (P h_D)(tau) + int_0^inf N(tau, sigma) f dxi(sigma),   N = (1/pi) log( sinh(tau + sigma) / |sinh(tau - sigma)| ),

P the Poisson operator of the mixed problem (a positive kernel of mass 1).  At a fold f dxi = V h du = w h dl with
w = V sin u = C/3 - z, so  h = K h + P h_D,  (K h)(tau) = int N(tau, sigma) w h dl,  dl = tanh(sigma) d sigma.

This script bounds ||(1 - K)^-1|| on L^inf(B) for all a <= a_ref:
  - trough lemma (table N):  |z_a(l)| <= Zs exp(-l) and |w_a(l)| <= what exp(-l) for l >= L;
  - quadrature pieces: the cells of the fine table Nf in B (the first ones subdivided in sigma), with interval values
    of w (inflated by the radii of the tube); collocation cells: groups of consecutive pieces, with a point tau_i
    inside; the last cell [sigma_T, inf) is the neighbourhood of the trough, collocated at tau = inf;
  - M_ij = int_{cell j} N(tau_i, .) w dl  as an interval matrix, Z = floating point inverse of 1 - mid(M),
    q >= ||1 - Z (1 - M)|| for every M in the interval matrix;
  - K_n: rows frozen at the collocation points.  ||(1 - K_n)^-1|| <= zeta_n = 1 + max_i T_i / (1 - q),
    T_i >= int | sum_k Z_ik N(tau_k, sigma) | |w| dl;
  - ||K - K_n|| <= e_n (modulus of continuity of the rows),   ||(1 - K)^-1|| <= zeta_n / (1 - zeta_n e_n).

With the argument `border` the same is done for the bordered operator of a general wave (lam != 0),
    K' = K - nu (x) w,   nu = n / R_B,   n = int N(., sigma) varrho dl,   R_B = int_B varrho dl,   varrho = q cos(theta) sin u,
and also || (1 - K')^-1 nu || is bounded.

    python rig/outer.py N Nf u1 dq nproc [border]    (N: table of the neck; Nf: fine table, a multiple of N; dq: cell width)
"""
import json, math, os, sys, time
import multiprocessing as mp
import numpy as np
from flint import arb, ctx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rowsum as rs
import tube as tu
from tube import up, lo

HERE = os.path.dirname(os.path.abspath(__file__))
LT = 3.5            # the trough lemma is applied on l >= LT
SLACK = 1 + 1e-9    # rounding of floating point sums of at most 1e5 terms
G = {}              # data of the row jobs (inherited by the forked workers)


def pm(x):
    return arb(0, abs(arb(x)).upper())


def fu(x):
    return float(np.nextafter(float(arb(x).upper()), np.inf))


def Lam(x):
    """int_0^x log(2 sinh t) dt for a ball x >= 0."""
    return x * x / 2 - arb.pi() ** 2 / 12 + ((-2 * x).exp()).polylog(2) / 2


def lsh(x):
    return x.sinh().log()


def trough(M, TC, DC, verbose=True):
    """|z_a(l)| <= Zs exp(-l), |w_a(l)| <= what exp(-l) for l >= L, all a <= a_ref (paper, Section 5.4, end of the proof of the proposition)."""
    T = M.T
    N = T.N
    E = T.E
    rw = tu.jup(TC['radius']); dz = tu.jup(DC['delta_z']); ep = tu.jup(DC['ep']); Z0 = tu.jup(DC['Z0'])
    pi = arb.pi()
    c1 = 2 / (1 - arb(-2).exp())
    dth2 = up(2.002 * rw); dzz2 = up(2.002 * dz + ep); nuA2 = up(1.01 * M.cA * dth2)
    assert nuA2 < 5e-7
    jL = min(j for j in range(M.jc, N) if E[j].log().lower() >= LT)
    jL1 = min(j for j in range(jL, N) if E[j].log().lower() >= E[jL].log().upper() + 1)
    assert jL1 <= N - 1
    AL = lo(T.Ae[jL]) * (1 - arb(1e-6))
    assert M.Cmax * 1.001 <= 2.2 and M.Fmax1 * (1 + M.Fmax1) <= 2.3          # |d_l F| = |C z + F (cos u - F)| <= G0
    G0 = up(2.2 * Z0 + 2.3)
    GL = G0 * M.Ec
    for j in range(M.jc, jL):
        ucell = rs.hull(T.u[j], T.u[j + 1])
        Fj = T.F[j] + pm(up(abs(T.C[j])) / M.cosmin * (dth2 + 1.01 * nuA2))
        gj = up(abs(T.C[j]) * (1 + 0.6 * dth2 + 1.01 * nuA2) * (abs(T.zl[j]) + dzz2) + abs(Fj) * abs(ucell.cos() - Fj))
        GL += gj * (E[j + 1] - E[j])
    GL = up(GL)
    eL = lo(E[jL])
    # I1 = int_{-1}^{1} k(x) exp(2x) dx,  k(x) = log coth(|x|/2) = 2 sum_{n odd} exp(-n|x|)/n
    n0 = 4001
    I1 = arb(1) / n0
    for n in range(1, n0 + 1, 2):
        I1 += ((1 - (-arb(n - 2)).exp()) / (n - 2) + (1 - (-arb(n + 2)).exp()) / (n + 2)) / n
    I1 = up(2 * I1)
    phi = up(2 / (eL * AL))
    beta = up((4 + 2 * phi) / AL)
    vth = up(beta * (c1 + I1 / arb(1).exp() + c1 * arb(-4).exp() / 3) / (eL * 3 * pi))
    assert vth < 1
    Zs1 = max(up((abs(T.zl[j]) + dzz2) * E[j + 1]) for j in range(jL, jL1))
    Zs = max(Zs1, up(c1 * GL / (3 * pi * (1 - vth))))
    what = up(2 / (3 * AL) + Zs)
    if verbose:
        print('trough lemma: L = %.4f, A_L >= %.5f, G_L <= %.4f, I1 <= %.4f, theta = %.4f, sup on [L, L+1] %.4f;  |z| <= %.4f e^-l, |w| <= %.4f e^-l' % (
            float(E[jL].log().mid()), float(AL.mid()), float(GL.mid()), float(I1.mid()), float(vth.mid()), float(Zs1.mid()), float(Zs.mid()), float(what.mid())), flush=True)
    return dict(L=E[jL].log(), Zs=Zs, what=what, GL=GL, vth=vth)


def rowjob(i):
    """Row i (a finite collocation cell): kernel integrals over the pieces, oscillations, modulus of continuity."""
    ctx.prec = 64
    pi = arb.pi()
    ed = G['edges']; wt = G['wt']; grp = G['grp']; ga = G['ga']; gb = G['gb']; W = G['W']; tau = G['tau']; gi = G['gidx']
    dw = G['dw']; wdev = G['wdev']; dr = G.get('dr'); rdev = G.get('rdev')
    npc = len(wt); ng = len(tau)
    t = tau[i]
    p0, p1 = grp[i]
    LP = [Lam(t + e) for e in ed]
    LM = [None] * (npc + 1); NE = [None] * (npc + 1)
    for k, e in enumerate(ed):
        if k <= p0:
            LM[k] = -Lam(t - e)
        elif k >= p1:
            LM[k] = Lam(e - t)
        else:
            continue
        NE[k] = (lsh(t + e) - lsh(abs(t - e))) / pi if k > 0 else arb(0)
    INm = np.zeros(npc); INr = np.zeros(npc); osc = np.zeros(npc)
    Mrow = [arb(0)] * ng
    rt = G.get('rt'); nrow = arb(0)
    for p in range(npc):
        if p0 <= p < p1:
            continue
        v = ((LP[p + 1] - LP[p]) - (LM[p + 1] - LM[p])) / pi
        INm[p] = float(v.mid()); INr[p] = fu(v.rad())
        oscp = abs(NE[p + 1] - NE[p]) * (ed[p + 1] - ed[p]) / 2
        osc[p] = fu(oscp)
        Mrow[gi[p]] += v * dw[p] + pm(oscp * wdev[p])
        if rt is not None:
            nrow += v * dr[p] + pm(oscp * rdev[p])
    # own cell: the integral of N(tau_i, .) over the whole cell, with the hull of w on the cell;
    # for the bounds T its whole mass is stored as an oscillation on the first piece
    vown = ((LP[p1] - LP[p0]) - (LM[p1] - LM[p0])) / pi
    wown = wt[p0]
    for p in range(p0 + 1, p1):
        wown = wown.union(wt[p])
    Mrow[i] += vown * wown
    if rt is not None:
        rown = rt[p0]
        for p in range(p0 + 1, p1):
            rown = rown.union(rt[p])
        nrow += vown * rown
    osc[p0] = fu(vown)
    # ---- modulus of continuity of the row on the cell
    a_i = ga[i]; b_i = gb[i]
    d = max(up(t - a_i), up(b_i - t))
    jl = max(i - 1, 0); jr = i + 1                       # the group ng is the piece [sigma_T, sigma_T + 1]
    A = ga[jl]; B = gb[jr]
    sym = (jl == 0)
    if sym:
        A = -B
    assert (B - b_i) > d / 2 and (a_i - A) > d / 2

    def Em(p, q):
        return -4 * Lam((q - p) / 2) + (Lam(q - A) - Lam(p - A)) + (Lam(B - p) - Lam(B - q))

    def Ep(p, q):
        return abs((Lam(q + B) - Lam(p + B)) - (Lam(q + A) - Lam(p + A)))

    near = arb(0)
    for (p, q) in ((t, b_i), (a_i, t)):
        near = max(near, up(Em(p, q) + (0 if sym else Ep(p, q))))
    Ifar = {}
    if jl > 0:
        L1 = [lsh(a_i - ga[j]) for j in range(jl)] + [lsh(a_i - gb[jl - 1])]
        L2 = [lsh(b_i + ga[j]) if j > 0 else lsh(b_i) for j in range(jl)] + [lsh(b_i + gb[jl - 1])]
        for j in range(jl):
            Ifar[j] = up((L1[j] - L1[j + 1]) - (L2[j + 1] - L2[j]))
    if jr < ng:
        L3 = [lsh(a_i + ga[j]) for j in range(jr + 1, ng + 1)] + [lsh(a_i + gb[ng])]
        L4 = [lsh(ga[j] - b_i) for j in range(jr + 1, ng + 1)] + [lsh(gb[ng] - b_i)]
        for k, j in enumerate(range(jr + 1, ng + 1)):
            Ifar[j] = up((L3[k + 1] - L3[k]) + (L4[k + 1] - L4[k]))
    sT1 = G['sigT'] + 1
    cbey = 1 / (a_i + sT1).tanh() + 1 / (sT1 - b_i).tanh()

    def modulus(Wl, tailm):
        Wn = max(Wl[j] for j in range(jl, jr + 1))
        far = arb(0)
        for j, I in Ifar.items():
            far += Wl[j] * I
        return fu((Wn * near + d * (far + cbey * tailm)) / pi)

    e_i = modulus(W, G['tail_mass'])
    e_r = modulus(G['Wr'], G['rtail_mass']) if rt is not None else 0.0
    NT = fu((lsh(t + G['sigT']) - lsh(G['sigT'] - t)) / pi)
    return i, [float(x.mid()) for x in Mrow], [fu(x.rad()) for x in Mrow], INm, INr, osc, e_i, NT, float(nrow.mid()), fu(nrow.rad() + abs(nrow.mid()) * arb('2.3e-16')), e_r


def outer(N, Nf, u1, dq, nproc=6, border=False, verbose=True):
    t00 = time.time()
    M = tu.Majorants(N)
    Tb = M.T
    pr = tu.fl_up
    TC = json.load(open(os.path.join(HERE, '..', 'data', 'tube_%d.json' % N)))
    DC = json.load(open(os.path.join(HERE, '..', 'data', 'deriv_%d.json' % N)))
    rw = tu.jup(TC['radius']); dz = tu.jup(DC['delta_z']); ep = tu.jup(DC['ep'])
    pi = arb.pi()
    TR = trough(M, TC, DC, verbose)
    what = TR['what']
    j1 = min(j for j in range(M.jc, N) if Tb.u[j].lower() >= u1)
    fac = Nf // N
    assert fac * N == Nf
    jf1 = fac * j1
    T = rs.Tab(Nf, first=jf1) if Nf != N else Tb
    assert T.u[jf1].overlaps(Tb.u[j1])
    E = T.E
    dth2 = up(2.002 * rw); dzz2 = up(2.002 * dz + ep); nuA2 = up(1.01 * M.cA * dth2)

    def wcell(j):
        return T.C[j] * (1 + pm(0.6 * dth2 + 1.01 * nuA2)) / 3 - (T.zl[j] + pm(dzz2))

    def wmax_of(s0, wabs):
        """Target width of the collocation cells: dq, larger near the trough where |w| is small."""
        return dq if s0 < 2 else min(0.3, dq * max(1.0, 0.3 / max(wabs, 1e-3)))

    def rhocell(j):
        """varrho = q cos(theta) sin(u) on a cell, for all a <= a_ref."""
        return (T.A[j] * (1 + pm(nuA2))) ** (arb(1) / 3) * (T.th[j] + pm(dth2)).cos() * rs.hull(T.u[j], T.u[j + 1]).sin()

    def cell_model(j):
        """Centre values and derivative enclosures (in l) of  g = C/3 - d(thetabar)/dl  and of varrho on the cell j."""
        uc = T.uc[j]; Ecj = (uc / 2).tan()
        gc = 2 / (1 + Ecj ** 2) * (Ecj / T.Ac[j]) * T.thc[j].cos() / 3 - T.zlc[j]
        ucell = rs.hull(T.u[j], T.u[j + 1]); cu = ucell.cos()
        zh = T.zl[j] + pm(ep)
        Dw = (T.C[j] * (cu - T.F[j]) - T.F[j] * zh) / 3 - T.zll[j]
        rp = up(abs(T.C[j]) * (0.6 * dth2 + 1.01 * nuA2) / 3 + dzz2)
        rc = T.Ac[j] ** (arb(1) / 3) * T.thc[j].cos() * uc.sin()
        Dr = T.A[j] ** (arb(1) / 3) * T.th[j].cos() * ucell.sin() * (T.F[j] / 3 - zh * T.th[j].tan() + cu)
        rr = up(1.01 * (nuA2 / 3 + up(abs(T.th[j].tan())) * dth2))
        return Ecj.log(), gc, Dw, rp, rc, Dr, rr

    def lch(x):
        return x.cosh().log()

    # ---- pieces.  On a piece p of the cell j, with x = l - l_c:
    #   int_p w dl = |p|_l (g_c + mid(g') x_mid +- rad(g') max|x| +- r_pert)        (second order),
    #   int_p N w dl = (int_p N dsigma / |p|_sigma) int_p w dl +- osc_p(N) rad_p(w tanh)
    rt = []; dw = []; dr = []; Wp = []; Rp = []
    E1 = E[jf1]
    sig = {jf1: arb(0)}
    for j in range(jf1 + 1, Nf):
        sig[j] = (E[j] / E1).acosh()
    sigT = sig[Nf - 1]; lT = E[Nf - 1].log(); l1 = E1.log()
    assert lT > TR['L'] and 1 / sigT.tanh() < 1.001
    pieces = []
    for j in range(jf1, Nf - 1):
        s0 = sig[j]; s1 = sig[j + 1]
        wdt = float((s1 - s0).upper())
        wj = wcell(j)
        m = max(1, int(math.ceil(wdt / (wmax_of(float(s0.mid()), fu(abs(wj))) / 2))))
        lcj, gc, Dw, rp, rc, Dr, rr = cell_model(j)
        for r in range(m):
            e0 = s0 + (s1 - s0) * r / m if r > 0 else s0
            e1 = s0 + (s1 - s0) * (r + 1) / m if r < m - 1 else s1
            pieces.append((e0, e1, wj * rs.hull(e0.tanh(), e1.tanh())))
            x0 = l1 + lch(e0) - lcj; x1 = l1 + lch(e1) - lcj
            dlp = lch(e1) - lch(e0); xm = (x0 + x1) / 2; dmax = max(up(abs(x0)), up(abs(x1)))
            wp = dlp * (gc + Dw.mid() * xm + pm(Dw.rad() * dmax + rp))
            assert (wp / dlp).overlaps(wj)
            Wp.append(wp); dw.append(wp / (e1 - e0))
            if border:
                rt.append(rhocell(j) * rs.hull(e0.tanh(), e1.tanh()))
                rp_ = dlp * (rc + Dr.mid() * xm + pm(Dr.rad() * dmax)) * (1 + pm(rr))
                Rp.append(rp_); dr.append(rp_ / (e1 - e0))
    npc = len(pieces)
    edges = [pieces[0][0]] + [p[1] for p in pieces]
    wt = [p[2] for p in pieces]
    wt_abs = np.array([fu(abs(x)) for x in wt])
    wid = np.array([float((p[1] - p[0]).mid()) for p in pieces])
    tail_mass = up(what / E[Nf - 1])                 # int_{l > l_T} |w| dl
    wtail = fu(what / E[Nf - 1])                     # sup_{l > l_T} |w|
    # ---- collocation cells: groups of pieces of width about wmax_of
    grp = []
    p = 0
    while p < npc:
        s0 = float(edges[p].mid())
        p1 = p + 1
        width = wid[p]
        while p1 < npc and p1 - p < 64:
            if width + wid[p1] > wmax_of(s0, wt_abs[p:p1 + 1].max()):
                break
            width += wid[p1]; p1 += 1
        grp.append((p, p1)); p = p1
    ng = len(grp)
    n = ng + 1                                       # the cell ng is [sigma_T, inf)
    gidx = [0] * npc
    for g, (p0, p1) in enumerate(grp):
        for p in range(p0, p1):
            gidx[p] = g
    ga = [edges[p0] for (p0, p1) in grp] + [sigT]
    gb = [edges[p1] for (p0, p1) in grp] + [sigT + 1]
    tau = []
    for (p0, p1) in grp:
        pmid = (p0 + p1 - 1) // 2
        tau.append(arb((edges[pmid].mid() + edges[pmid + 1].mid()) / 2))
        assert edges[pmid] < tau[-1] < edges[pmid + 1]
    W = [float(wt_abs[p0:p1].max()) for (p0, p1) in grp] + [wtail]
    G.update(edges=edges, wt=wt, grp=grp, ga=ga, gb=gb, W=[arb(x) for x in W], tau=tau, gidx=gidx, sigT=sigT, tail_mass=tail_mass, rt=None,
             dw=dw, wdev=[up(x.rad()) for x in wt])
    # the tail l > l_T:  w = C/3 - z in exp(-l) [c_lo - Zs, c_hi + Zs]  (positive),  varrho in exp(-l) [r_lo, r_hi]
    ATlo = lo(T.Ae[Nf - 1]) * (1 - arb(1e-6)); AThi = up(T.Ae[Nf]) * (1 + arb(1e-6))
    ET = E[Nf - 1]
    shrink = (1 - 1 / lo(ET) ** 2) * (TR['Zs'] / lo(ET)).cos()
    c_lo = lo(2 * shrink / (3 * AThi)); c_hi = up(2 / (3 * ATlo))
    assert c_lo > TR['Zs'] and c_hi + TR['Zs'] <= what
    mT = rs.hull(lo((c_lo - TR['Zs']) / up(ET)), up((c_hi + TR['Zs']) / lo(ET)))      # int_{l > l_T} w dl
    rT = rs.hull(lo(2 * shrink * ATlo ** (arb(1) / 3) / up(ET)), up(2 * AThi ** (arb(1) / 3) / lo(ET)))    # int_{l > l_T} varrho dl
    if border:
        rtail_mass = up(rT)                          # int_{l > l_T} varrho dl, and sup of varrho there
        rt_abs = np.array([fu(abs(x)) for x in rt])
        Wr = [float(rt_abs[p0:p1].max()) for (p0, p1) in grp] + [fu(rtail_mass)]
        G.update(rt=rt, Wr=[arb(x) for x in Wr], rtail_mass=rtail_mass, dr=dr, rdev=[up(x.rad()) for x in rt])
    if verbose:
        print('fine table N = %d: cells %d .. %d of B, %d pieces, %d collocation cells (largest %.4f, the first %.4f), sigma_T = %.3f, l_T = %.3f, tail mass %.2e  (%.0f s)' % (
            Nf, jf1, Nf - 1, npc, ng, max(float((gb[i] - ga[i]).mid()) for i in range(ng)), float(gb[0].mid()), float(sigT.mid()), float(lT.mid()), pr(tail_mass), time.time() - t00), flush=True)
    # ---- rows
    Mmid = np.zeros((n, n)); Mrad = np.zeros((n, n))
    INm = np.zeros((n, npc)); INr = np.zeros((n, npc)); osc = np.zeros((n, npc))
    e_rows = np.zeros(ng); er_rows = np.zeros(ng); NT = np.zeros(n); nm = np.zeros(ng); nr = np.zeros(ng)
    with mp.get_context('fork').Pool(nproc) as pool:
        for (i, mm, mr, a1, a2, a3, ei, nt, n1, n2, er) in pool.imap_unordered(rowjob, range(ng), chunksize=4):
            Mmid[i, :ng] = mm; Mrad[i, :ng] = mr; INm[i] = a1; INr[i] = a2; osc[i] = a3; e_rows[i] = ei; NT[i] = nt
            nm[i] = n1; nr[i] = n2; er_rows[i] = er
    ctx.prec = rs.PREC
    # the row tau = inf:  N = 2 sigma / pi
    rowinf = [arb(0)] * ng
    ninf = arb(0)
    for p in range(npc):
        v = (edges[p + 1] ** 2 - edges[p] ** 2) / pi
        INm[ng, p] = float(v.mid()); INr[ng, p] = fu(v.rad())
        oscp = (edges[p + 1] - edges[p]) ** 2 / pi
        osc[ng, p] = fu(oscp)
        rowinf[gidx[p]] += v * dw[p] + pm(oscp * G['wdev'][p])
        if border:
            ninf += v * dr[p] + pm(oscp * G['rdev'][p])
    Mmid[ng, :ng] = [float(x.mid()) for x in rowinf]; Mrad[ng, :ng] = [fu(x.rad()) for x in rowinf]
    # the column of the tail cell:  N(tau_i, sigma) in [2 tau_i/pi, N(tau_i, sigma_T)] for sigma > sigma_T
    tailfac = 2 / pi * arb('1.001') * (lT - l1 + arb(2).log() + 1)
    Ntail = [rs.hull(2 * tau[i] / pi, arb(float(NT[i]))) for i in range(ng)]
    colT = [Ntail[i] * mT for i in range(ng)] + [rs.hull(2 * sigT / pi * lo(mT), up(tailfac * up(mT)))]
    tailcol = np.zeros(n)                            # upper bounds of int_tail N(tau_i, .) |w| dl
    tailcol[:ng] = NT[:ng] * fu(tail_mass)
    tailcol[ng] = fu(tailfac * tail_mass)
    Mmid[:, ng] = [float(x.mid()) for x in colT]; Mrad[:, ng] = [fu(x.rad()) for x in colT]
    Mrad = Mrad * SLACK + 2.3e-16 * np.abs(Mmid) + 1e-300      # the last term: rounding of the midpoints to doubles
    mass = fu(sum((arb(wa) * (p[1] - p[0]) for p, wa in zip(pieces, wt_abs)), arb(0)) + tail_mass)
    widm = np.array([float((p[1] - p[0]).mid()) for p in pieces]); widr = np.array([fu((p[1] - p[0]).rad()) for p in pieces]) + 2.3e-16 * np.abs(widm) + 1e-300
    extra = {}
    if border:
        # ---- the bordered operator  K' = K - nu (x) w,  nu = n / R_B,  n = int N(., sigma) varrho dl,  R_B = int_B varrho dl
        RB = sum(Rp, arb(0)) + rT
        R_lo = lo(RB)
        assert R_lo > 0
        nu = [(arb(float(nm[i]), float(nr[i])) + Ntail[i] * rT) / RB for i in range(ng)]
        nu.append((ninf + rs.hull(2 * sigT / pi * lo(rT), up(tailfac * up(rT)))) / RB)
        num = np.array([float(x.mid()) for x in nu]); nur = np.array([fu(x.rad()) for x in nu]) + 2.3e-16 * np.abs(num) + 1e-300
        Wg = [arb(0)] * ng
        for p in range(npc):
            Wg[gidx[p]] += Wp[p]
        Wg.append(mT)
        Wgm = np.array([float(x.mid()) for x in Wg]); Wgr = np.array([fu(x.rad()) for x in Wg]) + 2.3e-16 * np.abs(Wgm) + 1e-300
        prod = np.outer(num, Wgm)
        Mrad = Mrad + np.outer(np.abs(num), Wgr) + np.outer(nur, np.abs(Wgm) + Wgr) + 5e-16 * (np.abs(Mmid) + np.abs(prod))
        Mmid = Mmid - prod
    if verbose:
        print('matrices assembled (%.0f s)' % (time.time() - t00), flush=True)
    I = np.eye(n)
    Zm = np.linalg.inv(I - Mmid)
    gam = n * 2.3e-16
    R = I - Zm @ (I - Mmid)
    absZ = np.abs(Zm)
    q_res = np.abs(R).sum(1).max() + 2 * gam * (absZ @ np.abs(I - Mmid)).sum(1).max()
    q_int = (absZ @ Mrad).sum(1).max()
    q = (q_res + q_int) * SLACK
    normZ = absZ.sum(1).max() * SLACK
    assert q < 1
    # weights of the pieces: on the first piece of a cell the largest |w tanh| of the cell (own-cell entries)
    wT = wt_abs.copy()
    for i, (p0, p1) in enumerate(grp):
        wT[p0] = W[i]
    own = np.array([osc[i, grp[i][0]] * W[i] for i in range(ng)] + [0.0])
    kk = ((np.abs(INm) + INr) @ wt_abs + own + tailcol) * SLACK
    ZI = Zm @ INm
    npad = (n + npc) * 2.3e-16
    core = (npad + 2.3e-16) * (absZ @ np.abs(INm)) + absZ @ INr + absZ @ osc
    if border:
        sv = Zm @ num
        core += np.abs(ZI - np.outer(sv, widm)) + np.outer(np.abs(sv) * (1 + 1e-12) + gam * (absZ @ np.abs(num)), widr + 1e-15 * widm) + np.outer(gam * (absZ @ np.abs(num)), np.abs(widm)) + np.outer(absZ @ nur, widm + widr)
        Trow = (core @ wT + absZ @ (tailcol + (np.abs(num) + nur) * fu(tail_mass))) * SLACK
    else:
        Trow = ((core + np.abs(ZI)) @ wT + absZ @ tailcol) * SLACK
    zeta_n = 1 + Trow.max() / (1 - q)
    # ---- modulus of continuity: finite rows (from the row jobs) and the rows tau >= sigma_T against tau = inf
    def tail_modulus(wabs, wtl, tmass):
        s_e = arb(0); wnear = arb(wtl)
        for (e0, e1, _), wa in zip(pieces, wabs):
            if (sigT - e1).lower() >= 1:
                s_e += arb(wa) * ((-2 * (sigT - e1)).exp() - (-2 * (sigT - e0)).exp()) / 2
            else:
                wnear = max(wnear, arb(wa))
        return fu(arb('1.2') / pi * s_e + wnear * pi / 6 + 2 / pi * arb('1.001') * tmass)

    e_fin_rows = e_rows.copy()
    e_tail = tail_modulus(wt_abs, wtail, tail_mass)
    if border:
        er_tail = tail_modulus(rt_abs, fu(rtail_mass), rtail_mass)
        e_fin_rows = e_rows + er_rows * mass / tu.fl_lo(R_lo) * SLACK
        e_tail = e_tail + er_tail * mass / tu.fl_lo(R_lo) * SLACK
    e_fin = float(e_fin_rows.max()) * SLACK
    e_n = max(e_fin, e_tail)
    if verbose:
        print('||K|| <= %.4f, ||Z|| = %.4f, q = %.5f (residual %.2e, intervals %.5f);  max T = %.4f, zeta_n = %.4f;  e_n = %.5f (finite rows %.5f at row %d, tail rows %.5f)' % (
            kk.max(), normZ, q, q_res, q_int, Trow.max(), zeta_n, e_n, e_fin, int(e_fin_rows.argmax()), e_tail), flush=True)
    assert zeta_n * e_n < 1
    zeta = zeta_n / (1 - zeta_n * e_n)
    if border:
        # ---- zeta_nu >= || (1 - K')^-1 nu ||
        Rl = tu.fl_lo(R_lo)
        dnu = nur + np.concatenate([er_rows, [er_tail]]) / Rl * SLACK
        starts = [p0 for (p0, p1) in grp]
        Gabs = np.zeros((n, n))
        Gabs[:, :ng] = np.add.reduceat((np.abs(INm) + INr) * wT[None, :], starts, axis=1)
        Gabs[np.arange(n), np.arange(n)] += own
        Gabs[:, ng] = tailcol
        Wabs = np.concatenate([np.add.reduceat(wt_abs * (widm + widr), starts), [fu(tail_mass)]])
        Gabs = (Gabs + np.outer(np.abs(num) + nur, Wabs)) * SLACK
        b_mid = Mmid @ num
        b_rad = (Mrad @ np.abs(num) + Gabs @ dnu + gam * (np.abs(Mmid) @ np.abs(num))) * SLACK
        Zb_mid = Zm @ b_mid
        Zb_rad = (absZ @ b_rad + gam * (absZ @ np.abs(b_mid))) * SLACK
        beta = (np.abs(Zb_mid) + Zb_rad).max()
        corr = q / (1 - q) * beta
        phi_n = (np.abs(num + Zb_mid) + dnu + Zb_rad + corr).max() * SLACK
        zeta_nu = phi_n * (1 + zeta * e_n)
        extra = dict(R_B=[tu.fl_lo(R_lo), pr(RB)], sup_nu=fu(arb(float((np.abs(num) + dnu).max()))), zeta_nu=fu(arb(float(zeta_nu))), phi_n=float(phi_n),
                     nu_inf=float(num[ng]), rtail_mass=pr(rtail_mass))
        if verbose:
            print('bordered problem: R_B in [%.5f, %.5f], sup |nu| <= %.4f, ||(1 - K\')^-1 nu|| <= %.4f' % (extra['R_B'][0], extra['R_B'][1], extra['sup_nu'], zeta_nu))
    res = dict(N=N, Nf=Nf, u1=u1, dq=dq, j1=j1, n=n, pieces=npc, border=border, normK=float(kk.max()), normZ=float(normZ), q=float(q), q_int=float(q_int), zeta_n=float(zeta_n),
               e_n=float(e_n), e_fin=float(e_fin), e_tail=float(e_tail), zeta=fu(arb(float(zeta))), mass=fu(arb(float(mass))), Zs=pr(TR['Zs']), GL=pr(TR['GL']),
               what=pr(what), L=tu.fl_up(TR['L']), Trow_max=float(Trow.max()), l1=float(l1.mid()), lT=float(lT.mid()))
    res.update(extra)
    if verbose:
        print('||(1 - K%s)^-1|| <= %.4f   for all a <= a_ref   (int_B |w| dl <= %.4f)   (%.0f s)' % ("'" if border else '', zeta, mass, time.time() - t00))
    return res


if __name__ == '__main__':
    N = int(sys.argv[1]); Nf = int(sys.argv[2]); u1 = float(sys.argv[3]); dq = float(sys.argv[4])
    nproc = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    border = len(sys.argv) > 6 and sys.argv[6] == 'border'
    ctx.prec = rs.PREC
    res = outer(N, Nf, u1, dq, nproc, border)
    with open(os.path.join(HERE, '..', 'data', 'outer_%d%s.json' % (N, '_border' if border else '')), 'w') as f:
        json.dump(res, f, indent=1)
