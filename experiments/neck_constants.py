# Floating point values of the constants of the neck estimate (Part H) at the reference wave:
#   hper = a eta + G+ * F on the neck A = (u = R0 a, u1),  F = eps hper + lam rho sin u - a (xi |D| eta - c0 eta)
import sys, numpy as np
sys.path.insert(0, 'experiments')
import green as gr
d = np.load('scratch/lin_ref.npz')
l, u, eps, rho, hper, Y1per = d['l'], d['u'], d['eps'], d['rho'], d['hper'], d['Y1per']; lam = float(d['lam']); a = float(d['a'])
c0 = 1 / np.sqrt(3)
xi = np.exp(l)
dl = np.gradient(l); dl[0] = dl[1]; dl[-1] = dl[-2]
s0 = a
eta = 1 / (1 + (xi / s0) ** 2); Deta = s0 * (s0 ** 2 - xi ** 2) / (xi ** 2 + s0 ** 2) ** 2
srcl = rho * np.sin(u)                                  # multiplies lam
F = eps * hper + lam * srcl - a * (xi * Deta - c0 * eta)
print('a = %.3e, lam/a = %.4f, sup|hper|/a = %.3f, sup|Y1per|/a = %.3f' % (a, lam / a, np.abs(hper).max() / a, np.abs(Y1per).max() / a))
# rows at the geometric midpoints of the mesh (the kernel has a logarithmic singularity at xi = s)
allrows = np.where((u >= 1e2 * a) & (u < 0.1))[0][::20]
xr = np.sqrt(xi[allrows] * xi[allrows + 1])
GP = gr.Gp(xr[:, None] / xi[None, :])
hr = 0.5 * (hper[allrows] + hper[allrows + 1]); er = 1 / (1 + (xr / s0) ** 2)
for u1 in [0.03, 0.05, 0.1]:
    for R0 in [1e2, 1e3, 1e4]:
        I = u < R0 * a; A = (u >= R0 * a) & (u < u1); B = u >= u1
        sel = (u[allrows] >= R0 * a) & (u[allrows] < u1)
        G = GP[sel]
        i1 = np.where(B)[0][0]
        rep = G @ (F * dl) + a * er[sel]
        gA = (np.abs(G[:, A]) @ (np.abs(eps[A]) * dl[A])).max(); gAB = (np.abs(G[:, B]) @ (np.abs(eps[B]) * dl[B])).max()
        kA = np.abs(G @ (srcl * dl)).max()
        d1 = np.abs(a * er[sel] + G[:, I] @ (F[I] * dl[I]) - a * (G[:, ~I] @ ((xi * Deta - c0 * eta)[~I] * dl[~I]))).max() / a
        gcA = np.sum(np.abs(gr.Gc(xi[i1] / xi[A])) * np.abs(eps[A]) * dl[A]); gcB = np.sum(np.abs(gr.Gc(xi[i1] / xi[B])) * np.abs(eps[B]) * dl[B])
        kc = abs(np.sum(gr.Gc(xi[i1] / xi) * srcl * dl))
        L1A = np.sum(np.abs(eps[A]) * dl[A])
        print('u1=%.2f R0=%.0e: rep err %.1e a | gamma_A %.4f gamma_AB %.4f k_A %.4f d1 %.3f | Gc: gamma_A %.4f gamma_B %.4f k %.4f | int_A|eps| %.4f sup_A|eps| %.4f' % (
            u1, R0, np.abs(rep - hr[sel]).max() / a, gA, gAB, kA, d1, gcA, gcB, kc, L1A, np.abs(eps[A]).max()), flush=True)
