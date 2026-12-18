# (6) h = (2/3) q (y cos th - x sin th) + q (cos th Im E - sin th Re E),
#     E = int_0^u [ -(2/3)(1-cos) - (1/(3A)) int_0^u' A sin - (J w)/3 + i w ] e^{i th}/q,   w = v + sin(u) th'
# (7) I = int [ -g cos th h^2/(3A) + v sin th h^2/(3A) + 2 v^2 h - 2 v h Y1 th' ]  (h, Y1 non-periodic)
import numpy as np, sys
sys.path.insert(0, 'num'); sys.path.insert(0, 'experiments')
import check_robin as cr
x = cr.x; ct_ = cr.ctrap
for i in [12, 24, 36]:
    r = cr.lin(i); a = r['a']; th = r['th']; A = r['A']; v = r['v']; g = r['g']; h = r['h']
    q = A**(1/3); st, ct = np.sin(th), np.cos(th)
    thp = cr.deriv(th)
    xs = ct_(ct/q); y = 1.5*q**2
    hs = (2/3)*q*(y*ct - xs*st)
    w = v + np.sin(x)*thp
    Jw = ct_(ct*w)/A
    re = -(2/3)*(1-np.cos(x)) - ct_(A*np.sin(x))/(3*A) - Jw/3
    E = ct_((re + 1j*w)*(ct + 1j*st)/q)
    defect = q*(ct*E.imag - st*E.real)
    print('a=%.2e' % a, ' max|h - hs - defect|/a = %.2e' % (np.abs(h - hs - defect).max()/a), ' ; |w| at u=1e-6,1e-4,1e-2,1:', ' '.join('%.2e' % abs(w[np.argmin(np.abs(x-uu))]) for uu in [1e-6, 1e-4, 1e-2, 1]),
          ' ; defect/a at u/a=10,1e3,1e5:', ' '.join('%.2e' % (defect[np.argmin(np.abs(x-uu*a))]/a) for uu in [10, 1e3, 1e5]))
    # Y1 (non-periodic): Y1' = -V h, and A g = h cos + Y1 sin
    with np.errstate(divide='ignore', invalid='ignore'):
        Y1 = np.where(st > 1e-14, (A*g - h*ct)/st, 0.0)
    V = r['V']
    Y1b = -ct_(V*h)
    print('   max|Y1 - (-int V h)|/a = %.2e' % (np.abs(Y1 - Y1b)[5:].max()/a))
    I1 = 2*np.sum(0.5*np.diff(x)*((cr.deriv(-(np.zeros_like(x))))[1:]*0))  # placeholder 0
    aV = -(g*ct + v*st)/(3*A) - cr.deriv(v)
    Idir = cr.integ(aV*h**2)
    integrand = -g*ct*h**2/(3*A) + v*st*h**2/(3*A) + 2*v**2*h - 2*v*h*Y1b*thp
    I7 = cr.integ(integrand)
    # partial integrals up to u = R a
    cum = 2*ct_(integrand)
    print('   I/a^2: direct %.6f   formula (7) %.6f ;  partial (7) up to u/a = 10,1e2,1e3,1e4,1e5:' % (Idir/a**2, I7/a**2), ' '.join('%.5f' % (cum[np.argmin(np.abs(x-R*a))]/a**2) for R in [10, 1e2, 1e3, 1e4, 1e5]))
print('--- restricted checks')
for i in [24]:
    r = cr.lin(i); a = r['a']; th = r['th']; A = r['A']; v = r['v']; g = r['g']; h = r['h']
    q = A**(1/3); st, ct = np.sin(th), np.cos(th); thp = cr.deriv(th)
    xs = ct_(ct/q); y = 1.5*q**2; hs = (2/3)*q*(y*ct - xs*st)
    w = v + np.sin(x)*thp; Jw = ct_(ct*w)/A
    re = -(2/3)*(1-np.cos(x)) - ct_(A*np.sin(x))/(3*A) - Jw/3
    E = ct_((re + 1j*w)*(ct + 1j*st)/q); defect = q*(ct*E.imag - st*E.real)
    Y1b = -ct_(r['V']*h)
    for R in [1, 10, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]:
        k = np.argmin(np.abs(x - R*a))
        print('u/a=%.0e  h/a=%+.5f hs/a=%+.5f defect/a=%+.2e  err=%.1e | Y1/a (alg) %+.5f  (-int V h) %+.5f' % (R, h[k]/a, hs[k]/a, defect[k]/a, (h-hs-defect)[k]/a, (A*g-h*ct)[k]/st[k]/a, Y1b[k]/a))
