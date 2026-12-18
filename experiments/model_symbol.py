import mpmath as mp
mp.mp.dps = 30
s3 = mp.sqrt(3)
# roots of tan(pi p/2) = sqrt3 (p+1)
f = lambda p: mp.sin(mp.pi*p/2) - s3*(p+1)*mp.cos(mp.pi*p/2)
beta = mp.findroot(f, 0.8)
K = mp.findroot(lambda K: K*mp.tanh(K) - mp.pi/(2*s3), 1.1); kap = 2*K/mp.pi
print('beta', beta, 'kappa', kap, 'check root', abs(f(-1+1j*kap)))
# other real roots
for guess in [-2.8, -4.9, -6.9, 2.9, 4.9, 6.95]:
    try: print('root', mp.findroot(f, guess))
    except Exception as e: print('fail', guess)
# complex roots search on a grid
import itertools
found = set()
for re in [x*0.5 for x in range(-20, 21)]:
    for im in [0.3, 1.0, 2.0, 4.0]:
        try:
            r = mp.findroot(f, mp.mpc(re, im))
            if abs(f(r)) < 1e-20 and abs(r.imag) > 1e-8:
                found.add((round(float(r.real), 8), round(float(r.imag), 8)))
        except Exception: pass
print('complex roots', sorted(found))
# weighted row-sum norm of model
def N(p):
    g = lambda r: abs(mp.log(abs(1 - r**-2))) * r**p
    return (mp.quad(g, [0, 0.5, 1/mp.sqrt(2), 1, 2, 10, mp.inf])) / (s3*mp.pi)
for p in [-0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    m = mp.tan(mp.pi*p/2)/(s3*(p+1))
    print('p=%5.2f  N(p)=%.4f   m(p)=%.4f' % (p, N(p), m))
