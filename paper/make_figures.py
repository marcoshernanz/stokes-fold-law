# Figures of the paper. Run from the repository root:  python paper/make_figures.py
# Input: data/float_law.json (floating point, made by experiments/float_law.py), data/pair_6600.json (certified constants).
# Output: paper/figures/fig_law.pdf, paper/figures/fig_inner.pdf
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'font.serif': ['STIX Two Text', 'STIXGeneral'],
                     'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'axes.labelsize': 9, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': 0.6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'lines.linewidth': 1.0, 'legend.frameon': False})
kappa = 0.714302316166479
omega = 1.19727379646716
d = json.load(open('data/float_law.json'))
pr = json.load(open('data/pair_6600.json'))
a = np.array(d['a']); lh = np.array(d['lamh']); qq = np.array(d['qq']); dE = np.array(d['dE'])
keep = a > 3e-10          # the float linearisation loses accuracy below
a, lh, qq, dE = a[keep], lh[keep], qq[keep], dE[keep]

def fit(y, m):
    X = np.c_[np.cos(kappa * np.log(a[m])), np.sin(kappa * np.log(a[m]))]
    return np.linalg.lstsq(X, y[m], rcond=None)[0]

fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
m = a < 1e-4
s = np.logspace(np.log10(a.min()), np.log10(a.max()), 600)
for y, col, lab in [(lh, 'C0', r'$\hat\lambda_a$'), (dE, 'C3', r'$\mathrm{d}E/\mathrm{d}a$')]:
    c = fit(y, m)
    ax[0].plot(np.log10(s), c[0] * np.cos(kappa * np.log(s)) + c[1] * np.sin(kappa * np.log(s)), color=col, lw=0.7)
    ax[0].plot(np.log10(a), y, 'o', ms=2.6, color=col, label=lab)
ax[0].axhline(0, color='k', lw=0.4)
ax[0].set_xlabel(r'$\log_{10}a$'); ax[0].legend(loc='upper left', ncol=2, handletextpad=0.2, columnspacing=1.0)
ax[0].set_ylim(-0.8, 1.0)

i, j = np.triu_indices(len(a), 1)
x = kappa * np.log(a[i] / a[j]); w = lh[i] * qq[j] - lh[j] * qq[i]
xm = np.mod(x, 2 * np.pi)
t = np.linspace(0, 2 * np.pi, 400)
lo, hi = pr['amp']; e0 = pr['e0']
up = np.maximum(lo * np.sin(t), hi * np.sin(t)) + e0; dn = np.minimum(lo * np.sin(t), hi * np.sin(t)) - e0
ax[1].fill_between(t, dn, up, color='0.8', lw=0, label='certified')
ax[1].plot(xm, w, '.', ms=1.5, color='C0', label='computed')
ax[1].set_xlabel(r'$\kappa\log(a/b)\ \mathrm{mod}\ 2\pi$'); ax[1].set_xlim(0, 2 * np.pi)
ax[1].set_xticks([0, np.pi, 2 * np.pi]); ax[1].set_xticklabels(['0', r'$\pi$', r'$2\pi$'])
ax[1].set_ylabel(r'$\hat\lambda_aq_b-\hat\lambda_bq_a$', labelpad=1); ax[1].legend(loc='upper right')
fig.tight_layout(w_pad=1.5)
fig.savefig('paper/figures/fig_law.pdf'); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.4))
for k, (key, p) in enumerate(sorted(d['prof'].items(), key=lambda kv: -float(kv[0]))):
    u = np.array(p['u']); th = np.degrees(np.array(p['th'])); a0 = float(key)
    e = int(np.floor(np.log10(a0))); lab = r'$%.1f\times10^{%d}$' % (a0 / 10**e, e)
    ax[0].plot(np.log10(u), th, color='C%d' % k)
    ax[1].plot(np.log10(u / a0), th, color='C%d' % k, label=lab)
for b in ax:
    b.axhline(30, color='k', lw=0.4, ls=':'); b.set_ylim(0, 33)
ax[0].set_xlabel(r'$\log_{10}u$'); ax[0].set_ylabel(r'$\theta_a$ (degrees)'); 
ax[0].set_xlim(-14, 0.5)
ax[1].set_xlabel(r'$\log_{10}(u/a)$'); ax[1].set_xlim(-2, 6)
ax[1].legend(loc='upper left', title=r'$a$', fontsize=7.5, title_fontsize=7.5, handlelength=1.2, borderaxespad=0.3, labelspacing=0.25)
ins = ax[1].inset_axes([0.5, 0.12, 0.46, 0.5])
for k, (key, p) in enumerate(sorted(d['prof'].items(), key=lambda kv: -float(kv[0]))):
    u = np.array(p['u']); th = np.degrees(np.array(p['th'])); a0 = float(key)
    ins.plot(np.log10(u / a0), th, color='C%d' % k)
ins.axhline(30, color='k', lw=0.4, ls=':'); ins.set_xlim(-0.5, 4); ins.set_ylim(29.4, 30.6); ins.tick_params(labelsize=7)
fig.tight_layout(w_pad=1.5)
fig.savefig('paper/figures/fig_inner.pdf'); plt.close(fig)
