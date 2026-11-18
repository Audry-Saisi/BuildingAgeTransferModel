"""F1 vs log2(sample size) plot from results_transfer.json and the Madrid CV report.
    python figures/make_plot.py results_transfer.json models/stage1_madrid.cv.json
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'results_transfer.json'))
MC = json.load(open(sys.argv[2] if len(sys.argv) > 2 else 'models/stage1_madrid.cv.json'))
ZERO_SHOT = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5695
ns = [5, 25, 50, 100, 200]; x = np.log2(ns)
mu = [R[str(n)]['f1_mean'] for n in ns]; sd = [R[str(n)]['f1_std'] for n in ns]
# organisers' Notebook 4 prototype baseline (10 random draws each)
bmu = [0.5437, 0.5986, 0.6079, 0.6129, 0.6150]; bsd = [0.0324, 0.0176, 0.0101, 0.0097, 0.0036]
mad = MC['random']['f1_mean']

ink, ink2, grid, bg = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': ink2, 'axes.labelcolor': ink,
                     'xtick.color': ink2, 'ytick.color': ink2})
fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
fig.patch.set_facecolor(bg); ax.set_facecolor(bg)
ax.axhline(mad, color=ink2, lw=1.2, ls='--')
ax.text(x[0], mad + 0.006, f'Madrid CV (random folds) {mad:.3f}', color=ink2, fontsize=9)
ax.axhline(ZERO_SHOT, color=ink2, lw=1.2, ls=':')
ax.text(x[-1], ZERO_SHOT - 0.016, f'Zero-shot, no Amsterdam labels {ZERO_SHOT:.3f}', color=ink2, fontsize=9, ha='right')
ax.errorbar(x, bmu, yerr=bsd, fmt='o-', color='#eb6834', lw=2, ms=7, capsize=4, label='Notebook baseline (prototypes)')
ax.errorbar(x, mu, yerr=sd, fmt='o-', color='#2a78d6', lw=2, ms=7, capsize=4,
            label='Ours (residual LR + booster + smoothing)')
for xi, m in zip(x, mu):
    ax.annotate(f'{m:.3f}', (xi, m), textcoords='offset points', xytext=(-10, 4), ha='right', fontsize=9, color=ink)
ax.set_xticks(x); ax.set_xticklabels([f'{n}\n(log2={np.log2(n):.2f})' for n in ns], fontsize=9)
ax.set_xlabel('Labelled Amsterdam pixels per class'); ax.set_ylabel('Macro F1 (mean ± sd)')
ax.set_ylim(0.5, 0.76); ax.grid(axis='y', color=grid, lw=0.8); ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.legend(loc='lower right', frameon=False, fontsize=9)
ax.set_title('Amsterdam macro-F1 vs label budget (5-fold × 2 repeats)', loc='left', fontsize=12, color=ink)
plt.tight_layout(); plt.savefig('figures/f1_vs_log2n.png', facecolor=bg)
