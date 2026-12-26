"""
Figures 3-6 for the second revision, on the cleaned data, in the style of make_revision_figures.py

    fig3_leakage_per_fruit   random vs grouped 5-fold CV (RF, baseline), cleaned data   (outputs/revision2/leakclean)
    fig4_ablation            RF, four feature sets                          (outputs/revision2/cleaned)
    fig5_paired              paired F1 differences, 25 classifier-fold pairs              (outputs/revision2/cleaned)
    fig6_feature_scores      ANOVA F of the 42 features, cleaned data                     (outputs/revision2/leakclean)

Usage: python revision2_figures.py   -> outputs/revision2/figures/
"""
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_revision_figures as mrf
from make_revision_figures import COLORS, DOUBLE, INK

R2 = os.path.join('outputs', 'revision2')
OUT = os.path.join(R2, 'figures')
mrf.OUT = OUT
SUBSETS = ['all', 'banana', 'durian', 'guava', 'mango', 'papaya']
MODES = ['baseline', 'colourmask', 'mask', 'mask3d']
MODE_COL = {'baseline': '#BDBDBD', 'colourmask': COLORS['hc'] if 'hc' in COLORS else '#E69F00',
            'mask': COLORS['cnn'], 'mask3d': COLORS['rgbd']}
MODE_LABEL = {'baseline': 'Baseline (whole image)', 'colourmask': 'Greyscale mask', 'mask': 'Depth mask',
              'mask3d': 'Depth mask + 3D'}
DROP = '#C8602F'


def finish(ax):
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


def fig3():
    t = pd.read_csv(os.path.join(R2, 'leakclean', 'per_fold.csv'))
    g = t.groupby(['fruit', 'split'])['f1_score'].agg(['mean', 'std']).unstack('split').loc[SUBSETS]
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.5))
    x = np.arange(len(SUBSETS))
    w = 0.36
    kw = dict(capsize=2.2, error_kw=dict(elinewidth=0.7, capthick=0.7, ecolor=INK))
    ax.bar(x - w / 2 - 0.01, g[('mean', 'random')], w, yerr=g[('std', 'random')], color='#D3D3D3',
           label='Random 5-fold (ignores near-duplicates)', **kw)
    ax.bar(x + w / 2 + 0.01, g[('mean', 'grouped')], w, yerr=g[('std', 'grouped')], color=COLORS['cnn'],
           label='Grouped 5-fold (near-duplicates in the same fold)', **kw)
    for xi, f in zip(x, SUBSETS):
        r = g.loc[f]
        top = max(r[('mean', 'random')] + r[('std', 'random')], r[('mean', 'grouped')] + r[('std', 'grouped')])
        ax.text(xi, top + 0.008, f"−{100 * (r[('mean', 'random')] - r[('mean', 'grouped')]):.1f}", ha='center',
                va='bottom', fontsize=7, color=DROP, fontweight='bold')
    ax.set_xticks(x, [s.capitalize() for s in SUBSETS])
    ax.set_ylabel('Weighted F1 (mean ± SD)')
    ax.set_ylim(0.75, 1.04)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.2, borderaxespad=0.2)
    finish(ax)
    mrf.save(fig, 'fig3_leakage_per_fruit')


def fig4():
    s = pd.read_csv(os.path.join(R2, 'cleaned', 'per_fold.csv'))
    s = s[(s['data'] == 'cleaned') & (s['model'] == 'Random Forest')]
    g = s.groupby(['mode', 'fruit'])['f1_score'].agg(['mean', 'std'])
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.35))
    x = np.arange(len(SUBSETS))
    w = 0.2
    for k, mode in enumerate(MODES):
        r = g.loc[mode].loc[SUBSETS]
        ax.bar(x + (k - 1.5) * (w + 0.01), r['mean'], w, yerr=r['std'], color=MODE_COL[mode], label=MODE_LABEL[mode],
               capsize=1.8, error_kw=dict(elinewidth=0.6, capthick=0.6, ecolor=INK))
    ax.set_xticks(x, [f.capitalize() for f in SUBSETS])
    ax.set_ylabel('Weighted F1 (random forest)')
    ax.set_ylim(0.80, 1.03)
    ax.legend(loc='upper left', ncol=4, handlelength=1.2, borderaxespad=0.2, fontsize=6.5)
    finish(ax)
    mrf.save(fig, 'fig4_ablation')


def fig5():
    res = pd.read_csv(os.path.join(R2, 'cleaned', 'per_fold.csv'))
    res = res[res['data'] == 'cleaned']
    wide = res.pivot_table(index=['fruit', 'model', 'fold'], columns='mode', values='f1_score')
    diffs = {'Greyscale mask − Baseline': (100 * (wide['colourmask'] - wide['baseline']), MODE_COL['colourmask']),
             'Depth mask − Greyscale mask': (100 * (wide['mask'] - wide['colourmask']), COLORS['cnn']),
             '(Depth mask + 3D) − Depth mask': (100 * (wide['mask3d'] - wide['mask']), COLORS['rgbd'])}
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.3), sharey=True, gridspec_kw={'wspace': 0.08})
    rng = np.random.default_rng(0)
    for ax, (title, (d, col)) in zip(axes, diffs.items()):
        data = [d.xs(f, level='fruit').values for f in SUBSETS]
        bp = ax.boxplot(data, positions=range(len(SUBSETS)), widths=0.5, showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, lw=1.0), whiskerprops=dict(color='#777777', lw=0.7),
                        capprops=dict(color='#777777', lw=0.7), boxprops=dict(lw=0.6, ec='#777777'))
        for b in bp['boxes']:
            b.set_facecolor(mpl.colors.to_rgba(col, 0.18))
        for i, v in enumerate(data):
            ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=6, color=col, lw=0, alpha=0.9, zorder=3)
        ax.axhline(0, color='#888888', lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_xticks(range(len(SUBSETS)), [f.capitalize()[:3] if f != 'all' else 'All' for f in SUBSETS])
        ax.set_title(title, fontsize=7.5, pad=4)
        finish(ax)
    axes[0].set_ylabel('F1 difference (points)')
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    mrf.save(fig, 'fig5_paired')


def fig6():
    an = pd.read_csv(os.path.join(R2, 'leakclean', 'anova.csv'))
    a = an[an['subset'] == 'all'].sort_values('rank').head(25)
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.55))
    ax.bar(range(25), a['F'], width=0.72, color=[COLORS['rgbd'] if d else COLORS['dino'] for d in a['is_3d']])
    ax.set_yscale('log')
    ax.set_xticks(range(25), a['feature'], rotation=60, ha='right', rotation_mode='anchor', fontsize=6.5)
    ax.set_xlim(-0.6, 24.6)
    ax.set_ylabel('ANOVA F-value (log scale)')
    ax.legend(handles=[mpl.patches.Patch(color=COLORS['dino'], label='Colour / texture / shape'),
                       mpl.patches.Patch(color=COLORS['rgbd'], label='3D geometric')],
              loc='upper right', handlelength=1.2)
    finish(ax)
    mrf.save(fig, 'fig6_feature_scores')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    os.makedirs(OUT, exist_ok=True)
    for f in (sys.argv[1:] or ['fig3', 'fig4', 'fig5', 'fig6']):
        globals()[f]()
