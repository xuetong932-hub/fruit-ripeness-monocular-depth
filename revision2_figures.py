"""
Figures 3-6 for the second revision, on the cleaned data, in the style of make_revision_figures.py

    fig3_leakage_per_fruit   random vs grouped 5-fold CV (RF, baseline), cleaned data   (outputs/revision2/leakclean)
    fig4_ablation            pre-specified RF, four feature sets                          (outputs/revision2/cleaned)
    fig5_paired              paired F1 differences of the random forest, 25 splits        (outputs/revision2/cleaned)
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
    """random forest, 25 repeated splits: every split, mean and corrected 90% CI, equivalence margin of 1 point"""
    res = pd.read_csv(os.path.join(R2, 'cleaned', 'repeated_per_fold.csv'))
    res = res[res['model'] == 'Random Forest']
    wide = res.pivot_table(index=['fruit', 'repeat', 'fold'], columns='mode', values='f1_score')
    pw = pd.read_csv(os.path.join(R2, 'cleaned', 'pairwise.csv')).set_index(['fruit', 'a', 'b'])
    panels = [('colourmask', 'baseline', 'Greyscale mask − whole image', MODE_COL['colourmask']), ('mask', 'baseline', 'Depth mask − whole image', COLORS['cnn']),
              ('mask', 'colourmask', 'Depth mask − greyscale mask', COLORS['cnn']), ('mask3d', 'mask', '3D features added', COLORS['rgbd'])]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.35), sharey=True, gridspec_kw={'wspace': 0.08})
    rng = np.random.default_rng(0)
    for ax, (a, b, title, col) in zip(axes, panels):
        ax.axhspan(-1, 1, color='#EDEDED', lw=0, zorder=0)
        ax.axhline(0, color='#888888', lw=0.7, ls=(0, (3, 2)), zorder=1)
        for i, f in enumerate(SUBSETS):
            v = 100 * (wide.loc[f, a] - wide.loc[f, b]).values
            r = pw.loc[(f, a, b)]
            assert len(v) == 25 and abs(v.mean() - r.diff_points) < 1e-3, (f, a, b, v.mean(), r.diff_points)
            ax.scatter(i + rng.uniform(-0.2, 0.2, 25), v, s=4, color=col, lw=0, alpha=0.4, zorder=2)
            ax.errorbar(i, r.diff_points, yerr=[[r.diff_points - r.ci90_lo_points], [r.ci90_hi_points - r.diff_points]], fmt='o', ms=3.6, color=INK, mfc='white', mew=0.9,
                        elinewidth=1.0, capsize=2.2, capthick=0.9, zorder=3)
        ax.set_xticks(range(len(SUBSETS)), ['All', 'Ban.', 'Dur.', 'Gua.', 'Man.', 'Pap.'], fontsize=6.5)
        ax.set_title(title, fontsize=7, pad=4)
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
