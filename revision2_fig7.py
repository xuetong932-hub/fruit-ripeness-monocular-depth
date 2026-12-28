# -*- coding: utf-8 -*-
"""
Network leakage test on the cleaned data (Fig. 7). EfficientNet-B0 (RGB, seed 42) under the random stratified split of
the cleaned images (dl_baselines.py train --split random --exclude label_conflict_images.csv) against the grouped run.
Each random-split test image is flagged by whether a member of its 6-bit near-duplicate group lies in the other four
folds (including the internal validation subset); both predictions (random and grouped split) of the same images are scored. Group bootstrap (1,000) for the gap.
Output: outputs/revision2/leakclean/dl_leakage_like_for_like.csv, outputs/revision2/figures/fig7_leakage.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

import extra_experiments as ex
import make_revision_figures as mrf
from make_revision_figures import COLORS, SINGLE, INK, LIGHT_TEAL, panel_label, save

R2 = os.path.join('outputs', 'revision2')
mrf.OUT = os.path.join(R2, 'figures')
OUT = os.path.join(R2, 'leakclean')


def wf1(y, p):
    return f1_score(y, (p >= 0.5).astype(int), average='weighted')


def table(suffix='_clean', out='dl_leakage_like_for_like.csv'):
    f = ex.load_folds()
    r = pd.read_csv(os.path.join('outputs', 'dl', 'efficientnet_b0_rgb_random' + suffix, 'oof_predictions.csv'))
    g = pd.read_csv(os.path.join('outputs', 'dl', 'efficientnet_b0_rgb' + suffix, 'oof_predictions.csv'))
    m = r.merge(f[['path', 'group']], on='path').merge(g[['path', 'prob']].rename(columns={'prob': 'pg'}), on='path')
    m['dup'] = False
    for k in range(5):
        tr = set(m.loc[m.fold != k, 'group'])
        te = m.fold == k
        m.loc[te, 'dup'] = m.loc[te, 'group'].isin(tr)
    rows = []
    for name, s in [('all', m), ('group member in the other folds', m[m.dup]), ('no group member in the other folds', m[~m.dup])] + \
            [(fr, m[m.fruit == fr]) for fr in ex.SUBSETS if fr != 'all']:
        rows.append({'images': name, 'n': len(s), 'random_split': wf1(s.y, s.prob), 'grouped_split': wf1(s.y, s.pg)})
    t = pd.DataFrame(rows)
    t['gap_points'] = 100 * (t.random_split - t.grouped_split)
    rng = np.random.default_rng(0)
    idx = m.groupby('group').indices
    gs = np.array(list(idx))
    y, pr, pg = m.y.values, m.prob.values, m.pg.values
    boot = []
    for _ in range(1000):
        sel = np.concatenate([idx[x] for x in rng.choice(gs, len(gs))])
        boot.append(100 * (wf1(y[sel], pr[sel]) - wf1(y[sel], pg[sel])))
    t['ci_lo'], t['ci_hi'] = np.nan, np.nan
    t.loc[0, ['ci_lo', 'ci_hi']] = np.percentile(boot, [2.5, 97.5])
    os.makedirs(OUT, exist_ok=True)
    t.to_csv(os.path.join(OUT, out), index=False)
    print(t.round(4).to_string(index=False))
    return t


def figure(t):
    rf = pd.read_csv(os.path.join(R2, 'cleaned_extra', 'threshold', 'threshold_sensitivity.csv'))
    rf_r = float(rf.loc[rf.threshold == 'random split', 'f1_mean'].iloc[0])
    rf_g = float(rf.loc[rf.threshold.astype(str) == '6', 'f1_mean'].iloc[0])
    a0 = t.iloc[0]
    rows = [('HC + RF', rf_g, rf_r, 'hc'), ('EfficientNet-B0', a0.grouped_split, a0.random_split, 'cnn')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(SINGLE, 1.8), gridspec_kw={'width_ratios': [1.1, 1], 'wspace': 0.75})
    for i, (n, g, r, c) in enumerate(rows):
        a.plot([g, r], [i, i], color='#D5D5D5', lw=2.2, zorder=1)
        a.plot(g, i, 'o', color=COLORS[c], ms=5, zorder=3)
        a.plot(r, i, 'o', mfc='white', mec=COLORS[c], mew=1.2, ms=5, zorder=3)
        a.text((g + r) / 2, i + 0.22, f'+{100 * (r - g):.1f}', ha='center', va='bottom', fontsize=6.5)
    a.set_yticks([0, 1], [r[0] for r in rows])
    a.set_ylim(-0.5, 1.7)
    a.set_xlim(0.90, 1.0)
    a.set_xlabel('Weighted F1')
    a.legend(handles=[mpl.lines.Line2D([], [], marker='o', color='#555555', lw=0, ms=4.5, label='Grouped'),
                      mpl.lines.Line2D([], [], marker='o', mfc='white', mec='#555555', lw=0, ms=4.5, label='Random')],
             loc='upper left', ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0)
    panel_label(a, 'a', x=-0.08, y=1.04)
    sub = t.iloc[1:3]
    x = np.arange(2)
    for dx, col, c, lab in ((-0.18, 'random_split', COLORS['cnn'], 'Random'), (0.18, 'grouped_split', LIGHT_TEAL, 'Grouped')):
        b.bar(x + dx, sub[col].values, width=0.34, color=c, ec='none', label=lab)
        for xi, v in zip(x + dx, sub[col].values):
            b.text(xi, v - 0.003, f'{v:.3f}', ha='center', va='top', rotation=90, fontsize=5.8,
                   color='white' if col == 'random_split' else INK)
    b.set_xticks(x, [f'Yes\n{int(sub.n.iloc[0]):,}', f'No\n{int(sub.n.iloc[1]):,}'])
    b.set_xlabel('Group member in\nother folds (n)')
    b.set_ylim(0.90, 1.03)
    b.set_yticks([0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
    b.set_xlim(-0.5, 1.5)
    b.set_ylabel('Weighted F1')
    b.legend(loc='upper center', ncol=2, fontsize=5.8, handlelength=1, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)
    panel_label(b, 'b', x=-0.25, y=1.04)
    save(fig, 'fig7_leakage')


if __name__ == '__main__':
    t = table()
    figure(t)
    table('', 'dl_leakage_like_for_like_published.csv')  # published data (21,952 images), for Supplementary S7
