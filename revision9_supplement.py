"""
Figures and tables of Supplementary Sections S2, S4, S5 and S6 on the cleaned data (nothing is trained here; the stored scores
and out-of-fold predictions of the main analysis are read)

  python revision9_supplement.py
Output: outputs/revision9/  calibration_*.csv, depth_model_size.csv, single_splits.csv, figS2_efficiency.*, figS3_calibration.*
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import make_revision_figures as mrf
from calibration_analysis import calibration
from make_revision_figures import COLORS, DOUBLE, LABEL_BOX, MARKERS, SEQ, SINGLE, panel_label, save

R2, OUT = os.path.join('outputs', 'revision2'), os.path.join('outputs', 'revision9')
mrf.OUT = OUT
FRUITS = ['banana', 'durian', 'guava', 'mango', 'papaya']
NETS = {'convnext_tiny_rgb': ('ConvNeXt-Tiny', 'cnn'), 'efficientnet_b0_rgb': ('EfficientNet-B0', 'cnn'), 'yolo26s-cls': ('YOLO26s-cls', 'cnn'),
        'efficientnet_b0_rgbd': ('EfficientNet-B0, early fusion', 'rgbd'), 'efficientnet_b0_rgbd_late': ('EfficientNet-B0, late fusion', 'rgbd'),
        'efficientnet_b0_rgbd_xattn': ('EfficientNet-B0, cross-attention', 'rgbd')}
HC = {'dinov2': ('DINOv2 + SVM', 'dino'), 'sammask': ('HC + SAM mask + RF', 'hc'), 'colourmask': ('HC + greyscale mask + RF', 'hc'), 'mask': ('HC + depth mask + RF', 'hc'),
      'baseline': ('HC + RF', 'hc'), 'mask3d': ('HC + depth mask + 3D + RF', 'hc')}
GROUP = {n: g for n, g in [*NETS.values(), *HC.values()]}


def predictions():
    f = pd.read_csv(os.path.join('outputs', 'folds.csv')).set_index('path'); out = {}
    for k, (n, _) in NETS.items():
        d = pd.read_csv(os.path.join('outputs', 'dl', k + '_clean', 'oof_predictions.csv')); out[n] = d[['path', 'y', 'prob']]
    o = pd.read_csv(os.path.join(R2, 'cleaned', 'oof_pooled.csv.gz')); o = o[o.data == 'cleaned']
    for k, (n, _) in HC.items():
        out[n] = o[(o['mode'] == k) & (o.model == ('SVM' if k == 'dinov2' else 'Random Forest'))][['path', 'y', 'prob']]
    for n, d in out.items():
        assert len(d) == 20862 and d.path.is_unique, (n, len(d)); d.insert(1, 'fruit', f.fruit[d.path].values)
    return out


def tables(P):
    summ, curve, per = [], [], []
    for n, d in P.items():
        y, p = d.y.values, d.prob.values; q = p >= .5; e, c = calibration(y, p); curve.append(c.assign(method=n))
        summ.append(dict(method=n, n=len(d), ece=e, brier=np.mean((p - y) ** 2), ripe_as_ripe=int((~q & (y == 0)).sum()), ripe_as_unripe=int((q & (y == 0)).sum()),
                         unripe_as_ripe=int((~q & (y == 1)).sum()), unripe_as_unripe=int((q & (y == 1)).sum()), ripe_error_rate=q[y == 0].mean(), unripe_error_rate=(~q[y == 1]).mean()))
        for f, g in d.groupby('fruit'):
            per.append(dict(method=n, fruit=f, n=len(g), ece=calibration(g.y.values, g.prob.values)[0]))
    s, c, p = pd.DataFrame(summ), pd.concat(curve), pd.DataFrame(per)
    for d, name in ((s, 'summary'), (c, 'curves'), (p, 'per_fruit')):
        d.round(6).to_csv(os.path.join(OUT, f'calibration_{name}.csv'), index=False, lineterminator='\n')
    print(s.round(4).to_string()); print(p.pivot(index='method', columns='fruit', values='ece').round(3).to_string())
    return s.set_index('method'), c


def fig_calibration(s, c):
    fig = plt.figure(figsize=(DOUBLE, 2.3)); gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=.45); ax = fig.add_subplot(gs[0])
    ax.plot([0, 1], [0, 1], color='#B0B0B0', lw=.7, ls=(0, (3, 2)))
    for m in ('ConvNeXt-Tiny', 'EfficientNet-B0, early fusion', 'DINOv2 + SVM', 'HC + RF'):
        g, r = GROUP[m], c[(c.method == m) & (c.n >= 20)]
        ax.plot(r.mean_prob, r.frac_unripe, marker=MARKERS[g], color=COLORS[g], ms=3.2, lw=1.1, label=f'{m} (ECE {s.ece[m]:.3f})')
    ax.set(xlabel='Predicted probability of unripe', ylabel='Observed fraction unripe', xlim=(0, 1), ylim=(0, 1), aspect='equal')
    ax.legend(loc='upper left', bbox_to_anchor=(-.18, -.3), ncol=1, fontsize=6.3, handlelength=1.6, markerscale=.9, borderaxespad=0); panel_label(ax, 'a', x=-.12)
    for k, (m, lab) in enumerate((('ConvNeXt-Tiny', 'b'), ('HC + RF', 'c'))):
        a = fig.add_subplot(gs[k + 1]); t = s.loc[m]; M = np.array([[t.ripe_as_ripe, t.ripe_as_unripe], [t.unripe_as_ripe, t.unripe_as_unripe]], float); F = M / M.sum(1, keepdims=True)
        a.imshow(F, cmap=SEQ, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f'{F[i, j]:.3f}\n({int(M[i, j]):,})', ha='center', va='center', fontsize=6.3, color='white' if F[i, j] > .6 else '#222222')
        a.set_xticks([0, 1], ['Ripe', 'Unripe']); a.set_yticks([0, 1], ['Ripe', 'Unripe']); a.set(xlabel='Predicted', ylabel='True'); a.set_title(m, fontsize=7.5, pad=3); a.tick_params(length=0)
        for x in a.spines.values(): x.set_visible(False)
        panel_label(a, lab, x=-.25)
    save(fig, 'figS3_calibration')


def fig_efficiency():
    e = pd.read_csv(os.path.join('outputs', 'extra', 'efficiency', 'efficiency.csv')).set_index('pipeline')
    a = pd.read_csv(os.path.join(R2, 'dl_clean', 'pooled_dl.csv')).set_index('model'); b = pd.read_csv(os.path.join(R2, 'cleaned', 'pooled_hc.csv')).set_index('mode')
    L = [('HC + RF', b.loc['baseline'], 'Hand-crafted (29) + RF', (4, -9)), ('HC + depth mask + RF', b.loc['mask'], 'Hand-crafted + depth mask + RF', (-7, 5)), ('HC + depth mask + 3D + RF', b.loc['mask3d'], 'Hand-crafted + depth mask + 3D + RF', (-7, -8)),
         ('DINOv2 + SVM', b.loc['dinov2'], 'DINOv2 ViT-S/14 + SVM', (5, -7)), ('EfficientNet-B0', a.loc['efficientnet_b0_rgb_clean'], 'EfficientNet-B0', (4, 9)), ('EfficientNet-B0, early fusion', a.loc['efficientnet_b0_rgbd_clean'], 'EfficientNet-B0 RGB-D', (-7, 1)),
         ('ConvNeXt-Tiny', a.loc['convnext_tiny_rgb_clean'], 'ConvNeXt-Tiny', (5, 3)), ('YOLO26s-cls', a.loc['yolo26s-cls_clean'], 'YOLO26s-cls', (4, -8))]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.45))
    for n, r, k, o in L:
        g, q = GROUP[n], e.loc[k]; x = q.cpu_ms_median
        ax.errorbar(x, r.f1_pooled, yerr=[[r.f1_pooled - r.ci_lo], [r.ci_hi - r.f1_pooled]], xerr=[[x - q.cpu_ms_q1], [q.cpu_ms_q3 - x]], fmt='none', ecolor=COLORS[g], elinewidth=.6, alpha=.6)
        ax.plot(x, r.f1_pooled, marker=MARKERS[g], color=COLORS[g], ms=5, mec='white', mew=.6, zorder=3)
        ax.annotate(n, (x, r.f1_pooled), xytext=o, textcoords='offset points', fontsize=6.3, ha='left' if o[0] > 0 else 'right', va='center', bbox=LABEL_BOX, zorder=4)
    ax.set_xscale('log'); ax.set_xticks([30, 50, 100, 200, 500, 1000], ['30', '50', '100', '200', '500', '1000']); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set(xlabel='CPU latency per image (ms, log scale)', ylabel='Pooled weighted F1', xlim=(30, 1500), ylim=(.89, .98)); ax.grid(True, which='major'); ax.set_axisbelow(True)
    save(fig, 'figS2_efficiency')


def depth_model_size():
    """scores per depth model on the 932 cleaned images of the subset (computed by revision2_cleaned_robustness.py depthsize)"""
    d = pd.read_csv(os.path.join(R2, 'cleaned_extra', 'depthsize', 'per_fold.csv')); assert (d.groupby(['features', 'model']).size() == 25).all()
    t = d.groupby(['features', 'model']).f1_score.agg(['mean', 'std']).reset_index(); t['images'] = d.n_train.iloc[0] + d.n_test.iloc[0]
    t.round(6).to_csv(os.path.join(OUT, 'depth_model_size.csv'), index=False, lineterminator='\n'); print(t.round(3).to_string())


def single_splits():
    """how far one split can mislead: difference between two feature sets in every one of the 25 splits, in the five five-fold means and over all splits"""
    d = pd.read_csv(os.path.join(R2, 'cleaned', 'repeated_per_fold.csv')); d = d[d.model == 'Random Forest'].pivot_table(index=['fruit', 'repeat', 'fold'], columns='mode', values='f1_score'); rows = []
    for a, b in (('mask', 'baseline'), ('mask3d', 'mask')):
        x = 100 * (d[a] - d[b])
        for f in ['all'] + FRUITS:
            v = x[f]; m = v.groupby('repeat').mean(); assert len(v) == 25 and len(m) == 5
            rows.append(dict(contrast=f'{a} - {b}', fruit=f, single_min=v.min(), single_max=v.max(), single_positive=int((v > 0).sum()), fivefold_min=m.min(), fivefold_max=m.max(), mean_25=v.mean(), sd_single=v.std()))
    t = pd.DataFrame(rows); t.round(6).to_csv(os.path.join(OUT, 'single_splits.csv'), index=False, lineterminator='\n'); print(t.round(2).to_string())


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fig_calibration(*tables(predictions())); fig_efficiency(); depth_model_size(); single_splits()
