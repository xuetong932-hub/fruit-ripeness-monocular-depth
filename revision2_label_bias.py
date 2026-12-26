# -*- coding: utf-8 -*-
"""
are the colour results an artefact of labels assigned by eye? Two checks on the cleaned
data (same grouped folds, random forest). Output: outputs/revision2/labelbias/.

  A  colour-free features: the 29 features split into achromatic ones (lightness/value mean and SD, 5 GLCM texture,
     6 shape = 15) and chromatic ones (RGB, hue, saturation, a*, b* mean and SD = 14), on the whole image and inside
     the SAM fruit mask. If the labels encoded hue only, the achromatic features should carry little of them.
  B  suspected label errors: images whose label is contradicted with probability >= 0.9 by all three RGB networks
     (ConvNeXt-Tiny, EfficientNet-B0, YOLO26s-cls; out-of-fold, cleaned data). Counted per fruit and class, and the
     feature-set contrasts of the main ablation repeated without them.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

import extra_experiments as ex
import revision2_experiments as r2
from app import BASE_FEATURE_NAMES

OUT = os.path.join('outputs', 'revision2', 'labelbias')
NAMES = list(BASE_FEATURE_NAMES)
ACHRO = ['v_mean', 'v_std', 'l_mean', 'l_std', 'contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation',
         'compactness', 'aspect_ratio', 'extent', 'solidity', 'area', 'perimeter']
CHROMA = [n for n in NAMES[:18] if n not in ACHRO]
NETS = {'ConvNeXt-Tiny': 'convnext_tiny_rgb_clean', 'EfficientNet-B0': 'efficientnet_b0_rgb_clean',
        'YOLO26s-cls': 'yolo26s-cls_clean'}


def corrected_t(d, n_test, n_train):
    d = np.asarray(d, float)
    se = np.sqrt((1 / len(d) + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else np.nan
    return 2 * stats.t.sf(abs(t), len(d) - 1)


def part_a(folds, keep, rf):
    X = {'whole image': ex.load_cached('baseline', folds),
         'SAM fruit mask': np.load(os.path.join('outputs', 'extra', 'sammask', 'sam_features.npz'))['X']}
    sets = {'all 29': NAMES, 'chromatic (14)': CHROMA, 'achromatic (15)': ACHRO,
            'texture + shape (11)': ACHRO[4:], 'a* mean only': ['a_mean']}
    rows = []
    for region, Xr in X.items():
        for sname, cols in sets.items():
            j = [NAMES.index(c) for c in cols]
            res, _ = ex.cross_validate(Xr[:, j], folds, keep=keep, models=rf, jobs=7, tag=f'{region} {sname}')
            for fruit, g in res.groupby('fruit'):
                rows.append({'region': region, 'features': sname, 'fruit': fruit, 'f1': g['f1_score'].mean(),
                             'f1_sd': g['f1_score'].std(), 'auc': g['auc_score'].mean()})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'colour_free.csv'), index=False)
    piv = df.pivot_table(index=['region', 'features'], columns='fruit', values='f1')[ex.SUBSETS]
    piv.to_csv(os.path.join(OUT, 'colour_free_f1.csv'))
    print(piv.round(3).to_string())


def part_b(folds, keep, rf):
    p = pd.DataFrame({'path': folds['path'][keep].values, 'fruit': folds['fruit'][keep].values,
                      'y': folds['y'][keep].values})
    for name, d in NETS.items():
        o = pd.read_csv(os.path.join('outputs', 'dl', d, 'oof_predictions.csv'))[['path', 'prob']]
        p = p.merge(o.rename(columns={'prob': name}), on='path', how='left')
    assert p[list(NETS)].notna().all().all()
    # probability of the class opposite to the label
    contra = np.stack([np.where(p['y'] == 1, 1 - p[n], p[n]) for n in NETS], axis=1)
    p['suspect'] = (contra >= 0.9).all(axis=1)
    p['any_wrong'] = (contra > 0.5).any(axis=1)
    p.to_csv(os.path.join(OUT, 'suspects.csv.gz'), index=False)
    cnt = p.groupby('fruit').agg(images=('y', 'size'), suspects=('suspect', 'sum'),
                                 labelled_ripe=('suspect', lambda s: int((s & (p.loc[s.index, 'y'] == 0)).sum())),
                                 labelled_unripe=('suspect', lambda s: int((s & (p.loc[s.index, 'y'] == 1)).sum())))
    cnt.loc['all'] = [len(p), int(p['suspect'].sum()), int((p['suspect'] & (p.y == 0)).sum()),
                      int((p['suspect'] & (p.y == 1)).sum())]
    cnt['rate_pct'] = 100 * cnt['suspects'] / cnt['images']
    cnt = cnt.loc[ex.SUBSETS]
    cnt.to_csv(os.path.join(OUT, 'suspect_counts.csv'))
    print(cnt.to_string())

    # main ablation contrasts with and without the suspected label errors (same folds, random forest)
    sus = set(p.loc[p['suspect'], 'path'])
    keep2 = keep & ~folds['path'].isin(sus).values
    arms = {'baseline': ex.load_cached('baseline', folds),
            'colourmask': np.load(os.path.join('outputs', 'revision2', 'colourmask', 'colourmask_features.npz'))['X'],
            'mask': ex.load_cached('mask', folds), 'mask3d': ex.load_cached('mask3d', folds)}
    per = []
    for tag, k in (('cleaned', keep), ('cleaned without suspects', keep2)):
        for arm, X in arms.items():
            res, _ = ex.cross_validate(X, folds, keep=k, models=rf, jobs=7, tag=f'{tag} {arm}')
            res['data'], res['arm'] = tag, arm
            per.append(res)
    per = pd.concat(per, ignore_index=True)
    per.to_csv(os.path.join(OUT, 'contrasts_per_fold.csv'), index=False)
    rows = []
    for tag, g in per.groupby('data'):
        for fruit, h in g.groupby('fruit'):
            w = h.pivot(index='fold', columns='arm', values='f1_score')
            n_te, n_tr = h['n_test'].mean(), h['n_train'].mean()
            row = {'data': tag, 'fruit': fruit, **{f'F1 {a}': w[a].mean() for a in arms}}
            for a, b in (('mask', 'baseline'), ('colourmask', 'baseline'), ('mask', 'colourmask'), ('mask3d', 'mask')):
                dlt = 100 * (w[a] - w[b])
                row[f'{a}-{b}'] = dlt.mean()
                row[f'p {a}-{b}'] = corrected_t(dlt, n_te, n_tr)
            rows.append(row)
    c = pd.DataFrame(rows)
    c['fruit'] = pd.Categorical(c['fruit'], ex.SUBSETS)
    c = c.sort_values(['fruit', 'data'])
    c.to_csv(os.path.join(OUT, 'contrasts_with_without_suspects.csv'), index=False)
    pd.set_option('display.width', 250)
    print(c.round(3).to_string(index=False))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    folds = ex.load_folds()
    keep = r2.conflict_keep(folds)
    rf = ex.make_models(['Random Forest'])
    part_a(folds, keep, rf)
    part_b(folds, keep, rf)
