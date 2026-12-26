# -*- coding: utf-8 -*-
"""
Robustness analyses that were still on the published data, repeated on the cleaned data (20,862 images) by
running the original functions on the cleaned rows only. Output: outputs/revision2/cleaned_extra/<part>.

  python revision2_cleaned_robustness.py sweep      # leakage vs grouping threshold (0-12 bits) + capped grouping
  python revision2_cleaned_robustness.py masksens   # one-at-a-time mask-threshold sensitivity
  python revision2_cleaned_robustness.py kde        # single-feature AUC / overlap (a* mean vs best 3D feature)
  python revision2_cleaned_robustness.py depthsize  # Small / Base / Large depth models, subset without conflicts
  python revision2_cleaned_robustness.py tuned      # nested RF / SVM tuning (about 3 h)
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

import extra_experiments as ex
import revision2_experiments as r2

OUT = os.path.join('outputs', 'revision2', 'cleaned_extra')
_full_folds = ex.load_folds


def cleaned_folds():
    f = _full_folds()
    return f[r2.conflict_keep(f)].reset_index(drop=True)


def patch():
    os.makedirs(OUT, exist_ok=True)
    ex.load_folds = cleaned_folds
    ex.OUT_ROOT = OUT
    r2.load_folds = cleaned_folds
    r2.OUT_ROOT = OUT


def args_ns(**kw):
    a = dict(jobs=7, thresholds=[0, 2, 4, 6, 8, 10, 12], repeats=5, cap=500, per_class_depth=100)
    a.update(kw)
    return argparse.Namespace(**a)


def run_sweep():
    patch()
    ex.run_threshold(args_ns())          # pooled, 0-12 bits, fresh grouped splits on the cleaned rows
    r2.run_foldcomp(args_ns())           # per subset: 4, 6, 8 bits, capped, random; fold composition


def run_masksens():
    full = _full_folds()
    keep = r2.conflict_keep(full)
    c = np.load(os.path.join('outputs', 'revision2', 'masksens', 'masksens_features.npz'))
    X, info, names = c['X'], c['info'], list(c['names'])
    rf = ex.make_models(['Random Forest'])
    d = os.path.join(OUT, 'masksens')
    os.makedirs(d, exist_ok=True)
    stats_rows, frames = [], []
    for s, name in enumerate(names):
        for subset in ex.SUBSETS:
            idx, _ = ex.subset_rows(full, subset)
            idx = idx[keep[idx]]
            fb = info[idx, s, 0]
            stats_rows.append({'setting': name, 'subset': subset, 'fallback': fb.mean(),
                               'median_iou_sam': np.nanmedian(info[idx, s, 2])})
        res, _ = ex.cross_validate(X[s], full, keep=keep, models=rf, jobs=7, tag=name)
        res.insert(1, 'setting', name)
        frames.append(res)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(d, 'per_fold.csv'), index=False)
    bres, _ = ex.cross_validate(ex.load_cached('baseline', full), full, keep=keep, models=rf, jobs=7, tag='baseline')
    f1 = df.groupby(['setting', 'fruit'])['f1_score'].mean().unstack('fruit')[ex.SUBSETS].loc[names]
    f1.loc['whole image (baseline)'] = bres.groupby('fruit')['f1_score'].mean()[ex.SUBSETS]
    f1.to_csv(os.path.join(d, 'rf_f1.csv'))
    st = pd.DataFrame(stats_rows)
    st.to_csv(os.path.join(d, 'mask_stats.csv'), index=False)
    pd.set_option('display.width', 250)
    print(st.pivot(index='setting', columns='subset', values='fallback').loc[names].round(3).to_string())
    print(st.pivot(index='setting', columns='subset', values='median_iou_sam').loc[names].round(3).to_string())
    print(f1.round(4).to_string())


def run_kde():
    patch()
    ex.run_kde(args_ns())


def run_depthsize():
    full = _full_folds()
    rows = ex.depth_subset(full, 100)
    sub = full.iloc[rows].reset_index(drop=True)
    keep = r2.conflict_keep(sub)
    meas = {}
    for name in ex.DEPTH_MODELS:
        m = np.load(os.path.join('outputs', 'extra', 'depthsize', f'measures_{name}.npz'), allow_pickle=True)
        assert (m['paths'] == sub['path'].values).all()
        meas[name] = {k: m[k][keep] for k in ('X_mask', 'X_mask3d')}
    base = ex.load_cached('baseline', full)[rows][keep]
    sub = sub[keep].reset_index(drop=True)
    print(f'depth-size subset: {len(keep)} images, {int((~keep).sum())} label-conflict images removed')
    y = sub['y'].values
    arms = {'HC': base}
    for name, m in meas.items():
        arms[f'mask ({name})'], arms[f'mask+3D ({name})'] = m['X_mask'], m['X_mask3d']
    models = ex.make_models(['Random Forest', 'SVM'])
    idx = np.arange(len(sub))
    tasks = []
    for r, seed in enumerate([42, 1, 2, 3, 4]):
        fold = ex.grouped_folds(sub, idx, seed)
        for k in range(ex.N_FOLDS):
            for a in arms:
                for mn in models:
                    tasks.append((r, k, a, mn, idx[fold != k], idx[fold == k]))
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=3, verbose=0)(delayed(ex._fit_fold)(arms[a], y, tr, te, models[mn])
                                        for _, _, a, mn, tr, te in tasks)
    df = pd.DataFrame([{'repeat': r, 'fold': k, 'features': a, 'model': mn, 'n_train': len(tr), 'n_test': len(te), **res}
                       for (r, k, a, mn, tr, te), (res, _, _) in zip(tasks, out)])
    d = os.path.join(OUT, 'depthsize')
    os.makedirs(d, exist_ok=True)
    df.to_csv(os.path.join(d, 'per_fold.csv'), index=False)
    rows_c = []
    for mn in models:
        for name in ex.DEPTH_MODELS:
            for a, b in ((f'mask+3D ({name})', f'mask ({name})'), (f'mask ({name})', 'HC'), (f'mask+3D ({name})', 'HC')):
                A = df[(df['features'] == a) & (df['model'] == mn)].sort_values(['repeat', 'fold'])
                B = df[(df['features'] == b) & (df['model'] == mn)].sort_values(['repeat', 'fold'])
                diff = A['f1_score'].values - B['f1_score'].values
                _, p = ex.corrected_repeated_t(diff, A['n_train'].mean(), A['n_test'].mean())
                rows_c.append({'model': mn, 'depth_model': name, 'a': a, 'b': b, 'diff_points': 100 * diff.mean(),
                               'splits_a_better': int((diff > 0).sum()), 'p_corrected': p})
    c = pd.DataFrame(rows_c)
    c.to_csv(os.path.join(d, 'contrasts.csv'), index=False)
    print(df.groupby(['features', 'model'])['f1_score'].mean().round(4).to_string())
    print(c.round(4).to_string(index=False))


def run_tuned():
    patch()
    # defaults on the cleaned data, in the layout run_tuned expects (handcrafted/per_fold.csv)
    pf = pd.read_csv(os.path.join('outputs', 'revision2', 'cleaned', 'per_fold.csv'))
    pf = pf[pf['data'] == 'cleaned'].drop(columns='data')
    os.makedirs(os.path.join(OUT, 'handcrafted'), exist_ok=True)
    pf.to_csv(os.path.join(OUT, 'handcrafted', 'per_fold.csv'), index=False)
    ex.run_tuned(args_ns(jobs=7))


if __name__ == '__main__':
    {'sweep': run_sweep, 'masksens': run_masksens, 'kde': run_kde, 'depthsize': run_depthsize,
     'tuned': run_tuned}[sys.argv[1]]()
