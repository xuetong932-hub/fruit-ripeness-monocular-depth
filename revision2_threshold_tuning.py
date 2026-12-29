# -*- coding: utf-8 -*-
"""
Data-driven tuning of the three depth-mask thresholds (eta, overlap ratio, area bounds) without test-set leakage.

For every image the mask can only take three forms: the full frame (fallback), the cleaned depth-and-colour
intersection A, or the cleaned depth region B. The thresholds only decide which form is used:
    sep < eta                                  -> full frame
    |depth & colour| >= overlap * |depth|      -> A, else B
    area of the chosen mask outside bounds     -> full frame
so the 29 features are extracted once per form, and any threshold setting is a row-wise selection.

  python revision2_threshold_tuning.py feats     # ~25 min, all published images (cached)
  python revision2_threshold_tuning.py tune      # nested selection on the cleaned data

Nested protocol (per subset: pooled and each fruit, as in the ablation): for outer fold k, every grid setting
is scored by grouped CV over the other four folds (training data only); the setting with the highest mean
inner weighted F1 is refitted on the four folds and scored once on fold k. The default is kept on ties.
'Oracle' = the setting with the best mean outer F1, i.e., chosen on the test folds (shown only to measure the
optimism of test-set tuning). Output: outputs/revision2/thrtune/.
"""
import os
import sys
import time
import itertools
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

import revision2_experiments as r2
from extra_experiments import (load_folds, load_cached, make_models, subset_rows, SUBSETS, cross_validate,
                               N_FOLDS, _fit_fold)
from app import DEPTH_FEATURE_SIZE
from depth_utils import to_rgb, _otsu_separability, _clean_mask
import cv2

OUT = os.path.join('outputs', 'revision2', 'thrtune')
CACHE = os.path.join(OUT, 'thr_features.npz')
DEFAULT = (0.5, 0.6, 0.05, 0.98)
ETAS = [0.3, 0.4, 0.5, 0.6, 0.7]
OVERLAPS = [0.4, 0.5, 0.6, 0.7, 0.8]
AREAS = [(0.02, 0.99), (0.05, 0.98), (0.10, 0.95)]
GRID = [(e, o, a[0], a[1]) for e, o, a in itertools.product(ETAS, OVERLAPS, AREAS)]


def _forms(key):
    img, small, ds = r2._small(key)
    h, w = small.shape[:2]
    full = np.ones((h, w), bool)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    _, cm = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cm = cm.astype(bool)
    d8 = (cv2.GaussianBlur(ds.astype(np.float32), (5, 5), 0) * 255).astype(np.uint8)
    t, dm = cv2.threshold(d8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sep = float(_otsu_separability(d8, t))
    dm = dm.astype(bool)
    both = dm & cm
    A, B = _clean_mask(both), _clean_mask(dm)
    feats = np.array(r2._feats_for_masks(img, [full, A, B]))
    return feats, (sep, int(both.sum()), int(dm.sum()), float(A.mean()), float(B.mean()))


def run_feats(jobs=7):
    os.makedirs(OUT, exist_ok=True)
    folds = load_folds()
    t0 = time.time()
    out = Parallel(n_jobs=jobs, verbose=2, batch_size=16)(delayed(_forms)(k) for k in folds['path'])
    F = np.stack([f for f, _ in out], axis=0).transpose(1, 0, 2)  # 3 x N x 29
    info = np.array([i for _, i in out], dtype=float)
    np.savez(CACHE, F=F, sep=info[:, 0], both=info[:, 1], dm=info[:, 2], fracA=info[:, 3], fracB=info[:, 4])
    print(f'features for the three mask forms: {time.time() - t0:.0f} s')


def select(c, eta, overlap, lo, hi):
    """index of the mask form per image (0 full, 1 A, 2 B) under one setting, exactly as depth_colour_mask"""
    useA = c['both'] >= overlap * c['dm']
    frac = np.where(useA, c['fracA'], c['fracB'])
    form = np.where(useA, 1, 2)
    form[(frac < lo) | (frac > hi)] = 0
    form[c['sep'] < eta] = 0
    return form


def corrected(d, n_test, n_train):
    d = np.asarray(d, float)
    k = len(d)
    se = np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t), k - 1)
    h = stats.t.ppf(0.975, k - 1) * se
    return d.mean(), d.mean() - h, d.mean() + h, p


def run_tune(jobs=7):
    folds = load_folds()
    keep = r2.conflict_keep(folds)
    raw = np.load(CACHE)
    c = {k: raw[k] for k in ('sep', 'both', 'dm', 'fracA', 'fracB')}
    F = raw['F']
    y = folds['y'].values
    rf = make_models(['Random Forest'])['Random Forest']
    rows_n = np.arange(len(folds))

    # validation: the default selection reproduces the one-at-a-time sensitivity features
    ms = np.load(os.path.join('outputs', 'revision2', 'masksens', 'masksens_features.npz'))
    names = list(ms['names'])
    for nm, s in (('default', DEFAULT), ('eta=0.7', (0.7, 0.6, 0.05, 0.98)), ('area=[10,95]%', (0.5, 0.6, 0.10, 0.95)),
                  ('overlap=0.8', (0.5, 0.8, 0.05, 0.98))):
        X = F[select(c, *s), rows_n]
        ok = np.allclose(X, ms['X'][names.index(nm)], equal_nan=True)
        print(f'check {nm}: identical to masksens features = {ok}')
        assert ok

    forms = {s: select(c, *s) for s in GRID}
    tasks, meta = [], []
    for subset in SUBSETS:
        idx, fold = subset_rows(folds, subset)
        idx, fold = idx[keep[idx]], fold[keep[idx]]
        uniq = {}
        for s in GRID:
            key = forms[s][idx].tobytes()
            uniq.setdefault(key, []).append(s)
        reps = {tuple(v[0]) if DEFAULT not in v else DEFAULT: v for v in uniq.values()}
        for rep in reps:
            X = F[forms[rep], rows_n]
            for k in range(N_FOLDS):  # outer: train on the other folds, test on k
                tr, te = idx[fold != k], idx[fold == k]
                tasks.append(delayed(_fit_fold)(X, y, tr, te, rf))
                meta.append((subset, rep, 'outer', k, -1))
                for j in range(N_FOLDS):  # inner: within the four training folds of outer fold k
                    if j == k:
                        continue
                    tr2 = idx[(fold != k) & (fold != j)]
                    te2 = idx[fold == j]
                    tasks.append(delayed(_fit_fold)(X, y, tr2, te2, rf))
                    meta.append((subset, rep, 'inner', k, j))
        print(f'{subset}: {len(reps)} distinct settings of {len(GRID)}')
        meta_sets = reps
        pd.Series({str(r): ' | '.join(map(str, v)) for r, v in meta_sets.items()}).to_csv(
            os.path.join(OUT, f'equivalent_settings_{subset}.csv'))
    print(f'{len(tasks)} random-forest fits on {jobs} workers')
    t0 = time.time()
    res = Parallel(n_jobs=jobs, verbose=2, batch_size=8)(tasks)
    print(f'fits: {time.time() - t0:.0f} s')
    df = pd.DataFrame([{'subset': s, 'eta': r[0], 'overlap': r[1], 'min_area': r[2], 'max_area': r[3],
                        'level': lv, 'outer': k, 'inner': j, 'f1': out[0]['f1_score']}
                       for (s, r, lv, k, j), out in zip(meta, res)])
    df.to_csv(os.path.join(OUT, 'all_fits.csv'), index=False)
    summarise(df, folds, keep, forms)


def summarise(df, folds, keep, forms):
    sk = ['eta', 'overlap', 'min_area', 'max_area']
    is_def = lambda d: (d['eta'] == DEFAULT[0]) & (d['overlap'] == DEFAULT[1]) & (d['min_area'] == DEFAULT[2]) & (d['max_area'] == DEFAULT[3])
    base = load_cached('baseline', folds)
    rf = {'Random Forest': make_models(['Random Forest'])['Random Forest']}
    bres, _ = cross_validate(base, folds, keep=keep, models=rf, jobs=7, tag='baseline')
    nested_rows, summ = [], []
    for subset, g in df.groupby('subset', sort=False):
        idx, fold = subset_rows(folds, subset)
        idx, fold = idx[keep[idx]], fold[keep[idx]]
        outer = g[g.level == 'outer']
        inner = g[g.level == 'inner'].groupby(['outer'] + sk)['f1'].mean().reset_index()
        for k in range(N_FOLDS):
            ik = inner[inner.outer == k]
            best = ik['f1'].max()
            dflt = ik[is_def(ik)]
            choice = dflt.iloc[0] if len(dflt) and dflt['f1'].iloc[0] >= best - 1e-12 else ik.loc[ik['f1'].idxmax()]
            o = outer[(outer.outer == k)]
            f_sel = o[(o[sk] == choice[sk].values).all(axis=1)]['f1'].iloc[0]
            f_def = o[is_def(o)]['f1'].iloc[0]
            fb = (forms[tuple(choice[sk])][idx[fold == k]] == 0).mean()
            nested_rows.append({'subset': subset, 'fold': k, 'eta': choice['eta'], 'overlap': choice['overlap'],
                                'area': f"[{choice['min_area']:.0%}, {choice['max_area']:.0%}]",
                                'inner_f1_selected': choice['f1'], 'inner_f1_default': dflt['f1'].iloc[0],
                                'outer_f1_selected': f_sel, 'outer_f1_default': f_def, 'fallback_selected': fb,
                                'n_test': int((fold == k).sum()), 'n_train': int((fold != k).sum())})
        nr = pd.DataFrame([r for r in nested_rows if r['subset'] == subset])
        m, lo, hi, p = corrected(100 * (nr['outer_f1_selected'] - nr['outer_f1_default']),
                                 nr['n_test'].mean(), nr['n_train'].mean())
        om = outer.groupby(sk)['f1'].mean()
        orc = om.idxmax()
        whole = bres[bres.fruit == subset]['f1_score'].mean()
        summ.append({'subset': subset, 'whole_image': whole, 'default': nr['outer_f1_default'].mean(),
                     'nested': nr['outer_f1_selected'].mean(), 'diff_pts': m, 'ci_lo': lo, 'ci_hi': hi, 'p_corrected': p,
                     'folds_better': f"{int((nr['outer_f1_selected'] > nr['outer_f1_default'] + 1e-12).sum())}/"
                                     f"{int((nr['outer_f1_selected'] - nr['outer_f1_default']).abs().gt(1e-12).sum())}",
                     'oracle': om.max(), 'oracle_setting': f"eta {orc[0]}, overlap {orc[1]}, area [{orc[2]:.0%}, {orc[3]:.0%}]",
                     'grid_min': om.min(), 'n_distinct': len(om),
                     'default_rank': int((om > om[DEFAULT] + 1e-12).sum()) + 1})
    nested = pd.DataFrame(nested_rows)
    summary = pd.DataFrame(summ)
    nested.to_csv(os.path.join(OUT, 'nested_per_fold.csv'), index=False)
    summary.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(nested.round(4).to_string())
    print(summary.round(4).to_string())


if __name__ == '__main__':
    jobs = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 7
    if sys.argv[1] == 'feats':
        run_feats(jobs)
    else:
        run_tune(jobs)
