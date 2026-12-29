"""
Experiments for the second revision. They reuse the folds and the
caches of extra_experiments.py, so every result is paired with the published ablation.

  foldcomp    fold composition (images, ripe/unripe) for Hamming thresholds 4/6/8, per-fruit RF F1
              under each threshold, and a size-capped grouping (groups > CAP re-split at threshold 4)
  colourmask  the 29 features computed inside a colour-only Otsu mask (same clean-up and fallback rules)
  masksens    one-at-a-time sensitivity of the depth-mask parameters (eta, overlap ratio, area bounds)
  bgclean     background-only control with a dilated union of the depth and SAM masks, fallbacks excluded
  cleaned     main ablation on the cleaned data (label-conflict images removed): 4 feature sets x 5
              classifiers, 5 x 5 repeated RF / SVM, corrected tests and TOST equivalence (margin 1 point)
  rfprimary   per-fruit ablation with the random forest (no post-hoc classifier choice)
  highres     Depth Anything V2 Small at input 364 / 518 / 1022 on a stratified subset: fine-scale content

Usage: python revision2_experiments.py <experiment> [--jobs 7]
Results go to outputs/revision2/<experiment>/
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import cv2
from joblib import Parallel, delayed
from scipy import stats

import extra_experiments as ex
from extra_experiments import (load_folds, load_cached, read_image, read_depth, make_models, subset_rows,
                               cross_validate, summary_table, _fit_fold, grouped_folds, corrected_repeated_t,
                               _holm, hf_ratio, SUBSETS, FRUITS, N_FOLDS, COLOUR_TEXTURE)
from app import FruitRipenessDetection, BASE_FEATURE_NAMES, DEPTH_FEATURE_SIZE, group_near_duplicates
from depth_utils import DEFAULT_DATA_FOLDER, to_rgb, _otsu_separability, _clean_mask
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

OUT_ROOT = os.path.join('outputs', 'revision2')
CONFLICTS = os.path.join('outputs', 'extra', 'leakage', 'label_conflict_images.csv')
SAM_MASKS = os.path.join('outputs', 'dl', 'sam', 'sam_masks.npz')


def out_dir(name):
    d = os.path.join(OUT_ROOT, name)
    os.makedirs(d, exist_ok=True)
    return d


def conflict_keep(folds):
    bad = set(pd.read_csv(CONFLICTS)['path'])
    return ~folds['path'].isin(bad).values


def load_sam(folds):
    sam = np.load(SAM_MASKS, allow_pickle=False)
    assert (sam['paths'] == folds['path'].values).all()
    masks = np.unpackbits(sam['masks'], axis=-1)[..., :160].astype(bool)
    info = pd.read_csv(os.path.join(os.path.dirname(SAM_MASKS), 'sam_masks_info.csv'))
    return masks, info['fallback'].values.astype(bool)


# ---------------------------------------------------------------- generic masked features

class _GivenMask(FruitRipenessDetection):
    """'mask' features inside a mask supplied by the caller (160 x 160 bool)"""

    def __init__(self, *a, **kw):
        super().__init__(DEFAULT_DATA_FOLDER, 'mask')
        self.given = None

    def compute_mask(self, img, depth):
        img = cv2.resize(to_rgb(img), (DEPTH_FEATURE_SIZE, DEPTH_FEATURE_SIZE), interpolation=cv2.INTER_AREA)
        return img, depth, self.given


def depth_colour_mask(img_small, depth_small, eta=0.5, overlap=0.6, min_frac=0.05, max_frac=0.98):
    """depth_utils.fruit_mask with the overlap ratio exposed; returns (mask, fallback)"""
    h, w = img_small.shape[:2]
    full = np.ones((h, w), bool)
    gray = cv2.GaussianBlur(cv2.cvtColor(img_small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    _, cm = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cm = cm.astype(bool)
    if depth_small is None:
        mask = _clean_mask(cm)
    else:
        d8 = (cv2.GaussianBlur(depth_small.astype(np.float32), (5, 5), 0) * 255).astype(np.uint8)
        t, dm = cv2.threshold(d8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if _otsu_separability(d8, t) < eta:
            return full, True
        dm = dm.astype(bool)
        both = dm & cm
        mask = _clean_mask(both if both.sum() >= overlap * dm.sum() else dm)
    frac = mask.mean()
    if frac < min_frac or frac > max_frac:
        return full, True
    return mask, False


def _small(key, with_depth=True):
    img = to_rgb(read_image(key))
    small = cv2.resize(img, (DEPTH_FEATURE_SIZE, DEPTH_FEATURE_SIZE), interpolation=cv2.INTER_AREA)
    ds = None
    if with_depth:
        ds = cv2.resize(read_depth(key), (DEPTH_FEATURE_SIZE, DEPTH_FEATURE_SIZE), interpolation=cv2.INTER_AREA)
    return img, small, ds


def _feats_for_masks(img, masks):
    det = _GivenMask()
    out = []
    for m in masks:
        det.given = m
        out.append(det.extract_features(img, None))
    return out


# ---------------------------------------------------------------- foldcomp

def run_foldcomp(args):
    d = out_dir('foldcomp')
    folds = load_folds()
    X = load_cached('baseline', folds)
    y = folds['y'].values
    hashes = np.array([int(h, 16) for h in folds['dhash']], dtype=np.uint64)
    classes = (folds['label'] + '_' + folds['fruit']).values
    rf = make_models(['Random Forest'])['Random Forest']

    groupings = {}
    for t in (4, 6, 8):
        groupings[f't{t}'] = group_near_duplicates(hashes, classes, t)
    # size-capped: groups larger than CAP at t = 6 are re-split with the stricter threshold 4
    g6, g4 = groupings['t6'], groupings['t4']
    size6 = pd.Series(g6).value_counts()
    big = np.isin(g6, size6[size6 > args.cap].index)
    capped = g6.astype(np.int64).copy()
    capped[big] = g4[big].astype(np.int64) + 10_000_000
    groupings[f'capped{args.cap}'] = capped

    comp_rows, perf_rows, tasks = [], [], []
    for name, groups in groupings.items():
        for subset in SUBSETS:
            idx, _ = subset_rows(folds, subset)
            sgkf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=42)
            splits = list(sgkf.split(X[idx], y[idx], groups[idx]))
            gs = pd.Series(groups[idx]).value_counts()
            for k, (tr, te) in enumerate(splits):
                comp_rows.append({'grouping': name, 'subset': subset, 'fold': k, 'n_test': len(te),
                                  'ripe': int((y[idx][te] == 0).sum()), 'unripe': int((y[idx][te] == 1).sum()),
                                  'ripe_frac': float((y[idx][te] == 0).mean()),
                                  'largest_group': int(gs.max()), 'n_groups': len(gs)})
                tasks.append((name, subset, k, idx[tr], idx[te]))
        # random split reference per subset
    for subset in SUBSETS:
        idx, _ = subset_rows(folds, subset)
        for k, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(X[idx], y[idx])):
            tasks.append(('random', subset, k, idx[tr], idx[te]))
    out = Parallel(n_jobs=args.jobs, verbose=2)(delayed(_fit_fold)(X, y, tr, te, rf) for *_, tr, te in tasks)
    for (name, subset, k, tr, te), (res, _, _) in zip(tasks, out):
        perf_rows.append({'grouping': name, 'subset': subset, 'fold': k, 'n_test': len(te), **res})
    comp = pd.DataFrame(comp_rows)
    perf = pd.DataFrame(perf_rows)
    comp.to_csv(os.path.join(d, 'fold_composition.csv'), index=False)
    perf.to_csv(os.path.join(d, 'per_fold.csv'), index=False)
    s = perf.groupby(['grouping', 'subset'])['f1_score'].agg(['mean', 'std']).unstack('grouping')
    s.to_csv(os.path.join(d, 'f1_by_grouping.csv'))
    c = comp.groupby(['grouping', 'subset']).agg(n_min=('n_test', 'min'), n_max=('n_test', 'max'),
                                                  ripe_frac_min=('ripe_frac', 'min'), ripe_frac_max=('ripe_frac', 'max'),
                                                  largest_group=('largest_group', 'first'))
    c.to_csv(os.path.join(d, 'composition_summary.csv'))
    pd.set_option('display.width', 250)
    print(c.round(3).to_string())
    print(s.round(4).to_string())


# ---------------------------------------------------------------- colourmask

def _colourmask_feats(key):
    img, small, _ = _small(key, with_depth=False)
    m, fb = depth_colour_mask(small, None)
    return _feats_for_masks(img, [m])[0], fb


def run_colourmask(args):
    d = out_dir('colourmask')
    folds = load_folds()
    cache = os.path.join(d, 'colourmask_features.npz')
    if not os.path.isfile(cache):
        t0 = time.time()
        out = Parallel(n_jobs=args.jobs, verbose=2, batch_size=32)(delayed(_colourmask_feats)(k) for k in folds['path'])
        np.savez(cache, X=np.array([f for f, _ in out]), fallback=np.array([fb for _, fb in out]),
                 paths=np.array(list(folds['path']), 'U'))
        print(f"colour-mask features: {time.time() - t0:.0f} s")
    c = np.load(cache)
    print(pd.Series(c['fallback']).groupby(folds['fruit']).mean().rename('fallback').to_string())
    res, _ = cross_validate(c['X'], folds, models=make_models(['Random Forest']), jobs=args.jobs, tag='colour mask')
    res.insert(1, 'mode', 'colourmask')
    res.to_csv(os.path.join(d, 'per_fold.csv'), index=False)
    summary_table(res, ['fruit', 'mode', 'model']).to_csv(os.path.join(d, 'summary.csv'), index=False)


# ---------------------------------------------------------------- masksens

SETTINGS = {
    'default':        dict(eta=0.5, overlap=0.6, min_frac=0.05, max_frac=0.98),
    'eta=0.3':        dict(eta=0.3, overlap=0.6, min_frac=0.05, max_frac=0.98),
    'eta=0.4':        dict(eta=0.4, overlap=0.6, min_frac=0.05, max_frac=0.98),
    'eta=0.6':        dict(eta=0.6, overlap=0.6, min_frac=0.05, max_frac=0.98),
    'eta=0.7':        dict(eta=0.7, overlap=0.6, min_frac=0.05, max_frac=0.98),
    'overlap=0.4':    dict(eta=0.5, overlap=0.4, min_frac=0.05, max_frac=0.98),
    'overlap=0.5':    dict(eta=0.5, overlap=0.5, min_frac=0.05, max_frac=0.98),
    'overlap=0.7':    dict(eta=0.5, overlap=0.7, min_frac=0.05, max_frac=0.98),
    'overlap=0.8':    dict(eta=0.5, overlap=0.8, min_frac=0.05, max_frac=0.98),
    'area=[2,99]%':   dict(eta=0.5, overlap=0.6, min_frac=0.02, max_frac=0.99),
    'area=[10,95]%':  dict(eta=0.5, overlap=0.6, min_frac=0.10, max_frac=0.95),
}


def _masksens_feats(key, sam_mask, sam_fb):
    img, small, ds = _small(key)
    masks, info = [], []
    for name, p in SETTINGS.items():
        m, fb = depth_colour_mask(small, ds, **p)
        iou = np.nan if sam_fb else float((m & sam_mask).sum() / max((m | sam_mask).sum(), 1))
        masks.append(m)
        info.append((fb, float(m.mean()), iou))
    return np.array(_feats_for_masks(img, masks)), info


def run_masksens(args):
    d = out_dir('masksens')
    folds = load_folds()
    cache = os.path.join(d, 'masksens_features.npz')
    sam, sam_fb = load_sam(folds)
    if not os.path.isfile(cache):
        t0 = time.time()
        out = Parallel(n_jobs=args.jobs, verbose=2, batch_size=16)(
            delayed(_masksens_feats)(k, m, f) for k, m, f in zip(folds['path'], sam, sam_fb))
        X = np.stack([f for f, _ in out], axis=1)  # settings x images x 29
        info = np.array([i for _, i in out], dtype=float)  # images x settings x 3
        np.savez(cache, X=X, info=info, names=np.array(list(SETTINGS)))
        print(f"mask sensitivity features: {time.time() - t0:.0f} s")
    c = np.load(cache)
    X, info = c['X'], c['info']
    rf = make_models(['Random Forest'])
    y = folds['y'].values
    stat_rows, frames = [], []
    for s, name in enumerate(SETTINGS):
        for subset in SUBSETS:
            idx, _ = subset_rows(folds, subset)
            stat_rows.append({'setting': name, 'subset': subset, 'fallback': info[idx, s, 0].mean(),
                              'median_area': np.median(info[idx, s, 1][info[idx, s, 0] == 0]) if (info[idx, s, 0] == 0).any() else np.nan,
                              'median_iou_sam': np.nanmedian(info[idx, s, 2])})
        res, _ = cross_validate(X[s], folds, models=rf, jobs=args.jobs, tag=name)
        res.insert(1, 'setting', name)
        frames.append(res)
    stats_df = pd.DataFrame(stat_rows)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(d, 'per_fold.csv'), index=False)
    base = load_cached('baseline', folds)
    bres, _ = cross_validate(base, folds, models=rf, jobs=args.jobs, tag='baseline')
    f1 = df.groupby(['setting', 'fruit'])['f1_score'].mean().unstack('fruit')[SUBSETS]
    f1.loc['whole image (baseline)'] = bres.groupby('fruit')['f1_score'].mean()[SUBSETS]
    f1.to_csv(os.path.join(d, 'rf_f1.csv'))
    stats_df.to_csv(os.path.join(d, 'mask_stats.csv'), index=False)
    pd.set_option('display.width', 250)
    print(stats_df.pivot(index='setting', columns='subset', values='fallback').round(3).to_string())
    print(stats_df.pivot(index='setting', columns='subset', values='median_iou_sam').round(3).to_string())
    print(f1.round(4).to_string())


# ---------------------------------------------------------------- bgclean

def _bg_feats(key, sam_mask, sam_fb, radius):
    img, small, ds = _small(key)
    dm, dfb = depth_colour_mask(small, ds)
    fruit = dm.copy() if not dfb else np.zeros_like(dm)
    if not sam_fb:
        fruit |= sam_mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    fruit = cv2.dilate(fruit.astype(np.uint8), k).astype(bool)
    bg = ~fruit
    usable = (not dfb) and (not sam_fb) and bg.mean() >= 0.05
    if not usable:
        bg = np.ones_like(bg)
    return _feats_for_masks(img, [bg])[0], usable, float(bg.mean())


def run_bgclean(args):
    d = out_dir('bgclean')
    folds = load_folds()
    cache = os.path.join(d, 'bg_features.npz')
    sam, sam_fb = load_sam(folds)
    if not os.path.isfile(cache):
        t0 = time.time()
        out = Parallel(n_jobs=args.jobs, verbose=2, batch_size=32)(
            delayed(_bg_feats)(k, m, f, args.radius) for k, m, f in zip(folds['path'], sam, sam_fb))
        np.savez(cache, X=np.array([o[0] for o in out]), usable=np.array([o[1] for o in out]),
                 bg_frac=np.array([o[2] for o in out]))
        print(f"background features: {time.time() - t0:.0f} s")
    c = np.load(cache)
    cols = [BASE_FEATURE_NAMES.index(n) for n in COLOUR_TEXTURE]
    usable = c['usable'].astype(bool)
    clean = conflict_keep(folds)
    print(pd.DataFrame({'usable': usable, 'fruit': folds['fruit']}).groupby('fruit').mean().to_string())
    arms = {'whole image': load_cached('baseline', folds)[:, cols],
            'fruit only (depth mask)': load_cached('mask', folds)[:, cols],
            'background only (dilated depth+SAM complement)': c['X'][:, cols]}
    frames = []
    for data, keep in (('original', usable), ('cleaned', usable & clean)):
        for arm, X in arms.items():
            res, _ = cross_validate(X, folds, keep=keep, models=make_models(['Random Forest']), jobs=args.jobs,
                                    tag=f'{data} {arm}')
            res.insert(1, 'region', arm)
            res.insert(1, 'data', data)
            frames.append(res)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(d, 'per_fold.csv'), index=False)
    summ = summary_table(df, ['data', 'fruit', 'region', 'model'])
    summ.to_csv(os.path.join(d, 'summary.csv'), index=False)
    rf = summ[summ['model'] == 'Random Forest'].pivot_table(index=['data', 'fruit'], columns='region', values='f1_score_mean')
    rf.to_csv(os.path.join(d, 'rf_f1_by_region.csv'))
    n = pd.DataFrame({'fruit': folds['fruit'], 'u': usable, 'uc': usable & clean})
    print(n.groupby('fruit').sum().to_string(), n[['u', 'uc']].sum().to_string())
    pd.set_option('display.width', 250)
    print(rf.round(4).to_string())


# ---------------------------------------------------------------- cleaned primary + equivalence

def tost(d, n_train, n_test, margin):
    """Two one-sided corrected t-tests for |mean diff| < margin (same variance correction as the t-test)"""
    d = np.asarray(d)
    se = np.sqrt(d.var(ddof=1) * (1 / len(d) + n_test / n_train))
    df = len(d) - 1
    p_lo = stats.t.sf((d.mean() + margin) / se, df)
    p_hi = stats.t.cdf((d.mean() - margin) / se, df)
    half = stats.t.ppf(0.95, df) * se  # 90% CI <-> TOST at alpha 0.05
    return max(p_lo, p_hi), d.mean() - half, d.mean() + half


def run_cleaned(args):
    d = out_dir('cleaned')
    folds = load_folds()
    keep = conflict_keep(folds)
    arms = {'baseline': load_cached('baseline', folds), 'colourmask': None, 'mask': load_cached('mask', folds),
            'mask3d': load_cached('mask3d', folds)}
    cm = os.path.join(OUT_ROOT, 'colourmask', 'colourmask_features.npz')
    if os.path.isfile(cm):
        arms['colourmask'] = np.load(cm)['X']
    else:
        del arms['colourmask']
    sam_cache = os.path.join('outputs', 'extra', 'sammask', 'sam_features.npz')
    if os.path.isfile(sam_cache):
        arms['sammask'] = np.load(sam_cache)['X']

    # 1) single 5-fold, five classifiers, cleaned and original
    frames, oofs = [], []
    for data, k in (('cleaned', keep),):
        for arm, X in arms.items():
            mods = make_models(['Random Forest']) if arm == 'sammask' else None
            res, oof = cross_validate(X, folds, keep=k, models=mods, jobs=args.jobs, tag=f'{data} {arm}')
            res.insert(1, 'mode', arm)
            res.insert(1, 'data', data)
            frames.append(res)
            oof = oof[oof['fruit'] == 'all']
            oof.insert(1, 'mode', arm)
            oof.insert(1, 'data', data)
            oofs.append(oof)
    dino = os.path.join('outputs', 'extra', 'dinov2', 'dinov2_small_features.npz')
    if os.path.isfile(dino):
        Xd = np.load(dino)['X']
        res, oof = cross_validate(Xd, folds, keep=keep, models=make_models(['SVM']),
                                  jobs=args.jobs, tag='cleaned dinov2')
        res.insert(1, 'mode', 'dinov2')
        res.insert(1, 'data', 'cleaned')
        frames.append(res)
        oof = oof[oof['fruit'] == 'all']
        oof.insert(1, 'mode', 'dinov2')
        oof.insert(1, 'data', 'cleaned')
        oofs.append(oof)
    pd.concat(oofs, ignore_index=True).to_csv(os.path.join(d, 'oof_pooled.csv.gz'), index=False)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(d, 'per_fold.csv'), index=False)
    summ = summary_table(df, ['data', 'fruit', 'mode', 'model'])
    summ.to_csv(os.path.join(d, 'summary.csv'), index=False)

    # 2) 5 x 5 repeated grouped CV on the cleaned data, RF and SVM
    y = folds['y'].values
    models = make_models(['Random Forest'])
    seeds = [42, 1, 2, 3, 4]
    tasks = []
    for subset in SUBSETS:
        idx, _ = subset_rows(folds, subset)
        idx = idx[keep[idx]]
        for r, seed in enumerate(seeds):
            fold = grouped_folds(folds, idx, seed)
            for kk in range(N_FOLDS):
                for arm in arms:
                    for name in models:
                        if name == 'SVM' and subset != 'all':
                            continue  # SVM only on the pooled data (Table VIII); per fruit the RF is primary
                        tasks.append((subset, r, kk, arm, name, idx[fold != kk], idx[fold == kk]))
    pass
    out = Parallel(n_jobs=args.jobs, verbose=2)(
        delayed(_fit_fold)(arms[arm], y, tr, te, models[name]) for _, _, _, arm, name, tr, te in tasks)
    rep = pd.DataFrame([{'fruit': s, 'repeat': r, 'fold': kk, 'mode': arm, 'model': name,
                         'n_train': len(tr), 'n_test': len(te), **res}
                        for (s, r, kk, arm, name, tr, te), (res, _, _) in zip(tasks, out)])
    rep.to_csv(os.path.join(d, 'repeated_per_fold.csv'), index=False)
    pairs = [('mask', 'baseline'), ('colourmask', 'baseline'), ('mask', 'colourmask'), ('mask3d', 'mask'),
             ('mask3d', 'baseline'), ('sammask', 'baseline'), ('sammask', 'mask')]
    rows = []
    for subset in SUBSETS:
        for model in models:
            for a, b in pairs:
                if a == 'dinov2' and model != 'Random Forest':
                    continue
                A = rep[(rep['fruit'] == subset) & (rep['mode'] == a) & (rep['model'] == ('SVM' if a == 'dinov2' else model))]
                B = rep[(rep['fruit'] == subset) & (rep['mode'] == b) & (rep['model'] == model)]
                if A.empty or B.empty:
                    continue
                m = A.merge(B, on=['repeat', 'fold'], suffixes=('_a', '_b'))
                diff = m['f1_score_a'] - m['f1_score_b']
                nt, ne = m['n_train_a'].mean(), m['n_test_a'].mean()
                t, p = corrected_repeated_t(diff, nt, ne)
                p_eq, lo, hi = tost(diff, nt, ne, args.margin / 100)
                rows.append({'fruit': subset, 'model': model, 'a': a, 'b': b, 'f1_a': m['f1_score_a'].mean(),
                             'f1_b': m['f1_score_b'].mean(), 'diff_points': 100 * diff.mean(),
                             'ci90_lo_points': 100 * lo, 'ci90_hi_points': 100 * hi,
                             'splits_a_better': int((diff > 0).sum()), 'n_splits': len(diff),
                             'p_corrected': p, 'p_tost': p_eq})
    pw = pd.DataFrame(rows)
    pw['p_holm'] = np.nan
    pw['p_tost_holm'] = np.nan
    for _, g in pw.groupby(['fruit', 'model']):
        pw.loc[g.index, 'p_holm'] = _holm(g['p_corrected'].values)
        pw.loc[g.index, 'p_tost_holm'] = _holm(g['p_tost'].values)
    pw.to_csv(os.path.join(d, 'pairwise.csv'), index=False)
    rsum = rep.groupby(['fruit', 'mode', 'model'])['f1_score'].agg(['mean', 'std']).reset_index()
    rsum.to_csv(os.path.join(d, 'repeated_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(rsum[rsum['model'] == 'Random Forest'].pivot(index='fruit', columns='mode', values='mean').round(4).to_string())
    print(pw[pw['model'] == 'Random Forest'].round(4).to_string(index=False))


# ---------------------------------------------------------------- rfprimary

def run_rfprimary(args):
    d = out_dir('rfprimary')
    res = pd.read_csv(os.path.join('outputs', 'ablation_cv5_k100', 'ablation_results.csv'))
    rf = res[res['model'] == 'Random Forest']
    t = rf.groupby(['fruit', 'mode'])['f1_score'].agg(['mean', 'std']).reset_index()
    t.to_csv(os.path.join(d, 'rf_table.csv'), index=False)
    p = rf.pivot_table(index=['fruit', 'fold'], columns='mode', values='f1_score').reset_index()
    rows = []
    for fruit, g in p.groupby('fruit'):
        for a, b in (('mask', 'baseline'), ('mask3d', 'mask')):
            diff = g[a] - g[b]
            n = len(diff)
            n_test = 1 / N_FOLDS
            t_, pv = corrected_repeated_t(diff, 1 - n_test, n_test)
            rows.append({'fruit': fruit, 'contrast': f'{a}-{b}', 'diff_points': 100 * diff.mean(),
                         'folds_better': int((diff > 0).sum()), 'p_corrected': pv})
    pd.DataFrame(rows).to_csv(os.path.join(d, 'rf_paired.csv'), index=False)
    print(t.pivot(index='fruit', columns='mode', values='mean').round(4).to_string())
    print(t.pivot(index='fruit', columns='mode', values='std').round(4).to_string())
    print(pd.DataFrame(rows).round(4).to_string(index=False))


# ---------------------------------------------------------------- highres depth

def run_highres(args):
    from depth_utils import DepthEstimator
    import torch
    d = out_dir('highres')
    folds = load_folds()
    per = {'banana': 50, 'durian': 50, 'guava': 20, 'mango': 20, 'papaya': 20}
    sample = pd.concat([folds[folds['fruit'] == f].groupby('label').sample(n, random_state=42)
                        for f, n in per.items()])
    rows = []
    for size in args.sizes:
        try:
            est = DepthEstimator(input_size=size)
        except Exception as e:  # pragma: no cover
            print('load failed', size, e)
            continue
        t0 = time.time()
        for key in sample['path']:
            img = to_rgb(read_image(key))
            try:
                depth = est.predict(img)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                est.model.to('cpu'); est.device = 'cpu'
                depth = est.predict(img)
            h, w = depth.shape
            im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            small = cv2.resize(im, (DEPTH_FEATURE_SIZE, DEPTH_FEATURE_SIZE), interpolation=cv2.INTER_AREA)
            ds = cv2.resize(depth, (DEPTH_FEATURE_SIZE, DEPTH_FEATURE_SIZE), interpolation=cv2.INTER_AREA)
            # same (default-resolution) mask for every input size, so only the depth content changes
            ds_ref = cv2.resize(read_depth(key), (DEPTH_FEATURE_SIZE, DEPTH_FEATURE_SIZE), interpolation=cv2.INTER_AREA)
            m, fb = depth_colour_mask(small, ds_ref)
            mask = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            r = max(1, int(0.03 * min(h, w)))
            inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
            if inner.sum() < 200:
                inner = mask.astype(bool)
            gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
            row = {'path': key, 'size': size, 'fallback': fb}
            for sigma in (1.0, 2.0, 4.0):
                row[f'hf_gray_s{sigma:g}'] = hf_ratio(gray, inner, sigma)
                row[f'hf_depth_s{sigma:g}'] = hf_ratio(depth, inner, sigma)
            rows.append(row)
        print(f"size {size}: {time.time() - t0:.0f} s on {est.device}")
        del est
        torch.cuda.empty_cache()
    df = sample[['path', 'fruit', 'label', 'y']].merge(pd.DataFrame(rows), on='path')
    df.to_csv(os.path.join(d, 'per_image.csv'), index=False)
    s = df[~df['fallback']].dropna()
    out = []
    for size, g in s.groupby('size'):
        for fruit in ['all'] + FRUITS:
            h = g if fruit == 'all' else g[g['fruit'] == fruit]
            row = {'size': size, 'fruit': fruit, 'n': len(h)}
            for sigma in ('1', '2', '4'):
                row[f'depth_median_s{sigma}'] = h[f'hf_depth_s{sigma}'].median()
                row[f'gray_to_depth_s{sigma}'] = h[f'hf_gray_s{sigma}'].median() / h[f'hf_depth_s{sigma}'].median()
            auc = __import__('sklearn.metrics', fromlist=['roc_auc_score']).roc_auc_score(h['y'], h['hf_depth_s2'])
            row['auc_depth_s2'] = max(auc, 1 - auc)
            out.append(row)
    summ = pd.DataFrame(out)
    summ.to_csv(os.path.join(d, 'summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(summ.round(5).to_string(index=False))


def run_groupcontrast(args):
    """Feature-set contrasts (RF) under alternative groupings: t4, t6 (published), size-capped; cleaned data"""
    d = out_dir('groupcontrast')
    folds = load_folds()
    keep = conflict_keep(folds)
    y = folds['y'].values
    hashes = np.array([int(h, 16) for h in folds['dhash']], dtype=np.uint64)
    classes = (folds['label'] + '_' + folds['fruit']).values
    g = {f't{t}': group_near_duplicates(hashes, classes, t) for t in (4, 6)}
    size6 = pd.Series(g['t6']).value_counts()
    big = np.isin(g['t6'], size6[size6 > args.cap].index)
    cap = g['t6'].astype(np.int64).copy()
    cap[big] = g['t4'][big].astype(np.int64) + 10_000_000
    g[f'capped{args.cap}'] = cap
    arms = {m: load_cached(m, folds) for m in ('baseline', 'mask', 'mask3d')}
    cm = os.path.join(OUT_ROOT, 'colourmask', 'colourmask_features.npz')
    if os.path.isfile(cm):
        arms['colourmask'] = np.load(cm)['X']
    rf = make_models(['Random Forest'])['Random Forest']
    tasks = []
    for gname, groups in g.items():
        for subset in SUBSETS:
            idx, _ = subset_rows(folds, subset)
            idx = idx[keep[idx]]
            for k, (tr, te) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=42)
                                         .split(idx, y[idx], groups[idx])):
                for arm in arms:
                    tasks.append((gname, subset, k, arm, idx[tr], idx[te]))
    out = Parallel(n_jobs=args.jobs, verbose=2)(delayed(_fit_fold)(arms[a], y, tr, te, rf) for *_, a, tr, te in tasks)
    df = pd.DataFrame([{'grouping': gn, 'fruit': s, 'fold': k, 'mode': a, 'n_train': len(tr), 'n_test': len(te), **r}
                       for (gn, s, k, a, tr, te), (r, _, _) in zip(tasks, out)])
    df.to_csv(os.path.join(d, 'per_fold.csv'), index=False)
    rows = []
    for (gn, s), h in df.groupby(['grouping', 'fruit']):
        w = h.pivot(index='fold', columns='mode', values='f1_score')
        for a, b in (('mask', 'baseline'), ('colourmask', 'baseline'), ('mask', 'colourmask'), ('mask3d', 'mask')):
            if a in w and b in w:
                diff = w[a] - w[b]
                _, p = corrected_repeated_t(diff, h['n_train'].mean(), h['n_test'].mean())
                rows.append({'grouping': gn, 'fruit': s, 'contrast': f'{a}-{b}', 'diff_points': 100 * diff.mean(),
                             'folds_better': int((diff > 0).sum()), 'p_corrected': p})
        for a in w:
            rows.append({'grouping': gn, 'fruit': s, 'contrast': f'F1 {a}', 'diff_points': 100 * w[a].mean(),
                         'folds_better': np.nan, 'p_corrected': np.nan, 'sd_points': 100 * w[a].std(ddof=1)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(d, 'contrasts.csv'), index=False)
    pd.set_option('display.width', 250)
    print(res.pivot_table(index=['fruit', 'contrast'], columns='grouping', values='diff_points').round(2).to_string())


def run_leakclean(args):
    """Random vs grouped 5-fold (RF, baseline) per subset on the cleaned data, and ANOVA F of the 42 features"""
    from sklearn.feature_selection import f_classif
    from app import DEPTH_FEATURE_NAMES
    d = out_dir('leakclean')
    folds = load_folds()
    keep = conflict_keep(folds)
    X = load_cached('baseline', folds)
    y = folds['y'].values
    rf = make_models(['Random Forest'])['Random Forest']
    tasks = []
    for subset in SUBSETS:
        idx, fold = subset_rows(folds, subset)
        idx, fold = idx[keep[idx]], fold[keep[idx]]
        for k in range(N_FOLDS):
            tasks.append(('grouped', subset, k, idx[fold != k], idx[fold == k]))
        for k, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=42).split(idx, y[idx])):
            tasks.append(('random', subset, k, idx[tr], idx[te]))
    out = Parallel(n_jobs=args.jobs, verbose=2)(delayed(_fit_fold)(X, y, tr, te, rf) for *_, tr, te in tasks)
    df = pd.DataFrame([{'split': s, 'fruit': f, 'fold': k, **r} for (s, f, k, _, _), (r, _, _) in zip(tasks, out)])
    df.to_csv(os.path.join(d, 'per_fold.csv'), index=False)
    t = df.groupby(['fruit', 'split'])['f1_score'].agg(['mean', 'std']).unstack('split')
    t['inflation_pts'] = 100 * (t[('mean', 'random')] - t[('mean', 'grouped')])
    t.to_csv(os.path.join(d, 'random_vs_grouped.csv'))
    print(t.round(4).to_string())
    X42 = load_cached('mask3d', folds)[keep]
    names = list(BASE_FEATURE_NAMES) + list(DEPTH_FEATURE_NAMES)
    rows = []
    for subset in SUBSETS:
        sel = np.ones(keep.sum(), bool) if subset == 'all' else (folds['fruit'].values[keep] == subset)
        F, _ = f_classif(X42[sel], y[keep][sel])
        r = pd.Series(F, index=names).sort_values(ascending=False)
        for rank, (n, v) in enumerate(r.items(), 1):
            rows.append({'subset': subset, 'feature': n, 'F': v, 'rank': rank, 'is_3d': n in DEPTH_FEATURE_NAMES})
    an = pd.DataFrame(rows)
    an.to_csv(os.path.join(d, 'anova.csv'), index=False)
    print(an[an['subset'] == 'all'].head(5).to_string(index=False))
    print(an[an['is_3d']].groupby('subset').first().to_string())


def run_annotol(args):
    """Boundary tolerance of the manual-mask comparison: IoU ignoring a band of r pixels around the manual contour"""
    import json
    from mask_annotation import rasterise, read_rgb, MASK_SIZE
    from depth_utils import fruit_mask, load_depth, DEFAULT_DEPTH_FOLDER
    from scipy.stats import wilcoxon
    d = out_dir('annotol')
    folds = load_folds()
    index = {p: i for i, p in enumerate(folds['path'])}
    ann = json.load(open(os.path.join('outputs', 'annotation', 'annotations.json'), encoding='utf-8'))
    sam, _ = load_sam(folds)
    rows = []
    for key, polys in ann.items():
        if not polys or key.endswith('#skipped'):
            continue
        i = index[key]
        gt = rasterise(polys, MASK_SIZE)
        img = cv2.resize(read_rgb(key), (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA)
        dep = load_depth(os.path.join(DEFAULT_DEPTH_FOLDER, os.path.splitext(key)[0] + '.png'))
        dm = fruit_mask(img, cv2.resize(dep, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA))
        for r in (0, 2, 4, 8):
            if r:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
                band = cv2.dilate(gt.astype(np.uint8), k).astype(bool) & ~cv2.erode(gt.astype(np.uint8), k).astype(bool)
            else:
                band = np.zeros_like(gt)
            valid = ~band
            for name, m in (('depth', dm), ('sam', sam[i])):
                inter = (m & gt & valid).sum()
                union = ((m | gt) & valid).sum()
                rows.append({'path': key, 'fruit': folds['fruit'][i], 'r': r, 'mask': name,
                             'iou': inter / max(union, 1), 'precision': inter / max((m & valid).sum(), 1)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(d, 'per_image.csv'), index=False)
    out = []
    for (r, f), g in pd.concat([df.assign(fruit='all'), df]).groupby(['r', 'fruit']):
        w = g.pivot(index='path', columns='mask', values='iou')
        out.append({'r_px': r, 'fruit': f, 'n': len(w), 'iou_depth_median': w['depth'].median(),
                    'iou_sam_median': w['sam'].median(), 'p_wilcoxon': wilcoxon(w['depth'], w['sam']).pvalue})
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(d, 'summary.csv'), index=False)
    print(out.round(3).to_string(index=False))


def run_lofo(args):
    """Leave one fruit out on the cleaned data (hand-crafted arms + DINOv2), with the in-domain reference"""
    d = out_dir('lofo')
    folds = load_folds()
    keep = conflict_keep(folds)
    y, fruit, groups = folds['y'].values, folds['fruit'].values, folds['group'].values
    arms = {'HC': load_cached('baseline', folds), 'HC + depth mask': load_cached('mask', folds),
            'HC + depth mask + 3D': load_cached('mask3d', folds),
            'HC + SAM mask': np.load(os.path.join('outputs', 'extra', 'sammask', 'sam_features.npz'))['X'],
            'DINOv2': np.load(os.path.join('outputs', 'extra', 'dinov2', 'dinov2_small_features.npz'))['X']}
    cm = os.path.join(OUT_ROOT, 'colourmask', 'colourmask_features.npz')
    if os.path.isfile(cm):
        arms['HC + colour mask'] = np.load(cm)['X']
    models = make_models(['Random Forest', 'SVM'])
    combo = {a: ('SVM' if a == 'DINOv2' else 'Random Forest') for a in arms}
    pooled = folds['fold_all'].values
    tasks = []
    for f in FRUITS:
        for a in arms:
            tasks.append(('out-of-fruit', f, a, np.where((fruit != f) & keep)[0], np.where((fruit == f) & keep)[0]))
    for k in range(N_FOLDS):
        for a in arms:
            tasks.append(('in-domain', k, a, np.where((pooled != k) & keep)[0], np.where((pooled == k) & keep)[0]))
    out = Parallel(n_jobs=args.jobs, verbose=2)(
        delayed(_fit_fold)(arms[a], y, tr, te, models[combo[a]]) for _, _, a, tr, te in tasks)
    oof = pd.concat([pd.DataFrame({'setting': s, 'features': a, 'row': te, 'prob': prob})
                     for (s, _, a, _, te), (_, prob, _) in zip(tasks, out)], ignore_index=True)
    oof['y'], oof['fruit'], oof['group'] = y[oof['row']], fruit[oof['row']], groups[oof['row']]
    oof['pred'] = (oof['prob'] >= 0.5).astype(int)
    oof.to_csv(os.path.join(d, 'oof.csv.gz'), index=False)
    from sklearn.metrics import f1_score, roc_auc_score
    rows = []
    for (s, a, f), g in oof.groupby(['setting', 'features', 'fruit']):
        rows.append({'setting': s, 'features': a, 'fruit': f, 'n': len(g),
                     'f1': f1_score(g['y'], g['pred'], average='weighted'), 'auc': roc_auc_score(g['y'], g['prob']),
                     'pred_unripe': g['pred'].mean(), 'true_unripe': g['y'].mean()})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(d, 'lofo.csv'), index=False)
    # group bootstrap (within each held-out fruit) of mean out-of-fruit F1 differences vs HC
    rng = np.random.default_rng(42)
    o = oof[oof['setting'] == 'out-of-fruit']
    wide = o.pivot_table(index='row', columns='features', values='pred').join(
        o.drop_duplicates('row').set_index('row')[['y', 'fruit', 'group']])
    boots = []
    per_fruit = {f: g for f, g in wide.groupby('fruit')}
    for b in range(1000):
        res = {a: [] for a in arms}
        for f, g in per_fruit.items():
            ug = g['group'].unique()
            pick = rng.choice(ug, len(ug))
            gb = pd.concat([g[g['group'] == u] for u in pick]) if len(ug) < 400 else \
                g.set_index('group').loc[pick].reset_index()
            for a in arms:
                res[a].append(f1_score(gb['y'], gb[a], average='weighted'))
        boots.append({a: np.mean(v) for a, v in res.items()})
    boots = pd.DataFrame(boots)
    ci = []
    for a in arms:
        dlt = 100 * (boots[a] - boots['HC'])
        ci.append({'features': a, 'mean_f1': tab[(tab['setting'] == 'out-of-fruit') & (tab['features'] == a)]['f1'].mean(),
                   'diff_vs_HC_lo': np.percentile(dlt, 2.5), 'diff_vs_HC_hi': np.percentile(dlt, 97.5)})
    pd.DataFrame(ci).to_csv(os.path.join(d, 'bootstrap.csv'), index=False)
    pd.set_option('display.width', 250)
    print(tab.pivot_table(index='fruit', columns=['setting', 'features'], values='f1').round(3).T.to_string())
    print(pd.DataFrame(ci).round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('experiment')
    p.add_argument('--jobs', type=int, default=7)
    p.add_argument('--cap', type=int, default=500)
    p.add_argument('--radius', type=int, default=6)
    p.add_argument('--margin', type=float, default=1.0)
    p.add_argument('--sizes', type=int, nargs='+', default=[364, 518, 1022])
    a = p.parse_args()
    globals()[f'run_{a.experiment}'](a)


if __name__ == '__main__':
    main()
