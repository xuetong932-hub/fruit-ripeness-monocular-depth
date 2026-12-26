"""Revision 2, additional checks from the revision plan (cleaned data unless stated):
 1) mf5     : random forest with max_features fixed to 5 for every arm (sqrt rule gives 5 for 29 and 6 for 42 features),
              5 x 5 repeated grouped CV, mask+3D vs mask, corrected t and TOST (+-1 point)
 2) valid   : fallback rate of the colour-only and depth-assisted masks per fruit, and the mask contrasts repeated on
              the images for which neither mask fell back (5 x 5 repeated grouped CV, RF)
 3) rescore : pooled RF (baseline features) trained on the published data, scored on all published images and on the
              cleaned images only, against the RF retrained on the cleaned data (same pooled folds)
 4) lofo    : mean out-of-fruit F1 with each fruit left out of the mean in turn
Writes outputs/revision2/plan_checks/*.csv."""
import os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import f1_score
import revision2_experiments as r2

D = r2.out_dir('plan_checks')
folds = r2.load_folds()
keep = r2.conflict_keep(folds)
y = folds['y'].values
fruit = folds['fruit'].values
RF = r2.make_models(['Random Forest'])['Random Forest']
SEEDS = [42, 1, 2, 3, 4]
which = sys.argv[1:] or ['mf5', 'valid', 'rescore', 'lofo']


def repeated(arms, rows_ok, models, subsets=r2.SUBSETS):
    tasks = []
    for subset in subsets:
        idx, _ = r2.subset_rows(folds, subset)
        idx = idx[rows_ok[idx]]
        for r, seed in enumerate(SEEDS):
            fold = r2.grouped_folds(folds, idx, seed)
            for k in range(r2.N_FOLDS):
                for arm in arms:
                    for mname in models:
                        tasks.append((subset, r, k, arm, mname, idx[fold != k], idx[fold == k]))
    out = Parallel(n_jobs=6, verbose=1)(delayed(r2._fit_fold)(arms[a], y, tr, te, models[m])
                                        for _, _, _, a, m, tr, te in tasks)
    return pd.DataFrame([{'fruit': s, 'repeat': r, 'fold': k, 'mode': a, 'model': m, 'n_train': len(tr),
                          'n_test': len(te), 'f1': res['f1_score']}
                         for (s, r, k, a, m, tr, te), (res, _, _) in zip(tasks, out)])


def contrasts(rep, pairs, models):
    rows = []
    for subset in rep['fruit'].unique():
        for m in models:
            for a, b in pairs:
                A = rep[(rep.fruit == subset) & (rep['mode'] == a) & (rep.model == m)]
                B = rep[(rep.fruit == subset) & (rep['mode'] == b) & (rep.model == m)]
                mm = A.merge(B, on=['repeat', 'fold'], suffixes=('_a', '_b'))
                diff = mm['f1_a'] - mm['f1_b']
                nt, ne = mm['n_train_a'].mean(), mm['n_test_a'].mean()
                t, p = r2.corrected_repeated_t(diff, nt, ne)
                p_eq, lo, hi = r2.tost(diff, nt, ne, 0.01)
                rows.append({'fruit': subset, 'model': m, 'a': a, 'b': b, 'f1_a': mm['f1_a'].mean(),
                             'f1_b': mm['f1_b'].mean(), 'diff_points': 100 * diff.mean(), 'ci90_lo': 100 * lo,
                             'ci90_hi': 100 * hi, 'a_better': int((diff > 0).sum()), 'n': len(diff),
                             'p_corrected': p, 'p_tost': p_eq})
    return pd.DataFrame(rows)


pd.set_option('display.width', 250)
if 'mf5' in which:
    arms = {'baseline': r2.load_cached('baseline', folds), 'mask': r2.load_cached('mask', folds),
            'mask3d': r2.load_cached('mask3d', folds)}
    models = {'RF sqrt': RF, 'RF mf5': clone(RF).set_params(max_features=5)}
    rep = repeated(arms, keep, models)
    rep.to_csv(os.path.join(D, 'mf5_repeated.csv'), index=False)
    c = contrasts(rep, [('mask3d', 'mask'), ('mask', 'baseline')], models)
    c.to_csv(os.path.join(D, 'mf5_contrasts.csv'), index=False)
    print(c.round(4).to_string(index=False))

if 'valid' in which:
    cm = np.load(os.path.join(r2.OUT_ROOT, 'colourmask', 'colourmask_features.npz'))
    ms = np.load(os.path.join(r2.OUT_ROOT, 'masksens', 'masksens_features.npz'))
    fb_c = cm['fallback'].astype(bool)
    fb_d = ms['info'][:, 0, 0].astype(bool)
    rate = pd.DataFrame({'fruit': fruit, 'colour_fallback': fb_c, 'depth_fallback': fb_d,
                         'either': fb_c | fb_d})[keep]
    tab = pd.concat([rate.groupby('fruit').mean(), rate.drop(columns='fruit').mean().to_frame('all').T])
    tab['n_valid_both'] = list(rate.groupby('fruit')['either'].apply(lambda s: int((~s).sum()))) + [int((~rate['either']).sum())]
    tab.to_csv(os.path.join(D, 'fallback_rates.csv'))
    print(tab.round(4))
    arms = {'baseline': r2.load_cached('baseline', folds), 'colourmask': cm['X'], 'mask': r2.load_cached('mask', folds)}
    rep = repeated(arms, keep & ~fb_c & ~fb_d, {'Random Forest': RF})
    rep.to_csv(os.path.join(D, 'valid_repeated.csv'), index=False)
    c = contrasts(rep, [('colourmask', 'baseline'), ('mask', 'baseline'), ('mask', 'colourmask')], ['Random Forest'])
    c.to_csv(os.path.join(D, 'valid_contrasts.csv'), index=False)
    print(c.round(4).to_string(index=False))

if 'rescore' in which:
    X = r2.load_cached('baseline', folds)
    k_all = folds['fold_all'].values
    out = Parallel(n_jobs=5)(delayed(r2._fit_fold)(X, y, np.where(k_all != k)[0], np.where(k_all == k)[0], RF)
                             for k in range(r2.N_FOLDS))
    prob = np.full(len(y), np.nan)
    for k, (_, p, _) in zip(range(r2.N_FOLDS), out):
        prob[k_all == k] = p
    pred = (prob >= 0.5).astype(int)
    hc = pd.read_csv(os.path.join(r2.OUT_ROOT, 'cleaned', 'oof_pooled.csv.gz'))
    hc = hc[(hc['data'] == 'cleaned') & (hc['mode'] == 'baseline') & (hc['model'] == 'Random Forest')]
    hc = hc.set_index('path').loc[folds['path'][keep]]
    rows = []
    for name, yy, pp, kk in [('published model, published test', y, pred, k_all),
                             ('published model, cleaned test (re-scored)', y[keep], pred[keep], k_all[keep]),
                             ('cleaned model, cleaned test (retrained)', y[keep], (hc['prob'].values >= 0.5).astype(int),
                              k_all[keep])]:
        fm = [f1_score(yy[kk == k], pp[kk == k], average='weighted') for k in range(r2.N_FOLDS)]
        row = {'setting': name, 'pooled_f1': f1_score(yy, pp, average='weighted'), 'fold_mean': np.mean(fm),
               'fold_sd': np.std(fm, ddof=1)}
        for f in r2.FRUITS:
            ff = fruit[keep] if len(yy) == keep.sum() else fruit
            row[f] = f1_score(yy[ff == f], pp[ff == f], average='weighted')
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(D, 'rescore_rf.csv'), index=False)
    print(t.round(4).to_string(index=False))

if 'lofo' in which:
    lt = pd.read_csv(os.path.join(r2.OUT_ROOT, 'lofo', 'lofo_dl.csv'))
    piv = lt.pivot_table(index='features', columns='fruit', values='f1')
    drop = pd.DataFrame({f'without {f}': piv.drop(columns=f).mean(axis=1) for f in piv.columns})
    drop.insert(0, 'all five', piv.mean(axis=1))
    drop.to_csv(os.path.join(D, 'lofo_drop_one.csv'))
    print(drop.round(3).to_string())
