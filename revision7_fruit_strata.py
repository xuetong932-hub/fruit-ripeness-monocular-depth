"""Pooled comparison with folds stratified by fruit AND class (follow-up check, December 2026).
The main pooled folds are stratified by class only, so within one fold the images of a single fruit can be almost all ripe
or all unripe although the fold as a whole is balanced. Here StratifiedGroupKFold uses the ten fruit x class strata; the
near-duplicate groups (6 bits), the cleaned data, the features, the random forest and the statistics are unchanged.
Fixed before any score was seen: five feature sets, seeds 42 and 1-4, the contrasts and tests of Table VIII.
Usage: python revision7_fruit_strata.py      Output: outputs/revision7/"""
import os, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import revision2_experiments as r2
from extra_experiments import load_folds, load_cached, make_models, _fit_fold, corrected_repeated_t, _holm, grouped_folds

OUT = os.path.join('outputs', 'revision7'); os.makedirs(OUT, exist_ok=True)
SEEDS = (42, 1, 2, 3, 4)


def main():
    folds = load_folds(); keep = r2.conflict_keep(folds); idx = np.flatnonzero(keep); y = folds['y'].values
    grp = folds['group'].values; strat = (folds['fruit'] + '_' + folds['label']).values
    arms = {m: load_cached(m, folds) for m in ('baseline', 'mask', 'mask3d')}
    arms['colourmask'] = np.load('outputs/revision2/colourmask/colourmask_features.npz')['X']
    arms['sammask'] = np.load('outputs/extra/sammask/sam_features.npz')['X']
    rf = make_models(['Random Forest'])['Random Forest']
    tasks, comp = [], []
    for s in SEEDS:
        for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(idx, strat[idx], grp[idx])):
            assert not set(grp[idx[tr]]) & set(grp[idx[te]])
            for (f, l), n in folds.iloc[idx[te]].groupby(['fruit', 'label']).size().items(): comp.append((s, k, f, l, n))
            tasks += [('fruit_class', s, k, a, idx[tr], idx[te]) for a in arms]
    f0 = grouped_folds(folds, idx, 42)     # reproduces the class-only folds of Table VIII, seed 42
    tasks += [('class_only', 42, k, 'baseline', idx[f0 != k], idx[f0 == k]) for k in range(5)]
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(idx, strat[idx])):
        tasks.append(('random_fruit_class', 42, k, 'baseline', idx[tr], idx[te]))
    pd.DataFrame(comp, columns=['seed', 'fold', 'fruit', 'label', 'n']).to_csv(os.path.join(OUT, 'fold_composition.csv'), index=False)
    t0 = time.time()
    out = Parallel(n_jobs=6, prefer='threads', verbose=1)(delayed(_fit_fold)(arms[a], y, tr, te, rf) for *_, a, tr, te in tasks)
    d = pd.DataFrame([{'split': g, 'seed': s, 'fold': k, 'mode': a, 'n_train': len(tr), 'n_test': len(te), **r}
                      for (g, s, k, a, tr, te), (r, *_) in zip(tasks, out)])
    d.to_csv(os.path.join(OUT, 'per_fold.csv'), index=False); print('fits', len(tasks), round(time.time() - t0), 's')
    print(d.groupby(['split', 'mode'])['f1_score'].agg(['mean', 'std', 'count']).round(4))
    print(d[d['seed'] == 42].groupby(['split', 'mode'])['f1_score'].agg(['mean', 'std']).round(4))
    w = d[d['split'] == 'fruit_class']; rows = []
    for a, b in (('mask', 'baseline'), ('colourmask', 'baseline'), ('mask', 'colourmask'), ('mask3d', 'mask'), ('mask3d', 'baseline'), ('sammask', 'baseline'), ('sammask', 'mask')):
        m = w[w['mode'] == a].merge(w[w['mode'] == b], on=['seed', 'fold']); x = m['f1_score_x'] - m['f1_score_y']
        nt, ne = m['n_train_x'].mean(), m['n_test_x'].mean(); _, p = corrected_repeated_t(x, nt, ne); q, lo, hi = r2.tost(x, nt, ne, .01)
        rows.append({'a': a, 'b': b, 'diff': 100 * x.mean(), 'lo90': 100 * lo, 'hi90': 100 * hi, 'better': int((x > 0).sum()), 'p': p, 'p_tost': q})
    c = pd.DataFrame(rows); c['p_holm'] = _holm(c['p'].values); c['p_tost_holm'] = _holm(c['p_tost'].values)
    c.to_csv(os.path.join(OUT, 'contrasts.csv'), index=False); print(c.round(4).to_string(index=False))
    q = pd.read_csv(os.path.join(OUT, 'fold_composition.csv')).pivot_table(index=['seed', 'fold'], columns=['fruit', 'label'], values='n', fill_value=0)
    print(q.loc[42].to_string()); print({f: tuple((q[f].iloc[:, 0] / q[f].sum(axis=1)).agg(['min', 'max']).round(3)) for f in q.columns.levels[0]})


if __name__ == '__main__':
    main()
