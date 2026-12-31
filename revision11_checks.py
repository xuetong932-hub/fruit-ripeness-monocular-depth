"""Durian labels on identical images and folds (random forest).

revision10_checks.py source_labels compares two durian sets that differ in their images, labels and folds. Here only the labels differ:
the 3,584 durian images with exactly one label of their source (outputs/revision6/durian_source.csv) are used with the published labels and with
the labels of the source, alone and together with the 17,823 cleaned images of the other fruits. Images, groups, folds, model settings and seeds are the same
for both label sets. The five repeats of the grouped five-fold split are drawn twice, stratified by the labels of the source and by the published labels.

  python revision11_checks.py fit [durian] [all]      # 400 forests per scope -> same_images_per_fold_<scope>.csv
  python revision11_checks.py tables                  # same_images_{counts,scores,contrasts}.csv
Options: --jobs 6. Output: outputs/revision11/."""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from joblib import Parallel, delayed
from scipy import stats

import extra_experiments as ex
from revision9_checks import fit_predict
from revision10_checks import NAMES, arms, splits

OUT = os.path.join('outputs', 'revision11'); LABELS = ['published', 'source']; SCOPES = ['durian', 'all']
wf1 = lambda y, c: f1_score(y, c, average='weighted')
PAIRS = [('mask', 'baseline'), ('colourmask', 'baseline'), ('mask', 'colourmask'), ('mask3d', 'mask')]


def data(features=True):
    """folds.csv with both label sets; has: durian images with one source label; pair: images of a source file that carries both published labels"""
    if features:
        f, keep, X = arms()
    else:
        import revision2_experiments as r2
        f = ex.load_folds(); keep, X = r2.conflict_keep(f), None
    du = (f.fruit == 'durian').values; src = pd.read_csv(os.path.join('outputs', 'revision6', 'durian_source.csv')).set_index('path').reindex(f.path).reset_index()
    lab = src.original_label.map({'mature': 0, 'immature': 1}); has = lab.notna().values & du; y0 = f.y.values; y1 = y0.copy(); y1[has] = lab[has].astype(int)
    pair = has & src.duriandb_file.isin(set(src.duriandb_file[has & (y0 != y1)])).values
    return f, keep, X, du, has, {'published': y0, 'source': y1}, pair, src


def fit(scopes, jobs):
    f, keep, X, du, has, Y, pair, _ = data(); use = (~du & keep) | has; y0, y1 = Y['published'], Y['source']; rest, common = has & ~pair, has & keep
    g = f.copy(); g['y'] = y1; g['stratum'] = np.where(du, np.where(y1 == 0, 'durian_ripe', 'durian_unripe'), f.stratum); rf = ex.make_models(['Random Forest'])['Random Forest']
    for s in scopes:
        T = [(a, r, k, tr, te, m, n) for a, t in (('source', g), ('published', f)) for r, k, tr, te in splits(t, use, s) for m in NAMES for n in LABELS]
        assert all(not set(f.group.values[t[3]]) & set(f.group.values[t[4]]) for t in T[::8])
        R = Parallel(jobs, prefer='threads', verbose=1)(delayed(fit_predict)(X[m], Y[n], tr, te, rf) for _, r, k, tr, te, m, n in T); rows = []
        for (a, r, k, tr, te, m, n), c in zip(T, R):
            part = lambda u: wf1(Y[n][te][u[te]], c[u[te]])
            rows.append(dict(folds=a, scope=s, repeat=r, fold=k, mode=m, labels=n, n_train=len(tr), n_test=len(te), f1_score=wf1(Y[n][te], c), f1_other_labels=wf1(Y['source' if n == 'published' else 'published'][te], c),
                             f1_pairs=part(pair), f1_other_durian=part(rest), f1_durian_in_cleaned=part(common)))
        os.makedirs(OUT, exist_ok=True); pd.DataFrame(rows).round(6).to_csv(os.path.join(OUT, f'same_images_per_fold_{s}.csv'), index=False, lineterminator='\n'); print(s, len(rows), 'forests', flush=True)


def effect(x, ratio):
    """mean fold difference in points; corrected repeated cross-validation t-test, 95% and 90% CI, equivalence within +-1 point"""
    x = np.asarray(x); k = len(x); m = x.mean(); se = np.sqrt((1 / k + ratio) * x.var(ddof=1)); t = stats.t(k - 1); a, b = t.ppf(.975) * se, t.ppf(.95) * se
    return dict(points=m, ci95_lo=m - a, ci95_hi=m + a, ci90_lo=m - b, ci90_hi=m + b, positive=int((x > 0).sum()), p=2 * t.sf(abs(m) / se), p_tost=t.sf((1 - abs(m)) / se))


def save(d, name):
    d.round(6).to_csv(os.path.join(OUT, name), index=False, lineterminator='\n'); print(f'\n{name}\n' + d.round(4).to_string(index=False), flush=True)


def tables():
    f, keep, _, du, has, Y, pair, src = data(False); y0, y1 = Y['published'], Y['source']; ch = has & (y0 != y1); q = pd.DataFrame({'file': src.duriandb_file, 'g': f.group, 'y0': y0, 'y1': y1})[pair]; b = q.groupby('file')
    assert b.size().eq(2).all() and b.y0.nunique().eq(2).all() and b.y1.nunique().eq(1).all() and b.g.nunique().eq(1).all() and not (keep & pair).any()
    use = (~du & keep) | has; n = {'durian images with one source label': has.sum(), 'groups of these images': f.group[has].nunique(), 'images with a different label': ch.sum(), 'ripe to unripe': (ch & (y0 == 0)).sum(), 'unripe to ripe': (ch & (y0 == 1)).sum(),
        'source files with both published labels': len(b), 'images of these files': pair.sum(), 'groups of these files': q.g.nunique(), 'other durian images': (has & ~pair).sum(), 'durian images shared with the cleaned data': (has & keep).sum(), 'images of the other fruits': (~du & keep).sum(), 'all images of the pooled comparison': use.sum()}
    save(pd.DataFrame({'images': list(n), 'n': list(n.values())}), 'same_images_counts.csv')
    d = pd.concat([pd.read_csv(os.path.join(OUT, f'same_images_per_fold_{s}.csv')) for s in SCOPES]); assert len(d) == 800
    v = ['f1_score', 'f1_other_labels', 'f1_pairs', 'f1_other_durian', 'f1_durian_in_cleaned']; save(d.groupby(['folds', 'scope', 'labels', 'mode'], as_index=False)[v].mean(), 'same_images_scores.csv'); rows = []
    for (a, s), z in d.groupby(['folds', 'scope']):
        ratio = z.n_test.mean() / z.n_train.mean(); w = 100 * z.pivot(index=['repeat', 'fold'], columns=['labels', 'mode'], values='f1_score'); D = {n: {f'{i} - {j}': w[n, i] - w[n, j] for i, j in PAIRS} for n in LABELS}; new = []
        for n in LABELS:
            new += [dict(folds=a, scope=s, what=f'{n} labels', difference=k, **effect(x, ratio)) for k, x in D[n].items()]
        new += [dict(folds=a, scope=s, what='source minus published', difference=m, **effect(w['source', m] - w['published', m], ratio)) for m in NAMES] + [dict(folds=a, scope=s, what='source minus published', difference=k, **effect(D['source'][k] - D['published'][k], ratio)) for k in D['source']]
        new = pd.DataFrame(new); new['p_holm'] = new.groupby('what').p.transform(lambda p: ex._holm(p.values)); new['p_tost_holm'] = new.groupby('what').p_tost.transform(lambda p: ex._holm(p.values)); rows.append(new)
    save(pd.concat(rows), 'same_images_contrasts.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('what', nargs='+', choices=['fit', 'tables'] + SCOPES); p.add_argument('--jobs', type=int, default=6); a = p.parse_args(); os.makedirs(OUT, exist_ok=True)
    if 'fit' in a.what:
        fit([s for s in SCOPES if s in a.what] or SCOPES, a.jobs)
    if 'tables' in a.what:
        tables()
