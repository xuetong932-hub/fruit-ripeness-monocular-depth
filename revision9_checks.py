"""
Checks of the split that go beyond the groups of revision8_groups.py

pair        One photograph (127 x 140 pixels, it shows mangoes) is filed as ripe mango/149.jpg and as ripe papaya/442.jpg,
            in two folds, because groups are formed within one fruit. Random forests are trained again without both files,
            and the stored network predictions are scored without them; pair_control leaves out two random images
            instead (ten draws).                                                 -> outputs/revision9/pair_*.csv
crossfruit  Are there more photographs under two fruits? Every cleaned image is compared with its three most similar images
            of other fruits (DINOv2 features); pairs with a similarity above 0.80 are matched by SIFT.  -> crossfruit.csv
groups      Removal of whole related groups (revision8_residual.py) per test fold: what is removed, and a second control
            that removes random whole groups of the same fruit with about as many images.  -> groups_*.csv
largest     The test fold that contains the largest group: which test images lose when related groups are removed?  -> groups_largest.csv
background  The same group by background: many of its ripe mangoes lie on a green table.  -> groups_background.csv

  python revision9_checks.py pair pair_control crossfruit groups largest background [--jobs 6]
"""
import argparse
import glob
import os

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

import extra_experiments as ex
import revision2_experiments as r2
import revision8_residual as r8

OUT = os.path.join('outputs', 'revision9')
PAIR = ['ripe mango/149.jpg', 'ripe papaya/442.jpg']
MODES = ['baseline', 'colourmask', 'mask', 'mask3d']
CONTRASTS = [('mask', 'baseline'), ('mask', 'colourmask'), ('mask3d', 'mask')]
wf1 = lambda y, q: ex.f1_score(y, np.asarray(q).astype(int), average='weighted')


def fit_predict(X, y, train, test, model):
    """predicted classes as in the main analysis (predict(); a random forest with 50 of 100 votes says ripe)"""
    s = StandardScaler().fit(X[train]); return clone(model).fit(s.transform(X[train]), y[train]).predict(s.transform(X[test])).astype(np.int8)


def load(dinov2=False):
    f = ex.load_folds()
    X = {m: ex.load_cached(m, f) for m in ('baseline', 'mask', 'mask3d')}
    X['colourmask'] = np.load(os.path.join('outputs', 'revision2', 'colourmask', 'colourmask_features.npz'))['X']
    if dinov2:
        X['dinov2'] = np.load(os.path.join('outputs', 'extra', 'dinov2', 'dinov2_small_features.npz'))['X']
    return f, r2.conflict_keep(f), X


def save(d, name):
    os.makedirs(OUT, exist_ok=True)
    d.round(6).to_csv(os.path.join(OUT, name), index=False, lineterminator='\n')
    print(f'\n{name}\n' + d.round(4).to_string(index=False), flush=True)


def corrected(x, ratio):
    """mean, 90% CI and p of fold differences (points); corrected resampled t-test, variance factor 1/k + n_test/n_train"""
    x = 100 * np.asarray(x); k = len(x); se = np.sqrt((1 / k + ratio) * x.var(ddof=1)); t = stats.t(k - 1)
    return dict(points=x.mean(), ci90_lo=x.mean() - t.ppf(.95) * se, ci90_hi=x.mean() + t.ppf(.95) * se, p=2 * t.sf(abs(x.mean()) / se))


def pair(jobs):
    f, keep, X = load(True)
    y, fold, out = f.y.values, f.fold_all.values, ~f.path.isin(PAIR).values
    M = ex.make_models(['Random Forest', 'SVM'])
    tasks = [(m, k, s) for m in X for k in range(5) for s in ('all images', 'without the pair')]
    # training on all cleaned images or without both files; always scored without both files as well
    fit = lambda m, k, s: fit_predict(X[m], y, np.flatnonzero(keep & (fold != k) & (out | (s == 'all images'))), np.flatnonzero(keep & (fold == k)), M['SVM' if m == 'dinov2' else 'Random Forest'])
    P = dict(zip(tasks, Parallel(jobs, prefer='threads')(delayed(fit)(*t) for t in tasks)))
    rows = []
    for m in X:
        r = {'features': m}
        for s, u in (('all images', keep), ('without the pair', keep & out)):
            sc = []
            for k in range(5):
                te = np.flatnonzero(keep & (fold == k)); q = u[te]
                sc.append(wf1(y[te][q], P[m, k, s][q]))
            r['f1 ' + s] = np.mean(sc)
        r['change_points'] = 100 * (r['f1 without the pair'] - r['f1 all images'])
        rows.append(r)
    save(pd.DataFrame(rows), 'pair_random_forest.csv')
    # held-out fruit: the mango file is in the training data when papaya is held out, and the reverse
    fr, rf, rows = f.fruit.values, M['Random Forest'], []
    T = [(m, h, s) for m in MODES for h in ('mango', 'papaya') for s in ('all images', 'without the pair')]
    fit = lambda m, h, s: fit_predict(X[m], y, np.flatnonzero(keep & (fr != h) & (out | (s == 'all images'))), np.flatnonzero(keep & (fr == h)), rf)
    P = dict(zip(T, Parallel(jobs, prefer='threads')(delayed(fit)(*t) for t in T)))
    for m in MODES:
        for h in ('mango', 'papaya'):
            te = np.flatnonzero(keep & (fr == h)); a, b = wf1(y[te], P[m, h, 'all images']), wf1(y[te][out[te]], P[m, h, 'without the pair'][out[te]])
            rows.append({'features': m, 'held_out': h, 'f1 all images': a, 'f1 without the pair': b, 'change_points': 100 * (b - a)})
    save(pd.DataFrame(rows), 'pair_held_out_random_forest.csv')
    rows, clean = [], set(f.path[keep])
    for p in sorted(glob.glob(os.path.join('outputs', 'dl', '*_clean*', 'oof_predictions.csv'))):
        d = pd.read_csv(p); d = d[d.path.isin(clean)]; q = d[~d.path.isin(PAIR)]; e = d[d.path.isin(PAIR)]
        rows.append({'run': os.path.basename(os.path.dirname(p)), 'n': len(d), 'pair_correct': int(((e.prob >= .5) == (e.y == 1)).sum()), 'f1': wf1(d.y, d.prob >= .5), 'f1_without_pair': wf1(q.y, q.prob >= .5), 'change_points': 100 * (wf1(q.y, q.prob >= .5) - wf1(d.y, d.prob >= .5))})
    save(pd.DataFrame(rows), 'pair_networks.csv')


def pair_control(jobs, draws=10):
    """the same comparison with one random ripe mango and one random ripe papaya from the same two folds: how far a random forest moves when any two images are missing"""
    f, keep, X = load(); y, fold, fr = f.y.values, f.fold_all.values, f.fruit.values
    a = pd.read_csv(os.path.join(OUT, 'pair_random_forest.csv')).set_index('features')['f1 all images']; b = pd.read_csv(os.path.join(OUT, 'pair_held_out_random_forest.csv')).set_index(['features', 'held_out'])['f1 all images']
    rf, own = ex.make_models(['Random Forest'])['Random Forest'], f.path.isin(PAIR).values; ripe = y[own][0]; assert (y[own] == ripe).all()
    out = []
    for d in range(draws):
        rng = np.random.default_rng(d); u = np.ones(len(f), bool)
        for i in np.flatnonzero(own):
            u[rng.choice(np.flatnonzero(keep & ~own & (fr == fr[i]) & (y == ripe) & (fold == fold[i])))] = False
        assert (~u).sum() == 2; out.append(u)
    J = [(m, d, 'fold', k) for d in range(draws) for m in MODES for k in range(5)] + [(m, d, 'held out', h) for d in range(draws) for m in MODES for h in ('mango', 'papaya')]
    def one(m, d, kind, k):
        t = (fold if kind == 'fold' else fr) == k; te = np.flatnonzero(keep & t & out[d])
        return wf1(y[te], fit_predict(X[m], y, np.flatnonzero(keep & ~t & out[d]), te, rf))
    P = pd.DataFrame(J, columns=['features', 'draw', 'test', 'part']); P['f1'] = Parallel(jobs, prefer='threads')(delayed(one)(*j) for j in J)
    q = P[P.test == 'fold'].groupby(['features', 'draw']).f1.mean().reset_index(); q['test'] = 'five folds'; q['f1 all images'] = q.features.map(a)
    h = P[P.test == 'held out'].rename(columns={'part': 'held_out'}).drop(columns='test'); h['test'] = 'held-out ' + h.held_out.astype(str); h['f1 all images'] = [b[m, x] for m, x in zip(h.features, h.held_out)]
    q = pd.concat([q, h.drop(columns='held_out')]); q['change_points'] = 100 * (q.f1 - q['f1 all images']); save(q[['test', 'features', 'draw', 'f1', 'f1 all images', 'change_points']], 'pair_control.csv')
    print(q.groupby(['test', 'features']).change_points.agg(['mean', 'min', 'max', lambda x: x.abs().max()]).round(2).to_string())


def crossfruit(jobs):
    f = ex.load_folds(); I = np.flatnonzero(r2.conflict_keep(f)); path, fr, fo = (f[c].values[I] for c in ('path', 'fruit', 'fold_all'))
    X = np.load(os.path.join('outputs', 'extra', 'dinov2', 'dinov2_small_features.npz'))['X'][I].astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
    S = {}
    for k in np.unique(fr):
        q, o = np.flatnonzero(fr == k), np.flatnonzero(fr != k)
        for s in range(0, len(q), 1500):
            Z = X[q[s:s + 1500]] @ X[o].T; nb = np.argpartition(-Z, 3, axis=1)[:, :3]
            S.update({tuple(sorted((int(q[s + i]), int(o[j])))): float(Z[i, j]) for i, r in enumerate(nb) for j in r if Z[i, j] > .80})

    def feat(i):
        g = cv2.imdecode(np.fromfile(os.path.join(ex.DEFAULT_DATA_FOLDER, path[i]), np.uint8), cv2.IMREAD_GRAYSCALE); s = 512 / max(g.shape)
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR); o = []
        for h in (g, g[:, ::-1].copy()):
            k, d = cv2.SIFT_create(1000, contrastThreshold=.01).detectAndCompute(h, None); o.append((np.float32([p.pt for p in k]), d))
        return o

    def compare(a, b):
        best, (ka, da) = 0, F[a][0]
        for kb, db in F[b]:
            if da is None or db is None or min(len(da), len(db)) < 8:
                continue
            g = list({x.trainIdx: x for x, z in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < .8 * z.distance}.values())
            if len(g) >= 8:
                cv2.setRNGSeed(0); A, q = cv2.estimateAffinePartial2D(ka[[x.queryIdx for x in g]], kb[[x.trainIdx for x in g]], ransacReprojThreshold=8)
                best = max(best, int(q.sum()) if A is not None and .33 < np.hypot(A[0, 0], A[1, 0]) < 3 else 0)
        return best
    cv2.setNumThreads(1); u = sorted({i for p in S for i in p})
    F = dict(zip(u, Parallel(jobs, prefer='threads')(delayed(feat)(i) for i in u))); P = sorted(S)
    n = Parallel(jobs, prefer='threads')(delayed(compare)(*p) for p in P)
    d = pd.DataFrame({'a': [path[a] for a, _ in P], 'fold_a': [fo[a] for a, _ in P], 'b': [path[b] for _, b in P], 'fold_b': [fo[b] for _, b in P], 'similarity': [S[p] for p in P], 'agreeing_matches': n}).sort_values(['agreeing_matches', 'similarity'], ascending=False)
    d.round(4).to_csv(os.path.join(OUT, 'crossfruit.csv'), index=False, lineterminator='\n')
    print(len(d), 'pairs of images of different fruits compared; with 8 or more agreeing matches:', int((d.agreeing_matches >= 8).sum())); print(d.head(5).to_string(index=False), flush=True)


def groups(jobs, draws=10):
    f, keep, X = load(); y, g, fr = f.y.values, f.group.values, f.fruit.values; rf = ex.make_models(['Random Forest'])['Random Forest']
    comp, tasks = [], []
    for k in range(5):
        S, te = r8.removal_sets(f, keep, k); tr, rel = S['all', 0], S['related groups', 0]; drop = np.setdiff1d(tr, rel)
        for h in np.unique(fr):
            a, b = tr[fr[tr] == h], drop[fr[drop] == h]; r = rel[fr[rel] == h]
            comp.append({'fold': k + 1, 'fruit': h, 'test_images': int((fr[te] == h).sum()), 'training_images': len(a), 'removed': len(b), 'removed_groups': len(np.unique(g[b])), 'training_groups': len(np.unique(g[a])),
                         'ripe_share_before': 1 - y[a].mean(), 'ripe_share_after': 1 - y[r].mean(), 'ripe_share_test': 1 - y[te[fr[te] == h]].mean()})
        tasks += [('all', 0, k, tr, te), ('related groups', 0, k, rel, te)] + [('random images', i, k, S['random for groups', i], te) for i in range(5)]
        for d in range(draws):                 # random groups of the same fruit until about as many images are removed
            rng, out = np.random.default_rng([9, k, d]), []
            for h in np.unique(fr[drop]):
                n, t = int((fr[drop] == h).sum()), 0; size = pd.Series(g[tr[fr[tr] == h]]).value_counts().sort_index()
                for q in rng.permutation(size.index.values):
                    if t + size[q] <= n * 1.05:
                        out.append(q); t += size[q]
                    if t >= n * .95:
                        break
            tasks.append(('random groups', d, k, tr[~np.isin(g[tr], out)], te))
    comp = pd.DataFrame(comp); save(comp[comp.removed > 0], 'groups_composition.csv')
    J = [(m, *t) for t in tasks for m in MODES]
    P = Parallel(jobs, prefer='threads')(delayed(fit_predict)(X[m], y, tr, te, rf) for m, _, _, _, tr, te in J)
    np.savez_compressed(os.path.join(OUT, 'groups_predictions.npz'), **{f'{m}|{n}|{d}|{k + 1}': p for (m, n, d, k, _, _), p in zip(J, P)}, **{f'test|{k + 1}': te for _, n, d, k, _, te in J if n == 'all'})
    rows = [dict(training=n, draw=d, fold=k + 1, features=m, fruit=h, n_train=len(tr), f1=wf1(y[te][s], p[s])) for (m, n, d, k, tr, te), p in zip(J, P) for h in ('all', *np.unique(fr)) for s in [np.ones(len(te), bool) if h == 'all' else fr[te] == h]]
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, 'groups_per_fold.csv'), index=False, lineterminator='\n')


def groups_summary():
    """trainings with all images, without the related groups, without as many random images, without as many images in random groups"""
    d = pd.read_csv(os.path.join(OUT, 'groups_per_fold.csv')); f = ex.load_folds(); n = f.fold_all[r2.conflict_keep(f)].value_counts().mean()
    q = d.groupby(['fruit', 'training', 'features', 'fold']).f1.mean(); N = d.groupby('training').n_train.mean(); rows, per = [], []
    for h in ('all', 'mango'):
        for t in ('all', 'random images', 'random groups', 'related groups'):
            rows.append({'fruit': h, 'training': t, 'n_train': N[t], **{m: q[h, t, m].mean() for m in MODES}})
    save(pd.DataFrame(rows), 'groups_scores.csv'); rows = []
    for t in ('all', 'random images', 'random groups', 'related groups'):
        for a, b in CONTRASTS:
            x = q['all', t, a] - q['all', t, b]; rows.append({'comparison': f'{a} - {b}', 'training': t, **corrected(x, n / N[t]), **{f'fold_{i}': 100 * v for i, v in x.items()}})
    for c in ('random images', 'random groups'):
        for m in MODES:
            x = q['all', 'related groups', m] - q['all', c, m]; rows.append({'comparison': m, 'training': f'related groups - {c}', **corrected(x, n / N['related groups']), **{f'fold_{i}': 100 * v for i, v in x.items()}})
    save(pd.DataFrame(rows), 'groups_contrasts.csv')
    x = (q.xs('related groups', level=1) - q.xs('random images', level=1)).mul(100).unstack('fold'); save(x.reset_index(), 'groups_by_fruit_fold.csv')


def largest(jobs=None):
    """the test fold with the largest group (771 mango images): scores on this group and on the other images, from the predictions of `groups`"""
    f, keep, _ = load(); y, g, fr = f.y.values, f.group.values, f.fruit.values; q = f[keep & (fr == 'mango')]; big = q.group.value_counts().index[0]; k = int(q[q.group == big].fold_all.iloc[0]) + 1
    P = np.load(os.path.join(OUT, 'groups_predictions.npz')); te = P[f'test|{k}']; a = (g[te] == big) & (fr[te] == 'mango'); rows = []
    for key in P.files:
        if key.startswith('test') or not key.endswith(f'|{k}'):
            continue
        m, n, d, _ = key.split('|'); p = P[key]
        for name, s in (('all', np.ones(len(te), bool)), ('largest group', a), ('all but the largest group', ~a)):
            rows.append({'fold': k, 'training': n, 'draw': d, 'features': m, 'images': name, 'n': int(s.sum()), 'unripe_share': y[te][s].mean(), 'predicted_unripe': p[s].mean(), 'f1': wf1(y[te][s], p[s])})
    d = pd.DataFrame(rows); save(d.groupby(['fold', 'images', 'n', 'unripe_share', 'training', 'features'], as_index=False)[['predicted_unripe', 'f1']].mean(), 'groups_largest.csv')


def green_share(path):
    """share of green pixels (OpenCV hue 31-89, saturation above 60) in the four corners of an image; each corner is a tenth of the shorter side"""
    x = cv2.imdecode(np.fromfile(os.path.join(ex.DEFAULT_DATA_FOLDER, path), np.uint8), cv2.IMREAD_REDUCED_COLOR_4); c = max(4, min(x.shape[:2]) // 10)
    q = np.concatenate([x[:c, :c], x[:c, -c:], x[-c:, :c], x[-c:, -c:]], axis=None).reshape(1, -1, 3); q = cv2.cvtColor(q, cv2.COLOR_BGR2HSV)[0]
    return ((q[:, 0] > 30) & (q[:, 0] < 90) & (q[:, 1] > 60)).mean()


def background(jobs=6):
    """why the whole image loses on the largest group: many of its ripe mangoes lie on a green table"""
    f, keep, _ = load(); y, g, fr = f.y.values, f.group.values, f.fruit.values; q = f[keep & (fr == 'mango')]; big = q.group.value_counts().index[0]; k = int(q[q.group == big].fold_all.iloc[0])
    P = np.load(os.path.join(OUT, 'groups_predictions.npz')); te = P[f'test|{k + 1}']; a = (g[te] == big) & (fr[te] == 'mango'); S, t2 = r8.removal_sets(f, keep, k); assert set(t2) == set(te)
    I = np.concatenate([te[a], S['all', 0][fr[S['all', 0]] == 'mango']]); cv2.setNumThreads(1); G = np.full(len(f), np.nan); G[I] = Parallel(jobs, prefer='threads')(delayed(green_share)(f.path[i]) for i in I)
    pd.DataFrame({'path': f.path[I], 'y': y[I], 'part': np.where(np.isin(I, te), 'largest group', 'training'), 'green_corners': G[I]}).round(4).to_csv(os.path.join(OUT, 'groups_background_images.csv'), index=False, lineterminator='\n')
    n = {t: np.mean([[((fr[x] == 'mango') & (y[x] == l) & (G[x] >= .5)).sum() for l in (0, 1)] for x in v], axis=0) for t, v in (('all', [S['all', 0]]), ('related groups', [S['related groups', 0]]), ('random images', [S['random for groups', i] for i in range(5)]))}
    rows = []
    for key in P.files:
        if key.startswith('test') or not key.endswith(f'|{k + 1}'):
            continue
        m, t, d, _ = key.split('|')
        for l, b in ((0, True), (0, False), (1, True), (1, False)):
            s = a & (y[te] == l) & ((G[te] >= .5) == b)
            if s.any():
                rows.append({'training': t, 'draw': int(d), 'features': m, 'label': ('ripe', 'unripe')[l], 'green_table': b, 'n': int(s.sum()), 'predicted_unripe': P[key][s].mean()})
    d = pd.DataFrame(rows).groupby(['label', 'green_table', 'n', 'training', 'features'], as_index=False).predicted_unripe.mean()
    d['mango_training_images_ripe_green'] = d.training.map({t: v[0] for t, v in n.items()}); d['mango_training_images_unripe_green'] = d.training.map({t: v[1] for t, v in n.items()}); save(d, 'groups_background.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('what', nargs='+'); p.add_argument('--jobs', type=int, default=6); a = p.parse_args(); os.makedirs(OUT, exist_ok=True)
    for w in a.what:
        {'pair': pair, 'pair_control': pair_control, 'largest': largest, 'background': background, 'crossfruit': crossfruit, 'groups': lambda j: (groups(j), groups_summary(), largest(), background(j))}[w](a.jobs)
