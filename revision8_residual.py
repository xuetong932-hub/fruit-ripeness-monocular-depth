"""
Revision 8: how many related photographs did the grouping miss, and do they change the results?

match     A second, more sensitive SIFT matching (700 px, 1,500 RootSIFT key points with a low contrast threshold, direct
          and mirrored, ratio 0.8, RANSAC with 8 px) compares every cleaned image with its five most similar images
          (DINOv2 features) in OTHER folds of outputs/folds.csv. 'control' compares images of different fruits, where
          every accepted pair is false.   -> outputs/revision8/residual/<fruit>.csv
related   Share of images with a related image in another fold, for several limits.              -> related.csv
purge     For every test fold the related training images are removed (or all images of their groups) and the models are
          trained again; the control removes as many random images of the same fruit and class. Test images and folds are
          those of the paper.                                                                    -> purge_*.csv
networks  Stored predictions of all networks, scored on images with and without a related image.  -> networks.csv

  python revision8_residual.py match control durian guava mango papaya     (CPU, about one hour)
  python revision8_residual.py related
  python revision8_residual.py purge [processes]                           (from the stored matches and the features)
  python revision8_residual.py networks
"""
import os
import sys
import glob
import time
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import extra_experiments as ex
import revision2_experiments as r2

OUT = os.path.join('outputs', 'revision8', 'residual')
FRUITS = ('durian', 'guava', 'mango', 'papaya')
SIDE, NF, K, MIN_AGREE = 700, 1500, 5, 12


# ---------------------------------------------------------------- match

def pairs_of(fruit, folds, keep):
    if fruit == 'control':
        rng = np.random.default_rng(1)
        q = folds[keep & (folds.fruit != 'banana')]
        S = q.groupby('fruit').path.apply(lambda s: rng.choice(s.values, 100, replace=False))
        P = [(a, b) for i in range(4) for j in range(i + 1, 4)
             for a, b in zip(rng.permutation(np.repeat(S[FRUITS[i]], 5)), rng.permutation(np.repeat(S[FRUITS[j]], 5)))]
        paths = sorted({x for p in P for x in p})
        pos = {p: i for i, p in enumerate(paths)}
        return paths, [(pos[a], pos[b]) for a, b in P]
    I = np.flatnonzero((folds.fruit == fruit).values & keep)
    Z = np.load(os.path.join('outputs', 'extra', 'dinov2', 'dinov2_small_features.npz'))['X'][I]
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    S, fold = Z @ Z.T, folds.fold_all.values[I]
    S[fold[:, None] == fold[None]] = -1
    nb = np.argpartition(-S, K, axis=1)[:, :K]
    return list(folds.path.values[I]), sorted({(min(a, b), max(a, b)) for a in range(len(I)) for b in nb[a]})


def match(fruit, jobs=6):
    from PIL import Image
    folds = ex.load_folds()
    paths, pr = pairs_of(fruit, folds, r2.conflict_keep(folds))
    n, t = len(paths), time.time()
    cv2.setNumThreads(1)
    tmp = os.path.join(OUT, f'{fruit}_tmp.npy')
    D = np.lib.format.open_memmap(tmp, 'w+', np.uint8, (n, 2, NF, 128))
    C, L = np.zeros((n, 2, NF, 2), np.float32), np.zeros((n, 2), int)

    def features(i):
        p = os.path.join(ex.DEFAULT_DATA_FOLDER, paths[i])
        w = max(Image.open(p).size)          # large photographs are decoded at half or quarter size
        g = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE if w < 1400 else
                         cv2.IMREAD_REDUCED_GRAYSCALE_2 if w < 2800 else cv2.IMREAD_REDUCED_GRAYSCALE_4)
        s = SIDE / max(g.shape)
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        for m in (0, 1):
            k, x = cv2.SIFT_create(NF, contrastThreshold=.01).detectAndCompute(g if m == 0 else g[:, ::-1].copy(), None)
            if x is None:
                continue
            k, x = k[:NF], x[:NF]
            x = np.sqrt(x / np.maximum(x.sum(1, keepdims=True), 1e-6))
            D[i, m, :len(k)], C[i, m, :len(k)], L[i, m] = np.round(x * 255), [q.pt for q in k], len(k)

    def compare(a, b):
        unit = lambda i, m: (lambda d: d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6))(D[i, m, :L[i, m]].astype(np.float32))
        da, best = unit(a, 0), (0, 0, 0., 0., 0)
        for m in (0, 1):
            db = unit(b, m)
            if len(da) < 8 or len(db) < 8:
                continue
            S = da @ db.T
            r, j = np.arange(len(S)), S.argmax(1)
            s1 = S[r, j].copy()
            S[r, j] = -1
            g = np.flatnonzero((1 - s1) < .64 * (1 - S.max(1)))
            if len(g) < 8:
                continue
            kb = C[b, m]
            g = g[np.unique(kb[j[g]].round(), axis=0, return_index=True)[1]]          # distinct targets only
            if len(g) < 8:
                continue
            cv2.setRNGSeed(0)
            M, q = cv2.estimateAffinePartial2D(C[a, 0][g], kb[j[g]], ransacReprojThreshold=8, maxIters=3000, confidence=.999)
            if M is None or not .33 < np.hypot(M[0, 0], M[1, 0]) < 3:
                continue
            if q.sum() > best[0]:
                best = (int(q.sum()), len(g), float(np.hypot(M[0, 0], M[1, 0])), float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), m)
        return best

    par = lambda f, jobs_: Parallel(jobs, prefer='threads', batch_size=16)(delayed(f)(*x) for x in jobs_)
    par(features, [(i,) for i in range(n)])
    print(fruit, n, 'images,', len(pr), 'pairs, features', round(time.time() - t), 's', flush=True)
    d = pd.DataFrame(par(compare, pr), columns=['agree', 'matches', 'scale', 'angle', 'mirrored'])
    d.insert(0, 'a', [paths[a] for a, _ in pr])
    d.insert(1, 'b', [paths[b] for _, b in pr])
    d.round(4).to_csv(os.path.join(OUT, f'{fruit}.csv'), index=False, lineterminator='\n')
    del D
    os.remove(tmp)
    print(fruit, 'pairs with', MIN_AGREE, 'or more agreeing matches:', int((d.agree >= MIN_AGREE).sum()), round(time.time() - t), 's', flush=True)


# ---------------------------------------------------------------- folds and scores

def load_links(t=MIN_AGREE):
    d = pd.concat([pd.read_csv(os.path.join(OUT, f'{f}.csv')) for f in FRUITS])
    return d[d.agree >= t]


def related():
    """share of the cleaned images with a related image in another fold"""
    f = ex.load_folds()
    keep, rows = r2.conflict_keep(f), []
    for t in (8, 10, 12, 15, 20, 30):
        k = load_links(t)
        hit = f.path.isin(set(k.a) | set(k.b)).values
        for fruit in ('all', 'banana') + FRUITS:
            s = keep & ((f.fruit == fruit).values | (fruit == 'all'))
            rows.append({'min_agree': t, 'fruit': fruit, 'images': int(s.sum()), 'related': int(hit[s].sum()), 'pct': round(100 * hit[s].mean(), 2)})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, 'related.csv'), index=False, lineterminator='\n')
    print(d.pivot(index='fruit', columns='min_agree', values='pct').to_string())


def removal_sets(folds, keep, k, n_random=5):
    """Training rows of test fold k: all, without the related images, without their whole groups, and random removals of the same size"""
    row = pd.Series(np.arange(len(folds)), index=folds.path)
    q = load_links()
    a, b, fold, g = row[q.a].values, row[q.b].values, folds.fold_all.values, folds.group.values
    x = np.unique(np.concatenate([a[fold[b] == k], b[fold[a] == k]]))
    x = x[fold[x] != k]
    train = np.flatnonzero(keep & (fold != k))
    sets = {('all', 0): train}
    stratum = folds.stratum.values
    for name, drop in (('images', np.isin(train, x)), ('groups', np.isin(g[train], g[x]))):
        sets[('related ' + name, 0)] = train[~drop]
        for r in range(n_random):          # as many images of the same fruit and class, chosen at random
            rng, out = np.random.default_rng([k, r]), []
            for s in np.unique(stratum[train[drop]]):
                out.append(rng.choice(train[stratum[train] == s], int((stratum[train[drop]] == s).sum()), replace=False))
            sets[('random for ' + name, r)] = np.setdiff1d(train, np.concatenate(out))
    return sets, np.flatnonzero(keep & (fold == k))


def purge(jobs=6):
    """Retrain without the training images that are related to the test fold (pooled data, published folds, seed 42)"""
    f = ex.load_folds()
    keep, y = r2.conflict_keep(f), f.y.values
    X = {m: ex.load_cached(m, f) for m in ('baseline', 'mask', 'mask3d')}
    X['colourmask'] = np.load(os.path.join('outputs', 'revision2', 'colourmask', 'colourmask_features.npz'))['X']
    X['dinov2'] = np.load(os.path.join('outputs', 'extra', 'dinov2', 'dinov2_small_features.npz'))['X']
    M = ex.make_models(['Random Forest', 'SVM'])
    tasks = []
    for k in range(5):
        sets, te = removal_sets(f, keep, k)
        for (name, r), tr in sets.items():
            tasks += [(name, r, k, m, tr, te) for m in X if m != 'dinov2' or r < 2]
    out = Parallel(jobs, verbose=2)(delayed(ex._fit_fold)(X[m], y, tr, te, M['SVM' if m == 'dinov2' else 'Random Forest'])
                                    for _, _, _, m, tr, te in tasks)
    rows = []
    for (name, r, k, m, tr, te), (res, prob, _) in zip(tasks, out):
        pred = (prob >= .5).astype(int)
        for fruit in ('all', 'banana') + FRUITS:
            s = np.ones(len(te), bool) if fruit == 'all' else f.fruit.values[te] == fruit
            f1 = res['f1_score'] if fruit == 'all' else ex.f1_score(y[te][s], pred[s], average='weighted')
            rows.append(dict(training=name, draw=r, fold=k, features=m, fruit=fruit, n_train=len(tr), n_test=int(s.sum()), f1=f1))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, 'purge_per_fold.csv'), index=False, lineterminator='\n')
    purge_table(d, 'purge_summary.csv')


def purge_single(jobs=6):
    """The same test for random forests trained on one fruit alone (on the pooled folds, which the matching refers to)"""
    f = ex.load_folds()
    keep, y, fr = r2.conflict_keep(f), f.y.values, f.fruit.values
    X = {m: ex.load_cached(m, f) for m in ('baseline', 'mask', 'mask3d')}
    X['colourmask'] = np.load(os.path.join('outputs', 'revision2', 'colourmask', 'colourmask_features.npz'))['X']
    rf, tasks = ex.make_models(['Random Forest'])['Random Forest'], []
    for k in range(5):
        sets, te = removal_sets(f, keep, k)
        for (name, r), tr in sets.items():
            tasks += [(name, r, k, m, fruit, tr[fr[tr] == fruit], te[fr[te] == fruit]) for fruit in FRUITS for m in X]
    out = Parallel(jobs, verbose=2)(delayed(ex._fit_fold)(X[m], y, tr, te, rf) for _, _, _, m, _, tr, te in tasks)
    d = pd.DataFrame([dict(training=name, draw=r, fold=k, features=m, fruit=fruit, n_train=len(tr), n_test=len(te), f1=res['f1_score'])
                      for (name, r, k, m, fruit, tr, te), (res, _, _) in zip(tasks, out)])
    d.to_csv(os.path.join(OUT, 'purge_single_fruit_per_fold.csv'), index=False, lineterminator='\n')
    purge_table(d, 'purge_single_fruit_summary.csv')


def purge_table(d, name):
    w = d.groupby(['fruit', 'training', 'features']).f1.mean().unstack('features')
    w.insert(0, 'n_train', d.groupby(['fruit', 'training']).n_train.mean().round())
    for a, b in (('mask', 'baseline'), ('mask', 'colourmask'), ('mask3d', 'mask')):
        w[f'{a} - {b} (points)'] = 100 * (w[a] - w[b])
    w.round(4).to_csv(os.path.join(OUT, name), lineterminator='\n')
    print(w.round(4).to_string())


def networks():
    """Stored predictions of the networks, scored separately on images with and without a related image in another fold"""
    k = load_links()
    hit, rows = set(k.a) | set(k.b), []
    for p in sorted(glob.glob(os.path.join('outputs', 'dl', '*_clean*', 'oof_predictions.csv'))):
        name = os.path.basename(os.path.dirname(p))
        if 'lofo' in name or 'random' in name:
            continue
        q = pd.read_csv(p)
        h, pred = q.path.isin(hit).values, (q.prob >= .5).astype(int)
        for fruit in ('all',) + FRUITS:
            s = np.ones(len(q), bool) if fruit == 'all' else (q.fruit == fruit).values
            f1 = lambda z: ex.f1_score(q.y[z], pred[z], average='weighted')
            rows.append(dict(run=name, fruit=fruit, n=int(s.sum()), n_without=int((s & ~h).sum()), f1=f1(s), f1_without=f1(s & ~h), f1_with=f1(s & h)))
    d = pd.DataFrame(rows)
    d.round(4).to_csv(os.path.join(OUT, 'networks.csv'), index=False, lineterminator='\n')
    print(d.round(4).to_string())


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) < 2 or sys.argv[1] not in ('match', 'related', 'purge', 'networks'):
        sys.exit(__doc__)
    if sys.argv[1] == 'match':
        for x in sys.argv[2:] or ('control',) + FRUITS:
            match(x)
    elif sys.argv[1] == 'purge':
        jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        purge(jobs)
        purge_single(jobs)
    else:
        {'related': related, 'networks': networks}[sys.argv[1]]()
