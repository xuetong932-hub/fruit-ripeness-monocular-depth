"""Durian source audit and external durian test.

  python revision6_durian.py feats <zip>   # external set (Kaggle ntmduyn/durian-soure-ripeness): depth + 42 features, resumable
  python revision6_durian.py external      # train on cleaned durian, test on the external images
  python revision6_durian.py eye           # main contrasts without the 402 images that carry only our visual label

Protocol of the external test, fixed before any score was computed: random forest of the main analysis (seed 42) trained
on the 3,039 cleaned durian images; four feature sets; primary set = ripe / unripe images that are not copies of the
training collection and do not come from the August 2020 shooting days that also occur in it; secondary set = the same
plus those shooting days. Primary metric AUC, then weighted F1 at 0.5. 95% intervals: 2,000 paired bootstrap samples of
near-duplicate groups. No tuning on the external images. Output: outputs/revision6/."""
import io, os, sys, zipfile
import cv2, numpy as np, pandas as pd
from joblib import Parallel, delayed
import extra_experiments as ex
import revision2_experiments as r2
from sklearn.metrics import f1_score, roc_auc_score
from app import DEPTH_FEATURE_SIZE, FruitRipenessDetection, group_near_duplicates, image_hash
from depth_utils import DEFAULT_DATA_FOLDER, DepthEstimator

OUT = os.path.join('outputs', 'revision6')
ARMS = ['baseline', 'colourmask', 'mask', 'mask3d']
PAIRS = [('mask', 'colourmask'), ('mask3d', 'mask'), ('mask', 'baseline'), ('colourmask', 'baseline')]


def features(img, depth, det):
    small = cv2.resize(img, (DEPTH_FEATURE_SIZE,) * 2, interpolation=cv2.INTER_AREA)
    m, fb = r2.depth_colour_mask(small, None)
    ds = cv2.resize(depth, (DEPTH_FEATURE_SIZE,) * 2, interpolation=cv2.INTER_AREA)
    _, fbd = r2.depth_colour_mask(small, ds)
    return np.concatenate([det['baseline'].extract_features(img, None), r2._feats_for_masks(img, [m])[0],
                           det['mask'].extract_features(img, depth), det['mask3d'].extract_features(img, depth)]), fb, fbd


def dets():
    return {m: FruitRipenessDetection(DEFAULT_DATA_FOLDER, m) for m in ('baseline', 'mask', 'mask3d')}


def feats(path):
    idx = pd.read_csv(os.path.join(OUT, 'external_index.csv')); z = zipfile.ZipFile(path)
    est, det = DepthEstimator(input_size=364), dets()
    folds = ex.load_folds(); d = np.where(folds.fruit == 'durian')[0][::200]  # check: main-data features reproduced
    ref = {a: ex.load_cached(a, folds) for a in ('baseline', 'mask', 'mask3d')}
    ref['colourmask'] = np.load(os.path.join(r2.OUT_ROOT, 'colourmask', 'colourmask_features.npz'))['X']
    chk = []
    for i in d:
        img = ex.read_image(folds.path[i]); x, _, _ = features(img, est.predict(img), det)
        r = np.concatenate([ref[a][i] for a in ARMS]); chk.append(np.abs(x - r) / (np.abs(r) + 1e-6))
    chk = np.array(chk); c = np.cumsum([0, 29, 29, 29, 42])
    print('median / 95th pct relative difference to cached features:',
          {a: (np.median(chk[:, c[k]:c[k + 1]]).round(5), np.percentile(chk[:, c[k]:c[k + 1]], 95).round(4)) for k, a in enumerate(ARMS)}, flush=True)
    d = os.path.join(OUT, 'parts'); os.makedirs(d, exist_ok=True); step = 200
    for n in range(0, len(idx), step):  # one file per 200 images, so that an interrupted run can go on
        part = os.path.join(d, f'{n:05d}.npz')
        if os.path.isfile(part): continue
        im = [cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for f in idx.file[n:n + step]]
        R = Parallel(n_jobs=4)(delayed(_one)(i, est.predict(i)) for i in im)
        np.savez(part, X=np.array([r[0] for r in R]), fallback=np.array([r[1:3] for r in R]), dhash=np.array([r[3] for r in R], np.uint64)); print(n, len(idx), flush=True)
    P = [np.load(os.path.join(d, f)) for f in sorted(os.listdir(d))]
    np.savez_compressed(os.path.join(OUT, 'external_features.npz'), names=np.array(list(idx.file), 'U'), **{k: np.concatenate([p[k] for p in P]) for k in ('X', 'fallback', 'dhash')})


def _one(img, depth):
    x, a, b = features(img, depth, dets()); return x, a, b, image_hash(img)


def wf1(y, p):
    """weighted F1 for two classes (same value as scikit-learn, faster in the bootstrap)"""
    return sum((y == k).mean() * 2 * ((y == k) & (p == k)).sum() / max((y == k).sum() + (p == k).sum(), 1) for k in (0, 1))


def external():
    idx = pd.read_csv(os.path.join(OUT, 'external_index.csv')); c = np.load(os.path.join(OUT, 'external_features.npz'))
    assert (c['names'] == idx.file.values).all()
    folds = ex.load_folds(); tr = r2.conflict_keep(folds) & (folds.fruit == 'durian').values
    ref = {a: ex.load_cached(a, folds) for a in ('baseline', 'mask', 'mask3d')}
    ref['colourmask'] = np.load(os.path.join(r2.OUT_ROOT, 'colourmask', 'colourmask_features.npz'))['X']
    y = folds.y.values[tr]; rf = ex.make_models(['Random Forest'])['Random Forest']; cut = np.cumsum([0, 29, 29, 29, 42])
    P = idx.copy(); P['y'] = (P.label == 'unripe').astype(int); P['group'] = group_near_duplicates(c['dhash'], P.label.values)
    P['fallback_grey'], P['fallback_depth'] = c['fallback'].T
    from sklearn.base import clone
    from sklearn.preprocessing import StandardScaler
    for k, a in enumerate(ARMS):
        s = StandardScaler().fit(ref[a][tr]); m = clone(rf).fit(s.transform(ref[a][tr]), y)
        P[a] = m.predict_proba(s.transform(c['X'][:, cut[k]:cut[k + 1]]))[:, 1]
    P.to_csv(os.path.join(OUT, 'external_predictions.csv'), index=False)
    S, D = [], []
    assert all(abs(wf1(P.y.values, P[a].values >= .5) - f1_score(P.y, P[a] >= .5, average='weighted')) < 1e-12 for a in ARMS)
    met = {'auc': lambda g, a: roc_auc_score(g.y, g[a]), 'f1': lambda g, a: wf1(g.y.values, g[a].values >= .5)}
    for name, g in (('primary', P[~P.same_shoot]), ('secondary', P)):
        g = g.reset_index(drop=True); by = [v for v in g.groupby('group').indices.values()]; rng = np.random.default_rng(42)
        B = [g.iloc[np.concatenate([by[j] for j in rng.integers(0, len(by), len(by))])] for _ in range(2000)]
        for q, fn in met.items():
            b = pd.DataFrame({a: [fn(x, a) for x in B] for a in ARMS}); v = {a: fn(g, a) for a in ARMS}
            for a in ARMS:
                S.append((name, len(g), len(by), int((g.y == 0).sum()), int(g.y.sum()), q, a, v[a], *np.percentile(b[a], [2.5, 97.5]), (g[a] >= .5).mean()))
            for a, e in PAIRS: D.append((name, q, a, e, 100 * (v[a] - v[e]), *(100 * np.percentile(b[a] - b[e], [2.5, 97.5]))))
        print(name, 'full-frame share grey/depth', g.fallback_grey.mean().round(3), g.fallback_depth.mean().round(3),
              'F1 of always-ripe', round(f1_score(g.y, 0 * g.y, average='weighted'), 3))
    S = pd.DataFrame(S, columns='set n groups ripe unripe metric features value ci_lo ci_hi share_predicted_unripe'.split())
    D = pd.DataFrame(D, columns='set metric a b diff_points ci_lo ci_hi'.split())
    S.to_csv(os.path.join(OUT, 'external_scores.csv'), index=False); D.to_csv(os.path.join(OUT, 'external_contrasts.csv'), index=False)
    print(S.round(3).to_string(index=False)); print(D.round(2).to_string(index=False))


def eye(jobs=5):
    folds = ex.load_folds(); keep = r2.conflict_keep(folds); src = pd.read_csv(os.path.join(OUT, 'durian_source.csv')).set_index('path')
    only = folds.path.map(src.visual_label_only).fillna(False).astype(bool).values & keep; print('images left out', only.sum())
    arms = {a: ex.load_cached(a, folds) for a in ('baseline', 'mask', 'mask3d')}
    arms['colourmask'] = np.load(os.path.join(r2.OUT_ROOT, 'colourmask', 'colourmask_features.npz'))['X']
    y = folds.y.values; rf = ex.make_models(['Random Forest'])['Random Forest']; T = []
    for s in ('all', 'durian'):
        idx, _ = ex.subset_rows(folds, s); idx = idx[keep[idx]]
        for r, seed in enumerate([42, 1, 2, 3, 4]):  # the folds of the main analysis; the images are then left out
            f = ex.grouped_folds(folds, idx, seed)
            for k in range(5):
                a, b = idx[f != k], idx[f == k]
                for m in arms: T.append((s, r, k, m, a[~only[a]], b[~only[b]]))
    R = Parallel(n_jobs=jobs, verbose=1)(delayed(ex._fit_fold)(arms[m], y, a, b, rf) for _, _, _, m, a, b in T)
    rep = pd.DataFrame([dict(fruit=s, repeat=r, fold=k, mode=m, n_train=len(a), n_test=len(b), f1_score=q['f1_score'], auc_score=q['auc_score'])
                        for (s, r, k, m, a, b), (q, _, _) in zip(T, R)])
    rep.to_csv(os.path.join(OUT, 'without_visual_only_per_fold.csv'), index=False); out = []
    old = pd.read_csv(os.path.join(r2.OUT_ROOT, 'cleaned', 'pairwise.csv')); old = old[old.model == 'Random Forest']
    for s in ('all', 'durian'):
        w = rep[rep.fruit == s].pivot(index=['repeat', 'fold'], columns='mode', values='f1_score'); n = rep[rep.fruit == s][['n_train', 'n_test']].mean()
        for a, b in PAIRS:
            d = w[a] - w[b]; t, p = ex.corrected_repeated_t(d, *n); pe, lo, hi = r2.tost(d, *n, .01); o = old[(old.fruit == s) & (old.a == a) & (old.b == b)].iloc[0]
            out.append((s, a, b, w[a].mean(), w[b].mean(), 100 * d.mean(), 100 * lo, 100 * hi, p, pe, o.f1_a, o.f1_b, o.diff_points, o.ci90_lo_points, o.ci90_hi_points))
    out = pd.DataFrame(out, columns='fruit a b f1_a f1_b diff_points ci90_lo ci90_hi p p_tost main_f1_a main_f1_b main_diff main_lo main_hi'.split())
    out.to_csv(os.path.join(OUT, 'without_visual_only.csv'), index=False); print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    {'feats': lambda: feats(sys.argv[2]), 'external': external, 'eye': eye}[sys.argv[1]]()
