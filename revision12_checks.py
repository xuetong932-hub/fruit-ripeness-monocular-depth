"""Depth maps at the default model input size, masks from colour alone, and the limits of the grouping and cleaning rules (random forest).

  python revision12_checks.py depth [--device cpu --reverse]  # depth maps of the cleaned images at an input size of 518 (laptop GPU: about 7 h; can be stopped and continued)
  python revision12_checks.py depth_features                  # mask, 29 masked features and 13 geometric features from these maps
  python revision12_checks.py depth_scores                    # 25 splits and held-out fruits
  python revision12_checks.py colour_features                 # two masks that use colour and no depth, with the 29 masked features
  python revision12_checks.py colour_scores                   # 25 splits, held-out fruits, overlap with the SAM and manual masks
  python revision12_checks.py held_out_seeds                  # held-out fruits with 20 random seeds of the forest, every mask (after the commands above)
  python revision12_checks.py external_seeds                  # the external durian test with the same 20 seeds
  python revision12_checks.py limits                          # the main comparison with groups built at 8, 10, 15 and 20 agreeing matches instead of 12
  python revision12_checks.py remaining                       # the main comparison without the 166 remaining images that match a photograph with the opposite label
  python revision12_checks.py conflicts --fruit mango         # ripe/unripe pairs by hash distance and grey-level difference (one fruit; banana only for information)
  python revision12_checks.py conflict_table                  # number of removed images for other limits of the cleaning rule
Options: --jobs 6. Output: outputs/revision12/.

Fixed before any score was computed
- depth: Depth Anything V2 Small as before, input size 518 instead of 364, photographs not reduced to 512 pixels first (only to 1,036, if larger).
  New mask by the same rule on the same 160 x 160 grid. The 13 geometric features are computed twice: on the 160 x 160 grid, as before, and on a
  320 x 320 grid with the same filters in pixels, which then describe details half as large.
- colour masks: (a) 'saturation': Otsu threshold of the HSV saturation after the same 5 x 5 blur, the more saturated side is the fruit;
  (b) 'clusters': k-means with two clusters on a* and b* (CIELAB) after the same blur, the cluster that covers less of the image border is the fruit.
  Both with the clean-up and the area checks of the greyscale mask (5 to 98% of the image, otherwise the whole image).
- splits, forest and tests as in Table VIII: seeds 42 and 1-4, 100 trees, corrected repeated cross-validation t-test, Holm over the contrasts of a subset."""
import argparse, os, queue, threading, time
import cv2, numpy as np, pandas as pd
from joblib import Parallel, delayed

import extra_experiments as ex
import revision2_experiments as r2
import revision10_checks as r10
from depth_utils import DATA_ROOT, DEFAULT_DEPTH_FOLDER, DepthEstimator, MAX_SAVE_SIDE, _clean_mask, load_depth, normalize_depth, to_rgb
from revision9_checks import wf1

OUT = os.path.join('outputs', 'revision12'); DEPTH518 = os.path.join(DATA_ROOT, 'dataset_depth_518'); SIZE, GRID, FINE = 518, 160, 320
FRUITS, SUBSETS = r10.FRUITS, ['all'] + r10.FRUITS; MAIN = [('mask', 'baseline'), ('colourmask', 'baseline'), ('mask', 'colourmask'), ('mask3d', 'mask')]
small_to = lambda a, n: cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
png = lambda folder, key: os.path.join(folder, os.path.splitext(key)[0] + '.png')


def save(d, name):
    os.makedirs(OUT, exist_ok=True); d.round(6).to_csv(os.path.join(OUT, name), index=False, lineterminator='\n'); print(f'\n{name}\n' + d.round(4).to_string(index=False), flush=True)


# ---------------------------------------------------------------- shared: forests on the 25 splits and on held-out fruits

def repeated(f, keep, X, subsets, jobs, **more):
    """one row per subset, split and feature set"""
    y = f.y.values; rf = ex.make_models(['Random Forest'])['Random Forest']; T = [(s, *t, m) for s in subsets for t in r10.splits(f, keep, s) for m in X]
    assert all(not set(f.group.values[t[3]]) & set(f.group.values[t[4]]) for t in T[::len(X)])
    R = Parallel(jobs, prefer='threads')(delayed(ex._fit_fold)(X[m], y, a, b, rf) for s, _, _, a, b, m in T)
    return pd.DataFrame([{**more, 'fruit': s, 'repeat': r, 'fold': k, 'mode': m, 'n_train': len(a), 'n_test': len(b), 'f1_score': q['f1_score'], 'auc_score': q['auc_score']} for (s, r, k, a, b, m), (q, _, _) in zip(T, R)])


def stored():
    """the published scores of the same 25 splits"""
    q = pd.read_csv(os.path.join('outputs', 'revision2', 'cleaned', 'repeated_per_fold.csv')); q = q[q.model == 'Random Forest']
    return pd.concat([q, pd.read_csv(os.path.join('outputs', 'revision10', 'depth_only_per_fold.csv'))])[['fruit', 'repeat', 'fold', 'mode', 'n_train', 'n_test', 'f1_score', 'auc_score']]


def tables(new, pairs, name):
    d = pd.concat([stored(), new]); rows = []
    for s in SUBSETS:
        w = d[d.fruit == s].pivot(index=['repeat', 'fold'], columns='mode', values='f1_score'); assert w.notna().all().all() and len(w) == 25
        rows += r10.contrasts(w, new[new.fruit == s][['n_train', 'n_test']].mean(), pairs, fruit=s)
    t = pd.DataFrame(rows); t['p_holm'] = t.groupby('fruit').p.transform(ex._holm); save(t, name)


def held_out(X, jobs, pairs, name):
    """leave one fruit out: weighted F1 and AUC per fruit, 95% intervals of the mean difference from 2,000 resamples of the groups (fruits fixed)"""
    f, keep, _ = r10.arms(); y, fr, g = f.y.values, f.fruit.values, f.group.values; rf = ex.make_models(['Random Forest'])['Random Forest']
    T = [(m, h, np.flatnonzero(keep & (fr != h)), np.flatnonzero(keep & (fr == h))) for m in X for h in FRUITS]; R = Parallel(jobs, prefer='threads')(delayed(ex._fit_fold)(X[m], y, a, b, rf) for m, h, a, b in T)
    o = pd.read_csv(os.path.join('outputs', 'revision2', 'lofo', 'oof.csv.gz')); o = o[o.setting == 'out-of-fruit'].pivot(index='row', columns='features', values='prob')
    for (m, h, a, b), (_, p, _) in zip(T, R):
        o.loc[b, m] = p
    o = o.sort_index(); rw = o.index.values; F, G, Y = fr[rw], g[rw], y[rw]; pos = {h: np.flatnonzero(F == h) for h in FRUITS}; C = list(o.columns); D = (o.values >= .5).astype(int)
    t = pd.DataFrame([{'features': c, **{h: wf1(Y[pos[h]], D[pos[h], j]) for h in FRUITS}} for j, c in enumerate(C)]); t['mean'] = t[FRUITS].mean(axis=1)
    t['mean_auc'] = [np.mean([ex.roc_auc_score(Y[pos[h]], o[c].values[pos[h]]) for h in FRUITS]) for c in C]; save(t, name + '.csv')
    by = {h: [pos[h][v] for v in pd.Series(np.arange(len(pos[h]))).groupby(G[pos[h]]).indices.values()] for h in FRUITS}; rng = np.random.default_rng(42); ix = {c: j for j, c in enumerate(C)}; use = sorted({ix[c] for p in pairs for c in p}); B = np.zeros((2000, len(C)))
    fast = lambda yy, p: sum((yy == k).mean() * 2 * ((yy == k) & (p == k)).sum() / max((yy == k).sum() + (p == k).sum(), 1) for k in (0, 1))
    for n in range(2000):
        for h in FRUITS:
            i = np.concatenate([by[h][k] for k in rng.integers(0, len(by[h]), len(by[h]))])
            for j in use:
                B[n, j] += fast(Y[i], D[i, j]) / 5
    v = t.set_index('features')['mean']; save(pd.DataFrame([{'a': a, 'b': b, 'diff_points': 100 * (v[a] - v[b]), 'ci95_lo': 100 * np.percentile(B[:, ix[a]] - B[:, ix[b]], 2.5), 'ci95_hi': 100 * np.percentile(B[:, ix[a]] - B[:, ix[b]], 97.5)} for a, b in pairs]), name + '_contrasts.csv')


# ---------------------------------------------------------------- depth maps at an input size of 518

def depth(device, reverse):
    """one PNG per image in the format of the published maps (long side of at most 512 pixels)"""
    import torch
    f = ex.load_folds(); keys = f.path[r2.conflict_keep(f)].sample(frac=1, random_state=42).tolist(); keys = keys[::-1] if reverse else keys
    e = DepthEstimator(input_size=SIZE, device=device); jobs, done, t0 = queue.Queue(6), 0, time.time(); it, lock = iter(keys), threading.Lock()

    def load():
        while True:
            with lock:
                k = next(it, None)
            if k is None:
                return jobs.put(None)
            if os.path.isfile(png(DEPTH518, k)):
                continue
            a = to_rgb(ex.read_image(k)); shape = a.shape[:2]; s = 2 * SIZE / max(shape)
            a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else a
            jobs.put((k, shape, e.processor(images=a, return_tensors='pt', size={'height': SIZE, 'width': SIZE})['pixel_values']))

    workers = [threading.Thread(target=load, daemon=True) for _ in range(2)]; [w.start() for w in workers]; left = len(workers)
    while left:
        q = jobs.get()
        if q is None:
            left -= 1; continue
        k, (h, w), x = q; path = png(DEPTH518, k)
        if os.path.isfile(path):
            continue
        with torch.inference_mode():
            p = e.model(pixel_values=x.to(e.device)).predicted_depth[0].float().cpu().numpy()
        s = min(1, MAX_SAVE_SIDE / max(h, w)); size = (int(round(w * s)), int(round(h * s))); p = cv2.resize(p, size, interpolation=cv2.INTER_AREA if size[0] < p.shape[1] else cv2.INTER_CUBIC)
        os.makedirs(os.path.dirname(path), exist_ok=True); ok, buf = cv2.imencode('.png', (normalize_depth(p) * 65535).astype(np.uint16)); buf.tofile(path + '.part'); os.replace(path + '.part', path); done += 1
        if done % 200 == 0:
            print(done, f'{(time.time() - t0) / done:.2f} s per image', flush=True)
    print('finished', done, flush=True)


def _depth_features(key, sam):
    from app import depth_features as geometry
    cv2.setNumThreads(1); img, small, old = r2._small(key); full = load_depth(png(DEPTH518, key)); d, fine = small_to(full, GRID), small_to(full, FINE); m, fb = r2.depth_colour_mask(small, d); m0, _ = r2.depth_colour_mask(small, old); iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
    return r2._feats_for_masks(img, [m])[0], geometry(d, m), geometry(fine, np.repeat(np.repeat(m, FINE // GRID, 0), FINE // GRID, 1)), fb, m.mean(), iou(m, m0), iou(m, sam), np.corrcoef(d.ravel(), old.ravel())[0, 1]


def depth_features(jobs):
    f = ex.load_folds(); keep = r2.conflict_keep(f); sam, sf = r2.load_sam(f); rows = np.flatnonzero(keep); missing = [k for k in f.path[keep] if not os.path.isfile(png(DEPTH518, k))]; assert not missing, f'{len(missing)} depth maps are missing'
    R = Parallel(jobs, batch_size=32, verbose=1)(delayed(_depth_features)(f.path[i], sam[i]) for i in rows); os.makedirs(OUT, exist_ok=True)
    full = lambda j: (lambda a: (a.__setitem__(rows, np.array([r[j] for r in R])), a)[1])(np.full((len(f), len(R[0][j])), np.nan))
    np.savez_compressed(os.path.join(OUT, 'depth518_features.npz'), masked=full(0), geometry=full(1), geometry_fine=full(2), paths=np.array(list(f.path), 'U'))
    pd.DataFrame([r[3:] for r in R], columns=['fallback', 'area', 'iou_mask_364', 'iou_sam', 'correlation_364']).assign(path=f.path.values[rows], fruit=f.fruit.values[rows], sam_fallback=sf[rows]).round(4).to_csv(os.path.join(OUT, 'depth518_masks.csv.gz'), index=False)


def depth_scores(jobs):
    f, keep, X = r10.arms(); c = np.load(os.path.join(OUT, 'depth518_features.npz')); assert (c['paths'] == f.path.values).all()
    X = {'mask518': c['masked'], 'mask3d518': np.hstack([c['masked'], c['geometry']]), 'mask3d518fine': np.hstack([c['masked'], c['geometry_fine']])}
    d = repeated(f, keep, X, SUBSETS, jobs); save(d, 'depth518_per_fold.csv')
    tables(d, [('mask3d518', 'mask518'), ('mask3d518fine', 'mask518'), ('mask518', 'mask'), ('mask518', 'baseline'), ('mask518', 'colourmask')], 'depth518_contrasts.csv')
    held_out(X, jobs, [('mask518', 'HC + depth mask'), ('mask518', 'HC + colour mask'), ('mask3d518', 'mask518'), ('mask3d518fine', 'mask518')], 'depth518_held_out')
    m = pd.read_csv(os.path.join(OUT, 'depth518_masks.csv.gz')); save(pd.DataFrame([{'fruit': s, 'images': len(q), 'fallback': q.fallback.mean(), 'median_area': q.area[~q.fallback].median(), 'median_iou_mask_364': q.iou_mask_364.median(), 'median_iou_sam': q.iou_sam[~q.sam_fallback & ~q.fallback].median(), 'median_correlation_364': q.correlation_364.median()} for s, q in [('all', m)] + list(m.groupby('fruit'))]), 'depth518_masks.csv')


# ---------------------------------------------------------------- masks from colour alone

def checked(mask):
    m = _clean_mask(mask); return (m, False) if .05 <= m.mean() <= .98 else (np.ones(mask.shape, bool), True)


def saturation_mask(small):
    s = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[..., 1], (5, 5), 0); return checked(cv2.threshold(s, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1].astype(bool))


def cluster_mask(small):
    ab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_RGB2LAB)[..., 1:].reshape(-1, 2).astype(np.float32); cv2.setRNGSeed(42)
    lab = cv2.kmeans(ab, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, .1), 3, cv2.KMEANS_PP_CENTERS)[1].reshape(small.shape[:2]).astype(bool)
    return checked(lab if np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]).mean() < .5 else ~lab)


COLOUR = {'saturation': saturation_mask, 'clusters': cluster_mask}


def _colour_features(key, sam):
    cv2.setNumThreads(1); img, small, _ = r2._small(key, with_depth=False); M = [COLOUR[n](small) for n in COLOUR]; X = r2._feats_for_masks(img, [m for m, _ in M])
    return (*X, *[v for m, fb in M for v in (fb, m.mean(), (m & sam).sum() / max((m | sam).sum(), 1))])


def colour_features(jobs):
    f = ex.load_folds(); sam, sf = r2.load_sam(f); R = Parallel(jobs, batch_size=32, verbose=1)(delayed(_colour_features)(k, sam[i]) for i, k in enumerate(f.path)); os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, 'colour_features.npz'), saturation=np.array([r[0] for r in R]), clusters=np.array([r[1] for r in R]), paths=np.array(list(f.path), 'U'))
    pd.DataFrame([r[2:] for r in R], columns=[f'{v}_{n}' for n in COLOUR for v in ('fallback', 'area', 'iou_sam')]).assign(path=f.path, sam_fallback=sf).round(4).to_csv(os.path.join(OUT, 'colour_masks.csv.gz'), index=False)


def colour_scores(jobs):
    f, keep, X = r10.arms(); c = np.load(os.path.join(OUT, 'colour_features.npz')); assert (c['paths'] == f.path.values).all(); X = {n: c[n] for n in COLOUR}
    d = repeated(f, keep, X, SUBSETS, jobs); save(d, 'colour_per_fold.csv')
    tables(d, [(a, b) for a in COLOUR for b in ('baseline', 'colourmask')] + [(a, b) for b in COLOUR for a in ('mask', 'depthonly', 'sammask')], 'colour_contrasts.csv')
    held_out(X, jobs, [(a, b) for a in COLOUR for b in ('HC', 'HC + colour mask')] + [(a, b) for b in COLOUR for a in ('HC + depth mask', 'HC + SAM mask')], 'colour_held_out'); colour_masks(f, keep)


def colour_masks(f=None, keep=None):
    import json
    from mask_annotation import iou, rasterise, read_rgb
    if f is None:
        f, keep, _ = r10.arms()
    m = pd.read_csv(os.path.join(OUT, 'colour_masks.csv.gz')); assert (m.path == f.path).all(); m['fruit'] = f.fruit; m = m[keep]; A = json.load(open(os.path.join('outputs', 'annotation', 'annotations.json'), encoding='utf-8')); M = []
    for key, polys in A.items():
        if polys:
            gt = rasterise(polys, GRID); small = small_to(read_rgb(key), GRID); M.append({'fruit': key.split('/')[0].split()[1], 'greyscale': iou(r2.depth_colour_mask(small, None)[0], gt), **{n: iou(COLOUR[n](small)[0], gt) for n in COLOUR}})
    M = pd.DataFrame(M); rows = []
    for s in SUBSETS:
        g, h = (m, M) if s == 'all' else (m[m.fruit == s], M[M.fruit == s]); v = g[~g.sam_fallback]
        rows += [{'fruit': s, 'mask': n, 'images': len(g), 'fallback': g[f'fallback_{n}'].mean(), 'median_area': g[f'area_{n}'][~g[f'fallback_{n}']].median(), 'median_iou_sam': v[f'iou_sam_{n}'][~v[f'fallback_{n}']].median(), 'manual_n': len(h), 'median_iou_manual': h[n].median() if len(h) else np.nan, 'median_iou_manual_greyscale': h.greyscale.median() if len(h) else np.nan} for n in COLOUR]
    save(pd.DataFrame(rows), 'colour_masks.csv')


def held_out_seeds(jobs):
    """leave one fruit out with 20 random seeds of the forest for every mask; the other held-out tests train one forest (seed 42)"""
    f, keep, X = r10.arms(depth_only=True, more=True); X.pop('dinov2'); y, fr = f.y.values, f.fruit.values; load = lambda n: np.load(os.path.join(OUT, n)); c, d = load('colour_features.npz'), load('depth518_features.npz'); rf = ex.make_models(['Random Forest'])['Random Forest']
    X = {**X, **{n: c[n] for n in COLOUR}, 'mask518': d['masked'], 'mask3d518': np.hstack([d['masked'], d['geometry']]), 'mask3d518fine': np.hstack([d['masked'], d['geometry_fine']])}
    T = [(m, h, s, np.flatnonzero(keep & (fr != h)), np.flatnonzero(keep & (fr == h))) for s in [42, *range(1, 20)] for m in X for h in FRUITS]
    R = Parallel(jobs, prefer='threads')(delayed(ex._fit_fold)(X[m], y, a, b, ex.clone(rf).set_params(random_state=s)) for m, h, s, a, b in T)
    t = pd.DataFrame([{'seed': s, 'mode': m, 'fruit': h, 'f1_score': wf1(y[b], (p >= .5).astype(int)), 'auc_score': q['auc_score']} for (m, h, s, a, b), (q, p, _) in zip(T, R)]); save(t, 'held_out_seeds.csv')
    D = np.zeros((len(X), 20, len(f)), bool); M, S = list(X), [42, *range(1, 20)]
    for (m, h, s, a, b), (_, p, _) in zip(T, R):
        D[M.index(m), S.index(s), b] = p >= .5
    np.savez_compressed(os.path.join(OUT, 'held_out_seeds_decisions.npz'), decisions=np.packbits(D, axis=-1), modes=np.array(M, 'U'), seeds=np.array(S), rows=len(f)); held_out_seeds_table()


SEED_PAIRS = [('mask', 'baseline'), ('colourmask', 'baseline'), ('mask', 'colourmask'), ('mask', 'saturation'), ('mask', 'clusters'), ('mask', 'sammask'), ('depthonly', 'mask'), ('mask518', 'mask'), ('mask3d', 'mask'), ('mask3d518', 'mask518'), ('mask3d518fine', 'mask518')]


def held_out_seeds_table():
    """differences of the mean F1, averaged over the 20 forests; 95% intervals from the group resamples of held_out()"""
    f = ex.load_folds(); keep = r2.conflict_keep(f); z = np.load(os.path.join(OUT, 'held_out_seeds_decisions.npz')); D = np.unpackbits(z['decisions'], axis=-1, count=int(z['rows'])).astype(bool); M = list(z['modes']); y, fr = f.y.values, f.fruit.values; C = {}
    for h in FRUITS:
        r = np.flatnonzero(keep & (fr == h)); g = pd.factorize(f.group.values[r], sort=True)[0]; G = np.zeros((g.max() + 1, len(r)), np.float32); G[g, np.arange(len(r))] = 1; d = D[:, :, r].reshape(-1, len(r)).T; C[h] = [(G @ (y[r] == k), G @ ((d == k) & (y[r] == k)[:, None]), G @ (d == k)) for k in (0, 1)]

    def score(h, w):
        n = sum(w @ c[0] for c in C[h]); return sum((w @ c[0] / n)[:, None] * 2 * (w @ c[1]) / np.maximum((w @ c[0])[:, None] + w @ c[2], 1) for c in C[h]).reshape(len(w), len(M), -1)
    size = {h: len(C[h][0][0]) for h in FRUITS}; rng = np.random.default_rng(42); W = {h: np.zeros((2000, size[h]), np.float32) for h in FRUITS}
    for n in range(2000):
        for h in FRUITS:
            W[h][n] = np.bincount(rng.integers(0, size[h], size[h]), minlength=size[h])
    V = {h: score(h, np.ones((1, size[h]), np.float32))[0] for h in FRUITS}; B = sum(score(h, W[h]) for h in FRUITS) / 5; mean = sum(V.values()) / 5
    save(pd.DataFrame([{'mode': m, **{h: V[h][j].mean() for h in FRUITS}, 'mean': mean[j].mean(), 'sd_of_mean': mean[j].std(ddof=1)} for j, m in enumerate(M)]), 'held_out_seeds_scores.csv'); rows = []
    for a, b in SEED_PAIRS:
        i, j = M.index(a), M.index(b); v, q = 100 * (mean[i] - mean[j]), 100 * (B[:, i].mean(1) - B[:, j].mean(1)); one = 100 * (B[:, i, 0] - B[:, j, 0]); lo, hi = np.percentile(q, [2.5, 97.5]); l1, h1 = np.percentile(one, [2.5, 97.5])
        rows.append({'a': a, 'b': b, **{h: 100 * (V[h][i] - V[h][j]).mean() for h in FRUITS}, 'mean': v.mean(), 'ci95_lo': lo, 'ci95_hi': hi, 'sd': v.std(ddof=1), 'lowest': v.min(), 'highest': v.max(), 'positive': (v > 0).sum(), 'seed42': v[0], 'seed42_lo': l1, 'seed42_hi': h1})
    save(pd.DataFrame(rows), 'held_out_seeds_contrasts.csv')


def external_seeds(jobs):
    """external durian test (primary set of revision6_durian.py) with 20 random seeds of the forest; 95% intervals of the mean over the forests from the same group resamples"""
    f, keep, X = r10.arms(); R6 = os.path.join('outputs', 'revision6'); c = np.load(os.path.join(R6, 'external_features.npz')); P = pd.read_csv(os.path.join(R6, 'external_predictions.csv')); assert (c['names'] == P.file.values).all(); tr = np.flatnonzero(keep & (f.fruit == 'durian').values); r = np.flatnonzero(~P.same_shoot.values.astype(bool)); y = P.y.values[r]
    M = ['baseline', 'colourmask', 'mask', 'mask3d']; cut = dict(zip(M, (slice(0, 29), slice(29, 58), slice(58, 87), slice(87, 129)))); S = [42, *range(1, 20)]; rf = ex.make_models(['Random Forest'])['Random Forest']; n = len(tr); Y = np.concatenate([f.y.values[tr], y])
    fit = lambda m, s: ex._fit_fold(np.vstack([X[m][tr], c['X'][r][:, cut[m]]]), Y, np.arange(n), np.arange(n, n + len(r)), ex.clone(rf).set_params(random_state=s))[1]; T = [(m, s) for m in M for s in S]
    Q = np.array(Parallel(jobs, prefer='threads')(delayed(fit)(*t) for t in T)).reshape(len(M), len(S), -1); assert all(np.abs(Q[i, 0] - P[m].values[r]).max() < 1e-9 for i, m in enumerate(M)), 'seed 42 must give the stored predictions'
    by = list(pd.Series(np.arange(len(r))).groupby(P.group.values[r]).indices.values()); rng = np.random.default_rng(42); I = [np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))]) for _ in range(2000)]; I.insert(0, np.arange(len(r)))

    def auc(v, yy):  # mean rank of the positive class for all forests at once
        from scipy.stats import rankdata
        k = rankdata(v, axis=-1)[..., yy == 1].sum(-1); a = (yy == 1).sum(); return (k - a * (a + 1) / 2) / (a * (len(yy) - a))
    B = {'auc': np.array(Parallel(jobs)(delayed(auc)(Q[..., i], y[i]) for i in I)), 'f1': np.array([[[wf1(y[i], (v[i] >= .5).astype(int)) for v in q] for q in Q] for i in I])}; rows = []
    for k, b in B.items():
        for i, m in enumerate(M):
            rows.append({'metric': k, 'a': m, 'b': '', 'value': b[0, i].mean(), 'ci95_lo': np.percentile(b[1:, i].mean(1), 2.5), 'ci95_hi': np.percentile(b[1:, i].mean(1), 97.5), 'sd': b[0, i].std(ddof=1), 'seed42': b[0, i, 0]})
        for a, e in [('mask', 'colourmask'), ('mask3d', 'mask'), ('mask', 'baseline'), ('colourmask', 'baseline')]:
            v = 100 * (b[:, M.index(a)] - b[:, M.index(e)]); rows.append({'metric': k, 'a': a, 'b': e, 'value': v[0].mean(), 'ci95_lo': np.percentile(v[1:].mean(1), 2.5), 'ci95_hi': np.percentile(v[1:].mean(1), 97.5), 'sd': v[0].std(ddof=1), 'seed42': v[0, 0], 'positive': (v[0] > 0).sum()})
    save(pd.DataFrame(rows), 'external_seeds.csv')


# ---------------------------------------------------------------- limits of the grouping rule and of the cleaning rule

def regroup(f, limit):
    """the groups of revision8_groups.py with another number of agreeing matches"""
    import revision8_groups as g8
    row = pd.Series(np.arange(len(f)), index=f.path); A, B = [], []

    def same(keys, rows):
        s = pd.DataFrame({'k': np.asarray(keys), 'r': np.asarray(rows)}); A.append(s.r.values); B.append(s.groupby('k').r.transform('min').values)
    for fruit in g8.FRUITS:
        z = np.load(os.path.join(g8.PAIRS, f'{fruit}.npz')); i = row[z['paths']].values; p = z['pairs'][g8.accepted(z['matches'], limit)]; A.append(i[p[:, 0]]); B.append(i[p[:, 1]]); same(f.dhash.values[i].astype(str), i)
    b = pd.read_csv(os.path.join('outputs', 'revision8', 'banana_fruit_id.csv')); same(b.fruit, row[b.path].values)
    d = pd.read_csv(os.path.join('outputs', 'revision6', 'durian_source.csv')); same(d.duriandb_file.str.split('/').str[-1].str.split('.rf.').str[0], row[d.path].values)
    g = f.copy(); g['group'] = g8.components(len(f), np.concatenate(A), np.concatenate(B)); return g


def summary(d, by, name):
    rows = []
    for n, q in d.groupby(by, sort=False):
        rows += r10.contrasts(q.pivot(index=['repeat', 'fold'], columns='mode', values='f1_score'), q[['n_train', 'n_test']].mean(), MAIN, **{by: n})
    t = pd.DataFrame(rows); t['p_holm'] = t.groupby(by, sort=False).p.transform(ex._holm); save(t, name)


def limits(jobs):
    f, keep, X = r10.arms(); assert (pd.factorize(regroup(f, 12).group)[0] == pd.factorize(f.group)[0]).all(), 'a limit of 12 must give the published groups'; q = stored(); R, rows = [], []
    for n in (8, 10, 12, 15, 20):
        g = regroup(f, n); size = g.group[keep].value_counts(); d = q[(q.fruit == 'all') & q['mode'].isin(X)].assign(limit=n) if n == 12 else repeated(g, keep, X, ['all'], jobs, limit=n); R.append(d)
        rows.append({'limit': n, 'groups': len(size), 'largest': size.max(), **{m: d[d['mode'] == m].f1_score.mean() for m in X}, **{f'sd_{m}': d[d['mode'] == m].f1_score.std() for m in X}}); print(rows[-1], flush=True)
    d = pd.concat(R); save(d[['limit', 'repeat', 'fold', 'mode', 'n_train', 'n_test', 'f1_score', 'auc_score']], 'limits_per_fold.csv'); save(pd.DataFrame(rows), 'limits_scores.csv'); summary(d, 'limit', 'limits_contrasts.csv')


def remaining(jobs):
    f, keep, X = r10.arms(); c = pd.read_csv(os.path.join('outputs', 'revision8', 'residual_conflict_images.csv')); out = f.path.isin(c[c.fruit.isin(['durian', 'papaya'])].path).values; assert (out & keep).sum() == 166
    d = repeated(f, keep & ~out, X, ['all', 'durian', 'papaya'], jobs); save(d, 'remaining_per_fold.csv'); q = stored(); q = q[q['mode'].isin(X)]
    save(pd.concat([d.assign(images='without 166'), q.assign(images='all')]).query("fruit in ['all', 'durian', 'papaya']").groupby(['fruit', 'images', 'mode'], as_index=False)[['f1_score', 'auc_score']].mean(), 'remaining_scores.csv'); summary(d, 'fruit', 'remaining_contrasts.csv')


def conflicts(fruit):
    """every ripe/unripe pair of one fruit with a hash distance of at most 12 bits and a grey-level difference below 8 (64 x 64 pixels, best of eight flips and rotations)"""
    f = ex.load_folds(); y = f.y.values; r = np.flatnonzero((f.fruit == fruit).values); a, b = r[y[r] == 0], r[y[r] == 1]; h = np.array([int(v, 16) for v in f.dhash.values], np.uint64); P = []
    grey = dict(zip(r, Parallel(4, prefer='threads')(delayed(lambda k: small_to(cv2.cvtColor(to_rgb(ex.read_image(k)), cv2.COLOR_RGB2GRAY), 64).astype(np.float32))(f.path[i]) for i in r))); pop = lambda x: np.bitwise_count(x)
    turns = lambda z: np.array([np.rot90(q, k) for q in (z, z[:, ::-1]) for k in range(4)]); coarse = lambda z, n: z.reshape(*z.shape[:-2], n, 64 // n, n, 64 // n).mean((-3, -1)); V = np.array([turns(grey[j]) for j in b]); V16 = coarse(V, 16).reshape(len(b), 8, -1)

    def one(i):
        j = np.flatnonzero(pop(h[i] ^ h[b]) <= 12); g = grey[i]; j = j[np.abs(V16[j] - coarse(g, 16).ravel()).mean(2).min(1) < 8]  # a mean over blocks is a lower bound of the difference
        return [(i, b[k], int(pop(h[i] ^ h[b[k]])), float(np.abs(V[k] - g).mean((1, 2)).min())) for k in j]
    P = [p for q in Parallel(4, prefer='threads')(delayed(one)(i) for i in a) for p in q]; d = pd.DataFrame(P, columns=['i', 'j', 'hash_distance', 'grey_difference']); d = d[d.grey_difference < 8]
    got = {f.path[k] for k in d[(d.hash_distance <= 6) & (d.grey_difference < 5)][['i', 'j']].values.ravel()}; want = {p for p in pd.read_csv(r8_conflicts()).path if p.split('/')[0].endswith(fruit)}; assert got == want or fruit == 'banana', (fruit, len(got), len(want))  # banana was excluded from the rule after inspection
    d = d[(d.hash_distance <= 6) & (d.grey_difference < 5)] if fruit == 'banana' else d
    os.makedirs(OUT, exist_ok=True); d.assign(fruit=fruit, ripe=f.path.values[d.i], unripe=f.path.values[d.j])[['fruit', 'ripe', 'unripe', 'hash_distance', 'grey_difference']].round(3).to_csv(os.path.join(OUT, f'conflict_pairs_{fruit}.csv'), index=False, lineterminator='\n'); print(fruit, len(d), 'pairs;', f'{len(got)} images meet the rule but were not removed' if fruit == 'banana' else f'the published list is reproduced: {len(got)}', flush=True)


r8_conflicts = lambda: os.path.join('outputs', 'extra', 'leakage', 'label_conflict_images.csv')


def conflict_table():
    d = pd.concat([pd.read_csv(os.path.join(OUT, f'conflict_pairs_{x}.csv')) for x in ('durian', 'guava', 'mango', 'papaya')]); n = lambda q: len(set(q.ripe) | set(q.unripe)); rows = []
    for a, b in [(k, 5) for k in (0, 2, 4, 6, 8, 10, 12)] + [(6, k) for k in (2, 3, 4, 6, 7, 8)]:
        q = d[(d.hash_distance <= a) & (d.grey_difference < b)]; rows.append({'hash_limit': a, 'grey_limit': b, 'images': n(q), **{x: n(q[q.fruit == x]) for x in ('durian', 'guava', 'mango', 'papaya')}})
    save(pd.DataFrame(rows), 'conflict_limits.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('what'); p.add_argument('--jobs', type=int, default=6); p.add_argument('--device'); p.add_argument('--reverse', action='store_true'); p.add_argument('--fruit'); a = p.parse_args(); os.makedirs(OUT, exist_ok=True)
    if a.what == 'depth':
        depth(a.device, a.reverse)
    elif a.what == 'conflicts':
        conflicts(a.fruit)
    elif a.what in ('conflict_table', 'colour_masks', 'held_out_seeds_table'):
        globals()[a.what]()
    else:
        {'depth_features': depth_features, 'depth_scores': depth_scores, 'colour_features': colour_features, 'colour_scores': colour_scores, 'held_out_seeds': held_out_seeds, 'external_seeds': external_seeds, 'limits': limits, 'remaining': remaining}[a.what](a.jobs)
