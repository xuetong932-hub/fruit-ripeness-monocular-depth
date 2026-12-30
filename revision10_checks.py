"""Three controls for the mask, the durian labels and the remaining related photographs (random forest, cleaned data unless stated).

  python revision10_checks.py depth_features          # 29 features inside the near region of the depth map alone (step 3 of the mask skipped)
  python revision10_checks.py depth_only              # this mask against the four feature sets: 25 splits, held-out fruits, overlap with manual and SAM masks
  python revision10_checks.py source_labels           # durian images with the labels of their source only
  python revision10_checks.py unrelated               # main folds, scored on the test images without a related photograph in another fold
Options: --jobs 6. Output: outputs/revision10/."""
import argparse, glob, json, os, sys
import cv2, numpy as np, pandas as pd
from joblib import Parallel, delayed

import extra_experiments as ex
import revision2_experiments as r2
import revision8_residual as r8
from revision9_checks import corrected, fit_predict, wf1

OUT = os.path.join('outputs', 'revision10'); FRUITS = ['banana', 'durian', 'guava', 'mango', 'papaya']; SEEDS = [42, 1, 2, 3, 4]
NAMES = ['baseline', 'colourmask', 'mask', 'mask3d']


def save(d, name):
    os.makedirs(OUT, exist_ok=True); d.round(6).to_csv(os.path.join(OUT, name), index=False, lineterminator='\n'); print(f'\n{name}\n' + d.round(4).to_string(index=False), flush=True)


def arms(depth_only=False, more=False):
    f = ex.load_folds(); X = {m: ex.load_cached(m, f) for m in ('baseline', 'mask', 'mask3d')}
    X['colourmask'] = np.load(os.path.join('outputs', 'revision2', 'colourmask', 'colourmask_features.npz'))['X']
    if depth_only:
        c = np.load(os.path.join(OUT, 'depth_only_features.npz')); assert (c['paths'] == f.path.values).all(); X['depthonly'] = c['X']
    if more:
        X['sammask'] = np.load(os.path.join('outputs', 'extra', 'sammask', 'sam_features.npz'))['X']; X['dinov2'] = np.load(os.path.join('outputs', 'extra', 'dinov2', 'dinov2_small_features.npz'))['X']
    return f, r2.conflict_keep(f), X


# ---------------------------------------------------------------- mask from depth alone

def near_region(small, ds):
    """the depth-assisted mask without step 3 (no intersection with the greyscale region); same separability, clean-up and area checks"""
    return r2.depth_colour_mask(small, ds, overlap=np.inf)


def _features(key, sam):
    cv2.setNumThreads(1); img, small, ds = r2._small(key); d, fd = near_region(small, ds); m, fm = r2.depth_colour_mask(small, ds); iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
    return r2._feats_for_masks(img, [d])[0], fd, fm, d.mean(), m.mean(), iou(d, m), iou(d, sam), iou(m, sam)


def depth_features(jobs):
    f = ex.load_folds(); sam, sf = r2.load_sam(f); os.makedirs(OUT, exist_ok=True)
    R = Parallel(n_jobs=jobs, batch_size=64, verbose=1)(delayed(_features)(k, sam[i]) for i, k in enumerate(f.path))
    np.savez_compressed(os.path.join(OUT, 'depth_only_features.npz'), X=np.array([r[0] for r in R]), paths=np.array(list(f.path), 'U'))
    pd.DataFrame([r[1:] for r in R], columns='fallback_depth_only fallback_mask area_depth_only area_mask iou_between iou_depth_only_sam iou_mask_sam'.split()).assign(path=f.path, sam_fallback=sf).round(4).to_csv(os.path.join(OUT, 'depth_only_masks.csv.gz'), index=False)


def splits(f, keep, subset):
    idx, _ = ex.subset_rows(f, subset); idx = idx[keep[idx]]
    for r, s in enumerate(SEEDS):
        k = ex.grouped_folds(f, idx, s)
        for i in range(5):
            yield r, i, idx[k != i], idx[k == i]


def contrasts(w, n, pairs, **more):
    """w: rows = repeat, fold; columns = feature sets; corrected repeated t-test, 90% CI and TOST for +-1 point"""
    rows = []
    for a, b in pairs:
        d = w[a] - w[b]; _, p = ex.corrected_repeated_t(d, *n); pe, lo, hi = r2.tost(d, *n, .01)
        rows.append({**more, 'a': a, 'b': b, 'f1_a': w[a].mean(), 'f1_b': w[b].mean(), 'diff_points': 100 * d.mean(), 'ci90_lo': 100 * lo, 'ci90_hi': 100 * hi, 'positive': int((d > 0).sum()), 'p': p, 'p_tost': pe})
    return rows


def depth_only(jobs):
    f, keep, X = arms(True); y = f.y.values; rf = ex.make_models(['Random Forest'])['Random Forest']
    q = pd.read_csv(os.path.join('outputs', 'revision2', 'cleaned', 'repeated_per_fold.csv')); q = q[q.model == 'Random Forest']; T = [(s, *t) for s in ['all'] + FRUITS for t in splits(f, keep, s)]
    T += [('check', *t) for t in list(splits(f, keep, 'papaya'))[:3]]   # one published arm again: must give the stored scores
    R = Parallel(jobs, prefer='threads', verbose=1)(delayed(ex._fit_fold)(X['mask' if s == 'check' else 'depthonly'], y, a, b, rf) for s, _, _, a, b in T); new = []
    for (s, r, k, a, b), (m, _, _) in zip(T, R):
        if s == 'check':
            o = q[(q.fruit == 'papaya') & (q['mode'] == 'mask') & (q.repeat == r) & (q.fold == k)].f1_score.iloc[0]; assert abs(o - m['f1_score']) < 1e-9, (o, m); continue
        new.append({'fruit': s, 'repeat': r, 'fold': k, 'mode': 'depthonly', 'n_train': len(a), 'n_test': len(b), 'f1_score': m['f1_score'], 'auc_score': m['auc_score']})
    new = pd.DataFrame(new); save(new, 'depth_only_per_fold.csv'); rows = []; P = [('depthonly', 'baseline'), ('depthonly', 'colourmask'), ('depthonly', 'mask'), ('sammask', 'depthonly')]
    for s in ['all'] + FRUITS:
        w = pd.concat([q[q.fruit == s], new[new.fruit == s]]).pivot(index=['repeat', 'fold'], columns='mode', values='f1_score'); assert w.notna().all().all()
        rows += contrasts(w, new[new.fruit == s][['n_train', 'n_test']].mean(), P, fruit=s)
    d = pd.DataFrame(rows); d['p_holm'] = d.groupby('fruit').p.transform(ex._holm); save(d, 'depth_only_contrasts.csv')
    # main folds and held-out fruits; pooled scores with probability >= 0.5, as in Tables IX and X
    fr, g = f.fruit.values, f.group.values; T = [(m, h, np.flatnonzero(keep & (fr != h)), np.flatnonzero(keep & (fr == h))) for m in ('depthonly',) for h in FRUITS]
    R = Parallel(jobs, prefer='threads')(delayed(ex._fit_fold)(X[m], y, a, b, rf) for m, h, a, b in T)
    o = pd.read_csv(os.path.join('outputs', 'revision2', 'lofo', 'oof.csv.gz')); o = o[o.setting == 'out-of-fruit'].pivot(index='row', columns='features', values='prob'); o['depth alone'] = np.nan
    for (m, h, a, b), (_, p, _) in zip(T, R):
        o.loc[b, 'depth alone'] = p
    o = o.sort_index(); rw = o.index.values; F, G, Y = fr[rw], g[rw], y[rw]; pos = {h: np.flatnonzero(F == h) for h in FRUITS}; C = list(o.columns); D = (o.values >= .5).astype(int)
    score = lambda j, i: wf1(Y[i], D[i, j]); rows = [{'features': c, **{h: score(j, pos[h]) for h in FRUITS}} for j, c in enumerate(C)]
    t = pd.DataFrame(rows); t['mean'] = t[FRUITS].mean(axis=1); t['mean_auc'] = [np.mean([ex.roc_auc_score(Y[pos[h]], o[c].values[pos[h]]) for h in FRUITS]) for c in C]; save(t, 'depth_only_held_out.csv')
    rng = np.random.default_rng(42); by = {h: [pos[h][v] for v in pd.Series(np.arange(len(pos[h]))).groupby(G[pos[h]]).indices.values()] for h in FRUITS}
    fast = lambda yy, p: sum((yy == k).mean() * 2 * ((yy == k) & (p == k)).sum() / max((yy == k).sum() + (p == k).sum(), 1) for k in (0, 1)); B = np.zeros((2000, len(C)))
    for n in range(2000):
        for h in FRUITS:
            i = np.concatenate([by[h][k] for k in rng.integers(0, len(by[h]), len(by[h]))]); B[n] += [fast(Y[i], D[i, j]) / 5 for j in range(len(C))]
    v = t.set_index('features')['mean']; ix = {c: j for j, c in enumerate(C)}
    save(pd.DataFrame([{'a': 'depth alone', 'b': b, 'diff_points': 100 * (v['depth alone'] - v[b]), 'ci95_lo': 100 * np.percentile(B[:, ix['depth alone']] - B[:, ix[b]], 2.5), 'ci95_hi': 100 * np.percentile(B[:, ix['depth alone']] - B[:, ix[b]], 97.5)} for b in ('HC', 'HC + colour mask', 'HC + depth mask', 'HC + SAM mask')]), 'depth_only_held_out_contrasts.csv')
    masks(f, keep)


def masks(f=None, keep=None):
    """how often step 3 changes the mask, and the overlap of the masks with the SAM masks and with the manual masks"""
    if f is None:
        f, keep, _ = arms()
    m = pd.read_csv(os.path.join(OUT, 'depth_only_masks.csv.gz')); assert (m.path == f.path).all(); m['fruit'] = f.fruit; m = m[keep]; rows = []
    from depth_utils import DEFAULT_DEPTH_FOLDER, load_depth
    from mask_annotation import iou, rasterise, read_rgb
    A = json.load(open(os.path.join('outputs', 'annotation', 'annotations.json'), encoding='utf-8')); M = []
    for key, polys in A.items():
        if polys:
            gt = rasterise(polys, 160); img = cv2.resize(read_rgb(key), (160, 160), interpolation=cv2.INTER_AREA); ds = cv2.resize(load_depth(os.path.join(DEFAULT_DEPTH_FOLDER, os.path.splitext(key)[0] + '.png')), (160, 160), interpolation=cv2.INTER_AREA)
            M.append({'fruit': key.split('/')[0].split()[1], 'depth_only': iou(near_region(img, ds)[0], gt), 'mask': iou(r2.depth_colour_mask(img, ds)[0], gt)})
    M = pd.DataFrame(M); old = pd.read_csv(os.path.join('outputs', 'annotation', 'iou_vs_manual.csv')); assert np.allclose(M['mask'], old.iou_depth), 'manual masks'
    for s in ['all'] + FRUITS:
        g = m if s == 'all' else m[m.fruit == s]; b = ~(g.fallback_depth_only & g.fallback_mask); v = g[~g.sam_fallback]; h = M if s == 'all' else M[M.fruit == s]
        rows.append({'fruit': s, 'images': len(g), 'changed_by_step3': (g.iou_between < .95).mean(), 'fallback_depth_only': g.fallback_depth_only.mean(), 'fallback_mask': g.fallback_mask.mean(), 'median_area_depth_only': g.area_depth_only[~g.fallback_depth_only].median(), 'median_area_mask': g.area_mask[~g.fallback_mask].median(),
                     'median_iou_sam_depth_only': v.iou_depth_only_sam[~v.fallback_depth_only].median(), 'median_iou_sam_mask': v.iou_mask_sam[~v.fallback_mask].median(), 'median_iou_sam_mask_all_images': g.iou_mask_sam.median(), 'manual_n': len(h), 'median_iou_manual_depth_only': h.depth_only.median() if len(h) else np.nan, 'median_iou_manual_mask': h['mask'].median() if len(h) else np.nan})
    save(pd.DataFrame(rows), 'depth_only_masks.csv')


# ---------------------------------------------------------------- durian with the labels of the source only

def conflicts(f, rows, y, ham=6, limit=5):
    """images of these rows whose photograph also occurs with the opposite label: perceptual hashes within 6 bits and a mean absolute grey difference below 5 at 64 x 64 (best of eight flips and rotations)"""
    h = np.array([int(v, 16) for v in f.dhash.values[rows]], np.uint64); a, b = np.flatnonzero(y[rows] == 0), np.flatnonzero(y[rows] == 1); pop = np.array([bin(i).count('1') for i in range(65536)], np.uint8); P = []
    for i in a:
        x = h[i] ^ h[b]; c = sum(pop[((x >> np.uint64(s)) & np.uint64(65535)).astype(int)].astype(int) for s in (0, 16, 32, 48)); P += [(rows[i], rows[j]) for j in b[c <= ham]]
    small = {i: cv2.resize(cv2.cvtColor(ex.to_rgb(ex.read_image(f.path[i])), cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) for i in {k for p in P for k in p}}
    best = lambda p, q: min(np.abs(p - np.rot90(z, k)).mean() for z in (q, q[:, ::-1]) for k in range(4)); hit = [(i, j) for i, j in P if best(small[i], small[j]) < limit]
    print(len(P), 'pairs with similar hashes,', len(hit), 'confirmed'); return {k for p in hit for k in p}


def source_labels(jobs, only=()):
    f, keep, X = arms(); y0 = f.y.values; src = pd.read_csv(os.path.join('outputs', 'revision6', 'durian_source.csv')).set_index('path').reindex(f.path).reset_index(); du = (f.fruit == 'durian').values
    ours = conflicts(f, np.flatnonzero(du), y0); assert ours == set(np.flatnonzero(du & ~keep)), 'the published conflicts are not reproduced'
    lab = src.original_label.map({'mature': 0, 'immature': 1}); has = lab.notna().values & du; y = y0.copy(); y[has] = lab[has].astype(int); g = f.copy(); g['y'] = y; g['stratum'] = np.where(du, np.where(y == 0, 'durian_ripe', 'durian_unripe'), f.stratum)
    left = conflicts(f, np.flatnonzero(has), y); c = np.zeros(len(f), bool); c[list(left)] = True; v2 = (src.export == 'v2').values
    save(pd.DataFrame([{'images': 'durian, published', 'n': du.sum(), 'ripe': (du & (y0 == 0)).sum(), 'unripe': (du & (y0 == 1)).sum()}, {'images': 'durian with one source label', 'n': has.sum(), 'ripe': (has & (y == 0)).sum(), 'unripe': (has & (y == 1)).sum()},
                       {'images': 'of these from version 2', 'n': (has & v2).sum(), 'ripe': (has & v2 & (y == 0)).sum(), 'unripe': (has & v2 & (y == 1)).sum()}, {'images': 'label changed against ours', 'n': (has & (y != y0)).sum(), 'ripe': (has & (y != y0) & (y == 0)).sum(), 'unripe': (has & (y != y0) & (y == 1)).sum()},
                       {'images': 'conflicts among source labels', 'n': c.sum(), 'ripe': (c & (y == 0)).sum(), 'unripe': (c & (y == 1)).sum()}]), 'source_labels_counts.csv')
    # label set, images, labels, table with the strata, subsets; the published labels are scored for comparison on durian alone
    rf = ex.make_models(['Random Forest'])['Random Forest']; K = [('source labels', (~du & keep) | has, y, g, ('durian', 'all')), ('published labels, same images', has, y0, f, ('durian',)), ('published labels, all durian images', du, y0, f, ('durian',))]
    if c.any():
        K.append(('source labels, conflicts removed', (~du & keep) | (has & ~c), y, g, ('durian', 'all')))
    T = [(n, s, r, k, m, a, b, l) for n, u, l, t, S in K if not only or n in only for s in S for r, k, a, b in splits(t, u, s) for m in NAMES]; assert all(not set(g.group.values[t[5]]) & set(g.group.values[t[6]]) for t in T[::40])
    R = Parallel(jobs, prefer='threads', verbose=1)(delayed(ex._fit_fold)(X[m], l, a, b, rf) for *_, m, a, b, l in T)
    d = pd.DataFrame([{'labels': n, 'fruit': s, 'repeat': r, 'fold': k, 'mode': m, 'n_train': len(a), 'n_test': len(b), 'f1_score': q['f1_score'], 'auc_score': q['auc_score'], 'f1_durian_part': wf1(l[b][du[b]], p[du[b]] >= .5)} for (n, s, r, k, m, a, b, l), (q, p, _) in zip(T, R)])
    if only:
        return d.round(6)
    os.makedirs(OUT, exist_ok=True); d.round(6).to_csv(os.path.join(OUT, 'source_labels_per_fold.csv'), index=False, lineterminator='\n'); source_tables(d); held_out_source(jobs, X, y, has, du, keep, rf)


def source_tables(d):
    save(d.groupby(['labels', 'fruit', 'mode'], as_index=False)[['f1_score', 'auc_score', 'f1_durian_part']].mean(), 'source_labels_scores.csv'); rows = []
    for (n, s), q in d.groupby(['labels', 'fruit']):
        rows += contrasts(q.pivot(index=['repeat', 'fold'], columns='mode', values='f1_score'), q[['n_train', 'n_test']].mean(), [('mask', 'baseline'), ('colourmask', 'baseline'), ('mask', 'colourmask'), ('mask3d', 'mask')], labels=n, fruit=s)
    save(pd.DataFrame(rows), 'source_labels_contrasts.csv')


def held_out_source(jobs, X, y, has, du, keep, rf):
    """held-out durian, scored with the source labels (the training data hold no durian)"""
    a = np.flatnonzero(keep & ~du); R = Parallel(jobs, prefer='threads')(delayed(ex._fit_fold)(X[m], y, a, np.flatnonzero(has), rf) for m in NAMES)
    save(pd.DataFrame([{'features': m, 'n': int(has.sum()), 'f1': wf1(y[has], q[1] >= .5), 'auc': q[0]['auc_score']} for m, q in zip(NAMES, R)]), 'source_labels_held_out.csv')


# ---------------------------------------------------------------- test images without a related photograph in another fold

def unrelated(jobs):
    f, keep, X = arms(True, True); y, fold, fr = f.y.values, f.fold_all.values, f.fruit.values; M = ex.make_models(['Random Forest', 'SVM']); T = [(m, k) for m in X for k in range(5)]; tr, te = (lambda k: np.flatnonzero(keep & (fold != k))), (lambda k: np.flatnonzero(keep & (fold == k)))
    P = dict(zip(T, Parallel(jobs, prefer='threads', verbose=1)(delayed(fit_predict)(X[m], y, tr(k), te(k), M['SVM' if m == 'dinov2' else 'Random Forest']) for m, k in T))); S = {'all test images': keep}
    for t in (12, 8):
        q = r8.load_links(t); S[f'no related image (limit {t})'] = keep & ~f.path.isin(set(q.a) | set(q.b)).values
    S['no related image, mango left out (limit 12)'] = S['no related image (limit 12)'] & (fr != 'mango'); rows, C = [], []
    for n, u in S.items():
        w = pd.DataFrame({m: [wf1(y[te(k)][u[te(k)]], P[m, k][u[te(k)]]) for k in range(5)] for m in X}); ratio = np.mean([u[te(k)].sum() / len(tr(k)) for k in range(5)])
        rows.append({'images': n, 'n': int(u.sum()), 'ripe_share': (y[u] == 0).mean(), **w.mean()})
        for a, b in [('mask', 'baseline'), ('colourmask', 'baseline'), ('mask', 'colourmask'), ('mask3d', 'mask'), ('sammask', 'mask'), ('depthonly', 'mask')]:
            C.append({'images': n, 'a': a, 'b': b, **corrected(w[a] - w[b], ratio), **{f'fold_{k + 1}': 100 * (w[a] - w[b])[k] for k in range(5)}})
        for h in FRUITS:
            if (u & (fr == h)).any():
                p = {m: np.concatenate([P[m, k][u[te(k)] & (fr[te(k)] == h)] for k in range(5)]) for m in X}; z = np.concatenate([y[te(k)][u[te(k)] & (fr[te(k)] == h)] for k in range(5)]); rows.append({'images': f'{n}: {h} (pooled)', 'n': len(z), 'ripe_share': (z == 0).mean(), **{m: wf1(z, p[m]) for m in X}})
    save(pd.DataFrame(rows), 'unrelated_scores.csv'); save(pd.DataFrame(C), 'unrelated_contrasts.csv')
    # networks of the main analysis: stored predictions, no new training
    rows = []
    for p in sorted(glob.glob(os.path.join('outputs', 'dl', '*_clean*', 'oof_predictions.csv'))):
        d = pd.read_csv(p).set_index('path').reindex(f.path); rows.append({'run': os.path.basename(os.path.dirname(p)), **{n: wf1(y[u & d.prob.notna().values], d.prob.values[u & d.prob.notna().values] >= .5) for n, u in S.items()}})
    save(pd.DataFrame(rows), 'unrelated_networks.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('what', nargs='+'); p.add_argument('--jobs', type=int, default=6); a = p.parse_args(); os.makedirs(OUT, exist_ok=True)
    for w in a.what:
        {'depth_features': depth_features, 'depth_only': depth_only, 'source_labels': source_labels, 'unrelated': unrelated, 'masks': lambda j: masks()}[w](a.jobs)
