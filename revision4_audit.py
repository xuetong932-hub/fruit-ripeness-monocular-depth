"""Revision 4 checks that need no training (outputs/revision4): fold tables, background-control audit, resolution per
fruit, Grad-CAM valid sets, Holm table, fusion differences per fold and seed.
Usage: python revision4_audit.py [folds|background|resolution|cam|stats|fusion ...]"""
import json, os, sys
import cv2
import numpy as np, pandas as pd
import revision2_experiments as r2
from extra_experiments import load_folds, load_cached, grouped_folds, subset_rows, SUBSETS, corrected_repeated_t
OUT = os.path.join('outputs', 'revision4'); os.makedirs(OUT, exist_ok=True)
FR = ['banana', 'durian', 'guava', 'mango', 'papaya']
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 200)


def folds_():
    f = load_folds(); keep = r2.conflict_keep(f); c = f[keep]
    rows = []
    for k, g in c.groupby('fold_all'):
        r = {'model': 'pooled', 'scheme': 'main', 'fold': k, 'n': len(g), 'ripe': int((g.y == 0).sum()), 'unripe': int((g.y == 1).sum())}
        for x in FR:
            h = g[g.fruit == x]; r[x] = f'{(h.y == 0).sum()}/{(h.y == 1).sum()}'
        rows.append(r)
    for x in FR:
        for k, g in c[c.fruit == x].groupby('fold_fruit'):
            rows.append({'model': x, 'scheme': 'main', 'fold': k, 'n': len(g), 'ripe': int((g.y == 0).sum()), 'unripe': int((g.y == 1).sum())})
    d = pd.DataFrame(rows); d['ripe_pct'] = 100 * d.ripe / d.n
    d.to_csv(f'{OUT}/folds_main.csv', index=False); print(d.round(1).to_string())
    assert (c.groupby('group').fold_all.nunique() == 1).all() and (c.groupby('group').fold_fruit.nunique() == 1).all()
    rep = []
    for s in SUBSETS:
        idx, _ = subset_rows(f, s); idx = idx[keep[idx]]
        for r, seed in enumerate([42, 1, 2, 3, 4]):
            fo = grouped_folds(f, idx, seed)
            assert (pd.DataFrame({'g': f.group.values[idx], 'f': fo}).groupby('g').f.nunique() == 1).all()
            for k in range(5):
                m = idx[fo == k]; yy = f.y.values[m]
                rep.append({'model': s, 'repeat_seed': seed, 'fold': k, 'n': len(m), 'ripe': int((yy == 0).sum()), 'unripe': int((yy == 1).sum())})
    rep = pd.DataFrame(rep); rep['ripe_pct'] = 100 * rep.ripe / rep.n
    rep.to_csv(f'{OUT}/folds_repeated.csv', index=False)
    print(rep.groupby('model').agg(nmin=('n', 'min'), nmax=('n', 'max'), rmin=('ripe_pct', 'min'), rmax=('ripe_pct', 'max')).round(1))


def background():
    f = load_folds(); keep = r2.conflict_keep(f); sam, sfb = r2.load_sam(f)
    c = np.load('outputs/revision2/bgclean/bg_features.npz'); us = c['usable']
    rng = np.random.default_rng(0); err = []
    for i in rng.choice(len(f), 150, replace=False):  # recompute: right rows, right polarity
        x, u, b = r2._bg_feats(f.path[i], sam[i], sfb[i], 6)
        err.append((np.abs(x - c['X'][i]).max(), u == us[i], abs(b - c['bg_frac'][i])))
    e = np.array(err, float); print('cache check: max feature diff', e[:, 0].max(), 'usable agrees', e[:, 1].all(), 'area diff', e[:, 2].max())
    # reasons for exclusion on cleaned data
    cm = f[keep]; k = keep
    dfb = load_fb(f)
    small = (~dfb) & (~sfb) & (~us)
    print('cleaned', k.sum(), 'kept', (us & k).sum(), 'depth fallback', (dfb & k).sum(), 'SAM fallback', (sfb & k).sum(), 'both', (dfb & sfb & k).sum(), 'background<5%', (small & k).sum())
    t = pd.DataFrame({'fruit': f.fruit, 'n': k, 'kept': us & k, 'depth_fb': dfb & k, 'sam_fb': sfb & k, 'small': small & k}).groupby('fruit').sum(); print(t); t.to_csv(f'{OUT}/background_exclusions.csv')
    # contamination against manual masks
    from mask_annotation import rasterise
    ann = json.load(open('outputs/annotation/annotations.json', encoding='utf8')); pos = {p: i for i, p in enumerate(f.path)}
    print('annotation entries', len(ann), 'empty/skipped', [(a, len(b), f.fruit.get(pos.get(a.split('#')[0]))) for a, b in ann.items() if not b or a.endswith('#skipped')])
    rows = []
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    for a, polys in ann.items():
        if not polys or a.endswith('#skipped'): continue
        i = pos[a]; gt = rasterise(polys, 160); _, small_, ds = r2._small(a); dm, fb = r2.depth_colour_mask(small_, ds)
        bg = ~cv2.dilate((dm | sam[i]).astype(np.uint8), ker).astype(bool)
        bd = ~dm
        rows.append({'path': a, 'fruit': f.fruit[i], 'usable': bool(us[i]), 'clean': bool(keep[i]), 'residual_pct': 100 * (bg & gt).sum() / max(bg.sum(), 1),
                     'residual_depth_only_pct': 100 * (bd & gt).sum() / max(bd.sum(), 1)})
    r = pd.DataFrame(rows); r.to_csv(f'{OUT}/background_residual_fruit.csv', index=False)
    v = r[r.usable & r.clean]
    for n, g in [('all', v)] + list(v.groupby('fruit')):
        print(n, len(g), 'residual % median', g.residual_pct.median().round(2), 'p90', np.percentile(g.residual_pct, 90).round(2), 'mean', g.residual_pct.mean().round(2), 'share>5%', (g.residual_pct > 5).mean().round(3),
              '| old def median', g.residual_depth_only_pct.median().round(2), 'p90', np.percentile(g.residual_depth_only_pct, 90).round(2))


def load_fb(f):
    p = f'{OUT}/depth_fallback.npy'
    if os.path.isfile(p): return np.load(p)
    from joblib import Parallel, delayed
    o = np.array(Parallel(n_jobs=6, batch_size=64)(delayed(_fb)(k) for k in f.path)); np.save(p, o); return o


def _fb(k):
    _, s, d = r2._small(k); return r2.depth_colour_mask(s, d)[1]


def resolution():
    d = pd.read_csv('outputs/revision2/highres_nocap/per_image.csv'); d = d[~d.fallback]
    w = d.pivot(index='path', columns='size', values='hf_depth_s2'); fr = d.drop_duplicates('path').set_index('path').fruit
    gr = d[d['size'] == 364].set_index('path').hf_gray_s2
    from scipy.stats import wilcoxon
    rows = []
    for x in ['all'] + FR:
        p = w.index if x == 'all' else w.index[fr.loc[w.index] == x]; a = w.loc[p]
        r = {'fruit': x, 'n': len(p), **{f'share_{s}': a[s].median() for s in (364, 518, 1022)}}
        for s in (518, 1022):
            q = 1000 * (a[s] - a[364]); r[f'd{s}'] = q.median(); r[f'd{s}_q1'], r[f'd{s}_q3'] = q.quantile(.25), q.quantile(.75); r[f'pos{s}'] = (q > 0).mean(); r[f'p{s}'] = wilcoxon(q).pvalue
        r['grey'] = gr.loc[p].median(); rows.append(r)
    r = pd.DataFrame(rows); r.to_csv(f'{OUT}/resolution_by_fruit.csv', index=False); print(r.round(5).to_string())


def cam():
    d = pd.read_csv('outputs/revision2/cam_clean/per_image.csv.gz'); d = d[d['mask'] == 'sam']; print(d.columns.tolist(), d.model.unique())
    W = {c: d.pivot(index='path', columns='model', values=c) for c in ('pointing', 'energy_in')}
    fr = d.drop_duplicates('path').set_index('path').fruit
    bad = W['energy_in'].isna(); common = ~bad.any(axis=1); print('non-fallback', len(common), 'common valid', common.sum()); print(bad.groupby(fr).sum())
    rows = []
    for x in ['all'] + FR:
        for nm, sel in (('non-fallback', slice(None)), ('common valid', common)):
            ix = W['pointing'].loc[sel].index; ix = ix if x == 'all' else ix[fr.loc[ix] == x]
            rows.append({'fruit': x, 'set': nm, 'n': len(ix), **W['pointing'].loc[ix].mean().round(3).to_dict(), **{'E ' + k: v for k, v in W['energy_in'].loc[ix].mean().round(3).items()}})
    r = pd.DataFrame(rows); r.to_csv(f'{OUT}/cam_common_valid.csv', index=False); print(r.to_string())


def stats_():
    p = pd.read_csv('outputs/revision2/cleaned/pairwise.csv'); print(p.drop(columns=['model', 'n_splits']).round(4).to_string())
    r = pd.read_csv('outputs/revision2/cleaned/repeated_per_fold.csv'); g = r[(r.fruit == 'all')].pivot_table(index=['repeat', 'fold'], columns='mode', values='f1_score')
    n = r[r.fruit == 'all']; d = (g['mask3d'] - g['mask']).values
    for m in (.25, .5, .75, 1): print('margin', m, 'TOST', r2.tost(d, n.n_train.mean(), n.n_test.mean(), m / 100))
    f = pd.read_csv('outputs/revision2/cleaned/per_fold.csv'); f = f[f.model == 'Random Forest']; print(f.pivot_table(index='fruit', columns='mode', values='f1_score').round(4))
    o = pd.read_csv('outputs/revision2/cleaned/oof_pooled.csv.gz'); print(o.columns.tolist())
    b = pd.read_csv('outputs/extra/background/per_fold.csv'); print(b.groupby([c for c in b.columns if c in ('fruit', 'region', 'model')]).f1_score.mean().unstack().round(5).loc[['all', 'durian']])


def fusion():
    from sklearn.metrics import f1_score
    DL = 'outputs/dl/'; rows = []
    def ff(b, s):
        x = pd.read_csv(DL + b + ('' if s == 42 else f'_seed{s}') + '_clean/oof_predictions.csv'); return x.groupby('fold')[['y', 'prob']].apply(lambda g: 100 * f1_score(g.y, g.prob >= .5, average='weighted')).values
    for s in (42, 1, 2, 3, 4):
        R = ff('efficientnet_b0_rgb', s)
        for v, b in (('early', 'efficientnet_b0_rgbd'), ('late', 'efficientnet_b0_rgbd_late'), ('cross-attention', 'efficientnet_b0_rgbd_xattn')):
            D = ff(b, s) - R; rows.append({'fusion': v, 'seed': s, **{f'fold {k + 1}': D[k] for k in range(5)}, 'mean': D.mean()})
    r = pd.DataFrame(rows).sort_values(['fusion', 'seed']); r.to_csv(f'{OUT}/fusion_fold_seed.csv', index=False); print(r.round(2).to_string())


if __name__ == '__main__':
    for a in sys.argv[1:]: print('#', a); {'folds': folds_, 'background': background, 'resolution': resolution, 'cam': cam, 'stats': stats_, 'fusion': fusion}[a]()
