"""Follow-up checks of December 2026 (no retraining). Everything is computed from saved predictions and score tables.
  lofo     bootstrap CIs of all leave-one-fruit-out contrasts with one scheme: 2,000 resamples of near-duplicate
           groups within each held-out fruit, the same resamples for every method
  fusion   depth fusion versus RGB with the five seed differences averaged within each fold first (corrected t-test, 4 df)
  durian   pooled random-forest scores with the durian images left out of the scoring (models unchanged)
  groups   random-split test images with a group member in the other four folds / in the fitted part only
  cleaned  images, classes and groups per fruit in the cleaned data
  boxes    number of Grounding DINO boxes behind each SAM mask
  banana   the 23 hash values shared by ripe and unripe bananas: closest cross-label pair in grey level
  cam      pointing-rate differences on all masks and on images with a valid map in all five networks; odds ratio with
           standard errors clustered by image and by near-duplicate group
Usage: python revision5_checks.py <name> [<name> ...]      Output: outputs/revision5/<name>.csv"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

OUT = os.path.join('outputs', 'revision5'); os.makedirs(OUT, exist_ok=True)
SEEDS = (42, 1, 2, 3, 4)
folds = pd.read_csv(os.path.join('outputs', 'folds.csv'))
excluded = set(pd.read_csv(os.path.join('outputs', 'extra', 'leakage', 'label_conflict_images.csv'))['path'])
clean = folds[~folds['path'].isin(excluded)].reset_index(drop=True)


def save(d, name):
    d.to_csv(os.path.join(OUT, name + '.csv'), index=False); print('\n==', name); print(d.round(4).to_string(index=False))


def wf1(y, p):   # weighted F1 from 0/1 arrays
    y, p = np.asarray(y, bool), np.asarray(p, bool); tp, fp, fn, tn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum(), (~y & ~p).sum()
    return _wf1(tp, fp, fn, tn)


def _wf1(tp, fp, fn, tn):
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1); f0 = 2 * tn / np.maximum(2 * tn + fp + fn, 1); n1, n0 = tp + fn, tn + fp
    return (n1 * f1 + n0 * f0) / (n1 + n0)


def lofo(B=2000):
    d = os.path.join('outputs', 'revision2', 'lofo'); hc = pd.read_csv(os.path.join(d, 'oof.csv.gz'))
    hc = hc[hc['setting'] == 'out-of-fruit'].assign(path=lambda t: folds['path'].values[t['row']])
    w = hc.pivot_table(index='path', columns='features', values='prob')
    for a, n in {'ConvNeXt-T RGB': 'convnext_tiny_rgb_lofo_clean', 'EffNet-B0 RGB': 'efficientnet_b0_rgb_lofo_clean', 'EffNet-B0 RGB-D': 'efficientnet_b0_rgbd_lofo_clean'}.items():
        w[a] = pd.read_csv(os.path.join('outputs', 'dl', n, 'oof_predictions.csv')).drop_duplicates('path').set_index('path')['prob']
    assert not w.isna().any().any() and len(w) == len(clean)
    m = folds.set_index('path').loc[w.index]; rng = np.random.default_rng(42); point, boot = {}, {}
    for f in sorted(m['fruit'].unique()):
        s = (m['fruit'] == f).values; y = m['y'].values[s].astype(bool); g = pd.factorize(m['group'].values[s])[0]; n = g.max() + 1
        C = np.stack([rng.multinomial(n, np.full(n, 1 / n)) for _ in range(B)])
        for a in w.columns:
            p = w[a].values[s] >= 0.5; cells = [np.bincount(g, weights=v, minlength=n) for v in (y & p, ~y & p, y & ~p, ~y & ~p)]
            point[a, f] = _wf1(*[c.sum() for c in cells]); boot[a, f] = _wf1(*[C @ c for c in cells])
    fr = sorted(m['fruit'].unique()); rows = []
    for a, b in [('HC + colour mask', 'HC'), ('HC + depth mask', 'HC'), ('HC + depth mask', 'HC + colour mask'), ('HC + depth mask + 3D', 'HC + depth mask'), ('HC + SAM mask', 'HC + depth mask'),
                 ('ConvNeXt-T RGB', 'EffNet-B0 RGB'), ('ConvNeXt-T RGB', 'HC + depth mask'), ('EffNet-B0 RGB-D', 'EffNet-B0 RGB')]:
        per = {f: 100 * (point[a, f] - point[b, f]) for f in fr}
        for name, use in (('mean of five fruits', fr), ('mean without papaya', [f for f in fr if f != 'papaya'])):
            x = 100 * np.mean([boot[a, f] - boot[b, f] for f in use], axis=0)
            rows.append({'method': a, 'reference': b, 'average': name, 'diff_points': np.mean([per[f] for f in use]), 'ci_lo': np.percentile(x, 2.5), 'ci_hi': np.percentile(x, 97.5), **per})
    save(pd.DataFrame(rows), 'lofo')


def fusion():
    rd = lambda n: pd.read_csv(os.path.join('outputs', 'dl', n, 'per_fold.csv')).drop_duplicates('fold').set_index('fold')['f1_score'].sort_index().values
    sf = lambda s: '' if s == 42 else f'_seed{s}'
    base = np.array([rd(f'efficientnet_b0_rgb{sf(s)}_clean') for s in SEEDS]); rows = []
    for lab, k in (('early', 'rgbd'), ('late', 'rgbd_late'), ('cross-attention', 'rgbd_xattn')):
        x = 100 * (np.array([rd(f'efficientnet_b0_{k}{sf(s)}_clean') for s in SEEDS]) - base); r = {'fusion': lab, 'diff_points': x.mean()}
        for name, v in (('25_pairs', x.ravel()), ('fold_means', x.mean(0))):
            se = np.sqrt(v.var(ddof=1) * (1 / len(v) + 1 / 4)); df = len(v) - 1; h = stats.t.ppf(0.975, df) * se
            r.update({f'p_{name}': 2 * stats.t.sf(abs(v.mean()) / se, df), f'ci_lo_{name}': v.mean() - h, f'ci_hi_{name}': v.mean() + h})
        rows.append(r)
    save(pd.DataFrame(rows), 'fusion')


def durian():
    o = pd.read_csv(os.path.join('outputs', 'revision2', 'cleaned', 'oof_pooled.csv.gz')); print(o[['data', 'mode', 'model']].drop_duplicates().to_string())
    o = o[(o['model'] == 'Random Forest') & ~o['path'].isin(excluded)]; o = o[o['data'].astype(str).str.contains('clean')] if o['data'].nunique() > 1 else o
    fr = folds.set_index('path')['fruit']; o = o.assign(f=fr.loc[o['path']].values); rows = []
    for lab, q in (('all', o), ('without durian', o[o['f'] != 'durian'])):
        r = {m: wf1(g['y'], g['prob'] >= 0.5) for m, g in q.groupby('mode')}; rows.append({'scored_images': lab, 'n': q['path'].nunique(), **r})
    save(pd.DataFrame(rows), 'durian')


def groups():
    from sklearn.model_selection import StratifiedKFold
    r = pd.read_csv(os.path.join('outputs', 'dl', 'efficientnet_b0_rgb_random_clean', 'oof_predictions.csv')).drop_duplicates('path')
    q = pd.read_csv(os.path.join('outputs', 'dl', 'efficientnet_b0_rgb_clean', 'oof_predictions.csv')).drop_duplicates('path').set_index('path')['prob']
    m = clean.merge(r[['path', 'fold', 'prob']], on='path'); m['pg'] = q.loc[m['path']].values; assert (m['path'].values == clean['path'].values).all()
    A, B = np.zeros(len(m), bool), np.zeros(len(m), bool)
    for k in range(5):
        te = (m['fold'] == k).values; tr = np.where(~te)[0]   # inner split as in dl_baselines.inner_split(grouped=False)
        fit, _ = next(StratifiedKFold(10, shuffle=True, random_state=42).split(tr, m['y'].values[tr]))
        A[te] = m['group'][te].isin(m['group'].values[tr]); B[te] = m['group'][te].isin(m['group'].values[tr[fit]])
    rows = []
    for lab, v in (('other four folds', A), ('fitted part only', B)):
        for yes, s in ((True, v), (False, ~v)):
            x = m[s]; rows.append({'definition': lab, 'group_member': yes, 'n': len(x), 'f1_random': wf1(x['y'], x['prob'] >= .5), 'f1_grouped': wf1(x['y'], x['pg'] >= .5)})
    save(pd.DataFrame(rows), 'groups'); print('only in validation:', (A & ~B).sum())


def cleaned():
    t = folds.assign(removed=folds['path'].isin(excluded)).groupby('fruit').agg(published=('y', 'size'), removed=('removed', 'sum'))
    c = clean.groupby('fruit').agg(cleaned=('y', 'size'), unripe=('y', 'sum'), groups=('group', 'nunique')); t = t.join(c); t.insert(3, 'ripe', t['cleaned'] - t['unripe'])
    t.loc['total'] = t.sum(); save(t.reset_index(), 'cleaned')


def boxes():
    i = pd.read_csv(os.path.join('outputs', 'dl', 'sam', 'sam_masks_info.csv')).merge(clean[['path', 'fruit']], on='path')
    t = i.groupby('fruit')['n_boxes'].agg(images='size', no_box=lambda s: (s == 0).sum(), one_box=lambda s: (s == 1).sum(), several_boxes=lambda s: (s > 1).sum()); t.loc['total'] = t.sum(); save(t.reset_index(), 'boxes')


def banana():
    import cv2
    from depth_utils import DEFAULT_DATA_FOLDER as D
    def low(k):
        im = cv2.imdecode(np.fromfile(os.path.join(D, k), np.uint8), cv2.IMREAD_COLOR); return cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(float)
    b = clean[clean['fruit'] == 'banana'].groupby('dhash').filter(lambda q: q['y'].nunique() == 2); rows = []
    for h, q in b.groupby('dhash'):
        R, U = [{k: low(k) for k in q.loc[q['y'] == v, 'path']} for v in (0, 1)]
        d, r, u = min((min(np.abs(a - (np.fliplr(np.rot90(c, t)) if fl else np.rot90(c, t))).mean() for t in range(4) for fl in (0, 1)), r, u) for r, a in R.items() for u, c in U.items())
        rows.append({'dhash': h, 'ripe_images': len(R), 'unripe_images': len(U), 'closest_ripe': r, 'closest_unripe': u, 'mean_abs_grey_difference': d})
    save(pd.DataFrame(rows), 'banana')


def cam(B=2000):
    import statsmodels.formula.api as smf
    d = pd.read_csv(os.path.join('outputs', 'revision2', 'cam_clean', 'per_image.csv.gz')); d = d[d['mask'] == 'sam'].reset_index(drop=True)
    ok = d.pivot(index='path', columns='model', values='energy_in').dropna().index; P = d.pivot(index='path', columns='model', values='pointing').astype(float)
    G, F = folds.set_index('path')['group'], folds.set_index('path')['fruit']; rng = np.random.default_rng(42); rows, ors = [], []
    for lab, ix in (('all SAM masks', P.index), ('valid map in all five networks', ok)):
        for v in ('EfficientNet-B0 RGB-D', 'EfficientNet-B0 RGB-D late', 'EfficientNet-B0 RGB-D x-attn'):
            for fr in ['all'] + sorted(F.unique()):
                ii = ix if fr == 'all' else ix[(F.loc[ix] == fr).values]; x = 100 * (P.loc[ii, v] - P.loc[ii, 'EfficientNet-B0']).values
                g = pd.factorize(G.loc[ii].values)[0]; s, c = np.bincount(g, weights=x), np.bincount(g); K = rng.integers(0, len(s), (B, len(s))); b = s[K].sum(1) / c[K].sum(1)
                rows.append({'images': lab, 'variant': v, 'fruit': fr, 'n': len(ii), 'pointing_diff': x.mean(), 'ci_lo': np.percentile(b, 2.5), 'ci_hi': np.percentile(b, 97.5)})
        q = d[d['path'].isin(ix)].reset_index(drop=True); q['pointing'] = q['pointing'].astype(int)
        for cl, key in (('image', q['path']), ('near-duplicate group', G.loc[q['path']])):
            r = smf.logit('correct ~ pointing + C(model) + C(fruit)', data=q).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(key.values)[0]}); lo, hi = np.exp(r.conf_int().loc['pointing'])
            ors.append({'images': lab, 'clustered_by': cl, 'odds_ratio': np.exp(r.params['pointing']), 'ci_lo': lo, 'ci_hi': hi})
    save(pd.DataFrame(rows), 'cam_pointing'); save(pd.DataFrame(ors), 'cam_odds_ratio')


if __name__ == '__main__':
    for n in sys.argv[1:]: globals()[n]()
