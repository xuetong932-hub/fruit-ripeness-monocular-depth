"""Small tables of the supplement and the list of label conflicts, each from the files named below.
  conflicts  label conflicts (Section III-A): ripe/unripe pairs of one fruit whose dHash differs by at most 6 bits, compared in
             grey level at 64 x 64 pixels under eight flips/rotations; mean absolute difference below 5 = same photograph.
             Banana is left out (see the paper). Needs the images.
  astar      Table S11f: AUC of the a* mean for ripe, per fruit and source
  depthfreq  Table S9b: AUC of the high-frequency shares, fixed direction, cleaned data without fallback masks
  tuned      Table S11o: nested-tuned depth mask against the whole image and the greyscale mask
  lofo       Table S11s: differences on each held-out fruit
Usage: python revision8_tables.py <name> [<name> ...] [--out <folder>]   (default: the folders read by the supplement)"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import extra_experiments as ex
import revision2_experiments as r2
from app import BASE_FEATURE_NAMES

FR = ['banana', 'durian', 'guava', 'mango', 'papaya']
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None


def save(t, folder, name):
    d = OUT or os.path.join('outputs', folder); os.makedirs(d, exist_ok=True)
    t.to_csv(os.path.join(d, name + '.csv'), index=False); print('\n==', name); print(t.to_string(index=False, max_rows=40))


def conflicts():
    import cv2
    f = pd.read_csv(os.path.join('outputs', 'revision8', 'image_list.csv')); bits = np.array([[int(c, 16) for c in h] for h in f['dhash']], np.uint8)
    pop = np.array([bin(i).count('1') for i in range(16)], np.uint8); cache = {}

    def grey(i):
        if i not in cache:
            # read as grey directly: converting a colour image gives slightly different grey levels
            g = cv2.imdecode(np.fromfile(os.path.join(ex.DEFAULT_DATA_FOLDER, f['path'][i]), np.uint8), cv2.IMREAD_GRAYSCALE)
            cache[i] = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        return cache[i]

    bad, rows = set(), []
    for x in FR:
        a, b = (np.where((f['fruit'] == x) & (f['label'] == l))[0] for l in ('ripe', 'unripe'))
        pairs = [(i, b[j]) for i in a for j in np.where(pop[bits[i] ^ bits[b]].sum(1) <= 6)[0]]
        same = []
        for i, j in (pairs if x != 'banana' else []):
            g, h = grey(i), grey(j)
            if min(np.abs(np.rot90(v, k) - h).mean() for v in (g, g[:, ::-1]) for k in range(4)) < 5: same.append((i, j))
        r, u = {i for i, _ in same}, {j for _, j in same}; bad |= r | u
        rows.append({'fruit': x, 'candidate_pairs_tested': len(pairs), 'confirmed_pairs': len(same), 'ripe_imgs_in_conflict': len(r),
                     'unripe_imgs_in_conflict': len(u), 'pct_of_fruit': 100 * (len(r) + len(u)) / (len(a) + len(b))})
    save(pd.DataFrame(rows), 'extra/leakage', 'label_conflicts')
    save(pd.DataFrame({'path': f['path'][sorted(bad)].values}), 'extra/leakage', 'label_conflict_images')


def astar():
    f = ex.load_folds(); f['a'] = ex.load_cached('baseline', f)[:, BASE_FEATURE_NAMES.index('a_mean')]
    f = f[r2.conflict_keep(f)].merge(pd.read_csv(os.path.join('outputs', 'extra', 'loso', 'sources.csv'))[['path', 'source']], on='path')
    auc = lambda g: roc_auc_score(g['label'] == 'ripe', g['a']) if g['label'].nunique() == 2 else np.nan
    m = f[f['source'] == 'main']; rows = [('pooled, all sources', len(f), auc(f), np.nan), ('pooled, main sources', len(m), auc(m), np.nan)]
    for (x, s), g in f.groupby(['fruit', 'source']):
        s = 'main' if s == 'main' else 'secondary'
        n = (g['label'] == 'ripe').sum(); rows.append((f"{x} / {s}" + (' (ripe only)' if n == len(g) else ''), len(g), auc(g), n))
    save(pd.DataFrame(rows, columns=['stratum', 'n', 'auc', 'n_ripe']), 'revision2/plan_checks', 'astar_auc_by_source')


def depthfreq():
    d = pd.read_csv(os.path.join('outputs', 'extra', 'depthfreq', 'per_image.csv')); d = d[r2.conflict_keep(d) & ~d['fallback']].dropna()
    cols = {'Depth σ=1': 'hf_depth_s1', 'Depth σ=2': 'hf_depth_s2', 'Depth σ=4': 'hf_depth_s4', 'Grey σ=2': 'hf_gray_s2'}; rows = []
    for x, g in [(x, d[d['fruit'] == x]) for x in FR] + [('pooled', d)]:
        rows.append({'Subset': x, 'Images': len(g), **{k: round(roc_auc_score(g['label'] == 'ripe', g[c]), 3) for k, c in cols.items()}})
    save(pd.DataFrame(rows), 'revision2/plan_checks', 'depthfreq_auc_locked')


def tuned():
    from scipy import stats
    n = pd.read_csv(os.path.join('outputs', 'revision2', 'thrtune', 'nested_per_fold.csv')).set_index(['subset', 'fold'])
    p = pd.read_csv(os.path.join('outputs', 'revision2', 'cleaned', 'per_fold.csv')); p = p[(p['data'] == 'cleaned') & (p['model'] == 'Random Forest')]
    rows = []
    for x in ['all'] + FR:
        for name, mode in (('whole image', 'baseline'), ('colour mask', 'colourmask')):
            t, r = n.loc[x], p[(p['fruit'] == x) & (p['mode'] == mode)].set_index('fold')['f1_score'].sort_index()
            d = t['outer_f1_selected'].sort_index() - r
            se = np.sqrt(d.var(ddof=1) * (1 / len(d) + t['n_test'].mean() / t['n_train'].mean())); q = stats.t.ppf(.975, len(d) - 1) * se
            rows.append({'subset': x, 'vs': name, 'ref': r.mean(), 'diff': 100 * d.mean(), 'lo': 100 * (d.mean() - q), 'hi': 100 * (d.mean() + q),
                         'p': 2 * stats.t.sf(abs(d.mean() / se), len(d) - 1), 'better': f'{(d > 0).sum()}/{len(d)}'})
    save(pd.DataFrame(rows), 'revision2/thrtune', 'tuned_vs_reference')


def lofo():
    t = pd.read_csv(os.path.join('outputs', 'revision2', 'lofo', 'lofo_dl.csv')).pivot(index='features', columns='fruit', values='f1')[FR]; rows = []
    for name, a, b in (('Greyscale mask − whole image', 'HC + colour mask', 'HC'), ('Depth mask − whole image', 'HC + depth mask', 'HC'),
                       ('Depth mask − greyscale mask', 'HC + depth mask', 'HC + colour mask'), ('Depth mask + 3D − depth mask', 'HC + depth mask + 3D', 'HC + depth mask'),
                       ('SAM mask − depth mask', 'HC + SAM mask', 'HC + depth mask'), ('ConvNeXt-Tiny − EfficientNet-B0 (RGB)', 'ConvNeXt-T RGB', 'EffNet-B0 RGB'),
                       ('EfficientNet-B0: early fusion − RGB', 'EffNet-B0 RGB-D', 'EffNet-B0 RGB')):
        d = 100 * (t.loc[a] - t.loc[b]); rows.append({'Contrast': name, **{x.capitalize(): d[x] for x in FR}, 'Mean': d.mean()})
    save(pd.DataFrame(rows), 'revision4', 'lofo_diff_v4')


if __name__ == '__main__':
    a = sys.argv[1:]; a = a[:a.index('--out')] if '--out' in a else a
    for n in a: globals()[n]()
