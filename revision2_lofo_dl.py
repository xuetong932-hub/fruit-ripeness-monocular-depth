"""Leave-one-fruit-out results of the networks retrained on the cleaned data (revision 2), joined with the
hand-crafted / DINOv2 arms of revision2_experiments.py run_lofo. Per held-out fruit: weighted F1, AUC, share of
images predicted unripe; mean over fruits; 2,000-sample group bootstrap (dHash groups, resampled within each
held-out fruit) of the difference in mean out-of-fruit F1 between selected pairs.
Writes outputs/revision2/lofo/lofo_dl.csv and lofo_dl_diffs.csv."""
import os, numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

R2 = os.path.join('outputs', 'revision2', 'lofo')
NETS = {'ConvNeXt-T RGB': 'convnext_tiny_rgb_lofo_clean', 'EffNet-B0 RGB': 'efficientnet_b0_rgb_lofo_clean',
        'EffNet-B0 RGB-D': 'efficientnet_b0_rgbd_lofo_clean'}
B = 2000

folds = pd.read_csv(os.path.join('outputs', 'folds.csv'))
hc = pd.read_csv(os.path.join(R2, 'oof.csv.gz'))
hc = hc[hc['setting'] == 'out-of-fruit']
hc['path'] = folds['path'].values[hc['row']]
wide = hc.pivot_table(index='path', columns='features', values='prob')
for a, d in NETS.items():
    o = pd.read_csv(os.path.join('outputs', 'dl', d, 'oof_predictions.csv')).drop_duplicates('path').set_index('path')
    missing = wide.index.difference(o.index)
    assert len(missing) == 0, f'{a}: {len(missing)} images missing'
    extra = o.index.difference(wide.index)
    print(a, 'extra rows not in HC set:', len(extra))
    wide[a] = o.loc[wide.index, 'prob']
meta = folds.set_index('path').loc[wide.index]
wide['y'], wide['fruit'], wide['group'] = meta['y'].values, meta['fruit'].values, meta['group'].values
arms = [c for c in wide.columns if c not in ('y', 'fruit', 'group')]

rows = []
for f, g in wide.groupby('fruit'):
    for a in arms:
        p = g[a].values
        rows.append({'features': a, 'fruit': f, 'n': len(g),
                     'f1': f1_score(g['y'], (p >= 0.5).astype(int), average='weighted'),
                     'auc': roc_auc_score(g['y'], p), 'pred_unripe': (p >= 0.5).mean(), 'true_unripe': g['y'].mean()})
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(R2, 'lofo_dl.csv'), index=False)
print(tab.pivot_table(index='features', columns='fruit', values='f1').assign(
    mean=lambda t: t.mean(axis=1)).round(3).to_string())
print(tab.groupby('features')['auc'].mean().round(3).to_string())
print(tab[tab['fruit'].isin(['banana', 'guava'])].pivot_table(index='features', columns='fruit',
                                                                values=['pred_unripe', 'true_unripe']).round(3))

# group bootstrap within fruit
rng = np.random.default_rng(42)
per = {}
for f, g in wide.groupby('fruit'):
    ug, inv = np.unique(g['group'].values, return_inverse=True)
    idx_of = [np.where(inv == k)[0] for k in range(len(ug))]
    picks = [np.concatenate([idx_of[k] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(B)]
    yv = g['y'].values
    per[f] = {a: np.array([f1_score(yv[ii], (g[a].values[ii] >= 0.5).astype(int), average='weighted')
                           for ii in picks]) for a in arms}
mean_bs = {a: np.mean([per[f][a] for f in per], axis=0) for a in arms}
point = tab.groupby('features')['f1'].mean()
pairs = [('ConvNeXt-T RGB', 'EffNet-B0 RGB'), ('ConvNeXt-T RGB', 'HC + depth mask'), ('ConvNeXt-T RGB', 'HC'),
         ('ConvNeXt-T RGB', 'HC + SAM mask'), ('EffNet-B0 RGB', 'HC + depth mask'), ('EffNet-B0 RGB', 'HC'),
         ('EffNet-B0 RGB-D', 'EffNet-B0 RGB'), ('EffNet-B0 RGB-D', 'HC + depth mask'), ('ConvNeXt-T RGB', 'DINOv2')]
out = []
for a, b in pairs:
    d = 100 * (mean_bs[a] - mean_bs[b])
    out.append({'a': a, 'b': b, 'diff_pts': 100 * (point[a] - point[b]),
                'lo': np.percentile(d, 2.5), 'hi': np.percentile(d, 97.5)})
out = pd.DataFrame(out)
out.to_csv(os.path.join(R2, 'lofo_dl_diffs.csv'), index=False)
print(out.round(1).to_string(index=False))
