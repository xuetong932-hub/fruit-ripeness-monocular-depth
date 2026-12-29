"""Leave-one-fruit-out networks over three training seeds (42, 1, 2), cleaned data.
Weighted F1 per held-out fruit and seed; differences between networks, and to the random forest with the depth mask, averaged over the seeds, with a 95% interval from
2,000 resamples of the groups within each held-out fruit (the same resamples for all networks and seeds).
Writes outputs/revision8/lofo_seeds.csv and lofo_seed_diffs.csv."""
import os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

OUT = os.path.join('outputs', 'revision8'); B = 2000
NETS = {'ConvNeXt-T RGB': 'convnext_tiny_rgb_lofo', 'EffNet-B0 RGB': 'efficientnet_b0_rgb_lofo', 'EffNet-B0 RGB-D': 'efficientnet_b0_rgbd_lofo'}
SEEDS = {42: '_clean', 1: '_seed1_clean', 2: '_seed2_clean'}
folds = pd.read_csv(os.path.join('outputs', 'folds.csv')).set_index('path')


def wf1(y, h):
    """weighted F1 of binary labels, fast enough for the resamples"""
    tp = (y * h).sum(-1); fp = ((1 - y) * h).sum(-1); fn = (y * (1 - h)).sum(-1); n = y.shape[-1]; tn = n - tp - fp - fn; p = tp + fn
    return (p * 2 * tp / np.maximum(2 * tp + fp + fn, 1) + (n - p) * 2 * tn / np.maximum(2 * tn + fp + fn, 1)) / n


P = {}
for a, d in NETS.items():
    for s, x in SEEDS.items():
        o = pd.read_csv(os.path.join('outputs', 'dl', d + x, 'oof_predictions.csv')); assert o.path.is_unique, (a, s)
        P[a, s] = o.set_index('path').prob
idx = P['ConvNeXt-T RGB', 42].index
h = pd.read_csv(os.path.join('outputs', 'revision2', 'lofo', 'oof.csv.gz')); h = h[(h.setting == 'out-of-fruit') & (h.features == 'HC + depth mask')]
h = pd.Series(h.prob.values, index=folds.index[h['row'].values]); assert h.index.is_unique
for s in SEEDS: P['HC + depth mask', s] = h          # the random forest has one fit; repeated so that the averages match
P = pd.DataFrame({k: v.reindex(idx) for k, v in P.items()}); assert P.notna().all().all()
m = folds.loc[idx]; rng = np.random.default_rng(42); rows, bs = [], {}
for f in sorted(m.fruit.unique()):
    q = (m.fruit == f).values; y = m.y.values[q].astype(int); H = {k: (P[k].values[q] >= .5).astype(int) for k in P.columns}
    for (a, s), h in H.items():
        rows.append({'network': a, 'seed': s, 'fruit': f, 'n': int(q.sum()), 'f1': f1_score(y, h, average='weighted'), 'auc': roc_auc_score(y, P[a, s].values[q])})
        assert abs(rows[-1]['f1'] - wf1(y, h)) < 1e-12
    g = pd.factorize(m.group.values[q])[0]; members = [np.where(g == k)[0] for k in range(g.max() + 1)]
    r = {k: np.empty(B) for k in H}
    for b in range(B):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        for k, h in H.items(): r[k][b] = wf1(y[i], h[i])
    bs[f] = r
t = pd.DataFrame(rows); t[t.network != 'HC + depth mask'].to_csv(os.path.join(OUT, 'lofo_seeds.csv'), index=False)
mean = t.groupby(['network', 'seed']).f1.mean(); out = []
bm = {k: np.mean([bs[f][k] for f in bs], axis=0) for k in P.columns}
for a, b in (('ConvNeXt-T RGB', 'EffNet-B0 RGB'), ('EffNet-B0 RGB-D', 'EffNet-B0 RGB'), ('ConvNeXt-T RGB', 'HC + depth mask'), ('EffNet-B0 RGB', 'HC + depth mask')):
    d = [100 * (mean[a, s] - mean[b, s]) for s in SEEDS]; z = 100 * np.mean([bm[a, s] - bm[b, s] for s in SEEDS], axis=0)
    out.append({'a': a, 'b': b, **{f'seed_{s}': x for s, x in zip(SEEDS, d)}, 'mean': np.mean(d), 'lo': np.percentile(z, 2.5), 'hi': np.percentile(z, 97.5)})
pd.DataFrame(out).to_csv(os.path.join(OUT, 'lofo_seed_diffs.csv'), index=False)
print(t.pivot_table(index=['network', 'seed'], columns='fruit', values='f1').assign(mean=mean).round(3).to_string())
print(t.pivot_table(index='network', columns='seed', values='auc').round(3).to_string()); print(pd.DataFrame(out).round(2).to_string(index=False))
