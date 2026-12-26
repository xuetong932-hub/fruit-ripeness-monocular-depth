"""Revision 2: Grad-CAM statistics on the cleaned-data networks (all five folds), from
outputs/revision2/cam_clean/per_image.csv.gz written by cam_mask_analysis.py --suffix _clean.
  1) pointing rate and CAM energy share inside the mask, per fruit and model
  2) RGB-D variant minus EfficientNet-B0 RGB on the same images, 95% CI from 2,000 group-bootstrap resamples
  3) attention vs performance: per-image logit of correctness on pointing / energy share (model and fruit fixed
     effects, SE clustered by image) and Spearman correlation over (model, fold, fruit) cells"""
import os, numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

D = os.path.join('outputs', 'revision2', 'cam_clean')
DL = os.path.join('outputs', 'dl')
NAMES = {'ConvNeXt-Tiny': 'convnext_tiny_rgb_clean', 'EfficientNet-B0': 'efficientnet_b0_rgb_clean',
         'EfficientNet-B0 RGB-D': 'efficientnet_b0_rgbd_clean', 'EfficientNet-B0 RGB-D late': 'efficientnet_b0_rgbd_late_clean',
         'EfficientNet-B0 RGB-D x-attn': 'efficientnet_b0_rgbd_xattn_clean'}
B = 2000
df = pd.read_csv(os.path.join(D, 'per_image.csv.gz'))
groups = pd.read_csv(os.path.join('outputs', 'folds.csv')).set_index('path')['group']
df['group'] = groups.loc[df['path']].values
rng = np.random.default_rng(42)

summ = df.groupby(['mask', 'fruit', 'model']).agg(n=('path', 'size'), pointing=('pointing', 'mean'),
                                                  energy_in=('energy_in', 'mean'), area=('area', 'mean')).reset_index()
summ = pd.concat([summ, df.groupby(['mask', 'model']).agg(n=('path', 'size'), pointing=('pointing', 'mean'),
                  energy_in=('energy_in', 'mean'), area=('area', 'mean')).reset_index().assign(fruit='all')])
summ.to_csv(os.path.join(D, 'summary_by_fruit.csv'), index=False)

diffs = []
for kind, g in df.groupby('mask'):
    for x in ('pointing', 'energy_in'):
        w = g.pivot_table(index='path', columns='model', values=x)
        for variant in ('EfficientNet-B0 RGB-D', 'EfficientNet-B0 RGB-D late', 'EfficientNet-B0 RGB-D x-attn'):
            for fruit in ['all'] + sorted(g['fruit'].unique()):
                paths = w.index if fruit == 'all' else w.index[w.index.isin(g.loc[g['fruit'] == fruit, 'path'])]
                sub = w.loc[paths, [variant, 'EfficientNet-B0']].dropna()
                d = (sub[variant] - sub['EfficientNet-B0']).values
                grp = groups.loc[sub.index].values
                ug, inv = np.unique(grp, return_inverse=True)
                sums = np.bincount(inv, weights=d)
                cnts = np.bincount(inv)
                bs = []
                for _ in range(B):
                    k = rng.integers(0, len(ug), len(ug))
                    bs.append(sums[k].sum() / cnts[k].sum())
                diffs.append({'mask': kind, 'measure': x, 'variant': variant, 'fruit': fruit, 'n': len(d),
                              'diff': d.mean(), 'ci_lo': np.percentile(bs, 2.5), 'ci_hi': np.percentile(bs, 97.5)})
diffs = pd.DataFrame(diffs)
diffs.to_csv(os.path.join(D, 'rgbd_minus_rgb.csv'), index=False)

probs = []
for label, name in NAMES.items():
    o = pd.read_csv(os.path.join(DL, name, 'oof_predictions.csv')).drop_duplicates('path')
    o['model'] = label
    probs.append(o)
o = pd.concat(probs)
o['pred'] = (o['prob'] >= 0.5).astype(int)
f1c = o.groupby(['model', 'fold', 'fruit']).apply(lambda q: f1_score(q['y'], q['pred'], average='weighted'),
                                                  include_groups=False).rename('f1')
rel = []
for kind, g in df.groupby('mask'):
    cell = g.groupby(['model', 'fold', 'fruit']).agg(pointing=('pointing', 'mean'), energy_in=('energy_in', 'mean')).join(f1c).dropna()
    for x in ('pointing', 'energy_in'):
        r, p = spearmanr(cell[x], cell['f1'])
        rel.append({'mask': kind, 'level': 'cells', 'x': x, 'n': len(cell), 'estimate': r, 'p': p})
        gi = g.dropna(subset=['correct', x]).reset_index(drop=True)
        gi['pointing'] = gi['pointing'].astype(int)
        fit = smf.logit(f'correct ~ {x} + C(model) + C(fruit)', data=gi).fit(
            disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(gi['path'])[0]})
        scale = 1 if x == 'pointing' else 0.1
        lo, hi = fit.conf_int().loc[x]
        rel.append({'mask': kind, 'level': 'image logit OR' + ('' if scale == 1 else ' per +0.1'), 'x': x, 'n': len(gi),
                    'estimate': float(np.exp(fit.params[x] * scale)), 'ci_lo': float(np.exp(lo * scale)),
                    'ci_hi': float(np.exp(hi * scale)), 'p': fit.pvalues[x]})
rel = pd.DataFrame(rel)
rel.to_csv(os.path.join(D, 'attention_vs_performance.csv'), index=False)

pd.set_option('display.width', 250)
s = summ[summ['mask'] == 'sam'].pivot_table(index='fruit', columns='model', values=['pointing', 'energy_in'])
print(s.round(3).to_string(), '\n')
print(diffs[diffs['mask'] == 'sam'].round(3).to_string(index=False), '\n')
print(rel.round(4).to_string(index=False))
