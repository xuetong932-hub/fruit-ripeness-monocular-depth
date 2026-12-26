"""Revision 2, Grad-CAM checks from the revision plan (cleaned-data networks, all five folds, SAM mask):
 1) invalid CAMs: images whose energy share is undefined (empty CAM inside the image), per model and fruit
 2) RGB-D variant minus EfficientNet-B0 RGB on images valid for BOTH measures in BOTH models, aggregated per image
    and with the five fruits weighted equally; 95% CI from 2,000 group-bootstrap resamples drawn within each fruit
 3) the same on images that both models classify correctly, where the CAM of the predicted class is the CAM of the
    true class for both models (the saved CAMs are of the predicted class)
 4) the four correctness cells (both correct, only RGB, only RGB-D, both wrong)
Writes outputs/revision2/cam_clean/plan_*.csv."""
import os, numpy as np, pandas as pd

D = os.path.join('outputs', 'revision2', 'cam_clean')
B = 2000
df = pd.read_csv(os.path.join(D, 'per_image.csv.gz'))
df = df[df['mask'] == 'sam']
groups = pd.read_csv(os.path.join('outputs', 'folds.csv')).set_index('path')['group']
RGB = 'EfficientNet-B0'
VARIANTS = ['EfficientNet-B0 RGB-D', 'EfficientNet-B0 RGB-D late', 'EfficientNet-B0 RGB-D x-attn']
rng = np.random.default_rng(42)

inv = df.assign(invalid=df['energy_in'].isna()).groupby(['model', 'fruit'])['invalid'].agg(['sum', 'size']).reset_index()
inv['rate'] = inv['sum'] / inv['size']
inv.to_csv(os.path.join(D, 'plan_invalid.csv'), index=False)
print(inv.pivot_table(index='fruit', columns='model', values='sum').to_string(), '\n')

W = {x: df.pivot_table(index='path', columns='model', values=x) for x in ('pointing', 'energy_in', 'correct')}
fruit_of = df.drop_duplicates('path').set_index('path')['fruit']


def boot(d, paths):
    """point estimates and CIs, per image and fruit-equal, resampling groups within fruit"""
    fr = fruit_of.loc[paths].values
    gr = groups.loc[paths].values
    per = {}
    for f in np.unique(fr):
        m = fr == f
        ug, iv = np.unique(gr[m], return_inverse=True)
        per[f] = (np.bincount(iv, weights=d[m]), np.bincount(iv), len(ug))
    est_img = d.mean()
    est_eq = np.mean([s.sum() / c.sum() for s, c, _ in per.values()])
    bi, be = [], []
    for _ in range(B):
        S = C = 0
        means = []
        for s, c, n in per.values():
            k = rng.integers(0, n, n)
            S += s[k].sum(); C += c[k].sum()
            means.append(s[k].sum() / c[k].sum())
        bi.append(S / C); be.append(np.mean(means))
    return est_img, np.percentile(bi, [2.5, 97.5]), est_eq, np.percentile(be, [2.5, 97.5])


rows, cells = [], []
for v in VARIANTS:
    ok = W['energy_in'][[v, RGB]].notna().all(axis=1) & W['pointing'][[v, RGB]].notna().all(axis=1)
    paths_all = W['energy_in'].index[ok]
    both = paths_all[(W['correct'].loc[paths_all, v] == 1) & (W['correct'].loc[paths_all, RGB] == 1)]
    for subset, paths in (('valid pairs (predicted-class CAM)', paths_all), ('both correct (true-class CAM)', both)):
        for x in ('pointing', 'energy_in'):
            d = (W[x].loc[paths, v].astype(float) - W[x].loc[paths, RGB].astype(float)).values * 100
            ei, ci, ee, ce = boot(d, paths)
            rows.append({'variant': v, 'subset': subset, 'measure': x, 'n': len(paths), 'per_image': ei,
                         'per_image_lo': ci[0], 'per_image_hi': ci[1], 'fruit_equal': ee, 'fruit_equal_lo': ce[0],
                         'fruit_equal_hi': ce[1]})
    c = W['correct'].loc[paths_all]
    lab = np.select([(c[RGB] == 1) & (c[v] == 1), (c[RGB] == 1) & (c[v] == 0), (c[RGB] == 0) & (c[v] == 1)],
                    ['both correct', 'only RGB correct', 'only RGB-D correct'], 'both wrong')
    for cell in ['both correct', 'only RGB correct', 'only RGB-D correct', 'both wrong']:
        p = paths_all[lab == cell]
        cells.append({'variant': v, 'cell': cell, 'n': len(p),
                      'energy_diff': 100 * (W['energy_in'].loc[p, v] - W['energy_in'].loc[p, RGB]).mean(),
                      'pointing_diff': 100 * (W['pointing'].loc[p, v].astype(float) - W['pointing'].loc[p, RGB].astype(float)).mean()})
rows, cells = pd.DataFrame(rows), pd.DataFrame(cells)
rows.to_csv(os.path.join(D, 'plan_weighting.csv'), index=False)
cells.to_csv(os.path.join(D, 'plan_cells.csv'), index=False)
pd.set_option('display.width', 250)
print(rows.round(2).to_string(index=False), '\n')
print(cells.round(2).to_string(index=False))
