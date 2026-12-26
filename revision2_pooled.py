"""Pooled out-of-fold F1 with group-bootstrap CI, MCC and ECE for the hand-crafted / DINOv2 models (cleaned data)"""
import numpy as np, pandas as pd, os
from sklearn.metrics import f1_score
R2 = os.path.join('outputs', 'revision2')
folds = pd.read_csv(os.path.join('outputs', 'folds.csv')).set_index('path')
o = pd.read_csv(os.path.join(R2, 'cleaned', 'oof_pooled.csv.gz'))
o = o[(o['data'] == 'cleaned') & (((o['mode'] != 'dinov2') & (o['model'] == 'Random Forest')) | ((o['mode'] == 'dinov2') & (o['model'] == 'SVM')))]
o['group'] = folds.loc[o['path'], 'group'].values
pf = pd.read_csv(os.path.join(R2, 'cleaned', 'per_fold.csv'))
pf = pf[(pf['data'] == 'cleaned') & (pf['fruit'] == 'all')]
def ece(y, p, bins=15):
    conf = np.where(p >= 0.5, p, 1 - p); pred = (p >= 0.5).astype(int)
    e = 0; edges = np.linspace(0.5, 1, bins + 1) if False else np.linspace(0, 1, bins + 1)
    # reliability of the positive-class probability, as in calibration_analysis.py
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e
rng = np.random.default_rng(42)
rows = []
for mode, g in o.groupby('mode'):
    g = g.reset_index(drop=True)
    y, p = g['y'].values, g['prob'].values
    pred = (p >= 0.5).astype(int)
    grp = g['group'].values
    ug, inv = np.unique(grp, return_inverse=True)
    idx_of = [np.where(inv == k)[0] for k in range(len(ug))]
    bs = []
    for b in range(2000):
        pick = rng.integers(0, len(ug), len(ug))
        ii = np.concatenate([idx_of[k] for k in pick])
        bs.append(f1_score(y[ii], pred[ii], average='weighted'))
    model = 'SVM' if mode == 'dinov2' else 'Random Forest'
    f = pf[(pf['mode'] == mode) & (pf['model'] == model)]
    rows.append({'mode': mode, 'f1_fold_mean': f['f1_score'].mean(), 'f1_fold_sd': f['f1_score'].std(),
                 'f1_pooled': f1_score(y, pred, average='weighted'), 'ci_lo': np.percentile(bs, 2.5),
                 'ci_hi': np.percentile(bs, 97.5), 'mcc_mean': f['mcc'].mean(), 'mcc_sd': f['mcc'].std(),
                 'ece': ece(y, p), 'n': len(g)})
t = pd.DataFrame(rows)
t.to_csv(os.path.join(R2, 'cleaned', 'pooled_hc.csv'), index=False)
print(t.round(4).to_string(index=False))
