"""Revision 3, Kaggle runs rev3-recipe-a/-b: does the RGB-D result depend on the training recipe?
Recipe A (main): 15 epochs, AdamW lr 5e-4, label smoothing 0.1. Recipe B: 30 epochs, lr 2.5e-4, no label smoothing.
Both seed 42, cleaned data, the same five grouped folds. For each recipe: pooled out-of-fold weighted F1 with a
group-bootstrap CI (2,000 resamples of near-duplicate groups), RGB-D variant minus RGB with a group-bootstrap CI and
the corrected resampled t-test over the five folds, and recipe B minus recipe A per network.
Writes outputs/revision3/recipe/recipe_comparison.csv"""
import os
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

DL = os.path.join('outputs', 'dl')
OUT = os.path.join('outputs', 'revision3', 'recipe')
os.makedirs(OUT, exist_ok=True)
NET = {'RGB': 'efficientnet_b0_rgb', 'RGB-D early': 'efficientnet_b0_rgbd', 'RGB-D late': 'efficientnet_b0_rgbd_late'}


def load(net, recipe):
    f = os.path.join(DL, NET[net] + '_clean' + ('_recipeB' if recipe == 'B' else ''), 'oof_predictions.csv')
    return pd.read_csv(f).drop_duplicates('path').set_index('path') if os.path.isfile(f) else None


def prob(df):
    c = [c for c in df.columns if c.startswith('p') and c not in ('path',)]
    return df['prob'].values if 'prob' in df.columns else df[c[-1]].values


runs = {(n, r): load(n, r) for n in NET for r in 'AB'}
runs = {k: v for k, v in runs.items() if v is not None}
ref = runs[('RGB', 'A')]
paths = ref.index
runs = {k: v.loc[paths] for k, v in runs.items()}
y = ref['y'].values
fold = ref['fold'].values
folds = pd.read_csv(os.path.join('outputs', 'folds.csv')).set_index('path')
grp = folds.loc[paths, 'group'].values
ug, inv = np.unique(grp, return_inverse=True)
idx = [np.where(inv == k)[0] for k in range(len(ug))]
rng = np.random.default_rng(42)
picks = [np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(2000)]


def pred(df):
    return (prob(df) >= 0.5).astype(int)


def f1(p, ii=slice(None)):
    return f1_score(y[ii], p[ii], average='weighted')


def fold_f1(p):
    return np.array([f1(p, fold == k) for k in range(5)])


def per_fold(k):
    f = os.path.join(DL, NET[k[0]] + '_clean' + ('_recipeB' if k[1] == 'B' else ''), 'per_fold.csv')
    t = pd.read_csv(f)
    return t[t['fruit'] == 'all'].sort_values('fold')


def corrected_p(d, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test, as in aggregate_results.py (fold scores from per_fold.csv)"""
    v = d.var(ddof=1) * (1 / len(d) + n_test / n_train)
    t = d.mean() / np.sqrt(v)
    return 2 * stats.t.sf(abs(t), len(d) - 1)


rows = []
P = {k: pred(v) for k, v in runs.items()}
for k, p in P.items():
    b = [f1(p, i) for i in picks]
    rows.append({'comparison': f'{k[0]}, recipe {k[1]}', 'value': f1(p), 'ci_lo': np.percentile(b, 2.5),
                 'ci_hi': np.percentile(b, 97.5), 'folds_better': '', 'p_corrected': np.nan})


def contrast(a, b, label):
    fa, fb = per_fold(a), per_fold(b)
    d = 100 * (fa['f1_score'].values - fb['f1_score'].values)
    bs = [100 * (f1(P[a], i) - f1(P[b], i)) for i in picks]
    rows.append({'comparison': label, 'value': 100 * (f1(P[a]) - f1(P[b])), 'ci_lo': np.percentile(bs, 2.5),
                 'ci_hi': np.percentile(bs, 97.5), 'folds_better': int((d > 0).sum()), 'p_corrected': corrected_p(d, fa['n_train'].mean(), fa['n_test'].mean())})


for r in 'AB':
    for v in ('RGB-D early', 'RGB-D late'):
        if (v, r) in P and ('RGB', r) in P:
            contrast((v, r), ('RGB', r), f'{v} minus RGB, recipe {r} (points)')
for n in NET:
    if (n, 'A') in P and (n, 'B') in P:
        contrast((n, 'B'), (n, 'A'), f'{n}: recipe B minus recipe A (points)')
t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, 'recipe_comparison.csv'), index=False)
with pd.option_context('display.width', 200, 'display.precision', 4):
    print(t)
