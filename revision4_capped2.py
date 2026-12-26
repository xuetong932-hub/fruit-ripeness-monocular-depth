"""Size-capped grouping without splitting copies: the 4-bit subgroups of every group above 500 images are merged again when
they contain the same photograph; random forest, baseline features, cleaned data."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import revision2_experiments as r2
from extra_experiments import load_folds, load_cached, make_models, _fit_fold
f = load_folds(); keep = r2.conflict_keep(f); X = load_cached('baseline', f)[keep]; f = f[keep].reset_index(drop=True); y = f.y.values
cap = np.load('outputs/revision4/cap_groups.npy'); P = pd.read_csv('outputs/revision4/capped_split_pairs.csv')
def merged(t):
    par = {g: g for g in np.unique(cap)}
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for i, j in P.loc[P.mad < t, ['i', 'j']].values: par[find(cap[i])] = find(cap[j])
    return np.array([find(g) for g in cap])
G = {'capped': cap, 'capped, copies kept together (MAD<5)': merged(5), 'capped, copies kept together (MAD<2)': merged(2)}
rf = make_models(['Random Forest'])['Random Forest']; T = []; rows = []
for n, g in G.items():
    for s in ('all', 'banana', 'mango'):
        q = np.arange(len(f)) if s == 'all' else np.where(f.fruit == s)[0]
        sp = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(q, y[q], g[q])); fo = np.empty(len(f), int) * 0 - 1
        for k, (_, te) in enumerate(sp): fo[q[te]] = k
        z = P[(fo[P.i] >= 0) & (fo[P.j] >= 0) & (fo[P.i] != fo[P.j])]
        for k, (tr, te) in enumerate(sp): T.append((n, s, k, q[tr], q[te])); 
        rows.append({'grouping': n, 'subset': s, 'largest': pd.Series(g[q]).value_counts().max(), 'n_min': min(len(t) for _, t in sp), 'n_max': max(len(t) for _, t in sp),
                     'ripe_min': min((y[q[t]] == 0).mean() for _, t in sp), 'ripe_max': max((y[q[t]] == 0).mean() for _, t in sp), 'crossing_pairs_mad5': len(z), 'crossing_pairs_mad2': (z.mad < 2).sum()})
o = Parallel(n_jobs=6)(delayed(_fit_fold)(X, y, a, b, rf) for *_, a, b in T)
r = pd.DataFrame([{'grouping': n, 'subset': s, 'fold': k, 'f1': x[0]['f1_score']} for (n, s, k, _, _), x in zip(T, o)]).groupby(['grouping', 'subset']).f1.agg(['mean', 'std']).reset_index()
r = pd.DataFrame(rows).merge(r); r.to_csv('outputs/revision4/capped_copy_safe.csv', index=False); pd.set_option('display.width', 250); print(r.round(4).to_string())
