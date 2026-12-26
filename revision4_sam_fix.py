"""Effect of SAM masks that select the background: rows are flagged when the complement of the mask agrees with the
depth-assisted mask (IoU > 0.8) and the mask itself does not (IoU < 0.1). Features are recomputed in the complement."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, roc_auc_score
import revision2_experiments as r2
from extra_experiments import load_folds, load_cached, make_models, _fit_fold, grouped_folds, corrected_repeated_t
OUT = 'outputs/revision4'
f = load_folds(); keep = r2.conflict_keep(f); sam, fb = r2.load_sam(f); y = f.y.values
t = pd.read_csv(f'{OUT}/sam_inverted_candidates.csv'); t = t[(t.iou_depth_inverted > .8) & (t.iou_depth < .1)]
print(t.groupby(['fruit', 'label']).size()); flag = f.path.isin(t.path).values
def feat(k, m): return r2._feats_for_masks(r2._small(k, False)[0], [m])[0]
X0 = np.load('outputs/extra/sammask/sam_features.npz')['X']; X1 = X0.copy(); ix = np.where(flag)[0]
chk = feat(f.path[ix[0]], sam[ix[0]]); print('feature check', np.abs(chk - X0[ix[0]]).max())
X1[ix] = Parallel(n_jobs=6)(delayed(feat)(f.path[i], ~sam[i]) for i in ix)
np.savez(f'{OUT}/sam_features_fixed.npz', X=X1, flag=flag)
rf = make_models(['Random Forest'])['Random Forest']; A = {'SAM': X0, 'SAM fixed': X1, 'depth': load_cached('mask', f), 'baseline': load_cached('baseline', f)}
T = []
for s in ('all', 'guava', 'papaya'):
    q = np.where(keep & ((f.fruit == s).values if s != 'all' else True))[0]; fo = f['fold_all' if s == 'all' else 'fold_fruit'].values
    T += [('main', s, k, a, q[fo[q] != k], q[fo[q] == k]) for k in range(5) for a in ('SAM', 'SAM fixed')]
q = np.where(keep)[0]
for sd in (42, 1, 2, 3, 4):
    fo = grouped_folds(f, q, sd); T += [('rep', sd, k, a, q[fo != k], q[fo == k]) for k in range(5) for a in ('SAM fixed',)]
for x in f.fruit.unique(): T += [('lofo', x, 0, a, np.where(keep & (f.fruit != x))[0], np.where(keep & (f.fruit == x))[0]) for a in ('SAM', 'SAM fixed')]
o = Parallel(n_jobs=6)(delayed(_fit_fold)(A[a], y, tr, te, rf) for *_, a, tr, te in T)
r = pd.DataFrame([{'exp': e, 'subset': s, 'fold': k, 'arm': a, 'ntr': len(tr), 'nte': len(te), 'f1': v[0]['f1_score'], 'auc': v[0].get('auc')} for (e, s, k, a, tr, te), v in zip(T, o)])
r.to_csv(f'{OUT}/sam_fixed_results.csv', index=False)
print(r[r.exp != 'rep'].groupby(['exp', 'subset', 'arm']).f1.agg(['mean', 'std']).round(4)); print(r[r.exp == 'lofo'].groupby('arm')[['f1']].mean())
rep = pd.read_csv('outputs/revision2/cleaned/repeated_per_fold.csv'); rep = rep[rep.fruit == 'all'].pivot_table(index=['repeat', 'fold'], columns='mode', values='f1_score')
z = r[r.exp == 'rep'].copy(); z['repeat'] = z.subset.map({42: 0, 1: 1, 2: 2, 3: 3, 4: 4}); z = z.set_index(['repeat', 'fold']).f1
for m in ('mask', 'baseline', 'sammask'):
    d = z - rep[m]; print('fixed SAM -', m, round(100 * d.mean(), 2), (d > 0).sum(), corrected_repeated_t(d, z.size and r.ntr[r.exp == 'rep'].mean(), r.nte[r.exp == 'rep'].mean()), [round(100 * v, 2) for v in r2.tost(d.values, r.ntr[r.exp == 'rep'].mean(), r.nte[r.exp == 'rep'].mean(), .01)[1:]])
d = pd.read_csv('outputs/revision2/cam_clean/per_image.csv.gz'); d = d[(d['mask'] == 'sam') & ~d.path.isin(t.path)]
g = d.groupby(['fruit', 'model'])[['pointing', 'energy_in']].mean().unstack(); g.loc['all'] = d.groupby('model')[['pointing', 'energy_in']].mean().unstack(); g.to_csv(f'{OUT}/cam_without_inverted.csv')
pd.set_option('display.width', 250); print(g.pointing.round(3).to_string()); print(g.energy_in.round(3).to_string()); print(d.path.nunique())
from scipy.stats import spearmanr
c = d.assign(y1=d.y).groupby(['model', 'fold', 'fruit']); cell = c[['pointing', 'energy_in']].mean()
P = d.copy(); P['pred'] = np.where(P.correct == 1, P.y, 1 - P.y); cell['f1'] = P.groupby(['model', 'fold', 'fruit'])[['y', 'pred']].apply(lambda g: f1_score(g.y, g.pred, average='weighted'))
print('cells', len(cell), spearmanr(cell.pointing, cell.f1), spearmanr(cell.energy_in, cell.f1))
