"""Pooled out-of-fold metrics for the networks retrained on the cleaned data (revision 2), in the same form as
revision2_pooled.py: fold mean/SD of weighted F1 and MCC, pooled F1 with a 2,000-sample group-bootstrap CI, ECE.
Also paired group-bootstrap differences (points) and corrected t-tests over the five folds against the
hand-crafted random forest and, for RGB-D models, against EfficientNet-B0 on RGB; and per-fruit pooled F1.
Models whose folder outputs/dl/<name> is missing are skipped, so the script can be rerun as runs arrive."""
import os, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score


def ece(y, p, bins=15):
    # same definition as revision2_pooled.py (reliability of the positive-class probability, 15 equal bins)
    e = 0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e

R2 = os.path.join('outputs', 'revision2')
DL = os.path.join('outputs', 'dl')
MODELS = {'convnext_tiny_rgb_clean': 'ConvNeXt-Tiny RGB',
          'efficientnet_b0_rgb_clean': 'EfficientNet-B0 RGB',
          'yolo26s-cls_clean': 'YOLO26s-cls RGB',
          'efficientnet_b0_rgbd_clean': 'EfficientNet-B0 RGB-D early',
          'efficientnet_b0_rgbd_late_clean': 'EfficientNet-B0 RGB-D late',
          'efficientnet_b0_rgbd_xattn_clean': 'EfficientNet-B0 RGB-D x-attn'}
B = 2000

folds = pd.read_csv(os.path.join('outputs', 'folds.csv')).set_index('path')
hc = pd.read_csv(os.path.join(R2, 'cleaned', 'oof_pooled.csv.gz'))
hc = hc[(hc['data'] == 'cleaned') & (hc['mode'] == 'baseline') & (hc['model'] == 'Random Forest')]
hc = hc.set_index('path')
hc_pf = pd.read_csv(os.path.join(R2, 'cleaned', 'per_fold.csv'))
hc_pf = hc_pf[(hc_pf['data'] == 'cleaned') & (hc_pf['fruit'] == 'all') & (hc_pf['mode'] == 'baseline')
              & (hc_pf['model'] == 'Random Forest')].set_index('fold')['f1_score']

loaded = {}
for name in MODELS:
    f = os.path.join(DL, name, 'oof_predictions.csv')
    if os.path.isfile(f):
        o = pd.read_csv(f).drop_duplicates('path').set_index('path')
        pf = pd.read_csv(os.path.join(DL, name, 'per_fold.csv'))
        pf = pf[pf['fruit'] == 'all'].set_index('fold')
        loaded[name] = (o, pf)
if not loaded:
    raise SystemExit('no retrained network outputs found')

paths = hc.index
for name, (o, _) in loaded.items():
    missing = paths.difference(o.index)
    assert len(missing) == 0, f'{name}: {len(missing)} cleaned images without an OOF prediction'
y = hc['y'].values
grp = folds.loc[paths, 'group'].values
fruit = folds.loc[paths, 'fruit'].values
ug, inv = np.unique(grp, return_inverse=True)
idx_of = [np.where(inv == k)[0] for k in range(len(ug))]
rng = np.random.default_rng(42)
picks = [np.concatenate([idx_of[k] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(B)]


def preds(name):
    p = loaded[name][0].loc[paths, 'prob'].values
    return p, (p >= 0.5).astype(int)


def boot(pred):
    return np.array([f1_score(y[ii], pred[ii], average='weighted') for ii in picks])


def corrected_t(diff, n_train, n_test):
    k = len(diff)
    v = np.var(diff, ddof=1) * (1 / k + n_test / n_train)
    t = diff.mean() / np.sqrt(v) if v > 0 else np.inf
    return t, 2 * stats.t.sf(abs(t), k - 1)


hc_pred = (hc['prob'].values >= 0.5).astype(int)
hc_bs = boot(hc_pred)
rows, diffs, fr = [], [], []
bs_of = {}
for name, (o, pf) in loaded.items():
    p, pred = preds(name)
    bs = boot(pred)
    bs_of[name] = bs
    rows.append({'model': name, 'label': MODELS[name], 'f1_fold_mean': pf['f1_score'].mean(),
                 'f1_fold_sd': pf['f1_score'].std(), 'f1_pooled': f1_score(y, pred, average='weighted'),
                 'ci_lo': np.percentile(bs, 2.5), 'ci_hi': np.percentile(bs, 97.5), 'mcc_mean': pf['mcc'].mean(),
                 'mcc_sd': pf['mcc'].std(), 'ece': ece(y, p), 'n': len(paths)})
    for fr_name in sorted(set(fruit)):
        m = fruit == fr_name
        fr.append({'model': name, 'fruit': fr_name, 'f1': f1_score(y[m], pred[m], average='weighted'),
                   'hc_rf': f1_score(y[m], hc_pred[m], average='weighted'), 'n': int(m.sum())})
    refs = [('hc_rf', hc_bs, hc_pred, hc_pf)]
    if '_rgbd' in name and 'efficientnet_b0_rgb_clean' in loaded:
        refs.append(('effnet_rgb', None, None, loaded['efficientnet_b0_rgb_clean'][1]['f1_score']))
    for ref, rbs, rpred, rpf in refs:
        if rbs is None:
            rbs = bs_of.get('efficientnet_b0_rgb_clean')
            rpred = preds('efficientnet_b0_rgb_clean')[1]
        d = 100 * (bs - rbs)
        fd = (pf['f1_score'] - rpf).dropna().values
        t, pv = corrected_t(fd, pf['n_train'].mean(), pf['n_test'].mean())
        diffs.append({'model': name, 'vs': ref,
                      'diff_points': 100 * (f1_score(y, pred, average='weighted') - f1_score(y, rpred, average='weighted')),
                      'ci_lo': np.percentile(d, 2.5), 'ci_hi': np.percentile(d, 97.5),
                      'folds_better': int((fd > 0).sum()), 't': t, 'p_corrected': pv})

out = os.path.join(R2, 'dl_clean')
os.makedirs(out, exist_ok=True)
pd.set_option('display.width', 250)
for nm, df in (('pooled_dl', pd.DataFrame(rows)), ('diffs_dl', pd.DataFrame(diffs)), ('perfruit_dl', pd.DataFrame(fr))):
    df.to_csv(os.path.join(out, nm + '.csv'), index=False)
    print(df.round(4).to_string(index=False), '\n')
