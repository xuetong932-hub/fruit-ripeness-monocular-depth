"""Revision 2, Kaggle runs rev2-seeds and rev2-seeds-fusion (cleaned data, same five grouped folds):
 A) training seeds: pooled weighted F1 per network and seed; RGB-D variant minus RGB paired by seed, with the
    corrected repeated-CV t-test over (seed, fold) pairs and a group-bootstrap CI of the seed-averaged difference
 B) depth-only network and equal-weight probability late fusion (RGB seed 42 + depth seed 42), against RGB seed 42
    and against an equal-weight ensemble of two RGB networks (seeds 42 and 1), which has the same model count
 C) Grad-CAM of the true class (saved for the new runs) against the SAM mask: RGB-D variant minus RGB of the same
    seed, per image and with fruits weighted equally, next to the same statistics for the predicted-class CAM
Writes outputs/revision2/seeds/*.csv. Models whose folder is missing are skipped."""
import os, sys, glob, re
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

DL = os.path.join('outputs', 'dl')
OUT = os.path.join('outputs', 'revision2', 'seeds')
os.makedirs(OUT, exist_ok=True)
B = 2000
VAR = {'RGB': 'efficientnet_b0_rgb', 'RGB-D early': 'efficientnet_b0_rgbd', 'RGB-D late': 'efficientnet_b0_rgbd_late',
       'RGB-D x-attn': 'efficientnet_b0_rgbd_xattn'}
SEEDS = [42, 1, 2, 3, 4]


def folder(var, seed):
    return os.path.join(DL, VAR[var] + ('' if seed == 42 else f'_seed{seed}') + '_clean')


folds = pd.read_csv(os.path.join('outputs', 'folds.csv')).set_index('path')
runs = {}
for v in VAR:
    for s in SEEDS:
        f = os.path.join(folder(v, s), 'oof_predictions.csv')
        if os.path.isfile(f):
            runs[(v, s)] = pd.read_csv(f).drop_duplicates('path').set_index('path')
dep_f = os.path.join(DL, 'efficientnet_b0_depth_clean', 'oof_predictions.csv')
depth = pd.read_csv(dep_f).drop_duplicates('path').set_index('path') if os.path.isfile(dep_f) else None
paths = runs[('RGB', 42)].index
y = runs[('RGB', 42)]['y'].values
k_of = runs[('RGB', 42)]['fold'].values
grp = folds.loc[paths, 'group'].values
fruit = folds.loc[paths, 'fruit'].values
ug, inv = np.unique(grp, return_inverse=True)
idx_of = [np.where(inv == k)[0] for k in range(len(ug))]
rng = np.random.default_rng(42)
picks = [np.concatenate([idx_of[k] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(B)]


def prob(df):
    return df.loc[paths, 'prob'].values


def f1(p, ii=None):
    ii = slice(None) if ii is None else ii
    c = np.bincount(2 * y[ii].astype(int) + (p[ii] >= 0.5), minlength=4).astype(float)   # tn, fp, fn, tp
    n0, n1 = c[0] + c[1], c[2] + c[3]
    f_0 = 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)
    f_1 = 2 * c[3] / max(2 * c[3] + c[1] + c[2], 1)
    return (n0 * f_0 + n1 * f_1) / (n0 + n1)      # equals sklearn f1_score(average='weighted')


def fold_f1(p):
    return np.array([f1(p, k_of == k) for k in range(5)])


def boot(p):
    return np.array([f1(p, ii) for ii in picks])


_p = prob(runs[('RGB', 42)])
for _ii in [None, k_of == 0, *picks[:20]]:
    _s = slice(None) if _ii is None else _ii
    assert abs(f1(_p, _ii) - f1_score(y[_s], (_p[_s] >= 0.5).astype(int), average='weighted')) < 1e-12

n_test = len(y) / 5
n_train = len(y) - n_test


def corrected_t(diff, r):
    k = 5
    v = np.var(diff, ddof=1) * (1 / (k * r) + n_test / n_train)
    t = diff.mean() / np.sqrt(v)
    return 2 * stats.t.sf(abs(t), len(diff) - 1)


def tost(diff, r, margin=1.0):
    """two one-sided corrected tests for |mean difference| < margin (points); diff in F1 units over (seed, fold)
    pairs; returns (90% corrected CI low, high, TOST p) in points"""
    k = 5
    d = 100 * np.asarray(diff)
    se = np.sqrt(np.var(d, ddof=1) * (1 / (k * r) + n_test / n_train))
    df = len(d) - 1
    p_lo = stats.t.sf((d.mean() + margin) / se, df)      # H0: mean <= -margin
    p_hi = stats.t.cdf((d.mean() - margin) / se, df)     # H0: mean >= +margin
    q = stats.t.ppf(0.95, df)
    return d.mean() - q * se, d.mean() + q * se, max(p_lo, p_hi)


# ---------------- A) seeds
rows = []
for (v, s), df in runs.items():
    p = prob(df)
    fm = fold_f1(p)
    rows.append({'network': v, 'seed': s, 'pooled_f1': f1(p), 'fold_mean': fm.mean(), 'fold_sd': fm.std(ddof=1)})
per_seed = pd.DataFrame(rows).sort_values(['network', 'seed'])
per_seed.to_csv(os.path.join(OUT, 'per_seed.csv'), index=False)
summ = per_seed.groupby('network')['pooled_f1'].agg(['count', 'mean', 'std', 'min', 'max']).reset_index()
summ.to_csv(os.path.join(OUT, 'seed_summary.csv'), index=False)

bs_cache = {}
pair_rows = []
for v in ['RGB-D early', 'RGB-D late', 'RGB-D x-attn']:
    seeds = [s for s in SEEDS if (v, s) in runs and ('RGB', s) in runs]
    if not seeds:
        continue
    d_fold = np.concatenate([fold_f1(prob(runs[(v, s)])) - fold_f1(prob(runs[('RGB', s)])) for s in seeds])
    d_seed = [100 * (f1(prob(runs[(v, s)])) - f1(prob(runs[('RGB', s)]))) for s in seeds]
    bd = np.zeros(B)
    for s in seeds:
        for key in ((v, s), ('RGB', s)):
            if key not in bs_cache:
                bs_cache[key] = boot(prob(runs[key]))
        bd += bs_cache[(v, s)] - bs_cache[('RGB', s)]
    bd = 100 * bd / len(seeds)
    pair_rows.append({'variant': v, 'seeds': ' '.join(map(str, seeds)), 'diff_per_seed': ' / '.join(f'{d:+.2f}' for d in d_seed),
                      'mean_diff': np.mean(d_seed), 'ci_lo': np.percentile(bd, 2.5), 'ci_hi': np.percentile(bd, 97.5),
                      'folds_better': f'{int((d_fold > 0).sum())}/{len(d_fold)}',
                      'p_corrected': corrected_t(d_fold, len(seeds)),
                      **dict(zip(['ci90_lo', 'ci90_hi', 'p_tost_1pt'], tost(d_fold, len(seeds))))})
pairs = pd.DataFrame(pair_rows)
pairs.to_csv(os.path.join(OUT, 'rgbd_minus_rgb_seeds.csv'), index=False)

# ---------------- A2) other networks over seeds, against EfficientNet-B0 RGB of the same seed
OTHER = {'ConvNeXt-Tiny': 'convnext_tiny_rgb', 'YOLO26s-cls': 'yolo26s-cls'}
orow = []
for net, base in OTHER.items():
    got = {}
    for s_ in SEEDS:
        f = os.path.join(DL, base + ('' if s_ == 42 else f'_seed{s_}') + '_clean', 'oof_predictions.csv')
        if os.path.isfile(f):
            got[s_] = pd.read_csv(f).drop_duplicates('path').set_index('path')
    for s_, df in got.items():
        p = df.loc[paths, 'prob'].values
        fm = fold_f1(p)
        orow.append({'network': net, 'seed': s_, 'pooled_f1': f1(p), 'fold_mean': fm.mean(), 'fold_sd': fm.std(ddof=1)})
    seeds = [s_ for s_ in got if ('RGB', s_) in runs]
    if len(seeds) >= 2:
        d_fold = np.concatenate([fold_f1(got[s_].loc[paths, 'prob'].values) - fold_f1(prob(runs[('RGB', s_)])) for s_ in seeds])
        d_seed = [100 * (f1(got[s_].loc[paths, 'prob'].values) - f1(prob(runs[('RGB', s_)]))) for s_ in seeds]
        bd = np.zeros(B)
        for s_ in seeds:
            if ('RGB', s_) not in bs_cache:
                bs_cache[('RGB', s_)] = boot(prob(runs[('RGB', s_)]))
            bd += boot(got[s_].loc[paths, 'prob'].values) - bs_cache[('RGB', s_)]
        bd = 100 * bd / len(seeds)
        pairs = pd.concat([pairs, pd.DataFrame([{
            'variant': f'{net} (vs EfficientNet-B0 RGB)', 'seeds': ' '.join(map(str, seeds)),
            'diff_per_seed': ' / '.join(f'{d:+.2f}' for d in d_seed), 'mean_diff': np.mean(d_seed),
            'ci_lo': np.percentile(bd, 2.5), 'ci_hi': np.percentile(bd, 97.5),
            'folds_better': f'{int((d_fold > 0).sum())}/{len(d_fold)}', 'p_corrected': corrected_t(d_fold, len(seeds)),
            **dict(zip(['ci90_lo', 'ci90_hi', 'p_tost_1pt'], tost(d_fold, len(seeds))))}])], ignore_index=True)
if orow:
    pd.DataFrame(orow).sort_values(['network', 'seed']).to_csv(os.path.join(OUT, 'per_seed_other.csv'), index=False)
pairs.to_csv(os.path.join(OUT, 'rgbd_minus_rgb_seeds.csv'), index=False)

# ---------------- B) depth only and probability late fusion
if depth is not None:
    pr42, pd_ = prob(runs[('RGB', 42)]), prob(depth)
    cand = {'RGB (seed 42)': pr42, 'Depth only (seed 42)': pd_, 'Late fusion, equal-weight probabilities': (pr42 + pd_) / 2}
    if ('RGB', 1) in runs:
        cand['RGB ensemble (seeds 42 + 1)'] = (pr42 + prob(runs[('RGB', 1)])) / 2
    bsx = {k: boot(p) for k, p in cand.items()}
    rows = []
    for k, p in cand.items():
        fm = fold_f1(p)
        rows.append({'model': k, 'pooled_f1': f1(p), 'ci_lo': np.percentile(bsx[k], 2.5), 'ci_hi': np.percentile(bsx[k], 97.5),
                     'fold_mean': fm.mean(), 'fold_sd': fm.std(ddof=1),
                     **{f: f1(p, fruit == f) for f in ['banana', 'durian', 'guava', 'mango', 'papaya']}})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'depth_only.csv'), index=False)
    rows = []
    for a, b in [('Late fusion, equal-weight probabilities', 'RGB (seed 42)'),
                 ('Late fusion, equal-weight probabilities', 'RGB ensemble (seeds 42 + 1)'),
                 ('RGB ensemble (seeds 42 + 1)', 'RGB (seed 42)'), ('Depth only (seed 42)', 'RGB (seed 42)')]:
        if a not in cand or b not in cand:
            continue
        d = 100 * (bsx[a] - bsx[b])
        df_ = fold_f1(cand[a]) - fold_f1(cand[b])
        rows.append({'a': a, 'b': b, 'diff': 100 * (f1(cand[a]) - f1(cand[b])), 'ci_lo': np.percentile(d, 2.5),
                     'ci_hi': np.percentile(d, 97.5), 'folds_better': f'{int((df_ > 0).sum())}/5',
                     'p_corrected': corrected_t(df_, 1)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'depth_only_diffs.csv'), index=False)

# ---------------- C) true-class Grad-CAM (SAM mask)
sam = np.load(os.path.join(DL, 'sam', 'sam_masks.npz'), allow_pickle=False)
masks = np.unpackbits(sam['masks'], axis=-1)[..., :160].astype(bool)
mpos = {p: i for i, p in enumerate(sam['paths'])}
import cv2
mcache = {}


def mask56(path):
    if path not in mcache:
        m = masks[mpos[path]]
        m = cv2.resize(m.astype(np.uint8), (56, 56), interpolation=cv2.INTER_NEAREST).astype(bool)
        mcache[path] = None if m.all() else m  # a mask that covers the whole map says nothing about attention
    return mcache[path]


cam_rows = []
for (v, s) in ([] if '--no-cam' in sys.argv else list(runs) + ([('Depth only', 42)] if depth is not None else [])):
    fol = os.path.join(DL, 'efficientnet_b0_depth_clean') if v == 'Depth only' else folder(v, s)
    for fn in sorted(glob.glob(os.path.join(fol, 'fold*_gradcam.npz'))):
        z = np.load(fn, allow_pickle=True)
        if 'cam_true' not in z.files:
            continue
        for kind in ('cam', 'cam_true'):
            cams = z[kind].astype(np.float32)
            for cam, pth in zip(cams, z['paths']):
                m = mask56(str(pth))
                if m is None:
                    continue
                tot = float(cam.sum())
                e = float(cam[m].sum()) / tot if tot > 0 else np.nan
                pk = np.unravel_index(int(np.argmax(cam)), cam.shape)
                cam_rows.append({'network': v, 'seed': s, 'target': 'true' if kind == 'cam_true' else 'predicted',
                                 'path': str(pth), 'energy_in': e, 'pointing': float(m[pk]) if tot > 0 else np.nan})
if cam_rows:
    cdf = pd.DataFrame(cam_rows)
    cdf['fruit'] = folds.loc[cdf['path'], 'fruit'].values
    cdf.to_csv(os.path.join(OUT, 'cam_per_image.csv.gz'), index=False)
    out = []
    rng = np.random.default_rng(42)
    for target in ('true', 'predicted'):
        for v in ['RGB-D early', 'RGB-D late', 'RGB-D x-attn', 'Depth only']:
            for s in SEEDS:
                A = cdf[(cdf.network == v) & (cdf.seed == s) & (cdf.target == target)].set_index('path')
                R = cdf[(cdf.network == 'RGB') & (cdf.seed == s) & (cdf.target == target)].set_index('path')
                if A.empty or R.empty:
                    continue
                common = A.index.intersection(R.index)
                ok = A.loc[common, ['energy_in', 'pointing']].notna().all(1) & R.loc[common, ['energy_in', 'pointing']].notna().all(1)
                common = common[ok.values]
                fr = folds.loc[common, 'fruit'].values
                gr = folds.loc[common, 'group'].values
                for meas in ('energy_in', 'pointing'):
                    d = 100 * (A.loc[common, meas].values - R.loc[common, meas].values)
                    per = {}
                    for f in np.unique(fr):
                        mm = fr == f
                        u, iv = np.unique(gr[mm], return_inverse=True)
                        per[f] = (np.bincount(iv, weights=d[mm]), np.bincount(iv), len(u))
                    bi, be = [], []
                    for _ in range(B):
                        S = C = 0
                        means = []
                        for sm, ct, n in per.values():
                            kk = rng.integers(0, n, n)
                            S += sm[kk].sum(); C += ct[kk].sum(); means.append(sm[kk].sum() / ct[kk].sum())
                        bi.append(S / C); be.append(np.mean(means))
                    out.append({'target': target, 'variant': v, 'seed': s, 'measure': meas, 'n': len(common),
                                'per_image': d.mean(), 'pi_lo': np.percentile(bi, 2.5), 'pi_hi': np.percentile(bi, 97.5),
                                'fruit_equal': np.mean([sm.sum() / ct.sum() for sm, ct, _ in per.values()]),
                                'fe_lo': np.percentile(be, 2.5), 'fe_hi': np.percentile(be, 97.5)})
    pd.DataFrame(out).to_csv(os.path.join(OUT, 'cam_true_vs_pred.csv'), index=False)
    cdf.assign(invalid=cdf['energy_in'].isna()).groupby(['network', 'seed', 'target'])['invalid'].sum().reset_index() \
       .to_csv(os.path.join(OUT, 'cam_invalid.csv'), index=False)

pd.set_option('display.width', 250)
for f in sorted(glob.glob(os.path.join(OUT, '*.csv'))):
    print('==', os.path.basename(f)); print(pd.read_csv(f).round(4).to_string(index=False))
