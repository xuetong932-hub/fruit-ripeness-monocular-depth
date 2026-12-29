# -*- coding: utf-8 -*-
"""
Revision 3: does depth from a SENSOR add ripeness information beyond colour?

External data: the RealSense part of the Fuji-Ripeness-Size dataset (Kaggle zhukeyi1/fuji-ripeness-and-size-dataset;
images from the OpenAccess RGB-D apple dataset of Bortolotti et al., Univ. of Bologna): 102 orchard frames taken with
an Intel RealSense D435i (colour 1920 x 1080, depth aligned to colour, metres), file names give the capture date
(June to October 2022); every apple has a box labelled ripe / unripe (label rule of the dataset: mostly red / mostly
green) and, for some apples, a measured diameter.

For every labelled apple (box >= 30 px, >= 50% valid sensor depth):
  * crop = box + 15% margin; sensor depth -> closeness in [0, 1] (holes filled by the nearest valid pixel); the 29
    hand-crafted features inside the depth-assisted mask and the 13 3D features of the main pipeline (mode mask3d)
  * the same 13 3D features from Depth Anything V2 Small relative depth (full frame at input 518, then cropped)
  * 4 metric features that only a metric sensor provides: width and height of the box times the median distance
    (proportional to physical size; same camera throughout), and the std and 5-95% range of the distance inside the
    mask (relief, mm)
Targets
  A  ripe / unripe label: random forest, GroupKFold(5) over frames, weighted F1
  B  capture date (day of year), an observer-free time axis: random-forest regressor, leave-one-date-out; MAE in days
     and Spearman rho
Feature sets: chromatic (14), achromatic (15), 3D sensor (13), 3D monocular (13), metric (4), and colour plus each.
Paired differences: group bootstrap over frames (2,000 resamples) of the per-apple errors.
Usage: python revision3_fuji_sensor.py [<dataset folder with train/val/test>]   (without a folder: from the stored features)
Output: outputs/revision3/fuji_sensor/
"""
import glob, json, os, re, sys
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as nd, stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from app import BASE_FEATURE_NAMES, DEPTH_FEATURE_NAMES, FruitRipenessDetection
from depth_utils import DEFAULT_DATA_FOLDER, DepthEstimator, normalize_depth

OUT = os.path.join('outputs', 'revision3', 'fuji_sensor')
os.makedirs(OUT, exist_ok=True)
NAMES = list(BASE_FEATURE_NAMES) + list(DEPTH_FEATURE_NAMES)
ACHRO = ['v_mean', 'v_std', 'l_mean', 'l_std', 'contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation',
         'compactness', 'aspect_ratio', 'extent', 'solidity', 'area', 'perimeter']
CHROMA = [n for n in BASE_FEATURE_NAMES[:18] if n not in ACHRO]
D3S = [f'{n}_sensor' for n in DEPTH_FEATURE_NAMES]
D3M = [f'{n}_mono' for n in DEPTH_FEATURE_NAMES]
METRIC = ['size_w', 'size_h', 'relief_std_mm', 'relief_range_mm']
SETS = {'chromatic': CHROMA, 'achromatic': ACHRO, '3D sensor': D3S, '3D monocular': D3M, 'metric': METRIC,
        'chromatic + 3D sensor': CHROMA + D3S, 'chromatic + 3D monocular': CHROMA + D3M,
        'chromatic + metric': CHROMA + METRIC, 'chromatic + 3D sensor + metric': CHROMA + D3S + METRIC}


def closeness(z):
    """metric depth (0 = hole) -> [0, 1], brighter = closer; holes take the nearest valid value"""
    valid = z > 0
    if not valid.all():
        idx = nd.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        z = z[tuple(idx)]
    return normalize_depth(-z)


def extract(root):
    cache = os.path.join(OUT, 'features.csv')
    if os.path.exists(cache):
        return pd.read_csv(cache)
    if root is None:
        sys.exit(__doc__)
    labels = {}
    for j in glob.glob(os.path.join(root, '**', '*_via_final.json'), recursive=True):
        d = json.load(open(j))
        d = d.get('_via_img_metadata', d)
        for v in d.values():
            if re.match(r'\d{4}_\d\d_\d\d', v['filename']):
                labels[v['filename'][:-4]] = v['regions']
    est = DepthEstimator(input_size=518)
    det = FruitRipenessDetection(DEFAULT_DATA_FOLDER, 'mask3d')
    rows = []
    for k, (stem, regions) in enumerate(sorted(labels.items())):
        fi = glob.glob(os.path.join(root, '**', 'images', '**', stem + '.png'), recursive=True)
        fd = glob.glob(os.path.join(root, '**', 'depths', '**', stem + '.npy'), recursive=True)
        if not fi or not fd:
            print('missing', stem, flush=True)
            continue
        img = cv2.cvtColor(cv2.imdecode(np.fromfile(fi[0], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        z = np.load(fd[0]).astype(np.float32)
        mono = est.predict(img)
        mono = cv2.resize(mono, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        date = pd.Timestamp(stem[:10].replace('_', '-'))
        for a, r in enumerate(regions):
            s = r['shape_attributes']
            if s.get('name') != 'rect' or min(s['width'], s['height']) < 30:
                continue
            m = int(0.15 * max(s['width'], s['height']))
            y0, y1 = max(0, s['y'] - m), min(img.shape[0], s['y'] + s['height'] + m)
            x0, x1 = max(0, s['x'] - m), min(img.shape[1], s['x'] + s['width'] + m)
            zc = z[y0:y1, x0:x1]
            inner = z[s['y']:s['y'] + s['height'], s['x']:s['x'] + s['width']]
            if (inner > 0).mean() < 0.5:
                continue
            crop = img[y0:y1, x0:x1]
            xs = det.extract_features(crop, closeness(zc))
            xm = det.extract_features(crop, normalize_depth(mono[y0:y1, x0:x1]))
            _, _, mask = det.compute_mask(crop, closeness(zc))
            mask = cv2.resize(mask.astype(np.uint8), (zc.shape[1], zc.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
            zv = zc[mask & (zc > 0)] if (mask & (zc > 0)).sum() >= 20 else inner[inner > 0]
            dist = float(np.median(zv))
            rows.append({'frame': stem, 'apple': a, 'date': str(date.date()), 'doy': int(date.dayofyear),
                         'ripe': int(r['region_attributes'].get('Ripeness', '').lower() == 'ripe'),
                         'diameter_mm': r['region_attributes'].get('Diameter', -1), 'dist_m': dist,
                         **dict(zip(NAMES, xs)), **dict(zip(D3M, xm[len(BASE_FEATURE_NAMES):])),
                         'size_w': s['width'] * dist, 'size_h': s['height'] * dist,
                         'relief_std_mm': 1000 * float(np.std(zv)),
                         'relief_range_mm': 1000 * float(np.subtract(*np.percentile(zv, [95, 5])))})
        print(k, stem, len(rows), flush=True)
    df = pd.DataFrame(rows).rename(columns=dict(zip(DEPTH_FEATURE_NAMES, D3S)))
    df.to_csv(cache, index=False)
    return df


def boot_pairs(err, groups, B=2000, seed=42):
    """group bootstrap of mean per-apple values; err: dict name -> per-apple array"""
    ug, inv = np.unique(groups, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(ug))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))]) for _ in range(B)]


def main(root):
    df = extract(root)
    df = df.dropna(subset=CHROMA + D3S + D3M + METRIC).reset_index(drop=True)
    frames = df['frame'].values
    info = {'apples': len(df), 'frames': df['frame'].nunique(), 'dates': df['date'].nunique(),
            'ripe': int(df['ripe'].sum()), 'unripe': int((1 - df['ripe']).sum()),
            'first_date': df['date'].min(), 'last_date': df['date'].max(),
            'median_dist_m': df['dist_m'].median()}
    pd.Series(info).to_csv(os.path.join(OUT, 'data_summary.csv'), header=['value'])
    print(pd.Series(info).to_string())
    picks = boot_pairs(None, frames)
    # A: ripe / unripe
    y = df['ripe'].values
    pa, rowsa = {}, []
    for name, cols in SETS.items():
        p = np.zeros(len(df))
        for tr, te in GroupKFold(5).split(df, y, frames):
            rf = RandomForestClassifier(300, random_state=42, n_jobs=-1).fit(df.loc[tr, cols], y[tr])
            p[te] = rf.predict(df.loc[te, cols])
        pa[name] = p
        rowsa.append({'set': name, 'n_features': len(cols), 'weighted_f1': f1_score(y, p, average='weighted')})
    ta = pd.DataFrame(rowsa)
    # B: capture date
    t = df['doy'].values.astype(float)
    pb, rowsb = {}, []
    for name, cols in SETS.items():
        p = np.zeros(len(df))
        for tr, te in LeaveOneGroupOut().split(df, t, df['date'].values):
            rf = RandomForestRegressor(300, random_state=42, n_jobs=-1, min_samples_leaf=3).fit(df.loc[tr, cols], t[tr])
            p[te] = rf.predict(df.loc[te, cols])
        pb[name] = p
        rowsb.append({'set': name, 'n_features': len(cols), 'mae_days': np.mean(np.abs(p - t)),
                      'spearman': stats.spearmanr(p, t)[0]})
    tb = pd.DataFrame(rowsb)
    # paired contrasts with group-bootstrap CIs
    contrasts = [('chromatic + 3D sensor', 'chromatic'), ('chromatic + 3D monocular', 'chromatic'),
                 ('chromatic + metric', 'chromatic'), ('chromatic + 3D sensor + metric', 'chromatic'),
                 ('3D sensor', '3D monocular')]
    crow = []
    for a, b in contrasts:
        ca = (pa[a] == y).astype(float) - (pa[b] == y).astype(float)          # accuracy difference per apple
        cb = np.abs(pb[a] - t) - np.abs(pb[b] - t)                          # absolute-error difference (days)
        da = [100 * (f1_score(y[i], pa[a][i], average='weighted') - f1_score(y[i], pa[b][i], average='weighted'))
              for i in picks]
        db = [cb[i].mean() for i in picks]
        crow.append({'contrast': f'{a} minus {b}',
                     'label_f1_diff_points': 100 * (f1_score(y, pa[a], average='weighted') - f1_score(y, pa[b], average='weighted')),
                     'label_ci_lo': np.percentile(da, 2.5), 'label_ci_hi': np.percentile(da, 97.5),
                     'date_mae_diff_days': cb.mean(), 'date_ci_lo': np.percentile(db, 2.5),
                     'date_ci_hi': np.percentile(db, 97.5)})
    tc = pd.DataFrame(crow)
    # how much the labels follow the date
    by_date = df.groupby('date').agg(apples=('ripe', 'size'), ripe_share=('ripe', 'mean'),
                                     size_w=('size_w', 'median'), a_mean=('a_mean', 'median')).reset_index()
    ta.to_csv(os.path.join(OUT, 'label_f1.csv'), index=False)
    tb.to_csv(os.path.join(OUT, 'date_regression.csv'), index=False)
    tc.to_csv(os.path.join(OUT, 'contrasts.csv'), index=False)
    by_date.to_csv(os.path.join(OUT, 'by_date.csv'), index=False)
    with pd.option_context('display.width', 200, 'display.precision', 3):
        print(ta, tb, tc, by_date, sep='\n\n')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
