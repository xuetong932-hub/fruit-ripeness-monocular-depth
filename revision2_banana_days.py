# -*- coding: utf-8 -*-
"""
an external, time-anchored check. Public dataset banana_ripening_dataset_day0_to_day7
(Mendeley Data, doi:10.17632/d5tczj7fs7.2, CC BY 4.0): 36 bananas, each photographed once a day from day 0 to day 7.
Storage day is an ordinal ripening axis that does not depend on anyone's visual judgement.

For every image: resize to 512 px (long side, as the main data), Depth Anything V2 Small relative depth, the 29
hand-crafted features inside the depth-assisted mask and the 13 3D features (pipeline of the main study).
  1  within-banana Spearman correlation of every feature with storage day (median over bananas, sign test)
  2  storage day predicted from chromatic / achromatic / 3D features with a random-forest regressor,
     leave-bananas-out (GroupKFold, 6 folds): Spearman rho and MAE (days)
  3  photographs repeated across days (dHash distance <= 6 within a banana)
  4  P(unripe) from the random forest trained on the cleaned banana data (mask + 3D features)
Usage: python revision2_banana_days.py [<folder with Banana_ID_xxx/Day_k.jpg>]   (without a folder: from the stored features)
Output: outputs/revision2/banana_days/
"""
import glob
import os
import re
import sys

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import extra_experiments as ex
import revision2_experiments as r2
from app import BASE_FEATURE_NAMES, DEPTH_FEATURE_NAMES, FruitRipenessDetection, image_hash
from depth_utils import DEFAULT_DATA_FOLDER, DepthEstimator

OUT = os.path.join('outputs', 'revision2', 'banana_days')
NAMES = list(BASE_FEATURE_NAMES) + list(DEPTH_FEATURE_NAMES)
ACHRO = ['v_mean', 'v_std', 'l_mean', 'l_std', 'contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation',
         'compactness', 'aspect_ratio', 'extent', 'solidity', 'area', 'perimeter']
CHROMA = [n for n in BASE_FEATURE_NAMES[:18] if n not in ACHRO]
D3 = list(DEPTH_FEATURE_NAMES)


def extract(root):
    if root is None and not os.path.exists(os.path.join(OUT, 'features.csv')):
        sys.exit(__doc__)
    files = [] if root is None else sorted(glob.glob(os.path.join(root, '**', 'Banana_ID_*', 'Day_*.jpg'), recursive=True))
    cache = os.path.join(OUT, 'features.csv')
    if os.path.exists(cache):
        return pd.read_csv(cache)
    est = DepthEstimator(input_size=364)  # as for the main data
    det = FruitRipenessDetection(DEFAULT_DATA_FOLDER, 'mask3d')
    rows = []
    for k, f in enumerate(files):
        img = cv2.cvtColor(cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        s = 512 / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        depth = est.predict(img)
        x = det.extract_features(img, depth)
        m = re.search(r'Banana_ID_(\d+)[\\/]Day_(\d+)', f)
        rows.append({'banana': int(m.group(1)), 'day': int(m.group(2)), 'dhash': int(image_hash(img)),
                     **dict(zip(NAMES, x))})
        if k % 24 == 0:
            print(k, len(files), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def within_banana(df):
    rows = []
    for n in NAMES:
        rho = []
        for _, g in df.groupby('banana'):
            if g[n].nunique() > 1:
                rho.append(stats.spearmanr(g['day'], g[n])[0])
        rho = np.array(rho)
        pos = int((rho > 0).sum())
        rows.append({'feature': n, 'group': 'chromatic' if n in CHROMA else '3D' if n in D3 else 'achromatic',
                     'median_rho': np.median(rho), 'abs_median_rho': abs(np.median(rho)), 'bananas_positive': pos,
                     'bananas': len(rho), 'p_sign': stats.binomtest(pos, len(rho)).pvalue})
    t = pd.DataFrame(rows).sort_values('abs_median_rho', ascending=False)
    t.to_csv(os.path.join(OUT, 'within_banana_spearman.csv'), index=False)
    print(t.head(15).round(3).to_string(index=False))
    print(t.groupby('group').abs_median_rho.agg(['max', 'median']).round(3))
    return t


def predict_day(df):
    sets = {'chromatic (14)': CHROMA, 'achromatic (15)': ACHRO, '3D (13)': D3, 'chromatic + 3D': CHROMA + D3,
            'all 42': NAMES}
    rows = []
    for name, cols in sets.items():
        pred = np.zeros(len(df))
        for tr, te in GroupKFold(6).split(df, groups=df['banana']):
            m = RandomForestRegressor(300, random_state=42, n_jobs=-1).fit(df.iloc[tr][cols], df.iloc[tr]['day'])
            pred[te] = m.predict(df.iloc[te][cols])
        within = [stats.spearmanr(g['day'], pred[g.index])[0] for _, g in df.groupby('banana')]
        rows.append({'features': name, 'spearman_pooled': stats.spearmanr(df['day'], pred)[0],
                     'spearman_within_median': np.median(within), 'mae_days': np.abs(pred - df['day']).mean()})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'predict_day.csv'), index=False)
    print(t.round(3).to_string(index=False))


def repeats(df):
    rows = []
    for b, g in df.groupby('banana'):
        h = g.sort_values('day')['dhash'].astype(np.uint64).values
        for i in range(len(h)):
            for j in range(i + 1, len(h)):
                d = bin(int(h[i]) ^ int(h[j])).count('1')
                if d <= 6:
                    rows.append({'banana': b, 'day_a': int(g.sort_values('day')['day'].iloc[i]),
                                 'day_b': int(g.sort_values('day')['day'].iloc[j]), 'hamming': d})
    t = pd.DataFrame(rows, columns=['banana', 'day_a', 'day_b', 'hamming'])
    t.to_csv(os.path.join(OUT, 'repeated_photos.csv'), index=False)
    print('near-identical pairs within a banana:', len(t), 'bananas:', t['banana'].nunique())
    return t


def main_model(df):
    folds = ex.load_folds()
    keep = r2.conflict_keep(folds) & (folds['fruit'] == 'banana').values
    X = ex.load_cached('mask3d', folds)[keep]
    y = folds['y'].values[keep]
    sc = StandardScaler().fit(X)
    rf = RandomForestClassifier(100, random_state=42, n_jobs=-1).fit(sc.transform(X), y)
    df = df.copy()
    df['p_unripe'] = rf.predict_proba(sc.transform(df[NAMES].values))[:, 1]
    t = df.groupby('day')['p_unripe'].agg(['mean', 'median', lambda s: (s >= 0.5).mean()]).rename(
        columns={'<lambda_0>': 'share_unripe'})
    t.to_csv(os.path.join(OUT, 'main_model_by_day.csv'))
    print(t.round(3).to_string())


def clean_subset():
    """Bananas without repeated photographs only; per-banana MAE of chromatic vs chromatic + 3D (Wilcoxon)"""
    df = pd.read_csv(os.path.join(OUT, 'features.csv'))
    rep = pd.read_csv(os.path.join(OUT, 'repeated_photos.csv'))
    df = df[~df['banana'].isin(rep['banana'])].reset_index(drop=True)
    sets = {'chromatic (14)': CHROMA, 'achromatic (15)': ACHRO, '3D (13)': D3, 'chromatic + 3D': CHROMA + D3,
            'all 42': NAMES}
    rows, err = [], {}
    for name, cols in sets.items():
        pred = np.zeros(len(df))
        for tr, te in GroupKFold(6).split(df, groups=df['banana']):
            m = RandomForestRegressor(300, random_state=42, n_jobs=-1).fit(df.iloc[tr][cols], df.iloc[tr]['day'])
            pred[te] = m.predict(df.iloc[te][cols])
        e = pd.Series(np.abs(pred - df['day'].values)).groupby(df['banana']).mean()
        err[name] = e
        within = [stats.spearmanr(g['day'], pred[g.index])[0] for _, g in df.groupby('banana')]
        rows.append({'features': name, 'bananas': df['banana'].nunique(), 'images': len(df),
                     'spearman_pooled': stats.spearmanr(df['day'], pred)[0],
                     'spearman_within_median': np.median(within), 'mae_days': np.abs(pred - df['day']).mean()})
    t = pd.DataFrame(rows)
    for a, b in (('chromatic + 3D', 'chromatic (14)'), ('3D (13)', 'chromatic (14)')):
        d = err[a] - err[b]
        t.loc[t.features == a, f'mae_diff_vs_{b}'] = d.mean()
        t.loc[t.features == a, f'wilcoxon_p_vs_{b}'] = stats.wilcoxon(d).pvalue
    w = []
    for n in NAMES:
        rho = [stats.spearmanr(g['day'], g[n])[0] for _, g in df.groupby('banana') if g[n].nunique() > 1]
        w.append({'feature': n, 'group': 'chromatic' if n in CHROMA else '3D' if n in D3 else 'achromatic',
                  'median_rho': np.median(rho), 'bananas_positive': int((np.array(rho) > 0).sum()), 'bananas': len(rho)})
    w = pd.DataFrame(w)
    w['abs'] = w.median_rho.abs()
    w.sort_values('abs', ascending=False).drop(columns='abs').to_csv(
        os.path.join(OUT, 'within_banana_spearman_no_repeats.csv'), index=False)
    t.to_csv(os.path.join(OUT, 'predict_day_no_repeats.csv'), index=False)
    pd.set_option('display.width', 220)
    print(t.round(3).to_string(index=False))
    print(w.groupby('group')['abs'].agg(['max', 'median']).round(3))
    print(w.sort_values('abs', ascending=False).head(8).round(3).to_string(index=False))
    print(w[w.group == '3D'].sort_values('abs', ascending=False).head(4).round(3).to_string(index=False))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    df = extract(sys.argv[1] if len(sys.argv) > 1 else None)
    print(len(df), 'images,', df['banana'].nunique(), 'bananas')
    rep = repeats(df)
    within_banana(df)
    predict_day(df)
    main_model(df)
    clean_subset()
