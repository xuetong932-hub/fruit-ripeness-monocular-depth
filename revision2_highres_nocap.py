"""Revision 2, resolution check without the 512-pixel pre-shrink (plan item R1-5).
The original DepthEstimator.predict shrinks every photo to a long side of 512 before the processor resizes it to the
model input size, so 518/1,022-pixel inputs were partly upsampled. Here the full-resolution photo goes to the processor
(which keeps the aspect ratio, scales one side to the chosen size and rounds both sides to multiples of 14), and the predicted depth is resampled to one fixed output grid
per image (the saved-depth grid, long side <= 512), so that the high-frequency share is measured on the same pixels at
every input size. Same 320 images, same fixed mask, same hf_ratio as run_highres. AUC direction is fixed in advance:
ripe = positive class, score = depth high-frequency share (sigma = 2); values below 0.5 mean the opposite direction.
Writes outputs/revision2/highres_nocap/{per_image,summary}.csv."""
import os, sys, time
import cv2, numpy as np, pandas as pd
import revision2_experiments as r2
import depth_utils
from sklearn.metrics import roc_auc_score

OUT = os.path.join('outputs', 'revision2', 'highres_nocap')
os.makedirs(OUT, exist_ok=True)
sizes = [int(s) for s in sys.argv[1:]] or [364, 518, 1022]
old = pd.read_csv(os.path.join('outputs', 'revision2', 'highres', 'per_image.csv'))
sample = old.drop_duplicates('path')[['path', 'fruit', 'label', 'y']]
longs = pd.read_csv(os.path.join('outputs', 'revision2', 'image_long_side.csv')).set_index('path')['long']
depth_utils.MAX_SAVE_SIDE = 10 ** 6  # disable the pre-shrink inside predict()
import torch

rows = []
for size in sizes:
    est = depth_utils.DepthEstimator(input_size=size)
    t0 = time.time()
    for key in sample['path']:
        img = r2.to_rgb(r2.read_image(key))
        try:
            depth = est.predict(img)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); est.model.to('cpu'); est.device = 'cpu'
            depth = est.predict(img)
        H, W = img.shape[:2]
        sc = min(1.0, 512 / max(H, W))
        h, w = int(round(H * sc)), int(round(W * sc))  # fixed output grid, as the saved depth maps
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_AREA)
        depth = (depth - depth.min()) / max(depth.max() - depth.min(), 1e-6)
        im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        small = cv2.resize(im, (r2.DEPTH_FEATURE_SIZE, r2.DEPTH_FEATURE_SIZE), interpolation=cv2.INTER_AREA)
        ds_ref = cv2.resize(r2.read_depth(key), (r2.DEPTH_FEATURE_SIZE, r2.DEPTH_FEATURE_SIZE), interpolation=cv2.INTER_AREA)
        m, fb = r2.depth_colour_mask(small, ds_ref)
        mask = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        r = max(1, int(0.03 * min(h, w)))
        inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
        if inner.sum() < 200:
            inner = mask.astype(bool)
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        row = {'path': key, 'size': size, 'fallback': fb, 'long_side': int(longs[key])}
        for sigma in (1.0, 2.0, 4.0):
            row[f'hf_gray_s{sigma:g}'] = r2.hf_ratio(gray, inner, sigma)
            row[f'hf_depth_s{sigma:g}'] = r2.hf_ratio(depth, inner, sigma)
        rows.append(row)
    print(f'size {size}: {time.time() - t0:.0f} s on {est.device}', flush=True)
    del est
    torch.cuda.empty_cache()

df = sample.merge(pd.DataFrame(rows), on='path')
df.to_csv(os.path.join(OUT, 'per_image.csv'), index=False)
s = df[~df['fallback']].dropna()
out = []
for size, g in s.groupby('size'):
    for fruit in ['all', 'banana', 'durian', 'guava', 'mango', 'papaya']:
        h = g if fruit == 'all' else g[g['fruit'] == fruit]
        row = {'size': size, 'fruit': fruit, 'n': len(h), 'n_native_ge_size': int((h['long_side'] >= size).sum())}
        for sigma in ('1', '2', '4'):
            row[f'depth_median_s{sigma}'] = h[f'hf_depth_s{sigma}'].median()
            row[f'gray_to_depth_s{sigma}'] = h[f'hf_gray_s{sigma}'].median() / h[f'hf_depth_s{sigma}'].median()
        row['auc_ripe_s2'] = roc_auc_score(1 - h['y'], h['hf_depth_s2']) if h['y'].nunique() == 2 else np.nan
        out.append(row)
summ = pd.DataFrame(out)
summ.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
print(summ.round(4).to_string(index=False))
