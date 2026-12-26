"""CPU latency of the revision-2 pipelines, measured exactly as extra_experiments.py efficiency (100 images, 20 per
fruit, 5 warm-up, batch 1, 4 torch threads, decoded RGB in memory -> class probability, random-init network weights):
EfficientNet-B0 RGB-D late fusion and cross-attention (both including depth estimation at 364 px), and the colour-mask
hand-crafted pipeline with a random forest. EfficientNet-B0 RGB-D early fusion and the plain hand-crafted RF are
timed again as anchors to check that the machine matches the earlier run."""
import os, time, sys
import numpy as np, pandas as pd
import torch, timm
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
import extra_experiments as ee
import revision2_experiments as r2
from dl_baselines import FusionNet
from depth_utils import DepthEstimator, DEFAULT_DATA_FOLDER

N, WARM, THREADS = 100, 5, 4
torch.set_num_threads(THREADS)
folds = ee.load_folds()
y = folds['y'].values
sample = folds.groupby('fruit').sample(N // 5, random_state=42)['path'].tolist()
images = [ee.to_rgb(ee.read_image(k)) for k in sample]
print(f"{len(images)} images, CPU: {ee._cpu_name()}, torch threads: {torch.get_num_threads()}", flush=True)
depth_est = DepthEstimator(device='cpu', input_size=364)

models = ee.make_models(['Random Forest'])


def fitted(X):
    sc = StandardScaler().fit(X)
    return sc, clone(models['Random Forest']).fit(sc.transform(X), y)


cm_X = np.load(os.path.join('outputs', 'revision2', 'colourmask', 'colourmask_features.npz'))['X']
rf_cm = fitted(cm_X)
rf_base = fitted(ee.load_cached('baseline', folds))
det_base = ee.FruitRipenessDetection(DEFAULT_DATA_FOLDER, 'baseline')
gm = r2._GivenMask()


def colourmask(img):
    small = r2.cv2.resize(img, (r2.DEPTH_FEATURE_SIZE, r2.DEPTH_FEATURE_SIZE), interpolation=r2.cv2.INTER_AREA)
    m, _ = r2.depth_colour_mask(small, None)
    gm.given = m
    sc, rf = rf_cm
    return rf.predict_proba(sc.transform(gm.extract_features(img, None)[None]))


def baseline(img):
    sc, rf = rf_base
    return rf.predict_proba(sc.transform(det_base.extract_features(img, None)[None]))


nets = {'EfficientNet-B0 RGB-D early': timm.create_model('efficientnet_b0', pretrained=False, num_classes=2, in_chans=4).eval(),
        'EfficientNet-B0 RGB-D late': FusionNet('efficientnet_b0', 'late', pretrained=False).eval(),
        'EfficientNet-B0 RGB-D x-attn': FusionNet('efficientnet_b0', 'xattn', pretrained=False).eval()}


def network(name, img):
    return nets[name](ee._to_tensor(img, 224, depth_est.predict(img)))


pipes = {'Hand-crafted (29) + RF (anchor)': baseline, 'Hand-crafted + colour mask + RF': colourmask,
         **{n: (lambda im, n=n: network(n, im)) for n in nets}}
rows = []
with torch.no_grad():
    for name, fn in pipes.items():
        for im in images[:WARM]:
            fn(im)
        t = []
        for im in images:
            t0 = time.perf_counter()
            fn(im)
            t.append((time.perf_counter() - t0) * 1000)
        p = sum(q.numel() for q in nets[name].parameters()) / 1e6 if name in nets else np.nan
        rows.append({'pipeline': name, 'net_params_M': p, 'cpu_ms_median': np.median(t),
                     'cpu_ms_q1': np.percentile(t, 25), 'cpu_ms_q3': np.percentile(t, 75)})
        print(f"{name}: {np.median(t):.1f} ms", flush=True)
df = pd.DataFrame(rows)
df['cpu'] = ee._cpu_name()
os.makedirs(os.path.join('outputs', 'revision2', 'latency'), exist_ok=True)
df.to_csv(os.path.join('outputs', 'revision2', 'latency', 'latency.csv'), index=False)
print(df.round(1).to_string(index=False))
