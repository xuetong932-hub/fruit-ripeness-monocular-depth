"""Revision 3: does a depth SENSOR keep more fine surface structure than monocular relative depth?

External data: Goh et al., Scientific Data 12:687 (2025), Figshare doi:10.6084/m9.figshare.28574489 (Apache-2.0),
folder ffb-localization: 400 outdoor oil-palm frames from an Intel RealSense D455f, colour 1280 x 720 with the depth
map aligned to it (rs.align, z16, millimetres). These frames carry no ripeness labels, so only the depth itself is
compared.

Per frame: Grounding DINO (tiny), prompt "oil palm fruit bunch.", box threshold 0.3, SAM 2.1 (Hiera-S) on each box
-> one mask per bunch. Per bunch with >= 1,000 pixels and >= 60% valid sensor depth, on the valid pixels:
  * fine-scale share at sigma = 2 px (and 1, 4): fraction of the variance (2-98% clipped) removed by a Gaussian
    low-pass, computed with normalised convolution so that holes do not leak in; the measure of the manuscript,
    applied to sensor depth Z, to Depth Anything V2 Small (input 518) and to the grey-level image
  * Spearman rho between the monocular output (larger = closer) and -Z inside the bunch and over the frame
The sensor share is an upper bound for structure, because it also contains sensor noise.

usage: python revision3_palm_depth.py <ffb-localization folder>   (STRIDE=4: every fourth frame, as reported)
writes outputs/revision3/palm_depth/{per_bunch.csv, summary.csv}"""
import os, sys, glob
import numpy as np, pandas as pd, cv2, torch
from PIL import Image
from scipy import ndimage as nd
from scipy.stats import spearmanr

OUT = os.path.join('outputs', 'revision3', 'palm_depth')
os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def imread(p):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def fine_share(x, valid, sigma):
    v = x[valid]
    lo, hi = np.percentile(v, [2, 98])
    if hi <= lo:
        return np.nan
    x = np.clip(x, lo, hi) * valid
    w = nd.gaussian_filter(valid.astype(float), sigma)
    lp = nd.gaussian_filter(x, sigma) / np.maximum(w, 1e-6)
    r = (x - lp)[valid]
    return float(np.var(r) / np.var(np.clip(v, lo, hi)))


def main(root):
    from transformers import (AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Processor, Sam2Model,
                              AutoImageProcessor, AutoModelForDepthEstimation)
    gp = AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-tiny')
    gm = AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-tiny').to(dev).eval()
    sp = Sam2Processor.from_pretrained('facebook/sam2.1-hiera-small')
    sm = Sam2Model.from_pretrained('facebook/sam2.1-hiera-small').to(dev).eval()
    dp = AutoImageProcessor.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf')
    dm = AutoModelForDepthEstimation.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf').to(dev).eval()
    rows = []
    rgbs = sorted(glob.glob(os.path.join(root, 'rgb_images', 'rgb_*.png')))[:int(os.environ.get('LIMIT', 10**6))][::int(os.environ.get('STRIDE', 1))]
    for k, f in enumerate(rgbs):
        i = os.path.basename(f)[4:8]
        rgb = imread(f)
        z = np.array(Image.open(os.path.join(root, 'depth_maps', f'depth_{i}.png'))).astype(float)
        H, W = z.shape
        im = Image.fromarray(rgb)
        with torch.no_grad():
            inp = gp(images=im, text='oil palm fruit bunch.', return_tensors='pt').to(dev)
            det = gp.post_process_grounded_object_detection(gm(**inp), inp.input_ids, threshold=0.3,
                                                            text_threshold=0.25, target_sizes=[(H, W)])[0]
            boxes = det['boxes'].cpu().numpy()
            if len(boxes) == 0:
                continue
            sin = sp(images=im, input_boxes=[[b.tolist() for b in boxes]], return_tensors='pt').to(dev)
            so = sm(**sin, multimask_output=False)
            masks = sp.post_process_masks(so.pred_masks.cpu(), sin['original_sizes'])[0][:, 0].numpy() > 0
            di = dp(images=im, return_tensors='pt', size={'height': 518, 'width': 518 * W // H // 14 * 14}).to(dev)
            mono = torch.nn.functional.interpolate(dm(**di).predicted_depth[:, None], size=(H, W), mode='bicubic',
                                                   align_corners=False)[0, 0].cpu().numpy()
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
        fv = (z > 0) & (z < 20000)
        rho_frame = spearmanr(mono[fv][::50], -z[fv][::50])[0] if fv.sum() > 1000 else np.nan
        for b, (box, m) in enumerate(zip(boxes, masks)):
            valid = m & (z > 0) & (z < 20000)
            if m.sum() < 1000 or valid.sum() < 0.6 * m.sum():
                continue
            ys, xs = np.where(m)
            pad = 12
            sl = (slice(max(0, ys.min() - pad), ys.max() + pad + 1), slice(max(0, xs.min() - pad), xs.max() + pad + 1))
            zc, mc, gc, vc = z[sl], mono[sl], grey[sl], valid[sl]
            r = {'frame': i, 'bunch': b, 'score': float(det['scores'][b]), 'area_px': int(m.sum()),
                 'valid_frac': valid.sum() / m.sum(), 'median_dist_mm': float(np.median(z[valid])),
                 'rho_bunch': spearmanr(mono[valid][::5], -z[valid][::5])[0], 'rho_frame': rho_frame}
            for s in (1, 2, 4):
                r[f'sensor_s{s}'] = fine_share(zc, vc, s)
                r[f'mono_s{s}'] = fine_share(mc, vc, s)
                r[f'grey_s{s}'] = fine_share(gc, vc, s)
            rows.append(r)
        if k % 10 == 0:
            print(k, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'per_bunch.csv'), index=False)
    summ = {'frames': len(rgbs), 'frames_with_bunch': df['frame'].nunique(), 'bunches': len(df),
            'median_dist_m': df['median_dist_mm'].median() / 1000, 'median_valid_frac': df['valid_frac'].median(),
            'median_rho_bunch': df['rho_bunch'].median(), 'median_rho_frame': df.drop_duplicates('frame')['rho_frame'].median()}
    for s in (1, 2, 4):
        for src in ('sensor', 'mono', 'grey'):
            summ[f'{src}_s{s}_median'] = df[f'{src}_s{s}'].median()
        summ[f'grey_over_sensor_s{s}'] = (df[f'grey_s{s}'] / df[f'sensor_s{s}']).median()
        summ[f'grey_over_mono_s{s}'] = (df[f'grey_s{s}'] / df[f'mono_s{s}']).median()
        summ[f'sensor_over_mono_s{s}'] = (df[f'sensor_s{s}'] / df[f'mono_s{s}']).median()
    pd.Series(summ).to_csv(os.path.join(OUT, 'summary.csv'), header=['value'])
    print(pd.Series(summ).round(4).to_string())


if __name__ == '__main__':
    main(sys.argv[1])
