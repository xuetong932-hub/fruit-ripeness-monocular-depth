"""How often does the SAM 2.1 mask cover the background instead of the fruit?  Screen: the mask covers more of the
image border than of the central region; compared with the depth-assisted mask, and drawn for visual inspection."""
import numpy as np, pandas as pd, cv2
from joblib import Parallel, delayed
import revision2_experiments as r2
from extra_experiments import load_folds, read_image
OUT = 'outputs/revision4'
f = load_folds(); keep = r2.conflict_keep(f); sam, fb = r2.load_sam(f)
b = np.zeros((160, 160), bool); b[:8] = b[-8:] = b[:, :8] = b[:, -8:] = True
c = np.zeros((160, 160), bool); c[56:104, 56:104] = True
border, centre = sam[:, b].mean(1), sam[:, c].mean(1)
def dm(k):
    _, s, d = r2._small(k); m, x = r2.depth_colour_mask(s, d); return np.packbits(m), x
cand = np.where(keep & ~fb & (centre < 0.5) & (border > centre))[0]
d = Parallel(n_jobs=6, batch_size=16)(delayed(dm)(f.path[i]) for i in cand)
M = np.array([np.unpackbits(m).reshape(160, 160).astype(bool) for m, _ in d])
iou = [(a & s).sum() / max((a | s).sum(), 1) for a, s in zip(M, sam[cand])]; inv = [(a & ~s).sum() / max((a | ~s).sum(), 1) for a, s in zip(M, sam[cand])]
t = pd.DataFrame({'path': f.path[cand].values, 'fruit': f.fruit[cand].values, 'label': f.label[cand].values, 'border': border[cand], 'centre': centre[cand], 'iou_depth': iou, 'iou_depth_inverted': inv})
t['inverted'] = t.iou_depth_inverted > t.iou_depth
t.to_csv(f'{OUT}/sam_inverted_candidates.csv', index=False)
n = f[keep & ~fb].fruit.value_counts(); g = t.groupby(['fruit', 'label']).inverted.agg(['size', 'sum']); print(n); print(g)
rng = np.random.default_rng(0); rows = []
for x in ('banana', 'durian', 'guava', 'mango', 'papaya'):
    q = t[(t.fruit == x) & t.inverted]; r = []
    for p in q.path.sample(min(8, len(q)), random_state=0):
        i = f.index[f.path == p][0]; im = cv2.resize(r2.to_rgb(read_image(p)), (160, 160)); cs, _ = cv2.findContours(sam[i].astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        im = im.copy(); im[~sam[i]] = im[~sam[i]] // 3; r.append(im)
    while len(r) < 8: r.append(np.full((160, 160, 3), 255, np.uint8))
    rows.append(np.hstack(r))
cv2.imwrite(f'{OUT}/sam_inverted.png', cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
