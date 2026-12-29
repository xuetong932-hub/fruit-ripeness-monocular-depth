"""
Photographs of the cleaned data that still match a photograph with the opposite label (local-feature match with at least 30
distinct agreeing points). They always lie in one group and therefore in one fold. The stored predictions are scored
with and without them. -> outputs/revision8/residual_conflicts.csv, residual_conflict_images.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

IMAGES = pd.read_csv(os.path.join('outputs', 'revision8', 'image_list.csv')).path.values
G = pd.read_csv(os.path.join('outputs', 'folds.csv')).set_index('path')
OUT = set(pd.read_csv(os.path.join('outputs', 'extra', 'leakage', 'label_conflict_images.csv')).path)
rows = []
for fruit in ('durian', 'guava', 'papaya', 'mango'):
    z = np.load(os.path.join('outputs', 'revision8', 'allpairs', fruit + '.npz'))
    R = z['matches']
    ok = (R[:, 2] >= 30) & (R[:, 1] >= 0.2 * R[:, 0])
    a, b = (IMAGES[z['index'][z['pairs'][ok][:, k]]] for k in (0, 1))
    keep = np.array([u not in OUT and v not in OUT for u, v in zip(a, b)], bool) & (G.y.reindex(a).values != G.y.reindex(b).values)
    rows += [(fruit, p, G.group[p]) for p in sorted(set(a[keep]) | set(b[keep]))]
d = pd.DataFrame(rows, columns=['fruit', 'path', 'group'])
d.to_csv(os.path.join('outputs', 'revision8', 'residual_conflict_images.csv'), index=False)
print(d.groupby(['fruit', 'group']).size().to_string())
drop = set(d[d.fruit != 'mango'].path)          # mango: the same fruit photographed on different days, not a contradiction
f = lambda t: f1_score(t.y, t.prob >= 0.5, average='weighted')
res = []
for n in ('convnext_tiny_rgb_clean', 'efficientnet_b0_rgb_clean', 'efficientnet_b0_rgbd_clean', 'efficientnet_b0_rgbd_late_clean',
          'efficientnet_b0_rgbd_xattn_clean', 'yolo26s-cls_clean'):
    o = pd.read_csv(os.path.join('outputs', 'dl', n, 'oof_predictions.csv'))
    k = ~o.path.isin(drop)
    res.append((n, len(o), int((~k).sum()), f(o), f(o[k])))
r = pd.DataFrame(res, columns=['model', 'images', 'left_out', 'f1_all', 'f1_without'])
r['change_points'] = 100 * (r.f1_without - r.f1_all)
r.to_csv(os.path.join('outputs', 'revision8', 'residual_conflicts.csv'), index=False)
print(r.round(4).to_string())
