"""Do copies of one photograph cross folds after groups of more than 500 images are split again at 4 bits?
For every image of a re-split group, find images of the same 6-bit group in another 4-bit subgroup that show the same
photograph (grey, 64 x 64, best of eight flips/rotations, mean absolute difference < 5 grey levels)."""
import os, sys
import cv2, numpy as np, pandas as pd
from joblib import Parallel, delayed
import revision2_experiments as r2
from extra_experiments import load_folds, read_image
from app import group_near_duplicates
from sklearn.model_selection import StratifiedGroupKFold
OUT = 'outputs/revision4'


def thumb(k):
    im = cv2.cvtColor(r2.to_rgb(read_image(k)), cv2.COLOR_RGB2GRAY)
    return cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)


if __name__ == '__main__':
    f = load_folds(); keep = r2.conflict_keep(f); f = f[keep].reset_index(drop=True)
    h = np.array([int(x, 16) for x in f.dhash], dtype=np.uint64); cl = (f.label + '_' + f.fruit).values
    g6, g4 = (np.asarray(group_near_duplicates(h, cl, t)).astype(np.int64) for t in (6, 4))
    s = pd.Series(g6).value_counts(); big = s[s > 500].index
    rows = []; same = []
    for b in big:
        ix = np.where(g6 == b)[0]
        T = np.array(Parallel(n_jobs=6, batch_size=32)(delayed(thumb)(k) for k in f.path[ix]), np.float32)
        S = np.stack([cv2.resize(t, (16, 16), interpolation=cv2.INTER_AREA).ravel() for t in T])
        hit = {}
        for fl in (0, 1):
            for r in range(4):
                U = np.rot90(T[:, :, ::-1] if fl else T, r, axes=(1, 2)); V = np.stack([cv2.resize(np.ascontiguousarray(t), (16, 16), interpolation=cv2.INTER_AREA).ravel() for t in U])
                d2 = (S ** 2).mean(1)[:, None] + (V ** 2).mean(1)[None] - 2 * S @ V.T / 256   # prefilter on 16 x 16, MAD<5 implies small RMS
                I, J = np.where((d2 < 150) & (g4[ix][:, None] != g4[ix][None]))
                for a in range(0, len(I), 4000):
                    m = np.abs(T[I[a:a + 4000]] - U[J[a:a + 4000]]).mean((1, 2))
                    for i, j, v in zip(I[a:a + 4000][m < 5], J[a:a + 4000][m < 5], m[m < 5]): hit[(ix[i], ix[j])] = min(v, hit.get((ix[i], ix[j]), 99))
        same += [(i, j, v) for (i, j), v in hit.items() if i < j]
        rows.append({'fruit': f.fruit[ix[0]], 'label': f.label[ix[0]], 'size': len(ix), 'subgroups_4bit': len(set(g4[ix])), 'pairs_same_photo_split': sum(1 for k in hit if k[0] < k[1]), 'images_involved': len({i for k in hit for i in k})})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/capped_groups.csv', index=False)
    P = pd.DataFrame(same, columns=['i', 'j', 'mad'])
    cap = g6.copy(); m = np.isin(g6, big); cap[m] = g4[m] + 10_000_000
    np.save(f'{OUT}/cap_groups.npy', cap); P.assign(a=f.path.values[P.i], b=f.path.values[P.j]).to_csv(f'{OUT}/capped_split_pairs.csv', index=False)
    y = f.y.values
    for sub in ['all', *[x for x in ('banana', 'mango') if x in set(f.fruit)]]:
        q = np.arange(len(f)) if sub == 'all' else np.where(f.fruit == sub)[0]
        fo = np.full(len(f), -1)
        for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(q, y[q], cap[q])): fo[q[te]] = k
        z = P[(fo[P.i] >= 0) & (fo[P.j] >= 0)]; c = z[fo[z.i] != fo[z.j]]
        print(sub, 'pairs of one photograph in different folds', len(c), 'images', len(set(c.i) | set(c.j)))
