"""
Revision 8: compare EVERY two pictures of the same fruit type, directly and mirrored (GPU).

SIFT, long side 512 px, at most 512 strongest key points per picture. All pairs are counted on the GPU with the
ratio test (0.75); pairs with at least 10 matches are then checked on the CPU for one common rotation + scale +
shift (RANSAC, 5 px). 'control' does the same for pictures of two DIFFERENT fruit types, where every accepted pair
is false by construction, so the acceptance threshold can be set from data.

  python revision8_allpairs.py durian guava mango papaya control --images kaggle_in --folds folds.csv --out allpairs
"""
import os
import glob
import time
import argparse
import cv2
import numpy as np
import pandas as pd
import torch
from multiprocessing import Pool

SIDE, NF, MIN_MATCH = 512, 512, 10
FEAT = {}


def sift(path):
    cv2.setNumThreads(1)
    g = cv2.imdecode(np.fromfile(path, np.uint8), 0)
    s = SIDE / max(g.shape)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = []
    for im in (g, g[:, ::-1].copy()):
        k, d = cv2.SIFT_create(NF).detectAndCompute(im, None)
        xy, de = np.zeros((NF, 2), np.float32), np.zeros((NF, 128), np.float32)
        n = 0 if d is None else min(NF, len(k))
        if n:
            o = np.argsort([-x.response for x in k])[:n]
            xy[:n] = np.float32([k[i].pt for i in o])
            de[:n] = d[o] / np.maximum(np.linalg.norm(d[o], axis=1, keepdims=True), 1e-6)
        out.append((xy, de, n))
    return out


def verify(job):
    a, b, m = job
    xa, da, na = [v[a] for v in FEAT['d']]
    xb, db, nb = [v[b] for v in FEAT['m' if m else 'd']]
    D = 2 - 2 * da[:na].astype(np.float32) @ db[:nb].astype(np.float32).T
    j = np.argpartition(D, 1, axis=1)[:, :2]
    v = np.take_along_axis(D, j, 1)
    o = v.argsort(1)
    v, j = np.take_along_axis(v, o, 1), np.take_along_axis(j, o, 1)
    g = v[:, 0] < 0.5625 * v[:, 1]
    if g.sum() < 8:
        return int(g.sum()), 0, 0
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    _, q = cv2.estimateAffinePartial2D(xa[:na][g], xb[:nb][j[g, 0]], ransacReprojThreshold=5)
    if q is None:
        return int(g.sum()), 0, 0
    q = q.ravel().astype(bool)
    return int(g.sum()), int(q.sum()), len(np.unique(j[g, 0][q]))          # distinct targets guard against collapse


@torch.no_grad()
def count(A, B, same, ba=16, bb=256):
    """pairs (a, b) with at least MIN_MATCH ratio-test matches; a < b if both sides are the same pictures"""
    hits = []
    for i in range(0, len(A), ba):
        x = A[i:i + ba].cuda().half()
        for j in range(i if same else 0, len(B), bb):
            y = B[j:j + bb].cuda().half()
            s = torch.einsum('akd,bld->abkl', x, y)
            t = s.topk(2, dim=-1).values.float()
            d = 2 - 2 * t
            c = (d[..., 0] < 0.5625 * d[..., 1]).sum(-1)
            p = (c >= MIN_MATCH).nonzero().cpu().numpy() + [i, j]
            hits.append(p[p[:, 0] < p[:, 1]] if same else p)
    return np.concatenate(hits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('sets', nargs='+')
    p.add_argument('--images', default='kaggle_in')
    p.add_argument('--folds', default='folds.csv')
    p.add_argument('--out', default='allpairs')
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    f = pd.read_csv(a.folds)
    files = {'/'.join(x.replace('\\', '/').split('/')[-2:]): x
             for x in glob.glob(os.path.join(a.images, '*-rgb', '**', '*.jpg'), recursive=True)}
    for name in a.sets:
        t0 = time.time()
        if name == 'control':
            I = np.concatenate([np.random.default_rng(0).choice(np.flatnonzero(f.fruit == x), 500, replace=False)
                                for x in ('durian', 'guava', 'mango', 'papaya')])
        else:
            I = np.flatnonzero(f.fruit == name)
            if a.limit:
                I = I[:a.limit]
        with Pool(25) as pool:
            r = pool.map(sift, [files[x] for x in f.path.values[I]], chunksize=16)
        for k, key in enumerate(('d', 'm')):
            FEAT[key] = (np.stack([x[k][0] for x in r]), np.stack([x[k][1] for x in r]).astype(np.float16),
                         np.array([x[k][2] for x in r]))
        t1 = time.time()
        T = {k: torch.from_numpy(FEAT[k][1]) for k in 'dm'}
        P = [np.c_[count(T['d'], T[k], True), ] for k in 'dm']
        P = np.vstack([np.c_[q, np.full(len(q), m)] for m, q in enumerate(P)]).astype(int)
        if name == 'control':
            P = P[P[:, 0] // 500 != P[:, 1] // 500]
        t2 = time.time()
        with Pool(25) as pool:
            R = np.array(pool.map(verify, [tuple(x) for x in P], chunksize=64)).reshape(-1, 3)
        np.savez_compressed(os.path.join(a.out, f'{name}.npz'), index=I, paths=np.array(list(f.path.values[I]), 'U'), pairs=P, matches=R)
        n = len(I) * (len(I) - 1) // 2 if name != 'control' else 6 * 500 * 500
        print(name, len(I), 'pictures,', n, 'pairs x 2; candidates', len(P),
              {t: int((R[:, 2] >= t).sum()) for t in (8, 10, 12, 15, 20, 30)},
              f'features {t1 - t0:.0f} s, all pairs {t2 - t1:.0f} s, check {time.time() - t2:.0f} s', flush=True)


if __name__ == '__main__':
    main()
