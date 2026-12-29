"""
Revision 8: groups of pictures that belong together, and the folds built on them.

A group is a connected component of these links (always within one fruit type, across both classes):
  * local-feature match: every two pictures of the same fruit type were compared, directly and mirrored
    (revision8_allpairs.py), and linked when enough SIFT matches agree on one rotation + scale + shift
  * equal perceptual hash (dHash)
  * same source photograph, from the file names of the source collection (durian)
  * same banana, from the official file names: variety, stage and number (four views and their augmented copies)

  python revision8_groups.py threshold   # accepted share of pairs of DIFFERENT fruit types (all false) per threshold
  python revision8_groups.py folds       # -> outputs/folds.csv, outputs/revision8/group_summary.txt
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

OUT = os.path.join('outputs', 'revision8')
PAIRS = os.path.join(OUT, 'allpairs')
FRUITS = ('durian', 'guava', 'mango', 'papaya')
MIN_INLIERS, MIN_SHARE = 12, 0.2          # distinct agreeing matches; their share of all ratio-test matches
IMAGES = os.path.join(OUT, 'image_list.csv')     # the 21,952 images with dHash, and the groups and folds used before
CONFLICTS = os.path.join('outputs', 'extra', 'leakage', 'label_conflict_images.csv')


def accepted(R, n=MIN_INLIERS, share=MIN_SHARE):
    return (R[:, 2] >= n) & (R[:, 1] >= share * R[:, 0])


def components(n, a, b):
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]


def draw(f, rows, seed, k=5):
    """Grouped folds, stratified by fruit AND class"""
    out = np.full(len(rows), -1)
    s = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    for j, (_, te) in enumerate(s.split(rows, f.stratum.values[rows], f.group.values[rows])):
        out[te] = j
    return out


def threshold():
    rows = []
    for name in ('control',) + FRUITS:
        z = np.load(os.path.join(PAIRS, f'{name}.npz'))
        n = len(z['index'])
        total = 2 * (6 * 500 * 500 if name == 'control' else n * (n - 1) // 2)
        for t in (8, 10, 12, 15, 20):
            ok = accepted(z['matches'], t)
            row = {'set': name, 'min_inliers': t, 'comparisons': total, 'accepted': int(ok.sum()),
                   'per_million': 1e6 * ok.sum() / total}
            if name != 'control':
                s = np.sort(np.bincount(components(n, *z['pairs'][ok][:, :2].T)))
                row.update(groups=len(s), largest=int(s[-1]))
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, 'threshold.csv'), index=False)
    print(d.to_string(index=False))


def folds():
    f = pd.read_csv(IMAGES, dtype={'dhash': str})
    n, row = len(f), pd.Series(np.arange(len(f)), index=f.path)
    A, B = [], []

    def same(keys, rows):
        s = pd.DataFrame({'k': np.asarray(keys), 'r': np.asarray(rows)})
        A.append(s.r.values)
        B.append(s.groupby('k').r.transform('min').values)

    for fruit in FRUITS:
        z = np.load(os.path.join(PAIRS, f'{fruit}.npz'))
        I = row[z['paths']].values
        p = z['pairs'][accepted(z['matches'])]
        A.append(I[p[:, 0]])
        B.append(I[p[:, 1]])
        same(f.dhash.values[I], I)
    b = pd.read_csv(os.path.join(OUT, 'banana_fruit_id.csv'))
    same(b.fruit, row[b.path].values)
    d = pd.read_csv(os.path.join('outputs', 'revision6', 'durian_source.csv'))
    same(d.duriandb_file.str.split('/').str[-1].str.split('.rf.').str[0], row[d.path].values)
    lab = components(n, np.concatenate(A), np.concatenate(B))
    assert pd.crosstab(lab, f.fruit).gt(0).sum(axis=1).max() == 1
    old = f.fold_all.copy()
    f['group'] = lab
    f['stratum'] = f.fruit + '_' + f.label
    f['fold_all'] = draw(f, np.arange(n), 42)
    for fruit in f.fruit.unique():
        i = np.flatnonzero((f.fruit == fruit).values)
        f.loc[i, 'fold_fruit'] = draw(f, i, 42)
    for c in ('fold_all', 'fold_fruit'):
        assert f.groupby('group')[c].nunique().max() == 1, c
    f.to_csv(os.path.join('outputs', 'folds.csv'), index=False, lineterminator='\n')

    keep = ~f.path.isin(pd.read_csv(CONFLICTS).path).values
    k = f[keep]
    size = k.groupby('group').size()
    mixed = k.groupby('group').label.nunique()
    c = k.assign(old=old[keep]).groupby('group').old.nunique()
    cross = k.group.isin(c[c > 1].index)
    s = k.groupby('fruit').agg(images=('path', 'size'), groups=('group', 'nunique'))
    s['largest_group'] = k.groupby(['fruit', 'group']).size().groupby('fruit').max()
    s['images_alone'] = k[k.group.map(size) == 1].groupby('fruit').size()
    s['images_in_two_label_groups'] = k[k.group.isin(mixed[mixed > 1].index)].groupby('fruit').size()
    s['pct_related_across_old_folds'] = 100 * cross.groupby(k.fruit).mean()
    s = s.fillna(0)
    txt = [f'cleaned images {len(k)}, groups {len(size)}, largest {size.max()}, alone {(size == 1).sum()}, '
           f'related picture in another OLD fold {100 * cross.mean():.1f}%', s.round(1).to_string(),
           pd.crosstab(k.fold_all, k.stratum, margins=True).to_string(),
           'ripe share per single-fruit fold', k.assign(r=k.y == 0).groupby(['fruit', 'fold_fruit']).r.mean().unstack().round(2).to_string()]
    open(os.path.join(OUT, 'group_summary.txt'), 'w', encoding='utf-8').write('\n\n'.join(txt))
    print('\n\n'.join(txt))


if __name__ == '__main__':
    {'threshold': threshold, 'folds': folds}[sys.argv[1]]()
