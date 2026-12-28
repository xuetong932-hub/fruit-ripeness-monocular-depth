"""Revision 2 figures from the networks retrained on the cleaned data (same style as make_revision_figures.py)
    gradcam   Fig. 10: (a) Grad-CAM of EfficientNet-B0 RGB vs early-fusion RGB-D on one test image per fruit,
              (b) pointing-game rate per fruit for the five networks (all five folds, SAM mask)
Usage: python revision2_dl_figures.py --cache outputs/dl_cache [gradcam]"""
import argparse, glob, os, re, sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import make_revision_figures as mf
from depth_utils import to_rgb as mf_to_rgb
from make_revision_figures import FRUITS, DOUBLE, COLORS, DARK_TEAL, CYAN, panel_label

mf.OUT = os.path.join('outputs', 'revision2', 'figures')
CAM = os.path.join('outputs', 'revision2', 'cam_clean')


def load_cams(name):
    cams, paths = [], []
    for f in sorted(glob.glob(os.path.join('outputs', 'dl', name, 'fold*_gradcam.npz'))):
        d = np.load(f, allow_pickle=False)
        cams.append(d['cam'].astype(np.float32))
        paths.append(d['paths'])
    paths = np.concatenate(paths)
    return np.concatenate(cams), {p: i for i, p in enumerate(paths)}


def fig_gradcam(cache):
    folds = pd.read_csv(os.path.join('outputs', 'folds.csv'))
    index = {p: i for i, p in enumerate(folds['path'])}
    from extra_experiments import read_image  # the 256 x 256 cache is not needed for five images
    sam = mf.load_sam_masks(len(folds))
    cams = {k: load_cams(k) for k in ('efficientnet_b0_rgb_clean', 'efficientnet_b0_rgbd_clean')}
    per = pd.read_csv(os.path.join(CAM, 'per_image.csv.gz'))
    per = per[per['mask'] == 'sam']
    ok = per.pivot_table(index='path', columns='model', values='correct').dropna()
    ok = set(ok[(ok == 1).all(axis=1)].index)  # all five networks correct, SAM mask not a fallback
    t = pd.read_csv('outputs/revision4/sam_inverted_candidates.csv')  # SAM masks that select the background
    ok -= set(t[(t.iou_depth_inverted > .8) & (t.iou_depth < .1)].path)
    rng = np.random.default_rng(0)
    marked = {'ripe papaya/255.jpg'}  # drawn images with a watermark are replaced by the next draw
    picks = []
    for f in FRUITS:
        cand = sorted(p for p in ok if folds['fruit'].values[index[p]] == f)
        p = cand[int(rng.integers(len(cand)))]
        while p in marked:
            p = cand[int(rng.integers(len(cand)))]
        picks.append(p)
    print('examples', picks)

    summ = per.groupby(['model', 'fruit'])['pointing'].mean().unstack()
    summ['all'] = per.groupby('model')['pointing'].mean()
    fig = plt.figure(figsize=(DOUBLE, 5.0))
    gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 1, 1.05], hspace=0.12, wspace=0.04)
    row_titles = ['RGB + SAM mask', 'Grad-CAM, RGB', 'Grad-CAM, RGB-D']
    for c, (f, p) in enumerate(zip(FRUITS, picks)):
        i = index[p]
        img = cv2.resize(mf_to_rgb(read_image(p)), (256, 256), interpolation=cv2.INTER_AREA)
        m = cv2.resize(sam[i].astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for r in range(3):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(img)
            if r > 0:
                arr, pos = cams['efficientnet_b0_rgb_clean' if r == 1 else 'efficientnet_b0_rgbd_clean']
                cam = cv2.resize(arr[pos[p]], (256, 256), interpolation=cv2.INTER_CUBIC)
                ax.imshow(np.clip(cam, 0, 1), cmap='inferno', alpha=0.55, vmin=0, vmax=1)
                yx = np.unravel_index(int(np.argmax(cam)), cam.shape)
                ax.plot(yx[1], yx[0], marker='+', color='white' if m[yx] else CYAN, ms=9, mew=2.0)
            for cnt in contours:
                ax.plot(cnt[:, 0, 0], cnt[:, 0, 1], color=CYAN if r == 0 else 'white', lw=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(f'{f.capitalize()} ({folds["label"].values[i].split()[0]})', fontsize=7.5, pad=3)
            if c == 0:
                ax.set_ylabel(row_titles[r], fontsize=7.5)
            if r == 0 and c == 0:
                panel_label(ax, 'a', x=-0.12, y=1.06)
    ax = fig.add_subplot(gs[3, :])
    pb = gs[3, :].get_position(fig)
    ax.set_position([pb.x0 + 0.06, pb.y0 - 0.02, pb.width - 0.12, pb.height * 0.82])
    labels = ['all'] + FRUITS
    x = np.arange(len(labels))
    bars = [('ConvNeXt-Tiny', DARK_TEAL, 'ConvNeXt-Tiny RGB', None),
            ('EfficientNet-B0', COLORS['cnn'], 'EfficientNet-B0 RGB', None),
            ('EfficientNet-B0 RGB-D', COLORS['rgbd'], 'RGB-D early', None),
            ('EfficientNet-B0 RGB-D late', COLORS['rgbd'], 'RGB-D late', '////'),
            ('EfficientNet-B0 RGB-D x-attn', '#B48AAE', 'RGB-D cross-attn.', None)]
    w = 0.16
    for k, (model, col, lab, hatch) in enumerate(bars):
        v = summ.loc[model, labels].values
        xs = x + (k - 2) * (w + 0.01)
        ax.bar(xs, v, width=w, color=col, label=lab, ec='white', lw=0.3, hatch=hatch)
        for xi, vi in zip(xs, v):
            ax.text(xi, vi + 0.01, f'{vi:.2f}', ha='center', va='bottom', fontsize=4.6, rotation=90)
    ax.set_xticks(x, ['Pooled'] + [f.capitalize() for f in FRUITS])
    ax.set_ylabel('Pointing-game rate')
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.5, 1])
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=5, handlelength=1.2, borderaxespad=0.2,
              columnspacing=0.9)
    panel_label(ax, 'b', x=-0.06, y=1.1)
    mf.save(fig, 'fig10_gradcam')


# ---------------------------------------------------------------- Figs. 8 and 9 (cleaned data, 12 models)

R2 = os.path.join('outputs', 'revision2')
M12 = {  # key -> (display name, group, source)
    'hc': ('HC + RF', 'hc', ('baseline', 'Random Forest')),
    'cm': ('HC + greyscale mask + RF', 'hc', ('colourmask', 'Random Forest')),
    'dm': ('HC + depth mask + RF', 'hc', ('mask', 'Random Forest')),
    'd3': ('HC + depth mask + 3D + RF', 'hc', ('mask3d', 'Random Forest')),
    'sam': ('HC + SAM mask + RF', 'hc', ('sammask', 'Random Forest')),
    'dino': ('DINOv2 + SVM', 'dino', ('dinov2', 'SVM')),
    'cnx': ('ConvNeXt-Tiny', 'cnn', 'convnext_tiny_rgb_clean'),
    'eff': ('EfficientNet-B0', 'cnn', 'efficientnet_b0_rgb_clean'),
    'yolo': ('YOLO26s-cls', 'cnn', 'yolo26s-cls_clean'),
    'early': ('EfficientNet-B0 RGB-D early', 'rgbd', 'efficientnet_b0_rgbd_clean'),
    'late': ('EfficientNet-B0 RGB-D late', 'rgbd', 'efficientnet_b0_rgbd_late_clean'),
    'xattn': ('EfficientNet-B0 RGB-D x-attn', 'rgbd', 'efficientnet_b0_rgbd_xattn_clean'),
}


def oof12():
    """pooled out-of-fold predictions of the 12 models on the cleaned images: DataFrame path, fold, fruit, y, <key>..."""
    from sklearn.metrics import f1_score  # noqa
    hc = pd.read_csv(os.path.join(R2, 'cleaned', 'oof_pooled.csv.gz'))
    hc = hc[hc['data'] == 'cleaned']
    base = None
    cols = {}
    for k, (_, _, src) in M12.items():
        if isinstance(src, tuple):
            g = hc[(hc['mode'] == src[0]) & (hc['model'] == src[1])].drop_duplicates('path').set_index('path')
        else:
            g = pd.read_csv(os.path.join('outputs', 'dl', src, 'oof_predictions.csv')).drop_duplicates('path').set_index('path')
        if base is None:
            base = g[['fold', 'y']].copy()
        cols[k] = (g.loc[base.index, 'prob'].values >= 0.5).astype(int)
    df = base.reset_index()
    df['fruit'] = pd.read_csv(os.path.join('outputs', 'folds.csv')).set_index('path').loc[df['path'], 'fruit'].values
    for k, v in cols.items():
        df[k] = v
    return df


def fig_comparison12():
    from scipy.stats import friedmanchisquare
    from sklearn.metrics import f1_score
    df = oof12()
    pooled = pd.read_csv(os.path.join(R2, 'cleaned', 'pooled_hc.csv')).set_index('mode')
    dl = pd.read_csv(os.path.join(R2, 'dl_clean', 'pooled_dl.csv')).set_index('model')
    ci = []
    for k, (name, g, src) in M12.items():
        r = pooled.loc[src[0]] if isinstance(src, tuple) else dl.loc[src]
        ci.append({'key': k, 'f1': r['f1_pooled'], 'lo': r['ci_lo'], 'hi': r['ci_hi']})
    ci = pd.DataFrame(ci).sort_values('f1')
    blocks = df.groupby(['fold', 'fruit'])
    sc = pd.DataFrame({k: blocks.apply(lambda q, k=k: f1_score(q['y'], q[k], average='weighted'), include_groups=False)
                       for k in M12})
    chi, p = friedmanchisquare(*[sc[k].values for k in M12])
    ranks = sc.rank(axis=1, ascending=False).mean().sort_values()
    kk, n = len(M12), len(sc)
    q05 = {12: 3.268}[kk]
    cd = q05 * np.sqrt(kk * (kk + 1) / (6 * n))
    ranks.index = [M12[k][0] for k in ranks.index]
    mf.METHODS = {v[0]: (v[0], v[1]) for v in M12.values()}
    fig = plt.figure(figsize=(DOUBLE, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.95)
    ax = fig.add_subplot(gs[0])
    y = np.arange(len(ci))
    for yi, (_, r) in zip(y, ci.iterrows()):
        g = M12[r['key']][1]
        ax.plot([r['lo'], r['hi']], [yi, yi], color=COLORS[g], lw=1.4, solid_capstyle='round')
        ax.plot(r['f1'], yi, marker=mf.MARKERS[g], color=COLORS[g], ms=4.5, mec='white', mew=0.6, zorder=3)
        ax.text(r['hi'] + 0.002, yi, f"{r['f1']:.3f}", va='center', fontsize=6.3, color='#333333', bbox=mf.LABEL_BOX)
    ax.set_yticks(y, [M12[k][0] for k in ci['key']])
    ax.set_xlabel('Pooled weighted F1 (95% CI)')
    ax.set_xlim(0.88, 1.0)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    hand = [plt.Line2D([], [], color=COLORS[g], marker=mf.MARKERS[g], lw=0, ms=4.5, label=mf.GROUP_LABEL[g])
            for g in ('cnn', 'rgbd', 'dino', 'hc')]
    ax.legend(handles=hand, loc='upper center', bbox_to_anchor=(0.3, -0.17), ncol=2, handletextpad=0.3, columnspacing=1.0)
    panel_label(ax, 'a', x=-0.05)
    ax2 = fig.add_subplot(gs[1])
    mf.rank_plot(ax2, ranks)
    panel_label(ax2, "b", x=-0.05)
    mf.save(fig, 'fig8_comparison')
    with open(os.path.join(R2, 'dl_clean', 'friedman.txt'), 'w', encoding='utf-8') as f:
        f.write(f'blocks {n}, methods {kk}, chi2 {chi:.2f}, p {p:.3g}, CD {cd:.3f}\n{ranks.round(3).to_string()}\n')
    print(f'Friedman chi2 = {chi:.1f}, p = {p:.2g}, CD = {cd:.2f}')
    print(ranks.round(2).to_string())


def fig_per_fruit12():
    from sklearn.metrics import f1_score
    df = oof12()
    tab = pd.DataFrame({k: [f1_score(df.loc[df['fruit'] == f, 'y'], df.loc[df['fruit'] == f, k], average='weighted')
                            for f in FRUITS] + [f1_score(df['y'], df[k], average='weighted')] for k in M12},
                       index=FRUITS + ['Pooled']).T
    tab = tab.sort_values('Pooled', ascending=False)
    tab.to_csv(os.path.join(R2, 'dl_clean', 'per_fruit_12.csv'))
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    vals = tab.values
    norm = plt.Normalize(0.85, 1.0)
    for j in range(vals.shape[1]):
        x = j + (0.25 if j == vals.shape[1] - 1 else 0)
        for i in range(vals.shape[0]):
            v = vals[i, j]
            ax.add_patch(plt.Rectangle((x, i), 0.96, 0.92, color=mf.SEQ(norm(v)), lw=0))
            ax.text(x + 0.48, i + 0.46, f'{v:.3f}', ha='center', va='center', fontsize=5.9,
                    color='white' if norm(v) > 0.62 else '#222222')
        b = int(np.argmax(vals[:, j]))
        ax.add_patch(plt.Rectangle((x, b), 0.96, 0.92, fill=False, ec='#222222', lw=0.9))
    ax.set_xlim(0, vals.shape[1] + 0.25)
    ax.set_ylim(vals.shape[0], 0)
    ax.set_xticks([j + 0.48 + (0.25 if j == vals.shape[1] - 1 else 0) for j in range(vals.shape[1])],
                  [c.capitalize() for c in tab.columns])
    ax.set_yticks(np.arange(vals.shape[0]) + 0.46, [M12[k][0] for k in tab.index])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for sp in ax.spines.values():
        sp.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=mf.SEQ)
    cb = fig.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.04, pad=0.03, aspect=35)
    cb.set_label('Weighted F1 (grouped 5-fold, out-of-fold, cleaned data)', fontsize=7)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.5, width=0.5)
    mf.save(fig, 'fig9_per_fruit')
    print(tab.round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument('--cache', required=True)
    p.add_argument('only', nargs='*')
    a = p.parse_args()
    jobs = {'gradcam': lambda: fig_gradcam(a.cache), 'comparison': fig_comparison12, 'per_fruit': fig_per_fruit12}
    for k, fn in jobs.items():
        if not a.only or k in a.only:
            fn()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
