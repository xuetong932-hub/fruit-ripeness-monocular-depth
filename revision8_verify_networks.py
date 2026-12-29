"""
Recomputes the test predictions of every trained network from its saved weights and compares them with the
stored out-of-fold predictions and scores. No training: a few minutes per network on a GPU.

  python revision8_verify_networks.py --results <folder with one sub-folder per network>
         [--cache outputs/dl_cache] [--folds-csv outputs/folds.csv]
         [--only name1 name2 ...] [--out verify_networks.csv]

The cache is made by "python dl_baselines.py prep" (add --png for the YOLO classifier).
Columns of the output: largest difference of a probability, number of changed decisions, F1 stored / recomputed.
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import dl_baselines as dl


def timm_probs(name, row, k, idx, folder, rgb, depth, y, workers, device):
    import timm
    import torch
    use_depth = {'rgb': False, 'rgbd': True, 'depth': 'depth'}[row['input']]
    if row['fusion'] == 'early':
        model = timm.create_model(row['model'], pretrained=False, num_classes=2, in_chans=4 if row['input'] == 'rgbd' else 3)
    else:
        model = dl.FusionNet(row['model'], row['fusion'], pretrained=False)
    model.load_state_dict(torch.load(os.path.join(folder, f'fold{k}_weights.pt'), map_location='cpu', weights_only=True))
    loader = torch.utils.data.DataLoader(dl.ArrayDataset(rgb, depth, idx, y, False, use_depth), batch_size=64,
                                         num_workers=workers)
    return dl.predict(model.to(device), loader, device)


def yolo_probs(k, idx, folder, png):
    from ultralytics import YOLO
    model = YOLO(os.path.join(folder, 'runs', f'fold{k}', 'weights', 'best.pt'))
    files, prob = [os.path.join(png, f"{i}.png") for i in idx], []
    for s in range(0, len(files), 256):
        for r in model.predict(files[s:s + 256], imgsz=dl.IMG, batch=64, verbose=False):
            prob.append(float(r.probs.data[{v: c for c, v in r.names.items()}['unripe']]))
    return np.array(prob)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--cache', default=dl.DEFAULT_CACHE)
    ap.add_argument('--folds-csv', default=os.path.join('outputs', 'folds.csv'))
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--out', default='verify_networks.csv')
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    folds = pd.read_csv(args.folds_csv)
    row_of = {p: i for i, p in enumerate(folds['path'])}
    y = folds['y'].values
    rgb = np.load(os.path.join(args.cache, 'rgb.npy'), mmap_mode='r')
    depth = np.load(os.path.join(args.cache, 'depth.npy'), mmap_mode='r')
    rows = []
    trained = [n for n in sorted(os.listdir(args.results)) if glob.glob(os.path.join(args.results, n, 'fold*_weights.pt'))
               or glob.glob(os.path.join(args.results, n, 'runs', 'fold*', 'weights', 'best.pt'))]
    for name in args.only or trained:
        folder = os.path.join(args.results, name)
        oof = pd.read_csv(os.path.join(folder, 'oof_predictions.csv'))
        per_fold = pd.read_csv(os.path.join(folder, 'per_fold.csv')).set_index('fold')
        for k, part in oof.groupby('fold'):
            idx = np.array([row_of[p] for p in part['path']])
            assert (y[idx] == part['y'].values).all(), 'labels of the stored predictions differ from the fold table'
            if name.startswith('yolo'):
                p = yolo_probs(k, idx, folder, os.path.join(args.cache, 'png'))
            else:
                p = timm_probs(name, per_fold.loc[k], k, idx, folder, rgb, depth, y, args.workers, device)
            q = part['prob'].values
            rows.append({'network': name, 'fold': k, 'n': len(idx), 'max_abs_diff': np.abs(p - q).max(),
                         'changed_decisions': int(((p >= .5) != (q >= .5)).sum()),
                         'f1_stored': per_fold.loc[k, 'f1_score'],
                         'f1_recomputed': f1_score(y[idx], (p >= .5).astype(int), average='weighted')})
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
