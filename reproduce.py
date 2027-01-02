"""
Recomputes the results of the paper and compares every result table with the published one.

  python reproduce.py data                 checks the downloaded images and depth maps (count and SHA-256)
  python reproduce.py features             computes the hand-crafted features again from the images
  python reproduce.py groups               label conflicts, groups and folds
  python reproduce.py main                 random forests and other classifiers (Tables III-VIII, X, XI and the supplement)
  python reproduce.py networks             statistics of the networks from the stored predictions
  python reproduce.py attention            statistics of the Grad-CAM maps (from the maps if they are downloaded, otherwise from the stored values per image)
  python reproduce.py compare              compares outputs/ with the published tables; writes reproduce_report.csv
  python reproduce.py all                  the steps above in this order

Options: --jobs N (processes per experiment), --parallel M (experiments at the same time), --cache <folder with rgb.npy/depth.npy>
At the first start the published tables are copied to outputs_published/, which is never changed afterwards.
Steps can be run alone: the groups, the folds and the predictions of the networks are stored in outputs/. The features are not stored
(they are large); "main" computes them first if they are missing.
"""
import argparse
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

REF, OUT, LOG = 'outputs_published', 'outputs', 'reproduce_logs'
MANIFEST = os.path.join('outputs', 'data_manifest.csv.gz')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def data(a):
    from depth_utils import DEFAULT_DATA_FOLDER, DEFAULT_DEPTH_FOLDER
    m = pd.read_csv(MANIFEST)
    root = {'rgb': DEFAULT_DATA_FOLDER, 'depth': DEFAULT_DEPTH_FOLDER}
    files = [os.path.join(root[k], p) for k, p in zip(m['kind'], m['path'])]
    with ThreadPoolExecutor(16) as ex:
        got = list(ex.map(lambda f: digest(f) if os.path.isfile(f) else 'missing', files))
    bad = m[np.array(got) != m['sha256'].values].assign(found=[g for g, s in zip(got, m['sha256']) if g != s])
    print(m.groupby('kind').size().to_string())
    print(f'{len(m)} files expected, {int((bad.found == "missing").sum())} missing, {int((bad.found != "missing").sum())} different')
    if len(bad):
        bad.to_csv('data_problems.csv', index=False)
        raise SystemExit('see data_problems.csv')


def _feature(mode, path):
    from skimage import io
    from app import FruitRipenessDetection, image_hash, to_rgb, load_depth, depth_path_for
    from depth_utils import DEFAULT_DATA_FOLDER, DEFAULT_DEPTH_FOLDER
    img = io.imread(path)
    d = load_depth(depth_path_for(path, DEFAULT_DATA_FOLDER, DEFAULT_DEPTH_FOLDER)) if mode != 'baseline' else None
    return FruitRipenessDetection(DEFAULT_DATA_FOLDER, mode).extract_features(img, d), image_hash(to_rgb(img))


def features(a):
    """Same calls as app.py load_data(), several images at a time"""
    from joblib import Parallel, delayed
    from app import FEATURE_VERSION
    from depth_utils import DEFAULT_DATA_FOLDER
    paths = sorted(os.path.abspath(p) for p in glob.glob(os.path.join(DEFAULT_DATA_FOLDER, '*', '*.jpg')))
    cls = [os.path.basename(os.path.dirname(p)).split() for p in paths]
    os.makedirs(os.path.join(OUT, 'feature_cache'), exist_ok=True)
    for mode in ('baseline', 'mask', 'mask3d'):
        t0 = time.time()
        r = Parallel(n_jobs=a.jobs, batch_size=32)(delayed(_feature)(mode, p) for p in paths)
        np.savez(os.path.join(OUT, 'feature_cache', f'{mode}_all_v{FEATURE_VERSION}.npz'), X=np.array([x for x, _ in r]),
                 labels=np.array([c[0] for c in cls]), fruit_types=np.array([' '.join(c[1:]) for c in cls]),
                 paths=np.array(paths), hashes=np.array([h for _, h in r], np.uint64))
        print(f'{mode}: {len(paths)} images, {time.time() - t0:.0f} s', flush=True)
    for f in ('extra/sammask/sam_features', 'revision2/colourmask/colourmask_features', 'revision2/masksens/masksens_features',
              'revision2/bgclean/bg_features', 'revision2/thrtune/thr_features'):
        if os.path.isfile(os.path.join(OUT, f + '.npz')):
            os.remove(os.path.join(OUT, f + '.npz'))        # computed again by the experiments below
    run([['sam_features', 'extra_experiments.py', 'sammask', '--jobs', a.jobs], ['colourmask', 'revision2_experiments.py', 'colourmask', '--jobs', a.jobs],
         ['bg_features', 'revision2_experiments.py', 'bgclean', '--jobs', a.jobs],
         ['masksens_features', 'revision2_experiments.py', 'masksens', '--jobs', a.jobs], ['thr_features', 'revision2_threshold_tuning.py', 'feats', '--jobs', a.jobs]], a)
    run([['depth_only_features', 'revision10_checks.py', 'depth_features', '--jobs', a.jobs], ['colour_mask_features', 'revision12_checks.py', 'colour_features', '--jobs', a.jobs]], a)      # use the SAM masks and the depth maps


def groups(a):
    run([['conflicts', 'revision8_tables.py', 'conflicts'], ['group_threshold', 'revision8_groups.py', 'threshold'], ['folds', 'revision8_groups.py', 'folds']], a)


def run(jobs, a, stop=True):
    """each job: [name, script, arguments ...]; log files in reproduce_logs/"""
    os.makedirs(LOG, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1', MPLBACKEND='Agg')
    env.setdefault('OMP_NUM_THREADS', '1')

    def one(j):
        name, cmd, t0 = j[0], [str(x) for x in j[1:]], time.time()
        with open(os.path.join(LOG, name + '.log'), 'w', encoding='utf-8') as f:
            c = subprocess.run([sys.executable, '-u', *cmd], stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        print(f"{time.strftime('%H:%M:%S')} {'ok    ' if c == 0 else 'FAILED'} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        return c
    with ThreadPoolExecutor(a.parallel) as ex:
        c = list(ex.map(one, jobs))
    if any(c) and stop:
        raise SystemExit('stopped: see the log files in ' + LOG)


def main_(a):
    j = ['--jobs', a.jobs]
    if not all(glob.glob(os.path.join(OUT, *f)) for f in (('feature_cache', 'mask3d_all_*.npz'), ('extra', 'sammask', 'sam_features.npz'), ('revision2', 'thrtune', 'thr_features.npz'), ('revision10', 'depth_only_features.npz'), ('revision12', 'colour_features.npz'))):
        print('no features in outputs/ yet: computing them first', flush=True)
        features(a)
    r2, ex_, pc = 'revision2_experiments.py', 'extra_experiments.py', 'revision2_plan_checks.py'
    run([['cleaned', r2, 'cleaned', *j], ['leakclean', r2, 'leakclean', *j], ['lofo', r2, 'lofo', *j], ['bgclean', r2, 'bgclean', *j],
         ['handcrafted', ex_, 'handcrafted', *j], ['repeated', ex_, 'repeated', *j], ['colourmask', r2, 'colourmask', *j],
         ['label_bias', 'revision2_label_bias.py'], ['masksens', 'revision2_cleaned_robustness.py', 'masksens'],
         ['sweep', 'revision2_cleaned_robustness.py', 'sweep'], ['depthsize', 'revision2_cleaned_robustness.py', 'depthsize'],
         ['tune', 'revision2_threshold_tuning.py', 'tune', *j], ['plan_checks', pc, 'mf5', 'valid'],
         ['fold_tables', 'revision4_audit.py', 'folds', 'background', 'resolution'], ['counts', 'revision5_checks.py', 'cleaned', 'banana', 'boxes'],
         ['loso', ex_, 'loso', *j]], a)
    # these read the tables written by the block above
    run([['tuned', 'revision2_cleaned_robustness.py', 'tuned', a.jobs], ['pooled', 'revision2_pooled.py'], ['rescore', pc, 'rescore'], ['stats', 'revision4_audit.py', 'stats'], ['tables', 'revision8_tables.py', 'astar', 'depthfreq', 'tuned'],
         ['durian', 'revision5_checks.py', 'durian'], ['durian_eye', 'revision6_durian.py', 'eye'],
         ['durian_external', 'revision6_durian.py', 'external'], ['banana_days', 'revision2_banana_days.py'], ['fuji', 'revision3_fuji_sensor.py'],
         ['sam_fix', 'revision4_sam_fix.py'], ['related', 'revision8_residual.py', 'related'], ['purge', 'revision8_residual.py', 'purge', a.jobs],
         ['whole_groups', 'revision9_checks.py', 'groups', *j], ['depth_only', 'revision10_checks.py', 'depth_only', 'masks', *j],
         ['source_labels', 'revision10_checks.py', 'source_labels', *j], ['unrelated', 'revision10_checks.py', 'unrelated', *j],
         ['same_images', 'revision11_checks.py', 'fit', 'tables', *j]], a)
    # these read the 25 splits of the blocks above
    run([['group_limits', 'revision12_checks.py', 'limits', *j], ['without_166', 'revision12_checks.py', 'remaining', *j], ['colour_masks', 'revision12_checks.py', 'colour_scores', *j],
         ['depth_518', 'revision12_checks.py', 'depth_scores', *j], ['conflict_limits', 'revision12_checks.py', 'conflict_table']], a)
    run([['held_out_seeds', 'revision12_checks.py', 'held_out_seeds', *j], ['external_seeds', 'revision12_checks.py', 'external_seeds', *j]], a)      # 20 forests per test; the first takes about an hour on a laptop


def networks(a):
    run([['pooled_dl', 'revision2_pooled_dl.py'], ['lofo_dl', 'revision2_lofo_dl.py'], ['recipe', 'revision3_recipe.py'],
         ['fig7', 'revision2_fig7.py'], ['fusion', 'revision4_audit.py', 'fusion'], ['fusion_lofo_groups', 'revision5_checks.py', 'fusion', 'lofo', 'groups']], a)
    run([['lofo_tables', 'revision8_tables.py', 'lofo'], ['lofo_drop_one', 'revision2_plan_checks.py', 'lofo'],
         ['lofo_seeds', 'revision8_lofo_seeds.py'], ['residual', 'revision8_residual_conflicts.py'], ['seeds_scores', 'revision2_seeds_analysis.py', '--no-cam'],
         ['related_networks', 'revision8_residual.py', 'networks'], ['retrained_networks', 'revision8_residual.py', 'retrained'],
         ['one_photo_two_fruits', 'revision9_checks.py', 'pair', 'pair_control', 'crossfruit', '--jobs', a.jobs], ['supplement', 'revision9_supplement.py']], a)


def attention(a):
    if glob.glob(os.path.join(OUT, 'dl', '*', 'fold*_gradcam.npz')):
        if not os.path.exists(os.path.join(a.cache, 'depth.npy')):
            run([['prep', 'dl_baselines.py', 'prep', '--cache', a.cache]], a)
        run([['cam_mask', 'cam_mask_analysis.py', '--cache', a.cache, '--suffix', '_clean', '--out', 'outputs/revision2/cam_clean'],
             ['seeds', 'revision2_seeds_analysis.py']], a)
    else:
        print('no Grad-CAM maps in outputs/dl (see README): the statistics start from the stored values per image')
    run([['cam_stats', 'cam_clean_stats.py'], ['cam_plan', 'cam_plan_checks.py'], ['cam_valid', 'revision4_audit.py', 'cam'],
         ['cam_odds', 'revision5_checks.py', 'cam']], a)


def key(d):
    """row order is irrelevant: sort by the text columns, then by everything"""
    t = [c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])]
    i = [c for c in d.columns if c not in t and pd.api.types.is_integer_dtype(d[c])]
    return d.sort_values(t + i, kind='stable').reset_index(drop=True) if t + i else d


# scores of the first version of the paper, on its earlier folds; "features" writes these files again with the current folds (see README)
RECORDS = [f'extra/sammask/{f}.csv' for f in ('best_f1_by_region', 'per_fold', 'rf_f1_by_region', 'summary')] + ['revision2/masksens/per_fold.csv', 'revision2/masksens/rf_f1.csv']


def compare(a):
    rows = []
    for f in sorted(glob.glob(os.path.join(REF, '**', '*.csv*'), recursive=True)):
        g = os.path.join(OUT, os.path.relpath(f, REF)); r = {'file': os.path.relpath(f, REF).replace('\\', '/')}
        if not os.path.isfile(g):
            rows.append({**r, 'status': 'not recomputed'}); continue
        fresh = os.path.getmtime(g) > START_TIME()
        if r['file'] in RECORDS:
            rows.append({**r, 'status': 'record of the first version (not compared)', 'recomputed': fresh}); continue
        x, y = pd.read_csv(f, low_memory=False), pd.read_csv(g, low_memory=False)
        if x.shape != y.shape or list(x.columns) != list(y.columns):
            rows.append({**r, 'status': 'DIFFERENT SHAPE', 'recomputed': fresh}); continue
        x, y = key(x), key(y); dif, txt = 0.0, 0
        if 'prob' in x.columns:                                # predictions per image: how many decisions change?
            r['changed_decisions'] = f"{int(((x['prob'] >= .5) != (y['prob'] >= .5)).sum())} of {len(x)}"
        for c in x.columns:
            if 'second' in c or c in ('sec_per_image', 'pred_ms_per_image', 'device'):
                continue                                       # run times
            if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
                u, v = x[c].astype(float).values, y[c].astype(float).values
                if (np.isnan(u) != np.isnan(v)).any():
                    txt += 1
                dif = max(dif, np.nanmax(np.abs(u - v), initial=0))
            else:
                txt += int((x[c].fillna('').astype(str) != y[c].fillna('').astype(str)).sum())
        rows.append({**r, 'status': 'identical' if dif < 1e-9 and not txt else 'close' if dif <= a.tolerance and not txt else 'DIFFERENT',
                     'recomputed': fresh, 'max_abs_difference': dif, 'different_text_cells': txt})
    d = pd.DataFrame(rows); d.to_csv('reproduce_report.csv', index=False)
    new = d[d.get('recomputed', False) == True]
    print(f'{len(d)} published tables, {len(new)} recomputed here:'); print(new.status.value_counts().to_string())
    bad = new[~new.status.isin(['identical'])]
    if len(bad):
        print(bad.fillna('').to_string(index=False))
    print('full list: reproduce_report.csv')


def START_TIME():
    return os.path.getmtime(os.path.join(REF, '.copied'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S = {'data': data, 'features': features, 'groups': groups, 'main': main_, 'networks': networks, 'attention': attention, 'compare': compare}
    p.add_argument('steps', nargs='+', choices=[*S, 'all'])
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--parallel', type=int, default=1)
    p.add_argument('--cache', default=os.path.join('outputs', 'dl_cache'))
    p.add_argument('--tolerance', type=float, default=0.005)
    a = p.parse_args()
    if not os.path.isdir(REF):
        shutil.copytree(OUT, REF, ignore=shutil.ignore_patterns('*.npz', '*.npy', '*.pt', 'dl_cache'))
        time.sleep(1.1); open(os.path.join(REF, '.copied'), 'w').close(); time.sleep(1.1)
    for s in (list(S) if 'all' in a.steps else a.steps):
        print(f'== {s}', flush=True); S[s](a)
