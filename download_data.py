"""
Downloads the images and depth maps of the paper from Kaggle (ten public datasets, no account needed, about 10 GB).

  python download_data.py                      everything, into downloads/<fruit>-rgb and downloads/<fruit>-depth
  python download_data.py guava-rgb            only the named parts
  python download_data.py networks             trained weights and attention maps, into outputs/dl (about 10 GB; not part of "everything")

Each dataset is fetched as one archive. Kaggle offers no archive for some datasets (guava-ripeness-rgb at the time of
writing); their files are then fetched one by one. The command can be repeated: finished parts are skipped.
Next step: python data_preparation/assemble_from_kaggle.py --rgb "downloads/*-rgb" --depth "downloads/*-depth"
"""
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

API, OWNER = 'https://www.kaggle.com/api/v1/datasets', 'xuetong111'
PARTS = [f'{f}-{k}' for f in ('banana', 'durian', 'guava', 'mango', 'papaya') for k in ('rgb', 'depth')]


def fetch(url, target, tries=6, final=(403, 404)):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(target + '.part', 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
                n = r.headers.get('Content-Length')
            if n and int(n) != os.path.getsize(target + '.part'):
                raise OSError('incomplete download')
            os.replace(target + '.part', target)
            return
        except urllib.error.HTTPError as e:
            if e.code in final or t == tries - 1:
                raise
        except OSError:
            if t == tries - 1:
                raise
        time.sleep(min(2 ** t, 20))


def single_files(name, folder):
    names, token = [], ''
    while True:
        url = f'{API}/list/{OWNER}/{name}?pageSize=200' + (f'&pageToken={urllib.parse.quote(token)}' if token else '')
        fetch(url, os.path.join(folder, 'list.json'), 12, ())
        with open(os.path.join(folder, 'list.json'), encoding='utf-8') as f:
            j = json.load(f)
        names += [(f['name'], f.get('totalBytes')) for f in j['datasetFiles']]
        token = j.get('nextPageTokenNullable') or j.get('nextPageToken')
        if not token:
            break
    print(f'  {name}: {len(names)} single files', flush=True)

    def one(x):
        target = os.path.join(folder, *x[0].split('/'))
        if os.path.exists(target):
            return
        os.makedirs(os.path.dirname(target), exist_ok=True)
        path = urllib.parse.quote(x[0], safe='')
        fetch(f'{API}/download/{OWNER}/{name}/{path}', target, 12, ())      # single files sometimes give 404 at first
    with ThreadPoolExecutor(24) as ex:
        list(ex.map(one, names))
    os.remove(os.path.join(folder, 'list.json'))


def part(p):
    folder, done = os.path.join('downloads', p), os.path.join('downloads', p + '.done')
    name = p.replace('-', '-ripeness-')
    if p == 'networks':
        name, folder = 'fruit-ripeness-networks', os.path.join('outputs', 'dl')
    if os.path.exists(done):
        print(f'{p}: already there')
        return
    os.makedirs(folder, exist_ok=True)
    os.makedirs('downloads', exist_ok=True)
    archive, t0 = os.path.join('downloads', p + '.zip'), time.time()
    try:
        fetch(f'{API}/download/{OWNER}/{name}', archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
        os.remove(archive)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        single_files(name, folder)
    open(done, 'w').close()
    n = sum(len(f) for _, _, f in os.walk(folder))
    print(f'{p}: {n} files, {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    todo = sys.argv[1:] or PARTS
    if set(todo) - {*PARTS, 'networks'}:
        sys.exit('unknown part; choose from: ' + ' '.join([*PARTS, 'networks']))
    for x in todo:
        part(x)
