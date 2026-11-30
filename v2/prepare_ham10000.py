# Usage: python v2/prepare_ham10000.py <output folder>
import sys
O = sys.argv[1]
# Download HAM10000 (Zenodo archival copy of the Harvard Dataverse release, CC BY-NC 4.0) and build a 224 px array once
import os, glob, zipfile, subprocess, requests, numpy as np, pandas as pd
from PIL import Image
D = '/content/ham'; os.makedirs(D, exist_ok=True); NPZ = O + '/ham224.npz'
if not os.path.exists(NPZ):
    rec = requests.get('https://zenodo.org/api/records/17702692', timeout=60).json()
    for f in rec['files']:
        print('downloading', f['key'], round(f['size'] / 1e6), 'MB', flush=True)
        subprocess.run(['wget', '-q', '-O', f"{D}/{f['key']}", f['links']['self']], check=True)
    for z in glob.glob(D + '/*.zip'): zipfile.ZipFile(z).extractall(D)
    meta = pd.read_csv(glob.glob(D + '/*.csv')[0])
    assert {'lesion_id', 'image_id', 'dx'} <= set(meta.columns), meta.columns
    paths = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(D + '/**/*.*', recursive=True) if p.lower().endswith(('.png', '.jpg', '.jpeg'))}
    meta = meta[meta.image_id.isin(paths)].sort_values('image_id').reset_index(drop=True)
    print('images matched:', len(meta), '| lesions:', meta.lesion_id.nunique(), '| classes:', sorted(meta.dx.unique()))
    X = np.stack([np.asarray(Image.open(paths[i]).convert('RGB').resize((224, 224), Image.BILINEAR)) for i in meta.image_id])
    classes = sorted(meta.dx.unique())
    np.savez(NPZ, X=X, y=meta.dx.map({c: i for i, c in enumerate(classes)}).values.astype(np.int64),
             lesion=pd.factorize(meta.lesion_id)[0].astype(np.int64), image_id=meta.image_id.values, classes=np.array(classes))
z = np.load(NPZ, allow_pickle=True); print(z['X'].shape, np.bincount(z['y']), 'lesions', len(np.unique(z['lesion'])))
