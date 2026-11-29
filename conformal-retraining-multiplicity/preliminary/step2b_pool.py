# Preliminary single-split experiments reported in the paper as "preliminary". Run from the repo root with: PYTHONPATH=src python preliminary/<script> ...
"""Step 2b: pool of M ResNet-18 models, each trained on a random subsample (fresh-data proxy) with its own seed.
Needs step1c_resnet.py in the same folder.
  !python step2b_pool.py --data /root/.medmnist/dermamnist.npz --models 16 --frac 0.5 --epochs 40 --probs_out derma_pool.npz
"""
import argparse, time
import numpy as np, torch
from models import load, prep, train, predict

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--models', type=int, default=16)
ap.add_argument('--frac', type=float, default=0.5)
ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--seed0', type=int, default=100)
ap.add_argument('--probs_out', required=True)
a = ap.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
xtr, ytr, xc, yc, xte, yte = load(a.data)
k = int(max(ytr.max(), yc.max(), yte.max()) + 1)
Xtr, Xc, Xte = [prep(t, dev).contiguous(memory_format=torch.channels_last) for t in (xtr, xc, xte)]
n = len(ytr)
PC, PT, IDX = [], [], []
for m in range(a.models):
    t0 = time.time()
    rng = np.random.default_rng(a.seed0 + m)
    idx = np.sort(rng.choice(n, int(a.frac * n), replace=False))
    model = train(a.seed0 + m, Xtr[torch.from_numpy(idx).to(dev)], ytr[idx], k, a.epochs, dev)
    pc, pt = predict(model, Xc, dev), predict(model, Xte, dev)
    PC.append(pc); PT.append(pt); IDX.append(idx)
    print(f'model {m}: n_train {len(idx)} acc {(pt.argmax(1) == yte).mean():.4f} ({time.time()-t0:.0f}s)', flush=True)
    del model
    if dev == 'cuda':
        torch.cuda.empty_cache()
np.savez_compressed(a.probs_out, p_cal=np.stack(PC), p_test=np.stack(PT), y_cal=yc, y_test=yte,
                    train_idx=np.array(IDX, dtype=object), frac=a.frac)
print('saved', a.probs_out)
