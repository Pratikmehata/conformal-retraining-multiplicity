# Preliminary single-split experiments reported in the paper as "preliminary". Run from the repo root with: PYTHONPATH=src python preliminary/<script> ...
"""Step 2c: two ensembles trained on DISJOINT halves of the training set (true fresh-data replication).
Needs step1c_resnet.py in the same folder.
  !python step2c_halves.py --data /root/.medmnist/dermamnist.npz --per_half 8 --epochs 40 --probs_out derma_halves.npz
Models within a half differ only by seed (init, batch order, augmentation). Calibration set is fixed (MedMNIST val).
"""
import argparse, time
import numpy as np, torch
from models import load, prep, train, predict

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--per_half', type=int, default=8)
ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--split_seed', type=int, default=0)
ap.add_argument('--seed0', type=int, default=200)
ap.add_argument('--probs_out', required=True)
a = ap.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
xtr, ytr, xc, yc, xte, yte = load(a.data)
k = int(max(ytr.max(), yc.max(), yte.max()) + 1)
Xtr, Xc, Xte = [prep(t, dev).contiguous(memory_format=torch.channels_last) for t in (xtr, xc, xte)]
n = len(ytr)
perm = np.random.default_rng(a.split_seed).permutation(n)
halves = [np.sort(perm[: n // 2]), np.sort(perm[n // 2: 2 * (n // 2)])]
assert len(set(halves[0]) & set(halves[1])) == 0
PC, PT = [[], []], [[], []]
for h in (0, 1):
    Xh, yh = Xtr[torch.from_numpy(halves[h]).to(dev)], ytr[halves[h]]
    for m in range(a.per_half):
        t0 = time.time()
        model = train(a.seed0 + 1000 * h + m, Xh, yh, k, a.epochs, dev)
        pc, pt = predict(model, Xc, dev), predict(model, Xte, dev)
        PC[h].append(pc); PT[h].append(pt)
        print(f'half {h} model {m}: n_train {len(yh)} acc {(pt.argmax(1) == yte).mean():.4f} ({time.time()-t0:.0f}s)', flush=True)
        del model
        if dev == 'cuda':
            torch.cuda.empty_cache()
np.savez_compressed(a.probs_out, p_cal=np.stack([np.stack(PC[0]), np.stack(PC[1])]),
                    p_test=np.stack([np.stack(PT[0]), np.stack(PT[1])]), y_cal=yc, y_test=yte)
print('saved', a.probs_out)
