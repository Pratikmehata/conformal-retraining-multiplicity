# Cell 3: experiment runner
import argparse, os, time
import numpy as np, torch
from models_v2 import load, train, predict
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--name', required=True)
ap.add_argument('--splits', type=int, default=3); ap.add_argument('--per_half', type=int, default=4)
ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--scratch', action='store_true')
ap.add_argument('--outdir', required=True)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
xtr, ytr, xc, yc, xte, yte = load(a.data)          # uint8, kept on CPU (pinned) to save GPU memory
xtr, xc, xte = xtr.pin_memory(), xc.pin_memory(), xte.pin_memory()
k = int(max(ytr.max(), yc.max(), yte.max()) + 1)
lab = os.path.join(a.outdir, f'{a.name}_labels.npz')
if not os.path.exists(lab): np.savez_compressed(lab, y_cal=yc, y_test=yte)
n = len(ytr)
for s in range(a.splits):
    perm = np.random.default_rng(1000 + s).permutation(n)       # same halves as the 28px runs
    halves = [perm[: n // 2], perm[n // 2: 2 * (n // 2)]]
    for h in (0, 1):
        idx = np.sort(halves[h])
        todo = [m for m in range(a.per_half)
                if not os.path.exists(os.path.join(a.outdir, f'{a.name}_f1_s{s}_h{h}_m{m}.npz'))]
        if not todo: continue
        Xh, yh = xtr[torch.from_numpy(idx)].pin_memory(), ytr[idx]
        for m in todo:
            f = os.path.join(a.outdir, f'{a.name}_f1_s{s}_h{h}_m{m}.npz')
            t0 = time.time(); seed = 1_000_000 * 1000 + 10_000 * s + 1_000 * h + m
            model = train(seed, Xh, yh, k, a.epochs, dev, pretrained=not a.scratch)
            pc, pt = predict(model, xc, dev), predict(model, xte, dev)
            tmp = f[:-4] + '_tmp.npz'
            np.savez_compressed(tmp, p_cal=pc.astype(np.float32), p_test=pt.astype(np.float32),
                                n_train=len(idx), epochs=a.epochs, seed=seed)
            os.replace(tmp, f)
            print(f'{a.name} split {s} half {h} model {m}: n_train {len(idx)} acc {(pt.argmax(1) == yte).mean():.4f} ({time.time()-t0:.0f}s)', flush=True)
            del model; torch.cuda.empty_cache()
print('done', a.name)
