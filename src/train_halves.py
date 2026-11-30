import argparse, os, time
import numpy as np, torch
from models import load, prep, train, predict
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--name', required=True)
ap.add_argument('--arch', default='resnet18')
ap.add_argument('--splits', type=int, default=3); ap.add_argument('--per_half', type=int, default=4)
ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--frac', type=float, default=1.0)
ap.add_argument('--outdir', required=True)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
xtr, ytr, xc, yc, xte, yte = load(a.data)
k = int(max(ytr.max(), yc.max(), yte.max()) + 1)
Xtr, Xc, Xte = [prep(t, dev).contiguous(memory_format=torch.channels_last) for t in (xtr, xc, xte)]
lab = os.path.join(a.outdir, f'{a.name}_labels.npz')
if not os.path.exists(lab): np.savez_compressed(lab, y_cal=yc, y_test=yte)
n = len(ytr); fr_tag = f'{a.frac:g}'
for s in range(a.splits):
    perm = np.random.default_rng(1000 + s).permutation(n)   # same halves as the ResNet runs
    halves = [perm[: n // 2], perm[n // 2: 2 * (n // 2)]]
    for h in (0, 1):
        idx = np.sort(halves[h][: int(round(a.frac * len(halves[h])))])
        todo = [m for m in range(a.per_half)
                if not os.path.exists(os.path.join(a.outdir, f'{a.name}_f{fr_tag}_s{s}_h{h}_m{m}.npz'))]
        if not todo: continue
        Xh, yh = Xtr[torch.from_numpy(idx).to(dev)], ytr[idx]
        for m in todo:
            f = os.path.join(a.outdir, f'{a.name}_f{fr_tag}_s{s}_h{h}_m{m}.npz')
            t0 = time.time()
            seed = 1_000_000 * int(round(a.frac * 1000)) + 10_000 * s + 1_000 * h + m
            model = train(seed, Xh, yh, k, a.epochs, dev, arch=a.arch)
            pc, pt = predict(model, Xc, dev), predict(model, Xte, dev)
            tmp = f[:-4] + '_tmp.npz'
            np.savez_compressed(tmp, p_cal=pc.astype(np.float32), p_test=pt.astype(np.float32),
                                n_train=len(idx), epochs=a.epochs, seed=seed)
            os.replace(tmp, f)
            print(f'{a.name} [{a.arch}] split {s} half {h} model {m}: n_train {len(idx)} '
                  f'acc {(pt.argmax(1) == yte).mean():.4f} ({time.time()-t0:.0f}s)', flush=True)
            del model; torch.cuda.empty_cache()
        del Xh
print('done', a.name, a.arch)
